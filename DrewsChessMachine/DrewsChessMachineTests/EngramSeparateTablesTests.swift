import XCTest
@testable import DrewsChessMachine

/// Separate tables vs the joint key
/// (`documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`, "Seventh
/// pass"): the other set's key over the patch's window, the combinations of
/// two held-out distributions, and the scorer combining them on exactly the
/// joint key's matched lookups.
final class EngramSeparateTablesTests: XCTestCase {

    private let startFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    private let middleGameFEN = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 3 8"

    private func codes(_ fen: String) throws -> EngramSquareCodes {
        let planes = BoardEncoder.encode(try FENParser.parse(fen), encoding: .basic25)
        return try planes.withUnsafeBufferPointer { EngramSquareCodes(encodedPosition: try XCTUnwrap($0.baseAddress)) }
    }

    private func distinctKeys(_ stream: EngramKeyStream, _ c: EngramSquareCodes, squares: Set<Int>? = nil) -> [UInt64] {
        var found = Set<UInt64>()
        stream.forEachKey(c) { key, square in if squares?.contains(square) ?? true { found.insert(key) } }
        return Array(found)
    }

    /// Guards: the window stream must carry the set's own key (so the set's
    /// eligible patterns apply) and the patch's region (so its legal codes and
    /// played code are the patch's); either slip makes the combination
    /// compare different moves or the wrong patterns.
    func testWindowStreamIsTheSetsKeyOverThePatchsWindow() throws {
        let c = try codes(middleGameFEN)
        let patchRegions = EngramFeatureSet.patch3x3.regions
        for set in EngramJointKeys.pairable {
            let stream = EngramJointKeys.windowStream(of: set)
            XCTAssertEqual(stream.name, "\(set.rawValue)@patch3x3_window")
            XCTAssertEqual(stream.regions.count, 64)
            for (region, patch) in zip(stream.regions, patchRegions) {
                XCTAssertEqual(region.anchor, patch.anchor)
                XCTAssertEqual(region.mask, patch.mask)
            }
            var own: [Int: UInt64] = [:]
            set.forEachKey(c) { key, square in own[square] = key }
            var seen: [(key: UInt64, square: Int)] = []
            stream.forEachKey(c) { seen.append(($0, $1)) }
            XCTAssertEqual(seen.map(\.square), Array(0..<64))
            for (key, square) in seen {
                XCTAssertEqual(key, own[square], "\(set) square \(square)")
            }
            XCTAssertNotEqual(set.regions[27].mask, patchRegions[27].mask, "the set's own region differs from the window")
        }
    }

    /// Guards the single-source refactor: the distribution is the score's own
    /// formula, bit for bit.
    func testHeldOutDistributionIsTheScoresFormula() {
        let alpha = EngramHeldOutScorer.pseudocount
        let counts = [3, 1, 0]
        let p = EngramLegality.heldOutDistribution(legalCounts: counts, pseudocount: alpha)
        XCTAssertEqual(p, [3.5 / 5.5, 1.5 / 5.5, 0.5 / 5.5])
        for i in counts.indices {
            XCTAssertEqual(log2(p[i]) + log2(3),
                           EngramLegality.heldOutChoiceBits(playedIndex: i, legalCounts: counts, pseudocount: alpha))
        }
        XCTAssertEqual(EngramLegality.heldOutDistribution(legalCounts: [0, 0], pseudocount: alpha), [0.5, 0.5])
    }

    /// Guards the combination math against hand-computed values and its
    /// limiting cases.
    func testCombinationsOnAHandComputedToy() {
        let alpha = EngramHeldOutScorer.pseudocount
        let p1 = EngramLegality.heldOutDistribution(legalCounts: [3, 1, 0], pseudocount: alpha)   // [3.5, 1.5, 0.5] / 5.5
        let p2 = EngramLegality.heldOutDistribution(legalCounts: [0, 2, 2], pseudocount: alpha)   // [0.5, 2.5, 2.5] / 5.5
        let uniform = EngramLegality.heldOutDistribution(legalCounts: [0, 0, 0], pseudocount: alpha)
        let log2L = log2(3.0)
        let patchBits = log2(3.5 / 5.5) + log2L
        let otherBits = log2(0.5 / 5.5) + log2L
        let geometric = EngramTableCombination.gridIndex(a: 0.5, b: 0.5)
        let product = EngramTableCombination.gridIndex(a: 1, b: 1)

        // Arithmetic: q ∝ [4, 4, 3] / 11.
        XCTAssertEqual(EngramTableCombination.arithmeticBits(playedIndex: 0, p1, p2), log2(4.0 / 11) + log2L, accuracy: 1e-12)
        let grid = EngramTableCombination.logLinearGridBits(playedIndex: 0, p1, p2)
        XCTAssertEqual(grid.count, 81)
        // Product: q ∝ [1.75, 3.75, 1.25].
        XCTAssertEqual(grid[product], log2(1.75 / 6.75) + log2L, accuracy: 1e-12)
        // Geometric: q ∝ [√1.75, √3.75, √1.25].
        XCTAssertEqual(grid[geometric], log2(1.75.squareRoot() / (1.75.squareRoot() + 3.75.squareRoot() + 1.25.squareRoot())) + log2L,
                       accuracy: 1e-12)
        XCTAssertEqual(grid[EngramTableCombination.gridIndex(a: 1, b: 0)], patchBits, accuracy: 1e-12)
        XCTAssertEqual(grid[EngramTableCombination.gridIndex(a: 0, b: 1)], otherBits, accuracy: 1e-12)
        XCTAssertEqual(grid[EngramTableCombination.gridIndex(a: 0, b: 0)], 0, accuracy: 1e-12, "no table: uniform over L")

        // p2 uniform: the product is the patch alone; the geometric mean is √p1 renormalised.
        let withUniform = EngramTableCombination.logLinearGridBits(playedIndex: 0, p1, uniform)
        XCTAssertEqual(withUniform[product], patchBits, accuracy: 1e-12)
        XCTAssertEqual(withUniform[geometric], withUniform[EngramTableCombination.gridIndex(a: 0.5, b: 0)], accuracy: 1e-12)
        // p1 = p2: arithmetic and geometric means are the patch alone.
        XCTAssertEqual(EngramTableCombination.arithmeticBits(playedIndex: 0, p1, p1), patchBits, accuracy: 1e-12)
        XCTAssertEqual(EngramTableCombination.logLinearGridBits(playedIndex: 0, p1, p1)[geometric], patchBits, accuracy: 1e-12)

        // Sums accumulate per grid pair.
        var sums = [Double](repeating: 0, count: EngramTableCombination.gridSize)
        EngramTableCombination.addLogLinearGridBits(playedIndex: 0, p1, p2, into: &sums)
        EngramTableCombination.addLogLinearGridBits(playedIndex: 2, p1, p2, into: &sums)
        XCTAssertEqual(sums[product], grid[product] + log2(1.25 / 6.75) + log2L, accuracy: 1e-12)
        XCTAssertEqual(EngramTableCombination.exponents(ofGridIndex: product).a, 1)
        XCTAssertEqual(EngramTableCombination.exponents(ofGridIndex: EngramTableCombination.gridIndex(a: 0.25, b: 1.75)).b, 1.75)
    }

    private struct Fixture {
        let scorer: EngramHeldOutScorer
        let jointIndex: Int
        let windowIndex: Int
    }

    /// Streams [patch, pawn window, joint, pawn window over the patch's
    /// window], fitted and scored on the starting position with e2–e4.
    private func fixture(jointSquares: Set<Int>?) throws -> Fixture {
        let c = try codes(startFEN)
        let planes = BoardEncoder.encode(try FENParser.parse(startFEN), encoding: .basic25)
        let legal = try planes.withUnsafeBufferPointer { EngramLegality.planMoves(encodedPosition: try XCTUnwrap($0.baseAddress)) }
        let e2e4 = PolicyEncoding.policyIndex(ChessMove(fromRow: 6, fromCol: 4, toRow: 4, toCol: 4, promotion: nil),
                                              currentPlayer: .white)
        let joint = EngramJointKeys(other: .pawnWindow5x5)
        joint.count(c, outcome: 0)
        let streams = [EngramKeyStream.of(.patch3x3), .of(.pawnWindow5x5), joint.stream(),
                       EngramJointKeys.windowStream(of: .pawnWindow5x5)]
        let setEligible = distinctKeys(streams[1], c)
        let eligible = [distinctKeys(streams[0], c), setEligible, distinctKeys(streams[2], c, squares: jointSquares), setEligible]
        let fit = EngramMoveCounter(streams: streams, eligible: eligible)
        fit.count(c, policyIndex: e2e4)
        let scorer = EngramHeldOutScorer(streams: streams, eligible: eligible, fitTallies: fit.tallies,
                                         patchStreamIndex: 0, comparisonStreamIndices: [2],
                                         separateComparisons: [.init(set: .pawnWindow5x5, jointStreamIndex: 2,
                                                                     windowStreamIndex: 3)])
        scorer.count(c, policyIndex: e2e4, legal: legal)
        return Fixture(scorer: scorer, jointIndex: 2, windowIndex: 3)
    }

    /// Guards the wiring: the combinations cover exactly the joint key's
    /// matched lookups, read the window stream (not the set's own region),
    /// and the CSV reports patch and joint from the matched sums.
    func testScorerCombinesOnTheJointKeysMatchedLookups() throws {
        let all = try fixture(jointSquares: nil)
        let s = all.scorer
        let involvedWindows = 15   // 3×3 windows touching e2 or e4
        XCTAssertEqual(s.tallies[all.windowIndex].lookups, involvedWindows)
        XCTAssertEqual(s.matched[all.jointIndex]?.lookups, involvedWindows)
        XCTAssertEqual(s.separate.count, 1)
        let separate = s.separate[0]
        XCTAssertEqual(separate.lookups, involvedWindows)
        XCTAssertEqual(separate.otherBits, s.tallies[all.windowIndex].bits, accuracy: 1e-9)
        XCTAssertNotEqual(s.tallies[1].lookups, s.tallies[all.windowIndex].lookups,
                          "the set's own row scores its 5×5 windows, the window stream the 3×3 ones")
        let patchBits = try XCTUnwrap(s.matched[all.jointIndex]?.patchBits)
        XCTAssertEqual(separate.logLinearBits[EngramTableCombination.gridIndex(a: 1, b: 0)], patchBits, accuracy: 1e-9)
        XCTAssertEqual(separate.logLinearBits[EngramTableCombination.gridIndex(a: 0, b: 1)], separate.otherBits, accuracy: 1e-9)
        XCTAssertEqual(s.playedNotLegal, 0)

        let row = try csvRow(EngramRelevanceCSV.heldOutSeparate(s))
        let matched = try XCTUnwrap(s.matched[all.jointIndex])
        let lookups = Double(involvedWindows)
        XCTAssertEqual(row["set"], "pawn_window5x5")
        XCTAssertEqual(row["matched_lookups"], "15")
        XCTAssertEqual(row["patch_bits_per_involved"], String(format: "%.6f", matched.patchBits / lookups))
        XCTAssertEqual(row["joint_bits_per_involved"], String(format: "%.6f", matched.setBits / lookups))
        XCTAssertEqual(row["other_window_bits_per_involved"], String(format: "%.6f", separate.otherBits / lookups))
        XCTAssertEqual(row["arithmetic_bits_per_involved"], String(format: "%.6f", separate.arithmeticBits / lookups))
        let product = separate.logLinearBits[EngramTableCombination.gridIndex(a: 1, b: 1)]
        XCTAssertEqual(row["product_bits_per_involved"], String(format: "%.6f", product / lookups))
        let best = try XCTUnwrap(separate.logLinearBits.max())
        XCTAssertEqual(row["best_loglinear_bits_per_involved"], String(format: "%.6f", best / lookups))
        let a = try XCTUnwrap(row["best_loglinear_a"].flatMap(Double.init))
        let b = try XCTUnwrap(row["best_loglinear_b"].flatMap(Double.init))
        XCTAssertEqual(separate.logLinearBits[EngramTableCombination.gridIndex(a: a, b: b)], best)
        XCTAssertTrue(EngramRelevanceCSV.heldOut(s).contains("\npawn_window5x5@patch3x3_window,15,"))

        // e2's joint key only (its 3×3 patch, holding queen, king and bishop, occurs at no other square).
        let one = try fixture(jointSquares: [12]).scorer
        XCTAssertEqual(one.matched[2]?.lookups, 1)
        XCTAssertEqual(one.separate[0].lookups, 1)
        XCTAssertEqual(one.tallies[3].lookups, involvedWindows, "the window stream is still scored on all its lookups")
    }

    /// No matched lookup: the row reports the count and no scores or winner.
    func testSeparateCSVWithoutMatchedLookups() throws {
        let none = try fixture(jointSquares: []).scorer
        XCTAssertEqual(none.separate[0].lookups, 0)
        let row = try csvRow(EngramRelevanceCSV.heldOutSeparate(none))
        XCTAssertEqual(row["matched_lookups"], "0")
        XCTAssertEqual(row["best_loglinear_a"], "")
        XCTAssertEqual(row["patch_bits_per_involved"], "")
        XCTAssertEqual(row["best_loglinear_selection"], "no matched lookups")
    }

    /// The one data row of a header + row CSV, by column name.
    private func csvRow(_ text: String) throws -> [String: String] {
        let lines = text.split(separator: "\n", omittingEmptySubsequences: true)
        XCTAssertEqual(lines.count, 2)
        let header = lines[0].split(separator: ",", omittingEmptySubsequences: false).map(String.init)
        let values = try XCTUnwrap(lines.last).split(separator: ",", omittingEmptySubsequences: false).map(String.init)
        XCTAssertEqual(header.count, values.count)
        return Dictionary(uniqueKeysWithValues: zip(header, values))
    }
}
