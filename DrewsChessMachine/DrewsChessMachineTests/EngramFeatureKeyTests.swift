import XCTest
@testable import DrewsChessMachine

/// The Engram 3×3-family key packers and the counter's statistics
/// (`documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`). Positions
/// go through the real input encoder, so the perspective tested is the one
/// the analysis reads.
final class EngramFeatureKeyTests: XCTestCase {

    private func codes(_ fen: String, encoding: InputEncoding = .basic25) throws -> EngramSquareCodes {
        let planes = BoardEncoder.encode(try FENParser.parse(fen), encoding: encoding)
        return planes.withUnsafeBufferPointer { EngramSquareCodes(encodedPosition: $0.baseAddress!) }
    }

    private func allKeys(_ c: EngramSquareCodes) -> [[UInt64]] {
        EngramFeatureVariant.allCases.map { variant in (0..<64).map { variant.key(c, square: $0) } }
    }

    func testStartingPositionCodesInTheMoversFrame() throws {
        let c = try codes("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        // Rank 0 is the mover's back rank: my R N B Q K B N R = 4 2 3 5 6 3 2 4.
        XCTAssertEqual((0..<8).map { c.code(rank: 0, file: $0) }, [4, 2, 3, 5, 6, 3, 2, 4])
        XCTAssertEqual((0..<8).map { c.code(rank: 1, file: $0) }, Array(repeating: 1, count: 8))
        XCTAssertEqual((0..<8).map { c.code(rank: 3, file: $0) }, Array(repeating: 0, count: 8))
        XCTAssertEqual((0..<8).map { c.code(rank: 6, file: $0) }, Array(repeating: 7, count: 8))
        XCTAssertEqual((0..<8).map { c.code(rank: 7, file: $0) }, [10, 8, 9, 11, 12, 9, 8, 10])
        XCTAssertEqual(c.code(rank: -1, file: 0), EngramSquareCodes.offBoard)
        XCTAssertEqual(c.code(rank: 0, file: 8), EngramSquareCodes.offBoard)
    }

    /// Black to move sees the board rank-mirrored with colors swapped and
    /// files unchanged (decision D1), so a position and its color mirror with
    /// the other side to move give identical codes and keys.
    func testColorMirrorWithTheOtherSideToMoveGivesTheSameKeys() throws {
        let white = try codes("4k3/8/2n5/8/3Q4/8/1P6/R3K2N w - - 0 1")
        let black = try codes("r3k2n/1p6/8/3q4/8/2N5/8/4K3 b - - 0 1")
        XCTAssertEqual(white, black)
        XCTAssertEqual(allKeys(white), allKeys(black))
        // And it is not the same as the unmirrored position with black to move.
        let other = try codes("4k3/8/2n5/8/3Q4/8/1P6/R3K2N b - - 0 1")
        XCTAssertNotEqual(white, other)
    }

    func testCornerAndEdgeWindowsPadWithOffBoard() throws {
        let c = try codes("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        let off = EngramSquareCodes.offBoard
        // a1 (square 0): slots (dr + 1) × 3 + (df + 1).
        XCTAssertEqual(EngramFeatureVariant.patch3x3.decode(EngramFeatureVariant.patch3x3.key(c, square: 0)).slots,
                       [off, off, off, off, 4, 2, off, 1, 1])
        // h8 (square 63).
        XCTAssertEqual(EngramFeatureVariant.patch3x3.decode(EngramFeatureVariant.patch3x3.key(c, square: 63)).slots,
                       [7, 7, off, 8, 10, off, off, off, off])
        // e4 (square 28), mid-board: all empty but nothing off the board.
        XCTAssertEqual(EngramFeatureVariant.patch3x3.decode(EngramFeatureVariant.patch3x3.key(c, square: 28)).slots,
                       Array(repeating: 0, count: 9))
        XCTAssertEqual(EngramFeatureVariant.patch3x3.readable(EngramFeatureVariant.patch3x3.key(c, square: 0)),
                       "#PP/#RN/###")
    }

    func testBitLayoutAndDecodeRoundTrip() throws {
        XCTAssertEqual(EngramFeatureVariant.maximumPatch, 20_661_046_783)
        XCTAssertLessThan(EngramFeatureVariant.maximumPatch, UInt64(1) << 35)
        let c = try codes("r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 3 8")
        for square in 0..<64 {
            let patch = EngramFeatureVariant.patch(c, rank: square / 8, file: square % 8)
            var expectedSlots: [UInt8] = []
            for dr in -1...1 { for df in -1...1 { expectedSlots.append(c.code(rank: square / 8 + dr, file: square % 8 + df)) } }
            for variant in EngramFeatureVariant.allCases {
                let key = variant.key(c, square: square)
                XCTAssertEqual(key, variant.key(patch: patch, square: square))
                XCTAssertLessThan(key, UInt64(1) << UInt64(variant.keyBits), "\(variant) key fits its bits")
                let decoded = variant.decode(key)
                XCTAssertEqual(decoded.slots, expectedSlots, "\(variant) square \(square)")
                XCTAssertEqual(key & ((UInt64(1) << 35) - 1), patch)
                switch variant {
                case .patch3x3: XCTAssertEqual(decoded, .init(slots: expectedSlots))
                case .patch3x3Rank: XCTAssertEqual(decoded.rank, square / 8)
                case .patch3x3File: XCTAssertEqual(decoded.file, square % 8)
                case .patch3x3Square: XCTAssertEqual(decoded.square, square)
                }
            }
        }
    }

    /// The same patch at two squares of one rank shares a `+rank` key but
    /// not a `+square` key.
    func testCentreCoordinateSeparatesOnlyWhatItCarries() throws {
        let c = try codes("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
        // c4 and f4 (squares 26 and 29): both empty windows.
        XCTAssertEqual(EngramFeatureVariant.patch3x3.key(c, square: 26), EngramFeatureVariant.patch3x3.key(c, square: 29))
        XCTAssertEqual(EngramFeatureVariant.patch3x3Rank.key(c, square: 26), EngramFeatureVariant.patch3x3Rank.key(c, square: 29))
        XCTAssertNotEqual(EngramFeatureVariant.patch3x3File.key(c, square: 26), EngramFeatureVariant.patch3x3File.key(c, square: 29))
        XCTAssertNotEqual(EngramFeatureVariant.patch3x3Square.key(c, square: 26), EngramFeatureVariant.patch3x3Square.key(c, square: 29))
    }

    func testCounterStatisticsAddUp() throws {
        let counter = EngramFrequencyCounter(sets: EngramFeatureSet.allCases)
        let start = try codes("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        let other = try codes("4k3/8/2n5/8/3Q4/8/1P6/R3K2N w - - 0 1")
        counter.count(start, outcome: 1)
        counter.count(start, outcome: 0)
        counter.count(other, outcome: -1)
        XCTAssertEqual(counter.positions, 3)
        for (index, variant) in counter.sets.enumerated() {
            let s = EngramVariantStatistics(variant: variant, counts: counter.counts(at: index))
            XCTAssertEqual(s.lookups, 3 * variant.keysPerPosition)
            XCTAssertEqual(s.histogram.reduce(0) { $0 + $1.occurrences }, s.lookups)
            XCTAssertEqual(s.histogram.reduce(0) { $0 + $1.patterns }, s.distinct)
            XCTAssertEqual(s.coverage.first?.share, 1.0)
            XCTAssertEqual(s.topPatterns.reduce(0) { $0 + $1.count }, s.lookups, "fewer than 1,000 patterns: all dumped")
            XCTAssertEqual(s.topPatterns.map(\.count), s.topPatterns.map(\.count).sorted(by: >))
            XCTAssertLessThanOrEqual(s.patternsForCoverage.last?.patterns ?? .max, s.distinct)
            XCTAssertEqual(s.topMass.first?.share, 1.0)
        }
    }

    func testGrowthCountsNewAndCrossingPatterns() {
        let before: [UInt64: UInt32] = [1: 1, 2: 5, 3: 200]
        let now: [UInt64: UInt32] = [1: 3, 2: 12, 3: 400, 4: 2, 5: 150]
        let g = EngramVariantGrowth(variant: .patch3x3, before: before, now: now)
        XCTAssertEqual(g.rows, [
            .init(threshold: 2, atLeastNow: 5, unseenBefore: 2, belowBefore: 3),
            .init(threshold: 10, atLeastNow: 3, unseenBefore: 1, belowBefore: 2),
            .init(threshold: 100, atLeastNow: 2, unseenBefore: 1, belowBefore: 1),
        ])
    }

    func testPatternsForCoverageIsTheFewestMostFrequent() {
        // 10 lookups: one pattern seen 6 times, two seen 2.
        let s = EngramVariantStatistics(variant: .patch3x3, counts: [7: 6, 8: 2, 9: 2])
        XCTAssertEqual(s.lookups, 10)
        XCTAssertEqual(s.patternsForCoverage.map(\.patterns), [1, 2, 3, 3])   // 50%, 80%, 90%, 95%
        XCTAssertEqual(s.topPatterns.map(\.key), [7, 8, 9], "ties by ascending key")
        XCTAssertEqual(s.coverage.map(\.share), [1.0, 1.0, 0.6, 0.0, 0.0, 0.0])
    }

    // MARK: Relevance measures

    func testPieceCountOfAKey() throws {
        let c = try codes("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        XCTAssertEqual(EngramFeatureVariant.pieceCount(ofKey: EngramFeatureVariant.patch3x3.key(c, square: 0)), 4)
        XCTAssertEqual(EngramFeatureVariant.pieceCount(ofKey: EngramFeatureVariant.patch3x3Square.key(c, square: 9)), 6)
        XCTAssertEqual(EngramFeatureVariant.pieceCount(ofKey: EngramFeatureVariant.patch3x3.key(c, square: 28)), 0)
    }

    func testCounterKeepsOutcomeAndSquareTotals() throws {
        let counter = EngramFrequencyCounter(sets: EngramFeatureSet.allCases)
        let start = try codes("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        counter.count(start, outcome: 1)
        counter.count(start, outcome: -1)
        counter.count(start, outcome: 1)
        XCTAssertEqual(counter.outcomeSum, 1)
        XCTAssertEqual(counter.decisivePositions, 3)
        XCTAssertEqual(counter.squareCodeCounts[4][6], 3, "my king on e1 in every position")
        XCTAssertEqual(counter.squareCodeCounts[28][0], 3)
        let tally = counter.tallies[counter.index(of: .patch3x3)][EngramFeatureVariant.patch3x3.key(start, square: 0)]
        XCTAssertEqual(tally, EngramKeyTally(count: 3, outcomeSum: 1, decisive: 3), "outcomes +1, -1, +1: all decisive")
    }

    /// The policy index is in the mover's (encoder) frame, so white's e2–e4
    /// and black's e7–e5 are the same plan move: rank 1 → rank 3 on file e.
    func testPolicyIndexDecodesToPlanSquaresInTheMoversFrame() {
        let whiteMove = ChessMove(fromRow: 6, fromCol: 4, toRow: 4, toCol: 4, promotion: nil)
        let blackMove = ChessMove(fromRow: 1, fromCol: 4, toRow: 3, toCol: 4, promotion: nil)
        let w = EngramMoveCode.planSquares(ofPolicyIndex: PolicyEncoding.policyIndex(whiteMove, currentPlayer: .white))
        let b = EngramMoveCode.planSquares(ofPolicyIndex: PolicyEncoding.policyIndex(blackMove, currentPlayer: .black))
        XCTAssertEqual(w.from, 12); XCTAssertEqual(w.to, 28)
        XCTAssertEqual(b.from, 12); XCTAssertEqual(b.to, 28)
        let knight = ChessMove(fromRow: 7, fromCol: 6, toRow: 5, toCol: 5, promotion: nil)   // Ng1–f3
        let k = EngramMoveCode.planSquares(ofPolicyIndex: PolicyEncoding.policyIndex(knight, currentPlayer: .white))
        XCTAssertEqual(k.from, 6); XCTAssertEqual(k.to, 21)
    }

    func testMoveCodeRelativeToTheWindow() {
        // e2 (12) → e4 (28) seen from the window centred on e2: starts at the centre, +2 ranks.
        let fromCentre = EngramMoveCode.code(from: 12, to: 28, center: 12)
        XCTAssertEqual(fromCentre.map(EngramMoveCode.describe), "(0,0)→(+2,0)")
        // Window centred on e4 (28): the move enters at the centre.
        XCTAssertEqual(EngramMoveCode.code(from: 12, to: 28, center: 28).map(EngramMoveCode.describe), "enters (0,0)")
        // Window centred on d3 (19): e2 is its lower-right square.
        XCTAssertEqual(EngramMoveCode.code(from: 12, to: 28, center: 19).map(EngramMoveCode.describe), "(-1,+1)→(+1,+1)")
        // Window centred on a8 (56): not involved.
        XCTAssertNil(EngramMoveCode.code(from: 12, to: 28, center: 56))
        // Every from-window code is below the entering codes.
        XCTAssertLessThan(EngramMoveCode.code(from: 63, to: 0, center: 63) ?? .max, EngramMoveCode.enteringBase)
    }

    func testOutcomeSignalDeviationAndStrength() {
        // 400 positions, mean z 0.1 (score 0.55); z² sum 200 (σ_z = √(0.5 − 0.01) = 0.7).
        let tallies: [UInt64: EngramKeyTally] = [
            1: EngramKeyTally(count: 100, outcomeSum: 60),   // mean z 0.6: score 0.8, +0.25
            2: EngramKeyTally(count: 100, outcomeSum: -40),  // mean z −0.4: score 0.3, −0.25
            3: EngramKeyTally(count: 400, outcomeSum: 40),   // at the baseline
            4: EngramKeyTally(count: 99, outcomeSum: 99),    // below the minimum count
        ]
        let s = EngramOutcomeSignal(variant: .patch3x3, tallies: tallies, positions: 400, outcomeSum: 40, decisivePositions: 200)
        XCTAssertEqual(s.baselineScore, 0.55, accuracy: 1e-12)
        XCTAssertEqual(s.sigmaZ, 0.49.squareRoot(), accuracy: 1e-12)
        XCTAssertEqual(s.eligiblePatterns, 3)
        XCTAssertEqual(s.top.map(\.key), [1, 2, 3], "equal |strength| ties by key; the baseline pattern last")
        XCTAssertEqual(s.top[0].deviation, 0.25, accuracy: 1e-12)
        XCTAssertEqual(s.top[1].deviation, -0.25, accuracy: 1e-12)
        XCTAssertEqual(s.top[0].strength, 0.5 / (0.7 / 10), accuracy: 1e-9)
        XCTAssertEqual(s.weightedMeanAbsDeviation, (100 * 0.25 + 100 * 0.25) / 600, accuracy: 1e-12)
        // All lookups (eligible or not) = 699; one pattern each way past ±0.05.
        XCTAssertEqual(s.winningLookupShare, 100.0 / 699, accuracy: 1e-12)
        XCTAssertEqual(s.losingLookupShare, 100.0 / 699, accuracy: 1e-12)
        XCTAssertEqual(s.meanPositiveDeviation, 0.25, accuracy: 1e-12)
        XCTAssertEqual(s.meanNegativeDeviation, -0.25, accuracy: 1e-12, "the baseline pattern counts on neither side")
    }

    func testLiftExpectedCountUsesEachSquaresOwnFrequency() throws {
        let counter = EngramFrequencyCounter(sets: EngramFeatureSet.allCases)
        let start = try codes("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        let open = try codes("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
        counter.count(start, outcome: 0)
        counter.count(start, outcome: 0)
        counter.count(open, outcome: 0)
        counter.count(open, outcome: 0)
        // a1's window (all squares identical in both positions): expected = 4 × 1 = 4, lift 1.
        let a1 = EngramFeatureVariant.patch3x3Square.key(start, square: 0)
        XCTAssertEqual(EngramCooccurrenceLift.expectedCount(of: .patch3x3Square, key: a1, squareCodeCounts: counter.squareCodeCounts, positions: 4), 4,
                       accuracy: 1e-12)
        // e7's window (plan square 52 = rank 6 × 8 + file 4) in the start position: its centre holds their pawn there, but in
        // `open` (black to move, so the mover's frame is black's) the opponent's e-pawn has left that
        // square; every other square of the window matches. Expected = 4 × ½ = 2.
        let e7 = EngramFeatureVariant.patch3x3Square.key(start, square: 52)
        XCTAssertEqual(EngramCooccurrenceLift.expectedCount(of: .patch3x3Square, key: e7, squareCodeCounts: counter.squareCodeCounts, positions: 4), 2,
                       accuracy: 1e-12)
        // The plain patch sums over all 64 centres: a1's corner window fits only at a1 (off-board slots
        // must line up with the edge), and e7's pieces (their q, k, b over their pawns) occur together
        // only around e7 in these positions, so both expected counts are unchanged.
        let a1Plain = EngramFeatureVariant.patch3x3.key(start, square: 0)
        XCTAssertEqual(EngramCooccurrenceLift.expectedCount(of: .patch3x3, key: a1Plain, squareCodeCounts: counter.squareCodeCounts,
                                                            positions: 4), 4, accuracy: 1e-12)
        let e7Plain = EngramFeatureVariant.patch3x3.key(start, square: 52)
        XCTAssertEqual(EngramCooccurrenceLift.expectedCount(of: .patch3x3, key: e7Plain, squareCodeCounts: counter.squareCodeCounts,
                                                            positions: 4), 2, accuracy: 1e-12)
        // An empty window fits at many centres: its expected count sums them.
        let empty = EngramFeatureVariant.patch3x3.key(start, square: 28)
        let rank3 = EngramFeatureVariant.patch3x3Rank.key(start, square: 28)
        let plainExpected = EngramCooccurrenceLift.expectedCount(of: .patch3x3, key: empty, squareCodeCounts: counter.squareCodeCounts,
                                                                 positions: 4)
        let rankExpected = EngramCooccurrenceLift.expectedCount(of: .patch3x3Rank, key: rank3, squareCodeCounts: counter.squareCodeCounts,
                                                                positions: 4)
        XCTAssertGreaterThan(plainExpected, rankExpected)
        XCTAssertGreaterThan(rankExpected, 4, "several centres on rank 3 have an empty window in both positions")
    }

    func testMoveSignalEntropies() {
        var predictable = EngramMoveCounter.Tally()
        for _ in 0..<150 { predictable.record(7) }
        for _ in 0..<50 { predictable.record(nil) }
        var mixed = EngramMoveCounter.Tally()
        for i in 0..<200 { mixed.record(i % 2 == 0 ? 1 : 2) }
        let m = EngramMoveSignal(variant: .patch3x3, tallies: [10: predictable, 11: mixed])
        XCTAssertEqual(m.lookups, 400)
        XCTAssertEqual(m.involved, 350)
        XCTAssertEqual(m.conditionalEntropyBits, (150 * 0 + 200 * 1) / 350, accuracy: 1e-12)
        let p7 = 150.0 / 350, p12 = 100.0 / 350
        XCTAssertEqual(m.moveEntropyBits, -(p7 * log2(p7) + 2 * p12 * log2(p12)), accuracy: 1e-12)
        XCTAssertEqual(m.mostPredictable.map(\.key), [10, 11])
        XCTAssertEqual(m.mostPredictable[0].topMoveShare, 1.0)
        XCTAssertEqual(m.mostPredictable[0].involvementRate, 0.75)
        XCTAssertEqual(m.mostInvolved.map(\.key), [11, 10])
    }

    // MARK: The other six feature sets

    private let startFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

    private func keys(_ set: EngramFeatureSet, _ c: EngramSquareCodes) -> [(UInt64, Int)] {
        var out: [(UInt64, Int)] = []
        set.forEachKey(c) { out.append(($0, $1)) }
        return out
    }

    func testEverySetKeepsItsKeyCountAndBitWidth() throws {
        for fen in [startFEN, "4k3/8/2n5/8/3Q4/8/1P6/R3K2N w - - 0 1", "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 3 8"] {
            let c = try codes(fen)
            for set in EngramFeatureSet.allCases {
                let k = keys(set, c)
                XCTAssertEqual(k.count, set.keysPerPosition, "\(set)")
                for (key, region) in k {
                    XCTAssertLessThan(key, UInt64(1) << UInt64(set.keyBits), "\(set) key fits its bits")
                    if set == .material { XCTAssertEqual(region, -1) } else { XCTAssertTrue(set.regions.indices.contains(region), "\(set)") }
                }
            }
        }
    }

    func testEverySetIsTheSameForAColorMirrorWithTheOtherSideToMove() throws {
        let white = try codes("4k3/8/2n5/8/3Q4/8/1P6/R3K2N w - - 0 1")
        let black = try codes("r3k2n/1p6/8/3q4/8/2N5/8/4K3 b - - 0 1")
        for set in EngramFeatureSet.allCases {
            XCTAssertEqual(keys(set, white).map(\.0), keys(set, black).map(\.0), "\(set)")
            XCTAssertEqual(keys(set, white).map(\.1), keys(set, black).map(\.1), "\(set)")
        }
    }

    func testPawnWindowAndPawnFiles() throws {
        let c = try codes(startFEN)
        let window = EngramFeatureSet.pawnWindowKey(c, centre: 12)   // e2
        XCTAssertEqual(EngramFeatureSet.pawnWindow5x5.readable(window), "...../...../PPPPP/...../#####")
        XCTAssertEqual(EngramFeatureSet.pawnWindow5x5.pieceCount(ofKey: window), 5)
        let aFile = EngramFeatureSet.pawnFilesKey(c, file: 0)
        XCTAssertEqual(EngramFeatureSet.pawnFiles.readable(aFile), "#pp/#../#../#../#../#PP file=0")
        XCTAssertEqual(EngramFeatureSet.pawnFiles.pieceCount(ofKey: aFile), 4)
        XCTAssertEqual(aFile >> 36, 0)
        XCTAssertEqual(EngramFeatureSet.pawnFilesKey(c, file: 5) >> 36, 5)
        // Region: files e–g, plan ranks 1–6.
        let region = EngramFeatureSet.pawnFiles.regions[5]
        XCTAssertTrue(region.contains(1 * 8 + 4)); XCTAssertTrue(region.contains(6 * 8 + 6))
        XCTAssertFalse(region.contains(0 * 8 + 5)); XCTAssertFalse(region.contains(3 * 8 + 3))
    }

    func testRays() throws {
        let c = try codes(startFEN)
        XCTAssertEqual(EngramLines.count, 46)
        XCTAssertEqual(EngramFeatureSet.rays.readable(EngramFeatureSet.rayKey(c, line: 0)), "RNBQKBNR rank=0")
        XCTAssertEqual(EngramFeatureSet.rays.readable(EngramFeatureSet.rayKey(c, line: 3)), "- rank=3")
        XCTAssertEqual(EngramFeatureSet.rays.readable(EngramFeatureSet.rayKey(c, line: 8 + 4)), "KPpk file=4")
        XCTAssertEqual(EngramFeatureSet.rays.readable(EngramFeatureSet.rayKey(c, line: 16 + 7)), "RPpr diag=7")
        XCTAssertEqual(EngramFeatureSet.rays.readable(EngramFeatureSet.rayKey(c, line: 31 + 7)), "RPpr anti=7")
        XCTAssertEqual(EngramFeatureSet.rays.pieceCount(ofKey: EngramFeatureSet.rayKey(c, line: 0)), 8)
        // Corner diagonals have one square; every square lies on 4 lines.
        XCTAssertEqual(EngramLines.all[16].squares, [7])
        for square in 0..<64 {
            XCTAssertEqual(EngramLines.all.filter { $0.squares.contains(square) }.count, 4)
        }
    }

    func testKingZoneMaterialAndKnightSquares() throws {
        let c = try codes(startFEN)
        let k = keys(.kingZone, c)
        XCTAssertEqual(k.map(\.1), [4, 60])
        XCTAssertEqual(EngramFeatureSet.kingZone.readable(k[0].0), "PPP/QKB/### king=4 mine")
        XCTAssertEqual(EngramFeatureSet.kingZone.readable(k[1].0), "###/qkb/ppp king=60 theirs")
        XCTAssertEqual(EngramFeatureSet.material.readable(EngramFeatureSet.materialKey(c)), "P8 N2 B2 R2 Q1 | p8 n2 b2 r2 q1")
        let fewer = try codes("4k3/8/2n5/8/3Q4/8/1P6/R3K2N w - - 0 1")
        XCTAssertEqual(EngramFeatureSet.material.readable(EngramFeatureSet.materialKey(fewer)), "P1 N1 B0 R1 Q1 | p0 n1 b0 r0 q0")
        XCTAssertEqual(EngramFeatureSet.material.pieceCount(ofKey: EngramFeatureSet.materialKey(fewer)), 5)
        let g1 = EngramFeatureSet.knightKey(c, centre: 6)
        XCTAssertEqual(EngramFeatureSet.knightSquares.readable(g1), "-.-.-/P---#/--o--/#---#/-#-#-")
        XCTAssertEqual(EngramFeatureSet.knightSquares.pieceCount(ofKey: g1), 1)
        XCTAssertFalse(EngramFeatureSet.knightSquares.regions[6].contains(6), "a knight key does not read its centre")
    }

    func testMoveCodeOverRegions() {
        // Ng1–f3 (6 → 21): seen from g1's knight region it enters at (+2,-1); g1's 3×3 window sees it start at the centre.
        XCTAssertEqual(EngramMoveCode.code(from: 6, to: 21, region: EngramFeatureSet.knightSquares.regions[6]).map(EngramMoveCode.describe),
                       "enters (+2,-1)")
        XCTAssertEqual(EngramMoveCode.code(from: 6, to: 21, center: 6).map(EngramMoveCode.describe), "(0,0)→(+2,-1)")
        // e2–e4 along the e-file ray (anchor e1): starts one rank up, ends three up.
        XCTAssertEqual(EngramMoveCode.code(from: 12, to: 28, region: EngramFeatureSet.rays.regions[8 + 4]).map(EngramMoveCode.describe),
                       "(+1,0)→(+3,0)")
        XCTAssertNil(EngramMoveCode.code(from: 12, to: 28, region: EngramFeatureSet.rays.regions[0]))
        XCTAssertTrue(EngramFeatureSet.material.regions.isEmpty)
    }

    func testSetListParsing() {
        XCTAssertEqual(EngramFeatureSet.parseList("all"), EngramFeatureSet.allCases)
        XCTAssertEqual(EngramFeatureSet.parseList("rays,material"), [.rays, .material])
        XCTAssertNil(EngramFeatureSet.parseList("rays,rays"))
        XCTAssertNil(EngramFeatureSet.parseList("rays,bogus"))
        XCTAssertNil(EngramFeatureSet.parseList(""))
    }

    // MARK: Impact

    func testImpactBitsRankingAndRowsNeeded() {
        // 400 positions: 150 wins, 200 draws, 50 losses for the side to move (reference 0.375 / 0.5 / 0.125).
        let a = EngramKeyTally(count: 200, outcomeSum: 100, decisive: 200)   // 150 W, 0 D, 50 L: KL = 1 bit
        let b = EngramKeyTally(count: 200, outcomeSum: 0, decisive: 0)       // all draws: KL = 1 bit
        let rare = EngramKeyTally(count: 99, outcomeSum: 99, decisive: 99)   // below the minimum count
        XCTAssertTrue(a.results == (150, 0, 50))
        let correction = 1 / (2 * log(2.0))
        let outcomeOnly = EngramImpact(tallies: [1: a, 2: b, 3: rare], moves: nil, choices: nil,
                                       positions: 400, outcomeSum: 100, decisivePositions: 200)
        XCTAssertEqual(outcomeOnly.ranked.map(\.key), [2, 1], "all-draw pattern: 200 bits, no correction (one outcome)")
        XCTAssertEqual(outcomeOnly.ranked[0].outcomeBits, 200, accuracy: 1e-9)
        XCTAssertEqual(outcomeOnly.ranked[1].outcomeBits, 200 - correction, accuracy: 1e-9)
        XCTAssertEqual(outcomeOnly.lookups, 499)
        XCTAssertEqual(outcomeOnly.rowsForShare.map(\.rows), [1, 2, 2, 2])

        // Moves: marginal over involved lookups {1: 300, 2: 100}.
        var movesA = EngramMoveCounter.Tally(); for _ in 0..<200 { movesA.record(1) }
        var movesB = EngramMoveCounter.Tally(); for i in 0..<200 { movesB.record(i % 2 == 0 ? 1 : 2) }
        let withMoves = EngramImpact(tallies: [1: a, 2: b], moves: [1: movesA, 2: movesB], choices: nil,
                                     positions: 400, outcomeSum: 100, decisivePositions: 200)
        let rowA = withMoves.ranked.first { $0.key == 1 }, rowB = withMoves.ranked.first { $0.key == 2 }
        XCTAssertEqual(rowA?.moveBits ?? -1, 200 * log2(1 / 0.75), accuracy: 1e-9)
        XCTAssertEqual(rowB?.moveBits ?? -1, 200 * (0.5 * log2(0.5 / 0.75) + 0.5 * log2(0.5 / 0.25)) - correction, accuracy: 1e-9)
        XCTAssertEqual(withMoves.involvedLookups, 400)
        // Without a choice pass, impact = outcome only (choice bits 0); the total sums positive impacts.
        XCTAssertEqual(withMoves.totalBits, withMoves.ranked.reduce(0) { $0 + max(0, $1.impactBits) }, accuracy: 1e-9)
        XCTAssertEqual(withMoves.totalChoiceBits, 0)

        // A pattern exactly at the reference carries nothing.
        let flat = EngramKeyTally(count: 400, outcomeSum: 100, decisive: 200)
        let none = EngramImpact(tallies: [9: flat], moves: nil, choices: nil, positions: 400, outcomeSum: 100, decisivePositions: 200)
        XCTAssertEqual(none.ranked[0].impactBits, 0, accuracy: 1e-9)
    }

    // MARK: Legality baseline and overlap

    func testChoiceBitsAgainstAUniformLegalPick() {
        // Pattern distribution {A: 3, B: 1}; legal codes {A, B, C}: p_L(A) = 0.75, uniform 1/3.
        XCTAssertEqual(EngramLegality.choiceBits(played: 1, legalCodes: [1, 2, 3], distribution: [1: 3, 2: 1]),
                       log2(0.75) + log2(3), accuracy: 1e-12)
        // Only one legal move: nothing left to choose, 0 bits.
        XCTAssertEqual(EngramLegality.choiceBits(played: 1, legalCodes: [1], distribution: [1: 3, 2: 1]), 0, accuracy: 1e-12)
        // A code the pattern never saw does not take mass.
        XCTAssertEqual(EngramLegality.choiceBits(played: 2, legalCodes: [2, 9], distribution: [1: 3, 2: 1]), log2(2), accuracy: 1e-12)
    }

    func testLegalMovesInThePlanFrame() throws {
        for fen in [startFEN, "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"] {
            let planes = BoardEncoder.encode(try FENParser.parse(fen), encoding: .basic25)
            let moves = planes.withUnsafeBufferPointer { EngramLegality.planMoves(encodedPosition: $0.baseAddress!) }
            XCTAssertEqual(moves.count, 20, fen)
            XCTAssertTrue(moves.contains { $0.from == 12 && $0.to == 28 }, "e-pawn two squares, mover's frame")
            XCTAssertTrue(moves.contains { $0.from == 6 && $0.to == 21 }, "g-knight to f3, mover's frame")
        }
    }

    func testJointKeysAreDenseAndRepeatable() throws {
        let c = try codes(startFEN)
        let joint = EngramJointKeys(other: .pawnWindow5x5)
        joint.count(c, outcome: 1)
        let distinct = joint.pairs.count
        joint.count(c, outcome: -1)
        XCTAssertEqual(joint.pairs.count, distinct, "the same position adds no new pairs")
        XCTAssertEqual(joint.tallies.values.reduce(0) { $0 + Int($1.count) }, 128)
        var seen: [(UInt64, Int)] = []
        joint.stream().forEachKey(c) { seen.append(($0, $1)) }
        XCTAssertEqual(seen.count, 64)
        XCTAssertEqual(seen.map(\.1), Array(0..<64))
        XCTAssertEqual(Set(seen.map(\.0)).count, distinct)
        XCTAssertEqual(joint.name, "patch3x3+pawn_window5x5")
        let counter = EngramFrequencyCounter(sets: [.patch3x3, .pawnWindow5x5, .rays])
        XCTAssertEqual(counter.joints.map(\.name), ["patch3x3+pawn_window5x5"])
        XCTAssertTrue(EngramFrequencyCounter(sets: [.pawnWindow5x5]).joints.isEmpty, "no joint without the patch")
    }

    func testImpactRanksByChoicePlusOutcome() {
        let flat = EngramKeyTally(count: 200, outcomeSum: 50, decisive: 100)   // 75 W, 100 D, 25 L: the reference
        var moves = EngramMoveCounter.Tally(); for _ in 0..<200 { moves.record(1) }
        // Key 1: move bits but no choice beyond legality; key 2: same moves, strong choice.
        let choiceNone = EngramChoiceCounter.Tally(lookups: 200, bits: 0)
        let choiceStrong = EngramChoiceCounter.Tally(lookups: 200, bits: 300)
        var spread = EngramMoveCounter.Tally(); for i in 0..<200 { spread.record(i % 2 == 0 ? 2 : 3) }
        let impact = EngramImpact(tallies: [1: flat, 2: flat, 3: flat], moves: [1: moves, 2: moves, 3: spread],
                                  choices: [1: choiceNone, 2: choiceStrong, 3: EngramChoiceCounter.Tally(lookups: 200, bits: 0)],
                                  positions: 400, outcomeSum: 100, decisivePositions: 200)
        XCTAssertEqual(impact.ranked.first?.key, 2)
        XCTAssertEqual(impact.ranked.first?.choiceBits ?? 0, 300, accuracy: 1e-9, "one code: no correction")
        let row1 = impact.ranked.first { $0.key == 1 }
        XCTAssertEqual(row1?.legalityBits ?? -1, row1?.moveBits ?? -2, accuracy: 1e-9, "all of key 1's move bits are legality")
        XCTAssertEqual(impact.totalChoiceBits, 300 - 1 / (2 * log(2.0)), accuracy: 1e-9, "key 3: two codes, corrected below 0")
    }

    // MARK: Held-out scoring and matched overlap (fifth pass)

    func testHeldOutChoiceBits() {
        let kt = EngramHeldOutScorer.pseudocount
        // No fit counts: the pseudocounts alone are uniform over L, so 0 bits.
        XCTAssertEqual(EngramLegality.heldOutChoiceBits(played: 1, legalCodes: [1, 2, 3], distribution: nil, pseudocount: kt),
                       0, accuracy: 1e-12)
        XCTAssertEqual(EngramLegality.heldOutChoiceBits(played: 1, legalCodes: [1, 2, 3], distribution: [9: 5], pseudocount: kt),
                       0, accuracy: 1e-12, "fit mass only outside L is no mass")
        // Fit {A: 3, B: 1}, L = {A, B, C}: p(A) = 3.5 / 5.5.
        XCTAssertEqual(EngramLegality.heldOutChoiceBits(played: 1, legalCodes: [1, 2, 3], distribution: [1: 3, 2: 1], pseudocount: kt),
                       log2(3.5 / 5.5) + log2(3), accuracy: 1e-12)
        // A played move the fit half never saw keeps the pseudocount's share and scores below uniform.
        let unseen = EngramLegality.heldOutChoiceBits(played: 3, legalCodes: [1, 2, 3], distribution: [1: 3, 2: 1], pseudocount: kt)
        XCTAssertEqual(unseen, log2(0.5 / 5.5) + log2(3), accuracy: 1e-12)
        XCTAssertLessThan(unseen, 0)
        // A code outside L takes no mass: p(A) = 3.5 / (3 + 2 · 0.5).
        XCTAssertEqual(EngramLegality.heldOutChoiceBits(played: 1, legalCodes: [1, 2], distribution: [1: 3, 9: 100], pseudocount: kt),
                       log2(3.5 / 4) + 1, accuracy: 1e-12)
    }

    func testLegalCodesAddThePlayedMoveOnlyWhenMissing() throws {
        let region = EngramFeatureSet.patch3x3.regions[12]
        let legal = [(from: 12, to: 28), (from: 12, to: 20), (from: 1, to: 16)]
        let e2e4 = try XCTUnwrap(EngramMoveCode.code(from: 12, to: 28, region: region))
        let present = EngramLegality.legalCodes(legal, region: region, playedCode: e2e4)
        XCTAssertTrue(present.playedWasLegal)
        XCTAssertEqual(present.codes.count, 2, "Nb1–a3 does not touch the e2 window")
        let e2e5 = try XCTUnwrap(EngramMoveCode.code(from: 12, to: 36, region: region))
        let missing = EngramLegality.legalCodes(legal, region: region, playedCode: e2e5)
        XCTAssertFalse(missing.playedWasLegal)
        XCTAssertEqual(missing.codes, present.codes + [e2e5])
    }

    /// The matched overlap scores the patch on exactly the lookups where the
    /// comparison key is eligible and involved: all of them when every key is
    /// eligible, only those squares otherwise.
    func testHeldOutMatchedOverlapUsesTheComparisonsLookups() throws {
        let c = try codes(startFEN)
        let planes = BoardEncoder.encode(try FENParser.parse(startFEN), encoding: .basic25)
        let legal = planes.withUnsafeBufferPointer { EngramLegality.planMoves(encodedPosition: $0.baseAddress!) }
        let e2e4 = PolicyEncoding.policyIndex(ChessMove(fromRow: 6, fromCol: 4, toRow: 4, toCol: 4, promotion: nil),
                                              currentPlayer: .white)
        let streams = [EngramKeyStream.of(.patch3x3), .of(.patch3x3Square)]
        func keys(_ stream: EngramKeyStream, squares: Set<Int>? = nil) -> [UInt64] {
            var found = Set<UInt64>()
            stream.forEachKey(c) { key, square in if squares?.contains(square) ?? true { found.insert(key) } }
            return Array(found)
        }
        func scorer(eligible: [[UInt64]], fitted: Bool) -> EngramHeldOutScorer {
            let fit = EngramMoveCounter(streams: streams, eligible: eligible)
            if fitted { fit.count(c, policyIndex: e2e4) }
            let s = EngramHeldOutScorer(streams: streams, eligible: eligible, fitTallies: fit.tallies,
                                        patchStreamIndex: 0, comparisonStreamIndices: [1])
            s.count(c, policyIndex: e2e4, legal: legal)
            return s
        }
        // 3×3 windows touching e2 or e4: 9 + 9 − 3 shared (d3, e3, f3).
        let involvedWindows = 15

        let all = scorer(eligible: [keys(streams[0]), keys(streams[1])], fitted: true)
        XCTAssertEqual(all.tallies[0].lookups, involvedWindows)
        XCTAssertEqual(all.matched[1]?.lookups, involvedWindows)
        XCTAssertEqual(all.matched[1]?.patchBits ?? .nan, all.tallies[0].bits, accuracy: 1e-9,
                       "every patch lookup is matched")
        XCTAssertEqual(all.matched[1]?.setBits ?? .nan, all.tallies[1].bits, accuracy: 1e-9)
        XCTAssertEqual(all.playedNotLegal, 0)

        let two = scorer(eligible: [keys(streams[0]), keys(streams[1], squares: [12, 28])], fitted: true)
        XCTAssertEqual(two.tallies[0].lookups, involvedWindows, "the patch is scored on all its lookups")
        XCTAssertEqual(two.matched[1]?.lookups, 2, "only e2's and e4's windows are matched")
        XCTAssertEqual(two.tallies[1].lookups, 2)

        let unfitted = scorer(eligible: [keys(streams[0]), keys(streams[1])], fitted: false)
        XCTAssertEqual(unfitted.tallies[0].lookups, involvedWindows)
        XCTAssertEqual(unfitted.tallies[0].bits, 0, accuracy: 1e-9, "no fit counts: a uniform legal pick")
        XCTAssertEqual(unfitted.tallies[1].bits, 0, accuracy: 1e-9)
    }

    func testHeldOutOverlapCSV() throws {
        let c = try codes(startFEN)
        let streams = [EngramKeyStream.of(.patch3x3), .of(.patch3x3Rank)]
        var eligible: [[UInt64]] = []
        for stream in streams {
            var found = Set<UInt64>()
            stream.forEachKey(c) { key, _ in found.insert(key) }
            eligible.append(Array(found))
        }
        let fit = EngramMoveCounter(streams: streams, eligible: eligible)
        let s = EngramHeldOutScorer(streams: streams, eligible: eligible, fitTallies: fit.tallies,
                                    patchStreamIndex: 0, comparisonStreamIndices: [1])
        let lines = EngramRelevanceCSV.heldOutOverlap(s, methods: ["patch3x3_rank": "contains the patch"])
            .split(separator: "\n")
        XCTAssertEqual(lines.count, 2)
        XCTAssertTrue(lines[1].hasPrefix("patch3x3_rank,contains the patch,0,"))
        XCTAssertEqual(EngramRelevanceCSV.heldOut(s).split(separator: "\n").count, 3)
    }
}
