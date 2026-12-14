import XCTest
@testable import DrewsChessMachine

/// `AblationSummary`'s count forms (`NETWORK_INSIGHT_PLAN.md` ST5) and the
/// tag and rating-band contrasts (ST1, ST2): the browser's filter computes
/// from solved bits only, so the count forms must give what the CLI stores.
final class AblationSummaryCountTests: XCTestCase {

    private func record(_ solved: [UInt8], nll: [Float]? = nil) throws -> AblationPassRecord {
        let probe = try XCTUnwrap(LichessProbeData.set200.probes.first)
        var record = AblationPassRecord(classes: 3)
        for (i, s) in solved.enumerated() {
            // NLL follows expectedProb (ProbeBookmoveNLL): vary it per row
            // when asked, so mean ΔNLL is not trivially zero.
            let probability: Float = nll.map { exp(-$0[i]) } ?? (s == 1 ? 0.6 : 0.1)
            try record.append(ProbeResult(
                probe: probe, topMoves: [], expectedRank: s == 1 ? 1 : 3, expectedProb: probability,
                legalCount: 20, legalEntropyNats: 1, uniformLegalEntropy: 3, illegalMass: 0,
                valueWDL: (0.5, 0.3, 0.2), verdict: s == 1 ? .correctAndConfident : .wrong))
        }
        return record
    }

    /// Protects: the count form of Welch equals the array form (the one the
    /// specialist test used before) on −1 / 0 / +1 samples of every shape,
    /// within 1e-12 (V-R11/R12).
    /// Fails if: the count form's variance uses n instead of n − 1, drops a
    /// term, or swaps inside and outside.
    func testCountWelchEqualsArrayWelchOnRandomFixtures() {
        var random = DCMRandom(seed: 20261214)
        for _ in 0..<500 {
            func changes() -> AblationSummary.SolveChanges {
                AblationSummary.SolveChanges(lost: Int(random.nextBounded(40)), gained: Int(random.nextBounded(40)),
                                             unchanged: Int(random.nextBounded(200)) + 2)
            }
            let inside = changes(), outside = changes()
            func expand(_ c: AblationSummary.SolveChanges) -> [Double] {
                [Double](repeating: -1, count: c.lost) + [Double](repeating: 1, count: c.gained)
                    + [Double](repeating: 0, count: c.unchanged)
            }
            let counted = AblationSummary.welch(inside: inside, outside: outside)
            let expanded = AblationSummary.welch(expand(inside), expand(outside))
            XCTAssertEqual(counted.difference, expanded.difference, accuracy: 1e-12)
            XCTAssertEqual(counted.p, expanded.p, accuracy: 1e-12, "\(inside) vs \(outside)")
        }
        // No spread on either side: p 1 for equal means, 0 otherwise (as the array form).
        let still = AblationSummary.SolveChanges(lost: 0, gained: 0, unchanged: 40)
        XCTAssertEqual(AblationSummary.welch(inside: still, outside: still).p, 1)
        let allGained = AblationSummary.SolveChanges(lost: 0, gained: 40, unchanged: 0)
        XCTAssertEqual(AblationSummary.welch(inside: allGained, outside: still).p, 0)
    }

    /// Protects: McNemar's p does not depend on the log-factorial table's
    /// size (the filter's whole-set table and a cell's own give the same
    /// bits), and keeps the hand-worked values.
    /// Fails if: the table is built in a different order per size, or the
    /// tail sums the wrong terms.
    func testMcNemarIsTheSameWithAnyTableSize() {
        let big = AblationSummary.LogFactorials(upTo: 90_378)
        for (lost, gained) in [(0, 5), (1, 9), (9, 1), (5, 5), (17, 3), (250, 310), (0, 1_000)] {
            let small = AblationSummary.LogFactorials(upTo: lost + gained)
            XCTAssertEqual(AblationSummary.mcnemarExactP(lost: lost, gained: gained, logFactorials: big).bitPattern,
                           AblationSummary.mcnemarExactP(lost: lost, gained: gained, logFactorials: small).bitPattern)
        }
        XCTAssertEqual(AblationSummary.mcnemarExactP(lost: 1, gained: 9, logFactorials: big), 22.0 / 1024, accuracy: 1e-12)
    }

    /// 120 puzzles in three tags of 40: tag `a` loses 10 (solved → unsolved),
    /// `b` is unchanged, `c` gains 2; every puzzle one category and unrated
    /// but for `c` (rating 1500).
    private func threeTagFixture() throws -> (puzzles: [AblationSummary.Puzzle], intact: AblationPassRecord,
                                               ablated: AblationPassRecord) {
        var puzzles: [AblationSummary.Puzzle] = []
        var intact: [UInt8] = []
        var ablated: [UInt8] = []
        for i in 0..<120 {
            let tag = ["a", "b", "c"][i / 40]
            let k = i % 40
            puzzles.append(.init(category: "fork", rating: tag == "c" ? 1500 : nil, tags: [tag]))
            switch tag {
            case "a": intact.append(1); ablated.append(k < 10 ? 0 : 1)
            case "b": intact.append(k < 20 ? 1 : 0); ablated.append(k < 20 ? 1 : 0)
            default: intact.append(0); ablated.append(k < 2 ? 1 : 0)
            }
        }
        return (puzzles, try record(intact), try record(ablated))
    }

    /// Protects: a tag's stored contrast is its mean solve change minus its
    /// complement's, and its q is BY over the unit's tag family (ST1, ST2),
    /// worked by hand: a = −10/40 vs +2/80, b = 0 vs −8/80, c = +2/40 vs
    /// −10/80; q_i = p_(i) · 3 · (11/6) / rank, made monotone.
    /// Fails if: the complement is "every puzzle" (filtered − overall), the
    /// family pools categories and tags, or tags are not tested at all.
    func testTagContrastsAndTheirBYEqualAHandWorkedFixture() throws {
        let (puzzles, intact, ablated) = try threeTagFixture()
        let result = AblationSummary.summarize(puzzles: puzzles, intact: intact, ablated: ablated, seed: 3)
        let tags = result.contrasts.filter { $0.kind == AblationSummary.Kind.tag }
        XCTAssertEqual(tags.map(\.key), ["a", "b", "c"])
        let expectedContrast = [-10.0 / 40 - 2.0 / 80, 0 - (-8.0 / 80), 2.0 / 40 - (-10.0 / 80)]
        func values(_ minus: Int, _ plus: Int, _ n: Int) -> [Double] {
            [Double](repeating: -1, count: minus) + [Double](repeating: 1, count: plus) + [Double](repeating: 0, count: n - minus - plus)
        }
        let p = [AblationSummary.welch(values(10, 0, 40), values(0, 2, 80)).p,
                 AblationSummary.welch(values(0, 0, 40), values(10, 2, 80)).p,
                 AblationSummary.welch(values(0, 2, 40), values(10, 0, 80)).p]
        let order = p.indices.sorted { p[$0] < p[$1] }
        let c = 11.0 / 6
        var q = [Double](repeating: 1, count: 3)
        var running = 1.0
        for rank in stride(from: 3, through: 1, by: -1) {
            running = min(running, p[order[rank - 1]] * 3 * c / Double(rank))
            q[order[rank - 1]] = min(1, running)
        }
        for i in 0..<3 {
            XCTAssertEqual(tags[i].contrast, expectedContrast[i], accuracy: 1e-12, tags[i].key)
            XCTAssertEqual(tags[i].p, p[i], accuracy: 1e-12, tags[i].key)
            XCTAssertEqual(tags[i].q, q[i], accuracy: 1e-12, tags[i].key)
            XCTAssertEqual(tags[i].flagged, q[i] <= 0.05 && abs(expectedContrast[i]) >= 0.01, tags[i].key)
        }
        // The one category holds every puzzle: no complement, no contrast (ST4).
        XCTAssertFalse(result.contrasts.contains { $0.kind == AblationSummary.Kind.category })
        // The rating band holds 40 puzzles and its complement 80 (the unrated
        // ones included): it is tested.
        XCTAssertEqual(result.contrasts.filter { $0.kind == AblationSummary.Kind.rating }.map(\.key), ["1200-1599"])
        // Specialists are exactly the flagged contrasts.
        XCTAssertEqual(result.specialists.map { "\($0.kind):\($0.key)" },
                       result.contrasts.filter(\.flagged).map { "\($0.kind):\($0.key)" })
    }

    /// Protects: ST2's ranking is the complement contrast, not "filtered −
    /// overall" (= the contrast × the share of puzzles outside the group).
    /// 1,000 puzzles: a large tag x (600, 90 lost) and a small tag y (100,
    /// 16 lost), the rest unchanged. Contrasts: x −0.15 − (−16/400) = −0.11,
    /// y −0.16 − (−90/900) = −0.06, so x ranks first; filtered − overall
    /// (overall −0.106): x −0.044, y −0.054, so y ranks first.
    /// Fails if: contrasts are computed against every puzzle (the
    /// 2026-12-13 table's rule).
    func testTheComplementContrastRanksTagsWhereFilteredMinusOverallDoesNot() throws {
        var puzzles: [AblationSummary.Puzzle] = []
        var intact: [UInt8] = [], ablated: [UInt8] = []
        for i in 0..<1_000 {
            let tags = i < 600 ? ["x"] : (i < 700 ? ["y"] : ["z"])
            puzzles.append(.init(category: "fork", rating: 1500, tags: tags))
            intact.append(1)
            ablated.append((i < 90 || (i >= 600 && i < 616)) ? 0 : 1)
        }
        let result = AblationSummary.summarize(puzzles: puzzles, intact: try record(intact), ablated: try record(ablated), seed: 5)
        let x = try XCTUnwrap(result.contrasts.first { $0.key == "x" })
        let y = try XCTUnwrap(result.contrasts.first { $0.key == "y" })
        let overall = Double(result.solved - result.intactSolved) / 1_000
        let cellX = try XCTUnwrap(result.cells.first { $0.key == "x" }), cellY = try XCTUnwrap(result.cells.first { $0.key == "y" })
        XCTAssertLessThan(cellY.deltaSolveRate - overall, cellX.deltaSolveRate - overall, "filtered − overall ranks y first")
        XCTAssertLessThan(x.contrast, y.contrast, "the complement contrast ranks x first")
        XCTAssertEqual(x.contrast, -0.11, accuracy: 1e-12)
        XCTAssertEqual(y.contrast, -0.06, accuracy: 1e-12)
    }

    /// Protects: every stored cell's Δ rate and McNemar p are what
    /// `cellStatistics` gives on the cell's counts (ST5: the filter's path).
    /// Fails if: `summarize` computes cells some other way than the count
    /// form the filter calls.
    func testEveryStoredCellEqualsTheCountForm() throws {
        let (puzzles, intact, ablated) = try threeTagFixture()
        let result = AblationSummary.summarize(puzzles: puzzles, intact: intact, ablated: ablated, seed: 3)
        let table = AblationSummary.LogFactorials(upTo: puzzles.count)
        for cell in result.cells {
            let counted = AblationSummary.cellStatistics(lost: cell.lost, gained: cell.gained, intactSolved: cell.intactSolved,
                                                         solved: cell.solved, count: cell.puzzles, logFactorials: table)
            XCTAssertEqual(counted.deltaSolveRate.bitPattern, cell.deltaSolveRate.bitPattern, cell.identity)
            XCTAssertEqual(counted.mcnemarP.bitPattern, cell.mcnemarP.bitPattern, cell.identity)
        }
    }

    /// Protects: summaries written before tag and rating contrasts (their
    /// specialists keyed `category`) still read, as category specialists;
    /// new ones write and read `kind` / `key`.
    /// Fails if: an old `units.jsonl` stops loading in the browser, or a
    /// tag specialist is read as a category.
    func testOldAndNewSpecialistsDecode() throws {
        let old = Data(#"{"category":"lichessFork","contrast":-0.02,"p":0.001,"q":0.01}"#.utf8)
        let decoded = try JSONDecoder().decode(AblationSummary.Specialist.self, from: old)
        XCTAssertEqual(decoded, AblationSummary.Specialist(kind: "category", key: "lichessFork", contrast: -0.02, p: 0.001, q: 0.01))
        let tag = AblationSummary.Specialist(kind: "tag", key: "zugzwang", contrast: 0.03, p: 0.002, q: 0.02)
        let encoded = try JSONEncoder().encode(tag)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        XCTAssertEqual(object["kind"] as? String, "tag")
        XCTAssertNil(object["category"])
        XCTAssertEqual(try JSONDecoder().decode(AblationSummary.Specialist.self, from: encoded), tag)
    }

    /// Protects: rating band keys and bounds are one rule (the cells' keys
    /// and the filter's presets).
    /// Fails if: a band is off by one (1600 in 1200-1599), or a key that is
    /// not a band parses.
    func testRatingBandsRoundTrip() {
        XCTAssertEqual(AblationSummary.ratingBandKey(1599), "1200-1599")
        XCTAssertEqual(AblationSummary.ratingBandKey(1600), "1600-1999")
        XCTAssertEqual(AblationSummary.ratingBandBounds("1200-1599"), 1200...1599)
        XCTAssertNil(AblationSummary.ratingBandBounds("1200-1600"))
        XCTAssertNil(AblationSummary.ratingBandBounds("fork"))
    }
}
