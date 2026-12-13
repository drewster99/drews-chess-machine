import XCTest
@testable import DrewsChessMachine

/// `AblationSummary`'s statistics against hand-worked values.
final class AblationSummaryTests: XCTestCase {

    /// Exact McNemar: no discordant pair is 1; 0 lost / 5 gained is
    /// 2 · (1/2)^5 = 0.0625; 1 lost / 9 gained is 2 · 11/1024; symmetric.
    func testMcNemarExact() {
        XCTAssertEqual(AblationSummary.mcnemarExactP(lost: 0, gained: 0), 1)
        XCTAssertEqual(AblationSummary.mcnemarExactP(lost: 0, gained: 5), 0.0625, accuracy: 1e-12)
        XCTAssertEqual(AblationSummary.mcnemarExactP(lost: 1, gained: 9), 22.0 / 1024, accuracy: 1e-12)
        XCTAssertEqual(AblationSummary.mcnemarExactP(lost: 9, gained: 1), 22.0 / 1024, accuracy: 1e-12)
        XCTAssertEqual(AblationSummary.mcnemarExactP(lost: 5, gained: 5), 1)
        // Large counts stay finite and tiny in log space.
        let p = AblationSummary.mcnemarExactP(lost: 0, gained: 1_000)
        XCTAssertGreaterThan(p, 0)
        XCTAssertLessThan(p, 1e-300)
    }

    /// Benjamini–Yekutieli: m = 3, c(3) = 11/6; p = [0.01, 0.04, 0.03]
    /// gives q = [0.055, 0.07333, 0.07333] (monotone from the largest).
    func testBenjaminiYekutieli() {
        let q = AblationSummary.benjaminiYekutieli([0.01, 0.04, 0.03])
        let c = 11.0 / 6
        XCTAssertEqual(q[0], 0.01 * 3 * c / 1, accuracy: 1e-12)
        XCTAssertEqual(q[1], 0.04 * 3 * c / 3, accuracy: 1e-12)
        XCTAssertEqual(q[2], 0.04 * 3 * c / 3, accuracy: 1e-12, "monotone: capped by the next larger p's q")
        XCTAssertEqual(AblationSummary.benjaminiYekutieli([0.9, 0.95]), [1, 1])
        XCTAssertEqual(AblationSummary.benjaminiYekutieli([]), [])
    }

    /// Wilcoxon: all-zero differences are p = 1; ten positive differences
    /// are significant; a symmetric sample is not.
    func testWilcoxonSignedRank() {
        XCTAssertEqual(AblationSummary.wilcoxonSignedRankP([0, 0, 0]), 1)
        XCTAssertLessThan(AblationSummary.wilcoxonSignedRankP((1...10).map(Double.init)), 0.01)
        XCTAssertGreaterThan(AblationSummary.wilcoxonSignedRankP([1, -1, 2, -2, 3, -3]), 0.9)
    }

    /// The grouped rating equals `LichessProbeHistory.mlePuzzleElo` on the
    /// same puzzles, and keeps its edge cases.
    func testGroupedPuzzleEloEqualsTheRatingRule() {
        let pairs: [(Int, Bool)] = [(1200, true), (1200, false), (1500, true), (1800, false), (1800, true), (2100, false)]
        let ratings = [1200, 1500, 1800, 2100]
        let grouped = AblationSummary.puzzleElo(ratings: ratings, solved: [1, 1, 1, 0], totals: [2, 1, 2, 1])
        XCTAssertEqual(grouped, AblationSummary.puzzleElo(pairs), accuracy: 1e-9)
        XCTAssertEqual(AblationSummary.puzzleElo(ratings: ratings, solved: [0, 0, 0, 0], totals: [2, 1, 2, 1]), -.infinity)
        XCTAssertEqual(AblationSummary.puzzleElo(ratings: ratings, solved: [2, 1, 2, 1], totals: [2, 1, 2, 1]), .infinity)
        XCTAssertTrue(AblationSummary.puzzleElo(ratings: [], solved: [], totals: []).isNaN)
    }

    /// A toy pass: counts, McNemar, cells by category / rating / tag, the
    /// minimum cell size, a flagged cell, and a reproducible bootstrap.
    func testSummarizeCountsCellsAndFlags() throws {
        let probe = try XCTUnwrap(LichessProbeData.set200.probes.first)
        func record(_ solved: [UInt8]) throws -> AblationPassRecord {
            var record = AblationPassRecord(classes: 3)
            for s in solved {
                try record.append(ProbeResult(
                    probe: probe, topMoves: [], expectedRank: s == 1 ? 1 : 3, expectedProb: s == 1 ? 0.6 : 0.1,
                    legalCount: 20, legalEntropyNats: 1, uniformLegalEntropy: 3, illegalMass: 0,
                    valueWDL: (0.5, 0.3, 0.2), verdict: s == 1 ? .correctAndConfident : .wrong))
            }
            return record
        }
        // 100 fork puzzles (rating 1500, tag "fork"): 60 solved intact, 20 of
        // them lost when ablated; 40 pin puzzles (2100, "pin"): unchanged.
        var puzzles: [AblationSummary.Puzzle] = []
        var intactSolved: [UInt8] = []
        var ablatedSolved: [UInt8] = []
        for i in 0..<100 {
            puzzles.append(.init(category: "fork", rating: 1500, tags: ["fork", "middlegame"]))
            intactSolved.append(i < 60 ? 1 : 0)
            ablatedSolved.append(i < 40 ? 1 : 0)
        }
        for i in 0..<40 {
            puzzles.append(.init(category: "pin", rating: 2100, tags: ["pin"]))
            intactSolved.append(i < 20 ? 1 : 0)
            ablatedSolved.append(i < 20 ? 1 : 0)
        }
        for _ in 0..<5 {
            puzzles.append(.init(category: "skewer", rating: 1500, tags: ["skewer"]))
            intactSolved.append(1)
            ablatedSolved.append(1)
        }
        let intact = try record(intactSolved), ablated = try record(ablatedSolved)
        let result = AblationSummary.summarize(puzzles: puzzles, intact: intact, ablated: ablated, seed: 7)
        XCTAssertEqual(result.lost, 20)
        XCTAssertEqual(result.gained, 0)
        XCTAssertEqual(result.solved - result.intactSolved, -20)
        XCTAssertEqual(result.mcnemarP, AblationSummary.mcnemarExactP(lost: 20, gained: 0), accuracy: 1e-15)
        let fork = try XCTUnwrap(result.cells.first { $0.kind == "category" && $0.key == "fork" })
        XCTAssertEqual(fork.deltaSolveRate, -0.2, accuracy: 1e-12)
        XCTAssertTrue(fork.flagged)
        let pin = try XCTUnwrap(result.cells.first { $0.kind == "category" && $0.key == "pin" })
        XCTAssertFalse(pin.flagged)
        let skewer = try XCTUnwrap(result.cells.first { $0.kind == "category" && $0.key == "skewer" })
        XCTAssertTrue(skewer.small)
        XCTAssertNil(skewer.q)
        XCTAssertTrue(result.cells.contains { $0.kind == "rating" && $0.key == "1200-1599" })
        XCTAssertTrue(result.cells.contains { $0.kind == "tag" && $0.key == "middlegame" })
        XCTAssertEqual(result.value.meanDelta, 0)
        XCTAssertEqual(result.value.wilcoxonP, 1)
        let again = AblationSummary.summarize(puzzles: puzzles, intact: intact, ablated: ablated, seed: 7)
        XCTAssertEqual(again, result, "the bootstrap is reproducible from its seed")
        let interval = try XCTUnwrap(result.deltaPEloInterval)
        let delta = try XCTUnwrap(result.deltaPElo)
        XCTAssertLessThanOrEqual(interval.low, delta)
        XCTAssertGreaterThanOrEqual(interval.high, delta)
        XCTAssertTrue(result.specialists.contains { $0.category == "fork" })
    }
}
