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

    /// Small samples are exact: five equal positive differences (one tie
    /// group, W+ = 15 is the largest of the 32 equally likely sign
    /// assignments) give 2 · 1/32 = 0.0625, where the normal approximation
    /// gave 0.0253 and crossed 5%; six distinct positives give 2/64; ties
    /// [1, 1, 2] (ranks 1.5, 1.5, 3, W+ = 6 the largest of 8) give 2/8;
    /// zero differences are dropped first.
    func testWilcoxonIsExactForSmallSamples() {
        XCTAssertEqual(AblationSummary.wilcoxonSignedRankP([1, 1, 1, 1, 1]), 0.0625, accuracy: 1e-12)
        XCTAssertEqual(AblationSummary.wilcoxonSignedRankP([1, 2, 3, 4, 5, 6]), 2.0 / 64, accuracy: 1e-12)
        XCTAssertEqual(AblationSummary.wilcoxonSignedRankP([1, 1, 2]), 0.25, accuracy: 1e-12)
        XCTAssertEqual(AblationSummary.wilcoxonSignedRankP([0, 1, 0, 1, 2, 0]), 0.25, accuracy: 1e-12)
        // One negative among six: W+ = 2+...+6 = 20 of 21; P(W+ >= 20) = 2/64.
        XCTAssertEqual(AblationSummary.wilcoxonSignedRankP([-1, 2, 3, 4, 5, 6]), 2 * 2.0 / 64, accuracy: 1e-12)
        // Symmetric in sign.
        XCTAssertEqual(AblationSummary.wilcoxonSignedRankP([-1, -1, -1, -1, -1]), 0.0625, accuracy: 1e-12)
    }

    /// Student's t against table values: t(0.975, 29) = 2.045230 and
    /// t(0.975, 1) = 12.7062 are p = 0.05; a huge df is the normal 1.959964.
    func testStudentTTwoSidedP() {
        XCTAssertEqual(AblationSummary.studentTTwoSidedP(t: 2.045230, degreesOfFreedom: 29), 0.05, accuracy: 1e-6)
        XCTAssertEqual(AblationSummary.studentTTwoSidedP(t: -2.045230, degreesOfFreedom: 29), 0.05, accuracy: 1e-6)
        XCTAssertEqual(AblationSummary.studentTTwoSidedP(t: 12.7062, degreesOfFreedom: 1), 0.05, accuracy: 1e-5)
        XCTAssertEqual(AblationSummary.studentTTwoSidedP(t: 1.959964, degreesOfFreedom: 90_000), 0.05, accuracy: 1e-5)
        XCTAssertEqual(AblationSummary.studentTTwoSidedP(t: 0, degreesOfFreedom: 10), 1, accuracy: 1e-12)
    }

    /// Welch's specialist contrast uses the t tail with the Welch–
    /// Satterthwaite df: 4 gained of 30 inside a category and nothing moving
    /// in 100 outside is t = 2.1122 on 29 df, p = 0.04340 (the normal tail
    /// gave 0.03467).
    func testWelchUsesTheTDistribution() {
        let inside = [Double](repeating: 1, count: 4) + [Double](repeating: 0, count: 26)
        let outside = [Double](repeating: 0, count: 100)
        let (difference, p) = AblationSummary.welch(inside, outside)
        XCTAssertEqual(difference, 4.0 / 30, accuracy: 1e-12)
        XCTAssertEqual(p, 0.043397, accuracy: 2e-6)
        XCTAssertEqual(AblationSummary.welch([0, 0, 0], [0, 0]).p, 1)
        XCTAssertEqual(AblationSummary.welch([1, 1, 1], [0, 0]).p, 0)
    }

    /// A tag a puzzle's `all_themes` repeats counts the puzzle once: 15
    /// puzzles tagged "fork fork" make a 15-puzzle (small) cell, not a
    /// 30-puzzle one with doubled discordant pairs.
    func testARepeatedTagCountsThePuzzleOnce() throws {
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
        let puzzles = (0..<15).map { _ in AblationSummary.Puzzle(category: "fork", rating: 1500, tags: ["fork", "fork"]) }
        let intact = try record([UInt8](repeating: 1, count: 15))
        let ablated = try record([UInt8](repeating: 1, count: 10) + [UInt8](repeating: 0, count: 5))
        let result = AblationSummary.summarize(puzzles: puzzles, intact: intact, ablated: ablated, seed: 1)
        let fork = try XCTUnwrap(result.cells.first { $0.kind == "tag" && $0.key == "fork" })
        XCTAssertEqual(fork.puzzles, 15)
        XCTAssertEqual(fork.lost, 5)
        XCTAssertTrue(fork.small)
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
        // No puzzle is gained, so every resample's ablated solves are at most
        // its intact solves at every rating: every resampled delta is <= 0
        // (a percentile interval need not contain the point estimate, so
        // that is not asserted). A resample missing all 20 lost puzzles has
        // probability (125/145)^145, about 1e-9: the low end is below 0.
        let interval = try XCTUnwrap(result.deltaPEloInterval)
        let delta = try XCTUnwrap(result.deltaPElo)
        XCTAssertLessThan(delta, 0)
        XCTAssertLessThanOrEqual(interval.low, interval.high)
        XCTAssertLessThanOrEqual(interval.high, 0)
        XCTAssertLessThan(interval.low, 0)
        XCTAssertTrue(result.specialists.contains { $0.kind == "category" && $0.key == "fork" })
    }
}
