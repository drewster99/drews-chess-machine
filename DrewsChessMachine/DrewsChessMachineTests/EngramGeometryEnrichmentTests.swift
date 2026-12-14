import XCTest
@testable import DrewsChessMachine

/// B4: Engram outcomes and geometry enrichment (`EngramGeometry`).
final class EngramGeometryEnrichmentTests: XCTestCase {
    /// Protects: a genuine new solve needs memory on solving, memory off and R-mxrv missing; restored needs R-mxrv solving.
    /// Fails if: genuine and restored are swapped, or a puzzle memory off solves is counted at risk.
    func testOutcomeClasses() {
        let outcomes = EngramGeometry.outcomes(on: [1, 1, 2, 1], off: [2, 2, 2, 1], baseline: [3, 1, 1, 1])
        XCTAssertEqual(outcomes, [.genuineNewSolve, .restoredSolve, .missed, .offSolves])
    }

    /// Protects: the Mantel-Haenszel odds ratio and its χ² over strata, by hand.
    /// Fails if: strata are pooled into one table, the off-solved puzzles enter the tables, or the OR is inverted.
    func testMantelHaenszelByHand() {
        // Feature "f": level "x" on puzzles 0-3, "y" on 4-7. Two steps (strata).
        let geometry = (0..<8).map { ["f": $0 < 4 ? "x" : "y"] }
        // Stratum 1: inside x: new, new, missed, missed; outside: new, missed, missed, missed.
        let s1: [EngramGeometry.Outcome] = [.genuineNewSolve, .genuineNewSolve, .missed, .missed,
                                            .genuineNewSolve, .missed, .missed, .missed]
        // Stratum 2: inside: new, missed, missed, off-solved (excluded); outside: missed ×3, restored.
        let s2: [EngramGeometry.Outcome] = [.genuineNewSolve, .missed, .missed, .offSolves,
                                            .missed, .missed, .missed, .restoredSolve]
        let levels = EngramGeometry.enrichment(geometry: geometry, strata: [s1, s2])
        guard let x = levels.first(where: { $0.level == "x" }) else { return XCTFail("level x") }
        // Stratum 1: a=2 b=2 c=1 d=3 n=8; stratum 2: a=1 b=2 c=0 d=4 n=7.
        let numerator: Double = 6.0 / 8 + 4.0 / 7
        let denominator: Double = 2.0 / 8
        XCTAssertEqual(x.oddsRatio, numerator / denominator, accuracy: 1e-12)
        XCTAssertEqual(x.inside, 7)
        XCTAssertEqual(x.insideNew, 3)
        XCTAssertEqual(x.outside, 8)
        XCTAssertEqual(x.outsideNew, 1)
        let sumA: Double = 3
        let expected: Double = 12.0 / 8 + 3.0 / 7
        let variance1: Double = 240.0 / 448
        let variance2: Double = 72.0 / 294
        let deviation: Double = abs(sumA - expected) - 0.5
        let chi: Double = deviation * deviation / (variance1 + variance2)
        XCTAssertEqual(x.p, erfc(sqrt(chi / 2)), accuracy: 1e-12)
    }

    /// Protects: identical rates inside and outside a level give p = 1 (the continuity correction clamps at 0), and a
    /// one-puzzle stratum still counts in the descriptive totals.
    /// Fails if: the corrected deviation is squared while negative, or singleton strata vanish from the counts.
    func testExactAgreementGivesPOneAndSingletonsAreCounted() {
        let geometry = (0..<5).map { ["f": $0 < 2 || $0 == 4 ? "x" : "y"] }
        let even: [EngramGeometry.Outcome] = [.genuineNewSolve, .missed, .genuineNewSolve, .missed, .offSolves]
        let single: [EngramGeometry.Outcome] = [.offSolves, .offSolves, .offSolves, .offSolves, .genuineNewSolve]
        let levels = EngramGeometry.enrichment(geometry: geometry, strata: [even, single])
        guard let x = levels.first(where: { $0.level == "x" }) else { return XCTFail("level x") }
        XCTAssertEqual(x.p, 1, accuracy: 1e-12)
        XCTAssertEqual(x.inside, 3)
        XCTAssertEqual(x.insideNew, 2)
    }

    /// Protects: a compact record must hold exactly UInt16 + Float32 per puzzle; ranks read little-endian.
    /// Fails if: a record of another set size is read, or NLL bytes are read as ranks.
    func testCompactRecordReading() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("compact-\(UUID().uuidString).bin")
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        var data = Data()
        for rank: UInt16 in [1, 7, 300] { withUnsafeBytes(of: rank.littleEndian) { data.append(contentsOf: $0) } }
        for nll: Float in [0.1, 2, 9] { withUnsafeBytes(of: nll.bitPattern.littleEndian) { data.append(contentsOf: $0) } }
        try data.write(to: url)
        XCTAssertEqual(try EngramGeometry.readRanks(at: url, puzzles: 3), [1, 7, 300])
        XCTAssertThrowsError(try EngramGeometry.readRanks(at: url, puzzles: 4))
    }

    /// Protects: geometry levels of a known position (open files, rook-king line, file move, ray length).
    /// Fails if: the line test walks the wrong direction or counts the end squares as blockers.
    func testGeometryOfAKnownPosition() throws {
        // White rook e1 on the open e-file facing the black king e8; Re1-e7 is a file move of 6.
        let state = try FENParser.parse("4k3/pp3ppp/8/8/8/8/PP3PPP/4R1K1 w - - 0 1")
        let right = try XCTUnwrap(ChessMove.parseUCI("e1e7", legal: MoveGenerator.legalMoves(for: state)))
        let probe = TacticalProbe(name: "g", shortDescription: "g", category: .lichessEndgame, state: state, acceptable: [right])
        let levels = try EngramGeometry.geometry(of: probe)
        XCTAssertEqual(levels["open_files"], "3+")
        XCTAssertEqual(levels["rook_king_alignment"], "rook_open_line")
        XCTAssertEqual(levels["solution_along_file"], "yes")
        XCTAssertEqual(levels["solution_move_distance"], "4+")
        XCTAssertEqual(levels["solution_ray_to_first_blocker"], "4+", "e2 … e7 are empty up to the king")
        XCTAssertEqual(levels["king_file_first_blocker"], "3+")
        XCTAssertEqual(levels["pawn_move"], "not_a_pawn")
        XCTAssertEqual(levels["destination_file"], "open")
    }
}
