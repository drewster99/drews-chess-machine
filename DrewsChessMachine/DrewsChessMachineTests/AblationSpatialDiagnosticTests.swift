import XCTest
@testable import DrewsChessMachine

/// The file / rank asymmetry diagnostic (`AblationSpatialDiagnostic`): its
/// squares in the cuts' encoder frame for both sides to move, and each count
/// it reports against a hand-worked example. CPU only.
final class AblationSpatialDiagnosticTests: XCTestCase {
    private typealias D = AblationSpatialDiagnostic

    private func bit(file: Int, rank: Int) -> UInt64 {
        let square = AblationSpatialCut(squares: .square(file: file, rank: rank), channel: nil).encoderSquares[0]
        return UInt64(1) << UInt64(square)
    }

    private func mask(_ squares: AblationSpatialCut.Squares) -> UInt64 {
        AblationSpatialCut(squares: squares, channel: nil).encoderSquares.reduce(UInt64(0)) { $0 | (UInt64(1) << UInt64($1)) }
    }

    /// Protects: a puzzle's pieces and right-move squares are in the cuts' frame (mover-relative ranks), so a cut's
    /// pieces and "the move touches the cut" are counted on the squares the cut removed, for Black as for White.
    /// Fails if: the puzzle's squares are taken in absolute ranks (Black's back rank would land on cut rank 8), or
    /// files are mirrored for Black.
    func testPuzzleSquaresAreInTheMoversFrameForBothSides() throws {
        let blackToMove = try FENParser.parse("4k3/8/8/8/8/8/3P4/4K3 b - - 0 1")
        let whiteToMove = try FENParser.parse("4k3/3p4/8/8/8/8/8/4K3 w - - 0 1")
        // Each side's king steps from e-back-rank to d-back-rank: e8d8 for Black, e1d1 for White.
        let black = D.PuzzleSquares(probe: TacticalProbe(
            name: "b", shortDescription: "b", category: .lichessEndgame, state: blackToMove,
            acceptable: [ChessMove(fromRow: 0, fromCol: 4, toRow: 0, toCol: 3, promotion: nil)]))
        let white = D.PuzzleSquares(probe: TacticalProbe(
            name: "w", shortDescription: "w", category: .lichessEndgame, state: whiteToMove,
            acceptable: [ChessMove(fromRow: 7, fromCol: 4, toRow: 7, toCol: 3, promotion: nil)]))
        XCTAssertEqual(black.sideToMove, .black)
        XCTAssertEqual(black.moverPieces, bit(file: 4, rank: 1), "Black's king is on the mover's back rank, file e")
        XCTAssertEqual(black.opponentPieces, bit(file: 4, rank: 8) | bit(file: 3, rank: 7))
        XCTAssertEqual(black.solutionSquares, bit(file: 4, rank: 1) | bit(file: 3, rank: 1))
        XCTAssertEqual(black.moverPieces & mask(.rank(1)), black.moverPieces)
        XCTAssertEqual(black.opponentPieces & mask(.file(3)), bit(file: 3, rank: 7), "files are not mirrored")
        // The mirrored White position has the same squares in the mover's frame.
        XCTAssertEqual(white.moverPieces, black.moverPieces)
        XCTAssertEqual(white.opponentPieces, black.opponentPieces)
        XCTAssertEqual(white.solutionSquares, black.solutionSquares)
    }

    /// Every cut's column equal to the intact one: the starting point each test changes.
    private func unchangedPasses(intact: [UInt8]) -> [AblationSpatialCut.Squares: [UInt8]] {
        var passes: [AblationSpatialCut.Squares: [UInt8]] = [:]
        for index in 1...8 { passes[.rank(index)] = intact }
        for file in 0..<8 { passes[.file(file)] = intact }
        for rank in 1...8 { for file in 0..<8 { passes[.square(file: file, rank: rank)] = intact } }
        return passes
    }

    /// Protects: each reported number on a hand-worked example — lost / gained / net per cut, the square sum over
    /// exactly the cut's eight squares, mean pieces on the cut, loss rates split by the right move touching the cut
    /// and by pieces on the cut (intact-solved puzzles only), the side-to-move split and the pooled figures.
    /// Fails if: a square sum takes another cut's squares (a rank / row mix-up), puzzles not solved intact enter a
    /// loss rate, a gain is counted as a loss, or the sides are swapped.
    func testTheReportCountsEachHypothesisOnAHandWorkedExample() throws {
        let a1 = bit(file: 0, rank: 1)
        let h8 = bit(file: 7, rank: 8)
        let puzzles = [
            D.PuzzleSquares(sideToMove: .white, moverPieces: a1, opponentPieces: h8, solutionSquares: a1),
            D.PuzzleSquares(sideToMove: .black, moverPieces: 0, opponentPieces: bit(file: 0, rank: 5), solutionSquares: h8),
            D.PuzzleSquares(sideToMove: .white, moverPieces: 0, opponentPieces: 0, solutionSquares: 0),
        ]
        let intact: [UInt8] = [1, 1, 0]
        var passes = unchangedPasses(intact: intact)
        passes[.rank(1)] = [0, 1, 1]
        passes[.file(0)] = [0, 0, 0]
        passes[.square(file: 0, rank: 1)] = [0, 1, 0]
        let report = try D.analyze(site: "block0.state", method: "zero", intact: intact, passes: passes, puzzles: puzzles)

        XCTAssertEqual(report.intactSolved, 2)
        XCTAssertEqual(report.allSquaresNet, -1)
        let rank1 = report.ranks[0]
        XCTAssertEqual(rank1.cut, "rank1")
        XCTAssertEqual([rank1.lost, rank1.gained, rank1.netSolveChange, rank1.squareSum], [1, 1, 0, -1])
        XCTAssertEqual(rank1.meanMoverPieces, 1.0 / 3.0, accuracy: 1e-12)
        XCTAssertEqual(rank1.meanOpponentPieces, 0)
        XCTAssertEqual(rank1.solutionTouchesCut, lossRate(solved: 1, lost: 1))
        XCTAssertEqual(rank1.solutionAvoidsCut, lossRate(solved: 1, lost: 0))
        XCTAssertEqual(rank1.byPiecesOnCut[0], lossRate(solved: 1, lost: 0))
        XCTAssertEqual(rank1.byPiecesOnCut[1], lossRate(solved: 1, lost: 1))
        XCTAssertEqual([rank1.whiteToMoveNet, rank1.blackToMoveNet], [0, 0])

        let fileA = report.files[0]
        XCTAssertEqual(fileA.cut, "filea")
        XCTAssertEqual([fileA.lost, fileA.gained, fileA.netSolveChange, fileA.squareSum], [2, 0, -2, -1])
        XCTAssertEqual(fileA.meanOpponentPieces, 1.0 / 3.0, accuracy: 1e-12, "the a5 piece is on file a")
        XCTAssertEqual(fileA.solutionTouchesCut, lossRate(solved: 1, lost: 1))
        XCTAssertEqual(fileA.solutionAvoidsCut, lossRate(solved: 1, lost: 1))
        XCTAssertEqual([fileA.whiteToMoveNet, fileA.blackToMoveNet], [-1, -1])
        XCTAssertEqual(report.ranks[7].squareSum, 0, "a1 is not on rank 8")

        XCTAssertEqual(report.pooledFiles.meanNet, -2.0 / 8.0, accuracy: 1e-12)
        XCTAssertEqual(report.pooledRanks.meanNet, 0, accuracy: 1e-12)
        XCTAssertEqual(report.pooledFiles.meanSquareSum, report.pooledRanks.meanSquareSum, accuracy: 1e-12,
                       "both sums cover the same 64 squares")
        XCTAssertEqual(report.pieceDenseRanksMeanNet, 0, accuracy: 1e-12)
        XCTAssertEqual(report.sparseRanksMeanNet, 0, accuracy: 1e-12)
    }

    private func lossRate(solved: Int, lost: Int) -> D.LossRate {
        var rate = D.LossRate()
        rate.intactSolved = solved
        rate.lost = lost
        return rate
    }

    /// Protects: a site missing any of its 80 every-channel cuts is refused, never reported from fewer squares.
    /// Fails if: a missing square pass is skipped (its square sum would silently shrink).
    func testAMissingCutIsRefused() {
        let puzzles = [D.PuzzleSquares(sideToMove: .white, moverPieces: 0, opponentPieces: 0, solutionSquares: 0)]
        var passes = unchangedPasses(intact: [1])
        passes[.square(file: 4, rank: 4)] = nil
        XCTAssertThrowsError(try D.analyze(site: "stem", method: "mean", intact: [1], passes: passes, puzzles: puzzles))
        passes = unchangedPasses(intact: [1])
        passes[.file(2)] = [1, 0]
        XCTAssertThrowsError(try D.analyze(site: "stem", method: "mean", intact: [1], passes: passes, puzzles: puzzles),
                             "a pass of another puzzle count")
    }

    /// Protects: the JSON report reads back as written, rates included (its hand-written coding keys).
    /// Fails if: an encoded key and its decoded key differ, or the net solve change is not written.
    func testTheReportRoundTripsThroughJSON() throws {
        let puzzles = [D.PuzzleSquares(sideToMove: .black, moverPieces: 1, opponentPieces: 2, solutionSquares: 1)]
        var passes = unchangedPasses(intact: [1])
        passes[.rank(8)] = [0]
        let site = try D.analyze(site: "stem", method: "zero", intact: [1], passes: passes, puzzles: puzzles)
        let report = D.Report(schema: D.schema, runFolder: "/x", modelID: "m", build: 1, git: "g", sites: [site])
        let data = try JSONEncoder().encode(report)
        XCTAssertEqual(try JSONDecoder().decode(D.Report.self, from: data), report)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let first = try XCTUnwrap((object["sites"] as? [[String: Any]])?.first)
        let rank8 = try XCTUnwrap((first["ranks"] as? [[String: Any]])?.last)
        XCTAssertEqual(rank8["net_solve_change"] as? Int, -1)
    }
}
