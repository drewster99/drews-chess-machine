import Foundation

/// Why a site's file cuts cost more than its rank cuts, measured from a
/// spatial map's records (`--ablation-spatial-diagnostic`,
/// `AblationSpatialDiagnosticCLI`; the question phase 6 left open:
/// zero ablation at R-mxrv's block0.state cost 34,837-43,928 puzzles per
/// file but 5,119-28,722 per rank, while mean ablation showed no such gap).
///
/// Each hypothesis gets a number that could refute it, per site and method:
///
/// 1. **Additivity.** Each cut's net solve change against the sum of its
///    eight squares' (the map's `sq` units). The 64 squares summed over
///    files and over ranks are the same total, so a file / rank gap in the
///    cuts that the square sums lack is an interaction of the cut's squares
///    (removing a whole line), not where single squares matter.
/// 2. **Occupancy.** How many pieces (the mover's, the opponent's) the cut
///    holds on average, and the loss rate of intact-solved puzzles grouped by
///    the pieces on the cut, pooled over files and over ranks: if files lose
///    more at the same occupancy, pieces on the cut do not explain the gap.
///    Ranks 1-2 and 7-8 hold most pieces, ranks 3-6 few; the encoder flips
///    rows only, so a rank cut takes one side's rank while a file cut takes
///    both sides' pieces on that file.
/// 3. **The solution's squares.** The loss rate of intact-solved puzzles
///    whose right move starts or ends on the cut, against those whose right
///    move does not touch it, pooled over files and over ranks: a gap that
///    persists where the move does not touch the cut is a global effect (the
///    cut disturbs the whole stream), not a local one.
///
/// Every square is in the encoder frame (tensor row × 8 + column), mapped
/// through `BoardEncoder.encoderSquare` for the puzzle's side to move — the
/// frame the cuts' own squares are in (`AblationSpatialCut.encoderSquares`).
enum AblationSpatialDiagnostic {
    static let schema = 1
    /// Occupancy groups: 0, 1, … and one group for this many pieces or more.
    static let occupancyGroupCap = 5
    /// Mover-relative ranks that hold most pieces (each side's first two).
    static let pieceDenseRanks: Set<Int> = [1, 2, 7, 8]

    enum DiagnosticError: Error, LocalizedError, Equatable {
        case invalid(String)
        var errorDescription: String? {
            switch self {
            case .invalid(let detail): return "spatial diagnostic: \(detail)"
            }
        }
    }

    /// One puzzle's squares in the encoder frame, as bit masks (bit = square).
    struct PuzzleSquares: Equatable, Sendable {
        let sideToMove: PieceColor
        let moverPieces: UInt64
        let opponentPieces: UInt64
        /// The from and to squares of every accepted move.
        let solutionSquares: UInt64

        init(sideToMove: PieceColor, moverPieces: UInt64, opponentPieces: UInt64, solutionSquares: UInt64) {
            self.sideToMove = sideToMove
            self.moverPieces = moverPieces
            self.opponentPieces = opponentPieces
            self.solutionSquares = solutionSquares
        }

        init(probe: TacticalProbe) {
            let mover = probe.state.currentPlayer
            func bit(row: Int, col: Int) -> UInt64 {
                let mapped = BoardEncoder.encoderSquare(row: row, col: col, perspective: mover)
                return UInt64(1) << UInt64(mapped.row * ChessNetwork.boardSize + mapped.col)
            }
            var moverMask: UInt64 = 0
            var opponentMask: UInt64 = 0
            for (index, piece) in probe.state.board.enumerated() {
                guard let piece else { continue }
                let square = bit(row: index / ChessNetwork.boardSize, col: index % ChessNetwork.boardSize)
                if piece.color == mover { moverMask |= square } else { opponentMask |= square }
            }
            var solution: UInt64 = 0
            for move in probe.acceptable {
                solution |= bit(row: move.fromRow, col: move.fromCol) | bit(row: move.toRow, col: move.toCol)
            }
            self.init(sideToMove: mover, moverPieces: moverMask, opponentPieces: opponentMask, solutionSquares: solution)
        }
    }

    /// A loss count among a group of intact-solved puzzles.
    struct LossRate: Codable, Equatable, Sendable {
        var intactSolved = 0
        var lost = 0
        /// Lost / intact solved; nil for an empty group.
        var rate: Double? { intactSolved == 0 ? nil : Double(lost) / Double(intactSolved) }

        mutating func add(_ other: LossRate) {
            intactSolved += other.intactSolved
            lost += other.lost
        }

        enum CodingKeys: String, CodingKey { case intactSolved = "intact_solved", lost, rate }

        init() {}

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            intactSolved = try container.decode(Int.self, forKey: .intactSolved)
            lost = try container.decode(Int.self, forKey: .lost)
        }

        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(intactSolved, forKey: .intactSolved)
            try container.encode(lost, forKey: .lost)
            try container.encode(rate, forKey: .rate)
        }
    }

    /// One rank or file cut.
    struct CutReport: Codable, Equatable, Sendable {
        /// `rank1` … `fileh` (`AblationSpatialCut.squaresName`).
        let cut: String
        let lost: Int
        let gained: Int
        var netSolveChange: Int { gained - lost }
        /// The net solve change of the cut's eight square units, summed.
        let squareSum: Int
        /// Mean pieces of the side to move / the opponent on the cut.
        let meanMoverPieces: Double
        let meanOpponentPieces: Double
        /// Intact-solved puzzles whose right move starts or ends on the cut,
        /// and the rest.
        let solutionTouchesCut: LossRate
        let solutionAvoidsCut: LossRate
        /// Intact-solved puzzles by pieces on the cut (index = pieces,
        /// the last group is `occupancyGroupCap` or more).
        let byPiecesOnCut: [LossRate]
        /// Net solve change on White-to-move / Black-to-move puzzles.
        let whiteToMoveNet: Int
        let blackToMoveNet: Int

        enum CodingKeys: String, CodingKey {
            case cut, lost, gained
            case netSolveChange = "net_solve_change"
            case squareSum = "square_sum"
            case meanMoverPieces = "mean_mover_pieces"
            case meanOpponentPieces = "mean_opponent_pieces"
            case solutionTouchesCut = "solution_touches_cut"
            case solutionAvoidsCut = "solution_avoids_cut"
            case byPiecesOnCut = "by_pieces_on_cut"
            case whiteToMoveNet = "white_to_move_net"
            case blackToMoveNet = "black_to_move_net"
        }

        init(cut: String, lost: Int, gained: Int, squareSum: Int, meanMoverPieces: Double, meanOpponentPieces: Double,
             solutionTouchesCut: LossRate, solutionAvoidsCut: LossRate, byPiecesOnCut: [LossRate],
             whiteToMoveNet: Int, blackToMoveNet: Int) {
            self.cut = cut
            self.lost = lost
            self.gained = gained
            self.squareSum = squareSum
            self.meanMoverPieces = meanMoverPieces
            self.meanOpponentPieces = meanOpponentPieces
            self.solutionTouchesCut = solutionTouchesCut
            self.solutionAvoidsCut = solutionAvoidsCut
            self.byPiecesOnCut = byPiecesOnCut
            self.whiteToMoveNet = whiteToMoveNet
            self.blackToMoveNet = blackToMoveNet
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            cut = try container.decode(String.self, forKey: .cut)
            lost = try container.decode(Int.self, forKey: .lost)
            gained = try container.decode(Int.self, forKey: .gained)
            squareSum = try container.decode(Int.self, forKey: .squareSum)
            meanMoverPieces = try container.decode(Double.self, forKey: .meanMoverPieces)
            meanOpponentPieces = try container.decode(Double.self, forKey: .meanOpponentPieces)
            solutionTouchesCut = try container.decode(LossRate.self, forKey: .solutionTouchesCut)
            solutionAvoidsCut = try container.decode(LossRate.self, forKey: .solutionAvoidsCut)
            byPiecesOnCut = try container.decode([LossRate].self, forKey: .byPiecesOnCut)
            whiteToMoveNet = try container.decode(Int.self, forKey: .whiteToMoveNet)
            blackToMoveNet = try container.decode(Int.self, forKey: .blackToMoveNet)
        }

        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(cut, forKey: .cut)
            try container.encode(lost, forKey: .lost)
            try container.encode(gained, forKey: .gained)
            try container.encode(netSolveChange, forKey: .netSolveChange)
            try container.encode(squareSum, forKey: .squareSum)
            try container.encode(meanMoverPieces, forKey: .meanMoverPieces)
            try container.encode(meanOpponentPieces, forKey: .meanOpponentPieces)
            try container.encode(solutionTouchesCut, forKey: .solutionTouchesCut)
            try container.encode(solutionAvoidsCut, forKey: .solutionAvoidsCut)
            try container.encode(byPiecesOnCut, forKey: .byPiecesOnCut)
            try container.encode(whiteToMoveNet, forKey: .whiteToMoveNet)
            try container.encode(blackToMoveNet, forKey: .blackToMoveNet)
        }
    }

    /// Files' and ranks' pooled figures, side by side.
    struct Pooled: Codable, Equatable, Sendable {
        let meanNet: Double
        let meanSquareSum: Double
        let meanPiecesOnCut: Double
        let solutionTouchesCut: LossRate
        let solutionAvoidsCut: LossRate
        let byPiecesOnCut: [LossRate]

        enum CodingKeys: String, CodingKey {
            case meanNet = "mean_net_solve_change"
            case meanSquareSum = "mean_square_sum"
            case meanPiecesOnCut = "mean_pieces_on_cut"
            case solutionTouchesCut = "solution_touches_cut"
            case solutionAvoidsCut = "solution_avoids_cut"
            case byPiecesOnCut = "by_pieces_on_cut"
        }
    }

    /// One site and method.
    struct SiteReport: Codable, Equatable, Sendable {
        let site: String
        let method: String
        let puzzles: Int
        let intactSolved: Int
        let ranks: [CutReport]
        let files: [CutReport]
        /// Every square unit's net solve change, summed (= Σ files' square
        /// sums = Σ ranks').
        let allSquaresNet: Int
        let pooledFiles: Pooled
        let pooledRanks: Pooled
        /// Mean net solve change of ranks 1-2 and 7-8, and of ranks 3-6.
        let pieceDenseRanksMeanNet: Double
        let sparseRanksMeanNet: Double

        enum CodingKeys: String, CodingKey {
            case site, method, puzzles, ranks, files
            case intactSolved = "intact_solved"
            case allSquaresNet = "all_squares_net_solve_change"
            case pooledFiles = "pooled_files"
            case pooledRanks = "pooled_ranks"
            case pieceDenseRanksMeanNet = "ranks_1_2_7_8_mean_net_solve_change"
            case sparseRanksMeanNet = "ranks_3_6_mean_net_solve_change"
        }
    }

    /// The report of one site and method. `intact` is the site's intact
    /// pass's solved column, `passes` every rank, file and square cut's (of
    /// every channel), all in `puzzles`' order.
    static func analyze(site: String, method: String, intact: [UInt8], passes: [AblationSpatialCut.Squares: [UInt8]],
                        puzzles: [PuzzleSquares]) throws -> SiteReport {
        let n = puzzles.count
        guard n > 0 else { throw DiagnosticError.invalid("\(site) \(method): no puzzles") }
        guard intact.count == n else {
            throw DiagnosticError.invalid("\(site) \(method): the intact pass holds \(intact.count) puzzles, the set \(n)")
        }
        func solved(_ squares: AblationSpatialCut.Squares) throws -> [UInt8] {
            guard let column = passes[squares] else {
                throw DiagnosticError.invalid("\(site) \(method): no \(AblationSpatialCut(squares: squares, channel: nil).squaresName) pass")
            }
            guard column.count == n else {
                throw DiagnosticError.invalid("\(site) \(method): a pass holds \(column.count) puzzles, the set \(n)")
            }
            return column
        }
        func net(_ column: [UInt8]) -> Int {
            var total = 0
            for row in 0..<n { total += Int(column[row]) - Int(intact[row]) }
            return total
        }
        func mask(_ squares: [Int]) -> UInt64 { squares.reduce(UInt64(0)) { $0 | (UInt64(1) << UInt64($1)) } }

        func report(_ squares: AblationSpatialCut.Squares) throws -> CutReport {
            let cut = AblationSpatialCut(squares: squares, channel: nil)
            let cutSquares = cut.encoderSquares
            let cutMask = mask(cutSquares)
            let column = try solved(squares)
            var squareSum = 0
            for square in cutSquares {
                let row = square / ChessNetwork.boardSize
                let col = square % ChessNetwork.boardSize
                squareSum += net(try solved(.square(file: col, rank: ChessNetwork.boardSize - row)))
            }
            var lost = 0
            var gained = 0
            var moverPieces = 0
            var opponentPieces = 0
            var touches = LossRate()
            var avoids = LossRate()
            var byPieces = [LossRate](repeating: LossRate(), count: occupancyGroupCap + 1)
            var whiteNet = 0
            var blackNet = 0
            for row in 0..<n {
                let puzzle = puzzles[row]
                let mover = (puzzle.moverPieces & cutMask).nonzeroBitCount
                let opponent = (puzzle.opponentPieces & cutMask).nonzeroBitCount
                moverPieces += mover
                opponentPieces += opponent
                let change = Int(column[row]) - Int(intact[row])
                if change < 0 { lost += 1 } else if change > 0 { gained += 1 }
                if puzzle.sideToMove == .white { whiteNet += change } else { blackNet += change }
                guard intact[row] != 0 else { continue }
                let lostHere = column[row] == 0 ? 1 : 0
                if puzzle.solutionSquares & cutMask != 0 {
                    touches.intactSolved += 1
                    touches.lost += lostHere
                } else {
                    avoids.intactSolved += 1
                    avoids.lost += lostHere
                }
                let group = min(mover + opponent, occupancyGroupCap)
                byPieces[group].intactSolved += 1
                byPieces[group].lost += lostHere
            }
            let denominator = Double(n)
            return CutReport(cut: cut.squaresName, lost: lost, gained: gained, squareSum: squareSum,
                             meanMoverPieces: Double(moverPieces) / denominator,
                             meanOpponentPieces: Double(opponentPieces) / denominator,
                             solutionTouchesCut: touches, solutionAvoidsCut: avoids, byPiecesOnCut: byPieces,
                             whiteToMoveNet: whiteNet, blackToMoveNet: blackNet)
        }

        let ranks = try (1...ChessNetwork.boardSize).map { try report(.rank($0)) }
        let files = try (0..<ChessNetwork.boardSize).map { try report(.file($0)) }
        var allSquares = 0
        for rank in 1...ChessNetwork.boardSize {
            for file in 0..<ChessNetwork.boardSize { allSquares += net(try solved(.square(file: file, rank: rank))) }
        }
        func pooled(_ cuts: [CutReport]) -> Pooled {
            var touches = LossRate()
            var avoids = LossRate()
            var byPieces = [LossRate](repeating: LossRate(), count: occupancyGroupCap + 1)
            for cut in cuts {
                touches.add(cut.solutionTouchesCut)
                avoids.add(cut.solutionAvoidsCut)
                for group in byPieces.indices { byPieces[group].add(cut.byPiecesOnCut[group]) }
            }
            let count = Double(cuts.count)
            return Pooled(meanNet: Double(cuts.map(\.netSolveChange).reduce(0, +)) / count,
                          meanSquareSum: Double(cuts.map(\.squareSum).reduce(0, +)) / count,
                          meanPiecesOnCut: cuts.map { $0.meanMoverPieces + $0.meanOpponentPieces }.reduce(0, +) / count,
                          solutionTouchesCut: touches, solutionAvoidsCut: avoids, byPiecesOnCut: byPieces)
        }
        func meanNet(_ rankNumbers: [Int]) -> Double {
            Double(rankNumbers.map { ranks[$0 - 1].netSolveChange }.reduce(0, +)) / Double(rankNumbers.count)
        }
        let allRanks = Array(1...ChessNetwork.boardSize)
        return SiteReport(
            site: site, method: method, puzzles: n, intactSolved: intact.reduce(0) { $0 + Int($1) },
            ranks: ranks, files: files, allSquaresNet: allSquares,
            pooledFiles: pooled(files), pooledRanks: pooled(ranks),
            pieceDenseRanksMeanNet: meanNet(allRanks.filter { pieceDenseRanks.contains($0) }),
            sparseRanksMeanNet: meanNet(allRanks.filter { !pieceDenseRanks.contains($0) }))
    }

    /// The whole output (`--json-out`).
    struct Report: Codable, Equatable, Sendable {
        let schema: Int
        let runFolder: String
        let modelID: String?
        let build: Int
        let git: String
        let sites: [SiteReport]

        enum CodingKeys: String, CodingKey {
            case schema, build, git, sites
            case runFolder = "run_folder"
            case modelID = "model_id"
        }
    }

    // MARK: - Text

    /// The short text tables: per site and method, every cut, then the pooled
    /// comparisons.
    static func text(_ sites: [SiteReport]) -> String {
        func percent(_ rate: LossRate) -> String {
            rate.rate.map { String(format: "%5.1f%%", $0 * 100) } ?? "    - "
        }
        func pad(_ text: String, _ width: Int) -> String {
            text.count >= width ? text : String(repeating: " ", count: width - text.count) + text
        }
        var lines: [String] = []
        for site in sites {
            lines.append("\(site.site) \(site.method): \(site.intactSolved) of \(site.puzzles) solved intact; "
                + "all 64 squares' net sum \(site.allSquaresNet)")
            lines.append("  cut      net    lost  gained  sq-sum  net/sq  mover  opp   lost|touch lost|avoid  W net   B net")
            for cut in site.ranks + site.files {
                let ratio = cut.squareSum == 0 ? "     -" : String(format: "%6.2f", Double(cut.netSolveChange) / Double(cut.squareSum))
                lines.append("  " + cut.cut.padding(toLength: 6, withPad: " ", startingAt: 0)
                    + pad(String(cut.netSolveChange), 7) + pad(String(cut.lost), 8) + pad(String(cut.gained), 8)
                    + pad(String(cut.squareSum), 8) + "  " + ratio
                    + String(format: "  %4.2f  %4.2f", cut.meanMoverPieces, cut.meanOpponentPieces)
                    + "     " + percent(cut.solutionTouchesCut) + "     " + percent(cut.solutionAvoidsCut)
                    + pad(String(cut.whiteToMoveNet), 7) + pad(String(cut.blackToMoveNet), 8))
            }
            for (label, pooled) in [("files", site.pooledFiles), ("ranks", site.pooledRanks)] {
                let groups = pooled.byPiecesOnCut.enumerated().map { group, rate in
                    "\(group)\(group == occupancyGroupCap ? "+" : ""):\(percent(rate).trimmingCharacters(in: .whitespaces))"
                }.joined(separator: " ")
                lines.append("  \(label): mean net " + String(format: "%.0f", pooled.meanNet)
                    + ", mean square sum " + String(format: "%.0f", pooled.meanSquareSum)
                    + ", pieces on cut " + String(format: "%.2f", pooled.meanPiecesOnCut)
                    + ", lost when the move touches the cut " + percent(pooled.solutionTouchesCut).trimmingCharacters(in: .whitespaces)
                    + " / avoids it " + percent(pooled.solutionAvoidsCut).trimmingCharacters(in: .whitespaces)
                    + "; lost by pieces on cut " + groups)
            }
            lines.append("  ranks 1-2 + 7-8 mean net " + String(format: "%.0f", site.pieceDenseRanksMeanNet)
                + ", ranks 3-6 mean net " + String(format: "%.0f", site.sparseRanksMeanNet))
            lines.append("")
        }
        return lines.joined(separator: "\n")
    }
}
