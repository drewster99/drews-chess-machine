import Foundation

/// The frame the board view lays R6's spatial passes out in
/// (`NETWORK_INSIGHT_PLAN.md` R6, "Browser"): the units are mover-relative,
/// so the mover's frame shows every pass; split by side to move (the
/// summary's `side_to_move` cells), a pass's squares are absolute squares,
/// and Black's mover-relative rank m is absolute rank 9 − m.
enum AblationBoardFrame: String, CaseIterable, Identifiable, Sendable {
    case mover = "Mover's frame"
    case whiteToMove = "White to move"
    case blackToMove = "Black to move"

    var id: String { rawValue }
}

/// R6's board heat maps for one run and method: per site (and per channel,
/// for channel cuts) with spatial passes, up to three 8×8 boards — each
/// rank's pass, each file's pass and each square's pass — colored by the
/// change in solve rate the CLI stored (`AblationSummary`; overall in the
/// mover's frame, the side's `side_to_move` cell when split). Every number is
/// a stored statistic; this only places it on a square. A side cell under
/// `AblationSummary.minimumCellPuzzles` shows its counts only (ST4): no rate,
/// no color, and it never sets the color scale.
struct AblationBoardHeat: Sendable, Equatable {
    /// One square of a board as displayed (row 0 at the top).
    struct Square: Sendable, Equatable, Identifiable {
        let id: Int
        /// Change in solve rate; nil where the pass is missing, has no puzzle
        /// of the side shown, or too few for a rate (`help` says which).
        let delta: Double?
        /// The pass the square shows (`AblationRun.Pass.id`).
        let passID: String?
        /// The puzzles behind `delta` (the pass's, or its side cell's) and
        /// how many of them were lost and gained; nil without a pass or a
        /// side cell. A small side cell keeps its counts and has no delta.
        let counts: AblationSummary.SolveChanges?
        let help: String
    }

    enum BoardKind: String, CaseIterable, Sendable {
        case ranks = "Ranks"
        case files = "Files"
        case squares = "Squares"
    }

    struct Board: Sendable, Equatable, Identifiable {
        var id: String { "\(group)|\(kind.rawValue)" }
        /// The site, or `<site>.ch<c>` for one channel's cuts.
        let group: String
        let kind: BoardKind
        /// 64 squares, display row-major (row 0 = the top rank shown).
        let squares: [Square]
    }

    /// A site's every-channel cuts, or one channel's cuts.
    struct Group: Sendable, Equatable, Identifiable {
        let id: String
        let boards: [Board]
    }

    let frame: AblationBoardFrame
    let method: String
    let groups: [Group]
    /// The rank each display row shows, top to bottom ("8" … "1"): the
    /// mover's rank in the mover's frame, the absolute rank when split.
    let rankLabels: [String]
    let fileLabels: [String]
    /// |change in solve rate| at full color: the largest rate shown (1
    /// when none is).
    let fullScale: Double
    /// What the colors mean, or why there is nothing to show.
    let caption: String

    /// Before a run is shown: nothing to draw, and the caption says so.
    static let notLoaded = AblationBoardHeat(frame: .mover, method: "", groups: [], rankLabels: (0..<8).map { String(8 - $0) },
                                             fileLabels: AblationSpatialCut.fileLetters.map(String.init), fullScale: 1,
                                             caption: "Reading the run…")

    /// The mover-relative rank display row `row` shows in `frame`. Rows are
    /// absolute ranks from the top (rank 8) when split by side, the mover's
    /// ranks in the mover's frame; the encoder's own square mapping
    /// (`BoardEncoder.encoderSquare`) turns the row into the tensor row the
    /// pass cut (Black's frame is flipped), and tensor row 8 − m is
    /// mover-relative rank m.
    static func moverRank(displayRow row: Int, frame: AblationBoardFrame) -> Int {
        let perspective: PieceColor = frame == .blackToMove ? .black : .white
        return 8 - BoardEncoder.encoderSquare(row: row, col: 0, perspective: perspective).row
    }

    static func make(run: AblationRun, method: String, frame: AblationBoardFrame) -> AblationBoardHeat {
        let side: AblationTheme?
        switch frame {
        case .mover: side = nil
        case .whiteToMove: side = AblationTheme(kind: AblationSummary.Kind.sideToMove, key: AblationSummary.sideToMoveKey(.white))
        case .blackToMove: side = AblationTheme(kind: AblationSummary.Kind.sideToMove, key: AblationSummary.sideToMoveKey(.black))
        }
        /// The pass's change in solve rate in this frame and its counts, or
        /// why there is no rate.
        func value(_ pass: AblationRun.Pass) -> (delta: Double?, counts: AblationSummary.SolveChanges?, text: String) {
            guard let side else {
                let delta = Double(pass.deltaSolved) / Double(pass.puzzles)
                let counts = AblationSummary.SolveChanges(lost: pass.lost, gained: pass.gained,
                                                          unchanged: pass.puzzles - pass.lost - pass.gained)
                return (delta, counts, String(format: "%+.2f%% of %d puzzles", delta * 100, pass.puzzles))
            }
            guard let cell = run.cell(of: pass, theme: side) else { return (nil, nil, "no puzzle of this side") }
            let counts = AblationSummary.SolveChanges(lost: cell.lost, gained: cell.gained,
                                                      unchanged: cell.puzzles - cell.lost - cell.gained)
            guard !cell.small else {
                return (nil, counts, "\(cell.puzzles) puzzles of this side (too few for a rate): lost \(cell.lost), gained \(cell.gained)")
            }
            return (cell.deltaSolveRate, counts,
                    String(format: "%+.2f%% of %d puzzles", cell.deltaSolveRate * 100, cell.puzzles))
        }
        var groups: [Group] = []
        var largest = 0.0
        for (site, units) in run.manifest.sites.map({ ($0.id, $0.units) }) {
            // Channel numbers padded as unit names are (`ch003`; `AblationSiteID.unitName`).
            let width = max(3, String(units).count)
            var byChannel: [Int?: [AblationSpatialCut.Squares: AblationRun.Pass]] = [:]
            for pass in run.passes where pass.site == site && pass.method == method {
                guard let cut = pass.spatial else { continue }
                byChannel[cut.channel, default: [:]][cut.squares] = pass
            }
            // Every-channel cuts first, then each channel in order.
            for channel in byChannel.keys.sorted(by: { ($0 ?? -1) < ($1 ?? -1) }) {
                guard let passes = byChannel[channel] else { continue }
                let group = channel.map { "\(site).ch" + String(repeating: "0", count: max(0, width - String($0).count)) + String($0) } ?? site
                var boards: [Board] = []
                for kind in BoardKind.allCases {
                    var any = false
                    let squares = (0..<64).map { index -> Square in
                        let rank = moverRank(displayRow: index / 8, frame: frame)
                        let file = index % 8
                        let key: AblationSpatialCut.Squares
                        switch kind {
                        case .ranks: key = .rank(rank)
                        case .files: key = .file(file)
                        case .squares: key = .square(file: file, rank: rank)
                        }
                        guard let pass = passes[key] else {
                            return Square(id: index, delta: nil, passID: nil, counts: nil, help: "not mapped")
                        }
                        any = true
                        let shown = value(pass)
                        if let delta = shown.delta { largest = max(largest, abs(delta)) }
                        return Square(id: index, delta: shown.delta, passID: pass.id, counts: shown.counts,
                                      help: "\(pass.unit) \(method): Δ solve rate \(shown.text)")
                    }
                    if any { boards.append(Board(group: group, kind: kind, squares: squares)) }
                }
                groups.append(Group(id: group, boards: boards))
            }
        }
        let fullScale = largest > 0 ? largest : 1
        let caption: String
        if groups.isEmpty {
            caption = "No spatial units in this run (R6: map them with --ablation-units spatial)"
        } else {
            let ranks = frame == .mover ? "rank 1 = the side to move's back rank" : "absolute ranks"
            caption = "Δ solve rate, full color at ±" + String(format: "%.2f%%", fullScale * 100) + "; " + ranks
                + (side == nil ? "" : "; sides with under \(AblationSummary.minimumCellPuzzles) puzzles uncolored")
        }
        // Top to bottom 8 … 1 in every frame: the mover's ranks in the
        // mover's frame, absolute ranks split by side (`moverRank` places
        // the passes).
        return AblationBoardHeat(frame: frame, method: method, groups: groups, rankLabels: (0..<8).map { String(8 - $0) },
                                 fileLabels: AblationSpatialCut.fileLetters.map(String.init), fullScale: fullScale,
                                 caption: caption)
    }

    /// Every shown square as CSV rows (S2): frame, group, board, displayed
    /// rank and file, the pass, its change in solve rate (blank for a side
    /// cell too small for one) and the counts behind it.
    var table: AblationExport.Table {
        var rows: [[String]] = []
        for group in groups {
            for board in group.boards {
                for square in board.squares {
                    rows.append([frame.rawValue, group.id, board.kind.rawValue, rankLabels[square.id / 8],
                                 fileLabels[square.id % 8], square.passID ?? "",
                                 square.delta.map { String(format: "%.6f", $0) } ?? "",
                                 square.counts.map { String($0.count) } ?? "", square.counts.map { String($0.lost) } ?? "",
                                 square.counts.map { String($0.gained) } ?? ""])
                }
            }
        }
        return AblationExport.Table(header: ["frame", "group", "board", frame == .mover ? "mover_rank" : "rank", "file", "pass",
                                             "delta_solve_rate", "puzzles", "lost", "gained"], rows: rows)
    }

    /// The frame in an export's file name.
    var fileNameFrame: String {
        switch frame {
        case .mover: return "mover"
        case .whiteToMove: return "white-to-move"
        case .blackToMove: return "black-to-move"
        }
    }
}
