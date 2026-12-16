import Foundation

/// A11's position microscope (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// phase 10): any position, evaluated live through one model — its top moves
/// and value, the right move's rank by depth through the logit lens (A4), and
/// the three saliency maps (A6) of a target move against its rival.
///
/// Every number comes from the code the commands use, never a second
/// implementation: top moves and ranks from the puzzle scorer
/// (`buildProbeResult`), the lens networks as `LogitLensCLI` builds them
/// (`ChessNetwork(logitLens:)`, tuned maps from `LogitLensCLI.tunedLenses`
/// on the model's own F3 statistics), and saliency from
/// `SaliencyCLI.measure` (the function the `--saliency` maps come from) with
/// F5's fp32 input-gradient network.
///
/// **The target.** Saliency needs moves to favour (A) and a rival r: A is the
/// move the user selected, or production's top move when none is selected;
/// r is production's best other legal move. A position with fewer than two
/// legal moves has no margin and no saliency.
///
/// **No history.** A FEN carries no repetition history: the position is
/// encoded with none (`BoardEncoder.encode(_:encoding:)`), as the saliency
/// command encodes its edits, and the view says so.
///
/// **Probe category.** The scorer takes a `TacticalProbe`, whose category it
/// never reads. A run puzzle's position carries its own category; any other
/// position carries `freePositionCategory`, as `StockfishLossCLI` scores
/// corpus positions; it is never shown or written.
enum PositionMicroscope {
    /// The category a free (non-puzzle) position's probe carries; the scorer
    /// reads none (`buildProbeResult` ranks moves only).
    static let freePositionCategory = ProbeCategory.lichessMiddlegame

    /// One lens readout at one block.
    struct LensRow: Sendable, Equatable, Identifiable {
        let block: Int
        let kind: String
        /// The lens's top legal move and its legal-masked probability.
        let topMove: String
        let topProbability: Float
        /// The target move's rank among the legal moves under the lens.
        let targetRank: Int?

        var id: String { "\(kind).block\(block)" }
    }

    /// What one evaluation read.
    struct Reading: Sendable, Equatable {
        let top: [AblationExemplar.TopMove]
        /// W/D/L of the side to move.
        let value: [Float]
        /// The target move (selected, else production's top) and its rank.
        let target: String
        let targetIsSelected: Bool
        let targetRank: Int?
        /// Production's best other legal move, the saliency rival; nil with
        /// fewer than two legal moves.
        let rival: String?
        let lens: [LensRow]
        /// Lenses not built, and why (width staircase, no F3 statistics).
        let lensNotes: [String]
        let saliency: [AblationPuzzleCard.SaliencyMap]
        /// Saliency's numbers beside the maps, or why there are none.
        let saliencyRows: [AblationStatRow]
        let saliencyUnavailable: String?
    }

    enum MicroscopeError: Error, LocalizedError {
        case refused(String)
        var errorDescription: String? {
            switch self { case .refused(let reason): return "position microscope: \(reason)" }
        }
    }

    /// One model's networks, built once: production, F5's fp32 gradient
    /// network, and every lens the architecture and statistics allow. Every
    /// call blocks on GPU work: use from one serial `DispatchQueue`.
    final class Engine: @unchecked Sendable {
        struct Lens {
            let block: Int
            let kind: String
            let network: ChessMPSNetwork
        }

        let architecture: NetworkArchitecture
        let production: ChessMPSNetwork
        let gradient: ChessNetwork
        let lenses: [Lens]
        let lensNotes: [String]

        /// `weights`: a model file's tensors (trainables, BN statistics, …).
        /// `tuned`: each block's tuned map, or nil with why there are none.
        init(architecture: NetworkArchitecture, weights: [[Float]], tuned: Result<[Int: LogitLensReadout.Map], Error>) throws {
            try Self.requireReadable(architecture)
            self.architecture = architecture
            production = try SaliencyCLI.productionNetwork(architecture: architecture, weights: weights)
            production.network.commandQueue.label = "PositionMicroscope.production"
            gradient = try InputGradientNetwork.make(architecture: architecture, weights: weights, label: "PositionMicroscope.gradient")
            var lenses: [Lens] = []
            var notes: [String] = []
            let maps: [Int: LogitLensReadout.Map]
            switch tuned {
            case .success(let fitted): maps = fitted
            case .failure(let error):
                maps = [:]
                notes.append("tuned lens: \(error.localizedDescription)")
            }
            for block in architecture.expandedBlocks.indices {
                for (kind, map) in [("raw", LogitLensReadout.Map?.none), ("tuned", maps[block])] {
                    guard kind == "raw" || map != nil else { continue }
                    let readout = LogitLensReadout(block: block, map: map)
                    if let reason = readout.refusal(for: architecture) {
                        notes.append("\(kind) lens at block \(block): \(reason)")
                        continue
                    }
                    let network = try ChessNetwork(arch: architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                                   logitLens: readout)
                    network.commandQueue.label = "PositionMicroscope.\(kind).block\(block)"
                    let baseCount = network.trainableVariables.count + network.bnRunningStatsVariables.count
                    guard weights.count >= baseCount else {
                        throw MicroscopeError.refused("the model holds \(weights.count) tensors, fewer than the lens network's \(baseCount)")
                    }
                    try runBlocking { try await network.loadWeights(Array(weights.prefix(baseCount))) }
                    lenses.append(Lens(block: block, kind: kind, network: ChessMPSNetwork(analysisNetwork: network)))
                }
            }
            self.lenses = lenses
            lensNotes = notes
        }

        /// Refuses a model the microscope cannot read: the scorer and the
        /// saliency target read three-way W/D/L, as the saliency and
        /// head-agreement commands require. Checked before any work.
        static func requireReadable(_ architecture: NetworkArchitecture) throws {
            guard architecture.valueHeadStyle == .wdlSoftmax else {
                throw MicroscopeError.refused("the microscope reads W/D/L value heads only; this model's is "
                    + "\(architecture.valueHeadStyle.rawValue)")
            }
        }

        /// Evaluates `state` (no history) for `selected`, or production's top
        /// move when nil. `category` is the probe's (see the type's doc).
        func evaluate(_ state: GameState, selected: ChessMove?, category: ProbeCategory) throws -> Reading {
            let encoding = architecture.inputEncoding
            let legal = MoveGenerator.legalMoves(for: state)
            guard !legal.isEmpty else { throw MicroscopeError.refused("the position has no legal move (checkmate or stalemate)") }
            if let selected, !legal.contains(selected) {
                throw MicroscopeError.refused("\(selected.uci) is not a legal move here")
            }
            let planes = BoardEncoder.encode(state, encoding: encoding)
            let out = try SaliencyCLI.rawPass(production, boards: planes, count: 1)
            let player = state.currentPlayer
            // The default target is the scorer's own first move (the one the
            // card lists first), the rival `PolicyMargin`'s for that target
            // (ties to the lower policy index, as every margin breaks them).
            let production = try score(state, policy: out.policy, wdl: out.wdl, target: selected ?? legal[0], category: category)
            guard let first = production.topMoves.first?.move else { throw MicroscopeError.refused("the scorer listed no move") }
            let targetMove = selected ?? first
            let scored = selected == nil
                ? try score(state, policy: out.policy, wdl: out.wdl, target: targetMove, category: category) : production
            let logits = legal.map { move in
                PolicyMargin.LegalMoveLogit(move: move, policyIndex: PolicyEncoding.policyIndex(move, currentPlayer: player),
                                            logit: out.policy[PolicyEncoding.policyIndex(move, currentPlayer: player)])
            }
            let rivalIndex = PolicyMargin.compute(logits: logits, accepted: [PolicyEncoding.policyIndex(targetMove, currentPlayer: player)],
                                                  frozen: .ownRival).rival
            let rival = rivalIndex.flatMap { index in logits.first { $0.policyIndex == index }?.move }
            var lensRows: [LensRow] = []
            for lens in lenses {
                let lensOut = try SaliencyCLI.rawPass(lens.network, boards: planes, count: 1)
                let lensScored = try score(state, policy: lensOut.policy, wdl: lensOut.wdl, target: targetMove, category: category)
                guard let first = lensScored.topMoves.first else { continue }
                lensRows.append(LensRow(block: lens.block, kind: lens.kind, topMove: first.move.uci, topProbability: first.prob,
                                        targetRank: lensScored.expectedRank))
            }
            let saliency = try measureSaliency(state, planes: planes, target: targetMove, rival: rival)
            return Reading(top: scored.topMoves.map { AblationExemplar.TopMove(uci: $0.move.uci, prob: $0.prob) },
                          value: out.wdl, target: targetMove.uci, targetIsSelected: selected != nil,
                          targetRank: scored.expectedRank, rival: rival?.uci, lens: lensRows, lensNotes: lensNotes,
                          saliency: saliency.maps, saliencyRows: saliency.rows, saliencyUnavailable: saliency.unavailable)
        }

        private func score(_ state: GameState, policy: [Float], wdl: [Float], target: ChessMove,
                           category: ProbeCategory) throws -> ProbeResult {
            let probe = TacticalProbe(name: "position", shortDescription: "position microscope", category: category, state: state,
                                      acceptable: [target])
            guard wdl.count == 3,
                  let result = buildProbeResult(probe: probe, rawLogits: policy, wdl: (win: wdl[0], draw: wdl[1], loss: wdl[2])) else {
                throw MicroscopeError.refused("the network's outputs are not finite")
            }
            return result
        }

        private func measureSaliency(_ state: GameState, planes: [Float], target: ChessMove, rival: ChessMove?)
            throws -> (maps: [AblationPuzzleCard.SaliencyMap], rows: [AblationStatRow], unavailable: String?) {
            guard let rival else { return ([], [], "one legal move: no rival, so no margin to measure") }
            let encoding = architecture.inputEncoding
            guard let plane = InputGradientNetwork.planeIndex(analyzerLabel: SaliencyCLI.continuousPlaneLabel, encoding: encoding) else {
                return ([], [], "the model's encoding has no \(SaliencyCLI.continuousPlaneLabel) plane for the gradient check")
            }
            let player = state.currentPlayer
            let subject = FreeTarget(state: state, planes: planes,
                                     accepted: [.init(move: target, policyIndex: PolicyEncoding.policyIndex(target, currentPlayer: player))],
                                     rival: .init(move: rival, policyIndex: PolicyEncoding.policyIndex(rival, currentPlayer: player)))
            let measured = try SaliencyCLI.measure(production: production, gradient: gradient, targets: [subject], encoding: encoding,
                                                   planesPerPosition: architecture.inputPlanes, chunk: 65, plane: plane,
                                                   solutionFrom: nil) { _, _ in }
            guard let maps = measured.first else { throw MicroscopeError.refused("the saliency pass returned no maps") }
            let statuses = Dictionary(grouping: maps.editStatus, by: \.rawValue).mapValues(\.count)
            let rows = [
                AblationStatRow(label: "Target", value: "frozen margin of \(target.uci) against \(rival.uci)"),
                AblationStatRow(label: "Baselines", value: String(format: "edits %+.3f, occlusion %+.3f, fp32 %+.3f", maps.editBaseline,
                                                                  maps.occlusionBaseline, maps.gradientMargin)),
                AblationStatRow(label: "Edit statuses", value: statuses.keys.sorted().map { "\($0) \(statuses[$0] ?? 0)" }.joined(separator: ", ")),
                AblationStatRow(label: "Whole-board planes", value: String(format: "%+.4f", maps.wholeBoard)
                    + (InputGradientNetwork.trunkOnly(architecture) ? "; trunk only (Engram path not differentiated)" : "")),
                AblationStatRow(label: "Plane check", value: String(format: "halfmove-clock gradient %+.4g, central difference %+.4g (%@)",
                                                                    maps.continuousPlaneGradient, maps.continuousPlaneFiniteDifference,
                                                                    InputGradientNetwork.agrees(gradient: maps.continuousPlaneGradient,
                                                                                                finiteDifference: maps.continuousPlaneFiniteDifference)
                                                                        ? "agrees" : "disagrees")),
            ]
            return ([AblationPuzzleCard.SaliencyMap(method: "edits", values: maps.edits),
                     AblationPuzzleCard.SaliencyMap(method: "occlusion", values: maps.occlusion),
                     AblationPuzzleCard.SaliencyMap(method: "gradient × input", values: maps.gradientTimesInput)], rows, nil)
        }
    }

    /// A free position's saliency subject.
    struct FreeTarget: SaliencyTarget {
        let state: GameState
        let planes: [Float]
        let accepted: [ActivationPatching.MoveIndex]
        let rival: ActivationPatching.MoveIndex
        var name: String { "position \(FENParser.fen(from: state))" }
    }

    /// The engine of a run's model: the file at the manifest's path, refused
    /// unless it is still the run's (`AblationLivePass.loadRunModel`); tuned
    /// lenses from the model's F3 statistics (`statistics`: the card sources'
    /// `tunedLensStatistics`, the ones the model's lens product was fitted
    /// from, for the model's file SHA-256 `modelFileSHA256`).
    static func engine(runFolder: URL, modelFileSHA256: String,
                       statistics: AblationInsightProducts.Lookup<AblationInsightProducts.StatisticsSource>) throws -> Engine {
        let (file, _) = try AblationLivePass.loadRunModel(runFolder: runFolder)
        // Refused before the tuned lenses are fitted (the slow part).
        try Engine.requireReadable(file.architecture)
        let tuned: Result<[Int: LogitLensReadout.Map], Error>
        switch statistics {
        case .found(let located):
            tuned = Result {
                // The folder must still hold the data it was chosen for (the
                // lens product's, or discovery's): a folder replaced since
                // would fit another tuned lens than the card's ranks used.
                let source = located.value
                let manifestURL = source.folder.appendingPathComponent(ActivationStatsFile.manifestName)
                let manifest = try JSONDecoder().decode(ActivationStatsFile.Manifest.self, from: Data(contentsOf: manifestURL))
                guard manifest.dataSHA256 == source.dataSHA256 else {
                    throw MicroscopeError.refused("\(source.folder.path) now holds other statistics (data "
                        + "\(manifest.dataSHA256.prefix(12))…, chosen \(source.dataSHA256.prefix(12))…)")
                }
                return try LogitLensCLI.tunedLenses(statsURL: source.folder, fileSHA256: modelFileSHA256, arch: file.architecture).fits
                    .mapValues(\.map)
            }
        case .notAvailable(let reason):
            tuned = .failure(MicroscopeError.refused(reason))
        }
        return try Engine(architecture: file.architecture, weights: file.weights, tuned: tuned)
    }
}

/// The microscope's board editing: a piece placed or removed, the side to
/// move changed. A hand-edited position has no last move, so it has no
/// en-passant square; a castling right survives only while its king and rook
/// stand on their starting squares. `problem` names what makes a position
/// unusable (it is never evaluated then).
enum PositionMicroscopeEditing {
    /// `state` with `piece` (nil: empty) on board square `square`.
    static func placing(_ piece: Piece?, at square: Int, in state: GameState) -> GameState {
        var board = state.board
        board[square] = piece
        return normalized(board: board, currentPlayer: state.currentPlayer, from: state)
    }

    static func settingSideToMove(_ color: PieceColor, in state: GameState) -> GameState {
        normalized(board: state.board, currentPlayer: color, from: state)
    }

    private static func normalized(board: [Piece?], currentPlayer: PieceColor, from state: GameState) -> GameState {
        func holds(_ square: Int, _ type: PieceType, _ color: PieceColor) -> Bool {
            board[square] == Piece(type: type, color: color)
        }
        // Board squares: row 0 = rank 8 (a8 = 0, e8 = 4, h8 = 7), row 7 = rank 1 (a1 = 56, e1 = 60, h1 = 63).
        let whiteKing = holds(60, .king, .white), blackKing = holds(4, .king, .black)
        return GameState(board: board, currentPlayer: currentPlayer,
                         whiteKingsideCastle: state.whiteKingsideCastle && whiteKing && holds(63, .rook, .white),
                         whiteQueensideCastle: state.whiteQueensideCastle && whiteKing && holds(56, .rook, .white),
                         blackKingsideCastle: state.blackKingsideCastle && blackKing && holds(7, .rook, .black),
                         blackQueensideCastle: state.blackQueensideCastle && blackKing && holds(0, .rook, .black),
                         enPassantSquare: nil, halfmoveClock: state.halfmoveClock)
    }

    /// Why `state` is no position a game could hold, or nil. A pasted FEN is
    /// checked as an edited board is kept: castling rights only with their
    /// king and rook at home, an en-passant square only behind a pawn that
    /// just moved two squares, with the halfmove clock that move reset (the
    /// encoder's castling, en-passant and clock planes would otherwise
    /// describe an impossible position).
    static func problem(_ state: GameState) -> String? {
        for color in [PieceColor.white, .black] {
            let kings = state.board.filter { $0 == Piece(type: .king, color: color) }.count
            guard kings == 1 else { return "\(color == .white ? "White" : "Black") has \(kings) kings" }
        }
        let backRanks = Array(0..<8) + Array(56..<64)
        guard !backRanks.contains(where: { state.board[$0]?.type == .pawn }) else { return "a pawn stands on the first or last rank" }
        func holds(_ square: Int, _ type: PieceType, _ color: PieceColor) -> Bool {
            state.board[square] == Piece(type: type, color: color)
        }
        // Board squares: row 0 = rank 8 (a8 = 0, e8 = 4, h8 = 7), row 7 = rank 1 (a1 = 56, e1 = 60, h1 = 63).
        let rights: [(held: Bool, name: String, king: Int, rook: Int, color: PieceColor)] = [
            (state.whiteKingsideCastle, "K", 60, 63, .white), (state.whiteQueensideCastle, "Q", 60, 56, .white),
            (state.blackKingsideCastle, "k", 4, 7, .black), (state.blackQueensideCastle, "q", 4, 0, .black),
        ]
        for right in rights where right.held && !(holds(right.king, .king, right.color) && holds(right.rook, .rook, right.color)) {
            return "castling right \(right.name) without its king and rook on their starting squares"
        }
        if let target = state.enPassantSquare {
            // The pawn that moved two squares stands in front of the target
            // (from the mover's side), and the target and the square it left
            // are empty.
            let mover = state.currentPlayer
            let targetRow = mover == .white ? 2 : 5
            let pawnRow = mover == .white ? 3 : 4
            let originRow = mover == .white ? 1 : 6
            guard (0..<8).contains(target.col), target.row == targetRow,
                  holds(pawnRow * 8 + target.col, .pawn, mover.opposite),
                  state.board[target.row * 8 + target.col] == nil, state.board[originRow * 8 + target.col] == nil else {
                return "en-passant square \(BoardEncoder.squareName(target.row * 8 + target.col)) follows no pawn's two-square move"
            }
            // That pawn move just reset the halfmove clock.
            guard state.halfmoveClock == 0 else {
                return "an en-passant square with halfmove clock \(state.halfmoveClock): the pawn move it follows resets it to 0"
            }
        }
        guard !MoveGenerator.isInCheck(state, color: state.currentPlayer.opposite) else {
            return "the side not to move is in check"
        }
        return nil
    }
}

/// The microscope's fields as card sections (A11): each a value or "not
/// available: <reason>". The puzzle-only fields — the accepted move, the
/// history and the breaking units — appear only for a selected move and a
/// run puzzle's position (whose own card holds them).
enum PositionMicroscopeCard {
    enum Evaluation: Equatable {
        case notRun
        case running
        case failed(String)
        case done(PositionMicroscope.Reading)
    }

    static func sections(_ evaluation: Evaluation, selectedMove: String?,
                         matchingPuzzles: [AblationRunFolder.IndexedPuzzle]) -> [AblationCardSection] {
        let missing: AblationCardField?
        let result: PositionMicroscope.Reading?
        switch evaluation {
        case .notRun: (missing, result) = (.notAvailable("not evaluated yet (Evaluate runs the run's model on this board)"), nil)
        case .running: (missing, result) = (.loading, nil)
        case .failed(let reason): (missing, result) = (.notAvailable(reason), nil)
        case .done(let done): (missing, result) = (nil, done)
        }
        let live = "the run's model, live"
        return [
            AblationCardSection(title: "Top moves and value", producer: live, field: result.map(movesField) ?? missing ?? .loading),
            AblationCardSection(title: "Lens by depth (A4)", producer: live + " (raw; tuned from the model's F3 statistics)",
                                field: result.map(lensField) ?? missing ?? .loading),
            AblationCardSection(title: "Saliency (A6)", producer: live + " (production and the fp32 gradient network)",
                                field: result.map(saliencyField) ?? missing ?? .loading),
            AblationCardSection(title: "Accepted move", producer: "your selection and the run's puzzle here",
                                field: acceptedField(selectedMove: selectedMove, matching: matchingPuzzles)),
            AblationCardSection(title: "History and breaking units", producer: "the run's puzzle at this position",
                                field: puzzleField(selectedMove: selectedMove, matching: matchingPuzzles)),
        ]
    }

    /// The selected move, and whether the run's puzzle here accepts it.
    static func acceptedField(selectedMove: String?, matching: [AblationRunFolder.IndexedPuzzle]) -> AblationCardField {
        guard let selectedMove else { return .notAvailable("no move selected: the target is production's top move") }
        var rows = [AblationStatRow(label: "Selected", value: selectedMove)]
        rows += matching.map { puzzle in
            AblationStatRow(label: "Puzzle \(puzzle.index)", value: "accepts \(puzzle.accepted.joined(separator: " ")); the selected move is "
                + (puzzle.accepted.contains(selectedMove) ? "an accepted answer" : "not an accepted answer"))
        }
        return .rows(rows)
    }

    /// Where the puzzle-only fields are: the card of the one run puzzle at
    /// this position (the evaluation-relevant state, halfmove clock
    /// included), for a selected move.
    static func puzzleField(selectedMove: String?, matching: [AblationRunFolder.IndexedPuzzle]) -> AblationCardField {
        guard selectedMove != nil else { return .notAvailable("no move selected: the puzzle-only fields need one") }
        guard !matching.isEmpty else { return .notAvailable("the position is not a puzzle of this run") }
        guard matching.count == 1, let puzzle = matching.first else {
            return .notAvailable("the position is \(matching.count) puzzles of this run ("
                + matching.map { String($0.index) }.joined(separator: ", ") + "); open each from a puzzle list")
        }
        return .rows([AblationStatRow(label: "Puzzle", value: "this position is puzzle \(puzzle.index) of the run; its puzzle card holds them")])
    }

    static func movesField(_ result: PositionMicroscope.Reading) -> AblationCardField {
        .rows([
            AblationStatRow(label: "Top 5", value: result.top.map { String(format: "%@ %.1f%%", $0.uci, $0.prob * 100) }.joined(separator: ", ")),
            AblationStatRow(label: "Value (side to move)", value: AblationCardFormat.wdl(result.value[...])),
            AblationStatRow(label: "Target", value: "\(result.target) (\(result.targetIsSelected ? "selected" : "production's top move")), "
                + "rank \(result.targetRank.map(String.init) ?? "—")"),
            AblationStatRow(label: "Rival", value: result.rival ?? "none (one legal move)"),
        ])
    }

    static func lensField(_ result: PositionMicroscope.Reading) -> AblationCardField {
        guard !result.lens.isEmpty else {
            return .notAvailable(result.lensNotes.isEmpty ? "no lens could be built" : result.lensNotes.joined(separator: "; "))
        }
        var rows = result.lens.map { row in
            AblationStatRow(label: "\(row.kind) · block \(row.block)", value: String(format: "top %@ %.1f%%, target rank %@", row.topMove,
                                                                                     row.topProbability * 100,
                                                                                     row.targetRank.map(String.init) ?? "—"))
        }
        rows += result.lensNotes.enumerated().map { AblationStatRow(label: "Not built \($0.offset + 1)", value: $0.element) }
        return .rows(rows)
    }

    static func saliencyField(_ result: PositionMicroscope.Reading) -> AblationCardField {
        if let reason = result.saliencyUnavailable { return .notAvailable(reason) }
        return .rows(result.saliencyRows)
    }
}
