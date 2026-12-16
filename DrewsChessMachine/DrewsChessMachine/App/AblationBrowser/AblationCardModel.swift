import Foundation
import Observation

/// The browser's A11 cards: which card is open (the unit card of the
/// selected pass, a puzzle's card, the position microscope), the sources the
/// cards read (`AblationCardSources`, read once, off the main actor, the
/// first time a card opens) and the microscope's board and live result.
///
/// The unit card reads the browser's own unit models (statistics, similarity,
/// propagation) for the selected pass, so it always shows what the detail
/// view shows; opening it selects the pass first.
@MainActor
@Observable
final class AblationCardModel {
    enum Card: Identifiable, Equatable {
        case unit(passID: String)
        case puzzle(index: Int)
        case microscope

        var id: String {
            switch self {
            case .unit(let passID): return "unit|\(passID)"
            case .puzzle(let index): return "puzzle|\(index)"
            case .microscope: return "microscope"
            }
        }
    }

    enum SourcesState {
        case idle
        case loading
        case loaded(AblationCardSources)
    }

    enum MicroscopeState: Equatable {
        case idle
        case running
        case done(PositionMicroscope.Reading)
        case failed(String)
    }

    /// The open card (the sheet's item); nil closes it.
    var open: Card? {
        didSet { if open != oldValue { refreshPuzzleCard() } }
    }
    private(set) var sources: SourcesState = .idle
    /// The open puzzle card, built when its sources are read.
    private(set) var puzzleCard: AblationPuzzleCard?

    // MARK: Microscope

    /// The board being examined.
    private(set) var board: GameState = .starting
    /// The board's legal moves (UCI, sorted), for the move picker; set with
    /// the board.
    private(set) var legalMoves: [String] = AblationCardModel.legalMoves(of: .starting)
    /// The FEN field's text (applied with `applyFEN`).
    var fenText = FENParser.fen(from: .starting)
    /// Why the FEN field's text was refused, or nil.
    private(set) var fenProblem: String?
    /// The piece a board click places (nil: a click empties the square).
    var palettePiece: Piece? = Piece(type: .queen, color: .white)
    /// The move the target favours (UCI), or nil for production's top move.
    var selectedMove: String? {
        didSet {
            guard selectedMove != oldValue else { return }
            microscope = .idle
            requestGeneration += 1
        }
    }
    private(set) var microscope: MicroscopeState = .idle
    /// The run puzzles at this position (the state the network reads); one
    /// puzzle's card holds the puzzle-only fields.
    private(set) var matchingPuzzles: [AblationRunFolder.IndexedPuzzle] = []
    /// The microscope's engine, built once and touched only on
    /// `microscopeQueue`: an evaluation queued while the first build runs
    /// finds it there instead of building a second set of networks.
    private let engine = MicroscopeEngineSlot()
    /// Increases with every board change, selection change and evaluation
    /// start, so only the latest request's result is ever shown.
    private var requestGeneration = 0

    private let insightRoot: URL
    private static let sourcesQueue = DispatchQueue(label: "AblationCardModel.sources", qos: .userInitiated)
    /// The microscope's GPU work, one call at a time (never the cooperative pool).
    private static let microscopeQueue = DispatchQueue(label: "AblationCardModel.microscope", qos: .userInitiated)

    init(insightRoot: URL = AblationInsightProducts.defaultRoot) {
        self.insightRoot = insightRoot
    }

    /// Reads the sources once (`run`, and the filter's index when it is
    /// already loaded).
    func loadSourcesIfNeeded(run: AblationRun, index: AblationFilterIndex?) {
        guard case .idle = sources else { return }
        sources = .loading
        let root = insightRoot
        Self.sourcesQueue.async { [weak self] in
            let loaded = AblationCardSources.load(run: run, index: index, insightRoot: root)
            Task { @MainActor in
                guard let self else { return }
                self.sources = .loaded(loaded)
                self.refreshPuzzleCard(run: run)
                self.refreshMatchingPuzzle()
            }
        }
    }

    var loadedSources: AblationCardSources? {
        if case .loaded(let sources) = sources { return sources }
        return nil
    }

    private var run: AblationRun?

    /// Opens a card of `run`, reading the sources first when needed.
    func show(_ card: Card, run: AblationRun, index: AblationFilterIndex?) {
        self.run = run
        loadSourcesIfNeeded(run: run, index: index)
        open = card
    }

    private func refreshPuzzleCard(run explicitRun: AblationRun? = nil) {
        guard case .puzzle(let index) = open, let run = explicitRun ?? run, let sources = loadedSources else {
            puzzleCard = nil
            return
        }
        puzzleCard = AblationPuzzleCard.make(run: run, puzzle: index, sources: sources)
    }

    // MARK: Microscope editing

    func applyFEN() {
        do {
            let parsed = try FENParser.parse(fenText.trimmingCharacters(in: .whitespacesAndNewlines))
            if let problem = PositionMicroscopeEditing.problem(parsed) {
                fenProblem = problem
                return
            }
            fenProblem = nil
            setBoard(parsed)
        } catch {
            fenProblem = "the FEN does not parse: \(error.localizedDescription)"
        }
    }

    /// A board click: the palette's piece on `square`, or the square emptied
    /// when it already holds that piece.
    func squareClicked(_ square: Int) {
        let piece = board.board[square] == palettePiece ? nil : palettePiece
        setBoard(PositionMicroscopeEditing.placing(piece, at: square, in: board))
    }

    func setSideToMove(_ color: PieceColor) {
        setBoard(PositionMicroscopeEditing.settingSideToMove(color, in: board))
    }

    /// The board's side to move; setting it edits the board.
    var sideToMove: PieceColor {
        get { board.currentPlayer }
        set { if newValue != board.currentPlayer { setSideToMove(newValue) } }
    }

    /// Puts `fen` on the microscope's board (a puzzle card's position).
    func setBoard(fen: String) {
        fenText = fen
        applyFEN()
    }

    /// The legal moves (UCI, sorted) of a usable position; none for a board
    /// `PositionMicroscopeEditing.problem` refuses (move generation assumes
    /// one king of each side).
    nonisolated static func legalMoves(of state: GameState) -> [String] {
        guard PositionMicroscopeEditing.problem(state) == nil else { return [] }
        return MoveGenerator.legalMoves(for: state).map(\.uci).sorted()
    }

    private func setBoard(_ state: GameState) {
        board = state
        // The board shown is this one: an earlier FEN's refusal no longer
        // describes it (and would hide the board's own problem).
        fenProblem = nil
        legalMoves = Self.legalMoves(of: state)
        fenText = FENParser.fen(from: state)
        selectedMove = nil
        microscope = .idle
        requestGeneration += 1
        refreshMatchingPuzzle()
    }

    /// Why the board cannot be evaluated, or nil.
    var boardProblem: String? { PositionMicroscopeEditing.problem(board) }

    /// Whether Evaluate can run now: a usable board, the sources read, and
    /// no evaluation running.
    var canEvaluate: Bool {
        boardProblem == nil && loadedSources != nil && microscope != .running
    }


    private func refreshMatchingPuzzle() {
        guard let sources = loadedSources else {
            matchingPuzzles = []
            return
        }
        matchingPuzzles = (sources.puzzlesByPosition[AblationCardSources.PositionMatch(board)] ?? []).compactMap(sources.puzzle)
    }

    /// The one run puzzle at this position whose card the microscope links,
    /// with a move selected (the puzzle-only fields need one).
    var linkedPuzzle: Int? {
        guard selectedMove != nil, matchingPuzzles.count == 1 else { return nil }
        return matchingPuzzles.first?.index
    }

    // MARK: Microscope evaluation

    /// Evaluates the board live (`PositionMicroscope.Engine`, built once on
    /// the microscope's queue from the run's model).
    func evaluate() {
        guard boardProblem == nil, let run, let sources = loadedSources else { return }
        guard let model = sources.model.value, let products = sources.products.value else {
            microscope = .failed(sources.model.reason ?? sources.products.reason ?? "the run's model is not identified")
            return
        }
        let state = board
        let selected = selectedMove.flatMap { uci in MoveGenerator.legalMoves(for: state).first { $0.uci == uci } }
        let category = matchingPuzzles.first.flatMap { ProbeCategory(rawValue: $0.category) } ?? PositionMicroscope.freePositionCategory
        requestGeneration += 1
        let generation = requestGeneration
        microscope = .running
        let slot = engine
        let folder = run.folder
        Self.microscopeQueue.async { [weak self] in
            let outcome = Result { () -> PositionMicroscope.Reading in
                let engine = try slot.engine ?? PositionMicroscope.engine(runFolder: folder, modelFileSHA256: model.fileSHA256,
                                                                         statistics: products.tunedLensStatistics)
                slot.engine = engine
                return try engine.evaluate(state, selected: selected, category: category)
            }
            Task { @MainActor in
                guard let self, self.requestGeneration == generation else { return }
                switch outcome {
                case .success(let reading): self.microscope = .done(reading)
                case .failure(let error): self.microscope = .failed(error.localizedDescription)
                }
            }
        }
    }
}

/// The microscope's built engine. Read and written only on
/// `AblationCardModel.microscopeQueue` (serial), which orders every access;
/// that confinement is what makes it Sendable.
final class MicroscopeEngineSlot: @unchecked Sendable {
    var engine: PositionMicroscope.Engine?
}
