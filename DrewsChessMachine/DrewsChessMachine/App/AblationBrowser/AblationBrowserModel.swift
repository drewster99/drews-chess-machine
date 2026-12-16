import Foundation
import Observation

/// The Ablation Browser's state: the run being read, the method shown and
/// the selected pass. Loads the folder on a GCD queue (synchronous file work
/// never runs on the main actor or the cooperative pool).
@MainActor
@Observable
final class AblationBrowserModel {
    enum State {
        case loading
        case loaded(AblationRun)
        case failed(String)
    }

    private(set) var state: State = .loading
    /// The method the map shows. Switching it moves the selection to the
    /// same unit's pass of the new method (none when that unit has no such
    /// pass), so the detail, the exemplars and the board always show the
    /// method the map does.
    var method = "zero" {
        didSet {
            guard method != oldValue else { return }
            if let run {
                filter.use(method: method, passes: run.filterPasses(method: method))
                boardHeat.use(run: run, method: method)
            }
            refreshThemeGrid()
            // Lists and pinned cells of the old method describe other passes.
            clearPuzzleList()
            clickedOutsideOverlay()
            guard let passID = selectedPassID else { return }
            selectedPassID = Self.passID(matching: passID, method: method, in: run)
        }
    }

    /// The middle column's views.
    enum CenterTab: String, CaseIterable, Identifiable {
        case map = "Map"
        case themeGrids = "Theme grids"
        case themeLookup = "Theme lookup"
        case filter = "Filter"
        case compare = "Compare"
        case checkpoints = "Checkpoints"
        case similarity = "Similarity"
        case board = "Board"
        case network3D = "3D"

        var id: String { rawValue }
    }

    var centerTab: CenterTab = .map {
        didSet {
            // Leaving the grids is a click outside its pinned cell.
            if centerTab != oldValue { clickedOutsideOverlay() }
        }
    }
    /// The one shared puzzle filter (R11 / R12).
    let filter: AblationPuzzleFilterModel
    /// The one open overlay (a theme-grid cell's popover, a hover preview),
    /// closed only through its rules (R3).
    var overlay = AblationOverlayState()
    /// The sites whose units the theme grids list.
    var gridSites: [String] = [] {
        didSet {
            guard gridSites != oldValue else { return }
            refreshThemeGrid()
            // A pinned cell may belong to a site no longer shown.
            clickedOutsideOverlay()
        }
    }
    /// The theme grids' data for `gridSites` and `method`.
    private(set) var themeGrid: AblationThemeTables.Grid?
    /// The theme the theme-first lookup ranks units for.
    var lookupTheme: AblationTheme?
    /// Two-pass comparisons (S1).
    let compare: AblationCompareModel
    /// A lineage's checkpoint history (A1), opened on its own.
    let checkpoints = AblationCheckpointHistoryModel()
    /// The run's unit similarity (R2), read from `similarity/<method>.bin`.
    let similarity: AblationSimilarityModel
    /// The selected unit's R7 statistics and A5 feature card.
    let unitStatistics: AblationUnitStatisticsModel
    /// The selected unit's propagation (R8), read from `analysis/propagation/`.
    let propagation: AblationPropagationModel
    /// R6's board heat maps of the run's spatial passes.
    let boardHeat = AblationBoardHeatModel()
    /// A11's unit card, puzzle cards and position microscope.
    let cards = AblationCardModel()
    /// R9's 3D view of the network.
    let network3D = Network3DTabModel()

    /// A pass's puzzles under a filter: the puzzles it loses and gains.
    struct PuzzleList: Equatable {
        let passID: String
        let unit: String
        let method: String
        let title: String
        let lost: [Int]
        let gained: [Int]
    }

    /// The puzzle list shown beside the filter table or a grid cell.
    private(set) var puzzleList: PuzzleList?
    private(set) var puzzleListFailure: String?
    /// The puzzle (row of `puzzles.json`) shown on the board.
    var selectedPuzzle: Int? {
        didSet {
            guard selectedPuzzle != oldValue else { return }
            live = .idle
        }
    }

    /// The on-demand live pass's state for the selected puzzle.
    enum LiveState: Equatable {
        case idle
        case running
        case done(AblationLivePass.Result)
        case failed(String)
    }

    private(set) var live: LiveState = .idle
    private let livePass: AblationLivePass
    /// The selected pass's `AblationRun.Pass.id`.
    var selectedPassID: String? {
        didSet {
            guard selectedPassID != oldValue else { return }
            exemplars = nil
            selectedExemplar = nil
            if let selectedPassID { loadExemplars(passID: selectedPassID) }
        }
    }
    /// The selected pass's exemplars (`exemplars/<unit>.<method>.json`); nil
    /// while loading or when the run recorded none.
    private(set) var exemplars: AblationExemplar.Lists?
    var selectedExemplar: AblationExemplar?
    /// The run's site glossary, read from its model file after the run
    /// loads; nil while reading.
    private(set) var glossary: AblationRunGlossary?

    let folder: URL

    init(folder: URL) {
        self.folder = folder
        filter = AblationPuzzleFilterModel(runFolder: folder)
        compare = AblationCompareModel(runFolder: folder)
        livePass = AblationLivePass(runFolder: folder)
        similarity = AblationSimilarityModel(runFolder: folder)
        unitStatistics = AblationUnitStatisticsModel(runFolder: folder)
        propagation = AblationPropagationModel(runFolder: folder)
    }

    func open() {
        let folder = self.folder
        Self.loadQueue.async { [weak self] in
            let result = Result { try AblationRun.load(folder: folder) }
            Task { @MainActor in
                guard let self else { return }
                switch result {
                case .success(let run):
                    self.state = .loaded(run)
                    if !run.manifest.methods.contains(self.method), let first = run.manifest.methods.first {
                        self.method = first
                    }
                    // R6: on a spatial map, mean ablation first where it
                    // was run (a zeroed rank at a convolution site adds an
                    // artificial edge).
                    if run.passes.contains(where: { $0.spatial != nil && $0.method == AblationMapCLI.Method.mean.rawValue }) {
                        self.method = AblationMapCLI.Method.mean.rawValue
                    }
                    // Compare's method picker lists the run's methods only.
                    self.compare.method = self.method
                    self.filter.use(method: self.method, passes: run.filterPasses(method: self.method))
                    self.boardHeat.use(run: run, method: self.method)
                    // The first site after the input planes; `gridSites` refreshes the grid.
                    self.gridSites = run.manifest.sites.first(where: { $0.id != AblationSiteID.inputPlanes.description }).map { [$0.id] } ?? []
                    self.loadGlossary()
                case .failure(let error):
                    self.state = .failed(error.localizedDescription)
                }
            }
        }
    }

    private static let loadQueue = DispatchQueue(label: "AblationBrowserModel.load", qos: .userInitiated)

    /// Reads the glossary on the load queue (it hashes the model file).
    private func loadGlossary() {
        let folder = self.folder
        Self.loadQueue.async { [weak self] in
            let glossary = AblationRunGlossary.load(folder: folder)
            Task { @MainActor in
                self?.glossary = glossary
            }
        }
    }

    /// Reads one pass's exemplars on the load queue; a run made before
    /// exemplars were recorded has none (the list stays empty).
    private func loadExemplars(passID: String) {
        let url = folder.appendingPathComponent("exemplars").appendingPathComponent("\(passID).json")
        Self.loadQueue.async { [weak self] in
            let lists: AblationExemplar.Lists?
            if FileManager.default.fileExists(atPath: url.path) {
                do {
                    lists = try JSONDecoder().decode(AblationExemplar.Lists.self, from: Data(contentsOf: url))
                } catch {
                    SessionLogger.shared.log("[ABLATION] browser: \(url.path) unreadable: \(error.localizedDescription)")
                    lists = nil
                }
            } else {
                lists = nil
            }
            Task { @MainActor in
                guard let self, self.selectedPassID == passID else { return }
                self.exemplars = lists
            }
        }
    }

    // MARK: - Theme grids, overlays and previews

    private func refreshThemeGrid() {
        guard let run else {
            themeGrid = nil
            return
        }
        themeGrid = AblationThemeTables.grid(run: run, sites: gridSites, method: method)
    }

    /// The overlay anchor of a theme-grid cell (pass IDs, kinds and keys
    /// never hold "|").
    static func gridCellAnchor(passID: String, theme: AblationTheme) -> String {
        "cell|\(passID)|\(theme.kind)|\(theme.key)"
    }

    /// The cell a `gridCellAnchor` names, or nil for another anchor.
    static func gridCell(fromAnchor anchor: String) -> (passID: String, theme: AblationTheme)? {
        let parts = anchor.split(separator: "|", omittingEmptySubsequences: false).map(String.init)
        guard parts.count == 4, parts[0] == "cell" else { return nil }
        return (parts[1], AblationTheme(kind: parts[2], key: parts[3]))
    }

    /// A theme-grid cell was clicked: with no overlay open it pins the
    /// cell's popover; a click on another cell closes the open one (the
    /// next click pins), as the report's tip does (R3).
    func gridCellClicked(passID: String, theme: AblationTheme) {
        let anchor = Self.gridCellAnchor(passID: passID, theme: theme)
        if let open = overlay.overlay, open.kind != .hoverPreview {
            overlay.cellSelected(anchor)
        } else {
            overlay.open(AblationOverlayState.Overlay(kind: .cellPopover, anchor: anchor))
        }
        syncPreview()
    }

    /// The pointer is over `theme` (a grid column, a profile row): preview
    /// its stored cells on the map unless a pinned overlay is open.
    func hoverBegan(theme: AblationTheme) {
        guard let run else { return }
        overlay.hoverBegan("theme|\(theme.kind)|\(theme.key)")
        if overlay.overlay?.kind == .hoverPreview { filter.previewTheme(theme, run: run) }
    }

    func hoverEnded() {
        overlay.hoverEnded()
        syncPreview()
    }

    func escapePressed() {
        overlay.escapePressed()
        syncPreview()
    }

    func closeButtonPressed() {
        overlay.closeButtonPressed()
        syncPreview()
    }

    func clickedOutsideOverlay() {
        overlay.clicked(insideOverlay: false)
        syncPreview()
    }

    /// The map's preview exists exactly while a hover-preview overlay is
    /// open (one source: the overlay state).
    private func syncPreview() {
        // The open card exists exactly while a card overlay is open (one
        // source: the overlay state), so a card closes on the same four
        // paths as every overlay.
        if overlay.overlay?.kind != .card { cards.open = nil }
        guard overlay.overlay?.kind != .hoverPreview else { return }
        filter.clearPreview()
    }

    // MARK: - Puzzle lists and the live pass

    /// Lists the puzzles `filter` keeps that the pass `passID` loses and
    /// gains (from the run's index, not only the stored exemplars).
    func showPuzzles(passID: String, title: String, filter: AblationPuzzleFilter) {
        guard let run, let pass = run.passes.first(where: { $0.id == passID }) else { return }
        guard let index = self.filter.index else {
            self.filter.loadIndexIfNeeded()
            puzzleListFailure = "Loading the run's index… select again once it is loaded."
            return
        }
        do {
            let changed = try index.changedPuzzles(passID: passID, site: pass.site, filter: filter)
            puzzleList = PuzzleList(passID: passID, unit: pass.unit, method: pass.method, title: title,
                                    lost: changed.lost, gained: changed.gained)
            puzzleListFailure = nil
        } catch {
            puzzleList = nil
            puzzleListFailure = error.localizedDescription
        }
        selectedPuzzle = nil
    }

    private func clearPuzzleList() {
        puzzleList = nil
        puzzleListFailure = nil
        selectedPuzzle = nil
    }

    /// Runs the live pass for the selected puzzle and the listed pass.
    func runLivePass() {
        guard let list = puzzleList, let puzzle = selectedPuzzle, let index = filter.index,
              index.puzzles.indices.contains(puzzle) else { return }
        guard let method = AblationMapCLI.Method(rawValue: list.method) else {
            live = .failed("unknown method \(list.method)")
            return
        }
        live = .running
        livePass.score(puzzle: index.puzzles[puzzle], unitName: list.unit, method: method) { [weak self] outcome in
            guard let self, self.selectedPuzzle == puzzle, self.puzzleList == list else { return }
            switch outcome {
            case .success(let result): self.live = .done(result)
            case .failure(let error): self.live = .failed(error.localizedDescription)
            }
        }
    }

    var run: AblationRun? {
        if case .loaded(let run) = state { return run }
        return nil
    }

    // MARK: - Cards (A11)

    /// Opens the unit card of pass `passID`, selecting it first: the card
    /// reads the unit models the selection drives.
    func openUnitCard(passID: String) {
        selectedPassID = passID
        openCard(.unit(passID: passID))
    }

    /// Opens the card of puzzle `index` (row of `puzzles.json`).
    func openPuzzleCard(_ index: Int) {
        openCard(.puzzle(index: index))
    }

    /// Opens `card` as the browser's one overlay (R3's rules close it): every
    /// card, and every move between cards, comes through here, so the
    /// overlay's anchor always names the card shown.
    private func openCard(_ card: AblationCardModel.Card) {
        guard let run else { return }
        overlay.open(AblationOverlayState.Overlay(kind: .card, anchor: card.id))
        syncPreview()
        cards.show(card, run: run, index: filter.index)
    }

    /// The microscope on `fen` (a puzzle card's "examine").
    func openMicroscope(fen: String) {
        cards.setBoard(fen: fen)
        openCard(.microscope)
    }

    /// Why the last link to a card found no puzzle, or nil.
    private(set) var cardLinkProblem: String?

    /// Opens the run's card of the puzzle a history row names
    /// (`historyRowID`, `HistoryProduct.rowID`): the run's row `historyIndex`
    /// when it holds that puzzle, else the row holding it. A Lichess ID names
    /// one puzzle in any set; a puzzle without one is named by its set name,
    /// which matches only when the history's set is the run's
    /// (`historySetFingerprintSHA256`). Reads the run's puzzles (the cards' sources) on the first
    /// request; a run whose puzzles cannot be read says why.
    func openPuzzleCard(historyRowID: String, historyIndex: Int, historySetFingerprintSHA256: String?) {
        guard let run else { return }
        guard let sources = cards.loadedSources else {
            cards.loadSourcesIfNeeded(run: run, index: filter.index)
            cardLinkProblem = "Reading the run's puzzles… click again once they are read."
            return
        }
        guard let puzzles = sources.puzzles.value else {
            cardLinkProblem = sources.puzzles.reason
            return
        }
        let sameSet = historySetFingerprintSHA256 != nil && historySetFingerprintSHA256 == run.manifest.set.fingerprintSHA256
        let names = { (puzzle: AblationRunFolder.IndexedPuzzle) in
            HistoryProduct.names(puzzle, rowID: historyRowID, sameSet: sameSet)
        }
        guard let row = sources.puzzle(historyIndex).flatMap({ names($0) ? $0.index : nil })
                ?? puzzles.first(where: names)?.index else {
            cardLinkProblem = "The open run has no puzzle \(historyRowID)."
            return
        }
        cardLinkProblem = nil
        openPuzzleCard(row)
    }

    func openMicroscope() {
        openCard(.microscope)
    }

    var selectedPass: AblationRun.Pass? {
        guard let run, let id = selectedPassID else { return nil }
        return run.passes.first { $0.id == id }
    }

    /// The pass of `method` for the unit of pass `passID` (`<unit>.<method>`),
    /// or nil when the run has none.
    static func passID(matching passID: String, method: String, in run: AblationRun?) -> String? {
        guard let run, let pass = run.passes.first(where: { $0.id == passID }) else { return nil }
        return run.passes.first { $0.unit == pass.unit && $0.method == method }?.id
    }

    /// The category label (`ProbeCategory.lichessThemeID`, else the raw key).
    nonisolated static func categoryLabel(_ key: String) -> String {
        ProbeCategory(rawValue: key)?.lichessThemeID ?? key
    }

    /// A breakdown group's label (`AblationTheme.label`).
    nonisolated static func groupLabel(kind: String, key: String) -> String {
        AblationTheme(kind: kind, key: key).label
    }
}
