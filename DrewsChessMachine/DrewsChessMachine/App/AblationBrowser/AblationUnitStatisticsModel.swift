import Foundation
import Observation

/// The selected unit's R7 statistics (over the reference sample and, when the
/// run has the `puzzle-stats` product, over its puzzle set) and A5 feature
/// card, read from the run's statistics files
/// (`AblationRunFolder.siteStatistics`, `puzzleSetSiteStatistics` and
/// `quietMatches`, the one readers): a site's files are read once, off the
/// main actor, and published only for the request still current. Every
/// displayed string and board is prepared here when the selection or the
/// files change, so the views only show them; nothing is recomputed.
@MainActor
@Observable
final class AblationUnitStatisticsModel {
    enum SiteFile<Value> {
        case loading
        case loaded(Value)
        /// The run holds none for the site; the text says how to make one.
        case absent(String)
        case failed(String)
    }

    /// One board of the feature card, ready to draw.
    struct BoardPresentation {
        /// `GameState.board` order; empty squares when there is no board.
        let pieces: [Piece?]
        /// 1 on the channel's square (displayed frame), else 0.
        let mark: [Float]
        let line: String
        let caption: String
        let available: Bool

        static let unavailable = BoardPresentation(pieces: Array(repeating: nil, count: 64),
                                                   mark: Array(repeating: 0, count: 64), line: "—", caption: "", available: false)
    }

    private(set) var statistics: SiteFile<AblationSiteStatistics> = .absent("Select a unit")
    /// The same statistics over the run's puzzle set (`puzzle-stats`).
    private(set) var puzzleSetStatistics: SiteFile<AblationSiteStatistics> = .absent("Select a unit")
    private(set) var quiet: SiteFile<ActivationQuietMatches.File> = .absent("Select a unit")
    /// The statistics rows of the selected unit.
    private(set) var rows: [AblationStatRow] = []
    /// The selected channel's feature cards.
    private(set) var cards: [ActivationQuietMatches.Card] = []
    private(set) var stepperLabel = "Top board 0 of 0"
    private(set) var top = BoardPresentation.unavailable
    private(set) var match = BoardPresentation.unavailable
    private(set) var caption = ""
    /// The feature card shown (an index into `cards`).
    var cardIndex = 0 {
        didSet { if cardIndex != oldValue { presentCard() } }
    }
    private var unitIndex: Int?
    private var themes = "—"
    private var site: String?
    private var generation = 0
    let runFolder: URL

    init(runFolder: URL) {
        self.runFolder = runFolder
    }

    /// Shows `pass`'s unit (nil: none; a whole-site unit has no row).
    func select(pass: AblationRun.Pass?) {
        unitIndex = pass?.index
        themes = pass.map { pass in
            pass.specialists.isEmpty ? "none flagged"
                : pass.specialists.map { AblationBrowserModel.groupLabel(kind: $0.kind, key: $0.key) }.joined(separator: ", ")
        } ?? "—"
        let site = pass?.site
        if site != self.site {
            self.site = site
            load(site: site)
        }
        present()
    }

    private func load(site: String?) {
        generation += 1
        let requested = generation
        guard let site else {
            statistics = .absent("Select a unit")
            puzzleSetStatistics = .absent("Select a unit")
            quiet = .absent("Select a unit")
            return
        }
        statistics = .loading
        puzzleSetStatistics = .loading
        quiet = .loading
        let folder = runFolder
        Self.queue.async { [weak self] in
            let loaded = Self.read(folder: folder, site: site)
            Task { @MainActor in
                guard let self, self.generation == requested else { return }
                self.statistics = loaded.statistics
                self.puzzleSetStatistics = loaded.puzzleSetStatistics
                self.quiet = loaded.quiet
                self.present()
            }
        }
    }

    private static let queue = DispatchQueue(label: "AblationUnitStatisticsModel.load", qos: .userInitiated)

    private func present() {
        rows = Self.rows(statistics, unit: unitIndex) + Self.puzzleSetRows(puzzleSetStatistics, unit: unitIndex)
        if case .loaded(let file) = quiet, let unitIndex {
            cards = Self.cards(in: file, unit: unitIndex)
        } else {
            cards = []
        }
        switch quiet {
        case .loading: caption = "Reading…"
        case .absent(let text), .failed(let text): caption = text
        case .loaded: caption = cards.isEmpty ? "No cards for this unit (cards are made per channel of a site)."
            : "Ablation themes: \(themes)"
        }
        if cardIndex != 0 { cardIndex = 0 } else { presentCard() }
    }

    private func presentCard() {
        stepperLabel = "Top board \(cards.isEmpty ? 0 : cardIndex + 1) of \(cards.count)"
        let card = cards.indices.contains(cardIndex) ? cards[cardIndex] : nil
        top = card.map { Self.present($0.top, caption: $0.top.game) } ?? .unavailable
        match = card.map { card in
            card.match.map { Self.present($0, caption: Self.matchNote(card)) }
                ?? BoardPresentation(pieces: BoardPresentation.unavailable.pieces, mark: BoardPresentation.unavailable.mark,
                                     line: "—", caption: Self.matchNote(card), available: false)
        } ?? .unavailable
    }

    /// The feature cards of channel `unit` (none for a unit without a
    /// channel entry): the feature card view's and the unit card's (A11).
    nonisolated static func cards(in file: ActivationQuietMatches.File, unit: Int) -> [ActivationQuietMatches.Card] {
        file.channels.first { $0.index == unit }?.cards ?? []
    }

    nonisolated static func matchNote(_ card: ActivationQuietMatches.Card) -> String {
        guard let distance = card.hammingDistance else { return "no board below the median in another game" }
        return distance == 0 ? "same 3×3 neighbourhood" : "\(distance) of 9 neighbourhood squares differ"
    }

    nonisolated static func present(_ board: ActivationQuietMatches.Board, caption: String) -> BoardPresentation {
        let state: GameState
        do {
            state = try FENParser.parse(board.fen)
        } catch {
            return BoardPresentation(pieces: BoardPresentation.unavailable.pieces, mark: BoardPresentation.unavailable.mark,
                                     line: "—", caption: "unreadable FEN: \(error.localizedDescription)", available: false)
        }
        var mark = [Float](repeating: 0, count: 64)
        if mark.indices.contains(board.boardSquare) { mark[board.boardSquare] = 1 }
        return BoardPresentation(pieces: state.board, mark: mark,
                                 line: String(format: "%@  activation %+.3f", board.algebraic, board.activation),
                                 caption: caption, available: true)
    }

    nonisolated static func rows(_ statistics: SiteFile<AblationSiteStatistics>, unit: Int?) -> [AblationStatRow] {
        switch statistics {
        case .loading: return [AblationStatRow(label: "Reading", value: "…")]
        case .absent(let text), .failed(let text): return [AblationStatRow(label: "None", value: text)]
        case .loaded(let file):
            guard let unit, file.summaries.indices.contains(unit) else {
                return [AblationStatRow(label: "None", value: "a whole-site unit has no statistics row")]
            }
            return rows(file, unit: unit)
        }
    }

    nonisolated static func rows(_ file: AblationSiteStatistics, unit: Int) -> [AblationStatRow] {
        let s = file.summaries[unit]
        let w = file.weights.units.indices.contains(unit) ? file.weights.units[unit] : nil
        func number(_ value: Double?) -> String { value.map { String(format: "%+.4f", $0) } ?? "—" }
        // σ as R8 reads it (`UnitSummary.exactStandardDeviation`): 0 for a
        // unit whose every observation was equal, whatever rounding the
        // stored σ kept.
        let sigma = s.exactStandardDeviation
        let offset: String
        if sigma > 0 {
            offset = String(format: "%.2f", abs(s.mean) / sigma)
        } else {
            offset = s.mean == 0 ? "— (always 0)" : "∞ (constant)"
        }
        return [
            AblationStatRow(label: "Mean / std", value: "\(number(s.mean)) / \(number(sigma))  (|mean| / std \(offset))"),
            AblationStatRow(label: "Mean |x|, > 0", value: "\(number(s.meanAbs)), \(String(format: "%.1f%%", s.fractionPositive * 100))"),
            AblationStatRow(label: "Min / max", value: "\(number(s.minimum)) / \(number(s.maximum))"),
            AblationStatRow(label: "Spatial std", value: file.squares > 1 ? number(s.spatialStandardDeviation) : "— (no squares)"),
            AblationStatRow(label: "Weights in / out", value: "\(number(w?.incomingL2)) / \(number(w?.outgoingL2))"),
            AblationStatRow(label: "Norm γ / β, β/|γ|", value: "\(number(w?.normGamma)) / \(number(w?.normBeta)), \(number(w?.betaOverAbsGamma))"),
            AblationStatRow(label: "Sample", value: "\(file.sample.rowsDescription); readback "
                + "\(file.readback.solveDifferences) of \(file.readback.puzzles) puzzles off production"
                + (file.readback.differenceAllowed ? " (outside tolerance, allowed by name)" : "")
                + (file.weights.note.map { "; weights: \($0)" } ?? "")),
        ]
    }

    /// The selected unit's puzzle-set statistics rows: none while reading or
    /// when the run has no `puzzle-stats` product (it is optional), the
    /// failure when the file is refused, else mean / std, min / max and the
    /// rows, each label marked as the puzzle set's.
    nonisolated static func puzzleSetRows(_ statistics: SiteFile<AblationSiteStatistics>, unit: Int?) -> [AblationStatRow] {
        switch statistics {
        case .loading, .absent: return []
        case .failed(let text): return [AblationStatRow(label: "Puzzle set", value: text)]
        case .loaded(let file):
            guard let unit, file.summaries.indices.contains(unit) else { return [] }
            let s = file.summaries[unit]
            func number(_ value: Double) -> String { String(format: "%+.4f", value) }
            return [
                AblationStatRow(label: "Puzzle set mean / std", value: "\(number(s.mean)) / \(number(s.exactStandardDeviation))"),
                AblationStatRow(label: "Puzzle set min / max", value: "\(number(s.minimum)) / \(number(s.maximum))"),
                AblationStatRow(label: "Puzzle set rows", value: file.sample.rowsDescription),
            ]
        }
    }

    nonisolated private static func read(folder: URL, site: String)
        -> (statistics: SiteFile<AblationSiteStatistics>, puzzleSetStatistics: SiteFile<AblationSiteStatistics>,
            quiet: SiteFile<ActivationQuietMatches.File>) {
        let run: AblationRunFolder.StoredRun
        do {
            run = try AblationRunFolder.readStoredRun(folder)
        } catch {
            return (.failed(error.localizedDescription), .failed(error.localizedDescription), .failed(error.localizedDescription))
        }
        let statistics: SiteFile<AblationSiteStatistics>
        do {
            statistics = try AblationRunFolder.siteStatistics(runFolder: folder, run: run, site: site).map { .loaded($0) }
                ?? .absent("No statistics for \(site) (--ablation-analysis … --ablation-product stats)")
        } catch {
            statistics = .failed(error.localizedDescription)
        }
        let puzzleSetStatistics: SiteFile<AblationSiteStatistics>
        do {
            puzzleSetStatistics = try AblationRunFolder.puzzleSetSiteStatistics(runFolder: folder, run: run, site: site)
                .map { .loaded($0) } ?? .absent("No puzzle-set statistics for \(site) (--ablation-product puzzle-stats)")
        } catch {
            puzzleSetStatistics = .failed(error.localizedDescription)
        }
        let quiet: SiteFile<ActivationQuietMatches.File>
        do {
            quiet = try AblationRunFolder.quietMatches(runFolder: folder, run: run, site: site).map { .loaded($0) }
                ?? .absent("No feature cards for \(site) (--activation-stats … --quiet-matches \(site) --ablation-run)")
        } catch {
            quiet = .failed(error.localizedDescription)
        }
        return (statistics, puzzleSetStatistics, quiet)
    }
}
