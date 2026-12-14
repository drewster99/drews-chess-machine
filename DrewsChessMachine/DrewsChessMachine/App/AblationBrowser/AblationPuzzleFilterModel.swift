import Foundation
import Observation

/// The browser's one shared puzzle filter (`NETWORK_INSIGHT_PLAN.md` R11 /
/// R12): the filter being edited, the run's index loaded for it, and the
/// latest result. Hovering a theme previews its stored cell (no recompute);
/// clicking adds it and recomputes. The index load and every recompute run
/// on a GCD queue, never on the main actor; a result is published only if
/// the filter and method it was computed for are still the current ones.
@MainActor
@Observable
final class AblationPuzzleFilterModel {
    enum IndexState {
        case notLoaded
        case loading
        case loaded(AblationFilterIndex)
        case failed(String)
    }

    private(set) var indexState: IndexState = .notLoaded
    /// Seconds the index took to load (shown, no target).
    private(set) var indexLoadSeconds: Double?
    /// The filter being edited; every change recomputes.
    var filter = AblationPuzzleFilter() {
        didSet {
            guard filter != oldValue else { return }
            recompute()
        }
    }
    private(set) var result: AblationFilterResult?
    private(set) var computing = false
    private(set) var failure: String?
    /// Seconds from a recompute's start to its publication on the main
    /// actor (counting, statistics, BY and the publish; the 100 ms target).
    private(set) var publishSeconds: Double?
    /// The theme a hover previews, with each pass's stored Δ solve rate.
    private(set) var preview: (theme: AblationTheme, deltas: [String: Double])?

    let runFolder: URL
    private var method = "zero"
    private var passes: [AblationFilterPass] = []
    private static let queue = DispatchQueue(label: "AblationPuzzleFilterModel", qos: .userInitiated)

    init(runFolder: URL) {
        self.runFolder = runFolder
    }

    var index: AblationFilterIndex? {
        if case .loaded(let index) = indexState { return index }
        return nil
    }

    /// The rating bands the run's puzzles cover, as presets.
    var ratingBands: [ClosedRange<Int>] {
        guard let index else { return [] }
        let lows = Set(index.puzzles.compactMap { $0.rating.map(AblationSummary.ratingBandLow) })
        return lows.sorted().map { $0...($0 + AblationSummary.ratingBucketWidth - 1) }
    }

    /// The lowest and highest rating of the run's puzzles.
    var ratingExtent: ClosedRange<Int>? {
        guard let ratings = index?.puzzles.compactMap(\.rating), let low = ratings.min(), let high = ratings.max() else { return nil }
        return low...high
    }

    /// Each pass's Δ solve rate the map shows: a hover's stored cell, else
    /// the computed filter's (nil: no filter shown).
    var displayedDeltas: [String: Double]? {
        if let preview { return preview.deltas }
        // ST4: a filter under `minimumCellPuzzles` shows counts only, no rates.
        guard let result, !result.filter.keepsEverything, result.puzzles >= AblationSummary.minimumCellPuzzles else { return nil }
        var deltas: [String: Double] = [:]
        for unit in result.units {
            if let stats = unit.statistics { deltas[unit.passID] = stats.deltaSolveRate }
        }
        return deltas
    }

    /// What the map's filter row shows.
    var displayedLabel: String? {
        if let preview { return "preview: \(preview.theme.label) (stored cell)" }
        guard let result, !result.filter.keepsEverything else { return nil }
        return "filter: \(result.filter.description) · \(AblationFilterResult.exploratoryLabel)"
    }

    // MARK: - Editing

    /// Adds `theme` to the filter, or removes it when it is there: a
    /// category or tag as a theme; a rating band as the rating range (ST6:
    /// the band's filter equals its stored cell), back to the full range
    /// when it is the range already. Every view's "add to filter" goes
    /// through here.
    func toggle(_ theme: AblationTheme) {
        guard theme.kind == AblationSummary.Kind.rating else {
            if filter.themes.contains(theme) { filter.themes.remove(theme) } else { filter.themes.insert(theme) }
            return
        }
        guard let band = AblationSummary.ratingBandBounds(theme.key) else {
            failure = "\(theme.key) is not a rating band"
            return
        }
        filter.rating = filter.rating == .bounded(band) ? .full : .bounded(band)
    }

    func clear() {
        filter = AblationPuzzleFilter()
    }

    /// The method and passes the filter counts (the map's method).
    func use(method: String, passes: [AblationFilterPass]) {
        guard method != self.method || passes != self.passes else { return }
        self.method = method
        self.passes = passes
        recompute()
    }

    /// Hover: `theme`'s stored cell per pass of the current method (the
    /// browser model opens and clears it with its hover-preview overlay).
    func previewTheme(_ theme: AblationTheme, run: AblationRun) {
        var deltas: [String: Double] = [:]
        for pass in run.passes where pass.method == method {
            // ST4: a small cell shows counts only.
            if let cell = run.cell(of: pass, theme: theme), !cell.small { deltas[pass.id] = cell.deltaSolveRate }
        }
        preview = (theme, deltas)
    }

    func clearPreview() {
        preview = nil
    }

    // MARK: - Loading and recomputing

    /// Loads the index once (on the first filter use or the Filter tab).
    func loadIndexIfNeeded() {
        guard case .notLoaded = indexState else { return }
        indexState = .loading
        let folder = runFolder
        Self.queue.async { [weak self] in
            let start = DispatchTime.now().uptimeNanoseconds
            let loaded = Result { try AblationFilterIndex.load(runFolder: folder) }
            let seconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
            Task { @MainActor in
                guard let self else { return }
                switch loaded {
                case .success(let index):
                    self.indexState = .loaded(index)
                    self.indexLoadSeconds = seconds
                    self.recompute()
                case .failure(let error):
                    self.indexState = .failed(error.localizedDescription)
                }
            }
        }
    }

    private func recompute() {
        guard let index else {
            loadIndexIfNeeded()
            return
        }
        let filter = self.filter, method = self.method, passes = self.passes
        computing = true
        let start = DispatchTime.now().uptimeNanoseconds
        Self.queue.async { [weak self] in
            let outcome = Result { try index.compute(filter, method: method, passes: passes) }
            Task { @MainActor in
                guard let self, self.filter == filter, self.method == method, self.passes == passes else { return }
                self.computing = false
                switch outcome {
                case .success(let result):
                    self.result = result
                    self.failure = nil
                    self.publishSeconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
                case .failure(let error):
                    // No result is left showing numbers of another filter.
                    self.result = nil
                    self.failure = error.localizedDescription
                }
            }
        }
    }
}
