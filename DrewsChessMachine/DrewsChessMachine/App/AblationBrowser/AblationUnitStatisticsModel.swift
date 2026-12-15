import Foundation
import Observation

/// The selected unit's R7 statistics and A5 feature card, read from the
/// run's statistics files (`AblationRunFolder.siteStatistics` and
/// `quietMatches`, the one readers): a site's files are read once, off the
/// main actor, and published only for the request still current. Nothing
/// is recomputed here.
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

    private(set) var statistics: SiteFile<AblationSiteStatistics> = .absent("Select a unit")
    private(set) var quiet: SiteFile<ActivationQuietMatches.File> = .absent("Select a unit")
    /// The selected unit's index in its site, or nil for a whole-site unit.
    private(set) var unitIndex: Int?
    /// The feature card shown (an index into the channel's cards).
    var cardIndex = 0
    private var site: String?
    private var generation = 0
    let runFolder: URL

    init(runFolder: URL) {
        self.runFolder = runFolder
    }

    /// Shows `site`'s unit `index` (nil: the whole site, which has no
    /// statistics row).
    func select(site: String?, index: Int?) {
        unitIndex = index
        cardIndex = 0
        guard site != self.site else { return }
        self.site = site
        generation += 1
        let requested = generation
        guard let site else {
            statistics = .absent("Select a unit")
            quiet = .absent("Select a unit")
            return
        }
        statistics = .loading
        quiet = .loading
        let folder = runFolder
        Self.queue.async { [weak self] in
            let loaded = Self.read(folder: folder, site: site)
            Task { @MainActor in
                guard let self, self.generation == requested else { return }
                self.statistics = loaded.statistics
                self.quiet = loaded.quiet
            }
        }
    }

    private static let queue = DispatchQueue(label: "AblationUnitStatisticsModel.load", qos: .userInitiated)

    /// The channel's cards, when the quiet matches are loaded and hold it.
    var cards: [ActivationQuietMatches.Card] {
        guard case .loaded(let file) = quiet, let unitIndex else { return [] }
        return file.channels.first { $0.index == unitIndex }?.cards ?? []
    }

    nonisolated private static func read(folder: URL, site: String)
        -> (statistics: SiteFile<AblationSiteStatistics>, quiet: SiteFile<ActivationQuietMatches.File>) {
        let run: AblationRunFolder.StoredRun
        do {
            run = try AblationRunFolder.readStoredRun(folder)
        } catch {
            return (.failed(error.localizedDescription), .failed(error.localizedDescription))
        }
        let statistics: SiteFile<AblationSiteStatistics>
        do {
            statistics = try AblationRunFolder.siteStatistics(runFolder: folder, run: run, site: site).map { .loaded($0) }
                ?? .absent("No statistics for \(site) (--ablation-analysis … --ablation-product stats)")
        } catch {
            statistics = .failed(error.localizedDescription)
        }
        let quiet: SiteFile<ActivationQuietMatches.File>
        do {
            quiet = try AblationRunFolder.quietMatches(runFolder: folder, run: run, site: site).map { .loaded($0) }
                ?? .absent("No feature cards for \(site) (--activation-stats … --quiet-matches \(site) --ablation-run)")
        } catch {
            quiet = .failed(error.localizedDescription)
        }
        return (statistics, quiet)
    }
}
