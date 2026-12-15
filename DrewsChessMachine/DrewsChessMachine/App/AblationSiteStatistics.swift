import Foundation

/// R7's statistics per unit of one site of an ablation map
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, R7): moments over
/// the map's reference sample (corpus positions, the sample mean ablation
/// uses) through a readback network (`ActivationStatistics`, the one moments
/// type), and the units' weight statistics (`AblationUnitWeights`), so the
/// browser shows a constant-offset channel (high |mean|, low std) beside its
/// ablation result without loading the model.
///
/// A new map with `--ablation-stats` writes `stats/<site>.json`; an existing
/// map gets `analysis/stats/<site>.json` (the F0b `stats` product). Read
/// through `AblationRunFolder.siteStatistics(runFolder:run:site:)`, the one
/// reader.
struct AblationSiteStatistics: Codable, Equatable, Sendable {
    static let schema = 1

    /// The sample the moments were taken over.
    struct Sample: Codable, Equatable, Sendable {
        let corpusID: String
        let positions: Int
        let positionsSHA256: String

        enum CodingKeys: String, CodingKey {
            case positions
            case corpusID = "corpus_id"
            case positionsSHA256 = "positions_sha256"
        }
    }

    let schema: Int
    let site: String
    let units: Int
    /// 64 on a channel site, 1 on a hidden-unit site.
    let squares: Int
    let unitNames: [String]
    let modelFileSHA256: String
    let build: Int
    let git: String
    let sample: Sample
    /// The readback network that took the moments, against production.
    let readback: ActivationStatsRun.Agreement
    let summaries: [ActivationStatistics.UnitSummary]
    /// Per unit, its mean and standard deviation at each encoder-frame
    /// square (empty on a hidden-unit site).
    let squareMeans: [[Double]]
    let squareStandardDeviations: [[Double]]
    let weights: AblationUnitWeights.Site

    enum CodingKeys: String, CodingKey {
        case schema, site, units, squares, build, git, sample, readback, summaries, weights
        case unitNames = "unit_names"
        case modelFileSHA256 = "model_file_sha256"
        case squareMeans = "square_means"
        case squareStandardDeviations = "square_std"
    }

    /// The file for `site`, from its moments and weights.
    init(site: AblationSiteID, unitNames: [String], moments: ActivationStatistics, weights: AblationUnitWeights.Site,
         modelFileSHA256: String, sample: Sample, readback: ActivationStatsRun.Agreement) throws {
        guard unitNames.count == moments.units else {
            throw ActivationStatistics.StatisticsError.shape("\(unitNames.count) names for \(moments.units) units")
        }
        schema = Self.schema
        self.site = site.description
        units = moments.units
        squares = moments.squares
        self.unitNames = unitNames
        self.modelFileSHA256 = modelFileSHA256
        build = BuildInfo.buildNumber
        git = BuildInfo.gitHash
        self.sample = sample
        self.readback = readback
        summaries = try (0..<moments.units).map { unit in
            guard let summary = moments.summary(unit: unit) else {
                throw ActivationStatistics.StatisticsError.shape("no observations of \(site)")
            }
            return summary
        }
        let perSquare = moments.squares > 1
        squareMeans = perSquare ? (0..<moments.units).map { unit in
            (0..<moments.squares).map { moments.mean(unit * moments.squares + $0) ?? .nan }
        } : []
        squareStandardDeviations = perSquare ? (0..<moments.units).map { unit in
            (0..<moments.squares).map { moments.standardDeviation(unit * moments.squares + $0) ?? .nan }
        } : []
        self.weights = weights
    }

    static func fileName(site: String) -> String { "\(site).json" }

    /// The unit names of `site` as the map names them (`AblationSite.unitName`).
    static func unitNames(site: AblationReadbackSite) -> [String] {
        (0..<site.unitCount).map { site.id.unitName($0, unitCount: site.unitCount) }
    }

    /// Every readback site's statistics file over one sample: the moments
    /// (`ActivationStatsRun.siteMoments`) and each site's weight statistics
    /// from `file`.
    static func make(network: ChessNetwork, file: ModelCheckpointFile, modelFileSHA256: String,
                     positions: [(state: GameState, history: [GameState])], sample: Sample,
                     readback: ActivationStatsRun.Agreement, chunk: Int) throws -> [AblationSiteStatistics] {
        let moments = try ActivationStatsRun.siteMoments(network: network, positions: positions,
                                                         encoding: file.architecture.inputEncoding, chunk: chunk)
        let plan = file.architecture.weightTensorPlan()
        guard file.weights.count >= plan.count else {
            throw AblationUnitWeights.WeightError.shape("the model holds \(file.weights.count) tensors, its plan \(plan.count)")
        }
        let weights = Dictionary(uniqueKeysWithValues: zip(plan.map(\.name), file.weights.prefix(plan.count)))
        return try network.ablationReadbackSites.map { site in
            guard let siteMoments = moments[site.id] else {
                throw ActivationStatistics.StatisticsError.shape("no moments of \(site.id)")
            }
            return try AblationSiteStatistics(
                site: site.id, unitNames: unitNames(site: site), moments: siteMoments,
                weights: try AblationUnitWeights.site(site.id, units: site.unitCount, arch: file.architecture, weights: weights),
                modelFileSHA256: modelFileSHA256, sample: sample, readback: readback)
        }
    }
}

extension AblationRunFolder {
    /// The `stats` product's payload (an existing map's R7 statistics and
    /// A5's quiet matches, `analysis/stats/`).
    struct StatsPayload: Codable, Equatable, Sendable {
        static let schema = 1

        struct SiteFile: Codable, Equatable, Sendable {
            let site: String
            let file: String
            let build: Int
        }

        /// The sample of the statistics files (the run's reference sample).
        let sample: AblationSiteStatistics.Sample?
        let sites: [SiteFile]
        let quietMatches: [SiteFile]

        enum CodingKeys: String, CodingKey {
            case sample, sites
            case quietMatches = "quiet_matches"
        }

        /// `self` with `updates` replacing those sites' earlier files.
        func merging(sites updates: [SiteFile], sample: AblationSiteStatistics.Sample) -> StatsPayload {
            let replaced = Set(updates.map(\.site))
            // Files over another sample than this one's are dropped.
            let kept = self.sample == sample ? sites.filter { !replaced.contains($0.site) } : []
            return StatsPayload(sample: sample, sites: (kept + updates).sorted { $0.site < $1.site }, quietMatches: quietMatches)
        }

        func merging(quiet update: SiteFile) -> StatsPayload {
            StatsPayload(sample: sample, sites: sites,
                         quietMatches: (quietMatches.filter { $0.site != update.site } + [update]).sorted { $0.site < $1.site })
        }
    }

    /// Folder of a new map's own statistics (`--ablation-stats`).
    static func statsFolderURL(_ runFolder: URL) -> URL { runFolder.appendingPathComponent("stats") }

    /// Site `site`'s statistics: the map's own (`stats/`) when it made them,
    /// else the `stats` analysis product's; nil when neither holds the site.
    /// The one reader of statistics files.
    static func siteStatistics(runFolder: URL, run: StoredRun, site: String) throws -> AblationSiteStatistics? {
        let own = statsFolderURL(runFolder).appendingPathComponent(AblationSiteStatistics.fileName(site: site))
        if try FileSafety.existingItem(at: own) != nil {
            return try decodeStatistics(at: own, run: run, site: site)
        }
        guard let product = try analysisProduct(named: .stats, schema: StatsPayload.schema, payload: StatsPayload.self,
                                                runFolder: runFolder, run: run),
              let entry = product.payload.sites.first(where: { $0.site == site }) else { return nil }
        let url = analysisFolderURL(runFolder, product: .stats).appendingPathComponent(entry.file)
        return try decodeStatistics(at: url, run: run, site: site)
    }

    /// Site `site`'s quiet matches (A5), from the `stats` product; nil when
    /// it holds none.
    static func quietMatches(runFolder: URL, run: StoredRun, site: String) throws -> ActivationQuietMatches.File? {
        guard let product = try analysisProduct(named: .stats, schema: StatsPayload.schema, payload: StatsPayload.self,
                                                runFolder: runFolder, run: run),
              let entry = product.payload.quietMatches.first(where: { $0.site == site }) else { return nil }
        let url = analysisFolderURL(runFolder, product: .stats).appendingPathComponent(entry.file)
        let file = try JSONDecoder().decode(ActivationQuietMatches.File.self, from: Data(contentsOf: url))
        guard file.site == site, file.schema == ActivationQuietMatches.schema,
              run.manifest["model_file_sha256"] as? String == file.modelFileSHA256 else {
            throw FolderError.mismatch("\(url.path) is not this run's quiet matches of \(site)")
        }
        return file
    }

    private static func decodeStatistics(at url: URL, run: StoredRun, site: String) throws -> AblationSiteStatistics {
        let statistics = try JSONDecoder().decode(AblationSiteStatistics.self, from: Data(contentsOf: url))
        guard statistics.site == site, statistics.schema == AblationSiteStatistics.schema else {
            throw FolderError.mismatch("\(url.path) holds \(statistics.site) schema \(statistics.schema)")
        }
        guard run.manifest["model_file_sha256"] as? String == statistics.modelFileSHA256 else {
            throw FolderError.mismatch("\(url.path) was made from another model file than the run's")
        }
        return statistics
    }
}
