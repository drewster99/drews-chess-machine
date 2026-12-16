import CryptoKit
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
    /// The site's readback network, against production.
    let readback: ActivationStatsRun.Agreement
    let summaries: [ActivationStatistics.UnitSummary]
    /// Per unit, at each encoder-frame square: mean, standard deviation,
    /// mean |x|, fraction > 0, maximum and minimum (each empty on a
    /// hidden-unit site, whose single "square" is the pooled summary).
    let squareMeans: [[Double]]
    let squareStandardDeviations: [[Double]]
    let squareMeanAbs: [[Double]]
    let squareFractionPositive: [[Double]]
    let squareMaxima: [[Double]]
    let squareMinima: [[Double]]
    let weights: AblationUnitWeights.Site

    enum CodingKeys: String, CodingKey {
        case schema, site, units, squares, build, git, sample, readback, summaries, weights
        case unitNames = "unit_names"
        case modelFileSHA256 = "model_file_sha256"
        case squareMeans = "square_means"
        case squareStandardDeviations = "square_std"
        case squareMeanAbs = "square_mean_abs"
        case squareFractionPositive = "square_fraction_positive"
        case squareMaxima = "square_max"
        case squareMinima = "square_min"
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
        let positions = Double(moments.positions)
        func table(_ value: (Int) throws -> Double) rethrows -> [[Double]] {
            guard perSquare else { return [] }
            return try (0..<moments.units).map { unit in try (0..<moments.squares).map { try value(unit * moments.squares + $0) } }
        }
        func observed(_ value: Double?) throws -> Double {
            guard let value else { throw ActivationStatistics.StatisticsError.shape("no observations of \(site)") }
            return value
        }
        squareMeans = try table { try observed(moments.mean($0)) }
        squareStandardDeviations = try table { try observed(moments.standardDeviation($0)) }
        squareMeanAbs = table { moments.sumAbs[$0] / positions }
        squareFractionPositive = table { moments.positiveCount[$0] / positions }
        squareMaxima = table { moments.maximum[$0] }
        squareMinima = table { moments.minimum[$0] }
        self.weights = weights
    }

    /// A new map's own file (`stats/<site>.json`).
    static func fileName(site: String) -> String { "\(site).json" }

    /// An analysis product's file, named by the build and its own bytes'
    /// digest (`analysis/stats/<site>.b<build>.<digest 12>.json`), so two
    /// generations never share a name and a file a manifest names is never
    /// rewritten.
    static func productFileName(site: String, build: Int, contents: Data) -> String {
        "\(site).b\(build).\(AblationRunFolder.hex(SHA256.hash(data: contents)).prefix(12)).json"
    }

    /// The unit names of `site` as the map names them (`AblationSite.unitName`).
    static func unitNames(site: AblationReadbackSite) -> [String] {
        (0..<site.unitCount).map { site.id.unitName($0, unitCount: site.unitCount) }
    }

    /// Every readback site's statistics file over one sample: the moments
    /// (`ActivationReadbackNetworks.siteMoments`), each site's weight
    /// statistics from the model and its network's agreement with production
    /// (`agreements`, one per site).
    static func make(networks: ActivationReadbackNetworks, modelFileSHA256: String,
                     positions: [(state: GameState, history: [GameState])], sample: Sample,
                     agreements: [ActivationStatsRun.Agreement], chunk: Int) throws -> [AblationSiteStatistics] {
        let file = networks.file
        let moments = try networks.siteMoments(positions: positions, chunk: chunk)
        let plan = file.architecture.weightTensorPlan()
        guard file.weights.count >= plan.count else {
            throw AblationUnitWeights.WeightError.shape("the model holds \(file.weights.count) tensors, its plan \(plan.count)")
        }
        let weights = Dictionary(uniqueKeysWithValues: zip(plan.map(\.name), file.weights.prefix(plan.count)))
        return try networks.sites.map { site in
            guard let siteMoments = moments[site.id] else {
                throw ActivationStatistics.StatisticsError.shape("no moments of \(site.id)")
            }
            guard let agreement = agreements.first(where: { $0.sites == [site.id.description] }) else {
                throw ActivationStatistics.StatisticsError.shape("no agreement with production for \(site.id)")
            }
            return try AblationSiteStatistics(
                site: site.id, unitNames: unitNames(site: site), moments: siteMoments,
                weights: try AblationUnitWeights.site(site.id, units: site.unitCount, arch: file.architecture, weights: weights),
                modelFileSHA256: modelFileSHA256, sample: sample, readback: agreement)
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

        /// Every site the product holds a file of (statistics or quiet
        /// matches), in name order: the product manifest's `sites`.
        var allSites: [String] { Array(Set(sites.map(\.site) + quietMatches.map(\.site))).sorted() }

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
    ///
    /// A map's own files exist only on maps that record their model file's
    /// SHA-256 (schema 2, which `--ablation-stats` writes); a product's files
    /// are checked against the product's manifest, which `analysisProduct`
    /// has checked against the run (schema-1 maps such as map 4 record only
    /// the data-region hash).
    static func siteStatistics(runFolder: URL, run: StoredRun, site: String) throws -> AblationSiteStatistics? {
        let own = statsFolderURL(runFolder).appendingPathComponent(AblationSiteStatistics.fileName(site: site))
        if try FileSafety.existingItem(at: own) != nil {
            guard let runFile = run.manifest["model_file_sha256"] as? String else {
                throw FolderError.manifest("\(own.path): the run records no model file hash to check it against")
            }
            guard let reference = run.manifest["reference_sample"] as? [String: Any],
                  let referenceDigest = reference["positions_sha256"] as? String,
                  let referencePositions = reference["used"] as? Int else {
                throw FolderError.manifest("\(own.path): the run records no reference sample to check it against")
            }
            let manifest = manifestExpectation(run: run, site: site)
            return try decodeStatistics(at: own, expected: StatisticsExpectation(
                modelFileSHA256: runFile, site: site, units: manifest.units, setFingerprintSHA256: manifest.set,
                puzzles: manifest.puzzles, samplePositions: referencePositions, samplePositionsSHA256: referenceDigest,
                allowsNamedDifference: false))
        }
        guard let product = try analysisProduct(named: .stats, schema: StatsPayload.schema, payload: StatsPayload.self,
                                                runFolder: runFolder, run: run),
              let entry = product.payload.sites.first(where: { $0.site == site }) else { return nil }
        let url = analysisFolderURL(runFolder, product: .stats).appendingPathComponent(entry.file)
        guard let sample = product.payload.sample else {
            throw FolderError.manifest("the stats product lists \(site) but names no sample")
        }
        let manifest = manifestExpectation(run: run, site: site)
        return try decodeStatistics(at: url, expected: StatisticsExpectation(
            modelFileSHA256: product.modelFileSHA256, site: site, units: manifest.units,
            setFingerprintSHA256: product.setFingerprintSHA256, puzzles: manifest.puzzles,
            samplePositions: sample.positions, samplePositionsSHA256: sample.positionsSHA256, allowsNamedDifference: true))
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
              file.modelFileSHA256 == product.modelFileSHA256 else {
            throw FolderError.mismatch("\(url.path) is not this run's quiet matches of \(site)")
        }
        try file.agreement.validate(site: site, puzzles: manifestExpectation(run: run, site: site).puzzles,
                                    setFingerprintSHA256: product.setFingerprintSHA256, allowsNamedDifference: true,
                                    source: url.path)
        return file
    }

    /// What a statistics file must match to be read for a run.
    struct StatisticsExpectation {
        let modelFileSHA256: String
        let site: String
        /// The site's unit count in the run's manifest.
        let units: Int?
        /// The run's puzzle set and its size, which the readback check must
        /// have used.
        let setFingerprintSHA256: String?
        let puzzles: Int?
        /// The sample's position count, which the file must state too (the
        /// cards show it).
        let samplePositions: Int
        /// The input-plane digest of the sample the file must have been taken
        /// over (`Sample.positionsSHA256`). The position count alone would
        /// accept another sample of the same size: R8 would then divide by
        /// the wrong standard deviations.
        let samplePositionsSHA256: String
        /// A product may hold a site whose network was allowed to differ by
        /// name; a map's own files never do (`--ablation-stats` allows none).
        let allowsNamedDifference: Bool
    }

    /// The statistics file at `url`, refused unless it matches `expected`:
    /// the site, the model file, the run's unit count and set, whole (one
    /// name and summary per unit, every per-square table units × squares, or
    /// empty on a one-square hidden site), and taken through a readback
    /// network of that site alone whose recorded agreement is consistent
    /// with its own counts and within tolerance (or, in a product, allowed
    /// to differ by name).
    static func decodeStatistics(at url: URL, expected: StatisticsExpectation) throws -> AblationSiteStatistics {
        let statistics = try JSONDecoder().decode(AblationSiteStatistics.self, from: Data(contentsOf: url))
        let site = expected.site
        guard statistics.site == site, statistics.schema == AblationSiteStatistics.schema else {
            throw FolderError.mismatch("\(url.path) holds \(statistics.site) schema \(statistics.schema)")
        }
        guard statistics.modelFileSHA256 == expected.modelFileSHA256 else {
            throw FolderError.mismatch("\(url.path) was made from another model file than the run's")
        }
        let units = statistics.units, squares = statistics.squares
        let tables = [statistics.squareMeans, statistics.squareStandardDeviations, statistics.squareMeanAbs,
                      statistics.squareFractionPositive, statistics.squareMaxima, statistics.squareMinima]
        guard units > 0, units == expected.units ?? units, squares == 1 || squares == 64,
              statistics.unitNames.count == units, statistics.summaries.count == units, statistics.sample.positions > 0,
              tables.allSatisfy({ squares == 1 ? $0.isEmpty : ($0.count == units && $0.allSatisfy { $0.count == squares }) }),
              statistics.weights.units.isEmpty || statistics.weights.units.count == units else {
            throw FolderError.mismatch("\(url.path) is not a whole statistics file of \(site)")
        }
        guard statistics.sample.positionsSHA256 == expected.samplePositionsSHA256,
              statistics.sample.positions == expected.samplePositions else {
            throw FolderError.mismatch("\(url.path) was taken over another sample (positions SHA-256 "
                                       + "\(statistics.sample.positionsSHA256), not \(expected.samplePositionsSHA256))")
        }
        try statistics.readback.validate(site: site, puzzles: expected.puzzles, setFingerprintSHA256: expected.setFingerprintSHA256,
                                         allowsNamedDifference: expected.allowsNamedDifference, source: url.path)
        return statistics
    }

    /// Site `site`'s unit count, and the set's fingerprint and size, in
    /// `run`'s manifest.
    static func manifestExpectation(run: StoredRun, site: String) -> (units: Int?, set: String?, puzzles: Int?) {
        let units = (run.manifest["sites"] as? [[String: Any]])?.first { $0["id"] as? String == site }?["units"] as? Int
        let set = run.manifest["set"] as? [String: Any]
        return (units, set?["fingerprint_sha256"] as? String, set?["puzzles"] as? Int)
    }

    /// Publishes `data` at `url`, a file of a product generation (its name
    /// carries the build and the inputs' digest): written only when nothing
    /// is there, and an existing file is accepted only when it holds exactly
    /// these bytes. A file a manifest names is never rewritten.
    static func publishImmutableChild(_ data: Data, at url: URL) throws {
        if let existing = try FileSafety.existingItem(at: url) {
            guard existing.kind == .regularFile, try Data(contentsOf: url) == data else {
                throw FolderError.mismatch("\(url.path) exists with other contents; it is never replaced")
            }
            return
        }
        _ = try FileSafety.publishNewFile(data, to: url)
    }
}
