import CryptoKit
import Foundation

/// R7's statistics per unit of one site of an ablation map
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, R7): moments over
/// the map's reference sample (corpus positions, the sample mean ablation
/// uses), or over the map's puzzle set (`puzzle-stats`), through a readback
/// network (`ActivationStatistics`, the one moments type), and the units'
/// weight statistics (`AblationUnitWeights`), so the browser shows a
/// constant-offset channel (high |mean|, low std) beside its ablation result
/// without loading the model.
///
/// A new map with `--ablation-stats` writes `stats/<site>.json`; an existing
/// map gets `analysis/stats/` (the F0b `stats` product, reference sample) and
/// `analysis/puzzle-stats/` (the puzzle set). Read through
/// `AblationRunFolder.siteStatistics(runFolder:run:site:)` and
/// `puzzleSetSiteStatistics(runFolder:run:site:)`, the readers.
///
/// Schemas. **2** (this build): every σ (`summaries[].std`, `square_std`) is
/// `ActivationStatistics.populationStandardDeviation` of a centred sum of
/// squares, and a file's rows may be the puzzle set. **1** (phase 5's files,
/// map 4's product): σ was E[x²] − E[x]² of the raw sums, rows always the
/// reference sample; read as recorded, through
/// `UnitSummary.exactStandardDeviation` (σ = 0 where minimum = maximum) like
/// every σ, never recomputed.
struct AblationSiteStatistics: Codable, Equatable, Sendable {
    static let schema = 2
    /// The schemas the readers accept (see the type doc).
    static let readableSchemas: ClosedRange<Int> = 1...2

    /// The rows the moments were taken over.
    struct Sample: Codable, Equatable, Sendable {
        /// Where the rows came from.
        enum Source: Equatable, Sendable {
            /// The map's reference sample: corpus positions with their game
            /// history, the sample mean ablation uses.
            case corpus(id: String)
            /// The map's puzzle set, one row per puzzle, each position encoded
            /// as the readback check and the map encode it (no history).
            case puzzleSet(fingerprintSHA256: String)
        }

        let source: Source
        let positions: Int
        /// SHA-256 of the rows' input planes in row order (the map's
        /// `reference_sample.positions_sha256` for a reference sample).
        let positionsSHA256: String

        init(source: Source, positions: Int, positionsSHA256: String) {
            self.source = source
            self.positions = positions
            self.positionsSHA256 = positionsSHA256
        }

        /// A reference sample of corpus `corpusID`.
        init(corpusID: String, positions: Int, positionsSHA256: String) {
            self.init(source: .corpus(id: corpusID), positions: positions, positionsSHA256: positionsSHA256)
        }

        /// What the rows are, for display.
        var rowsDescription: String {
            switch source {
            case .corpus(let id): return "\(positions) positions of corpus \(id)"
            case .puzzleSet(let fingerprint): return "\(positions) puzzles of the map's set (\(fingerprint.prefix(12)))"
            }
        }

        // A file states exactly one source key: a reference sample
        // `corpus_id` (every schema-1 file), a puzzle set its fingerprint.
        enum CodingKeys: String, CodingKey {
            case positions
            case corpusID = "corpus_id"
            case puzzleSetFingerprintSHA256 = "puzzle_set_fingerprint_sha256"
            case positionsSHA256 = "positions_sha256"
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            positions = try container.decode(Int.self, forKey: .positions)
            positionsSHA256 = try container.decode(String.self, forKey: .positionsSHA256)
            let corpusID = try container.decodeIfPresent(String.self, forKey: .corpusID)
            let fingerprint = try container.decodeIfPresent(String.self, forKey: .puzzleSetFingerprintSHA256)
            switch (corpusID, fingerprint) {
            case (let id?, nil): source = .corpus(id: id)
            case (nil, let fingerprint?): source = .puzzleSet(fingerprintSHA256: fingerprint)
            default:
                throw DecodingError.dataCorrupted(DecodingError.Context(
                    codingPath: container.codingPath,
                    debugDescription: "a statistics sample names exactly one of corpus_id and puzzle_set_fingerprint_sha256"))
            }
        }

        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(positions, forKey: .positions)
            try container.encode(positionsSHA256, forKey: .positionsSHA256)
            switch source {
            case .corpus(let id): try container.encode(id, forKey: .corpusID)
            case .puzzleSet(let fingerprint): try container.encode(fingerprint, forKey: .puzzleSetFingerprintSHA256)
            }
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

    /// The unit names of `site` as the map names them (`AblationSite.unitName`).
    static func unitNames(site: AblationReadbackSite) -> [String] {
        (0..<site.unitCount).map { site.id.unitName($0, unitCount: site.unitCount) }
    }

    /// The rows of R7 on a puzzle set: each puzzle's position with no
    /// history, which is how the readback check, the map's passes and every
    /// battery encode a puzzle (`BoardEncoder.encode(_:encoding:)`, whose
    /// history defaults to none), so the statistics describe the inputs the
    /// map's results came from. The sample names the set by its fingerprint
    /// and digests the rows' planes in order, as a reference sample's
    /// `positions_sha256` digests its own.
    static func puzzleSetRows(probes: [TacticalProbe], setFingerprintSHA256: String, encoding: InputEncoding)
        -> (positions: [(state: GameState, history: [GameState])], sample: Sample) {
        var hasher = SHA256()
        var positions: [(state: GameState, history: [GameState])] = []
        positions.reserveCapacity(probes.count)
        for probe in probes {
            let position = (state: probe.state, history: [GameState]())
            BoardEncoder.encode(position.state, history: position.history, encoding: encoding)
                .withUnsafeBytes { hasher.update(bufferPointer: $0) }
            positions.append(position)
        }
        let sample = Sample(source: .puzzleSet(fingerprintSHA256: setFingerprintSHA256), positions: probes.count,
                            positionsSHA256: AblationRunFolder.hex(hasher.finalize()))
        return (positions, sample)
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
            StatsPayload(sample: sample, sites: Self.merged(sites, keeping: self.sample == sample, with: updates),
                         quietMatches: quietMatches)
        }

        func merging(quiet update: SiteFile) -> StatsPayload {
            StatsPayload(sample: sample, sites: sites,
                         quietMatches: (quietMatches.filter { $0.site != update.site } + [update]).sorted { $0.site < $1.site })
        }

        /// `existing` with `updates` replacing those sites' files, in site
        /// order; `existing` is dropped whole when it was taken over another
        /// sample than the updates' (`keeping` false).
        static func merged(_ existing: [SiteFile], keeping: Bool, with updates: [SiteFile]) -> [SiteFile] {
            let replaced = Set(updates.map(\.site))
            let kept = keeping ? existing.filter { !replaced.contains($0.site) } : []
            return (kept + updates).sorted { $0.site < $1.site }
        }
    }

    /// The `puzzle-stats` product's payload: R7's statistics over the map's
    /// own puzzle set (`analysis/puzzle-stats/`), one file per site, every
    /// file named by its own bytes' SHA-256 (`StatsChildName`).
    struct PuzzleStatsPayload: Codable, Equatable, Sendable {
        static let schema = 1

        /// The rows (the map's set, `Sample.Source.puzzleSet`).
        let sample: AblationSiteStatistics.Sample
        let sites: [StatsPayload.SiteFile]

        /// `self` with `updates` replacing those sites' earlier files.
        func merging(sites updates: [StatsPayload.SiteFile], sample: AblationSiteStatistics.Sample) -> PuzzleStatsPayload {
            PuzzleStatsPayload(sample: sample, sites: StatsPayload.merged(sites, keeping: self.sample == sample, with: updates))
        }
    }

    /// What a child file of a statistics product holds.
    enum StatsChildKind: Sendable {
        /// A site's R7 statistics (`AblationSiteStatistics`).
        case statistics
        /// A site's quiet matches (`ActivationQuietMatches.File`).
        case quietMatches

        /// The name's infix after the site.
        var infix: String {
            switch self {
            case .statistics: return ""
            case .quietMatches: return ".quiet"
            }
        }
    }

    /// How a statistics product's child file is named, which decides how its
    /// bytes are checked against its name. A file a manifest names is never
    /// rewritten, so a name that carries the bytes' digest makes a swapped or
    /// edited file detectable.
    ///
    /// The two forms cannot be confused: after `<site><infix>.` a
    /// content-addressed name continues `sha256-` and 64 hex digits, a
    /// phase-5 name `b`, the build's digits, `.` and 12 hex digits.
    enum StatsChildName: Equatable, Sendable {
        /// `<site>[.quiet].sha256-<64 hex>.json`: the SHA-256 of the file's
        /// own bytes (every child this build writes). Read only when the
        /// bytes hash to it.
        case contentAddressed(sha256: String)
        /// `<site>[.quiet].b<build>.<12 hex>.json`: phase 5's names (map 4's
        /// product, build 3045). The 12 hex digits begin the digest of the
        /// file's input (a statistics file's `sample.positions_sha256`, a
        /// quiet-match file's `stats_data_sha256`), or, in the generation
        /// after phase 5's third review, of the file's own bytes; a reader
        /// accepts the file only when they begin one of the two
        /// (`legacyPrefixMatches`), and only for the build the manifest
        /// lists.
        case legacy(build: Int, digestPrefix: String)

        /// What follows `<site><infix>.` in a content-addressed name, before
        /// the digest.
        static let contentDigestMarker = "sha256-"
        static let legacyDigestPrefixLength = 12
        private static let sha256HexLength = 64
        private static let fileExtension = ".json"
        private static let lowercaseHexDigits = Set<Character>("0123456789abcdef")
        private static let decimalDigits = Set<Character>("0123456789")

        /// The content-addressed name of a child holding `contents`.
        static func fileName(site: String, kind: StatsChildKind, contents: Data) -> String {
            "\(site)\(kind.infix).\(contentDigestMarker)\(AblationRunFolder.hex(SHA256.hash(data: contents)))\(fileExtension)"
        }

        /// The name `fileName` read as a child of `site` and `kind`; throws
        /// for any other name (another site, kind or grammar).
        init(fileName: String, site: String, kind: StatsChildKind) throws {
            let head = "\(site)\(kind.infix)."
            guard fileName.hasPrefix(head), fileName.hasSuffix(Self.fileExtension),
                  fileName.count > head.count + Self.fileExtension.count else {
                throw FolderError.mismatch("\(fileName) is not a file name of \(site)'s \(kind)")
            }
            let middle = String(fileName.dropFirst(head.count).dropLast(Self.fileExtension.count))
            func isLowercaseHex(_ text: Substring, count: Int) -> Bool {
                text.count == count && text.allSatisfy { Self.lowercaseHexDigits.contains($0) }
            }
            if middle.hasPrefix(Self.contentDigestMarker) {
                let digest = middle.dropFirst(Self.contentDigestMarker.count)
                guard isLowercaseHex(digest, count: Self.sha256HexLength) else {
                    throw FolderError.mismatch("\(fileName): not a SHA-256 after \(Self.contentDigestMarker)")
                }
                self = .contentAddressed(sha256: String(digest))
                return
            }
            let parts = middle.split(separator: ".", omittingEmptySubsequences: false)
            guard parts.count == 2, parts[0].first == "b", parts[0].count > 1,
                  parts[0].dropFirst().allSatisfy({ Self.decimalDigits.contains($0) }), let build = Int(parts[0].dropFirst()),
                  isLowercaseHex(parts[1], count: Self.legacyDigestPrefixLength) else {
                throw FolderError.mismatch("\(fileName) is neither a content-addressed nor a phase-5 child name")
            }
            self = .legacy(build: build, digestPrefix: String(parts[1]))
        }

        /// Whether a legacy name's digits begin the input's digest or the
        /// bytes' own (see `legacy`).
        static func legacyPrefixMatches(_ prefix: String, inputDigest: String, contents: Data) -> Bool {
            prefix == String(inputDigest.prefix(legacyDigestPrefixLength))
                || prefix == String(AblationRunFolder.hex(SHA256.hash(data: contents)).prefix(legacyDigestPrefixLength))
        }
    }

    /// The bytes of the child `entry` of the product folder `folder`, with
    /// its name: a content-addressed child's bytes must hash to its name
    /// (checked here); a legacy child's build must be the one its entry
    /// lists, and the caller checks its digest prefix against the decoded
    /// file (`StatsChildName.legacyPrefixMatches`).
    static func readStatsChild(_ entry: StatsPayload.SiteFile, kind: StatsChildKind,
                               folder: URL) throws -> (data: Data, name: StatsChildName) {
        let name = try StatsChildName(fileName: entry.file, site: entry.site, kind: kind)
        let url = folder.appendingPathComponent(entry.file)
        let data = try Data(contentsOf: url)
        switch name {
        case .contentAddressed(let sha256):
            guard hex(SHA256.hash(data: data)) == sha256 else {
                throw FolderError.mismatch("\(url.path): its bytes do not hash to the SHA-256 its name carries")
            }
        case .legacy(let build, _):
            guard build == entry.build else {
                throw FolderError.mismatch("\(url.path): named for build \(build), listed as build \(entry.build)")
            }
        }
        return (data, name)
    }

    /// Folder of a new map's own statistics (`--ablation-stats`).
    static func statsFolderURL(_ runFolder: URL) -> URL { runFolder.appendingPathComponent("stats") }

    /// Site `site`'s statistics over the reference sample: the map's own
    /// (`stats/`) when it made them, else the `stats` analysis product's;
    /// nil when neither holds the site. The one reader of reference-sample
    /// statistics files.
    ///
    /// A map's own files exist only on maps that record their model file's
    /// SHA-256 (schema 2, which `--ablation-stats` writes); a product's files
    /// are checked against the product's manifest, which `analysisProduct`
    /// has checked against the run (schema-1 maps such as map 4 record only
    /// the data-region hash), and against their own names.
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
            let statistics = try decodeStatistics(at: own, expected: StatisticsExpectation(
                modelFileSHA256: runFile, site: site, units: manifest.units, setFingerprintSHA256: manifest.set,
                puzzles: manifest.puzzles, samplePositions: referencePositions, samplePositionsSHA256: referenceDigest,
                allowsNamedDifference: false))
            try requireReferenceSample(statistics, source: own.path)
            return statistics
        }
        guard let product = try analysisProduct(named: .stats, schema: StatsPayload.schema, payload: StatsPayload.self,
                                                runFolder: runFolder, run: run),
              let entry = product.payload.sites.first(where: { $0.site == site }) else { return nil }
        guard let sample = product.payload.sample else {
            throw FolderError.manifest("the stats product lists \(site) but names no sample")
        }
        let statistics = try productStatistics(entry, product: .stats, sample: sample, modelFileSHA256: product.modelFileSHA256,
                                               setFingerprintSHA256: product.setFingerprintSHA256, runFolder: runFolder, run: run)
        try requireReferenceSample(statistics, source: entry.file)
        return statistics
    }

    /// Site `site`'s statistics over the map's puzzle set, from the
    /// `puzzle-stats` product; nil when it holds none.
    static func puzzleSetSiteStatistics(runFolder: URL, run: StoredRun, site: String) throws -> AblationSiteStatistics? {
        guard let product = try analysisProduct(named: .puzzleStats, schema: PuzzleStatsPayload.schema,
                                                payload: PuzzleStatsPayload.self, runFolder: runFolder, run: run),
              let entry = product.payload.sites.first(where: { $0.site == site }) else { return nil }
        let statistics = try productStatistics(entry, product: .puzzleStats, sample: product.payload.sample,
                                               modelFileSHA256: product.modelFileSHA256,
                                               setFingerprintSHA256: product.setFingerprintSHA256, runFolder: runFolder, run: run)
        // The rows are the map's own set (the product's set, which
        // `analysisProduct` checked against the run).
        guard statistics.sample.source == .puzzleSet(fingerprintSHA256: product.setFingerprintSHA256) else {
            throw FolderError.mismatch("\(entry.file) was not taken over the map's puzzle set")
        }
        return statistics
    }

    /// A product's statistics file `entry`, read through its name
    /// (`readStatsChild`) and checked like every statistics file
    /// (`decodeStatistics`). A content-addressed child is a file of this
    /// schema's writer (schema 2); a legacy-named one is phase 5's (schema 1),
    /// its digest prefix its sample's or its bytes'.
    private static func productStatistics(_ entry: StatsPayload.SiteFile, product: AnalysisProductName,
                                          sample: AblationSiteStatistics.Sample, modelFileSHA256: String,
                                          setFingerprintSHA256: String, runFolder: URL,
                                          run: StoredRun) throws -> AblationSiteStatistics {
        let folder = analysisFolderURL(runFolder, product: product)
        let (data, name) = try readStatsChild(entry, kind: .statistics, folder: folder)
        let source = folder.appendingPathComponent(entry.file).path
        let manifest = manifestExpectation(run: run, site: entry.site)
        let statistics = try decodeStatistics(data, source: source, expected: StatisticsExpectation(
            modelFileSHA256: modelFileSHA256, site: entry.site, units: manifest.units,
            setFingerprintSHA256: setFingerprintSHA256, puzzles: manifest.puzzles,
            samplePositions: sample.positions, samplePositionsSHA256: sample.positionsSHA256, allowsNamedDifference: true))
        switch name {
        case .contentAddressed:
            guard statistics.schema == AblationSiteStatistics.schema else {
                throw FolderError.mismatch("\(source): a content-addressed name on a schema-\(statistics.schema) file")
            }
        case .legacy(_, let prefix):
            guard statistics.schema == 1,
                  StatsChildName.legacyPrefixMatches(prefix, inputDigest: statistics.sample.positionsSHA256, contents: data) else {
                throw FolderError.mismatch("\(source): its phase-5 name matches neither its sample nor its bytes")
            }
        }
        return statistics
    }

    /// Refuses statistics whose rows are not a reference sample.
    private static func requireReferenceSample(_ statistics: AblationSiteStatistics, source: String) throws {
        guard case .corpus = statistics.sample.source else {
            throw FolderError.mismatch("\(source) was taken over a puzzle set, not the run's reference sample")
        }
    }

    /// Site `site`'s quiet matches (A5), from the `stats` product; nil when
    /// it holds none. The file is read through its name (`readStatsChild`):
    /// a phase-5 name must begin the digest of the statistics it replayed
    /// (`stats_data_sha256`) or of its own bytes.
    static func quietMatches(runFolder: URL, run: StoredRun, site: String) throws -> ActivationQuietMatches.File? {
        guard let product = try analysisProduct(named: .stats, schema: StatsPayload.schema, payload: StatsPayload.self,
                                                runFolder: runFolder, run: run),
              let entry = product.payload.quietMatches.first(where: { $0.site == site }) else { return nil }
        let folder = analysisFolderURL(runFolder, product: .stats)
        let url = folder.appendingPathComponent(entry.file)
        let (data, name) = try readStatsChild(entry, kind: .quietMatches, folder: folder)
        let file = try JSONDecoder().decode(ActivationQuietMatches.File.self, from: data)
        guard file.site == site, file.schema == ActivationQuietMatches.schema,
              file.modelFileSHA256 == product.modelFileSHA256 else {
            throw FolderError.mismatch("\(url.path) is not this run's quiet matches of \(site)")
        }
        if case .legacy(_, let prefix) = name {
            guard StatsChildName.legacyPrefixMatches(prefix, inputDigest: file.statsDataSHA256, contents: data) else {
                throw FolderError.mismatch("\(url.path): its phase-5 name matches neither its statistics nor its bytes")
            }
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

    /// The statistics file at `url` (see `decodeStatistics(_:source:expected:)`).
    static func decodeStatistics(at url: URL, expected: StatisticsExpectation) throws -> AblationSiteStatistics {
        try decodeStatistics(Data(contentsOf: url), source: url.path, expected: expected)
    }

    /// A statistics file's bytes `data` (read from `source`), refused unless
    /// they match `expected`: a readable schema (a puzzle-set sample only
    /// from schema 2), the site, the model file, the run's unit count and
    /// set, whole (one name and summary per unit, every per-square table
    /// units × squares, or empty on a one-square hidden site), and taken
    /// through a readback network of that site alone whose recorded
    /// agreement is consistent with its own counts and within tolerance (or,
    /// in a product, allowed to differ by name).
    static func decodeStatistics(_ data: Data, source: String, expected: StatisticsExpectation) throws -> AblationSiteStatistics {
        let statistics = try JSONDecoder().decode(AblationSiteStatistics.self, from: data)
        let site = expected.site
        guard statistics.site == site, AblationSiteStatistics.readableSchemas.contains(statistics.schema) else {
            throw FolderError.mismatch("\(source) holds \(statistics.site) schema \(statistics.schema)")
        }
        if statistics.schema == 1, case .puzzleSet = statistics.sample.source {
            throw FolderError.mismatch("\(source): a schema-1 file over a puzzle set (schema 1 has only reference samples)")
        }
        guard statistics.modelFileSHA256 == expected.modelFileSHA256 else {
            throw FolderError.mismatch("\(source) was made from another model file than the run's")
        }
        let units = statistics.units, squares = statistics.squares
        let tables = [statistics.squareMeans, statistics.squareStandardDeviations, statistics.squareMeanAbs,
                      statistics.squareFractionPositive, statistics.squareMaxima, statistics.squareMinima]
        guard units > 0, units == expected.units ?? units, squares == 1 || squares == 64,
              statistics.unitNames.count == units, statistics.summaries.count == units, statistics.sample.positions > 0,
              tables.allSatisfy({ squares == 1 ? $0.isEmpty : ($0.count == units && $0.allSatisfy { $0.count == squares }) }),
              statistics.weights.units.isEmpty || statistics.weights.units.count == units else {
            throw FolderError.mismatch("\(source) is not a whole statistics file of \(site)")
        }
        guard statistics.sample.positionsSHA256 == expected.samplePositionsSHA256,
              statistics.sample.positions == expected.samplePositions else {
            throw FolderError.mismatch("\(source) was taken over another sample (positions SHA-256 "
                                       + "\(statistics.sample.positionsSHA256), not \(expected.samplePositionsSHA256))")
        }
        try statistics.readback.validate(site: site, puzzles: expected.puzzles, setFingerprintSHA256: expected.setFingerprintSHA256,
                                         allowsNamedDifference: expected.allowsNamedDifference, source: source)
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
