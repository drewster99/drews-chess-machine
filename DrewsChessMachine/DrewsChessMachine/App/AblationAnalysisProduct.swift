import Foundation

/// GPU products added to a map that already exists, in `<run>/analysis/<product>/`
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, F0b).
///
/// A map's own resume refuses another build (only `--ablation-summaries-only`
/// may use one: `StoredRun.requireResumableBuild`), and that guard stays: a
/// product never resumes the map. Instead each product has its own folder,
/// manifest and schema, may come from any build, and first proves that its
/// build reproduces the map where it reads it (the replay check): each
/// involved site's intact pass and three of its stored zero passes, under the
/// map's intact rule (at most one puzzle in a thousand changes solved).
extension AblationRunFolder {

    /// The products a run folder can hold.
    enum AnalysisProductName: String, CaseIterable, Sendable {
        /// The replay check's results per site and build.
        case replay
        /// Site means regenerated from the run's reference recipe.
        case means
        /// R7's statistics per unit and A5's quiet matches
        /// (`AblationRunFolder.StatsPayload`).
        case stats
        /// R7's statistics per unit over the map's own puzzle set
        /// (`AblationRunFolder.PuzzleStatsPayload`), beside the reference
        /// sample's in `stats`.
        case puzzleStats = "puzzle-stats"
        /// R8's propagation: how each unit's removal changes every site
        /// downstream of it (`AblationPropagation`).
        case propagation
    }

    static func analysisFolderURL(_ runFolder: URL, product: AnalysisProductName) -> URL {
        runFolder.appendingPathComponent("analysis").appendingPathComponent(product.rawValue)
    }

    static func analysisManifestURL(_ runFolder: URL, product: AnalysisProductName) -> URL {
        analysisFolderURL(runFolder, product: product).appendingPathComponent("manifest.json")
    }

    /// A product's `manifest.json`: what made it (build, git), what it read
    /// (the map's model, set and sites), and its own payload.
    struct AnalysisProduct<Payload: Codable & Equatable & Sendable>: Codable, Equatable, Sendable {
        let product: String
        /// The product's own schema, separate from the map's.
        let schema: Int
        let build: Int
        let git: String
        let modelID: String
        let modelFileSHA256: String
        let modelContentSHA256: String?
        let setFingerprintSHA256: String
        let sites: [String]
        let payload: Payload

        enum CodingKeys: String, CodingKey {
            case product, schema, build, git, sites, payload
            case modelID = "model_id"
            case modelFileSHA256 = "model_file_sha256"
            case modelContentSHA256 = "model_content_sha256"
            case setFingerprintSHA256 = "set_fingerprint_sha256"
        }
    }

    /// Product `name` of the run, or nil when the run has none: the only
    /// reader of `analysis/`. Refuses a manifest of another product, of
    /// another schema, or for another model or set than the run's.
    static func analysisProduct<Payload>(named name: AnalysisProductName, schema: Int, payload: Payload.Type,
                                         runFolder: URL, run: StoredRun) throws -> AnalysisProduct<Payload>? {
        let url = analysisManifestURL(runFolder, product: name)
        guard try FileSafety.existingItem(at: url) != nil else { return nil }
        let product = try JSONDecoder().decode(AnalysisProduct<Payload>.self, from: Data(contentsOf: url))
        guard product.product == name.rawValue, product.schema == schema else {
            throw FolderError.manifest("\(url.path) holds \(product.product) schema \(product.schema), "
                + "not \(name.rawValue) schema \(schema)")
        }
        try run.requireSameModel(ModelIdentity(fileSHA256: product.modelFileSHA256, contentSHA256: product.modelContentSHA256,
                                               modelID: product.modelID))
        guard let set = run.manifest["set"] as? [String: Any],
              set["fingerprint_sha256"] as? String == product.setFingerprintSHA256 else {
            throw FolderError.mismatch("\(url.path) was made on another puzzle set than the run's")
        }
        return product
    }

    /// Publishes `product` as its folder's manifest, replacing only the file
    /// read as `previousIdentity` (nil: none was there).
    static func publishAnalysisProduct<Payload>(_ product: AnalysisProduct<Payload>, name: AnalysisProductName,
                                                runFolder: URL, previousIdentity: FileSafety.FileIdentity?) throws {
        try publishAnalysisFolder(runFolder, product: name)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        try FileSafety.publishOrReplace(try encoder.encode(product), at: analysisManifestURL(runFolder, product: name),
                                        inspectedIdentity: previousIdentity)
    }

    /// Creates `analysis/` and `analysis/<product>/` where missing; refuses
    /// anything but a folder at either path.
    static func publishAnalysisFolder(_ runFolder: URL, product name: AnalysisProductName) throws {
        for folder in [runFolder.appendingPathComponent("analysis"), analysisFolderURL(runFolder, product: name)] {
            if let existing = try FileSafety.existingItem(at: folder) {
                guard existing.kind == .directory else {
                    throw FolderError.mismatch("\(folder.path) is a \(existing.kind), not a folder")
                }
            } else {
                _ = try FileSafety.createNewDirectory(at: folder)
            }
        }
    }

    // MARK: - Replay check

    /// One stored pass compared with the same pass on this build.
    struct ReplayComparison: Codable, Equatable, Sendable {
        /// The record's file name in `passes/`.
        let record: String
        let puzzles: Int
        let solveDifferences: Int
        let maxNLLDifference: Double
        let withinTolerance: Bool

        enum CodingKeys: String, CodingKey {
            case record, puzzles
            case solveDifferences = "solve_differences"
            case maxNLLDifference = "max_nll_difference"
            case withinTolerance = "within_tolerance"
        }

        /// `stored` against `replayed` under the map's intact rule.
        static func compare(record: String, stored: AblationPassRecord, replayed: AblationPassRecord) throws -> ReplayComparison {
            guard stored.solved.count == replayed.solved.count, stored.classes == replayed.classes else {
                throw AblationError.recordUnreadable("\(record): \(stored.solved.count) stored rows vs \(replayed.solved.count) replayed")
            }
            let differences = zip(stored.solved, replayed.solved).filter { $0 != $1 }.count
            let maxNLL = zip(stored.nll, replayed.nll).map { abs(Double($0) - Double($1)) }.max() ?? 0
            return ReplayComparison(
                record: record, puzzles: stored.solved.count, solveDifferences: differences, maxNLLDifference: maxNLL,
                withinTolerance: !intactOutsideTolerance(solveDifferences: differences, puzzles: stored.solved.count))
        }
    }

    /// One site's replay on one build.
    struct SiteReplay: Codable, Equatable, Sendable {
        let site: String
        let build: Int
        let git: String
        let passes: [ReplayComparison]
        /// Every comparison within tolerance, and at least one of them an
        /// ablation pass: an intact pass alone proves nothing about the masks.
        var accepted: Bool {
            passes.allSatisfy(\.withinTolerance) && passes.contains { !$0.record.hasPrefix("intact") }
        }

        enum CodingKeys: String, CodingKey {
            case site, build, git, passes
        }
    }

    struct ReplayPayload: Codable, Equatable, Sendable {
        static let schema = 1
        /// The latest check of each site, by site name order.
        let sites: [SiteReplay]

        /// Whether `site` was replayed and accepted on `build`.
        func accepts(site: String, build: Int) -> Bool {
            sites.contains { $0.site == site && $0.build == build && $0.accepted }
        }

        /// `self` with `updates` replacing those sites' earlier checks.
        func merging(_ updates: [SiteReplay]) -> ReplayPayload {
            let replaced = Set(updates.map(\.site))
            return ReplayPayload(sites: (sites.filter { !replaced.contains($0.site) } + updates).sorted { $0.site < $1.site })
        }
    }

    /// The sites an earlier product generation listed (`previous`) that the
    /// new one (`next`) no longer does. A generation over another sample or
    /// model file starts its product afresh (the means, statistics and
    /// propagation `merging` rules); the command says which sites that
    /// dropped, whose files stay on disk but are no longer reachable, rather
    /// than leaving the manifest to lose them unannounced.
    static func droppedSites(previous: [String], next: [String]) -> [String] {
        Set(previous).subtracting(next).sorted()
    }

    /// The stored unit passes of `method` a replay re-runs for one site: the
    /// first, middle and last of the site's recorded passes by unit name.
    /// Fewer when the site holds fewer.
    static func replayUnits(site: AblationSiteID, all: [AblationMapCLI.Unit], passesURL: URL,
                            method: AblationMapCLI.Method) -> [AblationMapCLI.Unit] {
        let recorded = all.filter { unit in
            unit.site == site
                && FileManager.default.fileExists(atPath: recordURL(passesURL, unit: unit.name, method: method).path)
        }.sorted { $0.name < $1.name }
        guard !recorded.isEmpty else { return [] }
        let picks = [0, recorded.count / 2, recorded.count - 1]
        var seen = Set<Int>()
        return picks.filter { seen.insert($0).inserted }.map { recorded[$0] }
    }

    /// The method a replay of `site` re-runs and its passes: zero when the
    /// site holds zero passes (zero needs no means, so the check never
    /// depends on legacy means); else, on a run of the current schema, mean
    /// (a mean-only map), whose means are the run's own (`readableMeans`). A
    /// schema-1 mean-only site has nothing a replay can re-run: its means are
    /// the legacy arrays, and the regenerated ones need the replay first.
    /// Nil when nothing can be replayed.
    static func replayPasses(site: AblationSiteID, all: [AblationMapCLI.Unit], passesURL: URL,
                             run: StoredRun) -> (method: AblationMapCLI.Method, units: [AblationMapCLI.Unit])? {
        let zero = replayUnits(site: site, all: all, passesURL: passesURL, method: .zero)
        if !zero.isEmpty { return (.zero, zero) }
        guard run.schema == currentSchema else { return nil }
        let mean = replayUnits(site: site, all: all, passesURL: passesURL, method: .mean)
        return mean.isEmpty ? nil : (.mean, mean)
    }

    // MARK: - Means regenerated from a recipe

    /// A run's reference sample as it recorded it: corpus, count, stream and
    /// seed. A schema-1 run recorded no digest of the positions, so the
    /// sample is rebuilt from this recipe and its digest taken then.
    struct ReferenceRecipe: Equatable, Sendable {
        let corpusID: String
        /// Where the corpus was when the run read it (a run given a folder
        /// rather than an id is found there).
        let corpusPath: String?
        let positions: Int
        let sampleSeed: UInt64
        /// The encoding and positions digest a schema-2 run recorded; a
        /// regenerated sample must match them. Nil for schema-1 recipes.
        let encoding: InputEncoding?
        let positionsSHA256: String?

        /// The recipe in `object` (a manifest's `reference_sample`, or map
        /// 4's `reference_sample.json`). Refuses any recipe this build's
        /// sampler would not reproduce: another stream, stream derivation,
        /// positions per game, or a sample that fell short of its request.
        init(_ object: [String: Any]) throws {
            func field<T>(_ key: String, _: T.Type) throws -> T {
                guard let value = object[key] as? T else { throw FolderError.manifest("reference sample: no \(key)") }
                return value
            }
            guard try field("source", String.self) == "corpus" else {
                throw FolderError.manifest("reference sample: not drawn from a corpus")
            }
            guard try field("sample_stream", String.self) == EngramAnalysisPositions.sampleStream.name else {
                throw FolderError.mismatch("reference sample: drawn from another stream than this build's sampler")
            }
            guard try field("rng_stream_derivation", String.self) == DCMRandomStreams.derivationVersion else {
                throw FolderError.mismatch("reference sample: another stream derivation than this build's")
            }
            guard try field("positions_per_game", Int.self) == 1 else {
                throw FolderError.mismatch("reference sample: not one position per game")
            }
            let requested = try field("requested", Int.self)
            // Maps 1-3 recorded `used: true` after checking the count; later
            // runs record the count itself.
            switch object["used"] {
            case let used as Bool where used && requested > 0: break
            case let used as Int where used == requested && requested > 0: break
            default: throw FolderError.mismatch("reference sample: used differs from requested")
            }
            guard let seed = UInt64(strictDecimal: try field("sample_seed", String.self)) else {
                throw FolderError.manifest("reference sample: sample_seed is not a decimal UInt64")
            }
            corpusID = try field("corpus_id", String.self)
            corpusPath = object["corpus_path"] as? String
            positions = requested
            sampleSeed = seed
            encoding = try object["encoding"].map { value in
                guard let text = value as? String, let encoding = InputEncoding(rawValue: text) else {
                    throw FolderError.manifest("reference sample: unknown encoding")
                }
                return encoding
            }
            positionsSHA256 = object["positions_sha256"] as? String
        }

        /// The run's recipe: the manifest's `reference_sample`, else
        /// `reference_sample.json` beside it; nil when the run recorded none
        /// (a zero-only run).
        static func recorded(runFolder: URL, manifest: [String: Any]) throws -> ReferenceRecipe? {
            if let object = manifest["reference_sample"] as? [String: Any] { return try ReferenceRecipe(object) }
            let url = runFolder.appendingPathComponent("reference_sample.json")
            guard try FileSafety.existingItem(at: url) != nil else { return nil }
            guard let object = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
                throw FolderError.manifest("\(url.path) is not an object")
            }
            return try ReferenceRecipe(object)
        }
    }

    /// The legacy (schema-1) means of `site`, or nil when the run holds
    /// none: maps 1-3 wrote one `means.json` mapping each site to a bare
    /// array; map 4 wrote `passes/means.<site>.json` as a bare array. New
    /// code never uses these as means (no provenance); they are only
    /// compared with regenerated means.
    static func legacyMeans(runFolder: URL, site: String) throws -> [Float]? {
        let perSite = meansURL(runFolder.appendingPathComponent("passes"), site: site)
        if try FileSafety.existingItem(at: perSite) != nil {
            let object = try JSONSerialization.jsonObject(with: Data(contentsOf: perSite))
            if let values = object as? [NSNumber] { return values.map(\.floatValue) }
            // A schema-2 file holds a `SiteMeans` object: provenance, not legacy.
            guard let means = object as? [String: Any], means["site"] != nil else {
                throw FolderError.manifest("\(perSite.path) is neither a bare array nor site means")
            }
            return nil
        }
        let shared = runFolder.appendingPathComponent("means.json")
        guard try FileSafety.existingItem(at: shared) != nil else { return nil }
        guard let object = try JSONSerialization.jsonObject(with: Data(contentsOf: shared)) as? [String: Any] else {
            throw FolderError.manifest("\(shared.path) is not an object")
        }
        guard let values = object[site] else { return nil }
        guard let numbers = values as? [NSNumber] else { throw FolderError.manifest("\(shared.path): \(site) is not an array") }
        return numbers.map(\.floatValue)
    }

    /// Regenerated means compared with a legacy array.
    struct MeansComparison: Codable, Equatable, Sendable {
        /// Relative flag threshold: a difference above this fraction of the
        /// site's mean |value| means the recipe did not reproduce.
        static let relativeThreshold = 1e-3

        let maxAbsDifference: Double
        let meanAbsValue: Double
        let threshold: Double
        let reproduced: Bool

        enum CodingKeys: String, CodingKey {
            case reproduced, threshold
            case maxAbsDifference = "max_abs_difference"
            case meanAbsValue = "mean_abs_value"
        }

        static func compare(regenerated: [Float], legacy: [Float]) throws -> MeansComparison {
            guard regenerated.count == legacy.count, !regenerated.isEmpty else {
                throw FolderError.mismatch("regenerated means hold \(regenerated.count) values, the legacy array \(legacy.count)")
            }
            let maxAbs = zip(regenerated, legacy).map { abs(Double($0) - Double($1)) }.max() ?? 0
            let meanAbs = regenerated.reduce(0.0) { $0 + abs(Double($1)) } / Double(regenerated.count)
            let threshold = relativeThreshold * meanAbs
            return MeansComparison(maxAbsDifference: maxAbs, meanAbsValue: meanAbs, threshold: threshold,
                                   reproduced: maxAbs <= threshold)
        }
    }

    /// One site's regenerated means: the file written, and how they compare
    /// with the legacy array (nil when the run holds none for the site).
    struct SiteMeansRegeneration: Codable, Equatable, Sendable {
        let site: String
        /// The `SiteMeans` file in `analysis/means/`, named by its build and
        /// a digest of its bytes (earlier generations: of the sample).
        let file: String
        /// The build that reduced these means.
        let build: Int
        let git: String
        let legacy: MeansComparison?
    }

    struct MeansPayload: Codable, Equatable, Sendable {
        static let schema = 1
        let corpusID: String
        let positions: Int
        let sampleSeed: String
        let positionsSHA256: String
        let sites: [SiteMeansRegeneration]

        enum CodingKeys: String, CodingKey {
            case positions, sites
            case corpusID = "corpus_id"
            case sampleSeed = "sample_seed"
            case positionsSHA256 = "positions_sha256"
        }

        func merging(_ updates: [SiteMeansRegeneration]) -> MeansPayload {
            let replaced = Set(updates.map(\.site))
            return MeansPayload(corpusID: corpusID, positions: positions, sampleSeed: sampleSeed,
                                positionsSHA256: positionsSHA256,
                                sites: (sites.filter { !replaced.contains($0.site) } + updates).sorted { $0.site < $1.site })
        }
    }
}

extension AblationRunFolder {
    /// The means this build may use for mean ablation at `site` of a run,
    /// and where they came from: a schema-2 run's own
    /// `passes/means.<site>.json`, else the means product's regenerated
    /// means (`analysis/means/`). A schema-1 run's legacy arrays are never
    /// read (no provenance). The one reader the live pass and R8 share.
    static func readableMeans(site: AblationSiteID, runFolder: URL, run: StoredRun) throws -> ([Float], String) {
        if run.schema == currentSchema {
            guard let reference = run.manifest["reference_sample"] as? [String: Any],
                  let digest = reference["positions_sha256"] as? String,
                  let modelSHA = run.manifest["model_file_sha256"] as? String else {
                throw FolderError.missing("the run recorded no reference sample: mean ablation cannot be rebuilt")
            }
            let means = try SiteMeans.read(
                at: meansURL(runFolder.appendingPathComponent("passes"), site: site.description),
                site: site.description, referencePositionsSHA256: digest, modelFileSHA256: modelSHA)
            return (means.values, "the run's means")
        }
        guard let product = try analysisProduct(
            named: .means, schema: MeansPayload.schema, payload: MeansPayload.self, runFolder: runFolder, run: run),
              let entry = product.payload.sites.first(where: { $0.site == site.description }) else {
            throw FolderError.missing("the run (schema 1) has no readable means for \(site) (its legacy arrays are never "
                + "read; run --ablation-analysis --ablation-product means)")
        }
        let means = try SiteMeans.read(
            at: analysisFolderURL(runFolder, product: .means).appendingPathComponent(entry.file),
            site: site.description, referencePositionsSHA256: product.payload.positionsSHA256,
            modelFileSHA256: product.modelFileSHA256)
        return (means.values, "regenerated means (build \(entry.build); the run's passes used the legacy arrays)")
    }
}

extension AblationRunFolder.StoredRun {
    /// Refuses a map resume on another build than the run's: a resume runs
    /// passes, and passes from two builds would be paired with one intact
    /// pass. Analysis products (`analysis/`) are not resumes and may come
    /// from any build.
    func requireResumableBuild(_ build: Int) throws {
        guard manifest["build"] as? Int == build else {
            throw AblationRunFolder.FolderError.mismatch(
                "the run's build (\(manifest["build"] ?? "?")) differs from this one's (\(build)); "
                + "only \(AblationMapCLI.summariesOnlyFlag) may use another build")
        }
    }
}
