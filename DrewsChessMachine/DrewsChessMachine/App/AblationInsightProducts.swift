import Foundation

/// The insight products (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// phases 3-9) that describe one model on one puzzle set, found under the
/// Insight folder and read for the A11 cards.
///
/// Each product is read as its command wrote it — the stored numbers, never
/// recomputed (a card that re-derived a lens rank or a saliency value would
/// be a second implementation that could drift from the command's). The
/// readers below are the decoders of those files: the commands write them
/// through `JSONSerialization` or their record formats, and no other reader
/// of these files existed before the cards.
///
/// **Which folder.** A product counts for a subject only when its own
/// manifest or summary names the subject's model file SHA-256 and, for a
/// per-puzzle product, the subject's set fingerprint (a product of another
/// checkpoint or set is never shown as this one's). Several folders can
/// describe the same subject (a pilot rung and the full run, a superseded
/// build): the one written by the newest build is used, ties broken by path,
/// and the others are listed so the card can name what it did not read.
/// Pilot folders that hold only pilot reports match no product kind. A folder
/// is identified by its provenance file alone (manifest or summary); its data
/// files are checked when it is read, so a newest folder missing one is
/// reported as unreadable rather than passed over for an older build.
///
/// **Where.** The folders the commands write to: `<root>/<product>/` and one
/// level below (`concept-probes/<run>/`, `logit-lens/<run>/`,
/// `activation-stats/<run>/`). The F2 probe record is found by its name
/// (`ProbeRecordStore.baseName`) in any first-level folder.
struct AblationInsightProducts: Sendable {
    /// The model and set every product must describe.
    struct Subject: Sendable, Equatable {
        let modelFileSHA256: String
        let modelID: String
        /// The trainer step of the model file (from its header), which names
        /// its F2 probe record; nil when the file records none.
        let trainerStep: Int?
        let setID: String
        let setFingerprintSHA256: String
        let puzzles: Int
    }

    /// A product found for the subject, with the folders of the same kind
    /// and subject that were not chosen.
    struct Located<Value: Sendable>: Sendable {
        let folder: URL
        let build: Int
        let value: Value
        let notChosen: [URL]
        /// Folders of the subject refused before choosing ("folder: why"):
        /// an unsupported schema, a run whose own checks failed.
        var refused: [String] = []
        /// Folders of the kind that could not be identified ("folder: why"):
        /// possibly the subject's (a newer product this build cannot
        /// decode), so they are named beside the one read.
        var unreadable: [String] = []

        /// "folder (build N)", the folders of the same model and set not
        /// read (an older build, an equal build later by path, or a
        /// less-preferred form), and those refused.
        var provenance: String {
            "\(folder.lastPathComponent) (build \(build))"
                + (notChosen.isEmpty ? "" : "; not read: " + notChosen.map(\.lastPathComponent).joined(separator: ", "))
                + (refused.isEmpty ? "" : "; refused: " + refused.joined(separator: "; "))
                + (unreadable.isEmpty ? "" : "; unreadable: " + unreadable.joined(separator: "; "))
        }
    }

    /// One product kind's outcome for the subject.
    enum Lookup<Value: Sendable>: Sendable {
        case found(Located<Value>)
        /// Why there is none (no folder names the subject, or the one that
        /// does is unreadable).
        case notAvailable(String)

        var located: Located<Value>? {
            if case .found(let located) = self { return located }
            return nil
        }
    }

    enum ProductError: Error, LocalizedError {
        case unreadable(String)
        var errorDescription: String? {
            switch self { case .unreadable(let detail): return detail }
        }
    }

    /// Folders under the root that could not be listed (a product inside
    /// one would be missed; the cards say so).
    let unlistedFolders: [String]
    let root: URL
    let subject: Subject
    /// A3, per site of the model (the probes read F3's held-out sample, not
    /// the puzzle set, so only the model must match).
    let conceptProbes: Lookup<ConceptProbeProduct>
    /// A4, per puzzle of the set.
    let logitLens: Lookup<LogitLensProduct>
    /// A6 on missed puzzles, per puzzle (only the puzzles the run chose).
    let saliency: Lookup<SaliencyProduct>
    /// A6 on solved puzzles (`--saliency-select solved`). Missed and solved
    /// runs draw from disjoint populations, so each selection is chosen on
    /// its own: a newer run of one never hides the other's puzzles.
    let solvedSaliency: Lookup<SaliencyProduct>
    /// A7, per missed puzzle.
    let headAgreement: Lookup<HeadAgreementProduct>
    /// F2: the model's probe record on the set (top moves, margins).
    let probeRecord: Lookup<ProbeRecordProduct>
    /// A1: a checkpoint history of the set whose checkpoint list holds the
    /// model file.
    let history: Lookup<HistoryProduct>
    /// F3 statistics: the folder and the data its manifest names
    /// (`data_sha256`), so a reader can refuse a folder whose data changed
    /// after it was chosen.
    struct StatisticsSource: Sendable, Equatable {
        let folder: URL
        let dataSHA256: String
    }

    /// F3 statistics holding the model (`kind` single preferred), found by
    /// discovery.
    let activationStatistics: Lookup<StatisticsSource>
    /// The statistics the microscope fits its tuned lens from: the ones the
    /// chosen lens product (A4) recorded fitting from, so the microscope's
    /// tuned lens is the one the puzzle card's ranks came from; discovery's
    /// (`activationStatistics`) only when no lens product of the subject
    /// recorded any.
    let tunedLensStatistics: Lookup<StatisticsSource>
    /// A8: every representation-similarity report naming the model, one per
    /// pairing of models (`RepresentationSimilarityReports`; the reports read
    /// F3's held-out sample, not the puzzle set, so only the model must match).
    let representationSimilarity: RepresentationSimilarityReports

    /// `~/Library/Application Support/DrewsChessMachine/Insight`.
    static var defaultRoot: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/DrewsChessMachine/Insight", isDirectory: true)
    }

    /// Scans `root` for every product of `subject`. Synchronous file work
    /// (the chosen products are read whole): call off the main actor.
    static func discover(root: URL, subject: Subject) -> AblationInsightProducts {
        let (folders, unlisted) = candidateFolders(root: root)
        func lookup<Value: Sendable>(_ name: String, perPuzzle: Bool,
                                     identify: (URL, Subject) throws -> Candidate?) -> Lookup<Value> {
            choose(name, perPuzzle: perPuzzle, folders, subject, unlisted: unlisted, identify: identify)
        }
        let logitLens: Lookup<LogitLensProduct> = lookup("logit lens (A4)", perPuzzle: true, identify: LogitLensProduct.identify)
        let statistics: Lookup<StatisticsSource> = lookup("F3 statistics", perPuzzle: false, identify: identifyStatistics)
        return AblationInsightProducts(
            unlistedFolders: unlisted,
            root: root, subject: subject,
            conceptProbes: lookup("concept probes (A3)", perPuzzle: false, identify: ConceptProbeProduct.identify),
            logitLens: logitLens,
            saliency: lookup("saliency (A6) on missed puzzles", perPuzzle: true) {
                try SaliencyProduct.identify(folder: $0, subject: $1, selection: .missed)
            },
            solvedSaliency: lookup("saliency (A6) on solved puzzles", perPuzzle: true) {
                try SaliencyProduct.identify(folder: $0, subject: $1, selection: .solved)
            },
            headAgreement: lookup("head agreement (A7)", perPuzzle: true, identify: HeadAgreementProduct.identify),
            probeRecord: subject.trainerStep == nil
                ? .notAvailable("the model file's trainer step is unknown, and it names the probe record")
                : lookup("probe record (F2)", perPuzzle: true, identify: ProbeRecordProduct.identify),
            history: lookup("checkpoint history (A1)", perPuzzle: true, identify: HistoryProduct.identify),
            activationStatistics: statistics,
            tunedLensStatistics: tunedLensSource(lens: logitLens, discovered: statistics),
            representationSimilarity: RepresentationSimilarityReports.discover(root: root, subject: subject))
    }

    /// The tuned lens's statistics: the folder the chosen lens product
    /// recorded (`summary.json`'s `statistics`), refused unless it still
    /// holds the data it recorded (its manifest's `data_sha256`); the
    /// discovered statistics only when no lens product recorded a source.
    static func tunedLensSource(lens: Lookup<LogitLensProduct>, discovered: Lookup<StatisticsSource>) -> Lookup<StatisticsSource> {
        guard let located = lens.located, let recorded = located.value.summary.statistics else { return discovered }
        let folder = URL(fileURLWithPath: recorded.path, isDirectory: true)
        let source = "the statistics the lens (\(located.folder.lastPathComponent)) was fitted from, \(recorded.path),"
        do {
            let manifestURL = folder.appendingPathComponent(ActivationStatsFile.manifestName)
            guard FileManager.default.fileExists(atPath: manifestURL.path) else {
                return .notAvailable("\(source) are gone")
            }
            let manifest = try JSONDecoder().decode(ActivationStatsFile.Manifest.self, from: Data(contentsOf: manifestURL))
            guard manifest.dataSHA256 == recorded.dataSHA256 else {
                return .notAvailable("\(source) now hold other data (\(manifest.dataSHA256.prefix(12))…, recorded "
                    + "\(recorded.dataSHA256.prefix(12))…)")
            }
            return .found(Located(folder: folder, build: manifest.build,
                                  value: StatisticsSource(folder: folder, dataSHA256: recorded.dataSHA256), notChosen: []))
        } catch {
            return .notAvailable("\(source) are unreadable: \(error.localizedDescription)")
        }
    }

    /// Every directory one and two levels below `root`, sorted by path, and
    /// the folders that could not be listed. A missing root gives none
    /// (every product is then not available, saying where it looked).
    static func candidateFolders(root: URL) -> (folders: [URL], unlisted: [String]) {
        var unlisted: [String] = []
        func directories(in url: URL) -> [URL] {
            let entries: [URL]
            do {
                entries = try FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: nil,
                                                                      options: [.skipsHiddenFiles])
            } catch {
                unlisted.append("\(url.path): \(error.localizedDescription)")
                return []
            }
            return entries.filter { entry in
                var isDirectory: ObjCBool = false
                return FileManager.default.fileExists(atPath: entry.path, isDirectory: &isDirectory) && isDirectory.boolValue
            }
        }
        guard FileManager.default.fileExists(atPath: root.path) else { return ([], []) }
        let first = directories(in: root)
        return ((first + first.flatMap(directories(in:))).sorted { $0.path < $1.path }, unlisted)
    }

    /// What `identify` found in one folder: nothing of its kind (nil), or a
    /// product of the kind with its build and whether it describes the
    /// subject; a matching product is read only when chosen.
    struct Candidate {
        let build: Int
        let describesSubject: Bool
        /// Orders candidates before the build: a kind's preferred form (F3's
        /// single-model statistics over a paired pass) wins at any build.
        var preference = 0
        /// Why this product of the subject is never shown (a schema this
        /// build does not read, a run whose own checks failed): it is listed
        /// as refused and never chosen, so an older valid one is read.
        var refusal: String?
        let read: () throws -> Any

        init(build: Int, describesSubject: Bool, preference: Int = 0, refusal: String? = nil,
             read: @escaping () throws -> Any) {
            self.build = build
            self.describesSubject = describesSubject
            self.preference = preference
            self.refusal = refusal
            self.read = read
        }
    }

    /// Why a product's `schema` is not the one its command writes now
    /// (`current`), or nil when it is: a missing or other schema may order
    /// squares, signs or fields otherwise under the same keys.
    static func schemaRefusal(_ object: [String: Any], current: Int) -> String? {
        guard let schema = object["schema"] as? Int else { return "it records no schema (this build reads \(current))" }
        return schema == current ? nil : "schema \(schema) (this build reads \(current))"
    }

    /// The newest-build folder of a kind that describes `subject`, read; or
    /// why there is none. A chosen folder that fails to read is reported, not
    /// replaced by an older one: the newest is the one the card claims to
    /// show. A refused folder (`Candidate.refusal`) is never chosen and is
    /// named; `unlisted` folders (not listable, so possibly holding one) are
    /// named when nothing is found.
    static func choose<Value: Sendable>(_ name: String, perPuzzle: Bool, _ folders: [URL], _ subject: Subject,
                                        unlisted: [String] = [],
                                        identify: (URL, Subject) throws -> Candidate?) -> Lookup<Value> {
        var matches: [(folder: URL, candidate: Candidate)] = []
        var unreadable: [String] = []
        var refused: [String] = []
        for folder in folders {
            do {
                guard let candidate = try identify(folder, subject), candidate.describesSubject else { continue }
                if let refusal = candidate.refusal {
                    refused.append("\(folder.lastPathComponent): \(refusal)")
                } else {
                    matches.append((folder, candidate))
                }
            } catch {
                unreadable.append("\(folder.lastPathComponent): \(error.localizedDescription)")
            }
        }
        // Preferred form first, then the newest build; ties by path (folders
        // arrive sorted by path).
        let ordered = matches.enumerated().sorted { a, b in
            let x = a.element.candidate, y = b.element.candidate
            if x.preference != y.preference { return x.preference > y.preference }
            return x.build != y.build ? x.build > y.build : a.offset < b.offset
        }.map(\.element)
        guard let chosen = ordered.first else {
            let skipped = (unreadable.isEmpty ? "" : " (unreadable: \(unreadable.joined(separator: "; ")))")
                + (refused.isEmpty ? "" : " (refused: \(refused.joined(separator: "; ")))")
                + (unlisted.isEmpty ? "" : " (folders that could not be listed: \(unlisted.joined(separator: "; ")))")
            return .notAvailable("no \(name) of model \(subject.modelID) (file \(subject.modelFileSHA256.prefix(12))…)"
                + (perPuzzle ? " on set \(subject.setID)" : "") + " in the Insight folder" + skipped)
        }
        do {
            guard let value = try chosen.candidate.read() as? Value else {
                return .notAvailable("\(chosen.folder.path) read as another kind of product")
            }
            return .found(Located(folder: chosen.folder, build: chosen.candidate.build, value: value,
                                  notChosen: ordered.dropFirst().map(\.folder), refused: refused, unreadable: unreadable))
        } catch {
            return .notAvailable("\(chosen.folder.path) is unreadable: \(error.localizedDescription)")
        }
    }

    /// F3 statistics holding the subject's model: a single-model folder or a
    /// paired pass one of whose two models it is (both kinds
    /// `LogitLensCLI.tunedLenses` reads, the tuned lens's source). The
    /// model's own single-model statistics are preferred at any build: they
    /// are what `--logit-lens` was run from for the model (A4), so the
    /// microscope's tuned lens is the one the lens product scored.
    static func identifyStatistics(folder: URL, subject: Subject) throws -> Candidate? {
        let url = folder.appendingPathComponent(ActivationStatsFile.manifestName)
        guard FileManager.default.fileExists(atPath: url.path),
              try jsonObject(at: url)["sample"] != nil else { return nil }
        let manifest = try JSONDecoder().decode(ActivationStatsFile.Manifest.self, from: Data(contentsOf: url))
        guard manifest.kind == "single" || manifest.kind == "pair" else { return nil }
        let matches = manifest.models.contains { $0.fileSHA256 == subject.modelFileSHA256 }
        return Candidate(build: manifest.build, describesSubject: matches, preference: manifest.kind == "single" ? 1 : 0) {
            guard FileManager.default.fileExists(atPath: folder.appendingPathComponent(ActivationStatsFile.dataName).path) else {
                throw ProductError.unreadable("\(folder.path) has no \(ActivationStatsFile.dataName)")
            }
            return StatisticsSource(folder: folder, dataSHA256: manifest.dataSHA256)
        }
    }

    /// Refuses a product folder missing a data file its provenance names.
    static func requireFile(_ name: String, in folder: URL) throws -> URL {
        let url = folder.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw ProductError.unreadable("\(folder.path) has no \(name)")
        }
        return url
    }

    /// The JSON object at `url`, refused when it is not an object.
    static func jsonObject(at url: URL) throws -> [String: Any] {
        guard let object = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
            throw ProductError.unreadable("\(url.path) is not a JSON object")
        }
        return object
    }

    /// One JSON line per value, decoded in order; the line number of a line
    /// that does not decode is named.
    static func decodeLines<T: Decodable>(_ type: T.Type, at url: URL) throws -> [T] {
        let decoder = JSONDecoder()
        var out: [T] = []
        for (number, line) in try Data(contentsOf: url).split(separator: UInt8(ascii: "\n")).enumerated() where !line.isEmpty {
            do {
                out.append(try decoder.decode(T.self, from: Data(line)))
            } catch {
                throw ProductError.unreadable("\(url.lastPathComponent) line \(number + 1): \(error.localizedDescription)")
            }
        }
        return out
    }
}

/// The model a product names (`model` object of a summary or manifest).
struct InsightProductModel: Decodable, Sendable, Equatable {
    let fileSHA256: String
    let modelID: String

    enum CodingKeys: String, CodingKey {
        case fileSHA256 = "file_sha256"
        case modelID = "model_id"
    }
}

// MARK: - A3 concept probes

/// `--concept-probes` output (`manifest.json` + `probes.json`): every site's
/// ridge probes, their test-fold metrics, the control task's and each probe's
/// weights over the site's units.
struct ConceptProbeProduct: Sendable {
    struct Manifest: Decodable, Sendable {
        let kind: String
        let build: Int
        let git: String
        let model: InsightProductModel
        /// Sites whose F3 readback network differed from production beyond
        /// the tolerance and were accepted by name
        /// (`--activation-allow-readback-difference`): their probes read
        /// the site as computed, while that network's outputs moved. A card
        /// showing such a site's probes says so.
        let readbackDifferenceAllowed: [String]

        enum CodingKeys: String, CodingKey {
            case kind, build, git, model
            case readbackDifferenceAllowed = "readback_difference_allowed"
        }
    }

    struct Probe: Decodable, Sendable, Equatable {
        let label: String
        let binary: Bool
        let test: ConceptProbe.Metrics
        let control: ConceptProbe.Metrics
        /// The label is constant within its control groups, so its control
        /// is the label itself and its selectivity is 0 by construction.
        let controlIsLabel: Bool
        let selectivityAUROC: Double?
        let selectivityR2: Double?
        /// One weight per unit of the site (channel, or hidden unit), the
        /// fitted readout's.
        let weights: [Double]

        enum CodingKeys: String, CodingKey {
            case label, binary, test, control, weights
            case controlIsLabel = "control_is_label"
            case selectivityAUROC = "selectivity_auroc"
            case selectivityR2 = "selectivity_r2"
        }

        /// The probe's headline score: AUROC for a binary label, R² otherwise.
        var score: Double? { binary ? test.auroc : test.r2 }
        /// Score minus the control task's.
        var selectivity: Double? { binary ? selectivityAUROC : selectivityR2 }
    }

    struct Site: Decodable, Sendable {
        let site: String
        let units: Int
        /// Nil for a site without squares (value.fc1): its probes read the
        /// position only.
        let squareLabels: [Probe]?
        let positionLabels: [Probe]

        /// Every probe of the site, square labels first.
        var probes: [Probe] { (squareLabels ?? []) + positionLabels }

        enum CodingKeys: String, CodingKey {
            case site, units
            case squareLabels = "square_labels"
            case positionLabels = "position_labels"
        }
    }

    private struct Probes: Decodable {
        let sites: [Site]
    }

    let manifest: Manifest
    let sites: [Site]

    static func identify(folder: URL, subject: AblationInsightProducts.Subject) throws -> AblationInsightProducts.Candidate? {
        let manifestURL = folder.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else { return nil }
        let object = try AblationInsightProducts.jsonObject(at: manifestURL)
        guard object["kind"] as? String == "concept_probes" else { return nil }
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL))
        return AblationInsightProducts.Candidate(build: manifest.build,
                                                 describesSubject: manifest.model.fileSHA256 == subject.modelFileSHA256,
                                                 refusal: AblationInsightProducts.schemaRefusal(object, current: ConceptProbeCLI.schema)) {
            try read(manifest: manifest, probesURL: try AblationInsightProducts.requireFile("probes.json", in: folder))
        }
    }

    static func read(manifest: Manifest, probesURL: URL) throws -> ConceptProbeProduct {
        let probes = try JSONDecoder().decode(Probes.self, from: Data(contentsOf: probesURL))
        for site in probes.sites {
            for probe in site.probes where probe.weights.count != site.units {
                throw AblationInsightProducts.ProductError.unreadable(
                    "probes.json: \(site.site) \(probe.label) has \(probe.weights.count) weights for \(site.units) units")
            }
        }
        return ConceptProbeProduct(manifest: manifest, sites: probes.sites)
    }

    func site(_ name: String) -> Site? { sites.first { $0.site == name } }
}

// MARK: - A4 logit lens

/// `--logit-lens` output: `summary.json` and one `AblationPassRecord` per
/// lens (`<kind>.block<i>.bin`) beside `production.bin`, rows in set order.
struct LogitLensProduct: Sendable {
    struct Summary: Decodable, Sendable {
        struct SetRef: Decodable, Sendable {
            let label: String
            let fingerprintSHA256: String
            let puzzles: Int

            enum CodingKeys: String, CodingKey {
                case label, puzzles
                case fingerprintSHA256 = "fingerprint_sha256"
            }
        }

        /// A record's summary as the command wrote it
        /// (`LogitLensCLI.recordSummary`): the reader recomputes it from the
        /// record it reads, so a record of another run restored under a
        /// lens's name is refused.
        struct RecordStatistics: Decodable, Sendable {
            let solved: Int
            let medianRank: Double
            let meanRank: Double
            let rankOneFraction: Double
            let meanNLL: Double

            enum CodingKeys: String, CodingKey {
                case solved
                case medianRank = "median_rank"
                case meanRank = "mean_rank"
                case rankOneFraction = "rank_one_fraction"
                case meanNLL = "mean_nll"
            }
        }

        struct Lens: Decodable, Sendable {
            let name: String
            let kind: String
            let block: Int
            let statistics: RecordStatistics

            enum CodingKeys: String, CodingKey { case name, kind, block }

            init(from decoder: Decoder) throws {
                let container = try decoder.container(keyedBy: CodingKeys.self)
                name = try container.decode(String.self, forKey: .name)
                kind = try container.decode(String.self, forKey: .kind)
                block = try container.decode(Int.self, forKey: .block)
                statistics = try RecordStatistics(from: decoder)
            }
        }

        /// The F3 statistics the tuned lenses were fitted from
        /// (`LogitLensCLI.tunedLenses`'s reference); nil when no tuned lens
        /// was built.
        struct StatisticsSource: Decodable, Sendable {
            let path: String
            let dataSHA256: String

            enum CodingKeys: String, CodingKey {
                case path
                case dataSHA256 = "data_sha256"
            }
        }

        let kind: String
        let build: Int
        let blocks: Int
        let model: InsightProductModel
        let set: SetRef
        let lenses: [Lens]
        let production: RecordStatistics
        let statistics: StatisticsSource?
    }

    /// What identifies a lens folder: decoded before choosing, so a newest
    /// folder whose lens list is malformed is reported, not passed over.
    private struct Identity: Decodable {
        let build: Int
        let model: InsightProductModel
        let set: Summary.SetRef
    }

    let summary: Summary
    let production: AblationPassRecord
    /// Each lens's record, keyed by its name (`raw.block2`).
    let records: [String: AblationPassRecord]

    static func identify(folder: URL, subject: AblationInsightProducts.Subject) throws -> AblationInsightProducts.Candidate? {
        let url = folder.appendingPathComponent("summary.json")
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let object = try AblationInsightProducts.jsonObject(at: url)
        guard object["kind"] as? String == "logit_lens" else { return nil }
        let identity = try JSONDecoder().decode(Identity.self, from: Data(contentsOf: url))
        let matches = identity.model.fileSHA256 == subject.modelFileSHA256
            && identity.set.fingerprintSHA256 == subject.setFingerprintSHA256 && identity.set.puzzles == subject.puzzles
        return AblationInsightProducts.Candidate(build: identity.build, describesSubject: matches,
                                                 refusal: AblationInsightProducts.schemaRefusal(object, current: LogitLensCLI.schema)) {
            try read(folder: folder, summary: try JSONDecoder().decode(Summary.self, from: Data(contentsOf: url)))
        }
    }

    /// The summary's records, each checked to hold one row per puzzle; the
    /// lens list must name each lens once, by its kind and an in-range block
    /// (`<kind>.block<i>`, the file the command wrote).
    static func read(folder: URL, summary: Summary) throws -> LogitLensProduct {
        guard summary.blocks > 0 else {
            throw AblationInsightProducts.ProductError.unreadable("summary.json: \(summary.blocks) blocks")
        }
        var names = Set<String>()
        for lens in summary.lenses {
            guard ["raw", "tuned"].contains(lens.kind), (0..<summary.blocks).contains(lens.block),
                  lens.name == "\(lens.kind).block\(lens.block)", names.insert(lens.name).inserted else {
                throw AblationInsightProducts.ProductError.unreadable(
                    "summary.json: lens \(lens.name) (\(lens.kind), block \(lens.block)) is not a distinct lens of the \(summary.blocks) blocks")
            }
        }
        func record(_ name: String, statistics: Summary.RecordStatistics) throws -> AblationPassRecord {
            let record = try AblationPassRecord(decoding: Data(contentsOf: folder.appendingPathComponent("\(name).bin")))
            guard record.rank.count == summary.set.puzzles else {
                throw AblationInsightProducts.ProductError.unreadable(
                    "\(name).bin holds \(record.rank.count) rows; the summary's set has \(summary.set.puzzles)")
            }
            guard describes(record, statistics) else {
                throw AblationInsightProducts.ProductError.unreadable(
                    "\(name).bin is not the record summary.json describes (its solved count, ranks or NLL differ)")
            }
            return record
        }
        var records: [String: AblationPassRecord] = [:]
        for lens in summary.lenses { records[lens.name] = try record(lens.name, statistics: lens.statistics) }
        return LogitLensProduct(summary: summary, production: try record("production", statistics: summary.production),
                                records: records)
    }

    /// Whether `statistics` (written by the command) are `record`'s, recomputed
    /// by the command's own summary (`LogitLensCLI.recordSummary`): the
    /// solved count exactly, the means to a relative 1e-12 (the JSON text of
    /// a Double).
    static func describes(_ record: AblationPassRecord, _ statistics: Summary.RecordStatistics) -> Bool {
        let own = LogitLensCLI.recordSummary(record)
        func close(_ key: String, _ written: Double) -> Bool {
            guard let value = (own[key] as? Double) ?? (own[key] as? Int).map(Double.init) else { return false }
            return abs(value - written) <= 1e-12 * max(1, abs(value))
        }
        return own["solved"] as? Int == statistics.solved && close("median_rank", statistics.medianRank)
            && close("mean_rank", statistics.meanRank) && close("rank_one_fraction", statistics.rankOneFraction)
            && close("mean_nll", statistics.meanNLL)
    }

    /// One block's ranks of the right move at a puzzle: raw and tuned (nil
    /// where that lens was not built).
    struct Depth: Sendable, Equatable {
        let block: Int
        let rawRank: Int?
        let tunedRank: Int?
    }

    /// The right move's rank by depth at `puzzle`, and production's.
    func depths(puzzle: Int) -> (blocks: [Depth], production: Int)? {
        guard production.rank.indices.contains(puzzle) else { return nil }
        let blocks = (0..<summary.blocks).map { block in
            Depth(block: block, rawRank: records["raw.block\(block)"].map { Int($0.rank[puzzle]) },
                  tunedRank: records["tuned.block\(block)"].map { Int($0.rank[puzzle]) })
        }
        return (blocks, Int(production.rank[puzzle]))
    }
}

// MARK: - A6 saliency

/// `--saliency` output: `manifest.json` and one `puzzles.jsonl` line per
/// puzzle the run chose (missed or solved large-set puzzles with a margin,
/// `puzzle_selection`), each with the trained network's three maps by board
/// square (`GameState.board` order).
struct SaliencyProduct: Sendable {
    struct Manifest: Decodable, Sendable {
        let build: Int
        let git: String
        let modelFileSHA256: String
        let setFingerprintSHA256: String
        /// Puzzles the run measured (its sample of the selected ones).
        let puzzles: Int
        /// Which of production's puzzles the run drew from.
        let selection: SaliencyPuzzleSelection
        let trunkOnly: Bool

        enum CodingKeys: String, CodingKey {
            case build, git, puzzles
            case modelFileSHA256 = "model_file_sha256"
            case setFingerprintSHA256 = "set_fingerprint_sha256"
            case trunkOnly = "trunk_only"
            case selection = "puzzle_selection"
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            build = try container.decode(Int.self, forKey: .build)
            git = try container.decode(String.self, forKey: .git)
            modelFileSHA256 = try container.decode(String.self, forKey: .modelFileSHA256)
            setFingerprintSHA256 = try container.decode(String.self, forKey: .setFingerprintSHA256)
            puzzles = try container.decode(Int.self, forKey: .puzzles)
            trunkOnly = try container.decode(Bool.self, forKey: .trunkOnly)
            // Builds before `--saliency-select` wrote no selection because
            // they had only one: their runs are missed puzzles by
            // construction (`SaliencyCLI.schema`'s note), not by assumption.
            selection = try container.decodeIfPresent(SaliencyPuzzleSelection.self, forKey: .selection) ?? .missed
        }
    }

    struct Maps: Decodable, Sendable, Equatable {
        let occlusionBaseline: Double
        let editBaseline: Double
        let occlusion: [Double?]
        let edits: [Double?]
        let editStatus: [Saliency.EditStatus]
        let gradientTimesInput: [Double?]
        /// Gradient × input's share on the broadcast and constant planes.
        let wholeBoard: Double

        enum CodingKeys: String, CodingKey {
            case occlusion, edits
            case occlusionBaseline = "occlusion_baseline"
            case editBaseline = "edit_baseline"
            case editStatus = "edit_status"
            case gradientTimesInput = "gradient_x_input"
            case wholeBoard = "whole_board"
        }
    }

    struct Line: Decodable, Sendable, Equatable {
        let puzzleIndex: Int
        let puzzle: String
        /// The accepted move with the largest logit; null when the command
        /// recorded none.
        let solution: String?
        let rival: String
        let productionFrozenMargin: Double
        let trained: Maps

        enum CodingKeys: String, CodingKey {
            case puzzle, solution, rival, trained
            case puzzleIndex = "puzzle_index"
            case productionFrozenMargin = "production_frozen_margin"
        }
    }

    let manifest: Manifest
    /// Each chosen puzzle's line, keyed by puzzle index.
    let lines: [Int: Line]

    /// A saliency run of `subject` drawn from `selection`'s puzzles; a run of
    /// the other selection does not describe this lookup's subject.
    static func identify(folder: URL, subject: AblationInsightProducts.Subject,
                         selection: SaliencyPuzzleSelection) throws -> AblationInsightProducts.Candidate? {
        let manifestURL = folder.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else { return nil }
        let object = try AblationInsightProducts.jsonObject(at: manifestURL)
        guard object["occlusion"] != nil else { return nil }
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL))
        let matches = manifest.modelFileSHA256 == subject.modelFileSHA256 && manifest.setFingerprintSHA256 == subject.setFingerprintSHA256
            && manifest.selection == selection
        var refusal: String?
        if matches {
            refusal = try AblationInsightProducts.schemaRefusal(object, current: SaliencyCLI.schema) ?? checksRefusal(folder: folder)
        }
        return AblationInsightProducts.Candidate(build: manifest.build, describesSubject: matches, refusal: refusal) {
            try read(manifest: manifest, linesURL: try AblationInsightProducts.requireFile("puzzles.jsonl", in: folder),
                     puzzles: subject.puzzles)
        }
    }

    /// Why a run's maps may not be shown: the command writes its files
    /// before it checks them (exit 164, "results written"), so a run whose
    /// sanity check, plane check or fp32 bound failed (`summary.json`) is
    /// refused, never preferred over a passing one. Nil when all three held.
    static func checksRefusal(folder: URL) throws -> String? {
        let summaryURL = folder.appendingPathComponent("summary.json")
        guard FileManager.default.fileExists(atPath: summaryURL.path) else {
            return "it has no summary.json (the verdicts of its own checks)"
        }
        let summary = try AblationInsightProducts.jsonObject(at: summaryURL)
        let checks: [(name: String, value: Bool?)] = [
            ("random-weight sanity check", (summary["sanity_check"] as? [String: Any])?["passed"] as? Bool),
            ("halfmove-clock plane check", (summary["finite_difference"] as? [String: Any])?["passed"] as? Bool),
            ("fp32 bound against production", (summary["fp32_vs_production"] as? [String: Any])?["within_bound"] as? Bool),
        ]
        let unrecorded = checks.filter { $0.value == nil }.map(\.name)
        guard unrecorded.isEmpty else { return "summary.json records no verdict of the \(unrecorded.joined(separator: ", "))" }
        let failed = checks.filter { $0.value == false }.map(\.name)
        return failed.isEmpty ? nil : "its own checks failed (\(failed.joined(separator: ", ")))"
    }

    static func read(manifest: Manifest, linesURL: URL, puzzles: Int) throws -> SaliencyProduct {
        var lines: [Int: Line] = [:]
        for line in try AblationInsightProducts.decodeLines(Line.self, at: linesURL) {
            guard (0..<puzzles).contains(line.puzzleIndex), lines[line.puzzleIndex] == nil else {
                throw AblationInsightProducts.ProductError.unreadable(
                    "puzzles.jsonl: puzzle index \(line.puzzleIndex) is outside the set or repeated")
            }
            let maps = line.trained
            guard maps.occlusion.count == 64, maps.edits.count == 64, maps.editStatus.count == 64,
                  maps.gradientTimesInput.count == 64 else {
                throw AblationInsightProducts.ProductError.unreadable("puzzles.jsonl: puzzle \(line.puzzleIndex)'s maps are not 64 squares")
            }
            lines[line.puzzleIndex] = line
        }
        guard lines.count == manifest.puzzles else {
            throw AblationInsightProducts.ProductError.unreadable(
                "puzzles.jsonl holds \(lines.count) puzzles; its manifest says \(manifest.puzzles)")
        }
        return SaliencyProduct(manifest: manifest, lines: lines)
    }
}

// MARK: - A7 head agreement

/// `--head-agreement` output: `manifest.json` and one `children.jsonl` line
/// per missed puzzle: the right and played moves, their children's values
/// from the mover's view (by the rule for a terminal child) and which the
/// value head prefers.
struct HeadAgreementProduct: Sendable {
    struct Manifest: Decodable, Sendable {
        let build: Int
        let git: String
        let modelFileSHA256: String
        let setFingerprintSHA256: String

        enum CodingKeys: String, CodingKey {
            case build, git
            case modelFileSHA256 = "model_file_sha256"
            case setFingerprintSHA256 = "set_fingerprint_sha256"
        }
    }

    struct Line: Decodable, Sendable, Equatable {
        let puzzleIndex: Int
        let right: String
        let played: String
        let rightType: String
        let playedType: String
        let rightTerminal: String?
        let playedTerminal: String?
        /// W/D/L from the puzzle mover's view.
        let rightWDL: [Double]
        let playedWDL: [Double]
        let parentWDL: [Double]
        let preference: String

        enum CodingKeys: String, CodingKey {
            case right, played, preference
            case puzzleIndex = "puzzle_index"
            case rightType = "right_type"
            case playedType = "played_type"
            case rightTerminal = "right_terminal"
            case playedTerminal = "played_terminal"
            case rightWDL = "right_wdl"
            case playedWDL = "played_wdl"
            case parentWDL = "parent_wdl"
        }
    }

    let manifest: Manifest
    let lines: [Int: Line]

    static func identify(folder: URL, subject: AblationInsightProducts.Subject) throws -> AblationInsightProducts.Candidate? {
        let manifestURL = folder.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else { return nil }
        let object = try AblationInsightProducts.jsonObject(at: manifestURL)
        guard object["right_move"] != nil else { return nil }
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL))
        let matches = manifest.modelFileSHA256 == subject.modelFileSHA256 && manifest.setFingerprintSHA256 == subject.setFingerprintSHA256
        return AblationInsightProducts.Candidate(build: manifest.build, describesSubject: matches,
                                                 refusal: AblationInsightProducts.schemaRefusal(object, current: HeadAgreementCLI.schema)) {
            let linesURL = try AblationInsightProducts.requireFile("children.jsonl", in: folder)
            // The summary's miss count: a truncated file would read missing
            // puzzles as outside the run's coverage.
            let summary = try AblationInsightProducts.jsonObject(at: try AblationInsightProducts.requireFile("summary.json", in: folder))
            guard let misses = summary["misses"] as? Int, summary["puzzles"] as? Int == subject.puzzles else {
                throw AblationInsightProducts.ProductError.unreadable("summary.json names no miss count for \(subject.puzzles) puzzles")
            }
            var lines: [Int: Line] = [:]
            for line in try AblationInsightProducts.decodeLines(Line.self, at: linesURL) {
                guard (0..<subject.puzzles).contains(line.puzzleIndex), lines[line.puzzleIndex] == nil,
                      [line.rightWDL, line.playedWDL, line.parentWDL].allSatisfy({ $0.count == 3 }) else {
                    throw AblationInsightProducts.ProductError.unreadable(
                        "children.jsonl: puzzle \(line.puzzleIndex) is outside the set, repeated, or not three-way W/D/L")
                }
                lines[line.puzzleIndex] = line
            }
            guard lines.count == misses else {
                throw AblationInsightProducts.ProductError.unreadable(
                    "children.jsonl holds \(lines.count) puzzles; summary.json counts \(misses) misses")
            }
            return HeadAgreementProduct(manifest: manifest, lines: lines)
        }
    }
}

// MARK: - F2 probe record

/// The subject model's `--probe-records-out` record on the set, read through
/// `ProbeRecordStore` (its companion names the model file and the set).
struct ProbeRecordProduct: Sendable {
    let companion: ProbeRecordStore.Companion
    let record: AblationPassRecord

    static func identify(folder: URL, subject: AblationInsightProducts.Subject) throws -> AblationInsightProducts.Candidate? {
        guard let step = subject.trainerStep else { return nil }
        let url = ProbeRecordStore.companionURL(folder: folder, modelID: subject.modelID, trainerStep: step, setLabel: subject.setID)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let companion = try JSONDecoder().decode(ProbeRecordStore.Companion.self, from: Data(contentsOf: url))
        let matches = companion.modelFileSHA256 == subject.modelFileSHA256
            && companion.setFingerprintSHA256 == subject.setFingerprintSHA256
        return AblationInsightProducts.Candidate(build: companion.build, describesSubject: matches) {
            let read = try ProbeRecordStore.readRecord(companionAt: url, folder: folder)
            guard read.companion.puzzles == subject.puzzles, read.record.classes == 3 else {
                throw AblationInsightProducts.ProductError.unreadable(
                    "\(url.lastPathComponent): \(read.companion.puzzles) puzzles, \(read.record.classes) value classes; "
                        + "the set has \(subject.puzzles) puzzles and the value head is W/D/L")
            }
            return ProbeRecordProduct(companion: read.companion, record: read.record)
        }
    }
}

// MARK: - A1 checkpoint history

/// A `--checkpoint-history` folder of the subject's set whose frozen
/// checkpoint list holds the subject's model file: its lineage's history.
/// The history is read through `CheckpointHistoryData.read` (the Checkpoints
/// tab's reader); `history.json` names the set and the list, whose SHA-256
/// must be the one the history recorded.
struct HistoryProduct: Sendable {
    private struct Header: Decodable {
        struct SetRef: Decodable {
            let id: String
            let fingerprintSHA256: String
            let puzzles: Int

            enum CodingKeys: String, CodingKey {
                case id, puzzles
                case fingerprintSHA256 = "fingerprint_sha256"
            }
        }

        let build: Int
        let set: SetRef
        let checkpointList: String
        let checkpointListSHA256: String

        enum CodingKeys: String, CodingKey {
            case build, set
            case checkpointList = "checkpoint_list"
            case checkpointListSHA256 = "checkpoint_list_sha256"
        }
    }

    let data: CheckpointHistoryData
    /// The subject's own checkpoint in the list.
    let subjectStep: Int

    static func identify(folder: URL, subject: AblationInsightProducts.Subject) throws -> AblationInsightProducts.Candidate? {
        let headerURL = folder.appendingPathComponent("history.json")
        guard FileManager.default.fileExists(atPath: headerURL.path) else { return nil }
        let header = try JSONDecoder().decode(Header.self, from: Data(contentsOf: headerURL))
        guard header.set.fingerprintSHA256 == subject.setFingerprintSHA256, header.set.puzzles == subject.puzzles else {
            return AblationInsightProducts.Candidate(build: header.build, describesSubject: false) { () }
        }
        let (list, sha256) = try CheckpointList.read(at: URL(fileURLWithPath: header.checkpointList))
        guard sha256 == header.checkpointListSHA256 else {
            throw AblationInsightProducts.ProductError.unreadable(
                "\(header.checkpointList) has SHA-256 \(sha256), not the \(header.checkpointListSHA256) the history recorded")
        }
        guard let entry = list.entries.first(where: { $0.sha256 == subject.modelFileSHA256 }) else {
            return AblationInsightProducts.Candidate(build: header.build, describesSubject: false) { () }
        }
        return AblationInsightProducts.Candidate(build: header.build, describesSubject: true) {
            // The raster names its own list: it must be the one checked above,
            // with its puzzles and steps, or the ranks are another history's.
            let raster = try AblationInsightProducts.jsonObject(at: try AblationInsightProducts.requireFile("raster.json", in: folder))
            let data = try CheckpointHistoryData.read(folder: folder)
            guard raster["checkpoint_list_sha256"] as? String == header.checkpointListSHA256,
                  data.puzzles.count == subject.puzzles, data.steps == list.entries.map(\.trainerStep) else {
                throw AblationInsightProducts.ProductError.unreadable(
                    "raster.json's checkpoint list, puzzle count or steps differ from history.json's list \(header.checkpointListSHA256)")
            }
            return HistoryProduct(data: data, subjectStep: entry.trainerStep)
        }
    }

    /// The ID a history row names a run puzzle by: its Lichess ID, else its
    /// name in the set (`--checkpoint-history` writes `id` as the puzzle's
    /// metadata ID, falling back to the probe's name).
    static func rowID(of puzzle: AblationRunFolder.IndexedPuzzle) -> String {
        puzzle.id ?? puzzle.name
    }

    /// Whether a history row named `rowID` names run puzzle `puzzle`: by its
    /// Lichess ID in any set; by its set name (a puzzle without metadata)
    /// only when the history is of the run's set (`sameSet`) — another set
    /// may hold another puzzle of the same name.
    static func names(_ puzzle: AblationRunFolder.IndexedPuzzle, rowID: String, sameSet: Bool) -> Bool {
        if let id = puzzle.id { return id == rowID }
        return sameSet && puzzle.name == rowID
    }

    /// The history's row of run puzzle `entry` (by its set index): refused
    /// (nil) when the row names another puzzle (`rowID`).
    func puzzle(_ entry: AblationRunFolder.IndexedPuzzle) -> CheckpointHistoryData.Puzzle? {
        guard data.puzzles.indices.contains(entry.index), data.puzzles[entry.index].id == Self.rowID(of: entry) else { return nil }
        return data.puzzles[entry.index]
    }

    /// The right move's rank at every checkpoint of `puzzle` (255 = 255 or
    /// worse), in step order.
    func ranks(puzzle: Int) -> [UInt8] {
        let stride = data.steps.count
        return Array(data.raster[(puzzle * stride)..<((puzzle + 1) * stride)])
    }
}
