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

        /// "folder (build N)", and the folders of the same model and set not
        /// read (an older build, an equal build later by path, or a
        /// less-preferred form).
        var provenance: String {
            "\(folder.lastPathComponent) (build \(build))"
                + (notChosen.isEmpty ? "" : "; not read: " + notChosen.map(\.lastPathComponent).joined(separator: ", "))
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
    /// A6, per puzzle (only the puzzles the run chose).
    let saliency: Lookup<SaliencyProduct>
    /// A7, per missed puzzle.
    let headAgreement: Lookup<HeadAgreementProduct>
    /// F2: the model's probe record on the set (top moves, margins).
    let probeRecord: Lookup<ProbeRecordProduct>
    /// A1: a checkpoint history of the set whose checkpoint list holds the
    /// model file.
    let history: Lookup<HistoryProduct>
    /// F3 statistics of the model (`kind` single), the tuned lens's source.
    let activationStatistics: Lookup<URL>

    /// `~/Library/Application Support/DrewsChessMachine/Insight`.
    static var defaultRoot: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/DrewsChessMachine/Insight", isDirectory: true)
    }

    /// Scans `root` for every product of `subject`. Synchronous file work
    /// (the chosen products are read whole): call off the main actor.
    static func discover(root: URL, subject: Subject) -> AblationInsightProducts {
        let (folders, unlisted) = candidateFolders(root: root)
        return AblationInsightProducts(
            unlistedFolders: unlisted,
            root: root, subject: subject,
            conceptProbes: choose("concept probes (A3)", perPuzzle: false, folders, subject, identify: ConceptProbeProduct.identify),
            logitLens: choose("logit lens (A4)", perPuzzle: true, folders, subject, identify: LogitLensProduct.identify),
            saliency: choose("saliency (A6)", perPuzzle: true, folders, subject, identify: SaliencyProduct.identify),
            headAgreement: choose("head agreement (A7)", perPuzzle: true, folders, subject, identify: HeadAgreementProduct.identify),
            probeRecord: subject.trainerStep == nil
                ? .notAvailable("the model file's trainer step is unknown, and it names the probe record")
                : choose("probe record (F2)", perPuzzle: true, folders, subject, identify: ProbeRecordProduct.identify),
            history: choose("checkpoint history (A1)", perPuzzle: true, folders, subject, identify: HistoryProduct.identify),
            activationStatistics: choose("F3 statistics", perPuzzle: false, folders, subject, identify: identifyStatistics))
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
        let read: () throws -> Any

        init(build: Int, describesSubject: Bool, preference: Int = 0, read: @escaping () throws -> Any) {
            self.build = build
            self.describesSubject = describesSubject
            self.preference = preference
            self.read = read
        }
    }

    /// The newest-build folder of a kind that describes `subject`, read; or
    /// why there is none. A chosen folder that fails to read is reported, not
    /// replaced by an older one: the newest is the one the card claims to
    /// show.
    static func choose<Value: Sendable>(_ name: String, perPuzzle: Bool, _ folders: [URL], _ subject: Subject,
                                        identify: (URL, Subject) throws -> Candidate?) -> Lookup<Value> {
        var matches: [(folder: URL, candidate: Candidate)] = []
        var unreadable: [String] = []
        for folder in folders {
            do {
                guard let candidate = try identify(folder, subject), candidate.describesSubject else { continue }
                matches.append((folder, candidate))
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
            let skipped = unreadable.isEmpty ? "" : " (unreadable: \(unreadable.joined(separator: "; ")))"
            return .notAvailable("no \(name) of model \(subject.modelID) (file \(subject.modelFileSHA256.prefix(12))…)"
                + (perPuzzle ? " on set \(subject.setID)" : "") + " in the Insight folder" + skipped)
        }
        do {
            guard let value = try chosen.candidate.read() as? Value else {
                return .notAvailable("\(chosen.folder.path) read as another kind of product")
            }
            return .found(Located(folder: chosen.folder, build: chosen.candidate.build, value: value,
                                  notChosen: ordered.dropFirst().map(\.folder)))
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
            return folder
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
        guard FileManager.default.fileExists(atPath: manifestURL.path),
              try AblationInsightProducts.jsonObject(at: manifestURL)["kind"] as? String == "concept_probes" else { return nil }
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL))
        return AblationInsightProducts.Candidate(build: manifest.build,
                                                 describesSubject: manifest.model.fileSHA256 == subject.modelFileSHA256) {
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

        struct Lens: Decodable, Sendable {
            let name: String
            let kind: String
            let block: Int
        }

        let kind: String
        let build: Int
        let blocks: Int
        let model: InsightProductModel
        let set: SetRef
        let lenses: [Lens]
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
        return AblationInsightProducts.Candidate(build: identity.build, describesSubject: matches) {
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
        func record(_ name: String) throws -> AblationPassRecord {
            let record = try AblationPassRecord(decoding: Data(contentsOf: folder.appendingPathComponent("\(name).bin")))
            guard record.rank.count == summary.set.puzzles else {
                throw AblationInsightProducts.ProductError.unreadable(
                    "\(name).bin holds \(record.rank.count) rows; the summary's set has \(summary.set.puzzles)")
            }
            return record
        }
        var records: [String: AblationPassRecord] = [:]
        for lens in summary.lenses { records[lens.name] = try record(lens.name) }
        return LogitLensProduct(summary: summary, production: try record("production"), records: records)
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
/// puzzle the run chose (missed large-set puzzles with a margin), each with
/// the trained network's three maps by board square (`GameState.board`
/// order).
struct SaliencyProduct: Sendable {
    struct Manifest: Decodable, Sendable {
        let build: Int
        let git: String
        let modelFileSHA256: String
        let setFingerprintSHA256: String
        let puzzles: Int
        let trunkOnly: Bool

        enum CodingKeys: String, CodingKey {
            case build, git, puzzles
            case modelFileSHA256 = "model_file_sha256"
            case setFingerprintSHA256 = "set_fingerprint_sha256"
            case trunkOnly = "trunk_only"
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

    static func identify(folder: URL, subject: AblationInsightProducts.Subject) throws -> AblationInsightProducts.Candidate? {
        let manifestURL = folder.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path),
              try AblationInsightProducts.jsonObject(at: manifestURL)["occlusion"] != nil else { return nil }
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL))
        let matches = manifest.modelFileSHA256 == subject.modelFileSHA256 && manifest.setFingerprintSHA256 == subject.setFingerprintSHA256
        return AblationInsightProducts.Candidate(build: manifest.build, describesSubject: matches) {
            try read(manifest: manifest, linesURL: try AblationInsightProducts.requireFile("puzzles.jsonl", in: folder),
                     puzzles: subject.puzzles)
        }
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
        guard FileManager.default.fileExists(atPath: manifestURL.path),
              try AblationInsightProducts.jsonObject(at: manifestURL)["right_move"] != nil else { return nil }
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL))
        let matches = manifest.modelFileSHA256 == subject.modelFileSHA256 && manifest.setFingerprintSHA256 == subject.setFingerprintSHA256
        return AblationInsightProducts.Candidate(build: manifest.build, describesSubject: matches) {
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

    /// The history's row of `puzzle` (the set's index): refused (nil) when
    /// the row's puzzle ID differs from `puzzleID`.
    func puzzle(_ puzzle: Int, id puzzleID: String?) -> CheckpointHistoryData.Puzzle? {
        guard data.puzzles.indices.contains(puzzle), data.puzzles[puzzle].id == puzzleID else { return nil }
        return data.puzzles[puzzle]
    }

    /// The right move's rank at every checkpoint of `puzzle` (255 = 255 or
    /// worse), in step order.
    func ranks(puzzle: Int) -> [UInt8] {
        let stride = data.steps.count
        return Array(data.raster[(puzzle * stride)..<((puzzle + 1) * stride)])
    }
}
