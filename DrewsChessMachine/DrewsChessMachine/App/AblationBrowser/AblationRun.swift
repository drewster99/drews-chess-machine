import Foundation

/// One `--ablation-map` run folder as the Ablation Browser reads it: the
/// manifest's identity fields, every pass's summary (`units.jsonl`) and full
/// breakdown (`breakdowns.jsonl`). Read-only; every statistic is the CLI's own
/// (`AblationSummary`), never recomputed here.
struct AblationRun: Sendable {
    struct Manifest: Decodable, Sendable {
        struct PuzzleSet: Decodable, Sendable {
            let id: String
            let puzzles: Int
            /// The set's fingerprint; every map writes it (optional only so
            /// a hand-made manifest without one still opens).
            let fingerprintSHA256: String?

            enum CodingKeys: String, CodingKey {
                case id, puzzles
                case fingerprintSHA256 = "fingerprint_sha256"
            }
        }
        struct Site: Decodable, Sendable {
            let id: String
            let units: Int
        }
        let modelID: String
        let modelPath: String
        /// The model file's SHA-256 (schema-2 maps; nil in schema 1).
        let modelFileSHA256: String?
        let architecture: String
        let build: Int
        let set: PuzzleSet
        let sites: [Site]
        let methods: [String]

        enum CodingKeys: String, CodingKey {
            case modelID = "model_id"
            case modelPath = "model_path"
            case modelFileSHA256 = "model_file_sha256"
            case architecture, build, set, sites, methods
        }
    }

    /// One pass's `units.jsonl` line.
    struct Pass: Decodable, Sendable, Identifiable {
        let unit: String
        let site: String
        let index: Int?
        let members: [Int]?
        let method: String
        let puzzles: Int
        let intactSolved: Int
        let solved: Int
        let lost: Int
        let gained: Int
        let mcnemarP: Double
        let meanDeltaNLL: Double
        let meanDeltaNLLInterval: AblationSummary.Interval
        let deltaPElo: Double?
        let deltaPEloInterval: AblationSummary.Interval?
        let value: AblationSummary.Value
        /// The flagged cells only (the full table is in `breakdowns`).
        let cells: [AblationSummary.Cell]
        let specialists: [AblationSummary.Specialist]
        /// R6: the squares a spatial unit removes; absent for every other
        /// unit (and in every run made before spatial units).
        let spatial: AblationSpatialCut?

        var id: String { "\(unit).\(method)" }
        var deltaSolved: Int { solved - intactSolved }
        /// A group's units: `members` as `units.jsonl` writes them, the
        /// inclusive bounds `[first, last]` of the group's range
        /// (`AblationMapCLI`); nil for a single unit or a whole site, and for
        /// a pair that is no range (`hasMalformedMembers`).
        var memberUnits: ClosedRange<Int>? {
            guard let members, members.count == 2, members[0] >= 0, members[0] <= members[1] else { return nil }
            return members[0]...members[1]
        }
        /// Whether `members` is present but not a `[first, last]` range.
        var hasMalformedMembers: Bool { members != nil && memberUnits == nil }
        /// The change in solve rate over all of the pass's puzzles: the map's
        /// overall cost, the board heat's and the 3D view's one reading.
        var deltaSolveRate: Double { Double(deltaSolved) / Double(puzzles) }
    }

    /// One pass's `breakdowns.jsonl` line.
    struct Breakdown: Decodable, Sendable {
        let unit: String
        let method: String
        let cells: [AblationSummary.Cell]
        /// Every tested contrast; nil in summaries written before tag and
        /// rating contrasts (insight plan phase 2).
        let contrasts: [AblationSummary.Contrast]?
    }

    /// One pass's full breakdown.
    struct PassBreakdown: Sendable {
        let cells: [AblationSummary.Cell]
        /// nil: the run's summaries predate the contrasts (rebuild them
        /// with `--resume --ablation-summaries-only`).
        let contrasts: [AblationSummary.Contrast]?
    }

    let folder: URL
    let manifest: Manifest
    let passes: [Pass]
    /// Every cell and contrast of each pass, keyed by `Pass.id`.
    let breakdowns: [String: PassBreakdown]
    /// The category keys every breakdown shares, sorted.
    let categories: [String]
    /// Every theme any breakdown has a cell for (categories, tags, rating
    /// bands), sorted.
    let themes: [AblationTheme]
    /// Whether every breakdown records its contrasts (summaries written by
    /// a build with tag and rating contrasts).
    let contrastsRecorded: Bool

    enum LoadError: Error, LocalizedError {
        case missing(String)
        case unreadable(file: String, line: Int, reason: String)

        var errorDescription: String? {
            switch self {
            case .missing(let file):
                return "\(file) is missing: the folder is not a finished --ablation-map run (rebuild its summaries with --resume --ablation-summaries-only)"
            case .unreadable(let file, let line, let reason):
                return "\(file) line \(line) cannot be read: \(reason)"
            }
        }
    }

    /// Reads the folder. Synchronous file work: call off the main actor
    /// (`AblationBrowserModel.open` runs it on a GCD queue).
    static func load(folder: URL) throws -> AblationRun {
        let (manifest, passes) = try loadPasses(folder: folder)
        var breakdowns: [String: PassBreakdown] = [:]
        var themes = Set<AblationTheme>()
        var contrastsRecorded = true
        for breakdown in try lines("breakdowns.jsonl", in: folder, as: Breakdown.self) {
            breakdowns["\(breakdown.unit).\(breakdown.method)"] = PassBreakdown(cells: breakdown.cells,
                                                                                contrasts: breakdown.contrasts)
            if breakdown.contrasts == nil { contrastsRecorded = false }
            for cell in breakdown.cells { themes.insert(AblationTheme(kind: cell.kind, key: cell.key)) }
        }
        let categories = themes.filter { $0.kind == AblationSummary.Kind.category }.map(\.key).sorted()
        return AblationRun(folder: folder, manifest: manifest, passes: passes, breakdowns: breakdowns,
                           categories: categories, themes: themes.sorted(), contrastsRecorded: contrastsRecorded)
    }

    /// The manifest and every pass's summary only (`units.jsonl`), without
    /// the breakdowns (210 MB for map 4): what the multi-run loader needs of
    /// another map. The same decoders as `load`.
    static func loadPasses(folder: URL) throws -> (manifest: Manifest, passes: [Pass]) {
        let manifest = try JSONDecoder().decode(Manifest.self, from: data("manifest.json", in: folder))
        return (manifest, try lines("units.jsonl", in: folder, as: Pass.self))
    }

    private static func data(_ name: String, in folder: URL) throws -> Data {
        let url = folder.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path) else { throw LoadError.missing(name) }
        return try Data(contentsOf: url)
    }

    private static func lines<T: Decodable>(_ name: String, in folder: URL, as type: T.Type) throws -> [T] {
        let decoder = JSONDecoder()
        var out: [T] = []
        for (number, line) in try data(name, in: folder).split(separator: UInt8(ascii: "\n")).enumerated() where !line.isEmpty {
            do {
                out.append(try decoder.decode(T.self, from: Data(line)))
            } catch {
                throw LoadError.unreadable(file: name, line: number + 1, reason: error.localizedDescription)
            }
        }
        return out
    }

    /// The passes of one site and method, single units only: channels by
    /// unit index, or (an R6 spatial map, whose units have no index) its
    /// rank, file and square units in run order (`units.jsonl`'s).
    func unitPasses(site: String, method: String) -> [Pass] {
        let ofSite = passes.filter { $0.site == site && $0.method == method }
        let channels = ofSite.filter { $0.index != nil }
        guard channels.isEmpty else { return channels.sorted { ($0.index ?? 0) < ($1.index ?? 0) } }
        return ofSite.filter { $0.spatial != nil }
    }

    /// Each pass's change in solve rate per category, in `categories` order
    /// (nil where the pass has no puzzles of that category, or fewer than
    /// `AblationSummary.minimumCellPuzzles`: ST4, as every theme view).
    func categoryDeltas(of pass: Pass) -> [Double?] {
        let cells = breakdowns[pass.id]?.cells ?? []
        let byKey = Dictionary(uniqueKeysWithValues: cells.filter { $0.kind == "category" && !$0.small }.map { ($0.key, $0.deltaSolveRate) })
        return categories.map { byKey[$0] }
    }

    /// The stored cell of `theme` in `pass`'s breakdown, or nil when the
    /// pass has no puzzle of it.
    func cell(of pass: Pass, theme: AblationTheme) -> AblationSummary.Cell? {
        breakdowns[pass.id]?.cells.first { $0.kind == theme.kind && $0.key == theme.key }
    }

    /// Every pass of `method` (single units, groups and whole sites), the
    /// filter's units.
    func filterPasses(method: String) -> [AblationFilterPass] {
        Self.filterPasses(passes, method: method)
    }

    /// `passes`' filter units of `method` (any run's passes, the multi-run
    /// loader's included).
    static func filterPasses(_ passes: [Pass], method: String) -> [AblationFilterPass] {
        passes.filter { $0.method == method }
            .map { AblationFilterPass(passID: $0.id, unit: $0.unit, site: $0.site, index: $0.index) }
    }
}

/// The model a run mapped, identified from the file at the manifest's path:
/// the file must still be the run's (`StoredRun.requireSameModel`); its
/// whole-file SHA-256 names the run's insight products, and its header's
/// lineage record and trainer step place the run in its lineage.
struct AblationRunModel: Sendable, Equatable {
    let fileSHA256: String
    let modelID: String
    /// The lineage run every exact resume inherits (nil: the file predates
    /// lineage records).
    let lineageRunID: String?
    /// The trainer step the file's header reads (`ModelFileStepReading`).
    let trainerStep: Int?
    let path: String

    /// The run's model. Throws when the manifest names no model, the file is
    /// missing, or it is no longer the run's. Synchronous file work (the whole
    /// file is read and hashed).
    static func read(runFolder: URL) throws -> AblationRunModel {
        var files = ModelFiles()
        return try read(runFolder: runFolder, files: &files)
    }

    /// Model files identified once per path (`read(runFolder:files:)`): maps
    /// of one model each check against the same reading.
    struct ModelFiles {
        fileprivate var identified: [String: (identity: AblationRunFolder.ModelIdentity, description: ModelDescription)] = [:]
    }

    /// `read(runFolder:)`, reading (and hashing) each model file once across
    /// calls sharing `files`; each run's own check (`requireSameModel`) still
    /// runs against its manifest.
    static func read(runFolder: URL, files: inout ModelFiles) throws -> AblationRunModel {
        let run = try AblationRunFolder.readStoredRun(runFolder)
        guard let path = run.manifest["model_path"] as? String else { throw AblationRunFolder.FolderError.manifest("no model_path") }
        let url = URL(fileURLWithPath: path)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw AblationRunFolder.FolderError.mismatch("the run's model file \(path) is missing")
        }
        let model: (identity: AblationRunFolder.ModelIdentity, description: ModelDescription)
        if let known = files.identified[path] {
            model = known
        } else {
            let (_, identity) = try AblationRunFolder.loadModel(at: url)
            model = (identity, try ModelDescription.describe(fileAt: url))
            files.identified[path] = model
        }
        try run.requireSameModel(model.identity)
        return AblationRunModel(fileSHA256: model.identity.fileSHA256, modelID: model.identity.modelID,
                                lineageRunID: model.description.lineage.record?.run.lineageRunID,
                                trainerStep: model.description.stepReading.trainerStep, path: path)
    }
}

/// The other maps of a run's model lineage (`NETWORK_INSIGHT_PLAN.md` A11,
/// the multi-run loader): every run folder beside the run (same parent)
/// whose model file — still that run's — carries the same lineage run ID.
/// A unit's cost at other checkpoints and the puzzle card's breaking units
/// from other maps of the same model come from here.
///
/// Membership is decided by the model file's lineage record, never by a
/// folder or file name (a name's step can be a segment's own; a resumed
/// segment's files carry another writer's model ID). A sibling whose model
/// file is missing or changed is skipped and named in `notes`: its passes
/// cannot be placed in the lineage. Only each map's manifest and pass
/// summaries are read (`AblationRun.loadPasses`).
struct AblationRunLineage: Sendable {
    struct Member: Sendable {
        let folder: URL
        let model: AblationRunModel
        let setID: String
        let setFingerprintSHA256: String?
        let puzzles: Int
        let passes: [AblationRun.Pass]

        /// The pass of `unit` and `method`, or nil when the map has none.
        func pass(unit: String, method: String) -> AblationRun.Pass? {
            passes.first { $0.unit == unit && $0.method == method }
        }
    }

    /// The run's own model.
    let model: AblationRunModel
    /// The lineage's other maps, by trainer step, then folder.
    let members: [Member]
    /// Siblings that look like maps but could not be placed, and why.
    let notes: [String]

    /// Members at another trainer step than the run's: the unit card's cost
    /// history.
    var otherCheckpoints: [Member] {
        members.filter { $0.model.trainerStep != model.trainerStep }
    }

    /// Members of the run's own model file on the set `fingerprint`: their
    /// passes break and fix the same puzzles' rows.
    func sameModel(setFingerprintSHA256 fingerprint: String) -> [Member] {
        members.filter { $0.model.fileSHA256 == model.fileSHA256 && $0.setFingerprintSHA256 == fingerprint }
    }

    /// Reads every sibling of `runFolder`. A model file shared by several
    /// maps is read once; a sibling of another lineage is left after reading
    /// only its model's header. Synchronous file work: call off the main
    /// actor.
    static func load(runFolder: URL, model: AblationRunModel) -> AblationRunLineage {
        let parent = runFolder.deletingLastPathComponent()
        let ownPath = runFolder.standardizedFileURL.path
        let siblings: [URL]
        var notes: [String] = []
        do {
            siblings = try FileManager.default.contentsOfDirectory(at: parent, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
                .filter { $0.standardizedFileURL.path != ownPath }
                .filter { FileManager.default.fileExists(atPath: $0.appendingPathComponent("units.jsonl").path) }
                .sorted { $0.path < $1.path }
        } catch {
            return AblationRunLineage(model: model, members: [], notes: ["\(parent.path) cannot be listed: \(error.localizedDescription)"])
        }
        // Lineage by model path, from the header alone (cheap); the whole
        // file is hashed only for a model of this lineage.
        var lineageOfPath: [String: String?] = [:]
        var modelFiles = AblationRunModel.ModelFiles()
        var members: [Member] = []
        for folder in siblings {
            do {
                let stored = try AblationRunFolder.readStoredRun(folder)
                guard let path = stored.manifest["model_path"] as? String else { throw AblationRunFolder.FolderError.manifest("no model_path") }
                guard FileManager.default.fileExists(atPath: path) else {
                    throw AblationRunFolder.FolderError.mismatch("its model file \(path) is missing (lineage unknown)")
                }
                if lineageOfPath[path] == nil {
                    lineageOfPath[path] = try ModelDescription.describe(fileAt: URL(fileURLWithPath: path)).lineage.record?.run.lineageRunID
                }
                guard let lineage = lineageOfPath[path] ?? nil, lineage == model.lineageRunID else { continue }
                let memberModel = try AblationRunModel.read(runFolder: folder, files: &modelFiles)
                let (manifest, passes) = try AblationRun.loadPasses(folder: folder)
                members.append(Member(folder: folder, model: memberModel, setID: manifest.set.id,
                                      setFingerprintSHA256: manifest.set.fingerprintSHA256, puzzles: manifest.set.puzzles,
                                      passes: passes))
            } catch {
                notes.append("\(folder.lastPathComponent): \(error.localizedDescription)")
            }
        }
        members.sort { ($0.model.trainerStep ?? -1, $0.folder.path) < ($1.model.trainerStep ?? -1, $1.folder.path) }
        return AblationRunLineage(model: model, members: members, notes: notes)
    }
}
