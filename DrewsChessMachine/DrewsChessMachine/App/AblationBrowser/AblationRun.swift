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
        }
        struct Site: Decodable, Sendable {
            let id: String
            let units: Int
        }
        let modelID: String
        let modelPath: String
        let architecture: String
        let build: Int
        let set: PuzzleSet
        let sites: [Site]
        let methods: [String]

        enum CodingKeys: String, CodingKey {
            case modelID = "model_id"
            case modelPath = "model_path"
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
        func data(_ name: String) throws -> Data {
            let url = folder.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: url.path) else { throw LoadError.missing(name) }
            return try Data(contentsOf: url)
        }
        func lines<T: Decodable>(_ name: String, as type: T.Type) throws -> [T] {
            let decoder = JSONDecoder()
            var out: [T] = []
            for (number, line) in try data(name).split(separator: UInt8(ascii: "\n")).enumerated() where !line.isEmpty {
                do {
                    out.append(try decoder.decode(T.self, from: Data(line)))
                } catch {
                    throw LoadError.unreadable(file: name, line: number + 1, reason: error.localizedDescription)
                }
            }
            return out
        }
        let manifest = try JSONDecoder().decode(Manifest.self, from: data("manifest.json"))
        let passes = try lines("units.jsonl", as: Pass.self)
        var breakdowns: [String: PassBreakdown] = [:]
        var themes = Set<AblationTheme>()
        var contrastsRecorded = true
        for breakdown in try lines("breakdowns.jsonl", as: Breakdown.self) {
            breakdowns["\(breakdown.unit).\(breakdown.method)"] = PassBreakdown(cells: breakdown.cells,
                                                                                contrasts: breakdown.contrasts)
            if breakdown.contrasts == nil { contrastsRecorded = false }
            for cell in breakdown.cells { themes.insert(AblationTheme(kind: cell.kind, key: cell.key)) }
        }
        let categories = themes.filter { $0.kind == AblationSummary.Kind.category }.map(\.key).sorted()
        return AblationRun(folder: folder, manifest: manifest, passes: passes, breakdowns: breakdowns,
                           categories: categories, themes: themes.sorted(), contrastsRecorded: contrastsRecorded)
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
    /// (nil where the pass has no puzzles of that category).
    func categoryDeltas(of pass: Pass) -> [Double?] {
        let cells = breakdowns[pass.id]?.cells ?? []
        let byKey = Dictionary(uniqueKeysWithValues: cells.filter { $0.kind == "category" }.map { ($0.key, $0.deltaSolveRate) })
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
        passes.filter { $0.method == method }
            .map { AblationFilterPass(passID: $0.id, unit: $0.unit, site: $0.site, index: $0.index) }
    }
}
