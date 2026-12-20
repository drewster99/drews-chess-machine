import CryptoKit
import Foundation
import os

/// `--ablation-map <model file> --ablation-out <new folder>`: remove pieces of
/// a network one at a time inside the graph and run a puzzle set with each
/// removed (`documentation/plans-active/NETWORK_ABLATION_MAP_PLAN.md`).
///
/// Sites (`AblationSiteID`): input planes (zero only), stem, per block the
/// pre-activation (pre-activation blocks), mid, branch (whole and per
/// channel), skip projection (width changes) and state, tower, policy
/// intermediate, value conv and value fc1; zero and mean ablation, means reduced in the graph
/// over a corpus reference sample; the CPU probe scorer
/// (`buildProbeResult`, the one `--probe-model` uses) scores every pass; per-
/// puzzle records and a summary line per pass; resume.
///
/// ```
/// DrewsChessMachine --ablation-map <model file> --ablation-out <folder>
///     [--ablation-units <u1,u2,…>] [--ablation-list-units]
///     [--ablation-method zero|mean|both]
///     [--ablation-set large|wide|200 | --probe-set-file <set.json>]
///     [--ablation-reference-corpus <id or folder>] [--ablation-reference-positions <n>]
///     [--resume] [--ablation-summaries-only] [--ablation-chunk-positions <n>]
///     [--ablation-cut-cost-map <channel map> --ablation-cut-cost-method zero|mean]
/// ```
///
/// Units (`--ablation-units`, comma-separated): the selection grammar of
/// `selectUnits` (exact names, whole sites, `site.*`, ranges, level keywords,
/// `-` removals), and R6's spatial units (`AblationSpatialUnits`: a rank,
/// file or square of a site; `spatial`, exact names, `*` patterns). A run
/// maps channel units or spatial units: its manifest's `intervention` names
/// the kind of network every site ran on (`channel_select` /
/// `spatial_select`), and a resume must be of the same kind and chunk
/// (`--ablation-chunk-positions`, the pilot ladder's).
///
/// Output folder (new; `--resume` reopens one; `AblationRunFolder`):
/// - `manifest.json` (schema 2): model path, file SHA-256 and content hash,
///   architecture, build, OS, set (id, fingerprint, count, breakdown
///   fingerprint), the selection (units and their sites; a resume that widens
///   it records the union), methods, the reference sample's identity with its
///   positions' digest.
/// - `passes/intact.<site>.json` then `passes/intact.<site>.bin`: each
///   site's agreement with production inference and its intact record.
/// - `passes/means.<site>.json` (mean ablation): the site's per-unit fill,
///   tied to the sample and model, with the values' digest.
/// - `exemplars/<unit>.<method>.json` then `passes/<unit>.<method>.bin`: a
///   pass's exemplars and its per-puzzle record (`AblationPassRecord`).
/// - `units.jsonl` / `breakdowns.jsonl`: one summary and one full breakdown
///   table per pass (every cell and every tested category, rating-band and
///   tag contrast), rebuilt from the records (`AblationSummary`).
///
/// A resume refuses another model file, set, build, methods or reference
/// sample, a narrower selection, and an intact pass that differs from the
/// stored one. `--resume --ablation-summaries-only` rebuilds the summaries of
/// the run's recorded selection from its records with any build (schema-1
/// runs included: maps made before resume validation).
///
/// Exit status: 0 done; 150 usage; 151 model unusable; 152 output folder
/// unusable (exists without `--resume`, locked, or a resume that does not
/// match); 153 puzzle set unusable; 154 reference sample unusable; 155 a pass
/// failed; 156 the intact pass disagrees with production inference (or, on a
/// resume, with the stored intact pass).
enum AblationMapCLI {
    static let flag = "--ablation-map"
    static let outFlag = "--ablation-out"
    static let unitsFlag = "--ablation-units"
    static let listUnitsFlag = "--ablation-list-units"
    static let methodFlag = "--ablation-method"
    static let setFlag = "--ablation-set"
    static let referenceCorpusFlag = "--ablation-reference-corpus"
    static let referencePositionsFlag = "--ablation-reference-positions"
    static let resumeFlag = "--resume"
    static let summariesOnlyFlag = "--ablation-summaries-only"
    static let allowIntactDifferenceFlag = "--ablation-allow-intact-difference"
    static let recordTopMovesFlag = "--ablation-record-top-moves"
    static let statsFlag = "--ablation-stats"
    static let defaultReferencePositions = 16_384
    /// Positions per forward pass (the probe's chunk size).
    static let chunkPositions = ProbeModelCLI.forwardChunkPositions
    /// Positions per pass of the mean collector.
    static let referenceChunkPositions = 2_048
    /// The large set's file (`NETWORK_ABLATION_MAP_PLAN.md`, "The CLI").
    static var largeSetURL: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/DrewsChessMachine/OpsScripts/lichess_probes_large.json")
    }

    private enum ExitCode: Int32 {
        case usage = 150
        case modelUnusable = 151
        case outputUnusable = 152
        case setUnusable = 153
        case referenceUnusable = 154
        case passFailed = 155
        case intactDisagrees = 156
    }

    enum Method: String, CaseIterable, Sendable {
        case zero
        case mean
    }

    enum PuzzleSet: Equatable {
        case large
        case wide
        case set200
        case file(String)
    }

    struct Options: Equatable {
        var modelPath = ""
        var outPath: String?
        var units: [String] = []
        var listUnits = false
        var methods: [Method] = [.zero]
        var set: PuzzleSet = .large
        var referenceCorpus: String?
        var referencePositions = AblationMapCLI.defaultReferencePositions
        var resume = false
        /// Rebuild `units.jsonl` / `breakdowns.jsonl` from a run's records
        /// with this build's statistics: no pass runs, so any build may do it
        /// (a resume that runs passes must be the run's own build).
        var summariesOnly = false
        /// Run although the intact pass differs from production inference on
        /// more than one puzzle in a thousand (a mask that splits fused bf16
        /// work); warned and recorded in the manifest.
        var allowIntactDifference = false
        /// Every pass record carries each puzzle's top moves (F2's top-moves
        /// block, 31 B a row); recorded in the manifest, and a resume must
        /// ask for the same.
        var recordTopMoves = false
        /// R7: each mapped site's statistics per unit over the reference
        /// sample (`stats/<site>.json`), whatever the methods; needs
        /// `--ablation-reference-corpus`.
        var stats = false
        /// Positions per submission (`--ablation-chunk-positions`, 1-8,192):
        /// the pilot ladder's rungs. Production inference runs at the same
        /// chunk, so every intact check compares like with like; recorded in
        /// the manifest, and a resume must use the run's.
        var chunk = AblationMapCLI.chunkPositions
        /// `<site>.channelcuts<k>` items' cost source: a channel map of the
        /// same model and set (`AblationChannelCutSelection`), and the
        /// method its passes are costed by. Both given exactly when such an
        /// item is.
        var cutCostMap: String?
        var cutCostMethod: Method?
    }

    /// Whether the run reads the reference sample: for mean ablation's means
    /// and for R7's statistics (a zero-only run with statistics reads it too).
    static func needsReferenceSample(_ options: Options) -> Bool {
        options.methods.contains(.mean) || options.stats
    }

    struct UsageError: Error, LocalizedError, Equatable {
        let message: String
        var errorDescription: String? { message }
    }

    static func parseOptions(_ rawArgs: [String]) throws -> Options {
        var options = Options()
        var seen = Set<String>()
        var setGiven = false
        var index = 0
        let valueFlags: Set<String> = [flag, outFlag, unitsFlag, methodFlag, setFlag, ProbeModelCLI.setFileFlag,
                                       referenceCorpusFlag, referencePositionsFlag, AblationInterventionRun.chunkFlag,
                                       AblationChannelCutSelection.costMapFlag, AblationChannelCutSelection.costMethodFlag]
        while index < rawArgs.count {
            let token = rawArgs[index]
            if token == listUnitsFlag || token == resumeFlag || token == summariesOnlyFlag || token == allowIntactDifferenceFlag
                || token == recordTopMovesFlag || token == statsFlag {
                guard seen.insert(token).inserted else { throw UsageError(message: "\(token) given more than once") }
                switch token {
                case listUnitsFlag: options.listUnits = true
                case resumeFlag: options.resume = true
                case allowIntactDifferenceFlag: options.allowIntactDifference = true
                case recordTopMovesFlag: options.recordTopMoves = true
                case statsFlag: options.stats = true
                default: options.summariesOnly = true
                }
                index += 1
                continue
            }
            guard valueFlags.contains(token) else {
                throw UsageError(message: "\(flag) does not accept '\(token)'")
            }
            guard seen.insert(token).inserted else { throw UsageError(message: "\(token) given more than once") }
            guard index + 1 < rawArgs.count, !rawArgs[index + 1].hasPrefix("--") else {
                throw UsageError(message: "\(token) requires a value")
            }
            let value = rawArgs[index + 1]
            switch token {
            case flag: options.modelPath = value
            case outFlag: options.outPath = value
            case unitsFlag:
                options.units = value.split(separator: ",", omittingEmptySubsequences: false)
                    .map { $0.trimmingCharacters(in: .whitespaces) }
                guard !options.units.contains(where: \.isEmpty) else {
                    throw UsageError(message: "\(unitsFlag) holds an empty item")
                }
            case methodFlag:
                switch value {
                case "zero": options.methods = [.zero]
                case "mean": options.methods = [.mean]
                case "both": options.methods = [.zero, .mean]
                default: throw UsageError(message: "\(methodFlag) is zero, mean or both, got '\(value)'")
                }
            case setFlag, ProbeModelCLI.setFileFlag:
                guard !setGiven else { throw UsageError(message: "\(setFlag) and \(ProbeModelCLI.setFileFlag) are exclusive") }
                setGiven = true
                if token == ProbeModelCLI.setFileFlag {
                    options.set = .file(value)
                } else {
                    switch value {
                    case "large": options.set = .large
                    case "wide": options.set = .wide
                    case "200": options.set = .set200
                    default: throw UsageError(message: "\(setFlag) is large, wide or 200, got '\(value)'")
                    }
                }
            case referenceCorpusFlag: options.referenceCorpus = value
            case referencePositionsFlag:
                guard let n = Int(value), n > 0 else {
                    throw UsageError(message: "\(referencePositionsFlag) requires a positive whole number, got '\(value)'")
                }
                options.referencePositions = n
            case AblationInterventionRun.chunkFlag:
                guard let n = Int(value), (1...chunkPositions).contains(n) else {
                    throw UsageError(message: "\(AblationInterventionRun.chunkFlag) requires a whole number 1-\(chunkPositions), "
                        + "got '\(value)'")
                }
                options.chunk = n
            case AblationChannelCutSelection.costMapFlag: options.cutCostMap = value
            case AblationChannelCutSelection.costMethodFlag:
                guard let method = Method(rawValue: value) else {
                    throw UsageError(message: "\(AblationChannelCutSelection.costMethodFlag) is zero or mean, got '\(value)'")
                }
                options.cutCostMethod = method
            default:
                break
            }
            index += 2
        }
        guard !options.modelPath.isEmpty else { throw UsageError(message: "\(flag) requires a model file") }
        if !options.listUnits {
            guard options.outPath != nil else { throw UsageError(message: "\(flag) requires \(outFlag) <folder>") }
            if options.summariesOnly {
                guard options.resume else {
                    throw UsageError(message: "\(summariesOnlyFlag) requires \(resumeFlag) (it reads an existing run)")
                }
                // A rebuild summarizes the run's own selection and methods
                // with the records it holds: nothing here may change them.
                for refused in [unitsFlag, methodFlag, referenceCorpusFlag, referencePositionsFlag, allowIntactDifferenceFlag,
                                recordTopMovesFlag, statsFlag, AblationInterventionRun.chunkFlag,
                                AblationChannelCutSelection.costMapFlag, AblationChannelCutSelection.costMethodFlag]
                where seen.contains(refused) {
                    throw UsageError(message: "\(summariesOnlyFlag) rebuilds the run's recorded selection and methods; "
                        + "it takes no \(refused)")
                }
                return options
            }
            guard !options.units.isEmpty else { throw UsageError(message: "\(flag) requires \(unitsFlag)") }
            // The cost source is given exactly when an item chooses channels
            // by cost: a source no item reads, or half of one, is a mistake.
            let costed = !AblationChannelCutSelection.costedSites(options.units).isEmpty
            let sourceFlags = [options.cutCostMap != nil, options.cutCostMethod != nil]
            if costed, sourceFlags.contains(false) {
                throw UsageError(message: "a <site>.\(AblationSpatialUnits.channelCutsKeyword)<k> item needs "
                    + "\(AblationChannelCutSelection.costMapFlag) <channel map> and \(AblationChannelCutSelection.costMethodFlag) zero|mean")
            }
            if !costed, sourceFlags.contains(true) {
                throw UsageError(message: "\(AblationChannelCutSelection.costMapFlag) / \(AblationChannelCutSelection.costMethodFlag) "
                    + "apply only with a <site>.\(AblationSpatialUnits.channelCutsKeyword)<k> item")
            }
            if options.methods.contains(.mean), options.referenceCorpus == nil {
                throw UsageError(message: "mean ablation requires \(referenceCorpusFlag) (the reference sample's corpus)")
            }
            if options.stats, options.referenceCorpus == nil {
                throw UsageError(message: "\(statsFlag) requires \(referenceCorpusFlag) (the statistics are taken over the "
                    + "reference sample)")
            }
        }
        return options
    }

    /// Never returns when `--ablation-map` is on the command line.
    @MainActor
    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }
        let options: Options
        do {
            options = try parseOptions(rawArgs)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage, loggerStarted: false)
        }
        runAndExit(options)
    }

    private static func fail(_ message: String, code: ExitCode, loggerStarted: Bool = true) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        if loggerStarted { SessionLogger.shared.shutdown() }
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.log("[ABLATION] \(message)")
    }

    private static func url(_ path: String) -> URL { URL(fileURLWithPath: (path as NSString).expandingTildeInPath) }

    // MARK: - Units

    /// One ablation: a site's whole tensor, one unit of it, or a named group
    /// of its units (an Engram head or feature set).
    struct Unit: Equatable, Sendable {
        let name: String
        let site: AblationSiteID
        /// The one unit removed; nil for a whole site or a group.
        let index: Int?
        /// The units a group removes; nil for a whole site or one unit.
        let members: Range<Int>?
        /// Why mean ablation does not apply to this unit, or nil when it
        /// does (`AblationSiteID.meanRefusal`, and a whole site's
        /// `AblationSite.wholeSiteMeanRefusal`).
        let meanRefusal: String?
        /// R6: the squares a spatial unit removes (`AblationSpatialUnits`);
        /// nil for a channel unit, a group or a whole site.
        let spatial: AblationSpatialCut?

        init(name: String, site: AblationSiteID, index: Int?, members: Range<Int>?, meanRefusal: String?) {
            self.name = name
            self.site = site
            self.index = index
            self.members = members
            self.meanRefusal = meanRefusal
            spatial = nil
        }

        /// A spatial unit (R6): its squares of every channel, or of one.
        init(spatial: AblationSpatialCut, site: AblationSiteID, name: String, meanRefusal: String?) {
            self.name = name
            self.site = site
            index = nil
            members = nil
            self.meanRefusal = meanRefusal
            self.spatial = spatial
        }

        /// Whether the unit is a spatial cut (taken on a spatial-select network).
        var isSpatial: Bool { spatial != nil }

        /// The methods of `requested` this unit runs (zero always; mean
        /// unless refused).
        func methods(_ requested: [Method]) -> [Method] {
            requested.filter { !Self.mayBeRefused($0) || meanRefusal == nil }
        }

        /// Whether some unit may refuse `method` (mean); zero ablation is
        /// run on every unit.
        static func mayBeRefused(_ method: Method) -> Bool { method != .zero }

        /// The keep feed: 1 everywhere but the removed units.
        func keep(unitCount: Int) -> [Float] {
            var keep = [Float](repeating: 1, count: unitCount)
            if let index {
                keep[index] = 0
            } else if let members {
                for i in members { keep[i] = 0 }
            } else {
                keep = [Float](repeating: 0, count: unitCount)
            }
            return keep
        }
    }

    /// Every unit the network's sites offer, in run order: per site, the
    /// whole site (block branches only) then each unit.
    static func allUnits(of sites: [AblationSite]) -> [Unit] {
        var units: [Unit] = []
        for site in sites.sorted(by: { $0.id < $1.id }) {
            let siteRefusal = site.id.meanRefusal
            switch site.id {
            case .blockBranch, .engramContribution, .engramGate, .blockSE, .featureSkip:
                units.append(Unit(name: site.id.description, site: site.id, index: nil, members: nil,
                                  meanRefusal: siteRefusal ?? site.wholeSiteMeanRefusal))
            default:
                break
            }
            for group in site.unitGroups {
                units.append(Unit(name: "\(site.id).\(group.name)", site: site.id, index: nil, members: group.members,
                                  meanRefusal: siteRefusal))
            }
            switch site.id {
            case .engramGate, .blockSE: continue
            default: break
            }
            for i in 0..<site.unitCount {
                units.append(Unit(name: site.unitName(i), site: site.id, index: i, members: nil, meanRefusal: siteRefusal))
            }
        }
        return units
    }

    /// Every unit a map can name: the channel units (`allUnits(of:)`) and
    /// the spatial units (`AblationSpatialUnits.units(of:)`). What a stored
    /// run's unit names resolve against.
    static func everyUnit(of sites: [AblationSite]) -> [Unit] {
        allUnits(of: sites) + AblationSpatialUnits.units(of: sites)
    }

    /// The units `items` name, in run order (the selection grammar,
    /// `NETWORK_ABLATION_MAP_PLAN.md` "The CLI"):
    /// - an exact unit name (`block3.branch.ch017`) or whole site (`block3.branch`);
    /// - a site's every unit (`block3.mid.*`);
    /// - a range inside one site (`block3.branch.ch000-031`, both ends inclusive);
    /// - a level keyword: `inputs`, `stem`, `blocks` (every block site's units
    ///   and whole branches), `channels` (every channel unit), `heads` (tower,
    ///   policy and value sites), `engram` (every Engram branch's sites:
    ///   whole branch, gate, heads, feature sets, coordinates);
    /// - `-` before any of these removes it;
    /// - R6's spatial units (`AblationSpatialUnits`): `spatial` (every rank,
    ///   file and square unit), an exact name (`block2.state.rank1`), or a
    ///   pattern with `*` inside a component (`block2.state.sq*`,
    ///   `block2.state.ch*.rank*`), or a site's every channel cut
    ///   (`block2.state.channelcuts`; `channelcuts<k>` is expanded before this
    ///   runs, `AblationChannelCutSelection`). Only these items name spatial
    ///   units.
    /// Items apply left to right, from the empty set, or, when the first
    /// item is a removal, from every unit of its kind (every channel unit, or
    /// every spatial unit without a channel); duplicates collapse. An empty
    /// result, an item naming nothing, a range outside its site and a
    /// selection mixing channel and spatial units (a map takes one kind of
    /// network, `AblationIntervention`) are refused.
    static func selectUnits(_ items: [String], from all: [Unit]) throws -> [Unit] {
        guard let first = items.first else { throw UsageError(message: "\(unitsFlag) names no unit") }
        var chosen: Set<String> = []
        if first.hasPrefix("-") {
            let spatial = namesSpatialUnits(String(first.dropFirst()), in: all)
            let start = spatial ? AblationSpatialUnits.units(named: AblationSpatialUnits.keyword, in: all.filter(\.isSpatial))
                : all.filter { !$0.isSpatial }
            chosen = Set(start.map(\.name))
        }
        for rawItem in items {
            let removing = rawItem.hasPrefix("-")
            let item = removing ? String(rawItem.dropFirst()) : rawItem
            let matches = try unitsNamed(by: item, in: all)
            if removing { chosen.subtract(matches.map(\.name)) } else { chosen.formUnion(matches.map(\.name)) }
        }
        let selected = all.filter { chosen.contains($0.name) }
        guard !selected.isEmpty else { throw UsageError(message: "\(unitsFlag) selects no unit") }
        if let spatial = selected.first(where: \.isSpatial), let channel = selected.first(where: { !$0.isSpatial }) {
            throw UsageError(message: "\(unitsFlag) mixes spatial units (\(spatial.name)) and channel units (\(channel.name)): "
                + "a map takes one kind of network; map them in two runs")
        }
        return selected
    }

    /// Whether `item` (without its `-`) names spatial units: an item of the
    /// spatial grammar (`AblationSpatialUnits.isSpatialItem`) that is not
    /// the exact name of a channel unit, group or whole site (an Engram
    /// branch may be named `rank1`: `engram.rank1` stays that branch).
    static func namesSpatialUnits(_ item: String, in every: [Unit]) -> Bool {
        AblationSpatialUnits.isSpatialItem(item) && !every.contains { !$0.isSpatial && $0.name == item }
    }

    /// The units one selection item (without its `-`) names.
    static func unitsNamed(by item: String, in every: [Unit]) throws -> [Unit] {
        if namesSpatialUnits(item, in: every) {
            let spatial = every.filter(\.isSpatial)
            let matches = AblationSpatialUnits.units(named: item, in: spatial)
            guard !matches.isEmpty else {
                let site = item.split(separator: ".").dropLast().joined(separator: ".")
                let near = spatial.map(\.name).filter { $0.hasPrefix(site) }.prefix(5)
                throw UsageError(message: "\(unitsFlag): '\(item)' names no spatial unit"
                    + (near.isEmpty ? " (no site of this model takes spatial units there)" : " (near: \(near.joined(separator: ", ")))"))
            }
            return matches
        }
        // Every other item names channel units, groups and whole sites only.
        let all = every.filter { !$0.isSpatial }
        func isHead(_ site: AblationSiteID) -> Bool {
            switch site {
            case .tower, .policyIntermediate, .valueConv, .valueFC1: return true
            default: return false
            }
        }
        func isBlock(_ site: AblationSiteID) -> Bool {
            switch site {
            case .blockPreactivation, .blockMid, .blockBranch, .blockSkipProjection, .blockState, .blockSE, .blockSEFC1:
                return true
            default: return false
            }
        }
        let matches: [Unit]
        switch item {
        case "inputs": matches = all.filter { $0.site == .inputPlanes }
        case "stem": matches = all.filter { $0.site == .stem }
        case "blocks": matches = all.filter { isBlock($0.site) }
        case "channels": matches = all.filter { $0.index != nil && $0.site.unitPrefix == "ch" }
        case "heads": matches = all.filter { isHead($0.site) }
        case "engram":
            matches = all.filter { unit in
                switch unit.site {
                case .engramContribution, .engramRows, .engramGate: return true
                default: return false
                }
            }
        default:
            if item.hasSuffix(".*") {
                let site = String(item.dropLast(2))
                matches = all.filter { $0.site.description == site && $0.index != nil }
            } else if let dash = item.lastIndex(of: "-"), item.firstIndex(of: "-") == dash,
                      let range = try rangeMatches(item: item, dash: dash, in: all) {
                matches = range
            } else {
                matches = all.filter { $0.name == item }
            }
        }
        guard !matches.isEmpty else {
            let near = all.map(\.name).filter { $0.hasPrefix(String(item.prefix(6))) }.prefix(5)
            throw UsageError(message: "\(unitsFlag): '\(item)' names no unit"
                + (near.isEmpty ? "" : " (near: \(near.joined(separator: ", ")))"))
        }
        return matches
    }

    /// `site.<prefix><low>-<high>` as the units of `site` from low to high,
    /// or nil when `item` is not of that form.
    private static func rangeMatches(item: String, dash: String.Index, in all: [Unit]) throws -> [Unit]? {
        let left = item[..<dash]
        let right = item[item.index(after: dash)...]
        guard let dot = left.lastIndex(of: ".") else { return nil }
        let site = String(left[..<dot])
        let lowText = left[left.index(after: dot)...]
        let siteUnits = all.filter { $0.site.description == site && $0.index != nil }
        guard let prefix = siteUnits.first?.site.unitPrefix, lowText.hasPrefix(prefix),
              let low = Int(lowText.dropFirst(prefix.count)), let high = Int(right) else { return nil }
        guard low <= high, low >= 0, high < siteUnits.count else {
            throw UsageError(message: "\(unitsFlag): '\(item)' is outside \(site) (units 0-\(siteUnits.count - 1))")
        }
        return siteUnits.filter { unit in
            guard let index = unit.index else { return false }
            return index >= low && index <= high
        }
    }

    // MARK: - Run

    @MainActor
    private static func runAndExit(_ options: Options) -> Never {
        SessionLogger.shared.start()
        let modelURL = url(options.modelPath)
        let file: ModelCheckpointFile
        let catalog: ChessNetwork
        let model: AblationRunFolder.ModelIdentity
        do {
            // The whole file's hash names the model a run maps (a resume
            // refuses another file, header changes included).
            // One read: the bytes hashed are the bytes decoded.
            (file, model) = try AblationRunFolder.loadModel(at: modelURL)
            guard file.architecture.valueHeadStyle == .wdlSoftmax else {
                fail("error: the ablation map reads W/D/L value heads only", code: .modelUnusable)
            }
            // Every site, to list and select units; never run, so no weights.
            catalog = try ChessNetwork(arch: file.architecture, bnMode: .inference,
                                       initialization: .overwrittenByLoad, ablationSites: true)
        } catch {
            fail("error: \(modelURL.path): \(error.localizedDescription)", code: .modelUnusable)
        }
        let all = everyUnit(of: catalog.ablationSites)
        if options.listUnits {
            for site in catalog.ablationSites {
                print("\(site.id)\t\(site.unitCount) units\t\(site.layout == .channels ? "channels" : "hidden units")")
            }
            let spatial = all.filter(\.isSpatial)
            print("\(all.count - spatial.count) units in all")
            print("\(spatial.count) spatial units (R6: rank / file / square cuts, \(spatial.filter { $0.spatial?.channel == nil }.count) "
                + "of every channel; one kind per run)")
            printDownstreamInputPaths(file.architecture)
            SessionLogger.shared.shutdown()
            Darwin.exit(0)
        }

        // The puzzle set.
        let battery: ProbeModelCLI.ProbeBattery
        do {
            battery = try openBattery(for: options.set)
        } catch {
            fail("error: puzzle set: \(error.localizedDescription)", code: .setUnusable)
        }
        let probes = battery.testSet.probes
        let puzzles = summaryPuzzles(probes, metadata: battery.puzzleMetadata)
        let setIdentity = AblationRunFolder.SetIdentity(
            id: battery.label, fingerprintSHA256: battery.testSet.fingerprintSHA256, puzzles: probes.count,
            breakdownFingerprintSHA256: AblationRunFolder.breakdownFingerprint(puzzles))
        let setObject: [String: Any] = setIdentity.jsonObject.merging(sourceOfSet(battery).manifestFields) { identity, _ in identity }
        let classes = file.architecture.valueHeadClasses

        // The output folder, locked for this process.
        let outURL = url(options.outPath ?? "")
        let passesURL = outURL.appendingPathComponent("passes")
        let exemplarsURL = outURL.appendingPathComponent("exemplars")
        let manifestURL = outURL.appendingPathComponent("manifest.json")
        let lockHandle: FileHandle
        do {
            if options.resume {
                switch try FileSafety.openExistingRegularFileWithExclusiveLock(at: outURL.appendingPathComponent(".lock")) {
                case .locked(let handle, _): lockHandle = handle
                case .heldByAnotherOpenFile: fail("error: \(outURL.path) is in use by another run", code: .outputUnusable)
                case .gone: fail("error: \(resumeFlag): \(outURL.path) holds no ablation run", code: .outputUnusable)
                }
            } else {
                _ = try FileSafety.createNewDirectory(at: outURL)
                _ = try FileSafety.createNewDirectory(at: passesURL)
                _ = try FileSafety.createNewDirectory(at: exemplarsURL)
                lockHandle = try FileSafety.createNewFileHoldingExclusiveLock(at: outURL.appendingPathComponent(".lock")).handle
            }
        } catch {
            fail("error: \(outFlag) \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }

        // A resumed run's manifest: its model and set must be this one's.
        var stored: AblationRunFolder.StoredRun?
        if options.resume {
            do {
                guard let object = try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any] else {
                    fail("error: \(manifestURL.path) is not a manifest", code: .outputUnusable)
                }
                let run = try AblationRunFolder.StoredRun(manifest: object)
                try run.requireSameModel(model)
                for note in try run.requireSameSet(setIdentity) { say("note: \(note)") }
                stored = run
            } catch {
                fail("error: \(resumeFlag) \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
            }
        }

        if options.summariesOnly, let stored {
            rebuildSummariesAndExit(run: stored, all: all, probes: probes, puzzles: puzzles,
                                    outURL: outURL, passesURL: passesURL, classes: classes, lockHandle: lockHandle)
        }

        // The selection: this invocation's, widened to the run's on a resume
        // (a narrower one is refused).
        // `<site>.channelcuts<k>` items choose channels by a channel map's
        // costs (`AblationChannelCutSelection`); the grammar sees the chosen
        // channels' plain cut patterns.
        var costSource: AblationChannelCutSelection.CostSource?
        if let costMap = options.cutCostMap, let costMethod = options.cutCostMethod {
            do {
                let read = try AblationChannelCutSelection.readCosts(
                    folder: url(costMap), method: costMethod, sites: AblationChannelCutSelection.costedSites(options.units),
                    model: model, set: setIdentity, all: all, classes: classes)
                for note in read.notes { say("note: \(AblationChannelCutSelection.costMapFlag): \(note)") }
                costSource = read.source
            } catch {
                fail("error: \(AblationChannelCutSelection.costMapFlag) \(costMap): \(error.localizedDescription)", code: .usage)
            }
        }
        let cutChoices: [AblationChannelCutSelection.Choice]
        let requested: [Unit]
        do {
            let expansion = try AblationChannelCutSelection.expand(options.units, source: costSource)
            cutChoices = expansion.choices
            requested = try selectUnits(expansion.items, from: all)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        for choice in cutChoices {
            say("\(choice.item): \(choice.chosen.count) costliest channels by \(choice.method.rawValue) in \(choice.sourceFolder): "
                + choice.chosen.map { "\($0.unit) (\($0.netSolveChange))" }.joined(separator: ", "))
        }
        var units = requested
        var widened = false
        if let stored {
            do {
                if !stored.methods.elementsEqual(options.methods) {
                    throw AblationRunFolder.FolderError.mismatch(
                        "the run's methods (\(stored.methods.map(\.rawValue).joined(separator: "+"))) differ from this one's "
                        + "(\(options.methods.map(\.rawValue).joined(separator: "+")))")
                }
                try stored.requireResumableBuild(BuildInfo.buildNumber)
                // A run's records are all one shape: a resume asks for the top
                // moves exactly when the run recorded them (a run made before
                // the flag existed recorded none).
                let storedTopMoves: Bool
                switch stored.manifest["record_top_moves"] {
                case nil: storedTopMoves = false
                case let recorded as Bool: storedTopMoves = recorded
                case let other?: throw AblationRunFolder.FolderError.mismatch("record_top_moves is \(other), not a Bool")
                }
                if storedTopMoves != options.recordTopMoves {
                    throw AblationRunFolder.FolderError.mismatch(
                        "the run \(storedTopMoves ? "records" : "does not record") top moves; "
                        + "\(recordTopMovesFlag) must \(storedTopMoves ? "" : "not ")be given")
                }
                // Statistics are part of the run: a resume asks for them
                // exactly when the run did (absent: a run made before them).
                let storedStats: Bool
                switch stored.manifest["stats"] {
                case nil: storedStats = false
                case let recorded as Bool: storedStats = recorded
                case let other?: throw AblationRunFolder.FolderError.mismatch("stats is \(other), not a Bool")
                }
                if storedStats != options.stats {
                    throw AblationRunFolder.FolderError.mismatch(
                        "the run \(storedStats ? "takes" : "does not take") statistics; "
                        + "\(statsFlag) must \(storedStats ? "" : "not ")be given")
                }
                (units, widened) = try stored.resumedSelection(requested: requested, all: all)
            } catch {
                fail("error: \(resumeFlag) \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
            }
        }
        // One kind of network per run: spatial units take a keep per unit
        // and square (R6), every other unit the channel select.
        let intervention: AblationIntervention = units.contains(where: \.isSpatial) ? .spatialSelect : .channelSelect
        if let stored {
            do {
                try requireSameNetworks(stored, intervention: intervention, chunk: options.chunk)
            } catch {
                fail("error: \(resumeFlag) \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
            }
        }
        if options.methods.contains(.mean), let refused = units.first(where: { $0.meanRefusal != nil }),
           let reason = refused.meanRefusal {
            say("note: some units are zero ablation only (e.g. \(refused.name): \(reason))")
        }
        // The sites the units use, in run order: each gets its own network,
        // intact pass and check (`AblationSiteRecorder.only`).
        var sites: [AblationSiteID] = []
        for unit in units where !sites.contains(unit.site) { sites.append(unit.site) }
        say("model \(file.modelID) (\(modelURL.lastPathComponent)), set \(battery.label) (\(probes.count) puzzles), "
            + "\(units.count) units in \(sites.count) sites × \(options.methods.map(\.rawValue).joined(separator: "+"))")

        // The reference sample (mean ablation), read once; a resume's must be
        // the run's (source, count, positions digest).
        var sample: EngramAnalysisPositions?
        var reference: (object: [String: Any], positionsSHA256: String)?
        if needsReferenceSample(options), let corpus = options.referenceCorpus {
            guard let directory = DrewsChessMachineApp.resolveCorpusDirectory(corpus) else {
                fail("error: \(referenceCorpusFlag): no corpus.json at '\(corpus)' or under \(CorpusPaths.corporaDir.path)",
                     code: .referenceUnusable)
            }
            do {
                let read = try EngramAnalysisPositions.corpus(directory: directory, requested: options.referencePositions)
                guard read.count == options.referencePositions else {
                    fail("error: the reference corpus gives \(read.count) positions, fewer than \(options.referencePositions); "
                         + "lower \(referencePositionsFlag)", code: .referenceUnusable)
                }
                sample = read
                reference = AblationRunFolder.referenceIdentity(read, encoding: file.architecture.inputEncoding,
                                                                chunkPositions: referenceChunkPositions)
            } catch {
                fail("error: reference sample: \(error.localizedDescription)", code: .referenceUnusable)
            }
        }
        if let stored {
            // The path is where the corpus is now; the identity is the rest.
            func identity(_ object: Any?) -> Any? {
                guard var dictionary = object as? [String: Any] else { return object is NSNull ? nil : object }
                dictionary["corpus_path"] = nil
                return dictionary
            }
            let same: Bool
            do {
                same = try jsonEqual(identity(stored.manifest["reference_sample"]), identity(reference?.object))
            } catch {
                fail("error: comparing reference samples: \(error.localizedDescription)", code: .referenceUnusable)
            }
            guard same else {
                fail("error: \(resumeFlag): the reference sample (corpus, count or positions) differs from the run's",
                     code: .outputUnusable)
            }
        }

        // The manifest: written once for a new run; a resume that widens the
        // selection records the union (the browser and the report read it).
        do {
            var manifest: [String: Any]
            if let stored {
                manifest = stored.manifest
            } else {
                manifest = [
                    "schema": AblationRunFolder.currentSchema,
                    "model_path": modelURL.path,
                    "model_id": file.modelID,
                    "model_file_sha256": model.fileSHA256,
                    "model_content_sha256": json(model.contentSHA256),
                    "architecture": file.architecture.architectureSummary,
                    "build": BuildInfo.buildNumber,
                    "git": BuildInfo.gitHash,
                    "os": ProcessInfo.processInfo.operatingSystemVersionString,
                    "set": setObject,
                    "methods": options.methods.map(\.rawValue),
                    "chunk_positions": options.chunk,
                    "means_chunk_positions": meansChunk(options.chunk),
                    "intervention": intervention.rawValue,
                    "reference_sample": json(reference?.object),
                    "allow_intact_difference": options.allowIntactDifference,
                    "record_top_moves": options.recordTopMoves,
                    "stats": options.stats,
                    "record_schema": Int(AblationPassRecord.schema),
                    "intact": "per site: passes/intact.<site>.bin, agreement with production in passes/intact.<site>.json",
                ]
            }
            if stored == nil || widened {
                manifest["units"] = units.map(\.name)
                manifest["sites"] = catalog.ablationSites.filter { sites.contains($0.id) }
                    .map { ["id": $0.id.description, "units": $0.unitCount] }
                if !cutChoices.isEmpty {
                    manifest[AblationChannelCutSelection.manifestKey] = try AblationChannelCutSelection.manifestValue(
                        appending: cutChoices, to: manifest[AblationChannelCutSelection.manifestKey])
                }
            }
            if options.allowIntactDifference { manifest["allow_intact_difference"] = true }
            if stored == nil {
                _ = try FileSafety.writeNewFile(try encodeJSON(manifest), at: manifestURL)
            } else if widened || options.allowIntactDifference {
                _ = try FileSafety.publishOrReplace(try encodeJSON(manifest), at: manifestURL,
                                                inspectedIdentity: try FileSafety.existingItem(at: manifestURL)?.identity)
                if widened { say("selection widened to \(units.count) units (recorded in the manifest)") }
            }
        } catch {
            fail("error: the run's manifest: \(error.localizedDescription)", code: .outputUnusable)
        }
        publishPuzzleIndexOrExit(probes: probes, battery: battery, set: setIdentity, runFolder: outURL)

        let encoding = file.architecture.inputEncoding
        let boards = probes.map { BoardEncoder.encode($0.state, encoding: encoding) }

        // Production inference on the same file, once: what each site's intact
        // pass must reproduce.
        let production: AblationPassRecord
        do {
            production = try productionRecord(file: file, probes: probes, boards: boards, classes: classes, chunk: options.chunk)
        } catch {
            fail("error: production inference: \(error.localizedDescription)", code: .passFailed)
        }

        // R7: the mapped sites' statistics per unit, before any pass.
        if options.stats, let sample, let reference {
            do {
                try writeStatistics(file: file, fileSHA256: model.fileSHA256, sites: sites, battery: battery,
                                    production: production, productionChunk: options.chunk, sample: sample,
                                    reference: reference, outURL: outURL)
            } catch {
                fail("error: statistics: \(error.localizedDescription)", code: .passFailed)
            }
        }

        // Each site in turn: its network, intact pass and check, means, passes.
        var intactBySite: [AblationSiteID: AblationPassRecord] = [:]
        var skippedSites: [String] = []
        var number = 0
        for site in sites {
            let siteUnits = units.filter { $0.site == site }
            let network: ChessNetwork
            do {
                network = try ChessNetwork(arch: file.architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                           ablationSites: true, ablationSiteFilter: [site.description],
                                           ablationIntervention: intervention)
                network.commandQueue.label = "AblationMapCLI.network"
                let baseCount = network.trainableVariables.count + network.bnRunningStatsVariables.count
                guard file.weights.count >= baseCount else {
                    fail("error: \(modelURL.path) holds \(file.weights.count) tensors, fewer than the network's \(baseCount)",
                         code: .modelUnusable)
                }
                try runBlocking { try await network.loadWeights(Array(file.weights.prefix(baseCount))) }
            } catch {
                fail("error: \(site): building its network: \(error.localizedDescription)", code: .modelUnusable)
            }
            guard let siteRecord = network.ablationSites.first(where: { $0.id == site }) else {
                fail("error: site \(site) was not built", code: .passFailed)
            }

            // The site's intact pass and its agreement with production. A
            // resume reruns it and refuses a result that differs from the
            // stored one (its passes would be paired with another baseline).
            let intactURL = AblationRunFolder.intactRecordURL(passesURL, site: site.description)
            let agreementURL = AblationRunFolder.intactAgreementURL(passesURL, site: site.description)
            let intact: AblationPassRecord
            let intactTop: [[AblationExemplar.TopMove]]
            do {
                let run = try runPassWithTopMoves(network: network, probes: probes, boards: boards, feeds: [:], classes: classes,
                                                  recordsTopMoves: options.recordTopMoves, chunk: options.chunk)
                intactTop = run.top
                intact = run.record
                if FileManager.default.fileExists(atPath: intactURL.path) {
                    let storedIntact = try AblationPassRecord.read(at: intactURL, rows: probes.count, classes: classes)
                    if let difference = AblationRunFolder.firstDifference(storedIntact, intact) {
                        fail("error: \(site): this run's intact pass differs from the stored one (\(difference)); "
                             + "its passes would be paired with another baseline", code: .intactDisagrees)
                    }
                    guard FileManager.default.fileExists(atPath: agreementURL.path) else {
                        fail("error: \(agreementURL.path) is missing beside its intact record", code: .outputUnusable)
                    }
                } else {
                    // The agreement first: an intact record on disk always has it.
                    try AblationRunFolder.publishReplacingLeftover(
                        try encodeJSON(AblationRunFolder.agreement(site: site.description, intact: intact, production: production)),
                        at: agreementURL)
                    try writeRecord(intact, to: intactURL)
                }
            } catch {
                fail("error: \(site): intact pass: \(error.localizedDescription)", code: .passFailed)
            }
            let solveDifferences = zip(intact.solved, production.solved).filter { $0 != $1 }.count
            if AblationRunFolder.intactOutsideTolerance(solveDifferences: solveDifferences, puzzles: probes.count) {
                guard options.allowIntactDifference else {
                    say("SKIPPED \(site): its intact pass differs from production on \(solveDifferences) puzzles "
                        + "(its mask changes the network's numerics); \(allowIntactDifferenceFlag) runs it anyway")
                    skippedSites.append(site.description)
                    number += siteUnits.count
                    continue
                }
                say("WARNING \(site): its intact pass differs from production on \(solveDifferences) puzzles; "
                    + "continuing (\(allowIntactDifferenceFlag)), its passes paired with that intact pass")
            } else {
                say("\(site): intact = production (\(solveDifferences) puzzles differ)")
            }
            intactBySite[site] = intact

            // The site's means (mean ablation), in its own graph, tied to the
            // sample and model they come from.
            var siteMeans: [Float]?
            if let sample, let reference, options.methods.contains(.mean), siteUnits.contains(where: { $0.meanRefusal == nil }) {
                let meansURL = AblationRunFolder.meansURL(passesURL, site: site.description)
                do {
                    if FileManager.default.fileExists(atPath: meansURL.path) {
                        siteMeans = try AblationRunFolder.SiteMeans.read(
                            at: meansURL, site: site.description, referencePositionsSHA256: reference.positionsSHA256,
                            modelFileSHA256: model.fileSHA256).values
                    } else {
                        guard let collected = try collectMeans(network: network, sample: sample, encoding: encoding,
                                                               chunk: meansChunk(options.chunk))[site] else {
                            fail("error: no reference mean for site \(site)", code: .passFailed)
                        }
                        siteMeans = collected
                        let means = AblationRunFolder.SiteMeans(
                            site: site.description, referencePositionsSHA256: reference.positionsSHA256,
                            modelFileSHA256: model.fileSHA256, values: collected)
                        _ = try FileSafety.publishNewFile(try JSONEncoder().encode(means), to: meansURL)
                    }
                } catch {
                    fail("error: \(site): reference means: \(error.localizedDescription)", code: .referenceUnusable)
                }
            }

            for unit in siteUnits {
                number += 1
                for method in unit.methods(options.methods) {
                    let recordURL = AblationRunFolder.recordURL(passesURL, unit: unit.name, method: method)
                    let unitExemplarsURL = AblationRunFolder.exemplarsURL(exemplarsURL, unit: unit.name, method: method)
                    // A pass is done when its record exists and validates (its
                    // exemplars are published first, so they exist too); a
                    // record that does not validate stops the run (never
                    // overwritten, never trusted).
                    if FileManager.default.fileExists(atPath: recordURL.path) {
                        do {
                            _ = try AblationPassRecord.read(at: recordURL, rows: probes.count, classes: classes)
                        } catch {
                            fail("error: \(recordURL.path): \(error.localizedDescription); remove it to rerun the pass",
                                 code: .outputUnusable)
                        }
                        guard FileManager.default.fileExists(atPath: unitExemplarsURL.path) else {
                            fail("error: \(unitExemplarsURL.path) is missing beside its record; remove the record to rerun the pass",
                                 code: .outputUnusable)
                        }
                        continue
                    }
                    if method == .mean, siteMeans == nil { fail("error: no reference mean for site \(site)", code: .passFailed) }
                    do {
                        let feed = try passFeed(for: unit, method: method, site: siteRecord, means: siteMeans, encoding: encoding)
                        let run = try runPassWithTopMoves(
                            network: network, probes: probes, boards: boards, feeds: [site: feed], classes: classes,
                            reference: intact, recordsTopMoves: options.recordTopMoves, chunk: options.chunk)
                        let record = run.record
                        let exemplars = AblationExemplar.select(
                            probes: probes, metadata: battery.puzzleMetadata, intact: intact, intactTop: intactTop,
                            ablated: record, ablatedTop: run.top)
                        // Exemplars first: a record on disk always has them.
                        try AblationRunFolder.publishReplacingLeftover(try JSONEncoder().encode(exemplars), at: unitExemplarsURL)
                        try writeRecord(record, to: recordURL)
                        let delta = record.solvedCount - intact.solvedCount
                        say("\(number)/\(units.count) \(unit.name) \(method.rawValue): solved \(record.solvedCount) "
                            + "(\(delta >= 0 ? "+" : "")\(delta))")
                    } catch {
                        fail("error: pass \(unit.name) \(method.rawValue): \(error.localizedDescription)", code: .passFailed)
                    }
                }
            }
        }

        // Summaries, rebuilt from the records (each site's stored intact pass).
        do {
            try writeSummaries(units: units.filter { intactBySite[$0.site] != nil }, methods: options.methods,
                               intactBySite: intactBySite, puzzles: puzzles, outURL: outURL, passesURL: passesURL,
                               classes: classes)
        } catch {
            fail("error: writing summaries: \(error.localizedDescription)", code: .outputUnusable)
        }
        // The lock is held until the process exits.
        withExtendedLifetime(lockHandle) {}
        guard skippedSites.isEmpty else {
            fail("done with \(skippedSites.count) site(s) skipped (intact pass differs from production): "
                 + skippedSites.joined(separator: ", ") + "; summaries cover the rest: \(outURL.path)", code: .intactDisagrees)
        }
        say("done: \(outURL.path)")
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    /// The site-sum chunk of a map run at `chunk` positions per pass: the
    /// map's 2,048, or the pass chunk when smaller (a pilot rung), so no
    /// submission exceeds the rung. Recorded in the manifest
    /// (`means_chunk_positions`); a resume runs at the run's chunk, so its
    /// means are taken at the same one.
    static func meansChunk(_ chunk: Int) -> Int { min(referenceChunkPositions, chunk) }

    /// Refuses a resume whose networks differ from the run's: another kind
    /// (channel or spatial select) or another chunk.
    private static func requireSameNetworks(_ stored: AblationRunFolder.StoredRun, intervention: AblationIntervention,
                                            chunk: Int) throws {
        guard stored.intervention == intervention else {
            throw AblationRunFolder.FolderError.mismatch("the run's networks are \(stored.intervention.rawValue), "
                + "this selection's \(intervention.rawValue)")
        }
        guard stored.chunkPositions == chunk else {
            throw AblationRunFolder.FolderError.mismatch("the run ran \(stored.chunkPositions) positions per submission, "
                + "this one \(chunk) (\(AblationInterventionRun.chunkFlag))")
        }
    }

    /// R7 for a new map (`--ablation-stats`): a readback network per site of
    /// the run (a whole-SE bypass has no unit tensor and is left out), each
    /// checked against production on the run's set under the intact rule,
    /// then `stats/<site>.json` for each site that has none yet (a resume
    /// keeps what an earlier invocation wrote: same model, set and sample).
    @MainActor
    private static func writeStatistics(file: ModelCheckpointFile, fileSHA256: String, sites: [AblationSiteID],
                                        battery: ProbeModelCLI.ProbeBattery, production runProduction: AblationPassRecord,
                                        productionChunk: Int, sample: EngramAnalysisPositions,
                                        reference: (object: [String: Any], positionsSHA256: String), outURL: URL) throws {
        let folder = AblationRunFolder.statsFolderURL(outURL)
        if let existing = try FileSafety.existingItem(at: folder) {
            guard existing.kind == .directory else {
                throw AblationRunFolder.FolderError.mismatch("\(folder.path) is a \(existing.kind), not a folder")
            }
        } else {
            _ = try FileSafety.createNewDirectory(at: folder)
        }
        // A site whose file exists is done only when the file is this run's
        // statistics of that site over this sample; anything else stops the run.
        var missing: [AblationSiteID] = []
        for site in sites where site.hasUnitTensor {
            let url = folder.appendingPathComponent(AblationSiteStatistics.fileName(site: site.description))
            guard let item = try FileSafety.existingItem(at: url) else {
                missing.append(site)
                continue
            }
            guard item.kind == .regularFile else {
                throw AblationRunFolder.FolderError.mismatch("\(url.path) is a \(item.kind), not a statistics file")
            }
            _ = try AblationRunFolder.decodeStatistics(at: url, expected: AblationRunFolder.StatisticsExpectation(
                modelFileSHA256: fileSHA256, site: site.description, units: nil,
                setFingerprintSHA256: battery.testSet.fingerprintSHA256, puzzles: battery.testSet.probes.count,
                samplePositions: sample.count, samplePositionsSHA256: reference.positionsSHA256,
                allowsNamedDifference: false))
        }
        guard !missing.isEmpty else { return }
        let chunk = ActivationStatsRun.defaultChunkPositions
        // The readback networks run at their own chunk: production is
        // compared at the same one (bf16 results can depend on the batch's
        // shape); the run's own production record serves only when its
        // passes use that chunk, else `agreements` runs production there.
        let production = productionChunk == chunk ? runProduction : nil
        let networks = try ActivationReadbackNetworks(file: file, sites: missing.map(\.description),
                                                      label: "AblationMapCLI.readback")
        let agreements = try networks.agreements(battery: battery, production: production, chunk: chunk) { agreement in
            say("statistics readback network \(agreement.sites.joined(separator: ",")): \(agreement.solveDifferences) of "
                + "\(agreement.puzzles) puzzles change solved against production")
        }
        // A new map allows no difference: its statistics come only from
        // networks that equal production.
        let refused = agreements.filter { !$0.accepted }.flatMap(\.sites)
        guard refused.isEmpty else {
            throw AblationError.passFailed("the readback networks of \(refused.joined(separator: ", ")) differ from "
                + "production on more than one puzzle in a thousand")
        }
        guard case .corpus(let corpusID, _) = sample.source else {
            throw AblationError.passFailed("the reference sample is not a corpus sample")
        }
        let files = try AblationSiteStatistics.make(
            networks: networks, modelFileSHA256: fileSHA256,
            positions: sample.positions.map { ($0.state, $0.history) },
            sample: AblationSiteStatistics.Sample(corpusID: corpusID, positions: sample.count,
                                                  positionsSHA256: reference.positionsSHA256),
            agreements: agreements, chunk: chunk)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        for statistics in files {
            _ = try FileSafety.publishNewFile(try encoder.encode(statistics),
                                              to: folder.appendingPathComponent(AblationSiteStatistics.fileName(site: statistics.site)))
        }
        say("statistics of \(files.count) sites written to \(folder.path)")
    }

    /// `--resume --ablation-summaries-only`: the run's own selection and
    /// methods, summarized from the records it holds with this build's
    /// statistics (`AblationRunFolder.recordedPasses`).
    @MainActor
    private static func rebuildSummariesAndExit(run: AblationRunFolder.StoredRun, all: [Unit], probes: [TacticalProbe],
                                                puzzles: [AblationSummary.Puzzle], outURL: URL, passesURL: URL,
                                                classes: Int, lockHandle: FileHandle) -> Never {
        do {
            let recorded = try AblationRunFolder.recordedPasses(of: run, all: all, passesURL: passesURL,
                                                                rows: probes.count, classes: classes)
            for note in recorded.notes { say("note: \(note)") }
            for skipped in recorded.skippedSites { say("skipped by the run: \(skipped)") }
            try writeSummaries(units: recorded.units, methods: run.methods, intactBySite: recorded.intactBySite,
                               puzzles: puzzles, outURL: outURL, passesURL: passesURL, classes: classes)
            say("summaries rebuilt: \(recorded.units.count) units, \(outURL.path)")
        } catch {
            fail("error: rebuilding summaries: \(error.localizedDescription)", code: .outputUnusable)
        }
        withExtendedLifetime(lockHandle) {}
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    /// The feed that removes `unit` at its site by `method` on a channel
    /// select: the keep mask, and the fill (zeros, or the site's reference
    /// `means` for mean ablation), additive on a site masked through its
    /// weights.
    static func feed(for unit: Unit, method: Method, site: AblationSite, means: [Float]?) throws
        -> ChessNetwork.AblationSiteFeed {
        try feed(removing: [unit], method: method, site: site, means: means)
    }

    /// The feed of one map pass on whichever select `site` was built with:
    /// a channel unit's (`feed(for:method:site:means:)`) or a spatial unit's
    /// (R6: its squares' keep, `AblationSpatialUnits.keep`). The map's passes,
    /// the replay check and the browser's live pass all build it here.
    /// `encoding`: the model's, for a spatial cut of the input site (only
    /// its per-square planes are cut).
    static func passFeed(for unit: Unit, method: Method, site: AblationSite, means: [Float]?,
                         encoding: InputEncoding) throws -> ChessNetwork.AblationSiteFeed {
        switch site.intervention {
        case .spatialSelect:
            guard unit.isSpatial else {
                throw AblationError.passFailed("\(unit.name) is not a spatial unit; site \(site.id) is a spatial select")
            }
            return try fillFeed(keep: AblationSpatialUnits.keep(removing: [unit], site: site, encoding: encoding),
                                method: method, site: site, means: means)
        case .channelSelect:
            return try feed(for: unit, method: method, site: site, means: means)
        case .affine, .inject:
            throw AblationError.passFailed("site \(site.id) is a \(site.intervention.rawValue) site, not a select")
        }
    }

    /// The feed that removes every unit of `units` (all of one site) at once
    /// by `method`: a pair's or a curve's arm on a select network (A10).
    static func feed(removing units: [Unit], method: Method, site: AblationSite, means: [Float]?) throws
        -> ChessNetwork.AblationSiteFeed {
        guard site.intervention == .channelSelect else {
            throw AblationError.passFailed("site \(site.id) is a \(site.intervention.rawValue) site, not a channel select")
        }
        guard !units.isEmpty, units.allSatisfy({ $0.site == site.id && !$0.isSpatial }) else {
            throw AblationError.passFailed("a feed for site \(site.id) names no unit, another site's or a spatial unit")
        }
        var keep = [Float](repeating: 1, count: site.keepElementCount)
        for unit in units {
            for (k, value) in unit.keep(unitCount: site.keepElementCount).enumerated() where value == 0 { keep[k] = 0 }
        }
        return try fillFeed(keep: keep, method: method, site: site, means: means)
    }

    /// A select's feed from its keep: the fill of `method` (zeros, or the
    /// site's `means`, per unit and square), additive on a site masked
    /// through its weights.
    private static func fillFeed(keep: [Float], method: Method, site: AblationSite, means: [Float]?) throws
        -> ChessNetwork.AblationSiteFeed {
        var fill: [Float]
        switch method {
        case .zero: fill = [Float](repeating: 0, count: site.fillElementCount)
        case .mean:
            guard let means else { throw AblationError.passFailed("no reference means for site \(site.id)") }
            guard means.count == site.fillElementCount else {
                throw AblationError.passFailed("site \(site.id)'s means hold \(means.count) values, not \(site.fillElementCount)")
            }
            fill = means
        }
        // An additive fill (a site masked through its weights) is the fill
        // on removed units and 0 on kept ones.
        if site.fillIsAdditive {
            fill = additiveFill(fill, keep: keep, unitCount: site.unitCount)
        }
        return ChessNetwork.AblationSiteFeed(keep: keep, fill: fill)
    }

    /// An additive site's fill feed (`AblationSite.fillIsAdditive`): `fill`
    /// on the removed units, 0 on the kept ones (the fill is added to the
    /// site's output, so a kept unit must add nothing).
    static func additiveFill(_ fill: [Float], keep: [Float], unitCount: Int) -> [Float] {
        var out = fill
        let perUnit = fill.count / unitCount
        for unitIndex in 0..<unitCount where keep[unitIndex] != 0 {
            for k in 0..<perUnit { out[unitIndex * perUnit + k] = 0 }
        }
        return out
    }

    // MARK: - Passes

    /// Each site's per-unit mean of its intact tensor over `sample`, reduced
    /// in the graph (fp32 sums per chunk, summed in Double here, divided once).
    /// `chunk`: positions per site-sum submission (the map's 2,048; a pilot
    /// rung below it caps it, so no submission is larger than the rung).
    static func collectMeans(network: ChessNetwork, sample: EngramAnalysisPositions,
                             encoding: InputEncoding, chunk: Int) throws -> [AblationSiteID: [Float]] {
        var totals: [AblationSiteID: [Double]] = [:]
        var start = 0
        while start < sample.count {
            let end = min(start + chunk, sample.count)
            let planes = sample.encoded(start..<end, encoding)
            let count = end - start
            let result = try runBlocking {
                try await network.evaluateAblationPass(boards: planes, count: count, feeds: [:], readback: .siteSums)
            }
            for (site, sums) in result.siteSums {
                var total = totals[site] ?? [Double](repeating: 0, count: sums.count)
                for i in sums.indices { total[i] += Double(sums[i]) }
                totals[site] = total
            }
            start = end
        }
        return totals.mapValues { total in total.map { Float($0 / Double(sample.count)) } }
    }

    /// `boards` back to back, copied board by board: the generic
    /// `Array(boards.joined())` it replaces stepped every value through a
    /// flatten iterator on the calling thread (145 M values a large-set
    /// pass), the largest serial cost of a pass in an unoptimized build.
    static func concatenated(_ boards: ArraySlice<[Float]>) -> [Float] {
        let total = boards.reduce(0) { $0 + $1.count }
        return [Float](unsafeUninitializedCapacity: total) { target, initialized in
            var offset = 0
            for board in boards {
                board.withUnsafeBufferPointer { source in
                    guard let from = source.baseAddress, let to = target.baseAddress else { return }
                    (to + offset).update(from: from, count: source.count)
                }
                offset += board.count
            }
            initialized = offset
        }
    }

    /// One pass over every puzzle with `feeds`, scored by the probe's CPU
    /// scorer. A non-finite result or a puzzle whose answer is not legal
    /// fails the pass (never an ordinary loss).
    static func runPass(network: ChessNetwork, probes: [TacticalProbe], boards: [[Float]],
                        feeds: [AblationSiteID: ChessNetwork.AblationSiteFeed], classes: Int,
                        reference: AblationPassRecord? = nil, recordsTopMoves: Bool = false,
                        chunk: Int = chunkPositions) throws -> AblationPassRecord {
        try runPassWithTopMoves(network: network, probes: probes, boards: boards, feeds: feeds, classes: classes,
                                reference: reference, recordsTopMoves: recordsTopMoves, chunk: chunk).record
    }

    /// `runPass` with each puzzle's top-5 moves (for the exemplars).
    /// `reference` is the margin reference (F2): the site's intact pass, whose
    /// recorded rival every arm's frozen margin is measured against; nil for
    /// the intact pass itself (each row its own reference). `chunk`: positions
    /// per submission (the map's 8,192; the pilot ladder's smaller rungs).
    static func runPassWithTopMoves(network: ChessNetwork, probes: [TacticalProbe], boards: [[Float]],
                                    feeds: [AblationSiteID: ChessNetwork.AblationSiteFeed], classes: Int,
                                    reference: AblationPassRecord? = nil, recordsTopMoves: Bool = false,
                                    chunk: Int = chunkPositions) throws
        -> (record: AblationPassRecord, top: [[AblationExemplar.TopMove]]) {
        var record = AblationPassRecord(classes: classes, recordsTopMoves: recordsTopMoves)
        let referenceRivals: [UInt16]?
        if let reference {
            guard let rivals = reference.rival, rivals.count == probes.count else {
                throw AblationError.passFailed("the margin reference has no margin block for \(probes.count) puzzles")
            }
            referenceRivals = rivals
        } else {
            referenceRivals = nil
        }
        var top: [[AblationExemplar.TopMove]] = []
        var start = 0
        while start < probes.count {
            let end = min(start + chunk, probes.count)
            let planes = concatenated(boards[start..<end])
            let count = end - start
            let result = try runBlocking {
                try await network.evaluateAblationPass(boards: planes, count: count, feeds: feeds, readback: .outputs)
            }
            top += try record.append(probes: probes[start..<end], policy: result.policy, valueProbs: result.valueProbs,
                                     frozenRivals: referenceRivals.map { $0[start..<end] })
            start = end
        }
        return (record, top)
    }

    /// The same puzzles through production inference (`ChessMPSNetwork`,
    /// `TacticalProbeRunner.runBatch`), for the intact pass's agreement.
    static func productionRecord(file: ModelCheckpointFile, probes: [TacticalProbe], boards: [[Float]],
                                 classes: Int, chunk: Int = chunkPositions) throws -> AblationPassRecord {
        let production = try ChessMPSNetwork(.overwrittenByLoad, arch: file.architecture)
        let baseCount = production.network.trainableVariables.count + production.network.bnRunningStatsVariables.count
        try runBlocking { try await production.network.loadWeights(Array(file.weights.prefix(baseCount))) }
        return try scoredRecord(network: production, probes: probes, boards: boards, classes: classes, chunk: chunk,
                                label: "production inference")
    }

    /// `network`'s record on `probes` (one row per puzzle, the one scorer
    /// `TacticalProbeRunner.runBatch`), in chunks of `chunk` positions.
    static func scoredRecord(network: ChessMPSNetwork, probes: [TacticalProbe], boards: [[Float]], classes: Int,
                             chunk: Int, label: String) throws -> AblationPassRecord {
        var record = AblationPassRecord(classes: classes)
        var start = 0
        while start < probes.count {
            let end = min(start + chunk, probes.count)
            let chunkProbes = Array(probes[start..<end])
            let planes = concatenated(boards[start..<end])
            let batch = try runBlocking { await TacticalProbeRunner.runBatch(chunkProbes, encodedInput: planes, against: network) }
            guard batch.results.count == chunkProbes.count, batch.nonFinitePositions == 0,
                  !batch.results.contains(where: { $0.verdict == .error }) else {
                throw AblationError.passFailed("\(label) failed or returned non-finite outputs")
            }
            for result in batch.results { try record.append(result) }
            start = end
        }
        return record
    }

    // MARK: - Summaries

    /// `units.jsonl` and `breakdowns.jsonl` from the records in `passesURL`.
    ///
    /// Every pass's record must exist and validate against `puzzles` and
    /// `classes`: a missing one is an error naming it, never a shorter file.
    static func writeSummaries(units: [Unit], methods: [Method], intactBySite: [AblationSiteID: AblationPassRecord],
                               puzzles: [AblationSummary.Puzzle], outURL: URL, passesURL: URL, classes: Int) throws {
        let passes = units.flatMap { unit in unit.methods(methods).map { (unit: unit, method: $0) } }
        // Each pass's summary is independent (its bootstrap is seeded by its
        // name), so they run in parallel and are joined in run order.
        let results = OSAllocatedUnfairLock<[Int: Result<(Data, Data), Error>]>(initialState: [:])
        DispatchQueue.concurrentPerform(iterations: passes.count) { index in
            let pass = passes[index]
            let outcome = Result<(Data, Data), Error> {
                let record = try AblationPassRecord.read(
                    at: AblationRunFolder.recordURL(passesURL, unit: pass.unit.name, method: pass.method),
                    rows: puzzles.count, classes: classes)
                guard let intact = intactBySite[pass.unit.site] else {
                    throw AblationError.passFailed("no intact pass for site \(pass.unit.site)")
                }
                let summarized = try summary(unit: pass.unit, method: pass.method, record: record, intact: intact,
                                             puzzles: puzzles)
                return (try encodeJSON(summarized.line), try encodeJSON(summarized.breakdown))
            }
            results.withLock { $0[index] = outcome }
        }
        var lines = Data()
        var breakdowns = Data()
        let collected = results.withLock { $0 }
        for index in passes.indices {
            guard let outcome = collected[index] else {
                throw AblationError.passFailed("summary \(index) was not computed")
            }
            let (line, breakdown) = try outcome.get()
            lines.append(line)
            lines.append(Data("\n".utf8))
            breakdowns.append(breakdown)
            breakdowns.append(Data("\n".utf8))
        }
        for (name, data) in [("units.jsonl", lines), ("breakdowns.jsonl", breakdowns)] {
            let fileURL = outURL.appendingPathComponent(name)
            _ = try FileSafety.publishOrReplace(data, at: fileURL,
                                                inspectedIdentity: try FileSafety.existingItem(at: fileURL)?.identity)
        }
    }

    /// What a patch of each block's residual stream would leave reading the
    /// original position (F4b): the feature skip, later Engram branches.
    private static func printDownstreamInputPaths(_ architecture: NetworkArchitecture) {
        for block in 0..<architecture.numBlocks {
            let paths = AblationSiteDataflow.downstreamInputPaths(afterBlock: block, architecture: architecture)
            print("after block\(block).state, other input paths: "
                + (paths.isEmpty ? "none" : paths.map(\.description).joined(separator: "; ")))
        }
    }

    /// The ordered puzzle index the browser joins to every record's rows (a
    /// resume of a run made before it was written adds it).
    private static func publishPuzzleIndexOrExit(probes: [TacticalProbe], battery: ProbeModelCLI.ProbeBattery,
                                                 set: AblationRunFolder.SetIdentity, runFolder: URL) {
        do {
            try AblationRunFolder.publishPuzzleIndex(
                AblationRunFolder.PuzzleIndex(probes: probes, metadata: battery.puzzleMetadata, set: set),
                runFolder: runFolder)
        } catch {
            fail("error: the run's puzzle index: \(error.localizedDescription)", code: .outputUnusable)
        }
    }

    /// Where `battery` was read from, as the manifest records it.
    static func sourceOfSet(_ battery: ProbeModelCLI.ProbeBattery) -> AblationRunFolder.SetSource {
        battery.setFilePath.map { .file(path: $0) } ?? .bundled(battery.label)
    }

    /// The battery a puzzle-set choice names.
    static func openBattery(for set: PuzzleSet) throws -> ProbeModelCLI.ProbeBattery {
        switch set {
        case .large:
            guard FileManager.default.fileExists(atPath: largeSetURL.path) else {
                throw UsageError(message: "the large set \(largeSetURL.path) is missing")
            }
            return try ProbeModelCLI.batteries(for: .setFile(path: largeSetURL.path))[0]
        case .wide: return try ProbeModelCLI.batteries(for: .bundled(.wide))[0]
        case .set200: return try ProbeModelCLI.batteries(for: .bundled(.set200))[0]
        case .file(let path): return try ProbeModelCLI.batteries(for: .setFile(path: path))[0]
        }
    }

    /// Each puzzle's breakdown keys, from the set's metadata.
    static func summaryPuzzles(_ probes: [TacticalProbe],
                               metadata: [String: LichessProbeData.PuzzleMetadata]) -> [AblationSummary.Puzzle] {
        probes.map { probe in
            let meta = metadata[probe.name]
            return AblationSummary.Puzzle(category: probe.category.rawValue, rating: meta?.rating,
                                          tags: meta?.themeTags ?? [], sideToMove: probe.state.currentPlayer)
        }
    }

    /// A stable 64-bit seed from a pass's name (FNV-1a), so a pass's
    /// bootstrap is the same in every run.
    static func bootstrapSeed(_ name: String) -> UInt64 {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for byte in name.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x0000_0100_0000_01B3
        }
        return hash
    }

    /// One pass's summary line (`units.jsonl`): the overall statistics, the
    /// flagged breakdown cells and the specialists (categories, rating bands
    /// and tags); and its full breakdown (`breakdowns.jsonl`): every cell and
    /// every tested contrast.
    static func summary(unit: Unit, method: Method, record: AblationPassRecord, intact: AblationPassRecord,
                        puzzles: [AblationSummary.Puzzle]) throws -> (line: [String: Any], breakdown: [String: Any]) {
        let result = AblationSummary.summarize(puzzles: puzzles, intact: intact, ablated: record,
                                               seed: bootstrapSeed("\(unit.name).\(method.rawValue)"))
        guard let encoded = try JSONSerialization.jsonObject(with: JSONEncoder().encode(result)) as? [String: Any],
              let cells = encoded["cells"] as? [[String: Any]], let contrasts = encoded["contrasts"] as? [[String: Any]] else {
            throw AblationError.passFailed("summary of \(unit.name) did not encode as an object")
        }
        var line = encoded
        line["cells"] = cells.filter { $0["flagged"] as? Bool == true }
        // The line names the specialists; every tested contrast is in the
        // breakdown, beside every cell.
        line.removeValue(forKey: "contrasts")
        line["unit"] = unit.name
        line["site"] = unit.site.description
        line["index"] = json(unit.index)
        line["members"] = unit.members.map { [$0.lowerBound, $0.upperBound - 1] } ?? NSNull()
        if let cut = unit.spatial {
            line["spatial"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(cut))
        }
        line["method"] = method.rawValue
        line["deltaSolved"] = result.solved - result.intactSolved
        let breakdown: [String: Any] = ["unit": unit.name, "method": method.rawValue, "cells": cells, "contrasts": contrasts]
        return (line, breakdown)
    }

    // MARK: - Records

    static func writeRecord(_ record: AblationPassRecord, to url: URL) throws {
        _ = try FileSafety.publishNewFile(record.encoded(), to: url)
    }


    // MARK: - JSON

    static func json(_ value: Any?) -> Any { value ?? NSNull() }

    static func encodeJSON(_ object: Any) throws -> Data {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
    }

    static func jsonEqual(_ a: Any?, _ b: Any?) throws -> Bool {
        guard let a, let b else { return a == nil && b == nil }
        return try encodeJSON(["v": a]) == encodeJSON(["v": b])
    }
}

enum AblationError: Error, LocalizedError {
    case passFailed(String)
    case recordUnreadable(String)

    var errorDescription: String? {
        switch self {
        case .passFailed(let detail): return "ablation pass failed: \(detail)"
        case .recordUnreadable(let detail): return "ablation record unreadable: \(detail)"
        }
    }
}

/// One pass's per-puzzle results, in set order: solved (the right move ranked
/// first), rank of the right move (1-based), NLL (`ProbeBookmoveNLL`), the
/// value head's probabilities and — from schema 2 — the logit margin block
/// and, when asked for, each puzzle's top moves
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, F2). The one
/// per-puzzle store: ablation passes and `--probe-model --probe-records-out`
/// both write it.
///
/// On disk (`encoded()`), little-endian: magic `DCMABL01`, UInt32 schema, UInt32
/// rows, UInt32 classes, then (schema 2 only) UInt32 blocks (bit 0 margin,
/// always set; bit 1 top moves); then rows × (UInt8 solved, UInt16 rank,
/// Float32 NLL, classes × Float32 value, [margin block: UInt16 rival policy
/// index (`0xFFFF` = none), Float32 margin, Float32 frozen margin (NaN =
/// unavailable)], [top-moves block: UInt8 count (0-5), 5 × (UInt16 policy
/// index, Float32 probability), unused entries `0xFFFF` / NaN]); then the
/// SHA-256 of everything before it. A schema-1 record (written before the
/// blocks existed) still reads; its margins and moves are "not recorded"
/// (nil), never zero.
struct AblationPassRecord: Sendable, Equatable {
    static let magic = Data("DCMABL01".utf8)
    /// The schema this build writes.
    static let schema: UInt32 = 2
    static let readableSchemas: Set<UInt32> = [1, 2]
    /// Top moves kept per row in the top-moves block.
    static let topMovesPerRow = 5
    static let noPolicyIndex: UInt16 = 0xFFFF
    private static let marginBlockBit: UInt32 = 1
    private static let topMovesBlockBit: UInt32 = 2

    /// One row's top moves: legal-masked probabilities, best first, at most
    /// `topMovesPerRow` (fewer when the position has fewer legal moves).
    struct TopMoves: Sendable {
        let policyIndices: [UInt16]
        let probabilities: [Float]
    }

    let classes: Int
    /// The schema the record was read from, or `schema` for one built here.
    let schemaVersion: UInt32
    private(set) var solved: [UInt8] = []
    private(set) var rank: [UInt16] = []
    private(set) var nll: [Float] = []
    private(set) var value: [Float] = []
    /// The margin block (`PolicyMargin`); nil in a schema-1 record.
    private(set) var rival: [UInt16]?
    private(set) var margin: [Float]?
    private(set) var frozenMargin: [Float]?
    /// The top-moves block; nil when the record does not carry it.
    private(set) var topMoves: [TopMoves]?

    var solvedCount: Int { solved.reduce(0) { $0 + Int($1) } }
    var hasMarginBlock: Bool { rival != nil }

    /// An empty schema-2 record. `recordsTopMoves` adds the top-moves block
    /// (31 B a row).
    init(classes: Int, recordsTopMoves: Bool = false) {
        self.classes = classes
        self.schemaVersion = Self.schema
        self.rival = []
        self.margin = []
        self.frozenMargin = []
        self.topMoves = recordsTopMoves ? [] : nil
    }

    /// Bitwise equality: a NaN margin (unavailable) equals itself, so a record
    /// read back equals the record written.
    static func == (a: AblationPassRecord, b: AblationPassRecord) -> Bool {
        func bits(_ x: [Float]?) -> [UInt32]? { x.map { $0.map(\.bitPattern) } }
        func moves(_ x: [TopMoves]?) -> [[UInt32]]? {
            x.map { rows in rows.map { $0.policyIndices.map(UInt32.init) + $0.probabilities.map(\.bitPattern) } }
        }
        return a.classes == b.classes && a.schemaVersion == b.schemaVersion && a.solved == b.solved && a.rank == b.rank
            && bits(a.nll) == bits(b.nll) && bits(a.value) == bits(b.value) && a.rival == b.rival
            && bits(a.margin) == bits(b.margin) && bits(a.frozenMargin) == bits(b.frozenMargin)
            && moves(a.topMoves) == moves(b.topMoves)
    }

    /// Score one chunk's raw outputs with the probe's CPU scorer.
    /// Returns each puzzle's top-5 legal moves (`AblationExemplar.TopMove`).
    /// `frozenRivals`, when given, holds each puzzle's reference rival (the
    /// site intact pass's, `rival`); without it each row is its own reference.
    @discardableResult
    mutating func append(probes: ArraySlice<TacticalProbe>, policy: [Float], valueProbs: [Float],
                         frozenRivals: ArraySlice<UInt16>? = nil) throws
        -> [[AblationExemplar.TopMove]] {
        var top: [[AblationExemplar.TopMove]] = []
        let policySize = ChessNetwork.policySize
        guard policy.count == probes.count * policySize, valueProbs.count == probes.count * classes, classes == 3 else {
            throw AblationError.passFailed("readback sizes do not match \(probes.count) positions")
        }
        if let frozenRivals, frozenRivals.count != probes.count {
            throw AblationError.passFailed("\(frozenRivals.count) reference rivals for \(probes.count) positions")
        }
        // Each position scores on its own (`buildProbeResult` is pure), so
        // the chunk is scored in parallel and appended in order.
        let chunk = Array(probes)
        let scored = OSAllocatedUnfairLock<[ProbeResult?]>(initialState: Array(repeating: nil, count: chunk.count))
        DispatchQueue.concurrentPerform(iterations: chunk.count) { offset in
            // One position's logits, copied without the generic slice
            // initializer (a measurable share of a fold in an unoptimized build).
            let logits = policy.withUnsafeBufferPointer { source in
                [Float](unsafeUninitializedCapacity: policySize) { target, initialized in
                    var k = 0
                    while k < policySize {
                        target[k] = source[offset * policySize + k]
                        k += 1
                    }
                    initialized = policySize
                }
            }
            let wdl = (win: valueProbs[offset * 3], draw: valueProbs[offset * 3 + 1], loss: valueProbs[offset * 3 + 2])
            let result = buildProbeResult(probe: chunk[offset], rawLogits: logits, wdl: wdl)
            scored.withLock { $0[offset] = result }
        }
        let results = scored.withLock { $0 }
        let rivals = frozenRivals.map(Array.init)
        for (offset, probe) in chunk.enumerated() {
            guard let result = results[offset] else {
                throw AblationError.passFailed("non-finite outputs at puzzle \(probe.name)")
            }
            try append(result, frozen: rivals.map { Self.frozenReference($0[offset]) } ?? .ownRival)
            top.append(result.topMoves.map { AblationExemplar.TopMove(uci: $0.move.uci, prob: $0.prob) })
        }
        return top
    }

    /// The frozen reference a stored rival names (`noPolicyIndex`: none).
    static func frozenReference(_ storedRival: UInt16) -> PolicyMargin.FrozenReference {
        .rival(storedRival == noPolicyIndex ? nil : Int(storedRival))
    }

    /// Append one scored puzzle; the row is its own margin reference.
    mutating func append(_ result: ProbeResult) throws {
        try append(result, frozen: .ownRival)
    }

    mutating func append(_ result: ProbeResult, frozen: PolicyMargin.FrozenReference) throws {
        guard let rank = result.expectedRank, result.verdict != .error else {
            throw AblationError.passFailed("puzzle \(result.probe.name) has no legal answer or failed")
        }
        guard schemaVersion == Self.schema, rival != nil else {
            throw AblationError.passFailed("a schema-\(schemaVersion) record read from disk cannot be appended to")
        }
        solved.append(result.verdict == .correctAndConfident || result.verdict == .correctButFlat ? 1 : 0)
        self.rank.append(UInt16(clamping: rank))
        nll.append(Float(ProbeBookmoveNLL.nats(expectedProb: result.expectedProb)))
        value.append(contentsOf: [result.valueWDL.win, result.valueWDL.draw, result.valueWDL.loss])
        let computed = result.margin(frozen: frozen)
        rival?.append(computed.rival.map { UInt16($0) } ?? Self.noPolicyIndex)
        margin?.append(Float(computed.margin))
        frozenMargin?.append(Float(computed.frozenMargin))
        if topMoves != nil {
            let player = result.probe.state.currentPlayer
            let entries = result.topMoves.prefix(Self.topMovesPerRow)
            topMoves?.append(TopMoves(
                policyIndices: entries.map { UInt16(PolicyEncoding.policyIndex($0.move, currentPlayer: player)) },
                probabilities: entries.map(\.prob)))
        }
    }

    func encoded() -> Data {
        var data = Self.magic
        func put<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        func put(_ v: Float) { put(v.bitPattern) }
        put(schemaVersion)
        put(UInt32(solved.count))
        put(UInt32(classes))
        if schemaVersion >= 2 {
            put((rival != nil ? Self.marginBlockBit : 0) | (topMoves != nil ? Self.topMovesBlockBit : 0))
        }
        for i in solved.indices {
            put(solved[i])
            put(rank[i])
            put(nll[i])
            for c in 0..<classes { put(value[i * classes + c]) }
            if let rival, let margin, let frozenMargin {
                put(rival[i])
                put(margin[i])
                put(frozenMargin[i])
            }
            if let topMoves {
                let row = topMoves[i]
                put(UInt8(row.policyIndices.count))
                for k in 0..<Self.topMovesPerRow {
                    put(k < row.policyIndices.count ? row.policyIndices[k] : Self.noPolicyIndex)
                    put(k < row.probabilities.count ? row.probabilities[k] : Float.nan)
                }
            }
        }
        data.append(contentsOf: SHA256.hash(data: data))
        return data
    }

    /// The record at `url`, refused unless it holds `rows` puzzles of
    /// `classes` value outputs (a checksum-valid record of another set or
    /// head is still not this run's). A missing file is named.
    static func read(at url: URL, rows: Int, classes: Int) throws -> AblationPassRecord {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw AblationError.recordUnreadable("\(url.path) is missing")
        }
        let record = try AblationPassRecord(decoding: Data(contentsOf: url))
        guard record.solved.count == rows, record.classes == classes else {
            throw AblationError.recordUnreadable("\(url.path) holds \(record.solved.count) rows of \(record.classes) value "
                + "classes; the run has \(rows) puzzles and \(classes) classes")
        }
        return record
    }

    init(decoding data: Data) throws {
        let digestSize = SHA256.byteCount
        let fixedHeader = Self.magic.count + 12
        guard data.count >= fixedHeader + digestSize, data.prefix(Self.magic.count) == Self.magic else {
            throw AblationError.recordUnreadable("not an ablation record")
        }
        let body = data.prefix(data.count - digestSize)
        guard Data(SHA256.hash(data: body)) == data.suffix(digestSize) else {
            throw AblationError.recordUnreadable("checksum mismatch")
        }
        // One unaligned little-endian load per field: a large-set record with
        // top moves is 5.2 MB, and a checkpoint history reads hundreds.
        let bytes = [UInt8](body)
        var offset = Self.magic.count
        func take<T: FixedWidthInteger>(_: T.Type) -> T {
            let v = bytes.withUnsafeBytes { T(littleEndian: $0.loadUnaligned(fromByteOffset: offset, as: T.self)) }
            offset += MemoryLayout<T>.size
            return v
        }
        let version = take(UInt32.self)
        guard Self.readableSchemas.contains(version) else {
            throw AblationError.recordUnreadable("schema \(version) (this build reads \(Self.readableSchemas.sorted()))")
        }
        schemaVersion = version
        let rows = Int(take(UInt32.self))
        classes = Int(take(UInt32.self))
        var hasMargin = false
        var hasTopMoves = false
        var headerSize = fixedHeader
        if version >= 2 {
            guard bytes.count >= fixedHeader + 4 else { throw AblationError.recordUnreadable("schema-2 header is short") }
            let blocks = take(UInt32.self)
            guard blocks & ~(Self.marginBlockBit | Self.topMovesBlockBit) == 0, blocks & Self.marginBlockBit != 0 else {
                throw AblationError.recordUnreadable("schema-2 blocks \(blocks) (the margin block is required)")
            }
            hasMargin = true
            hasTopMoves = blocks & Self.topMovesBlockBit != 0
            headerSize += 4
        }
        let rowSize = 7 + 4 * classes + (hasMargin ? 10 : 0) + (hasTopMoves ? 1 + 6 * Self.topMovesPerRow : 0)
        guard bytes.count == headerSize + rows * rowSize else {
            throw AblationError.recordUnreadable("length does not match \(rows) rows")
        }
        var rival: [UInt16] = []
        var margin: [Float] = []
        var frozenMargin: [Float] = []
        var topMoves: [TopMoves] = []
        for _ in 0..<rows {
            solved.append(take(UInt8.self))
            rank.append(take(UInt16.self))
            nll.append(Float(bitPattern: take(UInt32.self)))
            for _ in 0..<classes { value.append(Float(bitPattern: take(UInt32.self))) }
            if hasMargin {
                rival.append(take(UInt16.self))
                margin.append(Float(bitPattern: take(UInt32.self)))
                frozenMargin.append(Float(bitPattern: take(UInt32.self)))
            }
            if hasTopMoves {
                let count = Int(take(UInt8.self))
                guard count <= Self.topMovesPerRow else { throw AblationError.recordUnreadable("top-moves count \(count)") }
                var indices: [UInt16] = []
                var probabilities: [Float] = []
                for k in 0..<Self.topMovesPerRow {
                    let index = take(UInt16.self)
                    let probability = Float(bitPattern: take(UInt32.self))
                    if k < count {
                        indices.append(index)
                        probabilities.append(probability)
                    }
                }
                topMoves.append(TopMoves(policyIndices: indices, probabilities: probabilities))
            }
        }
        self.rival = hasMargin ? rival : nil
        self.margin = hasMargin ? margin : nil
        self.frozenMargin = hasMargin ? frozenMargin : nil
        self.topMoves = hasTopMoves ? topMoves : nil
    }
}

/// One puzzle a pass costs or gains, as the run saw it: the position, the
/// right move, and the network's top-5 moves intact and ablated
/// (`exemplars/<unit>.<method>.json`, read by the browser and the report).
struct AblationExemplar: Codable, Sendable, Equatable {
    struct TopMove: Codable, Sendable, Equatable {
        let uci: String
        let prob: Float
    }

    struct Lists: Codable, Sendable, Equatable {
        /// Lost puzzles, largest NLL increase first.
        let costed: [AblationExemplar]
        /// Gained puzzles, largest NLL decrease first.
        let gained: [AblationExemplar]
    }

    static let perList = 25

    let puzzleIndex: Int
    let puzzleID: String?
    let rating: Int?
    let category: String
    /// The puzzle's FEN from its set file; nil for a puzzle without metadata.
    let fen: String?
    let rightMove: String
    let intactRank: Int
    let ablatedRank: Int
    let intactNLL: Float
    let ablatedNLL: Float
    let intactTop: [TopMove]
    let ablatedTop: [TopMove]

    static func select(probes: [TacticalProbe], metadata: [String: LichessProbeData.PuzzleMetadata],
                       intact: AblationPassRecord, intactTop: [[TopMove]],
                       ablated: AblationPassRecord, ablatedTop: [[TopMove]]) -> Lists {
        func exemplar(_ i: Int) -> AblationExemplar {
            let meta = metadata[probes[i].name]
            return AblationExemplar(
                puzzleIndex: i, puzzleID: meta?.id, rating: meta?.rating, category: probes[i].category.rawValue,
                fen: meta?.fen,
                rightMove: probes[i].acceptable.map(\.uci).sorted().joined(separator: " "),
                intactRank: Int(intact.rank[i]), ablatedRank: Int(ablated.rank[i]),
                intactNLL: intact.nll[i], ablatedNLL: ablated.nll[i],
                intactTop: intactTop[i], ablatedTop: ablatedTop[i])
        }
        let lost = probes.indices.filter { intact.solved[$0] == 1 && ablated.solved[$0] == 0 }
            .sorted { (ablated.nll[$0] - intact.nll[$0]) > (ablated.nll[$1] - intact.nll[$1]) }
        let gained = probes.indices.filter { intact.solved[$0] == 0 && ablated.solved[$0] == 1 }
            .sorted { (ablated.nll[$0] - intact.nll[$0]) < (ablated.nll[$1] - intact.nll[$1]) }
        return Lists(costed: lost.prefix(perList).map(exemplar), gained: gained.prefix(perList).map(exemplar))
    }
}
