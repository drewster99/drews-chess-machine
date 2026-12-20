import CryptoKit
import Foundation

/// Commands that read an existing `--ablation-map` run folder and add to it,
/// never resuming the map (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// F0 and F0b):
///
/// ```
/// DrewsChessMachine --ablation-index <run folder> [--ablation-set large|wide|200 | --probe-set-file <set.json>]
/// DrewsChessMachine --ablation-analysis <run folder> --ablation-product replay|means|stats|puzzle-stats|propagation --ablation-sites <s1,s2,…>
///     [--ablation-set large|wide|200 | --probe-set-file <set.json>] [--ablation-allow-readback-difference <s1,…>]
///     [--propagation-puzzles <n>] [--ablation-chunk-positions <n>]
/// ```
///
/// `--ablation-index` writes `puzzles.json` and `index/solved.bits` (CPU and
/// disk only: every record is read once, then only records whose checksum
/// changed). `--ablation-analysis` writes an `analysis/<product>/` product:
/// `replay` re-runs each site's intact pass and three stored zero passes on
/// this build and compares them with the stored rows; `means` regenerates
/// each site's reference means from the run's recorded recipe (after the
/// replay check passes) and compares them with the legacy arrays; `stats`
/// (R7) takes each site's statistics per unit over the regenerated reference
/// sample through a readback network per site (after the replay check
/// passes, and only when every one agrees with production) and writes
/// `analysis/stats/<site>.sha256-<digest>.json`; `puzzle-stats` does the
/// same over the run's own puzzle set (each puzzle encoded as the map
/// encodes it) into `analysis/puzzle-stats/`; `propagation` (R8, `PropagationCLI`) measures
/// how each recorded pass of the named sites changes every downstream site on
/// a stratified sample of the run's puzzles (`--propagation-puzzles`, default
/// 1,024; `--ablation-chunk-positions`, default 1,024), after the replay
/// check passes.
///
/// The set is the one the manifest records (`set.bundled` / `set.path`), or
/// the flag's; a run that recorded none (maps 1-4) needs the flag. It must
/// match the run's fingerprint and puzzle count. Both commands hold the run
/// folder's `.lock` for their whole run, so they never run beside a map
/// writing the folder.
///
/// Exit status: 0 done; 150 usage; 151 model unusable; 152 run folder
/// unusable (no run, locked, mismatched); 153 puzzle set unusable; 154
/// reference sample unusable; 155 a pass failed; 157 the replay check refused
/// a site; 158 the statistics' readback network disagrees with production.
enum AblationIndexCLI {
    static let indexFlag = "--ablation-index"
    static let analysisFlag = "--ablation-analysis"
    static let productFlag = "--ablation-product"
    static let sitesFlag = "--ablation-sites"
    /// `stats` only: sites whose readback network may differ from
    /// production (`ActivationStatsRun.Agreement.differenceAllowed`).
    static let allowReadbackDifferenceFlag = "--ablation-allow-readback-difference"

    private enum ExitCode: Int32 {
        case usage = 150
        case modelUnusable = 151
        case folderUnusable = 152
        case setUnusable = 153
        case referenceUnusable = 154
        case passFailed = 155
        case replayRefused = 157
        case readbackDisagrees = 158
    }

    enum Command: Equatable {
        case index
        case analysis(AblationRunFolder.AnalysisProductName, sites: [String], allowReadbackDifference: Set<String>)
    }

    struct Options: Equatable {
        var command: Command
        var runPath: String
        /// The set the flags name; nil: the one the manifest records.
        var set: AblationMapCLI.PuzzleSet?
        /// `propagation` only: puzzles in the sample.
        var propagationPuzzles = AblationPropagation.defaultPuzzles
        /// `propagation` only: positions per submission; nil: the sample, at
        /// most `AblationPropagation.defaultChunkPositions`.
        var chunkPositions: Int?
    }

    static func parseOptions(_ rawArgs: [String]) throws -> Options {
        let isIndex = rawArgs.contains(indexFlag)
        guard isIndex != rawArgs.contains(analysisFlag) else {
            throw AblationMapCLI.UsageError(message: "\(indexFlag) and \(analysisFlag) are exclusive")
        }
        let accepted: Set<String> = isIndex
            ? [indexFlag, AblationMapCLI.setFlag, ProbeModelCLI.setFileFlag]
            : [analysisFlag, productFlag, sitesFlag, AblationMapCLI.setFlag, ProbeModelCLI.setFileFlag,
               allowReadbackDifferenceFlag, PropagationCLI.puzzlesFlag, AblationInterventionRun.chunkFlag]
        // The insight commands' one flag parser: every token a flag of the
        // command, each once, each followed by its value.
        let values = try InsightCLIArguments(rawArgs, command: isIndex ? indexFlag : analysisFlag, valueFlags: accepted).values
        var set: AblationMapCLI.PuzzleSet?
        switch (values[AblationMapCLI.setFlag], values[ProbeModelCLI.setFileFlag]) {
        case (nil, nil): set = nil
        case (.some, .some):
            throw AblationMapCLI.UsageError(message: "\(AblationMapCLI.setFlag) and \(ProbeModelCLI.setFileFlag) are exclusive")
        case (let name?, nil): set = try bundledOrLarge(name)
        case (nil, let path?): set = .file(path)
        }
        let command: Command
        if isIndex {
            command = .index
        } else {
            guard let productName = values[productFlag] else {
                throw AblationMapCLI.UsageError(message: "\(analysisFlag) requires \(productFlag) replay|means|stats|puzzle-stats|propagation")
            }
            guard let product = AblationRunFolder.AnalysisProductName(rawValue: productName) else {
                throw AblationMapCLI.UsageError(message: "\(productFlag) is replay, means, stats, puzzle-stats or propagation, got '\(productName)'")
            }
            guard let sitesText = values[sitesFlag] else {
                throw AblationMapCLI.UsageError(message: "\(analysisFlag) requires \(sitesFlag) <s1,s2,…>")
            }
            let sites = sitesText.split(separator: ",", omittingEmptySubsequences: false)
                .map { $0.trimmingCharacters(in: .whitespaces) }
            guard !sites.contains(where: \.isEmpty), Set(sites).count == sites.count else {
                throw AblationMapCLI.UsageError(message: "\(sitesFlag) holds an empty or repeated site")
            }
            let allowed = try allowedReadbackDifference(values[allowReadbackDifferenceFlag], product: product, sites: sites)
            command = .analysis(product, sites: sites, allowReadbackDifference: allowed)
        }
        guard let runPath = values[isIndex ? indexFlag : analysisFlag] else {
            throw AblationMapCLI.UsageError(message: "a run folder is required")
        }
        var options = Options(command: command, runPath: runPath, set: set)
        let propagationValues = [PropagationCLI.puzzlesFlag, AblationInterventionRun.chunkFlag].compactMap { values[$0] }
        if !propagationValues.isEmpty {
            guard case .analysis(.propagation, _, _) = command else {
                throw AblationMapCLI.UsageError(message: "\(PropagationCLI.puzzlesFlag) and \(AblationInterventionRun.chunkFlag) "
                    + "apply to \(productFlag) propagation only")
            }
        }
        if let text = values[PropagationCLI.puzzlesFlag] {
            guard let puzzles = Int(text), puzzles >= 1 else {
                throw AblationMapCLI.UsageError(message: "\(PropagationCLI.puzzlesFlag) takes a whole number ≥ 1, got '\(text)'")
            }
            options.propagationPuzzles = puzzles
        }
        if let text = values[AblationInterventionRun.chunkFlag] {
            guard let chunk = Int(text), (1...ProbeModelCLI.forwardChunkPositions).contains(chunk) else {
                throw AblationMapCLI.UsageError(message: "\(AblationInterventionRun.chunkFlag) takes 1…\(ProbeModelCLI.forwardChunkPositions), got '\(text)'")
            }
            options.chunkPositions = chunk
        }
        return options
    }

    /// `--ablation-allow-readback-difference`'s sites: `stats` only, each one
    /// of `sites`.
    static func allowedReadbackDifference(_ text: String?, product: AblationRunFolder.AnalysisProductName,
                                          sites: [String]) throws -> Set<String> {
        guard let text else { return [] }
        guard product == .stats || product == .puzzleStats || product == .propagation else {
            throw AblationMapCLI.UsageError(message: "\(allowReadbackDifferenceFlag) applies to \(productFlag) stats, puzzle-stats "
                + "or propagation only")
        }
        let allowed = Set(text.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) })
        guard !allowed.contains(""), allowed.isSubset(of: Set(sites)) else {
            throw AblationMapCLI.UsageError(message: "\(allowReadbackDifferenceFlag) names a site not in \(sitesFlag)")
        }
        return allowed
    }

    /// `--ablation-set`'s names, as the map takes them.
    static func bundledOrLarge(_ name: String) throws -> AblationMapCLI.PuzzleSet {
        switch name {
        case "large": return .large
        case "wide": return .wide
        case "200": return .set200
        default: throw AblationMapCLI.UsageError(message: "\(AblationMapCLI.setFlag) is large, wide or 200, got '\(name)'")
        }
    }

    /// The set a manifest's recorded source names.
    static func puzzleSet(recorded source: AblationRunFolder.SetSource) throws -> AblationMapCLI.PuzzleSet {
        switch source {
        case .file(let path): return .file(path)
        case .bundled(let name):
            guard name == ProbeModelCLI.ProbeSet.wide.rawValue || name == ProbeModelCLI.ProbeSet.set200.rawValue else {
                throw AblationMapCLI.UsageError(message: "the run records bundled set '\(name)', which this build does not have")
            }
            return try bundledOrLarge(name)
        }
    }

    /// Never returns when either command is on the command line.
    @MainActor
    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(indexFlag) || rawArgs.contains(analysisFlag) else { return }
        let options: Options
        do {
            options = try parseOptions(rawArgs)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage, loggerStarted: false)
        }
        run(options)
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

    // MARK: - Shared opening

    /// The run folder, locked, with its manifest and set.
    private struct OpenedRun {
        let folder: URL
        let lock: FileHandle
        let stored: AblationRunFolder.StoredRun
        let battery: ProbeModelCLI.ProbeBattery
        let setIdentity: AblationRunFolder.SetIdentity
        let setNotes: [String]
    }

    @MainActor
    private static func open(_ options: Options) -> OpenedRun {
        let folder = URL(fileURLWithPath: (options.runPath as NSString).expandingTildeInPath)
        let lock: FileHandle
        do {
            lock = try AblationRunFolder.lockExistingRun(folder)
        } catch {
            fail("error: \(folder.path): \(error.localizedDescription)", code: .folderUnusable)
        }
        let stored: AblationRunFolder.StoredRun
        do {
            let manifestURL = folder.appendingPathComponent("manifest.json")
            guard let object = try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any] else {
                fail("error: \(manifestURL.path) is not a manifest", code: .folderUnusable)
            }
            stored = try AblationRunFolder.StoredRun(manifest: object)
        } catch {
            fail("error: \(folder.path): \(error.localizedDescription)", code: .folderUnusable)
        }
        let set: AblationMapCLI.PuzzleSet
        do {
            if let given = options.set {
                set = given
            } else if let recordedSet = stored.manifest["set"] as? [String: Any],
                      let source = try AblationRunFolder.SetSource.recorded(in: recordedSet) {
                set = try puzzleSet(recorded: source)
            } else {
                fail("error: the run recorded no set source (made before it was recorded); give \(AblationMapCLI.setFlag) "
                     + "or \(ProbeModelCLI.setFileFlag)", code: .usage)
            }
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        let battery: ProbeModelCLI.ProbeBattery
        do {
            battery = try AblationMapCLI.openBattery(for: set)
        } catch {
            fail("error: puzzle set: \(error.localizedDescription)", code: .setUnusable)
        }
        let puzzles = AblationMapCLI.summaryPuzzles(battery.testSet.probes, metadata: battery.puzzleMetadata)
        let identity = AblationRunFolder.SetIdentity(
            id: battery.label, fingerprintSHA256: battery.testSet.fingerprintSHA256, puzzles: puzzles.count,
            breakdownFingerprintSHA256: AblationRunFolder.breakdownFingerprint(puzzles))
        let notes: [String]
        do {
            notes = try stored.requireSameSet(identity)
        } catch {
            fail("error: \(folder.path): \(error.localizedDescription)", code: .setUnusable)
        }
        for note in notes { say("note: \(note)") }
        return OpenedRun(folder: folder, lock: lock, stored: stored, battery: battery, setIdentity: identity, setNotes: notes)
    }

    @MainActor
    private static func run(_ options: Options) -> Never {
        SessionLogger.shared.start()
        let opened = open(options)
        switch options.command {
        case .index:
            index(opened)
        case .analysis(let product, let sites, let allowed):
            analysis(opened, product: product, siteNames: sites, allowReadbackDifference: allowed, options: options)
        }
        withExtendedLifetime(opened.lock) {}
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    // MARK: - Index

    @MainActor
    private static func index(_ opened: OpenedRun) {
        let probes = opened.battery.testSet.probes
        do {
            try AblationRunFolder.publishPuzzleIndex(
                AblationRunFolder.PuzzleIndex(probes: probes, metadata: opened.battery.puzzleMetadata, set: opened.setIdentity),
                runFolder: opened.folder)
        } catch {
            fail("error: puzzles.json: \(error.localizedDescription)", code: .folderUnusable)
        }
        let bitsURL = AblationRunIndex.bitsURL(opened.folder)
        var previous: AblationRunIndex?
        let previousIdentity: FileSafety.FileIdentity?
        do {
            previousIdentity = try FileSafety.existingItem(at: bitsURL)?.identity
            do {
                previous = try AblationRunIndex.read(runFolder: opened.folder)
            } catch {
                say("note: the existing index is unreadable (\(error.localizedDescription)); rebuilding every row")
            }
        } catch {
            fail("error: \(bitsURL.path): \(error.localizedDescription)", code: .folderUnusable)
        }
        let start = Date()
        do {
            let built = try AblationRunIndex.build(
                passesURL: opened.folder.appendingPathComponent("passes"), puzzles: probes.count,
                setFingerprintSHA256: opened.setIdentity.fingerprintSHA256, notes: opened.setNotes, previous: previous)
            let seconds = Date().timeIntervalSince(start)
            try built.index.publish(runFolder: opened.folder, previousIdentity: previousIdentity)
            say("indexed \(built.index.header.records.count) records (\(built.counts.read) read, \(built.counts.reused) reused) "
                + "in \(String(format: "%.1f", seconds)) s: \(built.index.rows.count) bytes of rows, \(bitsURL.path)")
        } catch {
            fail("error: indexing \(opened.folder.path): \(error.localizedDescription)", code: .folderUnusable)
        }
    }

    // MARK: - Analysis

    /// The run's model, loaded and checked against the manifest.
    private struct LoadedModel {
        let file: ModelCheckpointFile
        let identity: AblationRunFolder.ModelIdentity
        let sites: [AblationSite]
        let units: [AblationMapCLI.Unit]
    }

    @MainActor
    private static func loadModel(_ opened: OpenedRun) -> LoadedModel {
        guard let path = opened.stored.manifest["model_path"] as? String else {
            fail("error: the run's manifest names no model_path", code: .folderUnusable)
        }
        let url = URL(fileURLWithPath: path)
        do {
            let (file, identity) = try AblationRunFolder.loadModel(at: url)
            try opened.stored.requireSameModel(identity)
            let catalog = try ChessNetwork(arch: file.architecture, bnMode: .inference,
                                           initialization: .overwrittenByLoad, ablationSites: true)
            return LoadedModel(file: file, identity: identity, sites: catalog.ablationSites,
                               units: AblationMapCLI.everyUnit(of: catalog.ablationSites))
        } catch {
            fail("error: \(url.path): \(error.localizedDescription)", code: .modelUnusable)
        }
    }

    /// The sites a run's network for `site` was built with: the site alone
    /// for a per-site run; every site of the run for a schema-1 single-intact
    /// run, whose one intact pass (and every pass) ran on one network with
    /// all its masks (a mask set can move bf16 results with every unit kept).
    static func instrumentedSites(for site: AblationSiteID, run: AblationRunFolder.StoredRun) -> Set<String> {
        switch run.intactLayout {
        case .perSite: return [site.description]
        case .single: return Set(run.siteNames)
        }
    }

    /// A network built with `sites`' masks of the run's kind (a channel or,
    /// for an R6 map, a spatial select), holding the run's weights.
    private static func siteNetwork(_ model: LoadedModel, sites: Set<String>,
                                    intervention: AblationIntervention) throws -> ChessNetwork {
        let network = try ChessNetwork(arch: model.file.architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSites: true, ablationSiteFilter: sites, ablationIntervention: intervention)
        network.commandQueue.label = "AblationIndexCLI.network"
        let baseCount = network.trainableVariables.count + network.bnRunningStatsVariables.count
        guard model.file.weights.count >= baseCount else {
            throw AblationError.passFailed("the model holds \(model.file.weights.count) tensors, fewer than the network's \(baseCount)")
        }
        try runBlocking { try await network.loadWeights(Array(model.file.weights.prefix(baseCount))) }
        return network
    }

    @MainActor
    private static func analysis(_ opened: OpenedRun, product: AblationRunFolder.AnalysisProductName, siteNames: [String],
                                 allowReadbackDifference: Set<String>, options: Options) {
        let model = loadModel(opened)
        var sites: [AblationSiteID] = []
        for name in siteNames {
            guard let site = model.sites.first(where: { $0.id.description == name })?.id else {
                fail("error: \(sitesFlag): '\(name)' is not a site of this model", code: .usage)
            }
            guard opened.stored.siteNames.contains(name) else {
                fail("error: \(sitesFlag): the run did not map site '\(name)'", code: .usage)
            }
            sites.append(site)
        }
        let replays = replayCheck(opened, model: model, sites: sites)
        let refused = replays.filter { !$0.accepted }.map(\.site)
        if product == .means, refused.isEmpty {
            regenerateMeans(opened, model: model, sites: sites)
        }
        if product == .stats, refused.isEmpty {
            statistics(opened, model: model, sites: sites, allowReadbackDifference: allowReadbackDifference)
        }
        if product == .puzzleStats, refused.isEmpty {
            puzzleSetStatistics(opened, model: model, sites: sites, allowReadbackDifference: allowReadbackDifference)
        }
        if product == .propagation, refused.isEmpty {
            propagation(opened, model: model, sites: sites, allowDifference: allowReadbackDifference, options: options)
        }
        guard refused.isEmpty else {
            fail("error: the replay check refused \(refused.joined(separator: ", ")): this build does not reproduce the "
                 + "map there (more than one puzzle in a thousand changes solved); no product was made from it",
                 code: .replayRefused)
        }
    }

    /// Re-runs each site's intact pass and three stored unit passes (zero,
    /// or mean on a mean-only map; `replayPasses`),
    /// compares them with the stored rows, and records the result in the
    /// `replay` product (refusals included).
    @MainActor
    private static func replayCheck(_ opened: OpenedRun, model: LoadedModel,
                                    sites: [AblationSiteID]) -> [AblationRunFolder.SiteReplay] {
        let probes = opened.battery.testSet.probes
        let classes = model.file.architecture.valueHeadClasses
        let encoding = model.file.architecture.inputEncoding
        let boards = probes.map { BoardEncoder.encode($0.state, encoding: encoding) }
        let passesURL = opened.folder.appendingPathComponent("passes")
        var results: [AblationRunFolder.SiteReplay] = []
        for site in sites {
            do {
                let network = try siteNetwork(model, sites: instrumentedSites(for: site, run: opened.stored),
                                              intervention: opened.stored.intervention)
                // The run's own chunk: bf16 results can depend on the batch's shape.
                let chunk = opened.stored.chunkPositions
                guard let siteRecord = network.ablationSites.first(where: { $0.id == site }) else {
                    throw AblationError.passFailed("site \(site) was not built")
                }
                let intactName: String
                switch opened.stored.intactLayout {
                case .single: intactName = AblationRunFolder.singleIntactRecordURL(passesURL).lastPathComponent
                case .perSite: intactName = AblationRunFolder.intactRecordURL(passesURL, site: site.description).lastPathComponent
                }
                var comparisons: [AblationRunFolder.ReplayComparison] = []
                let storedIntact = try AblationPassRecord.read(at: passesURL.appendingPathComponent(intactName),
                                                               rows: probes.count, classes: classes)
                let intact = try AblationMapCLI.runPass(network: network, probes: probes, boards: boards, feeds: [:],
                                                        classes: classes, chunk: chunk)
                comparisons.append(try .compare(record: intactName, stored: storedIntact, replayed: intact))
                guard let replayed = AblationRunFolder.replayPasses(site: site, all: model.units, passesURL: passesURL,
                                                                    run: opened.stored) else {
                    throw AblationError.passFailed("\(site) holds no stored pass this build can replay (no zero pass, and "
                        + "no mean pass with the run's own means)")
                }
                let means = replayed.method == .mean
                    ? try AblationRunFolder.readableMeans(site: site, runFolder: opened.folder, run: opened.stored).0 : nil
                for unit in replayed.units {
                    let url = AblationRunFolder.recordURL(passesURL, unit: unit.name, method: replayed.method)
                    let stored = try AblationPassRecord.read(at: url, rows: probes.count, classes: classes)
                    let feed = try AblationMapCLI.passFeed(for: unit, method: replayed.method, site: siteRecord, means: means,
                                                           encoding: encoding)
                    let replayed = try AblationMapCLI.runPass(
                        network: network, probes: probes, boards: boards, feeds: [site: feed], classes: classes,
                        reference: intact, chunk: chunk)
                    comparisons.append(try .compare(record: url.lastPathComponent, stored: stored, replayed: replayed))
                }
                let replay = AblationRunFolder.SiteReplay(site: site.description, build: BuildInfo.buildNumber,
                                                          git: BuildInfo.gitHash, passes: comparisons)
                for comparison in comparisons {
                    say("replay \(site) \(comparison.record): \(comparison.solveDifferences) of \(comparison.puzzles) puzzles "
                        + "change solved, max |ΔNLL| \(String(format: "%.3g", comparison.maxNLLDifference))"
                        + (comparison.withinTolerance ? "" : " (outside tolerance)"))
                }
                results.append(replay)
            } catch {
                fail("error: replay of \(site): \(error.localizedDescription)", code: .passFailed)
            }
        }
        do {
            let url = AblationRunFolder.analysisManifestURL(opened.folder, product: .replay)
            let previousIdentity = try FileSafety.existingItem(at: url)?.identity
            let previous = try AblationRunFolder.analysisProduct(
                named: .replay, schema: AblationRunFolder.ReplayPayload.schema, payload: AblationRunFolder.ReplayPayload.self,
                runFolder: opened.folder, run: opened.stored)
            let payload = (previous?.payload ?? AblationRunFolder.ReplayPayload(sites: [])).merging(results)
            try AblationRunFolder.publishAnalysisProduct(
                makeProduct(.replay, schema: AblationRunFolder.ReplayPayload.schema, opened: opened, model: model,
                            sites: payload.sites.map(\.site), payload: payload),
                name: .replay, runFolder: opened.folder, previousIdentity: previousIdentity)
        } catch {
            fail("error: recording the replay check: \(error.localizedDescription)", code: .folderUnusable)
        }
        return results
    }

    private static func makeProduct<Payload>(_ name: AblationRunFolder.AnalysisProductName, schema: Int, opened: OpenedRun,
                                             model: LoadedModel, sites: [String],
                                             payload: Payload) -> AblationRunFolder.AnalysisProduct<Payload> {
        AblationRunFolder.AnalysisProduct(
            product: name.rawValue, schema: schema, build: BuildInfo.buildNumber, git: BuildInfo.gitHash,
            modelID: model.identity.modelID, modelFileSHA256: model.identity.fileSHA256,
            modelContentSHA256: model.identity.contentSHA256, setFingerprintSHA256: opened.setIdentity.fingerprintSHA256,
            sites: sites, payload: payload)
    }

    /// Rebuilds the run's reference sample from its recipe, reduces each
    /// site's means on it and compares them with the legacy arrays, then
    /// writes each site's `SiteMeans` under a name unique to this build and
    /// sample (`means.<site>.b<build>.<digest12>.json`) and last the manifest
    /// naming them: a failure before the manifest leaves the published
    /// product exactly as it was.
    @MainActor
    private static func regenerateMeans(_ opened: OpenedRun, model: LoadedModel, sites: [AblationSiteID]) {
        for site in sites where !site.allowsMeanAblation {
            fail("error: \(site) has no means (\(site.meanRefusal ?? ""))", code: .usage)
        }
        let manifestURL = AblationRunFolder.analysisManifestURL(opened.folder, product: .means)
        let previousIdentity: FileSafety.FileIdentity?
        let previous: AblationRunFolder.AnalysisProduct<AblationRunFolder.MeansPayload>?
        do {
            previousIdentity = try FileSafety.existingItem(at: manifestURL)?.identity
            previous = try AblationRunFolder.analysisProduct(
                named: .means, schema: AblationRunFolder.MeansPayload.schema, payload: AblationRunFolder.MeansPayload.self,
                runFolder: opened.folder, run: opened.stored)
        } catch {
            fail("error: the existing means product: \(error.localizedDescription)", code: .folderUnusable)
        }
        let encoding = model.file.architecture.inputEncoding
        let (recipe, sample, digest) = referenceSample(opened, encoding: encoding)
        var computed: [(site: AblationSiteID, means: AblationRunFolder.SiteMeans,
                        legacy: AblationRunFolder.MeansComparison?)] = []
        for site in sites {
            do {
                // Means are the intact tensor's sums: any select network reads them.
                let network = try siteNetwork(model, sites: [site.description], intervention: opened.stored.intervention)
                // The run's own site-sum chunk (a pilot rung's may be below 2,048).
                guard let values = try AblationMapCLI.collectMeans(network: network, sample: sample, encoding: encoding,
                                                                   chunk: opened.stored.meansChunkPositions)[site] else {
                    throw AblationError.passFailed("no means for site \(site)")
                }
                let legacy = try AblationRunFolder.legacyMeans(runFolder: opened.folder, site: site.description)
                    .map { try AblationRunFolder.MeansComparison.compare(regenerated: values, legacy: $0) }
                if let legacy {
                    say("means \(site): max |Δ| from the legacy array \(String(format: "%.3g", legacy.maxAbsDifference)) "
                        + "(threshold \(String(format: "%.3g", legacy.threshold)))"
                        + (legacy.reproduced ? "" : " — the recipe did not reproduce the legacy means; the regenerated ones are used"))
                } else {
                    say("means \(site): the run holds no legacy array for it")
                }
                computed.append((site, AblationRunFolder.SiteMeans(
                    site: site.description, referencePositionsSHA256: digest, modelFileSHA256: model.identity.fileSHA256,
                    values: values), legacy))
            } catch {
                fail("error: means of \(site): \(error.localizedDescription)", code: .passFailed)
            }
        }
        do {
            try AblationRunFolder.publishAnalysisFolder(opened.folder, product: .means)
            let folder = AblationRunFolder.analysisFolderURL(opened.folder, product: .means)
            var regenerated: [AblationRunFolder.SiteMeansRegeneration] = []
            for item in computed {
                // Named by its own bytes (as the stats and propagation
                // children are), so a regeneration never replaces the file an
                // existing manifest names: an interrupted one leaves the
                // published generation readable.
                let data = try JSONEncoder().encode(item.means)
                let name = "means.\(item.site).b\(BuildInfo.buildNumber)."
                    + "\(AblationRunFolder.hex(SHA256.hash(data: data)).prefix(12)).json"
                try AblationRunFolder.publishImmutableChild(data, at: folder.appendingPathComponent(name))
                regenerated.append(AblationRunFolder.SiteMeansRegeneration(
                    site: item.site.description, file: name, build: BuildInfo.buildNumber, git: BuildInfo.gitHash,
                    legacy: item.legacy))
            }
            let fresh = AblationRunFolder.MeansPayload(corpusID: recipe.corpusID, positions: recipe.positions,
                                                       sampleSeed: String(recipe.sampleSeed), positionsSHA256: digest, sites: [])
            // Earlier sites stay only when they were reduced over the same
            // positions by the same model file: a schema-1 run accepts a
            // header-only edit of its model (same weights, another file
            // hash), and a kept site's file would then name the old file hash
            // under a manifest naming the new one, refused by every read.
            let base = previous.flatMap { product in
                product.modelFileSHA256 == model.identity.fileSHA256 && product.payload.positionsSHA256 == digest
                    ? product.payload : nil
            } ?? fresh
            let payload = base.merging(regenerated)
            let dropped = AblationRunFolder.droppedSites(previous: previous?.payload.sites.map(\.site) ?? [],
                                                         next: payload.sites.map(\.site))
            if !dropped.isEmpty {
                say("note: the means product no longer lists \(dropped.joined(separator: ", ")): reduced over another sample "
                    + "or model file than this generation's")
            }
            try AblationRunFolder.publishAnalysisProduct(
                makeProduct(.means, schema: AblationRunFolder.MeansPayload.schema, opened: opened, model: model,
                            sites: payload.sites.map(\.site), payload: payload),
                name: .means, runFolder: opened.folder, previousIdentity: previousIdentity)
        } catch {
            fail("error: recording the means: \(error.localizedDescription)", code: .folderUnusable)
        }
    }

    /// R7's statistics per unit of `sites` over the run's regenerated
    /// reference sample, through one readback network per site whose outputs
    /// must agree with production on the run's set; each site's file is
    /// published, then the manifest naming them.
    @MainActor
    private static func statistics(_ opened: OpenedRun, model: LoadedModel, sites: [AblationSiteID],
                                   allowReadbackDifference: Set<String>) {
        let manifestURL = AblationRunFolder.analysisManifestURL(opened.folder, product: .stats)
        let previousIdentity: FileSafety.FileIdentity?
        let previous: AblationRunFolder.AnalysisProduct<AblationRunFolder.StatsPayload>?
        do {
            previousIdentity = try FileSafety.existingItem(at: manifestURL)?.identity
            previous = try AblationRunFolder.analysisProduct(
                named: .stats, schema: AblationRunFolder.StatsPayload.schema, payload: AblationRunFolder.StatsPayload.self,
                runFolder: opened.folder, run: opened.stored)
        } catch {
            fail("error: the existing stats product: \(error.localizedDescription)", code: .folderUnusable)
        }
        let encoding = model.file.architecture.inputEncoding
        let (recipe, sample, digest) = referenceSample(opened, encoding: encoding)
        let sampleRef = AblationSiteStatistics.Sample(corpusID: recipe.corpusID, positions: sample.count, positionsSHA256: digest)
        let files = siteStatisticsFiles(opened, model: model, sites: sites, allowReadbackDifference: allowReadbackDifference,
                                        positions: sample.positions.map { ($0.state, $0.history) }, sample: sampleRef)
        do {
            let written = try publishStatisticsChildren(files, opened: opened, product: .stats)
            // A product made from another file of the same schema-1 identity
            // (same model ID and data-region hash) is not extended.
            let kept = previous.flatMap { $0.modelFileSHA256 == model.identity.fileSHA256 ? $0.payload : nil }
            let base = kept ?? AblationRunFolder.StatsPayload(sample: nil, sites: [], quietMatches: [])
            let payload = base.merging(sites: written, sample: sampleRef)
            let dropped = AblationRunFolder.droppedSites(previous: previous?.payload.sites.map(\.site) ?? [],
                                                         next: payload.sites.map(\.site))
                + AblationRunFolder.droppedSites(previous: previous?.payload.quietMatches.map { "\($0.site) (quiet matches)" } ?? [],
                                                 next: payload.quietMatches.map { "\($0.site) (quiet matches)" })
            if !dropped.isEmpty {
                say("note: the stats product no longer lists \(dropped.joined(separator: ", ")): taken over another sample "
                    + "or model file than this generation's")
            }
            try AblationRunFolder.publishAnalysisProduct(
                makeProduct(.stats, schema: AblationRunFolder.StatsPayload.schema, opened: opened, model: model,
                            sites: payload.allSites, payload: payload),
                name: .stats, runFolder: opened.folder, previousIdentity: previousIdentity)
            say("wrote \(written.count) statistics files to \(AblationRunFolder.analysisFolderURL(opened.folder, product: .stats).path)")
        } catch {
            fail("error: recording the statistics: \(error.localizedDescription)", code: .folderUnusable)
        }
    }

    /// R7's statistics per unit of `sites` over the run's own puzzle set
    /// (`AblationSiteStatistics.puzzleSetRows`: each puzzle encoded as the
    /// map encodes it), through the same readback networks, agreement check
    /// and moments as the reference sample's; published as the
    /// `puzzle-stats` product.
    @MainActor
    private static func puzzleSetStatistics(_ opened: OpenedRun, model: LoadedModel, sites: [AblationSiteID],
                                            allowReadbackDifference: Set<String>) {
        let manifestURL = AblationRunFolder.analysisManifestURL(opened.folder, product: .puzzleStats)
        let previousIdentity: FileSafety.FileIdentity?
        let previous: AblationRunFolder.AnalysisProduct<AblationRunFolder.PuzzleStatsPayload>?
        do {
            previousIdentity = try FileSafety.existingItem(at: manifestURL)?.identity
            previous = try AblationRunFolder.analysisProduct(
                named: .puzzleStats, schema: AblationRunFolder.PuzzleStatsPayload.schema,
                payload: AblationRunFolder.PuzzleStatsPayload.self, runFolder: opened.folder, run: opened.stored)
        } catch {
            fail("error: the existing puzzle-stats product: \(error.localizedDescription)", code: .folderUnusable)
        }
        let rows = AblationSiteStatistics.puzzleSetRows(probes: opened.battery.testSet.probes,
                                                        setFingerprintSHA256: opened.setIdentity.fingerprintSHA256,
                                                        encoding: model.file.architecture.inputEncoding)
        let files = siteStatisticsFiles(opened, model: model, sites: sites, allowReadbackDifference: allowReadbackDifference,
                                        positions: rows.positions, sample: rows.sample)
        do {
            let written = try publishStatisticsChildren(files, opened: opened, product: .puzzleStats)
            let kept = previous.flatMap { $0.modelFileSHA256 == model.identity.fileSHA256 ? $0.payload : nil }
            let payload = kept?.merging(sites: written, sample: rows.sample)
                ?? AblationRunFolder.PuzzleStatsPayload(sample: rows.sample, sites: written)
            let dropped = AblationRunFolder.droppedSites(previous: previous?.payload.sites.map(\.site) ?? [],
                                                         next: payload.sites.map(\.site))
            if !dropped.isEmpty {
                say("note: the puzzle-stats product no longer lists \(dropped.joined(separator: ", ")): taken over other "
                    + "rows or another model file than this generation's")
            }
            try AblationRunFolder.publishAnalysisProduct(
                makeProduct(.puzzleStats, schema: AblationRunFolder.PuzzleStatsPayload.schema, opened: opened, model: model,
                            sites: payload.sites.map(\.site), payload: payload),
                name: .puzzleStats, runFolder: opened.folder, previousIdentity: previousIdentity)
            say("wrote \(written.count) puzzle-set statistics files to "
                + AblationRunFolder.analysisFolderURL(opened.folder, product: .puzzleStats).path)
        } catch {
            fail("error: recording the puzzle-set statistics: \(error.localizedDescription)", code: .folderUnusable)
        }
    }

    /// Each site's R7 statistics file over `positions` (described by
    /// `sample`): one readback network per site, each checked against
    /// production on the run's set first (exits when one disagrees beyond
    /// what `allowReadbackDifference` allows).
    @MainActor
    private static func siteStatisticsFiles(_ opened: OpenedRun, model: LoadedModel, sites: [AblationSiteID],
                                            allowReadbackDifference: Set<String>,
                                            positions: [(state: GameState, history: [GameState])],
                                            sample: AblationSiteStatistics.Sample) -> [AblationSiteStatistics] {
        let chunk = ActivationStatsRun.defaultChunkPositions
        do {
            let networks = try ActivationReadbackNetworks(file: model.file, sites: sites.map(\.description),
                                                          label: "AblationIndexCLI.readback")
            let agreements = try networks.agreements(battery: opened.battery, chunk: chunk,
                                                     allowingDifferenceAt: allowReadbackDifference) { agreement in
                say("stats readback network \(agreement.sites.joined(separator: ",")): \(agreement.solveDifferences) of "
                    + "\(agreement.puzzles) puzzles change solved against production, max |ΔNLL| "
                    + String(format: "%.3g", agreement.maxNLLDifference)
                    + (agreement.differenceAllowed ? " (outside tolerance; allowed by name)" : ""))
            }
            let refused = agreements.filter { !$0.accepted }.flatMap(\.sites)
            guard refused.isEmpty else {
                fail("error: the readback networks of \(refused.joined(separator: ", ")) differ from production on more "
                     + "than one puzzle in a thousand; no statistics were written", code: .readbackDisagrees)
            }
            let start = Date()
            let files = try AblationSiteStatistics.make(
                networks: networks, modelFileSHA256: model.identity.fileSHA256, positions: positions, sample: sample,
                agreements: agreements, chunk: chunk)
            say(String(format: "statistics of %d sites over %@ in %.1f s", files.count, sample.rowsDescription,
                       Date().timeIntervalSince(start)))
            return files
        } catch {
            fail("error: statistics: \(error.localizedDescription)", code: .passFailed)
        }
    }

    /// Publishes each file as an immutable child of `product`'s folder, named
    /// by its own bytes' SHA-256 (`StatsChildName`): the manifest, written
    /// last, names exactly the files of one generation, an earlier
    /// generation's files stay as they were until it does, and every reader
    /// checks a file's bytes against its name.
    private static func publishStatisticsChildren(_ files: [AblationSiteStatistics], opened: OpenedRun,
                                                  product: AblationRunFolder.AnalysisProductName) throws
        -> [AblationRunFolder.StatsPayload.SiteFile] {
        try AblationRunFolder.publishAnalysisFolder(opened.folder, product: product)
        let folder = AblationRunFolder.analysisFolderURL(opened.folder, product: product)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var written: [AblationRunFolder.StatsPayload.SiteFile] = []
        for file in files {
            let data = try encoder.encode(file)
            let name = AblationRunFolder.StatsChildName.fileName(site: file.site, kind: .statistics, contents: data)
            try AblationRunFolder.publishImmutableChild(data, at: folder.appendingPathComponent(name))
            written.append(.init(site: file.site, file: name, build: BuildInfo.buildNumber))
        }
        return written
    }

    /// R8 (`PropagationCLI`) for `sites`, on the run's own model and set.
    @MainActor
    private static func propagation(_ opened: OpenedRun, model: LoadedModel, sites: [AblationSiteID], allowDifference: Set<String>,
                                    options: Options) {
        let probes = opened.battery.testSet.probes
        let puzzles = options.propagationPuzzles
        guard puzzles <= probes.count else {
            fail("error: \(PropagationCLI.puzzlesFlag) \(puzzles) exceeds the set's \(probes.count) puzzles", code: .usage)
        }
        let summaryPuzzles = AblationMapCLI.summaryPuzzles(probes, metadata: opened.battery.puzzleMetadata)
        let request = PropagationCLI.Request(
            runFolder: opened.folder, stored: opened.stored, probes: probes, categories: summaryPuzzles.map(\.category),
            file: model.file, modelFileSHA256: model.identity.fileSHA256, catalog: model.sites, units: model.units,
            sites: sites, allowDifference: allowDifference, puzzles: puzzles,
            chunkPositions: options.chunkPositions ?? min(puzzles, AblationPropagation.defaultChunkPositions))
        do {
            try PropagationCLI.run(request, makeProduct: { payload in
                makeProduct(.propagation, schema: AblationRunFolder.PropagationPayload.schema, opened: opened, model: model,
                            sites: payload.sites.map(\.site), payload: payload)
            }, say: say)
        } catch let disagreement as PropagationCLI.NetworkDisagrees {
            fail("error: propagation: \(disagreement.localizedDescription)", code: .readbackDisagrees)
        } catch {
            fail("error: propagation: \(error.localizedDescription)", code: .passFailed)
        }
    }

    /// The run's reference sample rebuilt from its recipe: the corpus by its
    /// id, else at its recorded path (the opened corpus must have the
    /// recorded id), the recorded count, and — when the run recorded them
    /// (schema 2) — its encoding and positions digest.
    @MainActor
    private static func referenceSample(_ opened: OpenedRun, encoding: InputEncoding)
        -> (AblationRunFolder.ReferenceRecipe, EngramAnalysisPositions, String) {
        do {
            guard let recipe = try AblationRunFolder.ReferenceRecipe.recorded(runFolder: opened.folder,
                                                                               manifest: opened.stored.manifest) else {
                fail("error: the run recorded no reference sample (a zero-only run)", code: .referenceUnusable)
            }
            guard let directory = DrewsChessMachineApp.resolveCorpusDirectory(recipe.corpusID)
                    ?? recipe.corpusPath.flatMap({ DrewsChessMachineApp.resolveCorpusDirectory($0) }) else {
                fail("error: corpus \(recipe.corpusID) is neither under \(CorpusPaths.corporaDir.path) nor at its recorded path",
                     code: .referenceUnusable)
            }
            let sample = try EngramAnalysisPositions.corpus(directory: directory, requested: recipe.positions,
                                                            sampleSeed: recipe.sampleSeed)
            guard case .corpus(let id, _) = sample.source, id == recipe.corpusID else {
                fail("error: \(directory.path) holds another corpus than the recipe's \(recipe.corpusID)", code: .referenceUnusable)
            }
            guard sample.count == recipe.positions else {
                fail("error: the corpus gives \(sample.count) positions, the recipe \(recipe.positions)", code: .referenceUnusable)
            }
            if let recorded = recipe.encoding, recorded != encoding {
                fail("error: the recipe was encoded as \(recorded.rawValue), the model reads \(encoding.rawValue)",
                     code: .referenceUnusable)
            }
            let digest = AblationRunFolder.referenceIdentity(sample, encoding: encoding,
                                                             chunkPositions: AblationMapCLI.referenceChunkPositions).positionsSHA256
            if let recorded = recipe.positionsSHA256, recorded != digest {
                fail("error: the rebuilt sample's digest \(digest) differs from the recorded \(recorded)", code: .referenceUnusable)
            }
            return (recipe, sample, digest)
        } catch {
            fail("error: reference sample: \(error.localizedDescription)", code: .referenceUnusable)
        }
    }
}
