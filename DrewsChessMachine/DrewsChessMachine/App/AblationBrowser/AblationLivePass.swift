import Foundation

/// The browser's on-demand live pass (`NETWORK_ABLATION_MAP_PLAN.md`
/// "Puzzles"; `NETWORK_INSIGHT_PLAN.md` phase 2): one puzzle outside a pass's
/// exemplars, through the run's own model, intact and with the pass's unit
/// removed, scored by the probe's scorer (`AblationPassRecord.append`, which
/// calls `buildProbeResult`, the one `--probe-model` uses).
///
/// It loads the run's model only when the file at the manifest's path is
/// still the run's (`StoredRun.requireSameModel`: the whole file's SHA-256 on
/// a schema-2 run, the content hash and model ID on a schema-1 run), and
/// refuses otherwise: top moves of another model would be shown as the run's.
/// A build other than the run's is allowed and named (its graph may differ in
/// the last bits). The puzzle is rebuilt from the run's `puzzles.json` (its
/// set-file FEN and accepted moves), the way the set parser builds it.
///
/// Mean ablation needs means this build can read: the run's own
/// `passes/means.<site>.json` (schema 2) or the means product's regenerated
/// means (`analysis/means/`). A schema-1 run's legacy arrays are never read.
///
/// GPU work: each call builds the site's network once (kept for the next
/// puzzle of the same site) and runs two batches of one position. Calls run
/// one at a time on `queue`, off the main actor and the cooperative pool.
final class AblationLivePass: @unchecked Sendable {
    /// A network built with one site set's masks, weights loaded, and the
    /// unit's site in it.
    private struct SiteNetwork {
        let sites: Set<String>
        let network: ChessNetwork
        let site: AblationSite
    }

    // State below is touched only on `queue`.
    private var siteNetwork: SiteNetwork?
    private var model: (file: ModelCheckpointFile, run: AblationRunFolder.StoredRun, units: [AblationMapCLI.Unit])?

    let runFolder: URL
    private let queue = DispatchQueue(label: "AblationLivePass", qos: .userInitiated)

    init(runFolder: URL) {
        self.runFolder = runFolder
    }

    struct Moves: Sendable, Equatable {
        let rank: Int
        let solved: Bool
        let nll: Float
        let top: [AblationExemplar.TopMove]
    }

    struct Result: Sendable, Equatable {
        let puzzleIndex: Int
        let passID: String
        let intact: Moves
        let ablated: Moves
        /// The run's build when this build differs, or nil.
        let runBuildDiffers: Int?
        /// Where the live intact result differs from the run's stored intact
        /// row (a batch of one may round differently from the run's chunks),
        /// or nil when they agree.
        let intactDifference: String?
        let meansSource: String?
        /// This build has not replayed the site against the run (F0b), or nil.
        let replayNote: String?
    }

    enum LivePassError: Error, LocalizedError {
        case refused(String)

        var errorDescription: String? {
            switch self {
            case .refused(let reason): return "live pass refused: \(reason)"
            }
        }
    }

    /// Scores `puzzle` intact and with `unitName` removed by `method`, on
    /// `queue`; `completion` runs on the main actor.
    func score(puzzle: AblationRunFolder.IndexedPuzzle, unitName: String, method: AblationMapCLI.Method,
               completion: @escaping @MainActor @Sendable (Swift.Result<Result, Error>) -> Void) {
        queue.async { [self] in
            let outcome = Swift.Result { try self.scoreOnQueue(puzzle: puzzle, unitName: unitName, method: method) }
            Task { @MainActor in completion(outcome) }
        }
    }

    /// The run's model, loaded once, refused unless it is the run's.
    static func loadRunModel(runFolder: URL) throws -> (file: ModelCheckpointFile, run: AblationRunFolder.StoredRun) {
        let run = try AblationRunFolder.readStoredRun(runFolder)
        guard let path = run.manifest["model_path"] as? String else { throw AblationRunFolder.FolderError.manifest("no model_path") }
        let url = URL(fileURLWithPath: path)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw LivePassError.refused("the run's model file \(url.path) is missing; only recorded results can be shown")
        }
        let (file, identity) = try AblationRunFolder.loadModel(at: url)
        do {
            try run.requireSameModel(identity)
        } catch {
            throw LivePassError.refused("\(url.path) is no longer the run's model (\(error.localizedDescription))")
        }
        return (file, run)
    }

    /// The probe `puzzle` was scored as: its set-file FEN and accepted
    /// moves, parsed as `LichessProbeData.parseProbeSet` parses them.
    static func probe(_ puzzle: AblationRunFolder.IndexedPuzzle) throws -> TacticalProbe {
        let state = try FENParser.parse(puzzle.fen)
        var acceptable: Set<ChessMove> = []
        for uci in puzzle.accepted {
            guard let move = LichessProbeData.parseUCI(uci) else {
                throw LivePassError.refused("puzzle \(puzzle.name): bad move \(uci)")
            }
            acceptable.insert(move)
        }
        guard let category = ProbeCategory(rawValue: puzzle.category) else {
            throw LivePassError.refused("puzzle \(puzzle.name): unknown category \(puzzle.category)")
        }
        return TacticalProbe(name: puzzle.name, shortDescription: puzzle.category, category: category, state: state,
                             acceptable: acceptable)
    }

    private func scoreOnQueue(puzzle: AblationRunFolder.IndexedPuzzle, unitName: String,
                              method: AblationMapCLI.Method) throws -> Result {
        if model == nil {
            let (file, run) = try Self.loadRunModel(runFolder: runFolder)
            // Every site, to find units by name; never run, so no weights.
            let catalog = try ChessNetwork(arch: file.architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                           ablationSites: true)
            model = (file, run, AblationMapCLI.everyUnit(of: catalog.ablationSites))
        }
        guard let loaded = model else { throw LivePassError.refused("the run's model did not load") }
        let (file, run, units) = loaded
        guard let unit = units.first(where: { $0.name == unitName }) else {
            throw LivePassError.refused("the model has no unit \(unitName)")
        }
        if method == .mean, let refusal = unit.meanRefusal {
            throw LivePassError.refused("\(unitName) is zero ablation only (\(refusal))")
        }
        let (network, site) = try network(for: unit.site, sites: AblationIndexCLI.instrumentedSites(for: unit.site, run: run),
                                          intervention: run.intervention, file: file)
        let (means, meansSource) = method == .mean ? try siteMeans(site: unit.site, run: run) : (nil, nil)
        let feed = try AblationMapCLI.passFeed(for: unit, method: method, site: site, means: means,
                                               encoding: file.architecture.inputEncoding)
        let probe = try Self.probe(puzzle)
        let board = BoardEncoder.encode(probe.state, encoding: file.architecture.inputEncoding)
        let classes = file.architecture.valueHeadClasses
        let intact = try AblationMapCLI.runPassWithTopMoves(network: network, probes: [probe], boards: [board], feeds: [:],
                                                            classes: classes)
        let ablated = try AblationMapCLI.runPassWithTopMoves(network: network, probes: [probe], boards: [board],
                                                             feeds: [unit.site: feed], classes: classes, reference: intact.record)
        func moves(_ pass: (record: AblationPassRecord, top: [[AblationExemplar.TopMove]])) -> Moves {
            Moves(rank: Int(pass.record.rank[0]), solved: pass.record.solved[0] == 1, nll: pass.record.nll[0], top: pass.top[0])
        }
        let runBuild = run.manifest["build"] as? Int
        return Result(puzzleIndex: puzzle.index, passID: "\(unitName).\(method.rawValue)", intact: moves(intact),
                      ablated: moves(ablated), runBuildDiffers: runBuild == BuildInfo.buildNumber ? nil : runBuild,
                      intactDifference: try storedIntactDifference(puzzle: puzzle.index, site: unit.site, run: run,
                                                                   live: intact.record),
                      meansSource: meansSource, replayNote: try replayNote(site: unit.site, run: run))
    }

    /// The network the run measured `siteID` on: built with the masks of
    /// `sites` (`AblationIndexCLI.instrumentedSites`: the site alone on a
    /// per-site run, every site of a schema-1 single-intact run, whose passes
    /// all ran on one network — a mask set can move bf16 results with every
    /// unit kept). Kept until another site set is needed.
    private func network(for siteID: AblationSiteID, sites: Set<String>, intervention: AblationIntervention,
                         file: ModelCheckpointFile) throws -> (ChessNetwork, AblationSite) {
        if let siteNetwork, siteNetwork.sites == sites, siteNetwork.site.id == siteID {
            return (siteNetwork.network, siteNetwork.site)
        }
        if let siteNetwork, siteNetwork.sites == sites,
           let site = siteNetwork.network.ablationSites.first(where: { $0.id == siteID }) {
            self.siteNetwork = SiteNetwork(sites: sites, network: siteNetwork.network, site: site)
            return (siteNetwork.network, site)
        }
        let network = try ChessNetwork(arch: file.architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSites: true, ablationSiteFilter: sites, ablationIntervention: intervention)
        network.commandQueue.label = "AblationLivePass.network"
        let baseCount = network.trainableVariables.count + network.bnRunningStatsVariables.count
        guard file.weights.count >= baseCount else {
            throw LivePassError.refused("the model holds \(file.weights.count) tensors, fewer than the network's \(baseCount)")
        }
        try runBlocking { try await network.loadWeights(Array(file.weights.prefix(baseCount))) }
        guard let site = network.ablationSites.first(where: { $0.id == siteID }) else {
            throw LivePassError.refused("site \(siteID) was not built")
        }
        siteNetwork = SiteNetwork(sites: sites, network: network, site: site)
        return (network, site)
    }

    /// When this build is not the run's: whether it has replayed `site`
    /// and matched the stored passes (F0b's replay product), or a note
    /// saying it has not (nil when the build is the run's or the replay
    /// accepted it).
    private func replayNote(site: AblationSiteID, run: AblationRunFolder.StoredRun) throws -> String? {
        guard run.manifest["build"] as? Int != BuildInfo.buildNumber else { return nil }
        let replay = try AblationRunFolder.analysisProduct(
            named: .replay, schema: AblationRunFolder.ReplayPayload.schema, payload: AblationRunFolder.ReplayPayload.self,
            runFolder: runFolder, run: run)
        if replay?.payload.accepts(site: site.description, build: BuildInfo.buildNumber) == true { return nil }
        return "build \(BuildInfo.buildNumber) has not replayed \(site) against the run's records "
            + "(--ablation-analysis --ablation-product replay); its moves may differ from the run's in the last bits"
    }

    /// Means this build can read for `site`, and where they came from.
    private func siteMeans(site: AblationSiteID, run: AblationRunFolder.StoredRun) throws -> ([Float], String) {
        if run.schema == AblationRunFolder.currentSchema {
            guard let reference = run.manifest["reference_sample"] as? [String: Any],
                  let digest = reference["positions_sha256"] as? String,
                  let modelSHA = run.manifest["model_file_sha256"] as? String else {
                throw LivePassError.refused("the run recorded no reference sample: mean ablation cannot be rebuilt")
            }
            let means = try AblationRunFolder.SiteMeans.read(
                at: AblationRunFolder.meansURL(runFolder.appendingPathComponent("passes"), site: site.description),
                site: site.description, referencePositionsSHA256: digest, modelFileSHA256: modelSHA)
            return (means.values, "the run's means")
        }
        guard let product = try AblationRunFolder.analysisProduct(
            named: .means, schema: AblationRunFolder.MeansPayload.schema, payload: AblationRunFolder.MeansPayload.self,
            runFolder: runFolder, run: run),
              let entry = product.payload.sites.first(where: { $0.site == site.description }) else {
            throw LivePassError.refused("the run (schema 1) has no readable means for \(site) (its legacy arrays are never "
                + "read; run --ablation-analysis --ablation-product means)")
        }
        let means = try AblationRunFolder.SiteMeans.read(
            at: AblationRunFolder.analysisFolderURL(runFolder, product: .means).appendingPathComponent(entry.file),
            site: site.description, referencePositionsSHA256: product.payload.positionsSHA256,
            modelFileSHA256: product.modelFileSHA256)
        return (means.values, "regenerated means (build \(entry.build); the run's passes used the legacy arrays)")
    }

    /// Where the live intact result differs from the stored intact row.
    private func storedIntactDifference(puzzle: Int, site: AblationSiteID, run: AblationRunFolder.StoredRun,
                                        live: AblationPassRecord) throws -> String? {
        let passes = runFolder.appendingPathComponent("passes")
        let url = passes.appendingPathComponent(AblationRunFolder.intactRecordFile(layout: run.intactLayout, site: site.description))
        let stored = try AblationPassRecord(decoding: Data(contentsOf: url))
        guard stored.solved.indices.contains(puzzle) else { return "the stored intact pass has no puzzle \(puzzle)" }
        if stored.solved[puzzle] != live.solved[0] || stored.rank[puzzle] != live.rank[0] {
            return "stored intact: rank \(stored.rank[puzzle]), live: rank \(live.rank[0])"
        }
        let nllDifference = abs(Double(stored.nll[puzzle]) - Double(live.nll[0]))
        return nllDifference == 0 ? nil : String(format: "NLL differs from the stored intact row by %.2e", nllDifference)
    }
}
