import Foundation

/// What `--ablation-pairs` (A10) and `--ablation-affine` (B3) share: a run
/// folder of their own (never an ablation map's), one folder per
/// instrumented network keyed by its site set, each network's intact pass
/// checked against production inference, its sites' reference means, and
/// each arm's record with a companion naming what the arm removed
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, F4a "Multi-site
/// networks" and "Identity of a record").
///
/// Layout:
/// - `manifest.json` (`kind`: `pairs` or `affine`), `.lock`;
/// - `<kind>/<site set>/intact.json` then `intact.bin`: the network's
///   agreement with production and its intact record (the margin reference
///   of every arm on that network);
/// - `<kind>/<site set>/means.<site>.json`: the sites' reference means on
///   that network;
/// - `<kind>/<site set>/<arm>.<label>.json` then `<arm>.<label>.bin`: an
///   arm's companion and record.
///
/// A record is found only through its network's folder, so a single-unit arm
/// of a two-site network is never the map's single pass of the same unit
/// (`passes/<unit>.<method>.bin` in a map folder), and arms are shared only
/// on the same network.
enum AblationInterventionRun {
    enum Kind: String, Sendable {
        case pairs
        case affine
    }

    /// `--ablation-chunk-positions <n>`: positions per submission (default
    /// the map's 8,192), for the pilot ladder's rungs.
    static let chunkFlag = "--ablation-chunk-positions"

    /// The manifest key every intervention run writes, which the ablation
    /// map's reader refuses (`AblationRunFolder.StoredRun`).
    static let kindKey = "kind"

    // MARK: - File names

    static func networkFolder(_ run: URL, kind: Kind, siteSet: AblationSiteSet) -> URL {
        run.appendingPathComponent(kind.rawValue).appendingPathComponent(siteSet.description)
    }

    static func recordURL(_ networkFolder: URL, arm: String, label: String) -> URL {
        networkFolder.appendingPathComponent("\(arm).\(label).bin")
    }

    static func companionURL(_ networkFolder: URL, arm: String, label: String) -> URL {
        networkFolder.appendingPathComponent("\(arm).\(label).json")
    }

    static func intactURL(_ networkFolder: URL) -> URL { networkFolder.appendingPathComponent("intact.bin") }
    static func agreementURL(_ networkFolder: URL) -> URL { networkFolder.appendingPathComponent("intact.json") }
    static func meansURL(_ networkFolder: URL, site: AblationSiteID) -> URL {
        networkFolder.appendingPathComponent("means.\(site).json")
    }

    // MARK: - The run folder

    /// A new run folder with its manifest, or (`resume`) the existing one,
    /// locked, whose manifest must equal `manifest` on every key of
    /// `identityKeys`. Returns the lock (held until the process exits).
    static func openFolder(_ folder: URL, resume: Bool, manifest: [String: Any], identityKeys: [String]) throws -> FileHandle {
        let manifestURL = folder.appendingPathComponent("manifest.json")
        if resume {
            let lock = try AblationRunFolder.lockExistingRun(folder)
            guard let stored = try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any] else {
                throw AblationRunFolder.FolderError.manifest("\(manifestURL.path) is not an object")
            }
            for key in identityKeys + [kindKey] {
                guard try AblationMapCLI.jsonEqual(stored[key], manifest[key]) else {
                    throw AblationRunFolder.FolderError.mismatch(
                        "the run's \(key) (\(stored[key] ?? "none")) differs from this one's (\(manifest[key] ?? "none"))")
                }
            }
            return lock
        }
        _ = try FileSafety.createNewDirectory(at: folder)
        let lock = try FileSafety.createNewFileHoldingExclusiveLock(at: folder.appendingPathComponent(".lock")).handle
        // Staged and renamed into place: a process killed mid-write leaves no
        // torn manifest that `--resume` cannot parse.
        _ = try FileSafety.publishNewFile(try AblationMapCLI.encodeJSON(manifest), to: manifestURL)
        return lock
    }

    /// Creates `folder` (and its parent) when missing; an existing one must
    /// be a directory (a symbolic link or file there is refused, so nothing
    /// is ever written through a link).
    static func ensureFolder(_ folder: URL) throws {
        for url in [folder.deletingLastPathComponent(), folder] {
            switch try FileSafety.existingItem(at: url)?.kind {
            case nil: _ = try FileSafety.createNewDirectory(at: url)
            case .directory?: continue
            case let other?: throw AblationRunFolder.FolderError.mismatch("\(url.path) is a \(other), not a folder")
            }
        }
    }

    /// Publishes a product the run rebuilds (`summary.json`, `*.jsonl`): a
    /// new file, or a replacement of a regular file that `isOwn` recognizes
    /// as this product. Anything else at the path is refused, never
    /// overwritten.
    static func publishProduct(_ data: Data, at url: URL, isOwn: (Data) -> Bool) throws {
        let existing = try FileSafety.existingItem(at: url)
        if let existing {
            guard existing.kind == .regularFile, isOwn(try Data(contentsOf: url)) else {
                throw AblationRunFolder.FolderError.mismatch("\(url.path) exists and is not this run's product; refusing to replace it")
            }
        }
        try FileSafety.publishOrReplace(data, at: url, inspectedIdentity: existing?.identity)
    }

    /// Whether `data` decodes as one `T`.
    static func isJSON<T: Decodable>(_ data: Data, of type: T.Type) -> Bool {
        do {
            _ = try JSONDecoder().decode(T.self, from: data)
            return true
        } catch {
            return false
        }
    }

    /// Whether every non-empty line of `data` decodes as `T`.
    static func isJSONLines<T: Decodable>(_ data: Data, of type: T.Type) -> Bool {
        let decoder = JSONDecoder()
        decoder.nonConformingFloatDecodingStrategy = .convertFromString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        for line in data.split(separator: 0x0A) where !line.isEmpty {
            do { _ = try decoder.decode(T.self, from: Data(line)) } catch { return false }
        }
        return true
    }

    // MARK: - Networks

    /// What every network of a run measures against: the model, the puzzles
    /// encoded once, production inference's record, and the reference
    /// sample for means.
    struct Inputs {
        let file: ModelCheckpointFile
        let modelFileSHA256: String
        let probes: [TacticalProbe]
        let boards: [[Float]]
        let classes: Int
        let production: AblationPassRecord
        let sample: EngramAnalysisPositions?
        let referencePositionsSHA256: String?
        /// Positions per submission (≤ `ProbeModelCLI.forwardChunkPositions`;
        /// a pilot ladder's rung), for production and every pass alike.
        let chunkPositions: Int
    }

    /// One instrumented network, with its intact pass established.
    struct Network {
        let siteSet: AblationSiteSet
        let intervention: AblationIntervention
        let network: ChessNetwork
        let folder: URL
        let intact: AblationPassRecord
        /// Puzzles whose solved bit differs from production inference.
        let solveDifferences: Int
        /// Each site's reference means on this network (empty when not asked).
        let means: [AblationSiteID: [Float]]

        func site(_ id: AblationSiteID) throws -> AblationSite {
            guard let site = network.ablationSites.first(where: { $0.id == id }) else {
                throw AblationError.passFailed("site \(id) is not in the network for \(siteSet)")
            }
            return site
        }

        /// Whether the intact pass is within the 1-in-1,000 rule
        /// (`AblationRunFolder.intactOutsideTolerance`).
        var intactWithinTolerance: Bool {
            !AblationRunFolder.intactOutsideTolerance(solveDifferences: solveDifferences, puzzles: intact.solved.count)
        }
    }

    /// Builds the network for `siteSet` and `intervention`, runs its intact
    /// pass and checks it against production (a resume refuses an intact
    /// pass that differs from the stored one), and reads or collects its
    /// sites' means when `needsMeans`.
    static func openNetwork(run: URL, kind: Kind, siteSet: AblationSiteSet, intervention: AblationIntervention,
                            inputs: Inputs, needsMeans: Bool) throws -> Network {
        let folder = networkFolder(run, kind: kind, siteSet: siteSet)
        try ensureFolder(folder)
        let network = try ChessNetwork(arch: inputs.file.architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSites: true, ablationSiteFilter: siteSet.filter,
                                       ablationIntervention: intervention)
        network.commandQueue.label = "AblationInterventionRun.network"
        let built = Set(network.ablationSites.map(\.id))
        guard built == Set(siteSet.sites) else {
            throw AblationError.passFailed("the network for \(siteSet) built sites "
                + built.map(\.description).sorted().joined(separator: ", "))
        }
        let baseCount = network.trainableVariables.count + network.bnRunningStatsVariables.count
        guard inputs.file.weights.count >= baseCount else {
            throw AblationError.passFailed("the model holds \(inputs.file.weights.count) tensors, fewer than the network's \(baseCount)")
        }
        try runBlocking { try await network.loadWeights(Array(inputs.file.weights.prefix(baseCount))) }

        let intact = try AblationMapCLI.runPass(network: network, probes: inputs.probes, boards: inputs.boards, feeds: [:],
                                                classes: inputs.classes, chunk: inputs.chunkPositions)
        let intactFile = intactURL(folder)
        if FileManager.default.fileExists(atPath: intactFile.path) {
            let stored = try AblationPassRecord.read(at: intactFile, rows: inputs.probes.count, classes: inputs.classes)
            if let difference = AblationRunFolder.firstDifference(stored, intact) {
                throw AblationError.passFailed("\(siteSet): this run's intact pass differs from the stored one (\(difference))")
            }
        } else {
            var agreement = AblationRunFolder.agreement(site: siteSet.description, intact: intact, production: inputs.production)
            agreement["puzzles"] = inputs.probes.count
            agreement["intervention"] = intervention.rawValue
            agreement["sites"] = siteSet.sites.map(\.description)
            agreement["build"] = BuildInfo.buildNumber
            try AblationRunFolder.publishReplacingLeftover(try AblationMapCLI.encodeJSON(agreement), at: agreementURL(folder))
            try AblationMapCLI.writeRecord(intact, to: intactFile)
        }
        let solveDifferences = zip(intact.solved, inputs.production.solved).filter { $0 != $1 }.count

        var means: [AblationSiteID: [Float]] = [:]
        // A network outside the 1-in-1,000 rule is skipped by its caller: no
        // means are reduced on it (nothing may read means of a rejected site).
        let withinTolerance = !AblationRunFolder.intactOutsideTolerance(solveDifferences: solveDifferences,
                                                                        puzzles: intact.solved.count)
        if needsMeans && withinTolerance {
            guard let sample = inputs.sample, let digest = inputs.referencePositionsSHA256 else {
                throw AblationError.passFailed("\(siteSet) needs reference means and the run has no reference sample")
            }
            var missing: [AblationSiteID] = []
            for site in siteSet.sites {
                let url = meansURL(folder, site: site)
                if FileManager.default.fileExists(atPath: url.path) {
                    means[site] = try AblationRunFolder.SiteMeans.read(
                        at: url, site: site.description, referencePositionsSHA256: digest,
                        modelFileSHA256: inputs.modelFileSHA256).values
                } else {
                    missing.append(site)
                }
            }
            if !missing.isEmpty {
                // At the run's chunk rule (`meansChunk`), as a map does: a
                // pilot rung's chunk bounds every submission, this one too.
                let collected = try AblationMapCLI.collectMeans(network: network, sample: sample,
                                                                encoding: inputs.file.architecture.inputEncoding,
                                                                chunk: AblationMapCLI.meansChunk(inputs.chunkPositions))
                for site in missing {
                    guard let values = collected[site] else { throw AblationError.passFailed("no reference mean for \(site)") }
                    let record = AblationRunFolder.SiteMeans(site: site.description, referencePositionsSHA256: digest,
                                                             modelFileSHA256: inputs.modelFileSHA256, values: values)
                    _ = try FileSafety.publishNewFile(try JSONEncoder().encode(record), to: meansURL(folder, site: site))
                    means[site] = values
                }
            }
        }
        return Network(siteSet: siteSet, intervention: intervention, network: network, folder: folder, intact: intact,
                       solveDifferences: solveDifferences, means: means)
    }

    /// One arm's record: read back when it exists (validated, with its
    /// companion beside it), else run with `feeds` (margins against the
    /// network's intact pass) and written, companion first.
    static func runArm(_ network: Network, arm: String, label: String, feeds: [AblationSiteID: ChessNetwork.AblationSiteFeed],
                       companion: [String: Any], inputs: Inputs) throws -> (record: AblationPassRecord, ran: Bool) {
        let recordFile = recordURL(network.folder, arm: arm, label: label)
        let companionFile = companionURL(network.folder, arm: arm, label: label)
        var described = companion
        described["arm"] = arm
        described["label"] = label
        described["site_set"] = network.siteSet.description
        described["intervention"] = network.intervention.rawValue
        described["build"] = BuildInfo.buildNumber
        described["git"] = BuildInfo.gitHash
        /// Whether the companion at the path describes exactly this arm.
        func companionMatches() throws -> Bool {
            guard let stored = try JSONSerialization.jsonObject(with: Data(contentsOf: companionFile)) as? [String: Any] else {
                return false
            }
            return try AblationMapCLI.jsonEqual(stored, described)
        }
        if FileManager.default.fileExists(atPath: recordFile.path) {
            let record = try autoreleasepool {
                try AblationPassRecord.read(at: recordFile, rows: inputs.probes.count, classes: inputs.classes)
            }
            guard FileManager.default.fileExists(atPath: companionFile.path) else {
                throw AblationError.recordUnreadable("\(companionFile.path) is missing beside its record")
            }
            guard try companionMatches() else {
                throw AblationError.recordUnreadable("\(companionFile.path) describes another arm than \(arm) \(label) "
                    + "(units, setting, site set, intervention or build)")
            }
            return (record, false)
        }
        // A companion without its record is an interrupted pass's: replaced
        // only when it describes this very arm.
        if FileManager.default.fileExists(atPath: companionFile.path), !(try companionMatches()) {
            throw AblationError.recordUnreadable("\(companionFile.path) is not this arm's companion; refusing to replace it")
        }
        let record = try AblationMapCLI.runPass(network: network.network, probes: inputs.probes, boards: inputs.boards,
                                                feeds: feeds, classes: inputs.classes, reference: network.intact,
                                                chunk: inputs.chunkPositions)
        try AblationRunFolder.publishReplacingLeftover(try AblationMapCLI.encodeJSON(described), at: companionFile)
        try AblationMapCLI.writeRecord(record, to: recordFile)
        return (record, true)
    }

    /// The model, puzzles, production record and reference sample a run
    /// measures with. Main actor: the corpus lookup it shares with
    /// `--replay-corpus` is.
    @MainActor
    static func makeInputs(modelURL: URL, set: AblationMapCLI.PuzzleSet, referenceCorpus: String?, referencePositions: Int,
                           chunkPositions: Int)
        throws -> (inputs: Inputs, battery: ProbeModelCLI.ProbeBattery, reference: [String: Any]?) {
        guard (1...ProbeModelCLI.forwardChunkPositions).contains(chunkPositions) else {
            throw AblationError.passFailed("chunk of \(chunkPositions) positions; 1…\(ProbeModelCLI.forwardChunkPositions)")
        }
        let (file, identity) = try AblationRunFolder.loadModel(at: modelURL)
        guard file.architecture.valueHeadStyle == .wdlSoftmax else {
            throw AblationError.passFailed("intervention runs read W/D/L value heads only")
        }
        let battery = try AblationMapCLI.openBattery(for: set)
        let probes = battery.testSet.probes
        let boards = probes.map { BoardEncoder.encode($0.state, encoding: file.architecture.inputEncoding) }
        let classes = file.architecture.valueHeadClasses
        let production = try AblationMapCLI.productionRecord(file: file, probes: probes, boards: boards, classes: classes,
                                                             chunk: chunkPositions)
        var sample: EngramAnalysisPositions?
        var reference: (object: [String: Any], positionsSHA256: String)?
        if let corpus = referenceCorpus {
            guard let directory = DrewsChessMachineApp.resolveCorpusDirectory(corpus) else {
                throw AblationError.passFailed("no corpus.json at '\(corpus)' or under \(CorpusPaths.corporaDir.path)")
            }
            let read = try EngramAnalysisPositions.corpus(directory: directory, requested: referencePositions)
            guard read.count == referencePositions else {
                throw AblationError.passFailed("the reference corpus gives \(read.count) positions, fewer than \(referencePositions)")
            }
            sample = read
            reference = AblationRunFolder.referenceIdentity(read, encoding: file.architecture.inputEncoding,
                                                            chunkPositions: AblationMapCLI.referenceChunkPositions)
        }
        return (Inputs(file: file, modelFileSHA256: identity.fileSHA256, probes: probes, boards: boards, classes: classes,
                       production: production, sample: sample, referencePositionsSHA256: reference?.positionsSHA256,
                       chunkPositions: chunkPositions),
                battery, reference?.object)
    }

    /// The units a catalog network of `architecture` offers, by name.
    static func unitsByName(_ architecture: NetworkArchitecture) throws -> [String: AblationMapCLI.Unit] {
        let catalog = try ChessNetwork(arch: architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSites: true)
        return Dictionary(uniqueKeysWithValues: AblationMapCLI.allUnits(of: catalog.ablationSites).map { ($0.name, $0) })
    }
}
