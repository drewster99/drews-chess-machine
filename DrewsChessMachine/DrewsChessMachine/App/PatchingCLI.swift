import Foundation

/// `--activation-patching <model> --patching-out <new folder> [--ablation-set large|wide|200 | --probe-set-file <set.json>]
/// [--patching-puzzles <n>] [--patching-max-pairs <n>] [--ablation-chunk-positions <n>] [--patching-pilot]`:
/// A9, minimal edits and activation patching
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md` A9 and F4b, phase 8;
/// the pure parts are `ActivationPatching`).
///
/// 1. Production inference scores the set; `--patching-puzzles` (default
///    4,096) of the solved puzzles are drawn (stream `patching.puzzles`,
///    seed 9).
/// 2. Every legal single-piece removal of each is scored by production; a
///    puzzle whose decision flips under some removal (production no longer
///    solves it, and its rival is legal in P) gives one pair: the removal
///    with the most negative margin (ties: the lower square). At most
///    `--patching-max-pairs` (default 2,048) pairs, in draw order.
/// 3. Per block k, an injection network on block k's state (and the routed
///    feature skip, when the model has one) must agree with production on
///    every P and Q (the map's intact rule). Then the recipient Q runs with
///    the donor P's activations (read from the same injection network's own
///    intact pass, so a self-patch is exact) put in on:
///    the whole board, each single square (the restore map, encoder frame,
///    stored by board square), and the convolutional receptive field around
///    the removed square; each patch also with an unrelated donor (another
///    pair's P) on the same squares. Controls: Q patched with its own
///    activations equals Q (the self-patch); the full patch from P
///    reproduces P's outputs (the positive control).
///
/// Output: `manifest.json`, `pairs.jsonl` (one line per pair) and
/// `summary.json`. `--patching-pilot` instead runs the pilot ladder's checks
/// on the whole set at the chunk given (block 2's injection network: intact
/// against production, and a full self-patch against intact) and writes
/// `pilot-<chunk>.json`.
///
/// Exit status: 0 done; 120 usage; 121 model or set unusable; 122 output
/// unusable; 123 a pass failed; 124 an injection network or control
/// disagrees (the pilot's report is written first).
enum PatchingCLI {
    static let flag = "--activation-patching"
    static let outFlag = "--patching-out"
    static let puzzlesFlag = "--patching-puzzles"
    static let maxPairsFlag = "--patching-max-pairs"
    static let pilotFlag = "--patching-pilot"
    static let schema = 1
    static let puzzleStreamName = "patching.puzzles"
    static let puzzleSeed: UInt64 = 9
    /// The largest |Δ| of a policy logit or value probability a control
    /// may show: the self-patch puts in the recipient's own activations and
    /// the full positive control the donor's, so both reproduce a pass the
    /// network computes itself, up to the injected tensor's dtype rounding
    /// (none: the donor values are this network's own tensor). Set from the
    /// pilot ladder.
    static let controlOutputTolerance = 1e-3
    /// The block a pilot rung measures (the middle one).
    static let pilotBlock = 2

    private enum ExitCode: Int32 {
        case usage = 120
        case inputUnusable = 121
        case outputUnusable = 122
        case passFailed = 123
        case controlFailed = 124
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[PATCHING] " + message + "\n").utf8))
        SessionLogger.shared.log("[PATCHING] " + message)
    }

    struct Options: Equatable {
        let modelURL: URL
        let outURL: URL
        let set: AblationMapCLI.PuzzleSet
        let puzzles: Int
        let maxPairs: Int
        let chunk: Int
        let pilot: Bool

        static func parse(_ rawArgs: [String]) throws -> Options {
            let arguments = try InsightCLIArguments(
                rawArgs, command: flag,
                valueFlags: [flag, outFlag, AblationMapCLI.setFlag, ProbeModelCLI.setFileFlag, puzzlesFlag, maxPairsFlag,
                             AblationInterventionRun.chunkFlag],
                switchFlags: [pilotFlag])
            let chunk = try arguments.positiveInt(AblationInterventionRun.chunkFlag, defaultValue: AblationMapCLI.chunkPositions)
            guard chunk <= AblationMapCLI.chunkPositions else {
                throw InsightCLIArguments.UsageError(
                    message: "\(AblationInterventionRun.chunkFlag) is at most \(AblationMapCLI.chunkPositions), got \(chunk)")
            }
            let set: AblationMapCLI.PuzzleSet
            switch (arguments.values[AblationMapCLI.setFlag], arguments.values[ProbeModelCLI.setFileFlag]) {
            case (nil, nil): set = .large
            case (let name?, nil): set = try AblationIndexCLI.bundledOrLarge(name)
            case (nil, let path?): set = .file(path)
            case (.some, .some):
                throw InsightCLIArguments.UsageError(message: "\(AblationMapCLI.setFlag) and \(ProbeModelCLI.setFileFlag) are exclusive")
            }
            let pilot = arguments.switches.contains(pilotFlag)
            if pilot, arguments.values[puzzlesFlag] != nil || arguments.values[maxPairsFlag] != nil {
                throw InsightCLIArguments.UsageError(message: "\(pilotFlag) runs on the whole set: no \(puzzlesFlag) or \(maxPairsFlag)")
            }
            return Options(modelURL: try arguments.url(flag), outURL: try arguments.url(outFlag), set: set,
                           puzzles: try arguments.positiveInt(puzzlesFlag, defaultValue: 4_096),
                           maxPairs: try arguments.positiveInt(maxPairsFlag, defaultValue: 2_048), chunk: chunk, pilot: pilot)
        }
    }

    /// One mined pair.
    struct MinedPair: Sendable {
        let puzzleIndex: Int
        let probe: TacticalProbe
        let edit: ActivationPatching.Edit
        let edited: GameState
        let accepted: [ActivationPatching.MoveIndex]
        let rival: ActivationPatching.MoveIndex
    }

    /// Never returns when the command is on the command line.
    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }
        SessionLogger.shared.start()
        let options: Options
        do {
            options = try Options.parse(rawArgs)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        let file: ModelCheckpointFile, identity: AblationRunFolder.ModelIdentity, battery: ProbeModelCLI.ProbeBattery
        do {
            (file, identity) = try AblationRunFolder.loadModel(at: options.modelURL)
            battery = try AblationMapCLI.openBattery(for: options.set)
            guard file.architecture.valueHeadStyle == .wdlSoftmax else {
                throw AblationError.passFailed("patching reads W/D/L value heads only")
            }
        } catch {
            fail("error: \(error.localizedDescription)", code: .inputUnusable)
        }
        do {
            if try FileSafety.existingItem(at: options.outURL) == nil {
                _ = try FileSafety.createNewDirectory(at: options.outURL)
            } else if !options.pilot {
                fail("error: \(options.outURL.path) exists; patching writes to a new folder", code: .outputUnusable)
            } else {
                guard try FileSafety.existingItem(at: options.outURL)?.kind == .directory else {
                    fail("error: \(options.outURL.path) is not a folder", code: .outputUnusable)
                }
            }
        } catch {
            fail("error: \(options.outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        if options.pilot {
            pilot(options: options, file: file, identity: identity, battery: battery)
        } else {
            run(options: options, file: file, identity: identity, battery: battery)
        }
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    // MARK: - Networks

    /// Block `block`'s injection network, holding `file`'s weights.
    static func injectionNetwork(file: ModelCheckpointFile, block: Int) throws -> ChessNetwork {
        let sites = ActivationPatching.patchSites(block: block, architecture: file.architecture)
        let network = try ChessNetwork(arch: file.architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSites: true, ablationSiteFilter: Set(sites.map(\.description)),
                                       ablationIntervention: .inject)
        network.commandQueue.label = "PatchingCLI.block\(block)"
        let baseCount = network.trainableVariables.count + network.bnRunningStatsVariables.count
        guard file.weights.count >= baseCount else {
            throw AblationError.passFailed("the model holds \(file.weights.count) tensors, fewer than the network's \(baseCount)")
        }
        try runBlocking { try await network.loadWeights(Array(file.weights.prefix(baseCount))) }
        return network
    }

    /// The largest |a − b| over two equal-length arrays (0 for none); a NaN
    /// anywhere gives NaN, never a silent 0.
    static func maxAbsDifference(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count, "maxAbsDifference of \(a.count) and \(b.count) values")
        var largest: Float = 0
        for (x, y) in zip(a, b) {
            let difference = abs(x - y)
            if difference.isNaN { return .nan }
            largest = max(largest, difference)
        }
        return largest
    }

    /// The largest |Δ| between two passes' outputs, policy logits and value
    /// probabilities both.
    static func outputDifference(_ a: ChessNetwork.InjectionPassResult, _ b: ChessNetwork.InjectionPassResult) -> Float {
        let policy = maxAbsDifference(a.policy, b.policy)
        let value = maxAbsDifference(a.valueProbs, b.valueProbs)
        return policy.isNaN || value.isNaN ? .nan : max(policy, value)
    }

    /// The larger of a control's running maximum and a chunk's; a non-finite
    /// difference fails the control (a NaN is never dropped by `max`).
    static func largest(_ current: Double, _ difference: Float, control: String) throws -> Double {
        guard difference.isFinite else { throw ControlError(message: "\(control): non-finite logits") }
        return max(current, Double(difference))
    }

    /// Rows `rows` of `values` (`elements` per row), in that order.
    static func gather(_ values: [Float], rows: [Int], elements: Int) -> [Float] {
        var out: [Float] = []
        out.reserveCapacity(rows.count * elements)
        for row in rows { out += values[(row * elements)..<((row + 1) * elements)] }
        return out
    }

    /// One injection pass: `boards` with each injection site's `donors`
    /// where `keeps` is 0; returns policy and value probabilities.
    static func inject(_ network: ChessNetwork, boards: [Float], count: Int, keeps: [AblationSiteID: [Float]],
                       fills: [AblationSiteID: ChessNetwork.ResidentInjectionFill],
                       readsSites: Bool = false) throws -> ChessNetwork.InjectionPassResult {
        try autoreleasepool {
            try runBlocking {
                try await network.evaluateInjectionPass(boards: boards, count: count, keeps: keeps, fills: fills, readsSites: readsSites)
            }
        }
    }

    /// Zero fills for every injection site of `network` (fed where every
    /// unit is kept, so never read).
    static func zeroFills(_ network: ChessNetwork, count: Int) throws -> [AblationSiteID: ChessNetwork.ResidentInjectionFill] {
        var out: [AblationSiteID: ChessNetwork.ResidentInjectionFill] = [:]
        for site in network.ablationSites {
            out[site.id] = try network.makeResidentInjectionFill(
                site: site.id, values: [Float](repeating: 0, count: count * site.fillElementCount), count: count)
        }
        return out
    }

    /// `boards`' activations at every injection site, read from `network`'s
    /// own intact passes in submissions of `chunk` (the partition the
    /// patches then use: bf16 values can depend on the batch).
    static func ownActivations(_ network: ChessNetwork, boards: [[Float]], chunk: Int) throws -> [AblationSiteID: [Float]] {
        var out: [AblationSiteID: [Float]] = [:]
        var start = 0
        while start < boards.count {
            let end = min(start + chunk, boards.count)
            let result = try inject(network, boards: AblationMapCLI.concatenated(boards[start..<end]), count: end - start,
                                    keeps: [:], fills: try zeroFills(network, count: end - start), readsSites: true)
            for (site, values) in result.sites { out[site, default: []] += values }
            start = end
        }
        return out
    }

    // MARK: - Pilot

    /// The pilot ladder's rung at `options.chunk` (V-pilot): block 2's
    /// injection network on the whole set, intact against production, and a
    /// full self-patch (each position's own activations) against intact.
    private static func pilot(options: Options, file: ModelCheckpointFile, identity: AblationRunFolder.ModelIdentity,
                              battery: ProbeModelCLI.ProbeBattery) {
        let arch = file.architecture
        let probes = battery.testSet.probes
        let boards = probes.map { BoardEncoder.encode($0.state, encoding: arch.inputEncoding) }
        let classes = arch.valueHeadClasses
        let block = min(pilotBlock, arch.expandedBlocks.count - 1)
        let started = Date()
        do {
            let production = try AblationMapCLI.productionRecord(file: file, probes: probes, boards: boards, classes: classes,
                                                                 chunk: options.chunk)
            let network = try injectionNetwork(file: file, block: block)
            var intact = AblationPassRecord(classes: classes)
            var patched = AblationPassRecord(classes: classes)
            var maxOutputDifference: Float = 0
            var gpuChunks = 0
            var start = 0
            while start < probes.count {
                let end = min(start + options.chunk, probes.count)
                let count = end - start
                let planes = AblationMapCLI.concatenated(boards[start..<end])
                let base = try inject(network, boards: planes, count: count, keeps: [:], fills: try zeroFills(network, count: count),
                                      readsSites: true)
                var selves: [AblationSiteID: ChessNetwork.ResidentInjectionFill] = [:]
                var everywhere: [AblationSiteID: [Float]] = [:]
                for site in network.ablationSites {
                    guard let values = base.sites[site.id] else { throw AblationError.passFailed("no values of \(site.id)") }
                    selves[site.id] = try network.makeResidentInjectionFill(site: site.id, values: values, count: count)
                    everywhere[site.id] = [Float](repeating: 0, count: site.keepElementCount)
                }
                let selfPatched = try inject(network, boards: planes, count: count, keeps: everywhere, fills: selves)
                maxOutputDifference = Float(try largest(Double(maxOutputDifference), outputDifference(base, selfPatched),
                                                       control: "self-patch"))
                _ = try intact.append(probes: probes[start..<end], policy: base.policy, valueProbs: base.valueProbs)
                _ = try patched.append(probes: probes[start..<end], policy: selfPatched.policy, valueProbs: selfPatched.valueProbs)
                gpuChunks += 1
                start = end
            }
            let intactDifferences = zip(intact.solved, production.solved).filter { $0 != $1 }.count
            let selfDifferences = zip(patched.solved, intact.solved).filter { $0 != $1 }.count
            let report: [String: Any] = [
                "schema": schema, "chunk_positions": options.chunk, "block": block, "puzzles": probes.count,
                "set": battery.label, "model_file_sha256": identity.fileSHA256, "build": BuildInfo.buildNumber,
                "git": BuildInfo.gitHash, "chunks": gpuChunks,
                "intact_vs_production_solve_differences": intactDifferences,
                "intact_within_tolerance": !AblationRunFolder.intactOutsideTolerance(solveDifferences: intactDifferences,
                                                                                      puzzles: probes.count),
                "self_patch_vs_intact_solve_differences": selfDifferences,
                "self_patch_max_abs_output_difference": Double(maxOutputDifference),
                "seconds": Date().timeIntervalSince(started),
            ]
            _ = try FileSafety.writeNewFile(try AblationMapCLI.encodeJSON(report),
                                            at: options.outURL.appendingPathComponent("pilot-\(options.chunk).json"))
            say("pilot chunk \(options.chunk): intact vs production \(intactDifferences) of \(probes.count) change solved; "
                + "self-patch vs intact \(selfDifferences), max |Δ output| \(maxOutputDifference)")
            if AblationRunFolder.intactOutsideTolerance(solveDifferences: intactDifferences, puzzles: probes.count)
                || AblationRunFolder.intactOutsideTolerance(solveDifferences: selfDifferences, puzzles: probes.count) {
                fail("error: pilot chunk \(options.chunk) fails the intact rule (report written)", code: .controlFailed)
            }
        } catch let error as ControlError {
            fail("error: pilot: \(error.localizedDescription)", code: .controlFailed)
        } catch {
            fail("error: pilot: \(error.localizedDescription)", code: .passFailed)
        }
    }

    // MARK: - Mining

    /// Step 1 and 2: the drawn solved puzzles' flipping removals, one pair
    /// per puzzle, at most `maxPairs`.
    static func minePairs(probes: [TacticalProbe], production: AblationPassRecord, file: ModelCheckpointFile,
                          puzzles: Int, maxPairs: Int, chunk: Int)
        throws -> (pairs: [MinedPair], drawn: Int, candidates: Int, flips: Int) {
        let solved = probes.indices.filter { production.solved[$0] == 1 }
        var random = DCMRandomStreams(masterSeed: puzzleSeed).generator(.probe(name: puzzleStreamName, trainerStep: 0))
        let drawn = Array(solved.shuffled(using: &random).prefix(puzzles))
        var owners: [Int] = []
        var candidates: [ActivationPatching.Candidate] = []
        for (order, index) in drawn.enumerated() {
            let probe = probes[index]
            for candidate in ActivationPatching.removals(of: probe.state, acceptable: probe.acceptable) {
                owners.append(order)
                candidates.append(candidate)
            }
        }
        let edited = zip(owners, candidates).map { order, candidate in
            let probe = probes[drawn[order]]
            return TacticalProbe(name: "\(probe.name)-\(candidate.edit.squareName)", shortDescription: probe.shortDescription,
                                 category: probe.category, state: candidate.state, acceptable: probe.acceptable)
        }
        let encoding = file.architecture.inputEncoding
        let boards = edited.map { BoardEncoder.encode($0.state, encoding: encoding) }
        let scored = try AblationMapCLI.productionRecord(file: file, probes: edited, boards: boards,
                                                         classes: file.architecture.valueHeadClasses, chunk: chunk)
        guard let margins = scored.margin, let rivals = scored.rival else {
            throw AblationError.passFailed("the candidates' record has no margin block")
        }
        // A flip: production no longer solves Q (its top move is not an
        // accepted one). Its rival must be a legal move of P too, so both
        // margins compare the same two moves.
        var usable: [Int: [(candidate: Int, margin: Float, rival: ActivationPatching.MoveIndex)]] = [:]
        var flips = 0
        for (k, order) in owners.enumerated() where scored.solved[k] == 0 && margins[k].isFinite
            && rivals[k] != AblationPassRecord.noPolicyIndex {
            flips += 1
            let probe = probes[drawn[order]]
            let player = probe.state.currentPlayer
            let rivalIndex = Int(rivals[k])
            guard let rivalMove = MoveGenerator.legalMoves(for: candidates[k].state)
                    .first(where: { PolicyEncoding.policyIndex($0, currentPlayer: player) == rivalIndex }),
                  MoveGenerator.legalMoves(for: probe.state).contains(rivalMove) else { continue }
            usable[order, default: []].append((k, margins[k], .init(move: rivalMove, policyIndex: rivalIndex)))
        }
        var pairs: [MinedPair] = []
        for order in drawn.indices where pairs.count < maxPairs {
            // The usable flip with the most negative margin; ties: the lower
            // square (candidates are in square order).
            guard let choice = usable[order]?.min(by: { $0.margin < $1.margin }) else { continue }
            let probe = probes[drawn[order]]
            let candidate = candidates[choice.candidate]
            let player = probe.state.currentPlayer
            let legalP = MoveGenerator.legalMoves(for: probe.state)
            let accepted = probe.acceptable.filter { legalP.contains($0) }
                .map { ActivationPatching.MoveIndex(move: $0, policyIndex: PolicyEncoding.policyIndex($0, currentPlayer: player)) }
                .sorted { $0.policyIndex < $1.policyIndex }
            pairs.append(MinedPair(puzzleIndex: drawn[order], probe: probe, edit: candidate.edit, edited: candidate.state,
                                   accepted: accepted, rival: choice.rival))
        }
        return (pairs, drawn.count, candidates.count, flips)
    }

    // MARK: - The run

    /// One pair's results at one block.
    struct BlockResult: Codable, Sendable {
        let block: Int
        /// The frozen margins of the donor P and the recipient Q on this
        /// block's injection network (every unit kept): the baselines of the
        /// full and per-square fractions.
        let marginDonor: Double
        let marginRecipient: Double
        let fullMatched: Double?
        let fullUnrelated: Double?
        let regionMatched: Double?
        let regionUnrelated: Double?
        /// The region fractions' own baselines: the same margins measured in
        /// the region group's submission (its own batch shape).
        let regionMarginDonor: Double
        let regionMarginRecipient: Double
        /// The patched squares of the region (board order).
        let regionSquares: [Int]
        /// Restore per single square, by board square.
        let squaresMatched: [Double?]
        let squaresUnrelated: [Double?]

        enum CodingKeys: String, CodingKey {
            case block
            case marginDonor = "margin_donor"
            case marginRecipient = "margin_recipient"
            case fullMatched = "full_matched"
            case fullUnrelated = "full_unrelated"
            case regionMatched = "region_matched"
            case regionUnrelated = "region_unrelated"
            case regionMarginDonor = "region_margin_donor"
            case regionMarginRecipient = "region_margin_recipient"
            case regionSquares = "region_squares"
            case squaresMatched = "squares_matched"
            case squaresUnrelated = "squares_unrelated"
        }
    }

    struct PairLine: Codable, Sendable {
        let puzzle: String
        let puzzleIndex: Int
        let category: String
        let donorFEN: String
        let recipientFEN: String
        let edit: ActivationPatching.Edit
        let editSquareName: String
        let accepted: [String]
        let rival: String
        let unrelatedDonorPuzzle: String
        /// Production still solves P and no longer solves Q when the pairs
        /// are scored together (batch shape can move bf16 decisions);
        /// summaries read confirmed pairs only.
        let flipConfirmed: Bool
        let blocks: [BlockResult]

        enum CodingKeys: String, CodingKey {
            case puzzle, category, edit, accepted, rival, blocks
            case puzzleIndex = "puzzle_index"
            case donorFEN = "donor_fen"
            case recipientFEN = "recipient_fen"
            case editSquareName = "edit_square_name"
            case unrelatedDonorPuzzle = "unrelated_donor_puzzle"
            case flipConfirmed = "flip_confirmed"
        }
    }

    /// One block's controls over every pair.
    struct BlockControls: Codable, Sendable {
        let block: Int
        let completeness: String
        let receptiveFieldRadius: Int
        let globalMixing: [String]
        let intactSolveDifferences: Int
        let intactPositions: Int
        let intactWithinTolerance: Bool
        /// Q patched with its own activations everywhere, against Q: the
        /// largest |Δ| over policy logits and value probabilities, and the
        /// puzzles whose solved bit changed.
        let selfPatchMaxAbsOutputDifference: Double
        let selfPatchSolveDifferences: Int
        /// Q patched with P's activations everywhere, against P (the positive
        /// control), the same two measures.
        let positiveControlMaxAbsOutputDifference: Double
        let positiveControlSolveDifferences: Int

        enum CodingKeys: String, CodingKey {
            case block, completeness
            case receptiveFieldRadius = "receptive_field_radius"
            case globalMixing = "global_mixing"
            case intactSolveDifferences = "intact_solve_differences"
            case intactPositions = "intact_positions"
            case intactWithinTolerance = "intact_within_tolerance"
            case selfPatchMaxAbsOutputDifference = "self_patch_max_abs_output_difference"
            case selfPatchSolveDifferences = "self_patch_solve_differences"
            case positiveControlMaxAbsOutputDifference = "positive_control_max_abs_output_difference"
            case positiveControlSolveDifferences = "positive_control_solve_differences"
        }
    }

    private static func run(options: Options, file: ModelCheckpointFile, identity: AblationRunFolder.ModelIdentity,
                            battery: ProbeModelCLI.ProbeBattery) {
        let arch = file.architecture
        let probes = battery.testSet.probes
        let classes = arch.valueHeadClasses
        let started = Date()
        let mined: (pairs: [MinedPair], drawn: Int, candidates: Int, flips: Int)
        do {
            let boards = probes.map { BoardEncoder.encode($0.state, encoding: arch.inputEncoding) }
            let production = try AblationMapCLI.productionRecord(file: file, probes: probes, boards: boards, classes: classes,
                                                                 chunk: options.chunk)
            mined = try minePairs(probes: probes, production: production, file: file, puzzles: options.puzzles,
                                  maxPairs: options.maxPairs, chunk: options.chunk)
        } catch {
            fail("error: mining: \(error.localizedDescription)", code: .passFailed)
        }
        let pairs = mined.pairs
        say("mined \(pairs.count) pairs from \(mined.drawn) solved puzzles (\(mined.candidates) removals, \(mined.flips) flips) "
            + String(format: "in %.1f s", Date().timeIntervalSince(started)))
        guard pairs.count >= 2 else { fail("error: fewer than 2 pairs; no unrelated donor exists", code: .passFailed) }
        let lines: [PairLine]
        let controls: [BlockControls]
        do {
            (lines, controls) = try patch(pairs: pairs, file: file, chunk: options.chunk)
        } catch let error as ControlError {
            fail("error: \(error.localizedDescription)", code: .controlFailed)
        } catch {
            fail("error: patching: \(error.localizedDescription)", code: .passFailed)
        }
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            var jsonl = Data()
            for line in lines {
                jsonl.append(try encoder.encode(line))
                jsonl.append(0x0A)
            }
            _ = try FileSafety.writeNewFile(jsonl, at: options.outURL.appendingPathComponent("pairs.jsonl"))
            let summary = PatchingSummary.make(lines: lines, controls: controls)
            let manifest: [String: Any] = [
                "schema": schema, "model_path": options.modelURL.path, "model_file_sha256": identity.fileSHA256,
                "model_id": identity.modelID, "set": battery.label,
                "set_fingerprint_sha256": battery.testSet.fingerprintSHA256, "build": BuildInfo.buildNumber,
                "git": BuildInfo.gitHash, "puzzle_stream": puzzleStreamName, "puzzle_seed": String(puzzleSeed),
                "puzzles_drawn": mined.drawn, "removals_scored": mined.candidates, "flipping_removals": mined.flips,
                "pairs": pairs.count, "max_pairs": options.maxPairs, "chunk_positions": options.chunk,
                "edit": "removal of one non-king piece; pieces of the accepted moves kept; side not to move not in check",
                "pair_choice": "per puzzle the flipping removal with the most negative margin (ties: lower square)",
                "unrelated_donor": "pair (i + n/2) mod n's donor, same squares",
                "seconds": Date().timeIntervalSince(started),
            ]
            _ = try FileSafety.writeNewFile(try AblationMapCLI.encodeJSON(manifest),
                                            at: options.outURL.appendingPathComponent("manifest.json"))
            let pretty = JSONEncoder()
            pretty.outputFormatting = [.sortedKeys, .prettyPrinted]
            _ = try FileSafety.writeNewFile(try pretty.encode(summary), at: options.outURL.appendingPathComponent("summary.json"))
        } catch {
            fail("error: writing \(options.outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        say(String(format: "wrote %d pairs to %@ in %.1f s", pairs.count, options.outURL.path, Date().timeIntervalSince(started)))
    }

    struct ControlError: Error, LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    /// Step 3 for every block: the controls, then the restore measures.
    static func patch(pairs: [MinedPair], file: ModelCheckpointFile, chunk: Int) throws
        -> (lines: [PairLine], controls: [BlockControls]) {
        let arch = file.architecture
        let encoding = arch.inputEncoding
        let classes = arch.valueHeadClasses
        let n = pairs.count
        let unrelated = (0..<n).map { ($0 + n / 2) % n }
        let donorBoards = pairs.map { BoardEncoder.encode($0.probe.state, encoding: encoding) }
        let recipientBoards = pairs.map { BoardEncoder.encode($0.edited, encoding: encoding) }
        let recipientProbes = pairs.map {
            TacticalProbe(name: $0.probe.name, shortDescription: $0.probe.shortDescription, category: $0.probe.category,
                          state: $0.edited, acceptable: $0.probe.acceptable)
        }
        let donorProduction = try AblationMapCLI.productionRecord(file: file, probes: pairs.map(\.probe), boards: donorBoards,
                                                                  classes: classes, chunk: chunk)
        let recipientProduction = try AblationMapCLI.productionRecord(file: file, probes: recipientProbes, boards: recipientBoards,
                                                                      classes: classes, chunk: chunk)
        var blockResults: [[BlockResult]] = Array(repeating: [], count: n)
        var controls: [BlockControls] = []
        for block in arch.expandedBlocks.indices {
            let started = Date()
            let network = try injectionNetwork(file: file, block: block)
            let donors = try ownActivations(network, boards: donorBoards, chunk: chunk)
            let selves = try ownActivations(network, boards: recipientBoards, chunk: chunk)
            let radius = ActivationPatching.receptiveFieldRadius(throughBlock: block, architecture: arch)
            let measured = try measureBlock(
                block: block, network: network, pairs: pairs, unrelated: unrelated, donorBoards: donorBoards,
                recipientBoards: recipientBoards, recipientProbes: recipientProbes, donors: donors, selves: selves,
                radius: radius, chunk: chunk, classes: classes)
            let intactDifferences = zip(measured.donorIntact.solved, donorProduction.solved).filter { $0 != $1 }.count
                + zip(measured.recipientIntact.solved, recipientProduction.solved).filter { $0 != $1 }.count
            let within = !AblationRunFolder.intactOutsideTolerance(solveDifferences: intactDifferences, puzzles: 2 * n)
            controls.append(BlockControls(
                block: block, completeness: ActivationPatching.completeness(afterBlock: block, architecture: arch),
                receptiveFieldRadius: radius,
                globalMixing: ActivationPatching.globalMixing(throughBlock: block, architecture: arch),
                intactSolveDifferences: intactDifferences, intactPositions: 2 * n, intactWithinTolerance: within,
                selfPatchMaxAbsOutputDifference: measured.selfPatchMax, selfPatchSolveDifferences: measured.selfPatchSolveDifferences,
                positiveControlMaxAbsOutputDifference: measured.positiveMax,
                positiveControlSolveDifferences: measured.positiveSolveDifferences))
            say(String(format: "block %d: intact %d of %d positions differ from production; self-patch max |Δ| %.3g (%d solve "
                       + "differences); positive control max |Δ| %.3g (%d solve differences); %.1f s", block, intactDifferences,
                       2 * n, measured.selfPatchMax, measured.selfPatchSolveDifferences, measured.positiveMax,
                       measured.positiveSolveDifferences, Date().timeIntervalSince(started)))
            // Every control under the map's intact rule: an injection that
            // were ignored (positive control) or misplaced (self-patch) stops
            // the run before any restore map is written.
            // The positive control binds only a full patch: a partial one
            // leaves a path reading the recipient, so it need not reproduce P.
            let full = ActivationPatching.completeness(afterBlock: block, architecture: arch) == "full"
            var checks = [("intact network vs production", intactDifferences, 2 * n),
                          ("self-patch vs intact", measured.selfPatchSolveDifferences, n)]
            if full { checks.append(("positive control vs the donor", measured.positiveSolveDifferences, n)) }
            for (name, differences, positions) in checks
            where AblationRunFolder.intactOutsideTolerance(solveDifferences: differences, puzzles: positions) {
                throw ControlError(message: "block \(block): \(name) differs on \(differences) of \(positions) positions "
                    + "(more than one in a thousand)")
            }
            // And by magnitude: a decision kept is not enough (a value head
            // left reading the recipient keeps every move).
            for (name, difference) in [("self-patch", measured.selfPatchMax)] + (full ? [("positive control", measured.positiveMax)] : [])
            where difference > controlOutputTolerance {
                throw ControlError(message: "block \(block): \(name)'s largest output difference \(difference) exceeds "
                    + "\(controlOutputTolerance)")
            }
            for i in 0..<n { blockResults[i].append(measured.results[i]) }
        }
        let lines = pairs.indices.map { i in
            let pair = pairs[i]
            return PairLine(
                puzzle: pair.probe.name, puzzleIndex: pair.puzzleIndex, category: pair.probe.category.rawValue,
                donorFEN: FENParser.fen(from: pair.probe.state), recipientFEN: FENParser.fen(from: pair.edited),
                edit: pair.edit, editSquareName: pair.edit.squareName, accepted: pair.accepted.map(\.move.uci),
                rival: pair.rival.move.uci, unrelatedDonorPuzzle: pairs[unrelated[i]].probe.name,
                flipConfirmed: donorProduction.solved[i] == 1 && recipientProduction.solved[i] == 0, blocks: blockResults[i])
        }
        return (lines, controls)
    }

    /// One block's measurements over every pair.
    struct BlockMeasurement {
        var results: [BlockResult]
        var donorIntact: AblationPassRecord
        var recipientIntact: AblationPassRecord
        var selfPatchMax: Double
        var selfPatchSolveDifferences: Int
        var positiveMax: Double
        var positiveSolveDifferences: Int
    }

    /// Block `block`'s controls and restore measures over every pair, `chunk`
    /// pairs per submission; `donors` / `selves` are P's and Q's activations
    /// at the network's injection sites, row i for pair i.
    static func measureBlock(block: Int, network: ChessNetwork, pairs: [MinedPair], unrelated: [Int],
                                     donorBoards: [[Float]], recipientBoards: [[Float]], recipientProbes: [TacticalProbe],
                                     donors: [AblationSiteID: [Float]], selves: [AblationSiteID: [Float]], radius: Int,
                                     chunk: Int, classes: Int) throws -> BlockMeasurement {
        let sites = network.ablationSites
        var measurement = BlockMeasurement(
            results: [], donorIntact: AblationPassRecord(classes: classes), recipientIntact: AblationPassRecord(classes: classes),
            selfPatchMax: 0, selfPatchSolveDifferences: 0, positiveMax: 0, positiveSolveDifferences: 0)
        var start = 0
        while start < pairs.count {
            let end = min(start + chunk, pairs.count)
            let rows = Array(start..<end)
            let chunkPairs = Array(pairs[start..<end])
            let count = rows.count
            let recipientPlanes = AblationMapCLI.concatenated(recipientBoards[start..<end])
            let donorPlanes = AblationMapCLI.concatenated(donorBoards[start..<end])
            func fills(_ source: [AblationSiteID: [Float]], rows: [Int]) throws -> [AblationSiteID: ChessNetwork.ResidentInjectionFill] {
                var out: [AblationSiteID: ChessNetwork.ResidentInjectionFill] = [:]
                for site in sites {
                    guard let values = source[site.id] else { throw AblationError.passFailed("no activations of \(site.id)") }
                    out[site.id] = try network.makeResidentInjectionFill(
                        site: site.id, values: gather(values, rows: rows, elements: site.fillElementCount), count: rows.count)
                }
                return out
            }
            let matched = try fills(donors, rows: rows)
            let unrelatedFills = try fills(donors, rows: rows.map { unrelated[$0] })
            let ownFills = try fills(selves, rows: rows)
            let units = Dictionary(uniqueKeysWithValues: sites.map { ($0.id, $0.unitCount) })
            func keeps(_ squares: [Int]) -> [AblationSiteID: [Float]] {
                units.mapValues { ActivationPatching.keep(patching: squares, units: $0) }
            }
            func margins(_ result: ChessNetwork.InjectionPassResult, of chunkPairs: [MinedPair]) -> [Double] {
                result.policy.withUnsafeBufferPointer { buffer in
                    chunkPairs.indices.map { k in
                        let logits = UnsafeBufferPointer(rebasing: buffer[(k * ChessNetwork.policySize)..<((k + 1) * ChessNetwork.policySize)])
                        return ActivationPatching.frozenMargin(logits: logits, accepted: chunkPairs[k].accepted, rival: chunkPairs[k].rival)
                    }
                }
            }
            let all = Array(0..<64)
            // Intact (every unit kept; the fills are never read).
            let recipientBase = try inject(network, boards: recipientPlanes, count: count, keeps: [:], fills: ownFills)
            let donorBase = try inject(network, boards: donorPlanes, count: count, keeps: [:], fills: matched)
            _ = try measurement.recipientIntact.append(probes: recipientProbes[start..<end], policy: recipientBase.policy,
                                                       valueProbs: recipientBase.valueProbs)
            _ = try measurement.donorIntact.append(probes: ArraySlice(chunkPairs.map(\.probe)), policy: donorBase.policy,
                                                   valueProbs: donorBase.valueProbs)
            let mQ = margins(recipientBase, of: chunkPairs)
            let mP = margins(donorBase, of: chunkPairs)
            func restore(_ result: ChessNetwork.InjectionPassResult, positions: [Int]) -> [Double?] {
                let patched = margins(result, of: positions.map { chunkPairs[$0] })
                return positions.indices.map { ActivationPatching.restoreFraction(patched: patched[$0], recipient: mQ[positions[$0]], donor: mP[positions[$0]]) }
            }
            let everyone = Array(0..<count)
            // Controls: self-patch and the positive control.
            let selfPatched = try inject(network, boards: recipientPlanes, count: count, keeps: keeps(all), fills: ownFills)
            measurement.selfPatchMax = try largest(measurement.selfPatchMax, outputDifference(selfPatched, recipientBase),
                                                   control: "self-patch")
            var selfRecord = AblationPassRecord(classes: classes)
            _ = try selfRecord.append(probes: recipientProbes[start..<end], policy: selfPatched.policy,
                                      valueProbs: selfPatched.valueProbs)
            let recipientSolved = Array(measurement.recipientIntact.solved.suffix(count))
            measurement.selfPatchSolveDifferences += zip(selfRecord.solved, recipientSolved).filter { $0 != $1 }.count
            let fullMatched = try inject(network, boards: recipientPlanes, count: count, keeps: keeps(all), fills: matched)
            measurement.positiveMax = try largest(measurement.positiveMax, outputDifference(fullMatched, donorBase),
                                                  control: "positive control")
            var positiveRecord = AblationPassRecord(classes: classes)
            _ = try positiveRecord.append(probes: ArraySlice(chunkPairs.map(\.probe)), policy: fullMatched.policy,
                                          valueProbs: fullMatched.valueProbs)
            let donorSolved = Array(measurement.donorIntact.solved.suffix(count))
            measurement.positiveSolveDifferences += zip(positiveRecord.solved, donorSolved).filter { $0 != $1 }.count
            let fullMatchedRestore = restore(fullMatched, positions: everyone)
            let fullUnrelated = try inject(network, boards: recipientPlanes, count: count, keeps: keeps(all), fills: unrelatedFills)
            let fullUnrelatedRestore = restore(fullUnrelated, positions: everyone)
            // The restore map: one submission per encoder square.
            var squaresMatched = Array(repeating: [Double?](repeating: nil, count: 64), count: count)
            var squaresUnrelated = squaresMatched
            for square in 0..<64 {
                let matchedResult = try inject(network, boards: recipientPlanes, count: count, keeps: keeps([square]), fills: matched)
                let unrelatedResult = try inject(network, boards: recipientPlanes, count: count, keeps: keeps([square]),
                                                 fills: unrelatedFills)
                let matchedRestore = restore(matchedResult, positions: everyone)
                let unrelatedRestore = restore(unrelatedResult, positions: everyone)
                for k in 0..<count {
                    let boardSquare = ActivationPatching.boardSquare(encoder: square, mover: chunkPairs[k].probe.state.currentPlayer)
                    squaresMatched[k][boardSquare] = matchedRestore[k]
                    squaresUnrelated[k][boardSquare] = unrelatedRestore[k]
                }
            }
            // The receptive field around the removed square, grouped by that
            // square in the encoder frame (one keep per group).
            var groups: [Int: [Int]] = [:]
            for k in 0..<count {
                let pair = chunkPairs[k]
                groups[ActivationPatching.encoderSquare(pair.edit.square, mover: pair.probe.state.currentPlayer), default: []].append(k)
            }
            var regionMatched = [Double?](repeating: nil, count: count)
            var regionUnrelated = regionMatched
            var regionSquares = Array(repeating: [Int](), count: count)
            var regionBaselines = Array(repeating: (donor: Double.nan, recipient: Double.nan), count: count)
            for (center, members) in groups.sorted(by: { $0.key < $1.key }) {
                let squares = ActivationPatching.region(around: center, radius: radius)
                let memberRows = members.map { rows[$0] }
                let planes = AblationMapCLI.concatenated(ArraySlice(memberRows.map { recipientBoards[$0] }))
                let donorGroupPlanes = AblationMapCLI.concatenated(ArraySlice(memberRows.map { donorBoards[$0] }))
                let groupPairs = members.map { chunkPairs[$0] }
                // The group's own baselines and donor values, at the group's
                // batch shape (bf16 values can depend on it), so a region
                // covering the whole board restores exactly what the full
                // patch does.
                let zeros = try zeroFills(network, count: members.count)
                let groupQ = margins(try inject(network, boards: planes, count: members.count, keeps: [:], fills: zeros),
                                     of: groupPairs)
                let donorGroup = try inject(network, boards: donorGroupPlanes, count: members.count, keeps: [:], fills: zeros,
                                            readsSites: true)
                let groupP = margins(donorGroup, of: groupPairs)
                let groupMatched = try fills(donorGroup.sites, rows: Array(0..<members.count))
                let matchedResult = try inject(network, boards: planes, count: members.count, keeps: keeps(squares),
                                               fills: groupMatched)
                let unrelatedResult = try inject(network, boards: planes, count: members.count, keeps: keeps(squares),
                                                 fills: try fills(donors, rows: memberRows.map { unrelated[$0] }))
                let matchedPatched = margins(matchedResult, of: groupPairs)
                let unrelatedPatched = margins(unrelatedResult, of: groupPairs)
                for (j, k) in members.enumerated() {
                    regionMatched[k] = ActivationPatching.restoreFraction(patched: matchedPatched[j], recipient: groupQ[j],
                                                                          donor: groupP[j])
                    regionUnrelated[k] = ActivationPatching.restoreFraction(patched: unrelatedPatched[j], recipient: groupQ[j],
                                                                            donor: groupP[j])
                    regionBaselines[k] = (groupP[j], groupQ[j])
                    let mover = chunkPairs[k].probe.state.currentPlayer
                    regionSquares[k] = squares.map { ActivationPatching.boardSquare(encoder: $0, mover: mover) }.sorted()
                }
            }
            for k in 0..<count {
                measurement.results.append(BlockResult(
                    block: block, marginDonor: mP[k], marginRecipient: mQ[k], fullMatched: fullMatchedRestore[k], fullUnrelated: fullUnrelatedRestore[k],
                    regionMatched: regionMatched[k], regionUnrelated: regionUnrelated[k],
                    regionMarginDonor: regionBaselines[k].donor, regionMarginRecipient: regionBaselines[k].recipient,
                    regionSquares: regionSquares[k],
                    squaresMatched: squaresMatched[k], squaresUnrelated: squaresUnrelated[k]))
            }
            start = end
        }
        return measurement
    }
}
