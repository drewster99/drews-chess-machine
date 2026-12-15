import CryptoKit
import Foundation
import MetalPerformanceShadersGraph
import os

/// `--negadv-audit <trainer-state model> --negadv-corpus <id or folder> --negadv-seed <n> --negadv-out <new folder>
/// [--negadv-batches 4] [--negadv-buffer-positions 400000] [--negadv-corpus-start-game 0]
/// [--negadv-later <model,model,…>] [--stockfish <engine> --stockfish-cache <folder> [--stockfish-depth 14]
/// [--stockfish-engines 4]]`: B6, the negative-advantage audit
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, "B1-B6"; arithmetic
/// in `NegativeAdvantageAudit`).
///
/// **An offline snapshot, never the live trainer.** The trainer-state file is
/// read once (its SHA-256 recorded before and after) and restored into a
/// trainer this command builds (`restoreExactly`), configured from the file's
/// own lineage parameter snapshot (`SharpnessCLI.recordedParameters`,
/// `ReplayParams`), the way an exact corpus-replay resume configures one. No
/// other process is opened. The trainer's weights, velocity, step clock and
/// dropout state are hashed before and after: the audit runs forward passes
/// only and must leave them identical (probe isolation).
///
/// **Batches** come from the elite corpus fed the way corpus replay feeds it
/// (`SharpnessCLI.fillBuffer`, `CorpusReplayFeeder`) and are drawn by the
/// run's sampler settings under the analysis stream
/// `probe.negadv_audit.<trainer step>` (seeded by `--negadv-seed`). For each
/// batch the trainer network's value baseline (`computeValueBaselineGPU`, the
/// step's own function) and policy logits (one training-mode forward of the
/// whole batch, so BatchNorm uses the batch's statistics as the step does;
/// dropout is not applied — the recorded runs train without it, and a file
/// with dropout is refused) give the advantage and both branches' gradients
/// at the logits.
///
/// **Reported:** the pushed-down samples (Â < 0 with more than one legal
/// move) by F1 move type and phase; the gradient share of the unlikelihood
/// branch at the logits, Σ‖g_neg‖ / (Σ‖g_pos‖ + Σ‖g_neg‖); and, for each
/// pushed-down (position, move), whether a later checkpoint of `--negadv-later`
/// ranks it top 1 there ("plays") and, with `--stockfish`, whether it is sound
/// (B1's loss against Stockfish's best move ≤ 50 cp on the position; the
/// position is the replay buffer's mirrored, White-to-move board). One forward
/// pass cannot show a later model winning with the move, so no outcome is
/// inferred.
///
/// Exit status: 0 done; 280 usage; 281 model, corpus or later checkpoint
/// unusable; 282 output unusable; 283 a pass failed; 284 the snapshot changed;
/// 285 engine failure.
enum NegativeAdvantageAuditCLI {
    static let flag = "--negadv-audit"
    static let corpusFlag = "--negadv-corpus"
    static let seedFlag = "--negadv-seed"
    static let outFlag = "--negadv-out"
    static let batchesFlag = "--negadv-batches"
    static let bufferPositionsFlag = "--negadv-buffer-positions"
    static let startGameFlag = "--negadv-corpus-start-game"
    static let laterFlag = "--negadv-later"
    static let defaultBatches = 4
    static let defaultBufferPositions = 400_000
    /// B6's "sound": B1's loss against Stockfish's best move at most this.
    static let soundLossCentipawns = 50
    static let schema = 1

    private enum ExitCode: Int32 {
        case usage = 280
        case inputUnusable = 281
        case outputUnusable = 282
        case passFailed = 283
        case snapshotChanged = 284
        case engineFailed = 285
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[NEGADV] " + message + "\n").utf8))
        SessionLogger.shared.log("[NEGADV] " + message)
    }

    /// One pushed-down sample.
    struct Pushed {
        let batch: Int
        let index: Int
        /// The sample's planes (the replay buffer's encoding), for the later
        /// checkpoints' forward passes.
        let planes: [Float]
        /// The buffer's board, mirrored so the mover is White.
        let state: GameState
        let legal: [ChessMove]
        let move: ChessMove
        let rawAdvantage: Double
        let normalizedAdvantage: Double
        let playedProbability: Double
        let negativeGradientNorm: Double
        let moveTypes: [String]
        let phase: String
    }

    /// The command line, parsed.
    struct Options {
        let arguments: InsightCLIArguments
        let modelURL: URL
        let outURL: URL
        let seed: UInt64
        let batches: Int
        let bufferPositions: Int
        let startGame: Int
        let laterURLs: [URL]
        let corpusArgument: String

        static func parse(_ rawArgs: [String]) throws -> Options {
            let arguments = try InsightCLIArguments(rawArgs, command: flag, valueFlags: [
                flag, corpusFlag, seedFlag, outFlag, batchesFlag, bufferPositionsFlag, startGameFlag, laterFlag,
                StockfishLossCLI.engineFlag, StockfishLossCLI.cacheFlag, StockfishLossCLI.depthFlag,
                StockfishLossCLI.enginesFlag])
            let seedText = try arguments.required(seedFlag)
            guard let seed = UInt64(strictDecimal: seedText) else {
                throw InsightCLIArguments.UsageError(message: "\(seedFlag) is a decimal UInt64, not '\(seedText)'")
            }
            var startGame = 0
            if let raw = arguments.values[startGameFlag] {
                guard let value = Int(raw), value >= 0 else {
                    throw InsightCLIArguments.UsageError(message: "\(startGameFlag) is a whole number ≥ 0, not '\(raw)'")
                }
                startGame = value
            }
            let laterURLs = (arguments.values[laterFlag] ?? "").split(separator: ",").map {
                URL(fileURLWithPath: (String($0).trimmingCharacters(in: .whitespaces) as NSString).expandingTildeInPath)
            }
            guard (arguments.values[StockfishLossCLI.engineFlag] == nil) == (arguments.values[StockfishLossCLI.cacheFlag] == nil) else {
                throw InsightCLIArguments.UsageError(message: "\(StockfishLossCLI.engineFlag) and \(StockfishLossCLI.cacheFlag) go together")
            }
            return Options(arguments: arguments, modelURL: try arguments.url(flag), outURL: try arguments.url(outFlag), seed: seed,
                           batches: try arguments.positiveInt(batchesFlag, defaultValue: defaultBatches),
                           bufferPositions: try arguments.positiveInt(bufferPositionsFlag, defaultValue: defaultBufferPositions),
                           startGame: startGame, laterURLs: laterURLs, corpusArgument: try arguments.required(corpusFlag))
        }
    }

    /// The snapshot file, read once, and the trainer it is restored into,
    /// configured from the file's own lineage parameters. Refuses what the
    /// audit cannot reproduce (Engram indices, dropout, another negative
    /// branch or smoothing form), each named.
    struct Restored {
        let file: ModelCheckpointFile
        let identity: AblationRunFolder.ModelIdentity
        let absentFromRecord: [String]
        let replayParams: ReplayParams
        let trainer: ChessTrainer
        let trainerStep: Int

        static func load(modelURL: URL, seed: UInt64) throws -> Restored {
            let (file, identity) = try AblationRunFolder.loadModel(at: modelURL)
            let (parameters, absentFromRecord) = try SharpnessCLI.recordedParameters(of: file, path: modelURL.path)
            let replayParams = try ReplayParams(parameters)
            let snapshot = try TrainerResumeSnapshot(checkpoint: file, fileName: modelURL.lastPathComponent)
            let trainerStep = snapshot.schedule.completedTrainSteps
            let hyperparameters = replayParams.trainer
            guard file.architecture.engram == nil else {
                throw AblationError.passFailed("the audit computes no Engram indices; an Engram model is refused")
            }
            guard hyperparameters.dropoutRate == 0 else {
                throw AblationError.passFailed("the run trained with dropout \(hyperparameters.dropoutRate); the audit's "
                    + "forward pass has none, so its logits would not be the step's")
            }
            guard hyperparameters.negativeAdvantagePolicyLoss == .unlikelihood else {
                throw AblationError.passFailed("the run's negative branch is \(hyperparameters.negativeAdvantagePolicyLoss), "
                    + "not the unlikelihood this audit is about")
            }
            guard hyperparameters.policyLabelSmoothingMode == .fixedTotal else {
                throw AblationError.passFailed("the audit's positive target is the fixed-total form; the run used "
                    + "\(hyperparameters.policyLabelSmoothingMode)")
            }
            let trainer = try ChessTrainer(
                dropoutStream: DCMRandomStreams(masterSeed: seed).generator(.probe(name: "negadv_audit.dropout", trainerStep: trainerStep)),
                hyperparameters: hyperparameters, arch: file.architecture, initialization: .overwrittenByLoad)
            try runBlocking { try await trainer.restoreExactly(from: snapshot, schedule: .keepConfigured) }
            return Restored(file: file, identity: identity, absentFromRecord: absentFromRecord, replayParams: replayParams,
                            trainer: trainer, trainerStep: trainerStep)
        }
    }

    /// The trainer's state digest: weights and velocity, step clock, dropout.
    static func trainerDigest(_ trainer: ChessTrainer) throws -> String {
        let weights = try runBlocking { try await trainer.exportTrainerWeights() }
        let dropout = try runBlocking { try await trainer.captureDropoutState() }
        var hasher = SHA256()
        for tensor in weights {
            tensor.withUnsafeBytes { hasher.update(bufferPointer: $0) }
        }
        hasher.update(data: Data("\(trainer.completedTrainSteps)|\(dropout.words.map(String.init).joined(separator: ","))".utf8))
        return AblationRunFolder.hex(hasher.finalize())
    }

    /// Never returns when the command is on the command line.
    @MainActor
    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }
        SessionLogger.shared.start()
        let options: Options
        do {
            options = try Options.parse(rawArgs)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        let arguments = options.arguments, modelURL = options.modelURL, outURL = options.outURL, seed = options.seed
        let batches = options.batches, bufferPositions = options.bufferPositions, startGame = options.startGame
        let laterURLs = options.laterURLs, corpusArgument = options.corpusArgument
        guard let corpusDirectory = DrewsChessMachineApp.resolveCorpusDirectory(corpusArgument) else {
            fail("error: no corpus.json at '\(corpusArgument)' or under \(CorpusPaths.corporaDir.path)", code: .inputUnusable)
        }
        do {
            guard try FileSafety.existingItem(at: outURL) == nil else {
                fail("error: \(outURL.path) exists; the audit is written to a new folder", code: .outputUnusable)
            }
        } catch {
            fail("error: \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        let started = Date()

        // The snapshot, read once, and the trainer it is restored into.
        let restored: Restored
        do {
            restored = try Restored.load(modelURL: modelURL, seed: seed)
        } catch {
            fail("error: \(modelURL.path): \(error.localizedDescription)", code: .inputUnusable)
        }
        let file = restored.file, identity = restored.identity, fileSHA256Before = restored.identity.fileSHA256
        let absentFromRecord = restored.absentFromRecord, replayParams = restored.replayParams
        let trainer = restored.trainer, trainerStep = restored.trainerStep
        let digestBefore: String
        do {
            digestBefore = try trainerDigest(trainer)
        } catch {
            fail("error: trainer state: \(error.localizedDescription)", code: .passFailed)
        }
        say("snapshot \(identity.modelID) at trainer step \(trainerStep) restored; filling the buffer")

        // The buffer and the batches.
        let batchSize = replayParams.trainingBatchSize
        let streamName = DCMStream.probe(name: "negadv_audit", trainerStep: trainerStep).name
        let buffer: ReplayBuffer
        let feedTally: CorpusReplayFeedTally
        let corpusID: String
        do {
            let corpus = try GameCorpus.openReadOnly(directory: corpusDirectory)
            corpusID = corpus.corpusID
            let games = try SharpnessCLI.loadGames(of: corpus, startGame: startGame, positionBudget: bufferPositions)
            (buffer, feedTally) = try SharpnessCLI.fillBuffer(
                architecture: file.architecture, games: games, bufferPositions: bufferPositions,
                constraints: replayParams.samplingConstraints,
                sampler: DCMRandomStreams(masterSeed: seed).generator(.probe(name: "negadv_audit", trainerStep: trainerStep)))
            guard buffer.count >= batchSize else {
                throw AblationError.passFailed("the buffer holds \(buffer.count) positions, fewer than one \(batchSize)-position batch")
            }
        } catch {
            fail("error: \(corpusDirectory.path): \(error.localizedDescription)", code: .inputUnusable)
        }
        let epsilon = Double(replayParams.trainer.policyLabelSmoothingEpsilon)
        let floatsPerBoard = file.architecture.inputPlanes * 64
        guard buffer.reconstructedStride == floatsPerBoard else {
            fail("error: the buffer draws \(buffer.reconstructedStride) floats per board, the network reads \(floatsPerBoard)",
                 code: .passFailed)
        }
        var pushed: [Pushed] = []
        var batchRows: [[String: Any]] = []
        var positiveNormTotal = 0.0, negativeNormTotal = 0.0, samples = 0, skipped = 0
        for batch in 0..<batches {
            do {
                let audited = try auditBatch(batch, buffer: buffer, network: trainer.network, count: batchSize,
                                             floatsPerBoard: floatsPerBoard, drawPenalty: replayParams.trainer.drawPenalty,
                                             epsilon: epsilon)
                pushed += audited.pushed
                positiveNormTotal += audited.positiveNorm
                negativeNormTotal += audited.negativeNorm
                samples += audited.samples
                skipped += audited.skipped
                batchRows.append(audited.row)
                say("batch \(batch): \(audited.pushed.count) of \(batchSize) pushed down "
                    + String(format: "(%.0f s)", Date().timeIntervalSince(started)))
            } catch {
                fail("error: batch \(batch): \(error.localizedDescription)", code: .passFailed)
            }
        }

        // Probe isolation: the snapshot is unchanged, on disk and in the trainer.
        do {
            let digestAfter = try trainerDigest(trainer)
            let fileAfter = try AblationRunFolder.fileSHA256(at: modelURL)
            guard digestAfter == digestBefore, fileAfter == fileSHA256Before else {
                fail("error: the snapshot changed during the audit (trainer \(digestBefore) → \(digestAfter), file "
                     + "\(fileSHA256Before) → \(fileAfter)); nothing was written", code: .snapshotChanged)
            }
        } catch {
            fail("error: re-reading the snapshot: \(error.localizedDescription)", code: .passFailed)
        }

        // Later checkpoints: does one rank the pushed-down move first?
        let plays: [[Bool]], laterRows: [[String: Any]]
        do {
            (plays, laterRows) = try laterPlays(laterURLs, encoding: file.architecture.inputEncoding, pushed: pushed)
        } catch {
            fail("error: later checkpoints: \(error.localizedDescription)", code: .inputUnusable)
        }
        let playedLater = pushed.indices.map { i in plays.contains { $0[i] } }

        // Soundness of the moves a later checkpoint plays (B1's rules).
        var soundLoss: [Int: Int] = [:]
        var engineReport: Any = NSNull()
        if let engine = arguments.optionalURL(StockfishLossCLI.engineFlag), let cache = arguments.optionalURL(StockfishLossCLI.cacheFlag) {
            do {
                let depth = try arguments.positiveInt(StockfishLossCLI.depthFlag, defaultValue: StockfishLossCLI.defaultDepth)
                let count = min(try arguments.positiveInt(StockfishLossCLI.enginesFlag, defaultValue: StockfishLossCLI.maximumEngines),
                                StockfishLossCLI.maximumEngines)
                let targets = pushed.indices.filter { playedLater[$0] }
                let losses = try soundness(of: targets.map { pushed[$0] }, engineURL: engine.resolvingSymlinksInPath(),
                                           cacheFolder: cache, depth: depth, engines: count)
                for (k, target) in targets.enumerated() { soundLoss[target] = losses.losses[k] }
                engineReport = losses.engine
            } catch {
                fail("error: Stockfish: \(error.localizedDescription)", code: .engineFailed)
            }
        }

        // The report.
        let rows: Data, groups: [[String: Any]]
        do {
            (rows, groups) = try pushedRows(pushed, plays: plays, playedLater: playedLater, soundLoss: soundLoss)
        } catch {
            fail("error: encoding the rows: \(error.localizedDescription)", code: .outputUnusable)
        }
        var report: [String: Any] = ["schema": schema, "kind": "negative_advantage_audit", "build": BuildInfo.buildNumber,
                                     "git": BuildInfo.gitHash]
        report["snapshot"] = ["path": modelURL.path, "model_id": identity.modelID, "file_sha256": fileSHA256Before,
                              "trainer_step": trainerStep, "trainer_state_sha256": digestBefore, "unchanged_after": true] as [String: Any]
        report["parameters_absent_from_record"] = absentFromRecord
        report["corpus"] = ["id": corpusID, "path": corpusDirectory.path, "start_game": startGame, "buffer_positions": buffer.count,
                            "games_fed": feedTally.games, "games_rejected": feedTally.rejected,
                            "games_skipped": feedTally.skipped] as [String: Any]
        report["sampler"] = ["seed": String(seed), "stream": streamName, "stream_derivation": DCMRandomStreams.derivationVersion,
                             "batch_size": batchSize, "batches": batches] as [String: Any]
        report["loss"] = ["negative_branch": "unlikelihood", "positive_target": "fixed_total", "label_smoothing_epsilon": epsilon,
                          "draw_penalty": Double(replayParams.trainer.drawPenalty),
                          "advantage_power_floor": ChessTrainer.advantagePowerFloor,
                          "advantage_norm_epsilon": ChessTrainer.advantageNormEpsilon] as [String: Any]
        report["samples"] = samples
        report["samples_skipped_played_not_legal"] = skipped
        let normTotal = positiveNormTotal + negativeNormTotal
        report["gradient_share_at_logits"] = ["negative": normTotal > 0 ? negativeNormTotal / normTotal : 0,
                                              "positive_norm_sum": positiveNormTotal,
                                              "negative_norm_sum": negativeNormTotal] as [String: Any]
        report["batches_detail"] = batchRows
        report["later_checkpoints"] = laterRows
        report["stockfish"] = engineReport
        report["sound_loss_centipawns"] = soundLossCentipawns
        report["groups"] = groups
        report["seconds"] = Date().timeIntervalSince(started)
        do {
            _ = try FileSafety.createNewDirectory(at: outURL)
            _ = try FileSafety.writeNewFile(rows, at: outURL.appendingPathComponent("pushed_down.jsonl"))
            _ = try FileSafety.writeNewFile(try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys, .prettyPrinted]),
                                            at: outURL.appendingPathComponent("report.json"))
        } catch {
            fail("error: \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        say(String(format: "done in %.0f s: %@", Date().timeIntervalSince(started), outURL.path))
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    /// For each later checkpoint, which pushed-down moves it ranks first, and
    /// its report row.
    static func laterPlays(_ urls: [URL], encoding: InputEncoding, pushed: [Pushed]) throws
        -> (plays: [[Bool]], rows: [[String: Any]]) {
        var plays: [[Bool]] = []
        var rows: [[String: Any]] = []
        for url in urls {
            let (laterFile, laterIdentity) = try AblationRunFolder.loadModel(at: url)
            guard laterFile.architecture.inputEncoding == encoding else {
                throw AblationError.passFailed("\(url.path) encodes \(laterFile.architecture.inputEncoding.rawValue), "
                    + "the buffer \(encoding.rawValue)")
            }
            let top = try topMoves(laterFile, pushed: pushed)
            let column = zip(top, pushed).map { $0.0 == $0.1.move }
            plays.append(column)
            var row: [String: Any] = ["path": url.path, "model_id": laterIdentity.modelID, "file_sha256": laterIdentity.fileSHA256,
                                      "plays_pushed_down": column.filter { $0 }.count]
            row["training_step"] = laterFile.metadata.trainerSchedule.map { $0.completedTrainSteps as Any } ?? NSNull()
            rows.append(row)
            say("\(url.lastPathComponent): plays \(column.filter { $0 }.count) of \(pushed.count) pushed-down moves")
        }
        return (plays, rows)
    }

    /// One audited batch: its pushed-down samples, both branches' summed
    /// gradient norms at the logits, and its report row.
    struct AuditedBatch {
        let pushed: [Pushed]
        let positiveNorm: Double
        let negativeNorm: Double
        let samples: Int
        let skipped: Int
        let row: [String: Any]
    }

    static func auditBatch(_ batch: Int, buffer: ReplayBuffer, network: ChessNetwork, count: Int, floatsPerBoard: Int,
                           drawPenalty: Float, epsilon: Double) throws -> AuditedBatch {
        let drawn = try drawBatch(buffer: buffer, count: count, floatsPerBoard: floatsPerBoard, drawPenalty: drawPenalty)
        let baseline = try valueBaseline(network, boards: drawn.boards, count: count)
        let logits = try policyLogits(network, boards: drawn.boards, count: count)
        let advantage = NegativeAdvantageAudit.advantages(outcomes: drawn.zs, baseline: baseline)
        var pushed: [Pushed] = []
        var positiveNorm = 0.0, negativeNorm = 0.0, samples = 0, skipped = 0
        for index in 0..<count {
            let planes = Array(drawn.boards[(index * floatsPerBoard)..<((index + 1) * floatsPerBoard)])
            let state = try planes.withUnsafeBufferPointer { buffer -> GameState in
                guard let base = buffer.baseAddress else { throw AblationError.passFailed("sample \(index) has no planes") }
                return BoardEncoder.decodeSynthetic(from: base)
            }
            let legal = MoveGenerator.legalMoves(for: state)
            let legalIndices = legal.map { PolicyEncoding.policyIndex($0, currentPlayer: .white) }
            let played = Int(drawn.moves[index])
            guard let move = legal.first(where: { PolicyEncoding.policyIndex($0, currentPlayer: .white) == played }) else {
                skipped += 1
                continue
            }
            let rowLogits = Array(logits[(index * ChessNetwork.policySize)..<((index + 1) * ChessNetwork.policySize)])
            let normalized = advantage.normalized[index]
            let gradients = NegativeAdvantageAudit.branchGradients(
                logits: rowLogits, legal: legalIndices, played: played, normalizedAdvantage: normalized, epsilon: epsilon)
            let gNegative = NegativeAdvantageAudit.norm(gradients.negative)
            positiveNorm += NegativeAdvantageAudit.norm(gradients.positive)
            negativeNorm += gNegative
            samples += 1
            guard gNegative > 0 else { continue }
            let labels = try BoardConceptLabels(state)
            let types = try labels.moveTypes(move)
            pushed.append(Pushed(batch: batch, index: index, planes: planes, state: state, legal: legal, move: move,
                                 rawAdvantage: advantage.raw[index], normalizedAdvantage: normalized,
                                 playedProbability: NegativeAdvantageAudit.softmax(rowLogits)[played],
                                 negativeGradientNorm: gNegative, moveTypes: moveTypeNames(types), phase: labels.phaseLabel))
        }
        let total = positiveNorm + negativeNorm
        let row: [String: Any] = ["batch": batch, "positions": count, "pushed_down": pushed.count,
                                  "advantage_mean_square": advantage.meanSquare, "gradient_norm_positive": positiveNorm,
                                  "gradient_norm_negative": negativeNorm, "negative_share": total > 0 ? negativeNorm / total : 0]
        return AuditedBatch(pushed: pushed, positiveNorm: positiveNorm, negativeNorm: negativeNorm, samples: samples,
                            skipped: skipped, row: row)
    }

    /// The pushed-down rows (JSON lines) and their groups ("all", by phase,
    /// by move type): counts, mean Â and p(played), summed gradient norm,
    /// how many a later checkpoint plays, how many were evaluated and sound.
    static func pushedRows(_ pushed: [Pushed], plays: [[Bool]], playedLater: [Bool],
                           soundLoss: [Int: Int]) throws -> (rows: Data, groups: [[String: Any]]) {
        struct Group {
            var count = 0, plays = 0, sound = 0, evaluated = 0
            var advantage = 0.0, probability = 0.0, gradient = 0.0
        }
        var groups: [String: Group] = [:]
        var rows = Data()
        for (i, sample) in pushed.enumerated() {
            for key in ["all", "phase:\(sample.phase)"] + sample.moveTypes.map({ "move:\($0)" }) {
                var group = groups[key, default: Group()]
                group.count += 1
                group.advantage += sample.normalizedAdvantage
                group.probability += sample.playedProbability
                group.gradient += sample.negativeGradientNorm
                if playedLater[i] { group.plays += 1 }
                if let loss = soundLoss[i] {
                    group.evaluated += 1
                    if loss <= soundLossCentipawns { group.sound += 1 }
                }
                groups[key] = group
            }
            var row: [String: Any] = [
                "batch": sample.batch, "index": sample.index, "fen": FENParser.fen(from: sample.state), "move": sample.move.uci,
                "advantage": sample.rawAdvantage, "normalized_advantage": sample.normalizedAdvantage,
                "played_probability": sample.playedProbability, "negative_gradient_norm": sample.negativeGradientNorm,
                "move_types": sample.moveTypes, "phase": sample.phase, "plays_later": plays.map { $0[i] },
            ]
            row["loss_vs_stockfish_best"] = soundLoss[i].map { $0 as Any } ?? NSNull()
            rows.append(try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]))
            rows.append(Data("\n".utf8))
        }
        let summary = groups.keys.sorted().compactMap { key -> [String: Any]? in
            guard let group = groups[key] else { return nil }
            let n = Double(group.count)
            return ["group": key, "pushed_down": group.count, "mean_normalized_advantage": group.advantage / n,
                    "mean_played_probability": group.probability / n, "negative_gradient_norm_sum": group.gradient,
                    "played_later": group.plays, "evaluated": group.evaluated, "sound": group.sound]
        }
        return (rows, summary)
    }

    static func moveTypeNames(_ types: BoardConceptLabels.MoveTypes) -> [String] {
        var names: [String] = []
        if types.contains(.capture) { names.append("capture") }
        if types.contains(.check) { names.append("check") }
        if types.contains(.promotion) { names.append("promotion") }
        if types.contains(.underpromotion) { names.append("underpromotion") }
        if types.contains(.castling) { names.append("castling") }
        if types.contains(.enPassant) { names.append("en_passant") }
        return names.isEmpty ? ["quiet"] : names
    }

    /// One batch drawn by the buffer's sampler, with the trainer's draw
    /// penalty applied to its outcomes.
    struct DrawnBatch {
        let boards: [Float]
        let moves: [Int32]
        let zs: [Float]
    }

    static func drawBatch(buffer: ReplayBuffer, count: Int, floatsPerBoard: Int, drawPenalty: Float) throws -> DrawnBatch {
        var boards = [Float](repeating: 0, count: count * floatsPerBoard)
        var moves = [Int32](repeating: 0, count: count)
        var zs = [Float](repeating: 0, count: count)
        let drawn = boards.withUnsafeMutableBufferPointer { b in
            moves.withUnsafeMutableBufferPointer { m in
                zs.withUnsafeMutableBufferPointer { z -> Bool in
                    guard let boardBase = b.baseAddress, let moveBase = m.baseAddress, let zBase = z.baseAddress else { return false }
                    guard buffer.sample(count: count, intoBoards: boardBase, moves: moveBase, zs: zBase) else { return false }
                    ChessTrainer.applyDrawPenalty(drawPenalty, to: zBase, count: count)
                    return true
                }
            }
        }
        guard drawn else { throw AblationError.passFailed("the buffer could not draw a batch of \(count)") }
        return DrawnBatch(boards: boards, moves: moves, zs: zs)
    }

    /// The trainer network's value baseline for the batch, through the
    /// training step's own function, waited for and read back.
    static func valueBaseline(_ network: ChessNetwork, boards: [Float], count: Int) throws -> [Float] {
        // MPSGraphTensorData is not Sendable; the lock hands the one reference
        // out of the network's queue after the call has returned.
        let box = OSAllocatedUnfairLock<MPSGraphTensorData?>(uncheckedState: nil)
        try runBlocking {
            try await network.computeValueBaselineGPU(batchBoards: boards, count: count, engramIndices: nil) { data in
                box.withLockUnchecked { $0 = data }
            }
        }
        try network.verifyPendingValueBaseline()
        guard let data = box.withLockUnchecked({ $0 }), data.dataType == .float32 else {
            throw AblationError.passFailed("the value baseline returned no fp32 result")
        }
        var values = [Float](repeating: 0, count: count)
        values.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            data.mpsndarray().readBytes(base, strideBytes: nil)
        }
        guard values.allSatisfy(\.isFinite) else { throw AblationError.passFailed("the value baseline is not finite") }
        return values
    }

    /// The network's raw policy logits for the batch (one submission).
    static func policyLogits(_ network: ChessNetwork, boards: [Float], count: Int) throws -> [Float] {
        let box = OSAllocatedUnfairLock<[Float]>(initialState: [])
        try runBlocking {
            try await network.evaluateBatched(batchBoards: boards, count: count) { policy, _, _ in
                let copied = Array(policy)
                box.withLock { $0 = copied }
            }
        }
        let logits = box.withLock { $0 }
        guard logits.count == count * ChessNetwork.policySize, logits.allSatisfy(\.isFinite) else {
            throw AblationError.passFailed("the policy logits are missing or not finite")
        }
        return logits
    }

    /// Each pushed-down sample's top-1 legal move under `file` (production
    /// inference on the sample's own planes).
    static func topMoves(_ file: ModelCheckpointFile, pushed: [Pushed]) throws -> [ChessMove?] {
        let network = try ChessMPSNetwork(.overwrittenByLoad, arch: file.architecture)
        let baseCount = network.network.trainableVariables.count + network.network.bnRunningStatsVariables.count
        try runBlocking { try await network.network.loadWeights(Array(file.weights.prefix(baseCount))) }
        var out: [ChessMove?] = []
        var start = 0
        while start < pushed.count {
            let end = min(start + ProbeModelCLI.forwardChunkPositions, pushed.count)
            let boards = pushed[start..<end].flatMap(\.planes)
            let logits = try policyLogits(network.network, boards: boards, count: end - start)
            for (offset, sample) in pushed[start..<end].enumerated() {
                let row = offset * ChessNetwork.policySize
                let best = sample.legal.max { a, b in
                    logits[row + PolicyEncoding.policyIndex(a, currentPlayer: .white)]
                        < logits[row + PolicyEncoding.policyIndex(b, currentPlayer: .white)]
                }
                out.append(best)
            }
            start = end
        }
        return out
    }

    /// B1's loss of each sample's move against Stockfish's best move on its
    /// position (the mover's view; terminal children by the rule).
    static func soundness(of samples: [Pushed], engineURL: URL, cacheFolder: URL, depth: Int,
                          engines count: Int) throws -> (losses: [Int], engine: [String: Any]) {
        if try FileSafety.existingItem(at: cacheFolder) == nil { _ = try FileSafety.createNewDirectory(at: cacheFolder) }
        let binarySHA256 = try AblationRunFolder.fileSHA256(at: engineURL)
        let fens = samples.map { FENParser.fen(from: $0.state) }
        return try runBlocking {
            let (engines, identity) = try await StockfishLossCLI.launchEngines(
                engineURL: engineURL, binarySHA256: binarySHA256, depth: depth, count: count, label: "negadv")
            do {
                let cache = try StockfishLoss.loadCache(folder: cacheFolder, engine: identity)
                var jobs: [StockfishLossCLI.Job] = []
                for (k, sample) in samples.enumerated() {
                    jobs.append(StockfishLossCLI.Job(fen: fens[k], move: StockfishLossCLI.bestMoveKey, searchFEN: fens[k]))
                    if let job = StockfishLossCLI.childJob(state: sample.state, fen: fens[k], move: sample.move).job { jobs.append(job) }
                }
                var results = try await StockfishLossCLI.evaluate(jobs, engines: engines, identity: identity, cache: cache,
                                                                  cacheFolder: cacheFolder)
                var bestMoves: [ChessMove] = []
                var bestJobs: [StockfishLossCLI.Job] = []
                for (k, sample) in samples.enumerated() {
                    guard let uci = results[StockfishLoss.cacheKey(fen: fens[k], move: StockfishLossCLI.bestMoveKey)]?.best,
                          let best = ChessMove.parseUCI(uci, legal: sample.legal) else {
                        throw AblationError.passFailed("no Stockfish best move for \(fens[k])")
                    }
                    bestMoves.append(best)
                    if let job = StockfishLossCLI.childJob(state: sample.state, fen: fens[k], move: best).job { bestJobs.append(job) }
                }
                var known = cache
                for (key, found) in results { known[key] = found.score }
                let bestResults = try await StockfishLossCLI.evaluate(bestJobs, engines: engines, identity: identity,
                                                                      cache: known, cacheFolder: cacheFolder)
                results.merge(bestResults) { current, _ in current }
                var losses: [Int] = []
                for (k, sample) in samples.enumerated() {
                    let moveValue = try StockfishLossCLI.moverValue(state: sample.state, fen: fens[k], move: sample.move, results: results)
                    let bestValue = try StockfishLossCLI.moverValue(state: sample.state, fen: fens[k], move: bestMoves[k], results: results)
                    losses.append(StockfishLoss.loss(rightValue: bestValue, playedValue: moveValue))
                }
                for engine in engines { await engine.shutdown() }
                return (losses, ["path": engineURL.path, "binary_sha256": binarySHA256, "id_name": identity.idName,
                                 "depth": depth, "processes": engines.count, "evaluated": samples.count])
            } catch {
                for engine in engines { await engine.shutdown() }
                throw error
            }
        }
    }
}
