import Darwin
import Foundation

/// `--engram-frequency <corpus id or folder> --engram-parameters <file> --engram-model <file>
/// --engram-seed <n> --engram-positions <n>[,<n>…] --engram-out <new folder>`: exact
/// occurrence counts of the 3×3-family Engram feature keys over the positions
/// corpus-replay training draws, written as CSV files and a manifest, then
/// exit (no GUI). Plan: `documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`
/// ("First pass: build plan").
///
/// Why the positions come from training's own draw (decision D5): the
/// question is how often a pattern recurs in what a table would be trained
/// on, so the counted positions are the batches a corpus-replay run samples —
/// the same corpus feed (sealed shards in order from game 0, games replayed by
/// `CorpusReplayFeeder` into a `ReplayBuffer` with the parameters' capacity
/// and sampling constraints and the seed's `sampler` stream, prefill, then
/// `CorpusFeedPhase` feeding before each step) and the same
/// `ReplayBuffer.sample` call per step, with the metadata outputs on the
/// trainer's batch-stats steps as `ChessTrainer` passes them. With a training
/// run's parameters, seed and model, the batches are that run's: every 100th
/// batch is hashed with `BatchHashChain.batchHash` into the manifest, to
/// compare with the run's `[BATCH-HASH]` lines.
///
/// The driving loop is a fresh-start copy of `CorpusReplayRunner`'s (decision
/// E1): game stream with epoch wrap, prefill, per-step feed target. The
/// pieces it drives are the shared ones; the hash comparison guards the copy.
///
/// Reproducibility: every input is explicit — no drawn seed, and the
/// parameters are the file's values over the declared defaults
/// (`TrainingParametersSnapshot.declaredDefaults(overriding:)`), never the
/// GUI's stored settings. The manifest records them all, with the corpus's
/// shards (name, seal SHA-256, games, plies) and the model file's SHA-256.
/// The model file fixes only the input encoding (the feeder needs a network of
/// it); no forward pass runs.
///
/// Threading: everything runs synchronously on the launching thread before
/// the GUI starts, like `--eval-corpus`; nothing touches the GPU beyond
/// building the (unused) network object.
enum EngramFrequencyCLI {

    static let corpusFlag = "--engram-frequency"
    static let parametersFlag = "--engram-parameters"
    static let modelFlag = "--engram-model"
    static let seedFlag = "--engram-seed"
    static let positionsFlag = "--engram-positions"
    static let outFlag = "--engram-out"

    /// How often (in batches) progress is written to stderr.
    static let progressIntervalBatches = 50

    private enum ExitCode: Int32 {
        case usage = 110
        case inputUnusable = 111
        case outputUnusable = 112
        case corpusFailed = 113
        case outputWriteFailed = 114
    }

    // MARK: - Options

    struct Options: Equatable {
        var corpusArgument: String
        var parametersPath: String
        var modelPath: String
        var seed: UInt64
        /// Strictly ascending, positive.
        var checkpoints: [Int]
        var outPath: String
    }

    struct UsageError: LocalizedError, Equatable {
        let errorDescription: String?
        init(_ message: String) { errorDescription = message }
    }

    /// Parse the launch arguments (without the executable path). Every flag
    /// is required and given once; any other `--` token is an error, except a
    /// system-supplied single-dash `-Key value` pair.
    static func parseOptions(_ rawArgs: [String]) throws -> Options {
        let flags: Set<String> = [corpusFlag, parametersFlag, modelFlag, seedFlag, positionsFlag, outFlag]
        var values: [String: String] = [:]
        var index = 0
        while index < rawArgs.count {
            let token = rawArgs[index]
            if flags.contains(token) {
                let valueIndex = index + 1
                guard valueIndex < rawArgs.count, !rawArgs[valueIndex].hasPrefix("--") else {
                    throw UsageError("\(token) requires a value")
                }
                guard values[token] == nil else { throw UsageError("\(token) given more than once") }
                values[token] = rawArgs[valueIndex]
                index += 2
            } else if token.hasPrefix("--") {
                throw UsageError("\(corpusFlag) does not accept '\(token)'")
            } else if token.hasPrefix("-") {
                index += (index + 1 < rawArgs.count && !rawArgs[index + 1].hasPrefix("-")) ? 2 : 1
            } else {
                throw UsageError("unexpected argument '\(token)'")
            }
        }
        for flag in [corpusFlag, parametersFlag, modelFlag, seedFlag, positionsFlag, outFlag] where values[flag] == nil {
            throw UsageError("\(corpusFlag) requires \(flag)")
        }
        guard let corpus = values[corpusFlag], let parameters = values[parametersFlag], let model = values[modelFlag],
              let seedText = values[seedFlag], let positionsText = values[positionsFlag], let out = values[outFlag] else {
            preconditionFailure("every required flag was checked above")
        }
        let seed: UInt64
        do {
            seed = try RunRandomSeed.parseCommandLineSeed(seedText)
        } catch {
            throw UsageError("\(seedFlag): \(error.localizedDescription)")
        }
        var checkpoints: [Int] = []
        for part in positionsText.split(separator: ",", omittingEmptySubsequences: false) {
            guard let n = Int(part), n > 0 else {
                throw UsageError("\(positionsFlag) must be positive whole numbers separated by commas; got '\(positionsText)'")
            }
            if let last = checkpoints.last, n <= last {
                throw UsageError("\(positionsFlag) values must be strictly ascending; got '\(positionsText)'")
            }
            checkpoints.append(n)
        }
        return Options(corpusArgument: corpus, parametersPath: parameters, modelPath: model, seed: seed,
                       checkpoints: checkpoints, outPath: out)
    }

    /// Never returns when `--engram-frequency` is on the command line.
    @MainActor
    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(corpusFlag) else { return }
        let options: Options
        do {
            options = try parseOptions(rawArgs)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage, loggerStarted: false)
        }
        runAndExit(options, argv: CommandLine.arguments)
    }

    // MARK: - Run

    @MainActor
    private static func runAndExit(_ options: Options, argv: [String]) -> Never {
        SessionLogger.shared.start()
        let started = DispatchTime.now()

        // Inputs first, so a bad argument costs nothing.
        guard let corpusDirectory = DrewsChessMachineApp.resolveCorpusDirectory(options.corpusArgument) else {
            fail("error: corpus not found for '\(options.corpusArgument)' — no corpus.json at that path or under "
                 + CorpusPaths.corporaDir.path, code: .inputUnusable)
        }
        let corpus: GameCorpusReadOnlyView
        let shards: [ShardRecord]
        do {
            corpus = try GameCorpus.openReadOnly(directory: corpusDirectory)
            shards = try corpus.sealedShardURLs.map { url in
                let trailer = try GameCorpusShardIO.readSealedTrailer(at: url)
                return ShardRecord(url: url, games: trailer.gameCount, plies: trailer.plyCount, sealSHA256: trailer.sealSHA256)
            }
        } catch {
            fail("error: cannot open corpus \(corpusDirectory.path): \(error.localizedDescription)", code: .inputUnusable)
        }
        guard !shards.isEmpty else { fail("error: corpus \(corpus.corpusID) has no sealed shard", code: .inputUnusable) }

        let parametersURL = URL(fileURLWithPath: (options.parametersPath as NSString).expandingTildeInPath)
        let params: ReplayParams
        let parametersFileSHA256: String
        let keysFromDefaults: [String]
        do {
            let data = try Data(contentsOf: parametersURL)
            parametersFileSHA256 = SafetensorsFile.sha256Hex(data)
            let values = try ParameterValue.parametersObject(fromJSON: data, currentValue: { _ in nil })
            params = try ReplayParams(TrainingParametersSnapshot.declaredDefaults(overriding: values))
            keysFromDefaults = TrainingParameters.allKeys.map { $0.id }.filter { values[$0] == nil }.sorted()
        } catch {
            fail("error: \(parametersFlag) \(parametersURL.path): \(error.localizedDescription)", code: .inputUnusable)
        }

        let modelURL = URL(fileURLWithPath: (options.modelPath as NSString).expandingTildeInPath)
        let network: ChessMPSNetwork
        let modelSHA256: String
        do {
            modelSHA256 = SafetensorsFile.sha256Hex(try Data(contentsOf: modelURL))
            let file = try CheckpointManager.loadModelFile(at: modelURL)
            network = try ChessMPSNetwork(.overwrittenByLoad, arch: file.architecture)
        } catch {
            fail("error: \(modelFlag) \(modelURL.path): \(error.localizedDescription)", code: .inputUnusable)
        }

        let outURL = URL(fileURLWithPath: (options.outPath as NSString).expandingTildeInPath, isDirectory: true)
        do {
            try FileSafety.createNewDirectory(at: outURL)
        } catch {
            fail("error: \(outFlag) \(outURL.path): \(error.localizedDescription) (it must not exist)", code: .outputUnusable)
        }
        func write(_ text: String, _ relativePath: String) {
            let url = outURL.appendingPathComponent(relativePath)
            do {
                try FileSafety.writeNewFile(Data(text.utf8), at: url)
            } catch {
                fail("error: writing \(url.path): \(error.localizedDescription)", code: .outputWriteFailed)
            }
        }

        progress("corpus \(corpus.corpusID): \(shards.count) sealed shard(s); seed \(options.seed); "
                 + "checkpoints \(options.checkpoints.map(String.init).joined(separator: ",")) positions; out \(outURL.path)")

        // The replay buffer and feed, as a fresh corpus-replay run sets them up.
        let batchSize = max(1, params.trainingBatchSize)
        let perStepFeed = max(1, Int((Double(batchSize) / params.replayRatioTarget).rounded()))
        let minPrefill = max(batchSize, params.replayBufferMinPositionsBeforeTraining)
        let buffer = ReplayBuffer(
            capacity: params.replayBufferCapacity,
            inputEncoding: network.inputEncoding,
            sampler: DCMRandomStreams(masterSeed: options.seed).generator(.sampler))
        buffer.setSamplingConstraints(params.samplingConstraints)
        let feeder = CorpusReplayFeeder(network: network, buffer: buffer)

        var stream = CorpusGameStream(shardURLs: shards.map(\.url))
        var tally = CorpusReplayFeedTally()
        func feedOne() {
            let game: GameRecord
            do {
                game = try stream.nextGame()
            } catch {
                fail("error: corpus \(corpus.corpusID): \(error.localizedDescription)", code: .corpusFailed)
            }
            if let rejection = tally.record(feeder.feed(game)) {
                SessionLogger.shared.log("[ENGRAM] epoch=\(stream.epoch) game=\(stream.nextGameWithinEpoch - 1) \(rejection)")
            }
        }
        while buffer.count < minPrefill { feedOne() }
        let feedPhase = CorpusFeedPhase.starting(fedPositions: tally.positions, perStep: perStepFeed)
        progress("prefilled \(buffer.count) positions from \(tally.games) games")

        // Per-step staging, as the trainer's.
        let stride = buffer.reconstructedStride
        let boards = UnsafeMutablePointer<Float>.allocate(capacity: batchSize * stride)
        let moves = UnsafeMutablePointer<Int32>.allocate(capacity: batchSize)
        let zs = UnsafeMutablePointer<Float>.allocate(capacity: batchSize)
        let plies = UnsafeMutablePointer<UInt16>.allocate(capacity: batchSize)
        let gameLengths = UnsafeMutablePointer<UInt16>.allocate(capacity: batchSize)
        let taus = UnsafeMutablePointer<Float>.allocate(capacity: batchSize)
        let hashes = UnsafeMutablePointer<UInt64>.allocate(capacity: batchSize)
        let workerGameIds = UnsafeMutablePointer<UInt32>.allocate(capacity: batchSize)
        let materials = UnsafeMutablePointer<UInt8>.allocate(capacity: batchSize)

        let counter = EngramFrequencyCounter()
        var previous: (positions: Int, counts: [[UInt64: UInt32]])? = nil
        var batchHashes: [[String: Any]] = []
        var checkpointRecords: [[String: Any]] = []
        var nextCheckpoint = 0
        var step = 0
        let lastCheckpoint = options.checkpoints[options.checkpoints.count - 1]

        while counter.positions < lastCheckpoint {
            let target = feedPhase.target(step: step)
            while tally.positions < target { feedOne() }
            let trainerStep = step + 1
            let isStatsStep = ChessTrainer.isBatchStatsStep(trainerStep: trainerStep,
                                                            batchStatsInterval: params.parameters.batchStatsInterval)
            let sampled = buffer.sample(
                count: batchSize, intoBoards: boards, moves: moves, zs: zs,
                plies: isStatsStep ? plies : nil, gameLengths: isStatsStep ? gameLengths : nil,
                taus: isStatsStep ? taus : nil, hashes: isStatsStep ? hashes : nil,
                workerGameIds: isStatsStep ? workerGameIds : nil, materialCounts: isStatsStep ? materials : nil)
            guard sampled else {
                fail("error: the replay buffer could not sample a batch of \(batchSize) at step \(trainerStep) "
                     + "(holds \(buffer.count))", code: .corpusFailed)
            }
            if BatchHashChain.logsLine(atTrainerStep: trainerStep) {
                // The trainer hashes the outcomes after its draw penalty
                // (`ChessTrainer`, before `batchHashes.submit`); the same rule
                // here, so the hashes compare at any draw penalty.
                var outcomes = Array(UnsafeBufferPointer(start: zs, count: batchSize))
                let drawPenalty = Float(params.parameters.drawPenalty)
                if drawPenalty > 0 {
                    for i in outcomes.indices where outcomes[i] == 0.0 { outcomes[i] = -drawPenalty }
                }
                let hash = BatchHashChain.batchHash(
                    boards: Array(UnsafeBufferPointer(start: boards, count: batchSize * stride)),
                    moves: Array(UnsafeBufferPointer(start: moves, count: batchSize)),
                    outcomes: outcomes)
                batchHashes.append(["trainer_step": trainerStep, "batch_hash": hash])
            }
            for i in 0..<batchSize where counter.positions < lastCheckpoint {
                counter.count(EngramSquareCodes(encodedPosition: UnsafePointer(boards + i * stride)))
                if counter.positions == options.checkpoints[nextCheckpoint] {
                    let n = counter.positions
                    let checkpointStarted = DispatchTime.now()
                    let folder = "\(n)"
                    do {
                        try FileSafety.createNewDirectory(at: outURL.appendingPathComponent(folder, isDirectory: true))
                    } catch {
                        fail("error: creating \(folder)/: \(error.localizedDescription)", code: .outputWriteFailed)
                    }
                    var all: [EngramVariantStatistics] = []
                    for (index, variant) in EngramFrequencyCounter.variants.enumerated() {
                        let s = EngramVariantStatistics(variant: variant, counts: counter.counts[index])
                        precondition(s.lookups == 64 * n, "\(variant) counted \(s.lookups) lookups for \(n) positions")
                        all.append(s)
                        write(EngramFrequencyCSV.histogram(s), "\(folder)/\(variant.rawValue)-count-histogram.csv")
                        write(EngramFrequencyCSV.coverage(s), "\(folder)/\(variant.rawValue)-coverage.csv")
                        write(EngramFrequencyCSV.mass(s), "\(folder)/\(variant.rawValue)-mass.csv")
                        write(EngramFrequencyCSV.top(s), "\(folder)/\(variant.rawValue)-top1000.csv")
                    }
                    write(EngramFrequencyCSV.summary(all, positions: n), "\(folder)/summary.csv")
                    if let previous {
                        let growth = EngramFrequencyCounter.variants.enumerated().map { index, variant in
                            EngramVariantGrowth(variant: variant, before: previous.counts[index], now: counter.counts[index])
                        }
                        write(EngramFrequencyCSV.growth(growth, positionsBefore: previous.positions, positionsNow: n),
                              "\(folder)/growth.csv")
                    }
                    previous = (n, counter.counts)
                    let seconds = Double(DispatchTime.now().uptimeNanoseconds - checkpointStarted.uptimeNanoseconds) / 1e9
                    checkpointRecords.append([
                        "positions": n, "batches_sampled": trainerStep,
                        "games_fed": tally.games, "positions_fed": tally.positions,
                        "statistics_seconds": (seconds * 1000).rounded() / 1000,
                    ])
                    progress("checkpoint \(n) positions: " + all.map { "\($0.variant.rawValue) distinct=\($0.distinct)" }
                        .joined(separator: " "))
                    nextCheckpoint += 1
                }
            }
            step += 1
            if step % progressIntervalBatches == 0 {
                progress("batch \(step): \(counter.positions) positions counted; fed \(tally.games) games / \(tally.positions) positions")
            }
        }

        let elapsed = Double(DispatchTime.now().uptimeNanoseconds - started.uptimeNanoseconds) / 1e9
        let manifest: [String: Any] = [
            "schema": 1,
            "command": "engram-frequency",
            "argv": argv,
            "build": [
                "build_number": BuildInfo.buildNumber, "git_hash": BuildInfo.gitHash, "git_dirty": BuildInfo.gitDirty,
                "git_diff_sha256": BuildInfo.gitDiffSHA256 as Any, "configuration": BuildInfo.configuration,
            ],
            "seed": String(options.seed),
            "rng_stream": "sampler (DCMRandomStreams, master seed above)",
            "checkpoints": options.checkpoints,
            "corpus": [
                "corpus_id": corpus.corpusID,
                "path": corpusDirectory.path,
                "ignored_open_shards": corpus.ignoredOpenShardURLs.map(\.lastPathComponent),
                "shards": shards.map { ["file": $0.url.lastPathComponent, "games": $0.games, "plies": $0.plies,
                                        "seal_sha256": $0.sealSHA256] },
            ],
            "parameters": [
                "file": parametersURL.path,
                "file_sha256": parametersFileSHA256,
                "snapshot_json": params.lineageParameters.snapshotJSON,
                "snapshot_sha256": params.lineageParameters.sha256,
                "keys_from_declared_defaults": keysFromDefaults,
            ],
            "model": [
                "file": modelURL.path, "file_sha256": modelSHA256, "input_encoding": network.inputEncoding.rawValue,
            ],
            "feed": [
                "batch_size": batchSize, "replay_ratio_target": params.replayRatioTarget, "positions_fed_per_step": perStepFeed,
                "buffer_capacity": params.replayBufferCapacity, "min_prefill": minPrefill,
                "batches_sampled": step, "games_fed": tally.games, "positions_fed": tally.positions,
                "games_skipped": tally.skipped, "games_rejected": tally.rejected,
                "last_epoch": stream.epoch, "next_game_within_epoch": stream.nextGameWithinEpoch,
            ],
            "variants": EngramFrequencyCounter.variants.map { ["name": $0.rawValue, "key_bits": $0.keyBits] },
            "batch_hashes": batchHashes,
            "checkpoint_records": checkpointRecords,
            "elapsed_seconds": (elapsed * 1000).rounded() / 1000,
        ]
        do {
            let data = try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
            write(String(decoding: data, as: UTF8.self) + "\n", "manifest.json")
        } catch {
            fail("error: encoding manifest.json: \(error.localizedDescription)", code: .outputWriteFailed)
        }
        boards.deallocate(); moves.deallocate(); zs.deallocate(); plies.deallocate(); gameLengths.deallocate()
        taus.deallocate(); hashes.deallocate(); workerGameIds.deallocate(); materials.deallocate()
        progress("done in \(Int(elapsed)) s: \(outURL.path)")
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    // MARK: - Corpus

    struct ShardRecord {
        let url: URL
        let games: Int
        let plies: Int
        let sealSHA256: String
    }

    /// Games in corpus order from game 0, wrapping to a new epoch after the
    /// last shard, as `CorpusReplayRunner`'s fresh-start stream does. An
    /// unreadable shard is an error here (the runner skips it on a fresh
    /// run): a count over a corpus with a silently missing shard would not
    /// be the corpus the manifest names.
    struct CorpusGameStream {
        let shardURLs: [URL]
        private var shardCursor = 0
        private var current: GameCorpusShardIO.SealedShardGameStream?
        private(set) var epoch = 0
        /// Within-epoch index of the next game `nextGame()` returns.
        private(set) var nextGameWithinEpoch = 0

        init(shardURLs: [URL]) {
            self.shardURLs = shardURLs
        }

        mutating func nextGame() throws -> GameRecord {
            while true {
                if let shard = current {
                    if let game = shard.nextGame() {
                        nextGameWithinEpoch += 1
                        return game
                    }
                    current = nil
                }
                if shardCursor >= shardURLs.count {
                    epoch += 1
                    shardCursor = 0
                    nextGameWithinEpoch = 0
                }
                let url = shardURLs[shardCursor]
                shardCursor += 1
                current = try GameCorpusShardIO.SealedShardGameStream(verifyingSealedShardAt: url)
            }
        }
    }

    // MARK: - Output

    private static func progress(_ message: String) {
        FileHandle.standardError.write(Data("[ENGRAM] \(message)\n".utf8))
        SessionLogger.shared.log("[ENGRAM] \(message)")
    }

    private static func fail(_ message: String, code: ExitCode, loggerStarted: Bool = true) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        if loggerStarted { SessionLogger.shared.shutdown() }
        Darwin.exit(code.rawValue)
    }
}
