import Darwin
import Foundation

/// `--engram-frequency <corpus id or folder> --engram-parameters <file> --engram-model <file>
/// --engram-seed <n> --engram-positions <n>[,<n>…] --engram-out <new folder> --engram-sets <sets>`:
/// exact occurrence counts of the chosen Engram feature sets' keys over the positions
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
    static let setsFlag = "--engram-sets"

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
        /// Feature sets to count, in output order.
        var sets: [EngramFeatureSet]
    }

    struct UsageError: LocalizedError, Equatable {
        let errorDescription: String?
        init(_ message: String) { errorDescription = message }
    }

    /// Parse the launch arguments (without the executable path). Every flag
    /// is required and given once; any other `--` token is an error, except a
    /// system-supplied single-dash `-Key value` pair.
    static func parseOptions(_ rawArgs: [String]) throws -> Options {
        let flags: Set<String> = [corpusFlag, parametersFlag, modelFlag, seedFlag, positionsFlag, outFlag, setsFlag]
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
        for flag in [corpusFlag, parametersFlag, modelFlag, seedFlag, positionsFlag, outFlag, setsFlag] where values[flag] == nil {
            throw UsageError("\(corpusFlag) requires \(flag)")
        }
        guard let corpus = values[corpusFlag], let parameters = values[parametersFlag], let model = values[modelFlag],
              let seedText = values[seedFlag], let positionsText = values[positionsFlag], let out = values[outFlag],
              let setsText = values[setsFlag] else {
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
        guard let sets = EngramFeatureSet.parseList(setsText) else {
            throw UsageError("\(setsFlag) must be 'all' or distinct names from "
                + EngramFeatureSet.allCases.map(\.rawValue).joined(separator: ", ") + "; got '\(setsText)'")
        }
        return Options(corpusArgument: corpus, parametersPath: parameters, modelPath: model, seed: seed,
                       checkpoints: checkpoints, outPath: out, sets: sets)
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
        let inputs = RunInputs(options: options, argv: argv, corpus: corpus, corpusDirectory: corpusDirectory, shards: shards,
                               parametersURL: parametersURL, parametersFileSHA256: parametersFileSHA256,
                               keysFromDefaults: keysFromDefaults, params: params, modelURL: modelURL,
                               modelSHA256: modelSHA256, network: network)
        run(inputs, out: OutputFolder(url: outURL), started: started)
    }

    /// Everything a run reads, resolved and checked before any position is drawn.
    private struct RunInputs {
        let options: Options
        let argv: [String]
        let corpus: GameCorpusReadOnlyView
        let corpusDirectory: URL
        let shards: [ShardRecord]
        let parametersURL: URL
        let parametersFileSHA256: String
        let keysFromDefaults: [String]
        let params: ReplayParams
        let modelURL: URL
        let modelSHA256: String
        let network: ChessMPSNetwork

        func makeStream() -> TrainingBatchStream {
            TrainingBatchStream(params: params, network: network, shardURLs: shards.map(\.url), seed: options.seed,
                                corpusID: corpus.corpusID)
        }
    }

    /// The run's output folder; a failed write ends the run.
    private struct OutputFolder {
        let url: URL

        func write(_ text: String, _ relativePath: String) {
            let fileURL = url.appendingPathComponent(relativePath)
            do {
                try FileSafety.writeNewFile(Data(text.utf8), at: fileURL)
            } catch {
                EngramFrequencyCLI.fail("error: writing \(fileURL.path): \(error.localizedDescription)", code: .outputWriteFailed)
            }
        }

        func makeSubfolder(_ name: String) {
            do {
                try FileSafety.createNewDirectory(at: url.appendingPathComponent(name, isDirectory: true))
            } catch {
                EngramFrequencyCLI.fail("error: creating \(name)/: \(error.localizedDescription)", code: .outputWriteFailed)
            }
        }
    }

    private static func run(_ inputs: RunInputs, out: OutputFolder, started: DispatchTime) -> Never {
        let checkpoints = inputs.options.checkpoints
        progress("corpus \(inputs.corpus.corpusID): \(inputs.shards.count) sealed shard(s); seed \(inputs.options.seed); "
                 + "checkpoints \(checkpoints.map(String.init).joined(separator: ",")) positions; out \(out.url.path)")

        let counter = EngramFrequencyCounter(sets: inputs.options.sets)
        let (feed, checkpointRecords) = runCountingPass(inputs, counter: counter, out: out)
        let lastCheckpoint = checkpoints[checkpoints.count - 1]

        let passRecord = runMovePass(inputs, counter: counter, feed: feed, positions: lastCheckpoint, out: out)
        let heldOutRecord = runHeldOutPass(inputs, counter: counter, feed: feed, positions: lastCheckpoint, out: out)

        let elapsed = seconds(since: started)
        let manifest = makeManifest(inputs, counter: counter, feed: feed, checkpointRecords: checkpointRecords,
                                    passRecord: passRecord, heldOutRecord: heldOutRecord, elapsed: elapsed)
        do {
            let data = try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
            out.write(String(decoding: data, as: UTF8.self) + "\n", "manifest.json")
        } catch {
            fail("error: encoding manifest.json: \(error.localizedDescription)", code: .outputWriteFailed)
        }
        progress("done in \(Int(elapsed)) s: \(out.url.path)")
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    /// What the manifest and the later passes need from pass 1's feed, kept
    /// so the pass's stream (and its replay buffer, ~6 GB at a 1M capacity)
    /// can be released before the next pass builds its own.
    struct FeedSummary {
        let batchSize: Int
        let perStepFeed: Int
        let minPrefill: Int
        let batchesSampled: Int
        let tally: CorpusReplayFeedTally
        let lastEpoch: Int
        let nextGameWithinEpoch: Int
        let batchHashes: [(step: Int, hash: String)]

        init(_ stream: TrainingBatchStream) {
            batchSize = stream.batchSize
            perStepFeed = stream.perStepFeed
            minPrefill = stream.minPrefill
            batchesSampled = stream.batchesSampled
            tally = stream.tally
            lastEpoch = stream.stream.epoch
            nextGameWithinEpoch = stream.stream.nextGameWithinEpoch
            batchHashes = stream.batchHashes
        }
    }

    /// Pass 1: counts, outcome tallies and square marginals, with every
    /// checkpoint's statistics written as it is reached. Its stream is local,
    /// so its replay buffer is freed when the pass returns.
    private static func runCountingPass(_ inputs: RunInputs, counter: EngramFrequencyCounter,
                                        out: OutputFolder) -> (FeedSummary, [[String: Any]]) {
        let checkpoints = inputs.options.checkpoints
        let pass1 = inputs.makeStream()
        progress("prefilled \(pass1.prefilledPositions) positions from \(pass1.prefilledGames) games")
        var previous: (positions: Int, counts: [[UInt64: UInt32]])? = nil
        var checkpointRecords: [[String: Any]] = []
        var nextCheckpoint = 0
        let lastCheckpoint = checkpoints[checkpoints.count - 1]
        while counter.positions < lastCheckpoint {
            let batch = pass1.nextBatch()
            for i in 0..<batch.count where counter.positions < lastCheckpoint {
                counter.count(EngramSquareCodes(encodedPosition: batch.board(i)), outcome: batch.outcome(i))
                guard counter.positions == checkpoints[nextCheckpoint] else { continue }
                let checkpointStarted = DispatchTime.now()
                let counts = writeCheckpoint(counter, previous: previous, out: out)
                // Only the last checkpoint's counts are kept for the next growth comparison.
                previous = nextCheckpoint + 1 < checkpoints.count ? (counter.positions, counts) : nil
                var record: [String: Any] = [:]
                record["positions"] = counter.positions
                record["batches_sampled"] = pass1.batchesSampled
                record["games_fed"] = pass1.tally.games
                record["positions_fed"] = pass1.tally.positions
                record["statistics_seconds"] = (seconds(since: checkpointStarted) * 1000).rounded() / 1000
                checkpointRecords.append(record)
                nextCheckpoint += 1
            }
            if pass1.batchesSampled % progressIntervalBatches == 0 {
                progress("pass 1 batch \(pass1.batchesSampled): \(counter.positions) positions counted")
            }
        }
        return (FeedSummary(pass1), checkpointRecords)
    }

    /// One replay pass over the first `positions` sampled positions, calling
    /// `body` per position; returns the pass's batch hashes. The stream is
    /// local, so its replay buffer is freed on return.
    private static func replayPass(_ inputs: RunInputs, positions: Int, label: String,
                                   _ body: (TrainingBatchStream.Batch, Int) -> Void) -> [String] {
        let stream = inputs.makeStream()
        var counted = 0
        while counted < positions {
            let batch = stream.nextBatch()
            for i in 0..<batch.count where counted < positions {
                body(batch, i)
                counted += 1
            }
            if stream.batchesSampled % progressIntervalBatches == 0 {
                progress("\(label) batch \(stream.batchesSampled): \(counted) positions")
            }
        }
        return stream.batchHashes.map(\.hash)
    }

    private static func seconds(since start: DispatchTime) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1e9
    }

    /// Write one checkpoint's frequency, non-trivial, outcome, lift and
    /// growth files; returns its counts for the next checkpoint's growth.
    private static func writeCheckpoint(_ counter: EngramFrequencyCounter,
                                        previous: (positions: Int, counts: [[UInt64: UInt32]])?,
                                        out: OutputFolder) -> [[UInt64: UInt32]] {
        let n = counter.positions
        let folder = "\(n)"
        out.makeSubfolder(folder)
        var all: [EngramVariantStatistics] = []
        var outcomes: [EngramOutcomeSignal] = []
        var nonTrivial: [EngramNonTrivialPatterns] = []
        var currentCounts: [[UInt64: UInt32]] = []
        for (index, variant) in counter.sets.enumerated() {
            let name = variant.rawValue
            let counts = counter.counts(at: index)
            currentCounts.append(counts)
            let s = EngramVariantStatistics(variant: variant, counts: counts)
            precondition(s.lookups == variant.keysPerPosition * n, "\(variant) counted \(s.lookups) lookups for \(n) positions")
            all.append(s)
            out.write(EngramFrequencyCSV.histogram(s), "\(folder)/\(name)-count-histogram.csv")
            out.write(EngramFrequencyCSV.coverage(s), "\(folder)/\(name)-coverage.csv")
            out.write(EngramFrequencyCSV.mass(s), "\(folder)/\(name)-mass.csv")
            out.write(EngramFrequencyCSV.top(s), "\(folder)/\(name)-top1000.csv")
            let t = EngramNonTrivialPatterns(variant: variant, counts: counts)
            nonTrivial.append(t)
            out.write(EngramRelevanceCSV.nonTrivial(t, totalLookups: s.lookups), "\(folder)/\(name)-top1000-nontrivial.csv")
            let o = EngramOutcomeSignal(variant: variant, tallies: counter.tallies[index], positions: n,
                                        outcomeSum: counter.outcomeSum, decisivePositions: counter.decisivePositions)
            outcomes.append(o)
            out.write(EngramRelevanceCSV.outcome(o), "\(folder)/\(name)-outcome.csv")
        }
        out.write(EngramFrequencyCSV.summary(all, positions: n), "\(folder)/summary.csv")
        out.write(EngramRelevanceCSV.summary(outcome: outcomes, nonTrivial: nonTrivial), "\(folder)/relevance-summary.csv")
        for (index, set) in counter.sets.enumerated() {
            // Lift is defined for the 3×3 family only (decision T1).
            guard let variant = set.windowVariant else { continue }
            let lift = EngramCooccurrenceLift(variant: variant, counts: currentCounts[index],
                                              squareCodeCounts: counter.squareCodeCounts, positions: n)
            out.write(EngramRelevanceCSV.lift(lift.byWeight, variant: variant), "\(folder)/\(variant.rawValue)-lift.csv")
            out.write(EngramRelevanceCSV.lift(lift.byLift, variant: variant), "\(folder)/\(variant.rawValue)-lift-ratio.csv")
        }
        if let previous {
            var growth: [EngramVariantGrowth] = []
            for (index, variant) in counter.sets.enumerated() {
                growth.append(EngramVariantGrowth(variant: variant, before: previous.counts[index], now: currentCounts[index]))
            }
            out.write(EngramFrequencyCSV.growth(growth, positionsBefore: previous.positions, positionsNow: n),
                      "\(folder)/growth.csv")
        }
        let distinct = all.map { "\($0.variant.rawValue) distinct=\($0.distinct)" }.joined(separator: " ")
        progress("checkpoint \(n) positions: \(distinct)")
        return currentCounts
    }

    /// Diagnostics of the move and choice passes, for the manifest.
    struct PassRecord {
        var eligible: [String: Int] = [:]
        var choiceInvolvedLookups = 0
        var playedNotLegal = 0
    }

    /// The key streams the relevance passes (2–5) track, each with its
    /// eligible patterns (≥ `EngramRelevance.minimumCount` occurrences in
    /// pass 1): the counted sets that have regions, then the joint keys, then
    /// (held-out passes 4–5 only, from `inSampleCount` on) each joint key's
    /// other set over the patch's window (seventh pass). One builder, so the
    /// in-sample and held-out passes score the same patterns.
    private struct RelevanceStreams {
        var streams: [EngramKeyStream] = []
        var eligible: [[UInt64]] = []
        var setStreamIndex: [EngramFeatureSet: Int] = [:]
        var jointBase = 0
        /// Streams before this index are tracked by passes 2–3 too.
        var inSampleCount = 0
        /// Parallel to `EngramFrequencyCounter.joints`.
        var windowStreamIndexByJoint: [Int] = []

        var inSampleStreams: [EngramKeyStream] { Array(streams[..<inSampleCount]) }
        var inSampleEligible: [[UInt64]] { Array(eligible[..<inSampleCount]) }
    }

    private static func relevanceStreams(_ counter: EngramFrequencyCounter) -> RelevanceStreams {
        func eligibleKeys(_ tallies: [UInt64: EngramKeyTally]) -> [UInt64] {
            var keys: [UInt64] = []
            for (key, tally) in tallies where Int(tally.count) >= EngramRelevance.minimumCount { keys.append(key) }
            return keys
        }
        var r = RelevanceStreams()
        for (index, set) in counter.sets.enumerated() where !set.regions.isEmpty {
            r.setStreamIndex[set] = r.streams.count
            r.streams.append(.of(set))
            r.eligible.append(eligibleKeys(counter.tallies[index]))
        }
        r.jointBase = r.streams.count
        for joint in counter.joints {
            r.streams.append(joint.stream())
            r.eligible.append(eligibleKeys(joint.tallies))
        }
        r.inSampleCount = r.streams.count
        for joint in counter.joints {
            // The set's own key per square, so its own eligible patterns (a joint
            // key exists only when its set is counted, hence has a stream).
            guard let setIndex = r.setStreamIndex[joint.other] else {
                preconditionFailure("joint key \(joint.name) without a stream for \(joint.other)")
            }
            r.windowStreamIndexByJoint.append(r.streams.count)
            r.streams.append(EngramJointKeys.windowStream(of: joint.other))
            r.eligible.append(r.eligible[setIndex])
        }
        return r
    }

    /// Pass 2 (move signal) and pass 3 (choice bits): the same batches again
    /// (same seed), for every pattern seen ≥ `minimumCount` times by the last
    /// checkpoint, in each counted set and each joint (patch, set) key. Both
    /// passes' batch hashes must equal pass 1's, or their moves would belong to
    /// other positions. Writes the move signal, impact, impact summary and
    /// overlap files.
    private static func runMovePass(_ inputs: RunInputs, counter: EngramFrequencyCounter, feed: FeedSummary,
                                    positions: Int, out: OutputFolder) -> PassRecord {
        let relevance = relevanceStreams(counter)
        let streams = relevance.inSampleStreams
        let eligible = relevance.inSampleEligible
        let setStreamIndex = relevance.setStreamIndex
        let jointBase = relevance.jointBase
        var record = PassRecord()
        for (stream, keys) in zip(streams, eligible) { record.eligible[stream.name] = keys.count }
        progress("pass 2: move signal for " + zip(streams, eligible).map { "\($0.name)=\($1.count)" }.joined(separator: " "))

        let pass1Hashes = feed.batchHashes.map(\.hash)
        let moveCounter = EngramMoveCounter(streams: streams, eligible: eligible)
        let pass2Hashes = replayPass(inputs, positions: positions, label: "pass 2") { batch, i in
            moveCounter.count(EngramSquareCodes(encodedPosition: batch.board(i)), policyIndex: batch.policyIndex(i))
        }
        guard pass2Hashes == pass1Hashes else {
            fail("error: pass 2 drew different batches than pass 1 (batch hashes differ); move signal not written",
                 code: .corpusFailed)
        }

        progress("pass 3: legality baseline (choice bits)")
        let choiceCounter = EngramChoiceCounter(streams: streams, moveTallies: moveCounter.tallies)
        let pass3Hashes = replayPass(inputs, positions: positions, label: "pass 3") { batch, i in
            let board = batch.board(i)
            choiceCounter.count(EngramSquareCodes(encodedPosition: board), policyIndex: batch.policyIndex(i),
                                legal: EngramLegality.planMoves(encodedPosition: board))
        }
        guard pass3Hashes == pass1Hashes else {
            fail("error: pass 3 drew different batches than pass 1 (batch hashes differ); choice bits not written",
                 code: .corpusFailed)
        }
        record.choiceInvolvedLookups = choiceCounter.involvedLookups
        record.playedNotLegal = choiceCounter.playedNotLegal

        let folder = "\(positions)"
        var signals: [EngramMoveSignal] = []
        var impacts: [(set: EngramFeatureSet, impact: EngramImpact)] = []
        for (index, set) in counter.sets.enumerated() {
            let streamIndex = setStreamIndex[set]
            if let streamIndex {
                let m = EngramMoveSignal(variant: set, tallies: moveCounter.tallies[streamIndex])
                signals.append(m)
                out.write(EngramRelevanceCSV.moves(m.mostPredictable, variant: set), "\(folder)/\(set.rawValue)-move-predictable.csv")
                out.write(EngramRelevanceCSV.moves(m.mostInvolved, variant: set), "\(folder)/\(set.rawValue)-move-involved.csv")
            }
            let impact = EngramImpact(tallies: counter.tallies[index],
                                      moves: streamIndex.map { moveCounter.tallies[$0] },
                                      choices: streamIndex.map { choiceCounter.tallies[$0] },
                                      positions: counter.positions, outcomeSum: counter.outcomeSum,
                                      decisivePositions: counter.decisivePositions)
            impacts.append((set, impact))
            out.write(EngramRelevanceCSV.impact(impact, variant: set), "\(folder)/\(set.rawValue)-impact.csv")
        }
        out.write(EngramRelevanceCSV.moveSummary(signals), "\(folder)/move-summary.csv")
        out.write(EngramRelevanceCSV.impactSummary(impacts), "\(folder)/impact-summary.csv")

        // Overlap with the 3×3 patch (decision T2: sets keyed per square).
        if let patch = impacts.first(where: { $0.set == .patch3x3 })?.impact {
            var rows: [EngramRelevanceCSV.OverlapRow] = []
            for (set, impact) in impacts where [.patch3x3Rank, .patch3x3File, .patch3x3Square].contains(set) {
                rows.append(.init(name: set.rawValue, method: "contains the patch", set: impact, patch: patch))
            }
            for (j, joint) in counter.joints.enumerated() {
                let impact = EngramImpact(tallies: joint.tallies, moves: moveCounter.tallies[jointBase + j],
                                          choices: choiceCounter.tallies[jointBase + j],
                                          positions: counter.positions, outcomeSum: counter.outcomeSum,
                                          decisivePositions: counter.decisivePositions)
                rows.append(.init(name: joint.name, method: "joint key", set: impact, patch: patch))
            }
            out.write(EngramRelevanceCSV.overlap(rows), "\(folder)/overlap.csv")
        }
        return record
    }

    /// Diagnostics of the held-out passes, for the manifest.
    struct HeldOutRecord {
        let fitPositions: Int
        let scoredPositions: Int
        let scoredInvolvedLookups: Int
        let playedNotLegal: Int
        let capacity: [String: Any]?
        /// Seventh pass; nil when no joint key is counted.
        let separate: [String: Any]?
    }

    /// Passes 4 and 5 (fifth pass): fit each eligible pattern's move
    /// distribution on the even-indexed sampled positions, score the
    /// odd-indexed ones (`EngramHeldOutScorer`), and compare each per-square
    /// set with the 3×3 patch on the same lookups. Parity rather than first
    /// half / second half, so both halves span the whole stream (the corpus
    /// is fed in order; a later half would be later games). Both passes' batch
    /// hashes must equal pass 1's. Called after pass 3's counters are freed.
    private static func runHeldOutPass(_ inputs: RunInputs, counter: EngramFrequencyCounter, feed: FeedSummary,
                                       positions: Int, out: OutputFolder) -> HeldOutRecord {
        let relevance = relevanceStreams(counter)
        let pass1Hashes = feed.batchHashes.map(\.hash)

        progress("pass 4: held-out fit (even-indexed positions)")
        let fitCounter = EngramMoveCounter(streams: relevance.streams, eligible: relevance.eligible)
        // Sixth pass: every involved fit lookup of the capacity key, eligible or not.
        let capacityStreamIndex = relevance.setStreamIndex[EngramCapacityCheck.set]
        let recorder = capacityStreamIndex.map { EngramFitLookupRecorder(stream: relevance.streams[$0]) }
        var positionIndex = 0
        var fitPositions = 0
        let pass4Hashes = replayPass(inputs, positions: positions, label: "pass 4") { batch, i in
            defer { positionIndex += 1 }
            guard positionIndex % 2 == 0 else { return }
            fitPositions += 1
            let codes = EngramSquareCodes(encodedPosition: batch.board(i))
            fitCounter.count(codes, policyIndex: batch.policyIndex(i))
            recorder?.count(codes, policyIndex: batch.policyIndex(i))
        }
        guard pass4Hashes == pass1Hashes else {
            fail("error: pass 4 drew different batches than pass 1 (batch hashes differ); held-out results not written",
                 code: .corpusFailed)
        }

        // Comparisons with the patch: sets keyed over its 3×3 windows (decision T2).
        let patchIndex = relevance.setStreamIndex[.patch3x3]
        var comparisons: [Int] = []
        var methods: [String: String] = [:]
        var separateComparisons: [EngramHeldOutScorer.SeparateComparison] = []
        if patchIndex != nil {
            for set in [EngramFeatureSet.patch3x3Rank, .patch3x3File, .patch3x3Square] {
                guard let index = relevance.setStreamIndex[set] else { continue }
                comparisons.append(index)
                methods[set.rawValue] = "contains the patch"
            }
            for (j, joint) in counter.joints.enumerated() {
                comparisons.append(relevance.jointBase + j)
                methods[joint.name] = "joint key"
                separateComparisons.append(.init(set: joint.other, jointStreamIndex: relevance.jointBase + j,
                                                 windowStreamIndex: relevance.windowStreamIndexByJoint[j]))
            }
        }
        let scorer = EngramHeldOutScorer(streams: relevance.streams, eligible: relevance.eligible,
                                         fitTallies: fitCounter.tallies, patchStreamIndex: patchIndex,
                                         comparisonStreamIndices: comparisons, separateComparisons: separateComparisons)

        var capacity: CapacityState?
        if let capacityStreamIndex, let recorder {
            capacity = prepareCapacity(recorder: recorder, stream: relevance.streams[capacityStreamIndex],
                                       eligible: relevance.eligible[capacityStreamIndex], seed: inputs.options.seed)
        }

        progress("pass 5: held-out scoring (odd-indexed positions)")
        positionIndex = 0
        var scoredPositions = 0
        let scoreStarted = DispatchTime.now()
        let pass5Hashes = replayPass(inputs, positions: positions, label: "pass 5") { batch, i in
            defer { positionIndex += 1 }
            guard positionIndex % 2 == 1 else { return }
            scoredPositions += 1
            let board = batch.board(i)
            let codes = EngramSquareCodes(encodedPosition: board)
            let legal = EngramLegality.planMoves(encodedPosition: board)
            scorer.count(codes, policyIndex: batch.policyIndex(i), legal: legal)
            capacity?.scorer.count(codes, policyIndex: batch.policyIndex(i), legal: legal)
        }
        guard pass5Hashes == pass1Hashes else {
            fail("error: pass 5 drew different batches than pass 1 (batch hashes differ); held-out results not written",
                 code: .corpusFailed)
        }
        let folder = "\(positions)"
        out.write(EngramRelevanceCSV.heldOut(scorer), "\(folder)/held-out.csv")
        out.write(EngramRelevanceCSV.heldOutOverlap(scorer, methods: methods), "\(folder)/held-out-overlap.csv")
        if !separateComparisons.isEmpty {
            out.write(EngramRelevanceCSV.heldOutSeparate(scorer), "\(folder)/held-out-separate.csv")
        }

        var capacityRecord: [String: Any]?
        if let capacity, let capacityStreamIndex {
            // The exact score over eligible lookups is the fifth pass's, recomputed
            // from the packed counts: any difference is a bug in one of them.
            let fifth = scorer.tallies[capacityStreamIndex]
            guard let exactEligible = capacity.scorer.exact[.eligible],
                  exactEligible.lookups == fifth.lookups, exactEligible.bits == fifth.bits else {
                fail("error: sixth pass exact score over eligible lookups (\(String(describing: capacity.scorer.exact[.eligible]))) "
                     + "differs from the fifth pass's (\(fifth.lookups) lookups, \(fifth.bits) bits); capacity results not written",
                     code: .corpusFailed)
            }
            out.write(EngramCapacityCSV.width(capacity.scorer), "\(folder)/capacity-width.csv")
            out.write(EngramCapacityCSV.hash(capacity.scorer), "\(folder)/capacity-hash.csv")
            out.write(EngramCapacityCSV.collisions(capacity.collisions), "\(folder)/capacity-collisions.csv")
            var record = capacity.record
            record["exact_eligible_equals_fifth_pass"] = true
            record["score_seconds"] = (seconds(since: scoreStarted) * 1000).rounded() / 1000
            record["played_not_legal"] = capacity.scorer.playedNotLegal
            capacityRecord = record
        }
        var separateRecord: [String: Any]?
        if !separateComparisons.isEmpty {
            var record: [String: Any] = [:]
            record["file"] = "held-out-separate.csv"
            record["comparisons"] = separateComparisons.map { comparison -> [String: Any] in
                ["set": comparison.set.rawValue,
                 "joint_stream": relevance.streams[comparison.jointStreamIndex].name,
                 "window_stream": relevance.streams[comparison.windowStreamIndex].name]
            }
            record["window_stream_eligibility"] = "the set's own eligible patterns (same key per square)"
            record["window_streams_in_sample_passes"] = false
            record["lookups"] = "the joint key's matched lookups (joint key eligible and involved)"
            record["combinations"] = [
                "arithmetic": "q ∝ (p1 + p2) / 2",
                "geometric": "q ∝ (p1·p2)^0.5 (log-linear a = b = 0.5)",
                "product": "q ∝ p1·p2 (log-linear a = b = 1)",
                "log_linear": "q ∝ p1^a · p2^b, each normalised over the legal codes",
            ]
            record["log_linear_exponents"] = EngramTableCombination.exponents
            record["best_log_linear_selection"] = "best of the \(EngramTableCombination.gridSize) grid pairs, chosen on the "
                + "scored lookups themselves (2 parameters; optimism negligible at tens of millions of matched lookups, "
                + "not on a small run)"
            record["window_stream_scored_lookups"] = Dictionary(uniqueKeysWithValues: separateComparisons.map {
                (relevance.streams[$0.windowStreamIndex].name, scorer.tallies[$0.windowStreamIndex].lookups)
            })
            record["played_not_legal_includes_window_streams"] = true
            separateRecord = record
        }
        return HeldOutRecord(fitPositions: fitPositions, scoredPositions: scoredPositions,
                             // The fifth pass's streams only, so the figure keeps its meaning;
                             // the window streams' counts are in the separate block.
                             scoredInvolvedLookups: scorer.tallies[..<relevance.inSampleCount].reduce(0) { $0 + $1.lookups },
                             playedNotLegal: scorer.playedNotLegal, capacity: capacityRecord, separate: separateRecord)
    }

    /// The sixth pass's state between passes 4 and 5.
    private struct CapacityState {
        let scorer: EngramCapacityScorer
        let collisions: [EngramCollisionStats]
        let record: [String: Any]
    }

    /// After pass 4: the per-pattern fit counts, the hashed row tables, their
    /// collision statistics and the low-rank models (sixth pass, checks 1–2).
    private static func prepareCapacity(recorder: EngramFitLookupRecorder, stream: EngramKeyStream, eligible: [UInt64],
                                        seed: UInt64) -> CapacityState {
        let started = DispatchTime.now()
        let recorded = recorder.recordedLookups
        let patterns = recorder.finish()
        let eligibleSet = Set(eligible)
        progress("sixth pass: \(recorded) fit involved lookups, \(patterns.keys.count) patterns, "
                 + "\(patterns.codes.count) (pattern, code) entries")
        let mixedKeys = patterns.keys.map(EngramRowHash.mixed)
        var tables: [[EngramHashedRows]] = []
        var collisions: [EngramCollisionStats] = []
        for rowBits in EngramCapacityCheck.rowBits {
            let heads = (0..<EngramCapacityCheck.heads).map {
                EngramHashedRows(patterns: patterns, mixedKeys: mixedKeys, rowBits: rowBits, head: $0)
            }
            tables.append(heads)
            for headCount in 1...EngramCapacityCheck.heads {
                collisions.append(EngramCollisionStats(patterns: patterns, eligible: eligibleSet, tables: heads, heads: headCount))
            }
            progress("sixth pass: hashed rows at 2^\(rowBits) built")
        }
        let tablesSeconds = seconds(since: started)
        let fitStarted = DispatchTime.now()
        let models = EngramCapacityCheck.widths.map { width in
            EngramLowRankModel.fit(patterns: patterns, eligible: eligibleSet, width: width, seed: seed, progress: progress)
        }
        precondition(!models.isEmpty, "the width check fits at least one width")
        let scorer = EngramCapacityScorer(stream: stream, patterns: patterns, eligible: eligibleSet, tables: tables,
                                          heads: EngramCapacityCheck.heads, models: models)
        var record: [String: Any] = [:]
        record["key"] = EngramCapacityCheck.set.rawValue
        record["hash"] = "DCMSplitMix64.mix(key); head h reads bits [h*b, (h+1)*b)"
        record["row_bits"] = EngramCapacityCheck.rowBits
        record["heads"] = EngramCapacityCheck.heads
        record["widths"] = EngramCapacityCheck.widths
        record["fit_involved_lookups"] = recorded
        record["fit_patterns"] = patterns.keys.count
        record["fit_pattern_code_entries"] = patterns.codes.count
        record["width_fit"] = [
            "iterations": EngramLowRankModel.iterations,
            "learning_rate": Double(EngramLowRankModel.learningRate),
            "init_scale": Double(EngramLowRankModel.initScale),
            "patterns": models[0].patternKeys.count,
            "vocabulary": models[0].vocabularySize,
            "seed_streams": EngramCapacityCheck.widths.map { "engram.capacity.width.\($0)" },
        ] as [String: Any]
        record["tables_seconds"] = (tablesSeconds * 1000).rounded() / 1000
        record["width_fit_seconds"] = (seconds(since: fitStarted) * 1000).rounded() / 1000
        return CapacityState(scorer: scorer, collisions: collisions, record: record)
    }

    /// manifest.json: every input, the corpus's shards, the feed and the batch
    /// hashes, so a rerun can be checked against this one. Built key by key
    /// (one large heterogeneous literal is slow to type-check).
    private static func makeManifest(_ inputs: RunInputs, counter: EngramFrequencyCounter, feed summary: FeedSummary,
                                     checkpointRecords: [[String: Any]], passRecord: PassRecord,
                                     heldOutRecord: HeldOutRecord, elapsed: Double) -> [String: Any] {
        let options = inputs.options
        var manifest: [String: Any] = [:]
        manifest["schema"] = 7
        manifest["command"] = "engram-frequency"
        manifest["argv"] = inputs.argv
        var build: [String: Any] = [:]
        build["build_number"] = BuildInfo.buildNumber
        build["git_hash"] = BuildInfo.gitHash
        build["git_dirty"] = BuildInfo.gitDirty
        build["git_diff_sha256"] = BuildInfo.gitDiffSHA256 ?? NSNull()
        build["configuration"] = BuildInfo.configuration
        manifest["build"] = build
        manifest["seed"] = String(options.seed)
        manifest["rng_stream"] = "sampler (DCMRandomStreams, master seed above)"
        manifest["checkpoints"] = options.checkpoints
        var relevance: [String: Any] = [:]
        relevance["minimum_count"] = EngramRelevance.minimumCount
        relevance["listed_patterns"] = EngramRelevance.listedPatterns
        relevance["nontrivial_min_pieces"] = EngramRelevance.nonTrivialPieces
        relevance["move_signal_checkpoint"] = options.checkpoints[options.checkpoints.count - 1]
        relevance["move_signal_passes_batch_hashes_equal"] = true
        relevance["eligible_patterns_by_stream"] = passRecord.eligible
        relevance["joint_keys"] = counter.joints.map(\.name)
        relevance["choice_pass_involved_lookups"] = passRecord.choiceInvolvedLookups
        relevance["choice_pass_played_not_legal"] = passRecord.playedNotLegal
        var heldOut: [String: Any] = [:]
        heldOut["split"] = "fit on even-indexed sampled positions (pass 4), score odd-indexed (pass 5)"
        heldOut["pseudocount"] = EngramHeldOutScorer.pseudocount
        heldOut["fit_positions"] = heldOutRecord.fitPositions
        heldOut["scored_positions"] = heldOutRecord.scoredPositions
        heldOut["scored_involved_lookups"] = heldOutRecord.scoredInvolvedLookups
        heldOut["played_not_legal"] = heldOutRecord.playedNotLegal
        heldOut["passes_batch_hashes_equal"] = true
        heldOut["separate"] = heldOutRecord.separate ?? NSNull()
        relevance["held_out"] = heldOut
        relevance["capacity"] = heldOutRecord.capacity ?? NSNull()
        manifest["relevance"] = relevance
        var corpusRecord: [String: Any] = [:]
        corpusRecord["corpus_id"] = inputs.corpus.corpusID
        corpusRecord["path"] = inputs.corpusDirectory.path
        corpusRecord["ignored_open_shards"] = inputs.corpus.ignoredOpenShardURLs.map(\.lastPathComponent)
        var shardRecords: [[String: Any]] = []
        for shard in inputs.shards {
            var r: [String: Any] = [:]
            r["file"] = shard.url.lastPathComponent
            r["games"] = shard.games
            r["plies"] = shard.plies
            r["seal_sha256"] = shard.sealSHA256
            shardRecords.append(r)
        }
        corpusRecord["shards"] = shardRecords
        manifest["corpus"] = corpusRecord
        var parameters: [String: Any] = [:]
        parameters["file"] = inputs.parametersURL.path
        parameters["file_sha256"] = inputs.parametersFileSHA256
        parameters["snapshot_json"] = inputs.params.lineageParameters.snapshotJSON
        parameters["snapshot_sha256"] = inputs.params.lineageParameters.sha256
        parameters["keys_from_declared_defaults"] = inputs.keysFromDefaults
        manifest["parameters"] = parameters
        var model: [String: Any] = [:]
        model["file"] = inputs.modelURL.path
        model["file_sha256"] = inputs.modelSHA256
        model["input_encoding"] = inputs.network.inputEncoding.rawValue
        manifest["model"] = model
        var feed: [String: Any] = [:]
        feed["batch_size"] = summary.batchSize
        feed["replay_ratio_target"] = inputs.params.replayRatioTarget
        feed["positions_fed_per_step"] = summary.perStepFeed
        feed["buffer_capacity"] = inputs.params.replayBufferCapacity
        feed["min_prefill"] = summary.minPrefill
        feed["batches_sampled"] = summary.batchesSampled
        feed["games_fed"] = summary.tally.games
        feed["positions_fed"] = summary.tally.positions
        feed["games_skipped"] = summary.tally.skipped
        feed["games_rejected"] = summary.tally.rejected
        feed["last_epoch"] = summary.lastEpoch
        feed["next_game_within_epoch"] = summary.nextGameWithinEpoch
        manifest["feed"] = feed
        var outcomeTotals: [String: Any] = [:]
        outcomeTotals["positions"] = counter.positions
        outcomeTotals["outcome_sum"] = counter.outcomeSum
        outcomeTotals["decisive_positions"] = counter.decisivePositions
        manifest["outcomes"] = outcomeTotals
        var variants: [[String: Any]] = []
        for variant in counter.sets {
            variants.append(["name": variant.rawValue, "key_bits": variant.keyBits, "keys_per_position": variant.keysPerPosition])
        }
        manifest["variants"] = variants
        var hashes: [[String: Any]] = []
        for entry in summary.batchHashes {
            hashes.append(["trainer_step": entry.step, "batch_hash": entry.hash])
        }
        manifest["batch_hashes"] = hashes
        manifest["checkpoint_records"] = checkpointRecords
        manifest["elapsed_seconds"] = (elapsed * 1000).rounded() / 1000
        return manifest
    }

    // MARK: - Training's batches

    /// The batches a fresh corpus-replay run samples, one at a time: the
    /// replay buffer (the parameters' capacity and sampling constraints, the
    /// seed's `sampler` stream) fed by `CorpusReplayFeeder` from the corpus
    /// in order, prefilled to the run's minimum, then fed to
    /// `CorpusFeedPhase.target` before each step and sampled with the
    /// trainer's metadata pattern (`ChessTrainer.isBatchStatsStep`). Two
    /// streams built from the same inputs draw the same batches; every 100th
    /// batch's `BatchHashChain` hash is kept to prove it.
    ///
    /// The driving loop is a fresh-start copy of `CorpusReplayRunner`'s
    /// (decision E1); the pieces it drives are the shared ones.
    final class TrainingBatchStream {
        struct Batch {
            let count: Int
            let stride: Int
            let boards: UnsafePointer<Float>
            let moves: UnsafePointer<Int32>
            let zs: UnsafePointer<Float>
            func board(_ i: Int) -> UnsafePointer<Float> { boards + i * stride }
            func policyIndex(_ i: Int) -> Int { Int(moves[i]) }
            /// The sampled outcome z for the side to move: −1, 0 or +1.
            func outcome(_ i: Int) -> Int {
                let z = zs[i]
                precondition(z == -1 || z == 0 || z == 1, "a sampled outcome is −1, 0 or +1, got \(z)")
                return Int(z)
            }
        }

        let batchSize: Int
        let perStepFeed: Int
        let minPrefill: Int
        private(set) var prefilledPositions = 0
        private(set) var prefilledGames = 0
        private(set) var stream: CorpusGameStream
        private(set) var tally = CorpusReplayFeedTally()
        private(set) var batchesSampled = 0
        private(set) var batchHashes: [(step: Int, hash: String)] = []
        private let params: ReplayParams
        private let corpusID: String
        private let buffer: ReplayBuffer
        private let feeder: CorpusReplayFeeder
        private var feedPhase: CorpusFeedPhase
        private let stride: Int
        private let boards: UnsafeMutablePointer<Float>
        private let moves: UnsafeMutablePointer<Int32>
        private let zs: UnsafeMutablePointer<Float>
        private let plies: UnsafeMutablePointer<UInt16>
        private let gameLengths: UnsafeMutablePointer<UInt16>
        private let taus: UnsafeMutablePointer<Float>
        private let hashes: UnsafeMutablePointer<UInt64>
        private let workerGameIds: UnsafeMutablePointer<UInt32>
        private let materials: UnsafeMutablePointer<UInt8>

        init(params: ReplayParams, network: ChessMPSNetwork, shardURLs: [URL], seed: UInt64, corpusID: String) {
            self.params = params
            self.corpusID = corpusID
            batchSize = max(1, params.trainingBatchSize)
            perStepFeed = max(1, Int((Double(batchSize) / params.replayRatioTarget).rounded()))
            minPrefill = max(batchSize, params.replayBufferMinPositionsBeforeTraining)
            buffer = ReplayBuffer(capacity: params.replayBufferCapacity, inputEncoding: network.inputEncoding,
                                  sampler: DCMRandomStreams(masterSeed: seed).generator(.sampler))
            buffer.setSamplingConstraints(params.samplingConstraints)
            feeder = CorpusReplayFeeder(network: network, buffer: buffer)
            stream = CorpusGameStream(shardURLs: shardURLs)
            stride = buffer.reconstructedStride
            boards = .allocate(capacity: batchSize * stride)
            moves = .allocate(capacity: batchSize)
            zs = .allocate(capacity: batchSize)
            plies = .allocate(capacity: batchSize)
            gameLengths = .allocate(capacity: batchSize)
            taus = .allocate(capacity: batchSize)
            hashes = .allocate(capacity: batchSize)
            workerGameIds = .allocate(capacity: batchSize)
            materials = .allocate(capacity: batchSize)
            feedPhase = .starting(fedPositions: 0, perStep: perStepFeed)
            while buffer.count < minPrefill { feedOne() }
            feedPhase = .starting(fedPositions: tally.positions, perStep: perStepFeed)
            prefilledPositions = buffer.count
            prefilledGames = tally.games
        }

        deinit {
            boards.deallocate(); moves.deallocate(); zs.deallocate(); plies.deallocate(); gameLengths.deallocate()
            taus.deallocate(); hashes.deallocate(); workerGameIds.deallocate(); materials.deallocate()
        }

        private func feedOne() {
            let game: GameRecord
            do {
                game = try stream.nextGame()
            } catch {
                EngramFrequencyCLI.fail("error: corpus \(corpusID): \(error.localizedDescription)", code: .corpusFailed)
            }
            if let rejection = tally.record(feeder.feed(game)) {
                SessionLogger.shared.log("[ENGRAM] epoch=\(stream.epoch) game=\(stream.nextGameWithinEpoch - 1) \(rejection)")
            }
        }

        /// The next training step's batch. Valid until the next call.
        func nextBatch() -> Batch {
            let target = feedPhase.target(step: batchesSampled)
            while tally.positions < target { feedOne() }
            let trainerStep = batchesSampled + 1
            let isStatsStep = ChessTrainer.isBatchStatsStep(trainerStep: trainerStep,
                                                            batchStatsInterval: params.parameters.batchStatsInterval)
            let sampled = buffer.sample(
                count: batchSize, intoBoards: boards, moves: moves, zs: zs,
                plies: isStatsStep ? plies : nil, gameLengths: isStatsStep ? gameLengths : nil,
                taus: isStatsStep ? taus : nil, hashes: isStatsStep ? hashes : nil,
                workerGameIds: isStatsStep ? workerGameIds : nil, materialCounts: isStatsStep ? materials : nil)
            guard sampled else {
                EngramFrequencyCLI.fail("error: the replay buffer could not sample a batch of \(batchSize) at step \(trainerStep) "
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
                batchHashes.append((trainerStep, hash))
            }
            batchesSampled += 1
            return Batch(count: batchSize, stride: stride, boards: UnsafePointer(boards),
                         moves: UnsafePointer(moves), zs: UnsafePointer(zs))
        }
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
