import CryptoKit
import Darwin
import Foundation
import os

/// `--stockfish-loss`: Stockfish centipawn loss of a lineage's moves
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, B1; rules in
/// `StockfishLoss`).
///
/// ```
/// DrewsChessMachine --stockfish-loss --checkpoint-list <checkpoints.json> --loss-steps <s1,s2,…>
///     --stockfish <engine> --stockfish-cache <folder> --loss-out <new folder>
///     [--stockfish-depth 14] [--stockfish-engines 4]
///     ( --probe-records <folder> --probe-set-file <set.json>      puzzles: the played move is the record's top 1
///     | --loss-corpus <id or folder> [--loss-positions 2000] )   ordinary play: one held-out position per game
/// ```
///
/// Puzzles: per listed checkpoint, the played move is its probe record's top 1
/// (F2); both the played move's child and every accepted move's child are
/// evaluated, the right move being the best-valued accepted one. Ordinary
/// play: the network (each listed checkpoint, a forward pass on the GPU) plays
/// its top 1 on positions sampled one per game from a held-out corpus, and its
/// loss is measured against the move the game played and against Stockfish's
/// own best move.
///
/// Engines run `Threads 1`, `Hash 64`, `MultiPV 1`, a fresh `ucinewgame`
/// before every search, at most `--stockfish-engines` (≤ 4) at once (the
/// trainers use the CPU too). Every evaluation is cached under its parent FEN,
/// move, depth, binary SHA-256, `id name` and options; a run evaluates only
/// what the cache lacks and publishes its new rows as new cache parts.
///
/// Exit status: 0 done; 180 usage; 181 list, records or corpus unusable; 182
/// output or cache unusable; 183 engine failure; 184 network failure.
enum StockfishLossCLI {
    static let flag = "--stockfish-loss"
    static let stepsFlag = "--loss-steps"
    static let engineFlag = "--stockfish"
    static let cacheFlag = "--stockfish-cache"
    static let outFlag = "--loss-out"
    static let depthFlag = "--stockfish-depth"
    static let enginesFlag = "--stockfish-engines"
    static let corpusFlag = "--loss-corpus"
    static let positionsFlag = "--loss-positions"
    static let defaultDepth = 14
    static let maximumEngines = 4
    static let defaultPositions = 2_000
    static let threads = 1
    static let hashMB = 64
    static let multiPV = 1
    static let cachePartRows = 5_000
    /// The cache key's move for a parent position's own best-move search.
    static let bestMoveKey = "(best)"
    /// The held-out corpus sample's seed (one position per game).
    static let corpusSampleSeed: UInt64 = 0x5346_4C4F_5353_0001  // "SFLOSS"

    private enum ExitCode: Int32 {
        case usage = 180
        case inputUnusable = 181
        case outputUnusable = 182
        case engineFailed = 183
        case networkFailed = 184
    }

    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }
        SessionLogger.shared.start()
        let arguments: InsightCLIArguments
        do {
            arguments = try InsightCLIArguments(
                rawArgs, command: flag,
                valueFlags: [CheckpointHistoryCLI.listFlag, stepsFlag, engineFlag, cacheFlag, outFlag, depthFlag, enginesFlag,
                             CheckpointHistoryCLI.recordsFlag, ProbeModelCLI.setFileFlag, corpusFlag, positionsFlag],
                switchFlags: [flag])
            for required in [CheckpointHistoryCLI.listFlag, stepsFlag, engineFlag, cacheFlag, outFlag] {
                _ = try arguments.required(required)
            }
            let puzzles = arguments.values[CheckpointHistoryCLI.recordsFlag] != nil
            let corpus = arguments.values[corpusFlag] != nil
            guard puzzles != corpus else {
                throw InsightCLIArguments.UsageError(message: "give either \(CheckpointHistoryCLI.recordsFlag) (puzzles) or \(corpusFlag) (ordinary play)")
            }
            if puzzles { _ = try arguments.required(ProbeModelCLI.setFileFlag) }
            let engines = try arguments.positiveInt(enginesFlag, defaultValue: maximumEngines)
            guard engines <= maximumEngines else {
                throw InsightCLIArguments.UsageError(message: "\(enginesFlag) is at most \(maximumEngines)")
            }
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        // The corpus folder is resolved here, on the main thread, where the
        // app's resolver lives.
        let corpusDirectory = arguments.values[corpusFlag].flatMap { argument in
            MainActor.assumeIsolated { DrewsChessMachineApp.resolveCorpusDirectory(argument) }
        }
        do {
            try runBlocking { try await run(arguments, corpusDirectory: corpusDirectory) }
        } catch let failure as Failure {
            fail("error: \(failure.message)", code: failure.code)
        } catch {
            fail("error: \(error.localizedDescription)", code: .engineFailed)
        }
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    private struct Failure: Error {
        let message: String
        let code: ExitCode
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[SF-LOSS] " + message + "\n").utf8))
        SessionLogger.shared.log("[SF-LOSS] " + message)
    }

    /// One child (or best-move) evaluation to run.
    struct Job: Sendable, Hashable {
        let fen: String
        /// A UCI move, or `bestMoveKey` for the parent's own search.
        let move: String
        /// The position to search: the child's FEN, or the parent's.
        let searchFEN: String
    }

    private static func run(_ arguments: InsightCLIArguments, corpusDirectory: URL?) async throws {
        func step<T>(_ code: ExitCode, _ what: String, _ body: () throws -> T) throws -> T {
            do { return try body() } catch { throw Failure(message: "\(what): \(error.localizedDescription)", code: code) }
        }
        let listed = try step(.inputUnusable, CheckpointHistoryCLI.listFlag) {
            try CheckpointList.read(at: try arguments.url(CheckpointHistoryCLI.listFlag))
        }
        let entries = try step(.inputUnusable, stepsFlag) {
            try arguments.intList(stepsFlag).map { try listed.list.entry(atStep: $0) }
        }
        let depth = try step(.usage, depthFlag) { try arguments.positiveInt(depthFlag, defaultValue: defaultDepth) }
        let engineCount = try step(.usage, enginesFlag) { try arguments.positiveInt(enginesFlag, defaultValue: maximumEngines) }
        let engineURL = try step(.usage, engineFlag) { try arguments.url(engineFlag).resolvingSymlinksInPath() }
        let cacheFolder = try step(.outputUnusable, cacheFlag) { () -> URL in
            let folder = try arguments.url(cacheFlag)
            if try FileSafety.existingItem(at: folder) == nil { _ = try FileSafety.createNewDirectory(at: folder) }
            return folder
        }
        let outURL = try step(.outputUnusable, outFlag) { () -> URL in
            let url = try arguments.url(outFlag)
            _ = try FileSafety.createNewDirectory(at: url)
            return url
        }

        // The engines and their identity.
        let binarySHA256 = try step(.engineFailed, engineFlag) { try AblationRunFolder.fileSHA256(at: engineURL) }
        let engines: [UCIArbiter]
        let identity: StockfishLoss.EngineIdentity
        do {
            (engines, identity) = try await launchEngines(engineURL: engineURL, binarySHA256: binarySHA256, depth: depth,
                                                          count: engineCount, label: "stockfish-loss")
        } catch {
            throw Failure(message: "\(engineFlag) \(engineURL.path): \(error.localizedDescription)", code: .engineFailed)
        }
        let idName = identity.idName
        let cache: [String: UCIScore]
        do {
            cache = try StockfishLoss.loadCache(folder: cacheFolder, engine: identity)
        } catch {
            for engine in engines { await engine.shutdown() }
            throw Failure(message: "\(cacheFlag): \(error.localizedDescription)", code: .outputUnusable)
        }
        say("\(engines.count) engines (\(idName), depth \(depth)); \(cache.count) cached evaluations")

        let common: [String: Any] = [
            "schema": 1, "build": BuildInfo.buildNumber, "git": BuildInfo.gitHash, "checkpoint_list_sha256": listed.sha256,
            "engine": ["path": engineURL.path, "binary_sha256": binarySHA256, "id_name": idName, "depth": depth,
                       "threads": threads, "hash_mb": hashMB, "multipv": multiPV, "processes": engines.count],
            "rules": ["perspective": "child scored with the opponent to move, negated into the mover's view",
                      "checkmate_child": StockfishLoss.mateValue, "stalemate_child": 0,
                      "engine_mate_n": "±(\(StockfishLoss.mateValue) − \(StockfishLoss.mateStep)·|n|)",
                      "loss_cap": StockfishLoss.lossCap, "mate_missed": "right child ≥ \(StockfishLoss.mateThreshold), played below"],
        ]
        do {
            if arguments.values[CheckpointHistoryCLI.recordsFlag] != nil {
                try await puzzleLosses(arguments: arguments, entries: entries, engines: engines, identity: identity, cache: cache,
                                       cacheFolder: cacheFolder, outURL: outURL, common: common)
            } else {
                try await corpusLosses(arguments: arguments, corpusDirectory: corpusDirectory, entries: entries, engines: engines, identity: identity, cache: cache,
                                       cacheFolder: cacheFolder, outURL: outURL, common: common)
            }
        } catch {
            for engine in engines { await engine.shutdown() }
            throw error
        }
        for engine in engines { await engine.shutdown() }
        say("done: \(outURL.path)")
    }

    // MARK: - Engine work

    /// `count` engines at this command's options (`Threads 1`, `Hash 64`,
    /// `MultiPV 1`, depth `depth`), handshaken, and their identity (the cache
    /// key's engine part). Shared with B6's audit (`NegativeAdvantageAuditCLI`).
    /// Every engine started is shut down when any fails.
    static func launchEngines(engineURL: URL, binarySHA256: String, depth: Int, count: Int,
                              label: String) async throws -> (engines: [UCIArbiter], identity: StockfishLoss.EngineIdentity) {
        let options = [UCIArbiter.Option(name: "Threads", value: String(threads)),
                       UCIArbiter.Option(name: "Hash", value: String(hashMB)),
                       UCIArbiter.Option(name: "MultiPV", value: String(multiPV))]
        var engines: [UCIArbiter] = []
        var idName: String?
        for index in 0..<count {
            let engine = UCIArbiter(configuration: .init(command: engineURL, options: options, goLimit: "depth \(depth)",
                                                         label: "\(label)#\(index)", moveTimeout: .seconds(120)))
            do {
                try await engine.launch()
                let identity = try await engine.handshake()
                guard let name = identity.idName else { throw UCIArbiterError.protocolViolation("the engine sent no id name") }
                if let idName, idName != name { throw UCIArbiterError.protocolViolation("engines name themselves \(idName) and \(name)") }
                idName = name
            } catch {
                for started in engines { await started.shutdown() }
                await engine.shutdown()
                throw error
            }
            engines.append(engine)
        }
        guard let idName else {
            throw UCIArbiterError.protocolViolation("no engine started")
        }
        return (engines, StockfishLoss.EngineIdentity(binarySHA256: binarySHA256, idName: idName, depth: depth,
                                                      threads: threads, hashMB: hashMB, multiPV: multiPV))
    }

    /// Every job's score: cached ones from `cache`, the rest searched on the
    /// engines (each its own task, pulling the next job), new rows published
    /// as cache parts as they accumulate.
    static func evaluate(_ jobs: [Job], engines: [UCIArbiter], identity: StockfishLoss.EngineIdentity,
                         cache: [String: UCIScore], cacheFolder: URL) async throws -> [String: (score: UCIScore, best: String?)] {
        var results: [String: (score: UCIScore, best: String?)] = [:]
        var todo: [Job] = []
        for job in Set(jobs) {
            if job.move != bestMoveKey, let cached = cache[StockfishLoss.cacheKey(fen: job.fen, move: job.move)] {
                results[StockfishLoss.cacheKey(fen: job.fen, move: job.move)] = (cached, nil)
            } else {
                todo.append(job)
            }
        }
        todo.sort { ($0.fen, $0.move) < ($1.fen, $1.move) }
        let queue = todo
        say("\(queue.count) evaluations to run, \(results.count) from the cache")
        let next = OSAllocatedUnfairLock(initialState: 0)
        let collected = OSAllocatedUnfairLock<(rows: [StockfishLoss.CacheRow], part: Int, done: Int)>(initialState: ([], 0, 0))
        let run = UUID().uuidString.prefix(8).lowercased()
        let found = try await withThrowingTaskGroup(of: [(String, UCIScore, String?)].self) { group in
            for engine in engines {
                group.addTask {
                    var out: [(String, UCIScore, String?)] = []
                    while true {
                        try Task.checkCancellation()
                        let index = next.withLock { value -> Int in defer { value += 1 }; return value }
                        guard index < queue.count else { return out }
                        let job = queue[index]
                        try await engine.startNewGame()
                        let searched = try await engine.search(fen: job.searchFEN, limit: "depth \(identity.depth)")
                        var best: String?
                        if case .move(let move) = searched.best { best = move }
                        out.append((StockfishLoss.cacheKey(fen: job.fen, move: job.move), searched.score, best))
                        // A best-move search is not a child evaluation: it is
                        // not cached (its move is what the run needs).
                        guard job.move != bestMoveKey else { continue }
                        let part = collected.withLock { state -> (rows: [StockfishLoss.CacheRow], part: Int)? in
                            state.rows.append(StockfishLoss.CacheRow(fen: job.fen, move: job.move, engine: identity, score: searched.score))
                            state.done += 1
                            guard state.rows.count >= cachePartRows else { return nil }
                            defer { state.rows = []; state.part += 1 }
                            return (state.rows, state.part)
                        }
                        if let part {
                            try await publishCachePart(part.rows, folder: cacheFolder, run: String(run), part: part.part)
                            say("\(collected.withLock { $0.done }) of \(queue.count) evaluated")
                        }
                    }
                }
            }
            var all: [(String, UCIScore, String?)] = []
            for try await part in group { all += part }
            return all
        }
        let rest = collected.withLock { $0 }
        try await publishCachePart(rest.rows, folder: cacheFolder, run: String(run), part: rest.part)
        for (key, score, best) in found { results[key] = (score, best) }
        return results
    }

    /// The one queue every cache part is encoded and written on.
    ///
    /// `evaluate` runs one task per engine on the cooperative pool, and a
    /// part is `cachePartRows` JSON rows encoded and written through `FileSafety`
    /// (a staged write, a full sync and an exclusive rename): long synchronous work
    /// that would hold a cooperative thread while the other engines' tasks
    /// wait to hand out their next job. Serial, so two parts reaching the
    /// disk at once never compete for it; each part still has its own
    /// name, so their order does not matter.
    private static let cachePartPublishingQueue = DispatchQueue(label: "StockfishLossCLI.cachePartPublishing",
                                                                qos: .userInitiated)

    /// Publishes `rows` as a cache part (`StockfishLoss.publishCachePart`,
    /// the one writer) on `cachePartPublishingQueue`, and returns once the
    /// part is on disk or its write failed. The caller waits, as it did when
    /// it wrote the part itself, so a part is published before its engine
    /// takes another job: a crash loses at most the rows not yet in a part,
    /// and a failed write still ends the run.
    private static func publishCachePart(_ rows: [StockfishLoss.CacheRow], folder: URL, run: String, part: Int) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            cachePartPublishingQueue.async {
                continuation.resume(with: Result {
                    try StockfishLoss.publishCachePart(rows, folder: folder, run: run, part: part)
                })
            }
        }
    }

    /// A child evaluation of `move` from `state`: terminal outcomes are
    /// decided here, everything else is a job.
    static func childJob(state: GameState, fen: String, move: ChessMove) -> (job: Job?, terminal: StockfishLoss.ChildEvaluation?) {
        switch BoardConceptLabels.outcome(after: move, in: state) {
        case .checkmate: return (nil, .checkmate)
        case .stalemate: return (nil, .stalemate)
        case .ongoing:
            let child = FENParser.fen(from: MoveGenerator.applyMove(move, to: state))
            return (Job(fen: fen, move: move.uci, searchFEN: child), nil)
        }
    }

    static func moverValue(state: GameState, fen: String, move: ChessMove,
                           results: [String: (score: UCIScore, best: String?)]) throws -> Int {
        let child = childJob(state: state, fen: fen, move: move)
        if let terminal = child.terminal { return StockfishLoss.moverValue(terminal) }
        guard let found = results[StockfishLoss.cacheKey(fen: fen, move: move.uci)] else {
            throw Failure(message: "no evaluation of \(move.uci) from \(fen)", code: .engineFailed)
        }
        return StockfishLoss.moverValue(.engine(found.score))
    }

    // MARK: - Puzzles

    private static func puzzleLosses(arguments: InsightCLIArguments, entries: [CheckpointList.Entry], engines: [UCIArbiter],
                                     identity: StockfishLoss.EngineIdentity, cache: [String: UCIScore], cacheFolder: URL,
                                     outURL: URL, common: [String: Any]) async throws {
        let battery = try ProbeModelCLI.batteries(for: .setFile(path: try arguments.required(ProbeModelCLI.setFileFlag)))[0]
        let probes = battery.testSet.probes
        let recordsFolder = try arguments.url(CheckpointHistoryCLI.recordsFlag)
        let fens = probes.map { FENParser.fen(from: $0.state) }
        // The played move of every puzzle at every checkpoint.
        var played: [[ChessMove]] = []
        for entry in entries {
            let stored: (companion: ProbeRecordStore.Companion, record: AblationPassRecord)
            do {
                stored = try ProbeRecordStore.record(for: entry, setLabel: battery.label,
                                                     setFingerprintSHA256: battery.testSet.fingerprintSHA256, in: recordsFolder)
            } catch {
                throw Failure(message: "\(CheckpointHistoryCLI.recordsFlag): \(error.localizedDescription)", code: .inputUnusable)
            }
            guard let top = stored.record.topMoves, top.count == probes.count else {
                throw Failure(message: "the record of step \(entry.trainerStep) has no top moves for \(probes.count) puzzles",
                              code: .inputUnusable)
            }
            played.append(try probes.indices.map { i in
                guard let index = top[i].policyIndices.first,
                      let move = PolicyEncoding.decode(channel: Int(index) / 64, row: Int(index) % 64 / 8, col: Int(index) % 8,
                                                       state: probes[i].state) else {
                    throw Failure(message: "step \(entry.trainerStep), puzzle \(probes[i].name): no legal top move", code: .inputUnusable)
                }
                return move
            })
        }
        // Every child to evaluate: each accepted legal move, and each played move.
        var jobs: [Job] = []
        let accepted: [[ChessMove]] = probes.map { probe in
            let legal = MoveGenerator.legalMoves(for: probe.state)
            return probe.acceptable.filter { legal.contains($0) }.sorted { $0.uci < $1.uci }
        }
        for i in probes.indices {
            for move in accepted[i] { if let job = childJob(state: probes[i].state, fen: fens[i], move: move).job { jobs.append(job) } }
            for column in played { if let job = childJob(state: probes[i].state, fen: fens[i], move: column[i]).job { jobs.append(job) } }
        }
        let results = try await evaluate(jobs, engines: engines, identity: identity, cache: cache, cacheFolder: cacheFolder)

        var summaries: [[String: Any]] = []
        for (k, entry) in entries.enumerated() {
            var rows = Data()
            var groups = LossGroups()
            for i in probes.indices {
                guard !accepted[i].isEmpty else {
                    throw Failure(message: "puzzle \(probes[i].name) has no legal accepted move", code: .inputUnusable)
                }
                let rightValues = try accepted[i].map { try moverValue(state: probes[i].state, fen: fens[i], move: $0, results: results) }
                guard let rightValue = rightValues.max(), let rightIndex = rightValues.firstIndex(of: rightValue) else {
                    throw Failure(message: "puzzle \(probes[i].name): no right value", code: .engineFailed)
                }
                let playedValue = try moverValue(state: probes[i].state, fen: fens[i], move: played[k][i], results: results)
                let loss = StockfishLoss.loss(rightValue: rightValue, playedValue: playedValue)
                let mateMissed = StockfishLoss.isMateMissed(rightValue: rightValue, playedValue: playedValue)
                let meta = battery.puzzleMetadata[probes[i].name]
                let phase = try BoardConceptLabels(probes[i].state).phaseLabel
                var keys = ["all", "phase:\(phase)", "category:\(probes[i].category.rawValue)"]
                if let rating = meta?.rating { keys.append("rating:\(AblationSummary.ratingBandKey(rating))") }
                keys += (meta?.themeTags ?? []).map { "tag:\($0)" }
                groups.add(keys: keys, loss: loss, mateMissed: mateMissed, solved: probes[i].acceptable.contains(played[k][i]))
                let row: [String: Any] = [
                    "index": i, "id": meta?.id ?? probes[i].name, "played": played[k][i].uci, "right": accepted[i][rightIndex].uci,
                    "right_value": rightValue, "played_value": playedValue, "loss": loss, "loss_capped": StockfishLoss.cappedLoss(loss),
                    "mate_missed": mateMissed, "phase": phase,
                ]
                rows.append(try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]))
                rows.append(Data("\n".utf8))
            }
            _ = try FileSafety.publishNewFile(rows, to: outURL.appendingPathComponent("puzzles-step\(entry.trainerStep).jsonl"))
            summaries.append(["trainer_step": entry.trainerStep, "model_id": entry.modelID, "groups": groups.jsonObject])
            say("step \(entry.trainerStep): mean capped loss \(String(format: "%.1f", groups.meanCapped("all"))) cp")
        }
        var out = common
        out["mode"] = "puzzles"
        out["set"] = ["id": battery.testSet.id, "fingerprint_sha256": battery.testSet.fingerprintSHA256, "puzzles": probes.count]
        out["checkpoints"] = summaries
        try CheckpointHistoryCLI.publishJSON(out, to: outURL.appendingPathComponent("summary.json"))
    }

    // MARK: - Ordinary play

    private static func corpusLosses(arguments: InsightCLIArguments, corpusDirectory: URL?, entries: [CheckpointList.Entry], engines: [UCIArbiter],
                                     identity: StockfishLoss.EngineIdentity, cache: [String: UCIScore], cacheFolder: URL,
                                     outURL: URL, common: [String: Any]) async throws {
        let corpusArgument = try arguments.required(corpusFlag)
        guard let directory = corpusDirectory else {
            throw Failure(message: "\(corpusFlag): no corpus at '\(corpusArgument)'", code: .inputUnusable)
        }
        let requested = try arguments.positiveInt(positionsFlag, defaultValue: defaultPositions)
        let sample = try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<EngramAnalysisPositions, Error>) in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(with: Result {
                    try EngramAnalysisPositions.corpus(directory: directory, requested: requested, sampleSeed: corpusSampleSeed)
                })
            }
        }
        let positions = sample.positions
        let fens = positions.map { FENParser.fen(from: $0.state) }
        // The network's top 1 at every checkpoint (a forward pass each).
        var top: [[ChessMove]] = []
        for entry in entries {
            do {
                top.append(try await networkTopMoves(entry: entry, positions: positions))
            } catch {
                throw Failure(message: "step \(entry.trainerStep): \(error.localizedDescription)", code: .networkFailed)
            }
        }
        var jobs: [Job] = []
        for (p, position) in positions.enumerated() {
            jobs.append(Job(fen: fens[p], move: bestMoveKey, searchFEN: fens[p]))
            if let game = position.nextMove, let job = childJob(state: position.state, fen: fens[p], move: game).job { jobs.append(job) }
            for column in top { if let job = childJob(state: position.state, fen: fens[p], move: column[p]).job { jobs.append(job) } }
        }
        var results = try await evaluate(jobs, engines: engines, identity: identity, cache: cache, cacheFolder: cacheFolder)
        // Stockfish's best moves' children, evaluated like any other move.
        var bestMoves: [ChessMove?] = []
        var bestJobs: [Job] = []
        for (p, position) in positions.enumerated() {
            let legal = MoveGenerator.legalMoves(for: position.state)
            let best = results[StockfishLoss.cacheKey(fen: fens[p], move: bestMoveKey)]?.best.flatMap { ChessMove.parseUCI($0, legal: legal) }
            bestMoves.append(best)
            if let best, let job = childJob(state: position.state, fen: fens[p], move: best).job { bestJobs.append(job) }
        }
        // Children the first pass already evaluated are reused.
        var known = cache
        for (key, found) in results { known[key] = found.score }
        let bestResults = try await evaluate(bestJobs, engines: engines, identity: identity, cache: known, cacheFolder: cacheFolder)
        results.merge(bestResults) { current, _ in current }

        var summaries: [[String: Any]] = []
        for (k, entry) in entries.enumerated() {
            var rows = Data()
            var versusGame = LossGroups(), versusBest = LossGroups()
            for (p, position) in positions.enumerated() {
                guard let game = position.nextMove, let best = bestMoves[p] else {
                    throw Failure(message: "position \(p) has no game move or no engine best move", code: .engineFailed)
                }
                let topValue = try moverValue(state: position.state, fen: fens[p], move: top[k][p], results: results)
                let gameValue = try moverValue(state: position.state, fen: fens[p], move: game, results: results)
                let bestValue = try moverValue(state: position.state, fen: fens[p], move: best, results: results)
                let phase = try BoardConceptLabels(position.state).phaseLabel
                let lossGame = StockfishLoss.loss(rightValue: gameValue, playedValue: topValue)
                let lossBest = StockfishLoss.loss(rightValue: bestValue, playedValue: topValue)
                versusGame.add(keys: ["all", "phase:\(phase)"], loss: lossGame,
                               mateMissed: StockfishLoss.isMateMissed(rightValue: gameValue, playedValue: topValue), solved: top[k][p] == game)
                versusBest.add(keys: ["all", "phase:\(phase)"], loss: lossBest,
                               mateMissed: StockfishLoss.isMateMissed(rightValue: bestValue, playedValue: topValue), solved: top[k][p] == best)
                let row: [String: Any] = [
                    "index": p, "fen": fens[p], "network": top[k][p].uci, "game": game.uci, "best": best.uci,
                    "network_value": topValue, "game_value": gameValue, "best_value": bestValue,
                    "loss_vs_game": lossGame, "loss_vs_best": lossBest, "phase": phase,
                ]
                rows.append(try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]))
                rows.append(Data("\n".utf8))
            }
            _ = try FileSafety.publishNewFile(rows, to: outURL.appendingPathComponent("corpus-step\(entry.trainerStep).jsonl"))
            summaries.append(["trainer_step": entry.trainerStep, "model_id": entry.modelID,
                              "versus_game_move": versusGame.jsonObject, "versus_stockfish_best": versusBest.jsonObject])
            say("step \(entry.trainerStep): mean capped loss vs game \(String(format: "%.1f", versusGame.meanCapped("all"))) cp, "
                + "vs best \(String(format: "%.1f", versusBest.meanCapped("all"))) cp")
        }
        var out = common
        out["mode"] = "ordinary_play"
        out["corpus"] = sample.jsonObject
        out["checkpoints"] = summaries
        try CheckpointHistoryCLI.publishJSON(out, to: outURL.appendingPathComponent("summary.json"))
    }

    /// The network's top-1 legal move on each position (production inference,
    /// `TacticalProbeRunner.runBatch`, each position encoded with its game
    /// history).
    static func networkTopMoves(entry: CheckpointList.Entry, positions: [EngramAnalysisPositions.Position]) async throws -> [ChessMove] {
        let (file, identity) = try AblationRunFolder.loadModel(at: URL(fileURLWithPath: entry.path))
        try CheckpointList.requireUnchanged(entry, actualSHA256: identity.fileSHA256)
        let network = try ChessMPSNetwork(.overwrittenByLoad, arch: file.architecture)
        let baseCount = network.network.trainableVariables.count + network.network.bnRunningStatsVariables.count
        try await network.network.loadWeights(Array(file.weights.prefix(baseCount)))
        var moves: [ChessMove] = []
        var start = 0
        while start < positions.count {
            let end = min(start + ProbeModelCLI.forwardChunkPositions, positions.count)
            let chunk = Array(positions[start..<end])
            let probes = try chunk.map { position -> TacticalProbe in
                guard let game = position.nextMove else { throw Failure(message: "a corpus position has no game move", code: .inputUnusable) }
                return TacticalProbe(name: "corpus", shortDescription: "corpus", category: .lichessMiddlegame,
                                     state: position.state, acceptable: [game])
            }
            var input: [Float] = []
            for position in chunk {
                input += BoardEncoder.encode(position.state, history: position.history, encoding: file.architecture.inputEncoding)
            }
            let batch = await TacticalProbeRunner.runBatch(probes, encodedInput: input, against: network)
            guard batch.results.count == chunk.count, batch.nonFinitePositions == 0 else {
                throw Failure(message: "the forward pass failed or returned non-finite outputs", code: .networkFailed)
            }
            for result in batch.results {
                guard let top = result.topMoves.first?.move else {
                    throw Failure(message: "a position has no top move", code: .networkFailed)
                }
                moves.append(top)
            }
            start = end
        }
        return moves
    }

    /// Losses grouped by key ("all", "phase:…", "category:…", "rating:…", "tag:…").
    struct LossGroups {
        private var groups: [String: (n: Int, cappedSum: Int, losses: [Int], mateMissed: Int, solved: Int)] = [:]

        mutating func add(keys: [String], loss: Int, mateMissed: Bool, solved: Bool) {
            for key in keys {
                // Mutated in place: copying out a group holding 90,378
                // losses per puzzle would make the accumulation quadratic.
                groups[key, default: (0, 0, [], 0, 0)].n += 1
                groups[key, default: (0, 0, [], 0, 0)].cappedSum += StockfishLoss.cappedLoss(loss)
                groups[key, default: (0, 0, [], 0, 0)].losses.append(loss)
                if mateMissed { groups[key, default: (0, 0, [], 0, 0)].mateMissed += 1 }
                if solved { groups[key, default: (0, 0, [], 0, 0)].solved += 1 }
            }
        }

        func meanCapped(_ key: String) -> Double {
            guard let group = groups[key], group.n > 0 else { return .nan }
            return Double(group.cappedSum) / Double(group.n)
        }

        /// Each group's counts and, for a group of at least
        /// `AblationSummary.minimumCellPuzzles` puzzles, its mean capped and
        /// median loss. A smaller group shows its counts only (ST4, the rule
        /// every other insight product applies): a mean of ten puzzles would
        /// sit in the report beside means of thousands.
        var jsonObject: [String: Any] {
            groups.mapValues { group -> [String: Any] in
                var object: [String: Any] = ["n": group.n, "mate_missed": group.mateMissed, "played_right": group.solved]
                guard group.n >= AblationSummary.minimumCellPuzzles else {
                    object["statistics"] = "n/a (fewer than \(AblationSummary.minimumCellPuzzles) puzzles)"
                    return object
                }
                let sorted = group.losses.sorted()
                let middle = sorted.count / 2
                let median = sorted.count % 2 == 1 ? Double(sorted[middle]) : Double(sorted[middle - 1] + sorted[middle]) / 2
                object["mean_capped_loss"] = Double(group.cappedSum) / Double(group.n)
                object["median_loss"] = median
                return object
            }
        }
    }
}
