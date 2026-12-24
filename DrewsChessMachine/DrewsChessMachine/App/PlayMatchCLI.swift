import Foundation
import os

/// `--play-match <model A> --match-against <model B> --match-openings-corpus <id or folder>
/// --match-out <new file.json> [--match-games 1000] [--match-opening-plies 8] [--match-concurrency 200]
/// [--match-tau <start>,<decay per ply>,<floor> | --match-tau-a <schedule> --match-tau-b <schedule>]`:
/// a match between two saved models, played by the arena's own driver
/// (`TickTournamentDriver`), for measuring checkpoints outside a GUI session.
///
/// Every opening is played twice with the colors swapped (`MatchOpenings`,
/// `PairedMatchResult`). By default each network plays its first choice
/// (`firstChoice`), so the openings are the only source of variety and a
/// repeated match plays the same games up to GPU rounding. `--match-tau`
/// instead samples both sides' moves from the same temperature schedule, to
/// measure play as it is sampled (the ply the schedule sees counts from the
/// first move after the opening). The seed is fixed, so a repeated match at
/// the same temperature draws the same games and is not new evidence.
/// `--match-tau-a` and `--match-tau-b` (given together, instead of
/// `--match-tau`) sample model A and model B at their own schedules, to
/// measure what sampling costs one network against a fixed opponent.
///
/// The match reads model files and a corpus and writes one new file. A GPU
/// fault while it was played voids it: a discarded command buffer can change
/// a move without any other sign.
///
/// Exit status: 0 done; 236 usage; 237 model or corpus unusable; 238 output
/// unusable; 239 the match failed or was voided.
enum PlayMatchCLI {
    static let flag = "--play-match"
    static let againstFlag = "--match-against"
    static let corpusFlag = "--match-openings-corpus"
    static let outFlag = "--match-out"
    static let gamesFlag = "--match-games"
    static let openingPliesFlag = "--match-opening-plies"
    static let concurrencyFlag = "--match-concurrency"
    static let temperatureFlag = "--match-tau"
    static let temperatureAFlag = "--match-tau-a"
    static let temperatureBFlag = "--match-tau-b"

    /// 2: `temperature` holds each model's schedule (`a`, `b`).
    static let schema = 2
    static let defaultGames = 1000
    static let defaultOpeningPlies = 8
    /// Each concurrent game holds its boards for the ply cap (about 13 MB at
    /// 25 planes), so this bounds the match's memory beside a trainer.
    static let defaultConcurrency = 200
    /// Seeds the draws between moves whose logits are equal; fixed, so a
    /// repeated match draws the same.
    static let masterSeed: UInt64 = 0x504C_4159_4D41_5443  // "PLAYMATC"
    /// Cold enough that only moves within about a thousandth of a logit share
    /// probability: the sampler has no zero temperature, and `SamplingSchedule.argmax` still draws between
    /// moves a few hundredths apart, which only adds noise to a measurement.
    static let firstChoiceTemperature = Temperature(start: 0.0001, decayPerPly: 0, floor: 0.0001)
    static let firstChoice = firstChoiceTemperature.schedule

    /// One player's temperature schedule in a match: `start` on the first
    /// move after the opening, lowered by `decayPerPly` each ply, never below
    /// `floor`. No Dirichlet noise: a match measures play, not exploration.
    struct Temperature: Equatable {
        let start: Float
        let decayPerPly: Float
        let floor: Float

        var schedule: SamplingSchedule { SamplingSchedule(startTau: start, decayPerPly: decayPerPly, floorTau: floor) }

        /// `<start>,<decay per ply>,<floor>`: start and floor positive and
        /// finite, start at least the floor, decay finite and not negative.
        static func parse(_ raw: String, flag: String) throws -> Temperature {
            let parts = raw.split(separator: ",", omittingEmptySubsequences: false)
                .map { Float($0.trimmingCharacters(in: .whitespaces)) }
            guard parts.count == 3, let start = parts[0], let decay = parts[1], let floor = parts[2] else {
                throw InsightCLIArguments.UsageError(
                    message: "\(flag) takes <start>,<decay per ply>,<floor> as three numbers, got '\(raw)'")
            }
            guard start.isFinite, decay.isFinite, floor.isFinite, floor > 0, start >= floor, decay >= 0 else {
                throw InsightCLIArguments.UsageError(
                    message: "\(flag) needs a floor above 0, a start at least the floor and a decay of 0 or more, got '\(raw)'")
            }
            return Temperature(start: start, decayPerPly: decay, floor: floor)
        }
    }

    private enum ExitCode: Int32 {
        case usage = 236
        case inputUnusable = 237
        case outputUnusable = 238
        case matchFailed = 239
    }

    struct Options: Equatable {
        let modelA: URL
        let modelB: URL
        let corpus: String
        let out: URL
        let games: Int
        let openingPlies: Int
        let concurrency: Int
        /// Model A's schedule (`--play-match`).
        let temperature: Temperature
        /// Model B's schedule (`--match-against`).
        let againstTemperature: Temperature

        var openings: Int { games / 2 }

        static func parse(_ rawArgs: [String]) throws -> Options {
            let arguments = try InsightCLIArguments(
                rawArgs, command: flag,
                valueFlags: [flag, againstFlag, corpusFlag, outFlag, gamesFlag, openingPliesFlag, concurrencyFlag,
                             temperatureFlag, temperatureAFlag, temperatureBFlag])
            let games = try arguments.positiveInt(gamesFlag, defaultValue: defaultGames)
            guard games >= 4, games.isMultiple(of: 2) else {
                throw InsightCLIArguments.UsageError(
                    message: "\(gamesFlag) takes an even number, 4 or more (each opening is played twice), got \(games)")
            }
            let both = try arguments.values[temperatureFlag].map { try Temperature.parse($0, flag: temperatureFlag) }
            let aOnly = try arguments.values[temperatureAFlag].map { try Temperature.parse($0, flag: temperatureAFlag) }
            let bOnly = try arguments.values[temperatureBFlag].map { try Temperature.parse($0, flag: temperatureBFlag) }
            let temperatures: (a: Temperature, b: Temperature)
            switch (both, aOnly, bOnly) {
            case (nil, nil, nil):
                temperatures = (firstChoiceTemperature, firstChoiceTemperature)
            case let (both?, nil, nil):
                temperatures = (both, both)
            case let (nil, a?, b?):
                temperatures = (a, b)
            default:
                throw InsightCLIArguments.UsageError(
                    message: "give \(temperatureFlag) for both models, or \(temperatureAFlag) and \(temperatureBFlag) together, not a mix")
            }
            return Options(
                modelA: try arguments.url(flag), modelB: try arguments.url(againstFlag),
                corpus: try arguments.required(corpusFlag), out: try arguments.url(outFlag), games: games,
                openingPlies: try arguments.positiveInt(openingPliesFlag, defaultValue: defaultOpeningPlies),
                concurrency: try arguments.positiveInt(concurrencyFlag, defaultValue: defaultConcurrency),
                temperature: temperatures.a, againstTemperature: temperatures.b)
        }
    }

    private struct Failure: Error {
        let message: String
        let code: ExitCode
    }

    /// A saved model and its identity, as a match records it.
    struct Player: Sendable {
        let url: URL
        let file: ModelCheckpointFile
        let identity: AblationRunFolder.ModelIdentity

        var trainerStep: Int? { file.trainingStepReading.trainerStep }

        var jsonObject: [String: Any] {
            ["path": url.path, "model_id": identity.modelID, "file_sha256": identity.fileSHA256,
             "content_sha256": identity.contentSHA256 ?? NSNull(), "trainer_step": trainerStep ?? NSNull()]
        }
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data(("error: " + message + "\n").utf8))
        SessionLogger.shared.log("[MATCH] error: " + message)
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[MATCH] " + message + "\n").utf8))
        SessionLogger.shared.log("[MATCH] " + message)
    }

    /// Never returns when the command is on the command line.
    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }
        SessionLogger.shared.start()
        let options: Options
        do {
            options = try Options.parse(rawArgs)
        } catch {
            fail(error.localizedDescription, code: .usage)
        }
        // Checked before the match, so a mistyped path doesn't cost one.
        do {
            guard try FileSafety.existingItem(at: options.out) == nil else {
                fail("\(options.out.path) exists; a match writes a new file", code: .outputUnusable)
            }
        } catch {
            fail("\(options.out.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        // On the main thread, where the app's resolver lives.
        guard let corpusDirectory = MainActor.assumeIsolated({ DrewsChessMachineApp.resolveCorpusDirectory(options.corpus) }) else {
            fail("\(corpusFlag): no corpus at '\(options.corpus)'", code: .inputUnusable)
        }
        do {
            // Reading, hashing and replaying are long synchronous work, so
            // they run here, not in the task that plays.
            let players = try preparePlayers(options), openings = try readOpenings(options, corpusDirectory: corpusDirectory)
            try runBlocking { try await play(options, a: players.a, b: players.b, openings: openings.lines, corpusID: openings.corpusID) }
        } catch let failure as Failure {
            fail(failure.message, code: failure.code)
        } catch {
            fail(error.localizedDescription, code: .matchFailed)
        }
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    private static func preparePlayers(_ options: Options) throws -> (a: Player, b: Player) {
        let a: Player, b: Player
        do {
            a = try player(at: options.modelA)
            b = try player(at: options.modelB)
        } catch {
            throw Failure(message: error.localizedDescription, code: .inputUnusable)
        }
        // The driver encodes every position once, for whichever network is to
        // move, so both must read the same planes.
        guard a.file.architecture.inputEncoding == b.file.architecture.inputEncoding else {
            throw Failure(message: "the models read different inputs (\(a.file.architecture.inputEncoding) and "
                + "\(b.file.architecture.inputEncoding))", code: .inputUnusable)
        }
        return (a, b)
    }

    private static func readOpenings(_ options: Options, corpusDirectory: URL) throws -> (lines: MatchOpenings, corpusID: String) {
        do {
            let corpus = try GameCorpus.openReadOnly(directory: corpusDirectory)
            return (try MatchOpenings.read(corpus: corpus, plies: options.openingPlies, count: options.openings), corpus.corpusID)
        } catch {
            throw Failure(message: error.localizedDescription, code: .inputUnusable)
        }
    }

    private static func play(_ options: Options, a: Player, b: Player, openings: MatchOpenings, corpusID: String) async throws {
        say("A \(options.modelA.lastPathComponent) against B \(options.modelB.lastPathComponent): \(options.games) games, "
            + "\(options.openings) openings of \(options.openingPlies) plies from \(corpusID), sha256=\(openings.fingerprint.prefix(12)), "
            + "tau A \(describe(options.temperature)), B \(describe(options.againstTemperature))")

        let faults = GPUFaultWatch.startForRun()
        let networkA = try await network(for: a)
        let networkB = try await network(for: b)
        let records = OSAllocatedUnfairLock(initialState: [TournamentGameRecord]())
        let scheduleA = options.temperature.schedule, scheduleB = options.againstTemperature.schedule
        let started = Date()
        let stats = try await TickTournamentDriver().run(
            randomStreams: DCMRandomStreams(masterSeed: masterSeed), arenaIndex: 0,
            candidateNetwork: networkA, championNetwork: networkB,
            candidateSchedule: scheduleA, championSchedule: scheduleB, openings: openings.lines,
            games: options.games, concurrency: options.concurrency, stopsOnNonFinitePolicy: true,
            onGameRecorded: { record in records.withLock { $0.append(record) } })
        let seconds = Date().timeIntervalSince(started)
        if let fault = await faults.barrier() {
            throw Failure(message: "voided: a GPU fault while the match was played (\(fault.summary))", code: .matchFailed)
        }

        let games = records.withLock { $0 }.sorted { $0.gameIndex < $1.gameIndex }
        let result = try PairedMatchResult(records: games, openings: options.openings)
        var object = summary(result: result, stats: stats, games: games)
        object["schema"] = schema
        object["build"] = BuildInfo.buildNumber
        object["git"] = BuildInfo.gitHash
        object["git_dirty"] = BuildInfo.gitDirty
        object["a"] = a.jsonObject
        object["b"] = b.jsonObject
        object["openings"] = ["corpus_id": corpusID, "plies": openings.plies, "count": openings.lines.count,
                              "fingerprint_sha256": openings.fingerprint]
        object["temperature"] = ["a": jsonObject(scheduleA), "b": jsonObject(scheduleB)]
        object["seed"] = String(masterSeed)
        object["rng_stream_derivation"] = DCMRandomStreams.derivationVersion
        object["concurrency"] = options.concurrency
        object["seconds"] = seconds
        object["gpu_fault_monitor"] = faults.monitor.availability.label
        do {
            try CheckpointHistoryCLI.publishJSON(object, to: options.out)
        } catch {
            throw Failure(message: "\(options.out.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        say(String(format: "A scored %.1f%% (+%d =%d -%d), Elo %@ [%@, %@] over opening pairs, %.0f s", 100 * result.score,
                   stats.playerAWins, stats.draws, stats.playerBWins, ArenaEloStats.formatEloSigned(result.elo),
                   ArenaEloStats.formatEloSigned(result.eloLow), ArenaEloStats.formatEloSigned(result.eloHigh), seconds))
    }

    static func describe(_ temperature: Temperature) -> String {
        "\(temperature.start) - \(temperature.decayPerPly)/ply, floor \(temperature.floor)"
    }

    static func jsonObject(_ schedule: SamplingSchedule) -> [String: Any] {
        ["start": schedule.startTau, "decay_per_ply": schedule.decayPerPly, "floor": schedule.floorTau]
    }

    static func player(at url: URL) throws -> Player {
        let (file, identity) = try AblationRunFolder.loadModel(at: url)
        return Player(url: url, file: file, identity: identity)
    }

    static func network(for player: Player) async throws -> ChessMPSNetwork {
        let network = try ChessMPSNetwork(.overwrittenByLoad, arch: player.file.architecture)
        let baseCount = network.network.trainableVariables.count + network.network.bnRunningStatsVariables.count
        try await network.network.loadWeights(Array(player.file.weights.prefix(baseCount)))
        return network
    }

    static func summary(result: PairedMatchResult, stats: TournamentStats, games: [TournamentGameRecord]) -> [String: Any] {
        [
            "games": stats.gamesPlayed, "wins": stats.playerAWins, "draws": stats.draws, "losses": stats.playerBWins,
            "score": result.score, "score_standard_error": result.standardError,
            "elo": result.elo ?? NSNull(), "elo_low": result.eloLow ?? NSNull(), "elo_high": result.eloHigh ?? NSNull(),
            "as_white": ["wins": stats.playerAWinsAsWhite, "draws": stats.playerADrawsAsWhite, "losses": stats.playerALossesAsWhite],
            "as_black": ["wins": stats.playerAWinsAsBlack, "draws": stats.playerADrawsAsBlack, "losses": stats.playerALossesAsBlack],
            "mean_plies": Double(games.reduce(0) { $0 + $1.moveHistory.count }) / Double(max(1, games.count)),
            "pair_scores": result.pairScores,
            "game_records": games.map { game in
                ["game": game.gameIndex, "opening": game.gameIndex / 2, "a_is_white": game.aIsWhite,
                 "a_score": PairedMatchResult.scoreForA(game), "ended_by": endedBy(game.result),
                 "moves": game.moveHistory.map(\.uci).joined(separator: " ")] as [String: Any]
            },
        ]
    }

    static func endedBy(_ result: GameResult) -> String {
        switch result {
        case .checkmate: return "checkmate"
        case .stalemate: return "stalemate_or_ply_cap"
        case .drawByFiftyMoveRule: return "fifty_move_rule"
        case .drawByInsufficientMaterial: return "insufficient_material"
        case .drawByThreefoldRepetition: return "threefold_repetition"
        }
    }
}
