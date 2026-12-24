import Foundation
import os

/// `--play-engines <model> --engines-file <specs> --engines-openings-corpus <id or folder> --engines-out <new file.json>
/// [--engines-games 200] [--engines-opening-plies 8] [--engines-tau <start>,<decay per ply>,<floor>]`:
/// one saved model plays a fixed number of games against each of a list of
/// external UCI engines (`EngineMatchDriver`), to rate checkpoints against
/// opponents that never change (plan: documentation/plans-active/ENGINE_LADDER_PLAN.md).
///
/// The specs file holds one engine per line in `--train-vs-uci`'s spec
/// format (`cmd=/opt/homebrew/bin/stockfish;n=2;go=nodes 300;Threads=1`);
/// blank lines and lines starting with `#` are skipped. Openings, pairing and
/// temperature are as `--play-match`: held-out openings, each played once
/// with each colour, the network's first choice unless `--engines-tau`
/// samples, a fixed seed.
///
/// A GPU fault while the match was played voids it, as `--play-match`.
///
/// Exit status: 0 done; 236 usage; 237 model, corpus or specs unusable; 238
/// output unusable; 239 the match failed or was voided.
enum PlayEnginesCLI {
    static let flag = "--play-engines"
    static let specsFlag = "--engines-file"
    static let corpusFlag = "--engines-openings-corpus"
    static let outFlag = "--engines-out"
    static let gamesFlag = "--engines-games"
    static let openingPliesFlag = "--engines-opening-plies"
    static let temperatureFlag = "--engines-tau"

    static let schema = 1
    static let defaultGames = 200
    /// Seeds the network's draws; fixed, so a repeated match draws the same.
    static let masterSeed: UInt64 = 0x454E_4749_4E45_5321  // "ENGINES!"

    private enum ExitCode: Int32 {
        case usage = 236
        case inputUnusable = 237
        case outputUnusable = 238
        case matchFailed = 239
    }

    struct Options: Equatable {
        let model: URL
        let specsFile: URL
        let corpus: String
        let out: URL
        /// Per opponent.
        let games: Int
        let openingPlies: Int
        let temperature: PlayMatchCLI.Temperature

        var openings: Int { games / 2 }

        static func parse(_ rawArgs: [String]) throws -> Options {
            let arguments = try InsightCLIArguments(
                rawArgs, command: flag,
                valueFlags: [flag, specsFlag, corpusFlag, outFlag, gamesFlag, openingPliesFlag, temperatureFlag])
            let games = try arguments.positiveInt(gamesFlag, defaultValue: defaultGames)
            guard games >= 4, games.isMultiple(of: 2) else {
                throw InsightCLIArguments.UsageError(
                    message: "\(gamesFlag) takes an even number, 4 or more (each opening is played twice), got \(games)")
            }
            return Options(
                model: try arguments.url(flag), specsFile: try arguments.url(specsFlag),
                corpus: try arguments.required(corpusFlag), out: try arguments.url(outFlag), games: games,
                openingPlies: try arguments.positiveInt(openingPliesFlag, defaultValue: PlayMatchCLI.defaultOpeningPlies),
                temperature: try arguments.values[temperatureFlag].map { try PlayMatchCLI.Temperature.parse($0, flag: temperatureFlag) }
                    ?? PlayMatchCLI.firstChoiceTemperature)
        }
    }

    /// One opponent of the match: its spec and the label its results carry.
    struct Opponent {
        let label: String
        let spec: TrainVsUciOpponentSpec
    }

    /// The specs file's engines, each labelled `<executable> <go limit>`
    /// (`stockfish nodes 300`), a repeat label suffixed ` #2`, ` #3`, ….
    static func readOpponents(specsText: String) throws -> [Opponent] {
        var opponents: [Opponent] = []
        var used = Set<String>()
        for rawLine in specsText.components(separatedBy: .newlines) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            if line.isEmpty || line.hasPrefix("#") { continue }
            let spec = try TrainVsUciOpponentSpec.parse(line, flag: specsFlag)
            let base = "\(spec.kind) \(spec.goLimit)"
            var label = base
            var n = 2
            while used.contains(label) { label = "\(base) #\(n)"; n += 1 }
            used.insert(label)
            opponents.append(Opponent(label: label, spec: spec))
        }
        guard !opponents.isEmpty else {
            throw TrainVsUciOpponentSpec.ParseError(message: "\(specsFlag) names no engine")
        }
        return opponents
    }

    private struct Failure: Error {
        let message: String
        let code: ExitCode
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data(("error: " + message + "\n").utf8))
        SessionLogger.shared.log("[ENGINES] error: " + message)
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[ENGINES] " + message + "\n").utf8))
        SessionLogger.shared.log("[ENGINES] " + message)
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
        do {
            guard try FileSafety.existingItem(at: options.out) == nil else {
                fail("\(options.out.path) exists; a match writes a new file", code: .outputUnusable)
            }
        } catch {
            fail("\(options.out.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        guard let corpusDirectory = MainActor.assumeIsolated({ DrewsChessMachineApp.resolveCorpusDirectory(options.corpus) }) else {
            fail("\(corpusFlag): no corpus at '\(options.corpus)'", code: .inputUnusable)
        }
        do {
            let opponents: [Opponent]
            do {
                opponents = try readOpponents(specsText: try String(contentsOf: options.specsFile, encoding: .utf8))
            } catch {
                throw Failure(message: "\(options.specsFile.path): \(error.localizedDescription)", code: .inputUnusable)
            }
            let player: PlayMatchCLI.Player, openings: MatchOpenings, corpusID: String
            do {
                player = try PlayMatchCLI.player(at: options.model)
                let corpus = try GameCorpus.openReadOnly(directory: corpusDirectory)
                openings = try MatchOpenings.read(corpus: corpus, plies: options.openingPlies, count: options.openings)
                corpusID = corpus.corpusID
            } catch {
                throw Failure(message: error.localizedDescription, code: .inputUnusable)
            }
            try runBlocking {
                try await play(options, player: player, opponents: opponents, openings: openings, corpusID: corpusID)
            }
        } catch let failure as Failure {
            fail(failure.message, code: failure.code)
        } catch {
            fail(error.localizedDescription, code: .matchFailed)
        }
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    private static func play(_ options: Options, player: PlayMatchCLI.Player, opponents: [Opponent],
                             openings: MatchOpenings, corpusID: String) async throws {
        say("\(options.model.lastPathComponent) against \(opponents.map(\.label).joined(separator: ", ")): "
            + "\(options.games) games each, \(options.openings) openings of \(options.openingPlies) plies from \(corpusID), "
            + "sha256=\(openings.fingerprint.prefix(12)), tau \(PlayMatchCLI.describe(options.temperature))")
        let faults = GPUFaultWatch.startForRun()
        let network = try await PlayMatchCLI.network(for: player)
        let driverOpponents = opponents.map { opponent in
            EngineMatchDriver.Opponent(label: opponent.label, instances: (1...opponent.spec.count).map { k in
                UCIArbiter(configuration: UCIArbiter.Configuration(
                    command: URL(fileURLWithPath: (opponent.spec.command as NSString).expandingTildeInPath),
                    options: opponent.spec.options, goLimit: opponent.spec.goLimit, label: "\(opponent.label) #\(k)"))
            })
        }
        let records = OSAllocatedUnfairLock(initialState: [EngineMatchDriver.GameRecord]())
        let schedule = options.temperature.schedule
        let started = Date()
        let outcome = try await EngineMatchDriver(
            network: network, schedule: schedule, openings: openings.lines, gamesPerOpponent: options.games,
            opponents: driverOpponents, randomStreams: DCMRandomStreams(masterSeed: masterSeed)
        ).run { record in
            records.withLock { $0.append(record) }
        }
        let seconds = Date().timeIntervalSince(started)
        if let fault = await faults.barrier() {
            throw Failure(message: "voided: a GPU fault while the match was played (\(fault.summary))", code: .matchFailed)
        }

        let all = records.withLock { $0 }
        var opponentObjects: [[String: Any]] = []
        for (o, opponent) in opponents.enumerated() {
            let games = all.filter { $0.opponentIndex == o }.map(\.record).sorted { $0.gameIndex < $1.gameIndex }
            let result = try PairedMatchResult(records: games, openings: options.openings)
            var object = summary(result: result, games: games)
            object["label"] = opponent.label
            object["command"] = opponent.spec.command
            object["go"] = opponent.spec.goLimit
            object["options"] = opponent.spec.options.map { ["name": $0.name, "value": $0.value] }
            object["instances"] = opponent.spec.count
            object["engine_id_name"] = outcome.identities[o].idName ?? NSNull()
            object["engine_id_author"] = outcome.identities[o].idAuthor ?? NSNull()
            opponentObjects.append(object)
            let total = Tally(games: games).total
            say(String(format: "vs %@: %.1f%% (+%d =%d -%d), Elo %@ [%@, %@]", opponent.label, 100 * result.score,
                       total.wins, total.draws, total.losses,
                       ArenaEloStats.formatEloSigned(result.elo), ArenaEloStats.formatEloSigned(result.eloLow),
                       ArenaEloStats.formatEloSigned(result.eloHigh)))
        }
        let object: [String: Any] = [
            "schema": schema, "build": BuildInfo.buildNumber, "git": BuildInfo.gitHash, "git_dirty": BuildInfo.gitDirty,
            "model": player.jsonObject,
            "openings": ["corpus_id": corpusID, "plies": openings.plies, "count": openings.lines.count,
                         "fingerprint_sha256": openings.fingerprint],
            "temperature": PlayMatchCLI.jsonObject(schedule), "seed": String(masterSeed),
            "rng_stream_derivation": DCMRandomStreams.derivationVersion, "games_per_opponent": options.games,
            "engine_failures": outcome.engineFailures, "seconds": seconds,
            "gpu_fault_monitor": faults.monitor.availability.label, "opponents": opponentObjects,
        ]
        do {
            try CheckpointHistoryCLI.publishJSON(object, to: options.out)
        } catch {
            throw Failure(message: "\(options.out.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        say(String(format: "done in %.0f s", seconds))
    }

    /// The network's wins, draws and losses, overall and by colour.
    struct Tally: Equatable {
        struct Counts: Equatable {
            var wins = 0, draws = 0, losses = 0
        }
        var asWhite = Counts(), asBlack = Counts()
        var total: Counts {
            Counts(wins: asWhite.wins + asBlack.wins, draws: asWhite.draws + asBlack.draws,
                   losses: asWhite.losses + asBlack.losses)
        }

        init(games: [TournamentGameRecord]) {
            for game in games {
                let score = PairedMatchResult.scoreForA(game)
                if game.aIsWhite {
                    Self.add(score, to: &asWhite)
                } else {
                    Self.add(score, to: &asBlack)
                }
            }
        }

        private static func add(_ score: Double, to counts: inout Counts) {
            if score == 1 { counts.wins += 1 } else if score == 0 { counts.losses += 1 } else { counts.draws += 1 }
        }
    }

    /// One opponent's results; player A is the network.
    static func summary(result: PairedMatchResult, games: [TournamentGameRecord]) -> [String: Any] {
        let tally = Tally(games: games), total = tally.total
        let asWhite = tally.asWhite, asBlack = tally.asBlack
        return [
            "games": games.count, "wins": total.wins, "draws": total.draws, "losses": total.losses,
            "score": result.score, "score_standard_error": result.standardError,
            "elo": result.elo ?? NSNull(), "elo_low": result.eloLow ?? NSNull(), "elo_high": result.eloHigh ?? NSNull(),
            "as_white": ["wins": asWhite.wins, "draws": asWhite.draws, "losses": asWhite.losses],
            "as_black": ["wins": asBlack.wins, "draws": asBlack.draws, "losses": asBlack.losses],
            "mean_plies": Double(games.reduce(0) { $0 + $1.moveHistory.count }) / Double(max(1, games.count)),
            "pair_scores": result.pairScores,
            "game_records": games.map { game in
                ["game": game.gameIndex, "opening": game.gameIndex / 2, "a_is_white": game.aIsWhite,
                 "a_score": PairedMatchResult.scoreForA(game), "ended_by": PlayMatchCLI.endedBy(game.result),
                 "moves": game.moveHistory.map(\.uci).joined(separator: " ")] as [String: Any]
            },
        ]
    }
}
