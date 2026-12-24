import XCTest
@testable import DrewsChessMachine

/// Protects: `--play-engines` — its engine specs and labels, and
/// `EngineMatchDriver`'s contract that every opening is played exactly once
/// with each colour against every opponent, that a failed engine's game is
/// replayed rather than lost, and that a misbehaving engine fails the match.
/// Fails if: labels collide or drop the go limit, comments or blank lines are
/// read as engines, an empty or malformed specs file is accepted, a game is
/// played twice or not at all, colours stop alternating by game index, a game
/// skips its opening, an engine failure loses its game (pairs incomplete), or
/// failures past the cap are tolerated.
final class EngineMatchTests: XCTestCase {

    // MARK: - Specs and options

    func testSpecsAreLabelledByExecutableAndGoLimitAndRepeatsAreSuffixed() throws {
        let text = """
        # ladder
        cmd=/usr/local/bin/stockfish;n=2;go=nodes 300;Threads=1;Hash=16

        cmd=/usr/local/bin/stockfish;go=nodes 300;Threads=2
        cmd=/opt/homebrew/bin/lc0;go=nodes 1
        """
        let opponents = try PlayEnginesCLI.readOpponents(specsText: text)
        XCTAssertEqual(opponents.map(\.label), ["stockfish nodes 300", "stockfish nodes 300 #2", "lc0 nodes 1"])
        XCTAssertEqual(opponents.map(\.spec.count), [2, 1, 1])
        XCTAssertEqual(opponents[0].spec.options, [UCIArbiter.Option(name: "Threads", value: "1"),
                                                   UCIArbiter.Option(name: "Hash", value: "16")])
    }

    func testSpecsFilesWithWindowsLineEndingsAreReadLineByLine() throws {
        let opponents = try PlayEnginesCLI.readOpponents(
            specsText: "# ladder\r\ncmd=/x/stockfish;go=nodes 100\r\ncmd=/x/lc0;go=nodes 1\r\n")
        XCTAssertEqual(opponents.map(\.label), ["stockfish nodes 100", "lc0 nodes 1"])
    }

    func testSpecDefaultsAreOneInstanceAtDepthOne() throws {
        let spec = try TrainVsUciOpponentSpec.parse("cmd=/x/sloppy", flag: "--engines-file")
        XCTAssertEqual(spec.count, 1)
        XCTAssertEqual(spec.goLimit, "depth 1")
        XCTAssertEqual(spec.kind, "sloppy")
        XCTAssertTrue(spec.options.isEmpty)
    }

    func testUnusableSpecsAreRefused() {
        let cases: [(name: String, text: String)] = [
            ("no engine at all", "# only a comment\n\n"),
            ("missing cmd", "go=nodes 1"),
            ("field without =", "cmd=/x/stockfish;nodes"),
            ("zero instances", "cmd=/x/stockfish;n=0"),
            ("non-numeric instances", "cmd=/x/stockfish;n=two"),
        ]
        for testCase in cases {
            XCTAssertThrowsError(try PlayEnginesCLI.readOpponents(specsText: testCase.text), testCase.name) { error in
                XCTAssertTrue(error is TrainVsUciOpponentSpec.ParseError, testCase.name)
            }
        }
    }

    func testOptionsDefaultToFirstChoiceAndRefuseOddGameCounts() throws {
        let required = ["--play-engines", "/tmp/m.safetensors", "--engines-file", "/tmp/specs.txt",
                        "--engines-openings-corpus", "c", "--engines-out", "/tmp/out.json"]
        let options = try PlayEnginesCLI.Options.parse(required)
        XCTAssertEqual(options.temperature, PlayMatchCLI.firstChoiceTemperature)
        XCTAssertEqual(options.games, PlayEnginesCLI.defaultGames)
        let sampled = try PlayEnginesCLI.Options.parse(required + ["--engines-tau", "0.5,0,0.5", "--engines-games", "6"])
        XCTAssertEqual(sampled.temperature, PlayMatchCLI.Temperature(start: 0.5, decayPerPly: 0, floor: 0.5))
        XCTAssertEqual(sampled.openings, 3)
        for games in ["5", "2"] {
            XCTAssertThrowsError(try PlayEnginesCLI.Options.parse(required + ["--engines-games", games]), games)
        }
        XCTAssertThrowsError(try PlayEnginesCLI.Options.parse(required + ["--engines-bogus", "1"]))
    }

    // MARK: - Driver

    private static let network: ChessMPSNetwork = {
        do {
            return try ChessMPSNetwork(.randomWeights(initSeed: 7))
        } catch {
            fatalError("EngineMatchTests: network build failed: \(error)")
        }
    }()

    private static let stockfishCandidates = ["/Users/andrew/bin/stockfish", "/opt/homebrew/bin/stockfish",
                                              "/usr/local/bin/stockfish"]

    private func stockfish() throws -> URL {
        guard let path = Self.stockfishCandidates.first(where: { FileManager.default.isExecutableFile(atPath: $0) }) else {
            throw XCTSkip("no Stockfish executable at \(Self.stockfishCandidates)")
        }
        return URL(fileURLWithPath: path)
    }

    private func openings(_ lines: [String]) throws -> [[ChessMove]] {
        try lines.map { line in
            let engine = ChessGameEngine()
            var moves: [ChessMove] = []
            for token in line.split(separator: " ") {
                let move = try XCTUnwrap(ChessMove.parseUCI(String(token), legal: engine.currentLegalMoves), String(token))
                try engine.applyMoveAndAdvance(move)
                moves.append(move)
            }
            return moves
        }
    }

    private func arbiter(_ command: URL, label: String, arguments: [String] = []) -> UCIArbiter {
        UCIArbiter(configuration: UCIArbiter.Configuration(
            command: command, arguments: arguments, options: [UCIArbiter.Option(name: "Threads", value: "1")],
            goLimit: "depth 1", label: label, moveTimeout: .seconds(10)))
    }

    private func play(_ opponents: [EngineMatchDriver.Opponent], openings: [[ChessMove]], games: Int) async throws
        -> (outcome: EngineMatchDriver.Outcome, records: [EngineMatchDriver.GameRecord]) {
        let box = SyncBox<[EngineMatchDriver.GameRecord]>([])
        let outcome = try await EngineMatchDriver(
            network: Self.network, schedule: PlayMatchCLI.firstChoice, openings: openings, gamesPerOpponent: games,
            opponents: opponents, randomStreams: DCMRandomStreams(masterSeed: 1)
        ).run { record in box.modify { $0.append(record) } }
        return (outcome, box.value)
    }

    private func assertEveryGamePlayedOnceFromItsOpening(_ records: [EngineMatchDriver.GameRecord], opponents: Int,
                                                         games: Int, openings: [[ChessMove]],
                                                         file: StaticString = #filePath, line: UInt = #line) throws {
        for o in 0..<opponents {
            let mine = records.filter { $0.opponentIndex == o }.map(\.record)
            XCTAssertEqual(mine.map(\.gameIndex).sorted(), Array(0..<games), "opponent \(o)", file: file, line: line)
            for game in mine {
                XCTAssertEqual(game.aIsWhite, game.gameIndex.isMultiple(of: 2), file: file, line: line)
                let opening = openings[game.gameIndex / 2]
                XCTAssertEqual(Array(game.moveHistory.prefix(opening.count)).map(\.uci), opening.map(\.uci),
                               file: file, line: line)
                XCTAssertGreaterThan(game.moveHistory.count, opening.count, file: file, line: line)
            }
            XCTAssertNoThrow(try PairedMatchResult(records: mine, openings: games / 2), file: file, line: line)
        }
    }

    func testEveryOpeningIsPlayedOnceWithEachColourAgainstEveryOpponent() async throws {
        let engine = try stockfish()
        let lines = try openings(["e2e4 e7e5", "d2d4 d7d5"])
        let opponents = [
            EngineMatchDriver.Opponent(label: "two", instances: [arbiter(engine, label: "two#1"), arbiter(engine, label: "two#2")]),
            EngineMatchDriver.Opponent(label: "one", instances: [arbiter(engine, label: "one#1")]),
        ]
        let (outcome, records) = try await play(opponents, openings: lines, games: 4)
        XCTAssertEqual(records.count, 8)
        XCTAssertTrue(outcome.engineFailures.isEmpty)
        XCTAssertEqual(outcome.identities.count, 2)
        try assertEveryGamePlayedOnceFromItsOpening(records, opponents: 2, games: 4, openings: lines)
    }

    /// The first launch answers the handshake, then dies on its first `go`;
    /// every later launch is Stockfish.
    private func writeOnceDyingEngine(stockfish: URL) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("engine-match-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: directory) }
        let marker = directory.appendingPathComponent("died")
        let script = """
        #!/usr/bin/perl
        $| = 1;
        if (-e "\(marker.path)") { exec("\(stockfish.path)") or die "exec failed"; }
        while (my $line = <STDIN>) {
            chomp $line;
            if    ($line eq "uci")      { print "id name Fake\\nuciok\\n"; }
            elsif ($line =~ /^isready/) { print "readyok\\n"; }
            elsif ($line =~ /^go/)      { open(my $fh, '>', "\(marker.path)"); close($fh); exit 1; }
            elsif ($line =~ /^quit/)    { exit 0; }
        }
        """
        let url = directory.appendingPathComponent("once-dying.pl")
        try script.write(to: url, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        return url
    }

    func testAFailedEnginesGameIsReplayedSoPairsStayComplete() async throws {
        let engine = try writeOnceDyingEngine(stockfish: try stockfish())
        // Game 0 (the network White) asks the engine at once, so its first launch dies in game 0.
        let lines = try openings(["e2e4", "d2d4"])
        let opponents = [EngineMatchDriver.Opponent(label: "flaky", instances: [arbiter(engine, label: "flaky#1")])]
        let (outcome, records) = try await play(opponents, openings: lines, games: 4)
        XCTAssertEqual(outcome.engineFailures.count, 1)
        XCTAssertEqual(records.count, 4)
        try assertEveryGamePlayedOnceFromItsOpening(records, opponents: 1, games: 4, openings: lines)
    }

    func testAnEngineThatKeepsPlayingIllegalMovesFailsTheMatch() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("engine-match-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("illegal.pl")
        try """
        #!/usr/bin/perl
        $| = 1;
        while (my $line = <STDIN>) {
            chomp $line;
            if    ($line eq "uci")      { print "id name Fake\\nuciok\\n"; }
            elsif ($line =~ /^isready/) { print "readyok\\n"; }
            elsif ($line =~ /^go/)      { print "bestmove a1a8\\n"; }
            elsif ($line =~ /^quit/)    { exit 0; }
        }
        """.write(to: url, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        // After 1. e4 the engine is Black and to move: a1a8 is never legal for it.
        let lines = try openings(["e2e4", "d2d4"])
        let opponents = [EngineMatchDriver.Opponent(label: "illegal", instances: [arbiter(url, label: "illegal#1")])]
        do {
            _ = try await play(opponents, openings: lines, games: 4)
            XCTFail("the match should fail")
        } catch let error as EngineMatchDriver.DriverError {
            guard case .tooManyEngineFailures(let failures) = error else { return XCTFail("\(error)") }
            XCTAssertEqual(failures.count, EngineMatchDriver.maximumEngineFailures + 1)
            XCTAssertTrue(failures.allSatisfy { $0.contains("a1a8") }, "\(failures)")
        }
    }
}
