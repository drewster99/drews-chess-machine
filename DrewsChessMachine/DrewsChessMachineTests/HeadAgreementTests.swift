import XCTest
@testable import DrewsChessMachine

/// A7, the two heads (plan validation V-A7): a child's value is the network's
/// own value turned to the mover (win ↔ loss), terminal children are scored by
/// the rule and counted apart, the move types follow the 1-ply count, and the
/// reliability bins and Brier score add up.
final class HeadAgreementTests: XCTestCase {
    private typealias Fixtures = AblationInterventionFixtures

    /// Protects: a non-terminal child's W/D/L, read by the network from the
    /// opponent's side, becomes the mover's by swapping win and loss.
    /// Fails if: the child's value is used as is (a sign error) or draw moves.
    func testAChildsValueIsTheNetworksValueTurnedToTheMover() throws {
        let turned = HeadAgreement.moverView(WDLProbabilities(win: 0.6, draw: 0.3, loss: 0.1))
        XCTAssertEqual(turned, WDLProbabilities(win: 0.1, draw: 0.3, loss: 0.6))
        XCTAssertEqual(HeadAgreement.scalar(turned), -0.5, accuracy: 1e-12)
        // Through the command's child pass on a fixture network.
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        let weights = try runBlocking { try await Fixtures.seededWeights(arch) }.weights
        let network = try SaliencyCLI.productionNetwork(architecture: arch, weights: weights)
        let child = try FENParser.parse("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
        let own = try SaliencyCLI.rawPass(network, boards: BoardEncoder.encode(child, encoding: arch.inputEncoding), count: 1)
        XCTAssertNotEqual(own.wdl[0], own.wdl[2], "the fixture's W/D/L must be asymmetric to catch a sign error")
        let parent = try FENParser.parse("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 2 3")
        let values = try HeadAgreementCLI.childValues(network, children: [.init(state: child, parent: parent, terminal: nil)],
                                                      encoding: arch.inputEncoding, chunk: 8)
        XCTAssertEqual(values[0].win, Double(own.wdl[2]), accuracy: 1e-6)
        XCTAssertEqual(values[0].draw, Double(own.wdl[1]), accuracy: 1e-6)
        XCTAssertEqual(values[0].loss, Double(own.wdl[0]), accuracy: 1e-6)
    }

    /// Protects: a mating or stalemating child is scored by the rule (never
    /// sent to the network) and its pair lands in its own table cell.
    /// Fails if: terminal children are valued by the network, a stalemate is
    /// scored as a win, or terminal pairs mix with network-valued ones.
    func testTerminalChildrenAreScoredByTheRuleAndCountedApart() throws {
        // A back-rank mate: Re8 with Black's king boxed in by its own pawns.
        let mate = try FENParser.parse("6k1/5ppp/8/8/8/8/8/K3R3 w - - 0 1")
        let re8 = try XCTUnwrap(MoveGenerator.legalMoves(for: mate).first { $0.uci == "e1e8" })
        let mated = MoveGenerator.applyMove(re8, to: mate)
        XCTAssertEqual(HeadAgreement.terminal(mated), .checkmate)
        // Black's king on a8 with every square covered by the queen on b6 and the king on c6.
        let stalemate = try FENParser.parse("k7/8/1QK5/8/8/8/8/8 b - - 0 1")
        XCTAssertEqual(HeadAgreement.terminal(stalemate), .stalemate)
        XCTAssertNil(HeadAgreement.terminal(mate))
        XCTAssertEqual(HeadAgreement.ruleValue(.checkmate), WDLProbabilities(win: 1, draw: 0, loss: 0))
        XCTAssertEqual(HeadAgreement.ruleValue(.stalemate), WDLProbabilities(win: 0, draw: 1, loss: 0))
        XCTAssertEqual(HeadAgreement.terminalKey(right: .checkmate, played: nil), "right_terminal")
        XCTAssertEqual(HeadAgreement.terminalKey(right: nil, played: .stalemate), "played_terminal")
        XCTAssertEqual(HeadAgreement.terminalKey(right: nil, played: nil), "both_network")
        // The child pass keeps the rule's value for a terminal child.
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        let weights = try runBlocking { try await Fixtures.seededWeights(arch) }.weights
        let network = try SaliencyCLI.productionNetwork(architecture: arch, weights: weights)
        let values = try HeadAgreementCLI.childValues(
            network, children: [.init(state: mated, parent: mate, terminal: .checkmate),
                                .init(state: stalemate, parent: stalemate, terminal: .stalemate),
                                .init(state: mate, parent: mate, terminal: nil)],
            encoding: arch.inputEncoding, chunk: 8)
        XCTAssertEqual(values[0], HeadAgreement.ruleValue(.checkmate))
        XCTAssertEqual(values[1], HeadAgreement.ruleValue(.stalemate))
        XCTAssertNotEqual(values[2], HeadAgreement.ruleValue(.checkmate))
    }

    /// Protects: the tables keep terminal pairs apart: `by_terminal` and the
    /// network-only move-type table count exactly the pairs they name, and
    /// rates appear only from the minimum count (ST4).
    /// Fails if: a pair lands in the wrong terminal row, terminal pairs enter
    /// the network-only table, or a small cell publishes a rate.
    func testTheTablesKeepTerminalPairsApart() {
        let win = WDLProbabilities(win: 0.7, draw: 0.2, loss: 0.1)
        let loss = WDLProbabilities(win: 0.1, draw: 0.2, loss: 0.7)
        func fact(_ right: HeadAgreement.Terminal?, _ played: HeadAgreement.Terminal?, _ type: HeadAgreement.MoveType,
                  _ rightValue: WDLProbabilities, _ playedValue: WDLProbabilities) -> HeadAgreement.PairFacts {
            HeadAgreement.PairFacts(right: right, played: played, rightType: type, playedType: .quiet, category: "c",
                                    themes: ["fork", "fork"], rightValue: rightValue, playedValue: playedValue, parent: win)
        }
        var facts: [HeadAgreement.PairFacts] = []
        facts += Array(repeating: fact(nil, nil, .sacrifice, win, loss), count: 20)
        facts += Array(repeating: fact(nil, nil, .quiet, loss, win), count: 15)
        facts += Array(repeating: fact(.checkmate, nil, .check, HeadAgreement.ruleValue(.checkmate), loss), count: 4)
        facts += Array(repeating: fact(nil, .stalemate, .capture, win, HeadAgreement.ruleValue(.stalemate)), count: 2)
        facts.append(fact(.checkmate, .stalemate, .check, HeadAgreement.ruleValue(.checkmate), HeadAgreement.ruleValue(.stalemate)))
        let tables = HeadAgreement.tables(facts)
        XCTAssertEqual(tables["overall"]?["all"]?.pairs, 42)
        XCTAssertEqual(tables["by_terminal"]?["both_network"]?.pairs, 35)
        XCTAssertEqual(tables["by_terminal"]?["right_terminal"]?.pairs, 4)
        XCTAssertEqual(tables["by_terminal"]?["played_terminal"]?.pairs, 2)
        XCTAssertEqual(tables["by_terminal"]?["both_terminal"]?.pairs, 1)
        XCTAssertEqual(tables["both_network_by_right_move_type"]?.values.reduce(0) { $0 + $1.pairs }, 35)
        XCTAssertNil(tables["both_network_by_right_move_type"]?["check"])
        XCTAssertEqual(tables["by_theme"]?["fork"]?.pairs, 42, "a repeated tag counts once")
        let network = tables["by_terminal"]?["both_network"]
        XCTAssertEqual(network?.preferences[.right], 20)
        XCTAssertEqual(network?.preferences[.played], 15)
        let shown = network?.jsonObject ?? [:]
        XCTAssertEqual(shown["share_value_prefers_right"] as? Double ?? -1, 20.0 / 35, accuracy: 1e-12)
        let small = tables["by_terminal"]?["right_terminal"]?.jsonObject ?? [:]
        XCTAssertEqual(small["value_prefers_right"] as? Int, 4)
        XCTAssertNil(small["share_value_prefers_right"], "a cell under the minimum shows counts only")
    }

    /// Protects: the move types, first that applies — sacrifice on the 1-ply
    /// count, capture, check, quiet.
    /// Fails if: a defended capture of a lesser piece counts as a plain
    /// capture, or a free capture as a sacrifice.
    func testMoveTypes() throws {
        // White Qd1 takes a pawn on d5 defended by the pawn on e6: a sacrifice.
        let defended = try FENParser.parse("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1")
        let qxd5 = try XCTUnwrap(MoveGenerator.legalMoves(for: defended).first { $0.uci == "d1d5" })
        XCTAssertEqual(try HeadAgreement.moveType(qxd5, in: defended), .sacrifice)
        // The same capture with nothing defending: a capture.
        let free = try FENParser.parse("4k3/8/8/3p4/8/8/8/3QK3 w - - 0 1")
        let freeCapture = try XCTUnwrap(MoveGenerator.legalMoves(for: free).first { $0.uci == "d1d5" })
        XCTAssertEqual(try HeadAgreement.moveType(freeCapture, in: free), .capture)
        // A safe check and a quiet move.
        let check = try XCTUnwrap(MoveGenerator.legalMoves(for: free).first { $0.uci == "d1a4" })
        XCTAssertEqual(try HeadAgreement.moveType(check, in: free), .check)
        let quiet = try XCTUnwrap(MoveGenerator.legalMoves(for: free).first { $0.uci == "e1f2" })
        XCTAssertEqual(try HeadAgreement.moveType(quiet, in: free), .quiet)
        // A quiet promotion in reply takes nothing: the 1-ply count is of captures.
        let promotion = try FENParser.parse("4k3/8/8/8/8/8/1p6/4K2R w - - 0 1")
        let rookLift = try XCTUnwrap(MoveGenerator.legalMoves(for: promotion).first { $0.uci == "h1h4" })
        XCTAssertEqual(try HeadAgreement.moveType(rookLift, in: promotion), .quiet)
        // En passant gains a pawn.
        let passant = try FENParser.parse("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        let exd6 = try XCTUnwrap(MoveGenerator.legalMoves(for: passant).first { $0.uci == "e5d6" })
        XCTAssertEqual(HeadAgreement.materialGain(of: exd6, in: passant), 1)
    }

    /// Protects: reliability bins hold every position once per class, the
    /// Brier score equals a per-position recomputation, and merging chunks
    /// equals one pass.
    /// Fails if: a forecast of exactly 1 is dropped, a bin is counted twice,
    /// or the Brier score is not the mean of Σ_c (p_c − y_c)² (sums compared
    /// to rounding: merging adds in another order).
    func testReliabilityBinTotalsAndTheBrierScore() throws {
        var generator = DCMRandomStreams(masterSeed: 5).generator(.probe(name: "head-agreement-tests", trainerStep: 0))
        var reliability = ValueReliability()
        var first = ValueReliability()
        var second = ValueReliability()
        var brier = 0.0
        var logScore = 0.0
        let n = 1_000
        for k in 0..<n {
            var raw = (0..<3).map { _ in Double.random(in: 0.01...1, using: &generator) }
            if k == 0 { raw = [1, 0, 0] }
            let sum = raw.reduce(0, +)
            let p = WDLProbabilities(win: raw[0] / sum, draw: raw[1] / sum, loss: raw[2] / sum)
            let result = WDLClass.allCases[k % 3]
            let score = CorpusEvaluationMetrics.valueScore(probabilities: p, result: result)
            reliability.add(p, result: result, score: score)
            if k < n / 2 { first.add(p, result: result, score: score) } else { second.add(p, result: result, score: score) }
            let y = WDLClass.allCases.map { $0 == result ? 1.0 : 0.0 }
            brier += pow(p.win - y[0], 2) + pow(p.draw - y[1], 2) + pow(p.loss - y[2], 2)
            logScore += -log(p.probability(of: result))
        }
        XCTAssertEqual(reliability.positions, n)
        for c in WDLClass.allCases {
            XCTAssertEqual(reliability.bins[c]?.total, n, "class \(c)")
            XCTAssertEqual(reliability.bins[c]?.occurred.reduce(0, +), n / 3 + (c.rawValue < n % 3 ? 1 : 0))
        }
        XCTAssertGreaterThanOrEqual(reliability.bins[.win]?.counts.last ?? 0, 1, "a forecast of 1 lands in the last bin")
        XCTAssertEqual(reliability.brier ?? .nan, brier / Double(n), accuracy: 1e-12)
        XCTAssertEqual(reliability.logScore ?? .nan, logScore / Double(n), accuracy: 1e-12)
        first.merge(second)
        XCTAssertEqual(first.positions, reliability.positions)
        for c in WDLClass.allCases {
            let merged = try XCTUnwrap(first.bins[c]), whole = try XCTUnwrap(reliability.bins[c])
            XCTAssertEqual(merged.counts, whole.counts)
            XCTAssertEqual(merged.occurred, whole.occurred)
            for (a, b) in zip(merged.forecastSums, whole.forecastSums) { XCTAssertEqual(a, b, accuracy: 1e-9) }
        }
        XCTAssertEqual(first.brier ?? .nan, reliability.brier ?? .nan, accuracy: 1e-12)
        XCTAssertNil(ValueReliability().brier)
    }

    /// Protects: `--eval-reliability` is a switch of `--eval-corpus` that turns
    /// the reliability object on, and off without it.
    /// Fails if: the flag is refused or ignored.
    func testTheReliabilityFlagParses() throws {
        let on = try EvalCorpusCLI.parseOptions(["--eval-corpus", "c", "--eval-model", "m.safetensors", "--eval-reliability"])
        XCTAssertTrue(on.reliability)
        let off = try EvalCorpusCLI.parseOptions(["--eval-corpus", "c", "--eval-model", "m.safetensors"])
        XCTAssertFalse(off.reliability)
        XCTAssertThrowsError(try EvalCorpusCLI.parseOptions(["--eval-corpus", "c", "--eval-model", "m.safetensors",
                                                             "--eval-reliability", "--eval-reliability"]))
    }

    /// Protects: one ply per game, inside the game, the same plies on every
    /// call (every model and arm of a run scores the same positions).
    /// Fails if: a ply falls outside its game or the draw is unseeded.
    func testReliabilityPliesAreOnePerGameAndRepeatable() {
        let counts = [1, 2, 40, 80, 3, 120, 7]
        let plies = EvalCorpusCLI.reliabilityPlies(moveCounts: counts)
        XCTAssertEqual(plies.count, counts.count)
        for (ply, count) in zip(plies, counts) { XCTAssertTrue((0..<count).contains(ply)) }
        XCTAssertEqual(plies, EvalCorpusCLI.reliabilityPlies(moveCounts: counts))
        XCTAssertEqual(plies[0], 0)
    }

    /// Protects: the expected calibration error, hand-worked.
    /// Fails if: bins are weighted equally instead of by their counts.
    func testExpectedCalibrationError() throws {
        var bins = ReliabilityBins()
        // Bin 9: forecasts 0.95, 0.95, outcomes 1, 0 → |0.95 − 0.5| = 0.45, weight 2/3.
        bins.add(forecast: 0.95, occurred: true)
        bins.add(forecast: 0.95, occurred: false)
        // Bin 1: forecast 0.15, outcome 0 → 0.15, weight 1/3.
        bins.add(forecast: 0.15, occurred: false)
        XCTAssertEqual(try XCTUnwrap(bins.expectedCalibrationError), 2.0 / 3 * 0.45 + 1.0 / 3 * 0.15, accuracy: 1e-12)
        XCTAssertEqual(bins.bin(of: 1), 9)
        XCTAssertEqual(bins.bin(of: 0), 0)
        XCTAssertNil(ReliabilityBins().expectedCalibrationError)
    }
}
