import XCTest
@testable import DrewsChessMachine

/// The position microscope's live evaluation (A11, V-A11): it reads what the
/// commands read — the puzzle scorer's top moves and value from production,
/// the raw lens at the last block equal to production, and saliency of the
/// chosen target against production's best other move. GPU work (a small
/// fp32 network).
final class PositionMicroscopeTests: XCTestCase {
    /// A non-identity tuned map for block 0 (16 → 16 channels), seeded.
    private static func tunedMap(channels: Int) -> LogitLensReadout.Map {
        var random = DCMRandom(seed: 21)
        let weight = (0..<(channels * channels)).map { k in Float(k % (channels + 1) == 0 ? 0.8 : 0) + Float(random.nextBounded(100)) / 500 - 0.1 }
        let bias = (0..<channels).map { _ in Float(random.nextBounded(100)) / 1000 }
        return LogitLensReadout.Map(weight: weight, bias: bias, inputs: channels, outputs: channels)
    }

    /// `readout`'s lens network holding `weights`, built as `LogitLensCLI`
    /// builds it, and its raw outputs on `planes`.
    private static func lensOutputs(_ arch: NetworkArchitecture, weights: [[Float]], readout: LogitLensReadout,
                                    planes: [Float]) throws -> (policy: [Float], wdl: [Float]) {
        let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad, logitLens: readout)
        let baseCount = network.trainableVariables.count + network.bnRunningStatsVariables.count
        try runBlocking { try await network.loadWeights(Array(weights.prefix(baseCount))) }
        return try SaliencyCLI.rawPass(ChessMPSNetwork(analysisNetwork: network), boards: planes, count: 1)
    }

    /// Protects: the microscope's top moves and value are the scorer's on
    /// production's outputs; its target is production's top move unless a
    /// move is selected, and its rival production's best other legal move;
    /// the raw lens at the last block reads production (rank of the target
    /// 1); occlusion saliency is m(P) − m(occluded P) for that target and
    /// rival; an illegal selection is refused.
    /// Fails if: the target or rival is chosen otherwise (e.g. the rival
    /// from the lens, or the second-best move by probability over illegal
    /// cells), the lens network is not production's graph at the last block,
    /// or the saliency maps belong to another target.
    func testTheMicroscopeReadsWhatTheCommandsRead() async throws {
        try AblationInterventionFixtures.requireMetal()
        let arch = AblationInterventionFixtures.architecture
        let (weights, _) = try await AblationInterventionFixtures.seededWeights(arch)
        let state = try FENParser.parse("r3k2r/ppp2ppp/2n5/3pp3/3PP3/2N5/PPP2PPP/R3K2R w KQkq - 0 1")
        let legal = MoveGenerator.legalMoves(for: state)
        let chosen = try XCTUnwrap(legal.first { $0.uci == "c3d5" })
        let readings = try await runOffTheCooperativePool { () -> (PositionMicroscope.Reading, PositionMicroscope.Reading, String) in
            let engine = try PositionMicroscope.Engine(architecture: arch, weights: weights,
                                                       tuned: .success([0: Self.tunedMap(channels: 16)]))
            let illegal = ChessMove(fromRow: 0, fromCol: 0, toRow: 7, toCol: 7, promotion: nil)
            let refusal: String
            do {
                _ = try engine.evaluate(state, selected: illegal, category: .lichessFork)
                refusal = "accepted"
            } catch {
                refusal = error.localizedDescription
            }
            return (try engine.evaluate(state, selected: nil, category: .lichessFork),
                    try engine.evaluate(state, selected: chosen, category: .lichessFork), refusal)
        }
        let (free, selected, refusal) = readings
        XCTAssertTrue(refusal.contains("is not a legal move"), refusal)

        let production = try await runOffTheCooperativePool { try SaliencyCLI.productionNetwork(architecture: arch, weights: weights) }
        let planes = BoardEncoder.encode(state, encoding: arch.inputEncoding)
        let out = try await runOffTheCooperativePool { try SaliencyCLI.rawPass(production, boards: planes, count: 1) }
        func logit(_ move: ChessMove) -> Float { out.policy[PolicyEncoding.policyIndex(move, currentPlayer: .white)] }
        let byLogit = legal.sorted { logit($0) > logit($1) }
        let probe = TacticalProbe(name: "p", shortDescription: "p", category: .lichessFork, state: state, acceptable: [byLogit[0]])
        let scored = try XCTUnwrap(buildProbeResult(probe: probe, rawLogits: out.policy, wdl: (out.wdl[0], out.wdl[1], out.wdl[2])))
        XCTAssertEqual(free.top, scored.topMoves.map { AblationExemplar.TopMove(uci: $0.move.uci, prob: $0.prob) })
        XCTAssertEqual(free.value, out.wdl)
        XCTAssertEqual(free.target, byLogit[0].uci)
        XCTAssertFalse(free.targetIsSelected)
        XCTAssertEqual(free.rival, byLogit[1].uci)
        let last = try XCTUnwrap(free.lens.first { $0.kind == "raw" && $0.block == arch.expandedBlocks.count - 1 })
        XCTAssertEqual(last.topMove, byLogit[0].uci)
        XCTAssertEqual(last.targetRank, 1)
        XCTAssertTrue(free.lensNotes.isEmpty, "\(free.lensNotes)")
        // An earlier block's raw lens and block 0's tuned lens read their own
        // networks (not production's), as LogitLensCLI builds them.
        for (kind, readout) in [("raw", LogitLensReadout(block: 0, map: nil)),
                                ("tuned", LogitLensReadout(block: 0, map: Self.tunedMap(channels: 16)))] {
            let lensOut = try await runOffTheCooperativePool { try Self.lensOutputs(arch, weights: weights, readout: readout, planes: planes) }
            XCTAssertGreaterThan(zip(lensOut.policy, out.policy).map { abs($0 - $1) }.max() ?? 0, 1e-4, "\(kind) block 0 is not production")
            let lensProbe = TacticalProbe(name: "p", shortDescription: "p", category: .lichessFork, state: state, acceptable: [byLogit[0]])
            let lensScored = try XCTUnwrap(buildProbeResult(probe: lensProbe, rawLogits: lensOut.policy,
                                                            wdl: (lensOut.wdl[0], lensOut.wdl[1], lensOut.wdl[2])))
            let row = try XCTUnwrap(free.lens.first { $0.kind == kind && $0.block == 0 })
            XCTAssertEqual(row.topMove, lensScored.topMoves.first?.move.uci, kind)
            XCTAssertEqual(row.targetRank, lensScored.expectedRank, kind)
        }

        XCTAssertEqual(selected.target, "c3d5")
        XCTAssertTrue(selected.targetIsSelected)
        let rival = try XCTUnwrap(byLogit.first { $0 != chosen })
        XCTAssertEqual(selected.rival, rival.uci)
        // Occlusion by hand: P and its 64 occlusions in one submission.
        let accepted = [ActivationPatching.MoveIndex(move: chosen, policyIndex: PolicyEncoding.policyIndex(chosen, currentPlayer: .white))]
        let rivalIndex = ActivationPatching.MoveIndex(move: rival, policyIndex: PolicyEncoding.policyIndex(rival, currentPlayer: .white))
        var boards = planes
        for square in 0..<64 { boards += Saliency.occluding(square: square, in: planes, encoding: arch.inputEncoding, mover: .white) }
        let submitted = boards
        let occluded = try await runOffTheCooperativePool { try SaliencyCLI.rawPass(production, boards: submitted, count: 65) }
        func margin(_ row: Int) -> Double {
            occluded.policy.withUnsafeBufferPointer { all in
                ActivationPatching.frozenMargin(logits: UnsafeBufferPointer(rebasing: all[(row * ChessNetwork.policySize)..<((row + 1) * ChessNetwork.policySize)]),
                                                accepted: accepted, rival: rivalIndex)
            }
        }
        let occlusion = try XCTUnwrap(selected.saliency.first { $0.method == "occlusion" })
        for square in 0..<64 {
            XCTAssertEqual(try XCTUnwrap(occlusion.values[square]), margin(0) - margin(1 + square), accuracy: 1e-9, "square \(square)")
        }
    }

    /// Protects: a model whose value head is not W/D/L is refused before any
    /// network is built, by name, as the saliency and head-agreement commands
    /// refuse it.
    /// Fails if: the engine builds its networks and fails later on
    /// misshaped outputs (or reads a scalar value as W/D/L).
    func testAScalarValueHeadIsRefusedBeforeBuilding() {
        var arch = AblationInterventionFixtures.architecture
        arch.valueHeadStyle = .scalarTanh
        XCTAssertThrowsError(try PositionMicroscope.Engine(architecture: arch, weights: [], tuned: .success([:]))) { error in
            XCTAssertTrue(error.localizedDescription.contains("W/D/L value heads only"), error.localizedDescription)
        }
    }

    /// Protects: a pasted position is checked as an edited board is kept:
    /// castling rights only with their king and rook at home, an en-passant
    /// square only behind a pawn's two-square move; a board without a king
    /// lists no moves (move generation assumes one king a side).
    /// Fails if: such a FEN is evaluated (the encoder's castling or
    /// en-passant planes would describe an impossible position), or the move
    /// picker lists moves of a kingless board.
    func testAPastedPositionNoGameCouldHoldIsRefused() throws {
        func problem(_ fen: String) throws -> String? { PositionMicroscopeEditing.problem(try FENParser.parse(fen)) }
        XCTAssertNil(try problem("r3k2r/pppppppp/8/8/4P3/8/PPPP1PPP/R3K2R b KQkq e3 0 1"))
        XCTAssertEqual(try problem("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R4K1R w KQkq - 0 1"),
                       "castling right K without its king and rook on their starting squares")
        XCTAssertEqual(try problem("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq e3 0 1"),
                       "en-passant square e3 follows no pawn's two-square move")
        XCTAssertEqual(try problem("r3k2r/pppppppp/8/8/4P3/8/PPPP1PPP/R3K2R w KQkq e3 0 1"),
                       "en-passant square e3 follows no pawn's two-square move", "the mover's own pawn moved")
        XCTAssertEqual(try problem("r3k2r/pppppppp/8/8/4P3/8/PPPP1PPP/R3K2R b KQkq e3 7 1"),
                       "an en-passant square with halfmove clock 7: the pawn move it follows resets it to 0")
        let kingless = try FENParser.parse("r6r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQ - 0 1")
        XCTAssertNotNil(PositionMicroscopeEditing.problem(kingless))
        XCTAssertEqual(AblationCardModel.legalMoves(of: kingless), [])
    }
}

