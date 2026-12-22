//
//  PolicyMoveCreditTests.swift
//  DrewsChessMachineTests
//
//  `policy_move_credit` outside the training graph: the λ-return, the two
//  parameters, the combinations and training paths that are refused, and the
//  resume gap.
//

import XCTest
@testable import DrewsChessMachine

final class PolicyMoveCreditLambdaReturnTests: XCTestCase {

    private func assertCredits(_ values: [Float], lambda: Double, lastMoverOutcome: Float, equal expected: [Float],
                               _ what: String, line: UInt = #line) {
        let credits = PolicyMoveCreditSettings.lambdaReturns(
            values: values, lambda: lambda, lastMoverOutcome: lastMoverOutcome)
        XCTAssertEqual(credits.count, expected.count, what, line: line)
        for (ply, (credit, wanted)) in zip(credits, expected).enumerated() {
            XCTAssertEqual(credit, wanted, accuracy: 1e-6, "\(what), ply \(ply)", line: line)
        }
    }

    /// Protects: every credit is from its own mover's side, blends the next
    /// position's value with the next credit by λ, and ends at the result.
    /// Fails if: the sign is not flipped between plies, λ weighs the wrong
    /// term, `values[t]` is read where `values[t + 1]` belongs, or an even
    /// game length (the other side moving last) shifts anything.
    func testCreditsOfHandComputedGames() {
        assertCredits([0.1, -0.2, 0.3], lambda: 0.5, lastMoverOutcome: 1, equal: [0.425, -0.65, 1],
                      "three plies, last mover won")
        assertCredits([0.1, -0.4, 0.3, 0.4], lambda: 0.5, lastMoverOutcome: 1, equal: [0.1, 0.2, -0.7, 1],
                      "four plies, last mover won")
        assertCredits([0.1, -0.2, 0.3], lambda: 0.5, lastMoverOutcome: 0, equal: [0.175, -0.15, 0], "a draw")
        assertCredits([0.1, -0.2, 0.3], lambda: 0.5, lastMoverOutcome: -1, equal: [-0.075, 0.35, -1],
                      "last mover lost (a resignation after the opponent's reply)")
        assertCredits([0.7], lambda: 0.5, lastMoverOutcome: -1, equal: [-1], "a one-ply game is its result")
        assertCredits([], lambda: 0.5, lastMoverOutcome: 1, equal: [], "no plies")
    }

    /// Protects: the two ends of λ mean what the parameter says: 1 is the
    /// game's result exactly (so a λ = 1 run is a control for the plumbing),
    /// 0 is the value one ply later.
    /// Fails if: λ and 1 − λ are swapped, or λ = 1 leaves a trace of the values.
    func testLambdaOneIsTheResultAndLambdaZeroIsTheNextValue() {
        let values: [Float] = [0.31, -0.17, 0.93, -0.55, 0.02]
        XCTAssertEqual(PolicyMoveCreditSettings.lambdaReturns(values: values, lambda: 1, lastMoverOutcome: -1),
                       [-1, 1, -1, 1, -1])
        assertCredits(values, lambda: 0, lastMoverOutcome: -1, equal: [0.17, -0.93, 0.55, -0.02, -1], "λ = 0")
    }

    /// Protects: long games keep their early credits: at λ = 1 the result
    /// reaches the first ply of the longest game unchanged.
    /// Fails if: the accumulation loses magnitude over hundreds of plies.
    func testTheResultReachesTheFirstPlyOfALongGameUnchanged() {
        let credits = PolicyMoveCreditSettings.lambdaReturns(
            values: [Float](repeating: 0.37, count: 601), lambda: 1, lastMoverOutcome: 1)
        XCTAssertEqual(credits.first, 1)
        XCTAssertEqual(credits[1], -1)
    }
}

final class PolicyMoveCreditParameterTests: XCTestCase {

    /// Protects: every stored value of `policy_move_credit` has a mode and
    /// every mode is storable.
    /// Fails if: the declared range and the enum drift apart (a value the
    /// validator passes would then trap at a run's start).
    func testTheDeclaredRangeIsTheEnumsCases() throws {
        let range = try XCTUnwrap(PolicyMoveCreditParameter.definition.intRange)
        XCTAssertEqual(range.min...range.max, PolicyMoveCredit.parameterRawValueRange)
    }

    /// Protects: a parameters file's credit settings reach the trainer.
    /// Fails if: either key is missing from the snapshot, from
    /// `TrainerHyperparameters`, or from what it applies to a trainer.
    func testAParametersFileReachesTheTrainer() throws {
        let values = try ParameterValue.parametersObject(
            fromJSON: Data(#"{ "policy_move_credit": 1, "policy_move_credit_lambda": 0.25, "draw_penalty": 0 }"#.utf8))
        let p = try ReplayParams(TrainingParametersSnapshot.declaredDefaults(overriding: values))
        let trainer = try ChessTrainer(dropoutStream: DCMRandom(seed: 1), hyperparameters: p.trainer,
                                       arch: ResumeEquivalenceTests.architecture, initialization: .seeded(initSeed: 1))
        XCTAssertEqual(trainer.policyMoveCredit, PolicyMoveCreditSettings(mode: .valueChange, lambda: 0.25))
        XCTAssertEqual(TrainerHyperparameters(currentlyAppliedTo: trainer), p.trainer)
    }

    /// Protects: a run that names neither key trains as every run before the
    /// setting did, on the game result.
    /// Fails if: the default changes.
    func testTheDefaultIsTheGameResult() throws {
        XCTAssertEqual(try TrainingParametersSnapshot.declaredDefaults(overriding: [:]).policyMoveCredit, .gameResult)
    }

    /// Protects: a draw penalty beside stored credits is refused at the start
    /// of a corpus-replay run, naming both parameters.
    /// Fails if: the check is dropped, or not on the path a run's parameters
    /// take; the penalty would then be silently ignored.
    func testValueChangeRefusesADrawPenalty() throws {
        let snapshot = try TrainingParametersSnapshot.declaredDefaults(overriding: [
            PolicyMoveCreditParameter.id: .int(1), DrawPenalty.id: .double(0.1),
        ])
        XCTAssertThrowsError(try ReplayParams(snapshot)) { error in
            let text = error.localizedDescription
            XCTAssertTrue(text.contains("policy_move_credit"), text)
            XCTAssertTrue(text.contains(DrawPenalty.id), text)
        }
        for allowed in [PolicyMoveCredit.gameResult, .uniform] {
            XCTAssertNoThrow(try ReplayParams(TrainingParametersSnapshot.declaredDefaults(overriding: [
                PolicyMoveCreditParameter.id: .int(allowed.rawValue), DrawPenalty.id: .double(0.1),
            ])), allowed.logToken)
        }
    }

    /// Protects: an exact resume reports what it cannot rebuild, and only
    /// then: the buffer's credits when they depend on the weights that
    /// evaluated them.
    /// Fails if: `valueChange` resumes claim to be exact, or the modes whose
    /// buffers rebuild exactly (λ = 1 included) start refusing.
    func testTheResumeGapIsRaisedExactlyWhenCreditsDependOnTheNetwork() {
        let cases: [(PolicyMoveCredit, Double, [ResumeGap])] = [
            (.gameResult, 0.8, []), (.uniform, 0.8, []), (.valueChange, 1, []),
            (.valueChange, 0.8, [.moveCredit]), (.valueChange, 0, [.moveCredit]),
        ]
        for (mode, lambda, gaps) in cases {
            XCTAssertEqual(ResumeGap.moveCreditGaps(running: PolicyMoveCreditSettings(mode: mode, lambda: lambda)), gaps,
                           "\(mode.logToken) λ \(lambda)")
        }
        XCTAssertEqual(ResumeGap(rawValue: "move_credit"), .moveCredit, "the token --accept-inexact takes")
    }
}

/// The training paths that compute no credits refuse every mode but
/// `gameResult` before they train.
@MainActor
final class PolicyMoveCreditUnsupportedPathTests: XCTestCase {

    private var savedParameterValues: [String: ParameterValue] = [:]

    override func setUp() async throws {
        try await super.setUp()
        savedParameterValues = TrainingParameters.shared.snapshot().rawValueMap()
        TrainingParameters.suppressPersistence = true
    }

    override func tearDown() async throws {
        TrainingParameters.suppressPersistence = true
        try TrainingParameters.shared.apply(savedParameterValues)
        TrainingParameters.suppressPersistence = false
        try await super.tearDown()
    }

    /// Protects: the app's own trainer is never configured with a mode
    /// self-play cannot feed (File ▸ Load Parameters can set one).
    /// Fails if: `ensureTrainer` stops using the Play-and-Train validation;
    /// `valueChange` would then fail at the first step and `uniform` would
    /// train self-play on plain cross-entropy.
    func testPlayAndTrainRefusesTheOtherModes() throws {
        for mode in [PolicyMoveCredit.valueChange, .uniform] {
            TrainingParameters.shared.policyMoveCredit = mode
            let controller = SessionController()
            XCTAssertNil(controller.ensureTrainer(), mode.logToken)
            let message = try XCTUnwrap(controller.trainingError, mode.logToken)
            XCTAssertTrue(message.contains("policy_move_credit"), message)
        }
    }

    /// Protects: `--train-vs-uci` refuses at launch, before it writes
    /// anything or starts an engine.
    /// Fails if: the refusal is dropped or moved behind the run's setup.
    func testTrainVsUciRefusesTheOtherModes() async throws {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("dcm-move-credit-vsuci-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer {
            do { try FileManager.default.removeItem(at: folder) } catch { XCTFail("cleanup: \(error)") }
        }
        let neverStarted = folder.appendingPathComponent("never-started")
        try Data("not an engine".utf8).write(to: neverStarted)
        let sessions = folder.appendingPathComponent("Sessions", isDirectory: true)
        let config = TrainVsUciConfig(
            opponents: [TrainVsUciOpponentSpec(command: neverStarted.path, count: 1, goLimit: "nodes 1",
                                               options: [], kind: "never-started")],
            stepLimit: 1, timeLimitSec: nil, startModelPath: nil, resumeExact: false, acceptInexact: [],
            presetName: nil, sessionDirectory: sessions, saveReplayBuffer: false, enumerateCheckpoints: false,
            checkpointStem: nil, maxPliesPerGame: 400, evalSyncEverySteps: 1, runModelID: "20261222-5-MCRD",
            output: nil,
            runRandomSeed: RunRandomSeed.resolve(
                mode: .seeded, configuredSeed: 0x5EF6, commandLineSeed: nil,
                drawSeed: { preconditionFailure("a seeded run never draws its seed") }))
        for mode in [PolicyMoveCredit.valueChange, .uniform] {
            let params = try ReplayParams(TrainingParametersSnapshot.declaredDefaults(overriding: [
                PolicyMoveCreditParameter.id: .int(mode.rawValue), DrawPenalty.id: .double(0),
            ]))
            do {
                _ = try await TrainVsUciRunner.runTraining(
                    config: config, params: params,
                    executableDigests: try TrainVsUciOpponentExecutableDigests(hashingExecutablesOf: config),
                    abort: TrainVsUciAbortFlag())
                XCTFail("\(mode.logToken): the run trained")
            } catch let refusal as CLIRunRefusal {
                XCTAssertTrue(refusal.message.contains("policy_move_credit"), refusal.message)
            }
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: sessions.path), "a refused run writes no session")
    }
}
