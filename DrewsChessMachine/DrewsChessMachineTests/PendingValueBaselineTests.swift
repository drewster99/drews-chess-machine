import XCTest
import Metal
import os
@testable import DrewsChessMachine

/// `PendingValueBaseline`: the rules between the training step, which
/// verifies the baseline it consumed, and the other entry points of the same
/// network, which only wait for it before reusing its input arrays (Engram
/// plan review F1). A submission whose outcome the test chooses stands in for
/// the GPU (causing a real command-buffer failure is not safe while other
/// processes share the GPU); `EngramGraphTests` proves the wait on real GPU
/// work.
final class PendingValueBaselineTests: XCTestCase {

    /// A submission that has already finished with `failure` (nil:
    /// completed), counting how it is waited on and verified.
    private final class ScriptedSubmission: ValueBaselineSubmission, @unchecked Sendable {
        let failure: GPUSubmission.UnverifiedFailure?
        private let counts = OSAllocatedUnfairLock(initialState: (waits: 0, verifications: 0))

        init(failure: GPUSubmission.UnverifiedFailure?) { self.failure = failure }

        var waits: Int { counts.withLock { $0.waits } }
        var verifications: Int { counts.withLock { $0.verifications } }

        func awaitCompletionWithoutVerifying() -> GPUSubmission.UnverifiedFailure? {
            counts.withLock { $0.waits += 1 }
            return failure
        }

        func verify() throws -> Double {
            counts.withLock { $0.verifications += 1 }
            if let failure {
                throw ChessNetworkError.gpuCommandFailed(stage: GPUStage.valueBaseline.rawValue, status: failure.status,
                                                         error: failure.detail)
            }
            return 1
        }
    }

    private static let failed = GPUSubmission.UnverifiedFailure(status: .error, detail: "scripted GPU failure")

    /// Protects (F1 proof 2): after an entry point waited on a FAILED pending
    /// baseline — and refused to run on the queue behind it — the training
    /// step still finds the baseline, verifies it exactly once and throws;
    /// nothing is left pending after that.
    /// Fails if: the guard takes or verifies the submission (the step then
    /// misses the failure and trains on garbage v(s)), or the guard lets its
    /// own call proceed behind a failed buffer.
    func testAFailedBaselineAwaitedByAGuardIsStillVerifiedAndThrownByTheStep() throws {
        let pending = PendingValueBaseline<ScriptedSubmission>()
        let submission = ScriptedSubmission(failure: Self.failed)
        pending.record(submission, count: 64)

        XCTAssertThrowsError(try pending.awaitInputsRead(count: 64, site: "evaluateBatched")) { error in
            guard case ChessNetworkError.gpuCommandFailed(let stage, let status, _) = error else {
                return XCTFail("unexpected \(error)")
            }
            XCTAssertTrue(stage.contains("evaluateBatched"), stage)
            XCTAssertEqual(status, .error)
        }
        XCTAssertEqual(submission.waits, 1)
        XCTAssertEqual(submission.verifications, 0, "the guard never verifies")

        XCTAssertThrowsError(try pending.takeAndVerify(), "the step still sees the failure") { error in
            guard case ChessNetworkError.gpuCommandFailed = error else { return XCTFail("unexpected \(error)") }
        }
        XCTAssertEqual(submission.verifications, 1)
        XCTAssertNoThrow(try pending.takeAndVerify(), "verified once, then nothing is pending")
        XCTAssertEqual(submission.verifications, 1)
    }

    /// Protects: a completed pending baseline lets the guarded call proceed
    /// and stays pending for the step's one verification; a baseline of
    /// another batch size (other input arrays) is not waited on at all.
    /// Fails if: the guard consumes the baseline, or waits on every pending
    /// baseline whatever its size (a needless stall of a different-size
    /// caller while the trainer's baseline runs).
    func testACompletedBaselineStaysPendingAndAnotherSizeIsNotWaitedOn() throws {
        let pending = PendingValueBaseline<ScriptedSubmission>()
        let submission = ScriptedSubmission(failure: nil)
        pending.record(submission, count: 4096)

        try pending.awaitInputsRead(count: 64, site: "evaluateBatched")
        XCTAssertEqual(submission.waits, 0, "another batch size reads other arrays")
        try pending.awaitInputsRead(count: 4096, site: "computeBatchStats")
        try pending.awaitInputsRead(count: 4096, site: "evaluateAnalysisTaps")
        XCTAssertEqual(submission.waits, 2)
        XCTAssertEqual(submission.verifications, 0)

        try pending.takeAndVerify()
        XCTAssertEqual(submission.verifications, 1)
        try pending.awaitInputsRead(count: 4096, site: "evaluateBatched")
        XCTAssertEqual(submission.waits, 2, "nothing pending: no wait")
    }
}
