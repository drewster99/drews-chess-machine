//
//  PendingValueBaseline.swift
//  DrewsChessMachine
//
//  The value-baseline submission a network committed without a host wait,
//  until the training step that consumes it verifies it (Engram plan review
//  F1, owner approval 2026-12-03).
//

import Foundation
import Metal
import os

/// What `PendingValueBaseline` needs of a submission: wait for it without
/// judging it, and verify it once. `GPUSubmission` is the one production
/// conformer; the protocol lets the pending-baseline rules be tested with a
/// submission whose outcome the test chooses (a real GPU failure cannot be
/// caused safely while other processes share the GPU).
protocol ValueBaselineSubmission: AnyObject, Sendable {
    /// Waits until the work has finished and returns how its command
    /// buffers ended when either did not complete — without verifying the
    /// submission (no log line, no fault record, and `verify()` stays
    /// callable exactly once).
    func awaitCompletionWithoutVerifying() -> GPUSubmission.UnverifiedFailure?
    /// The one verification (`GPUSubmission.verify`).
    @discardableResult
    func verify() throws -> Double
}

extension GPUSubmission: ValueBaselineSubmission {}

/// A network's value-baseline submission committed WITHOUT a host wait (it
/// overlaps the trainer's step) and not yet verified, with the batch size
/// whose shared input arrays (`ChessNetwork.BatchInputEntry`) it reads.
///
/// Two consumers, two different needs:
///
/// - The training step that uses the baseline's `v(s)` must VERIFY it — the
///   one place a failed baseline is logged, recorded as a GPU fault and
///   thrown, so training never learns from garbage `v(s)` (`takeAndVerify`).
/// - Any other call on the same network that is about to overwrite the
///   same-size input arrays (`evaluateBatched`, `computeBatchStats`,
///   `evaluateAnalysisTaps`) must only WAIT until the baseline's GPU work has
///   read them. Writing them earlier lets the baseline read another batch's
///   boards or Engram indices — silently, since nothing compares the
///   baseline with its batch. Such a call must not take the submission:
///   then the training step would find nothing to verify and miss a failed
///   baseline (`awaitInputsRead`).
///
/// Why waiting is enough: every caller runs on the network's serial
/// `executionQueue` (the baseline is recorded there too), so no new baseline
/// can be recorded between the read of the pending one and the end of the
/// wait, and the inputs are written only after the wait returns.
///
/// Cost on the training path: nothing. The trainer's own step never calls a
/// guarded entry point (it encodes from its own feeds), so a guard runs only
/// when something else — a probe, self-play on the trainer's network —
/// evaluates the trainer's network while a baseline is pending; with none
/// pending, or one of another batch size, the guard is one lock read.
final class PendingValueBaseline<Submission: ValueBaselineSubmission>: @unchecked Sendable {

    private struct Pending {
        let submission: Submission
        /// The batch size whose input arrays the baseline reads.
        let count: Int
    }

    private let lock = OSAllocatedUnfairLock<Pending?>(initialState: nil)

    /// Records the baseline just committed for `count` positions. The
    /// caller verified (took) any earlier one first.
    func record(_ submission: Submission, count: Int) {
        lock.withLock { $0 = Pending(submission: submission, count: count) }
    }

    /// Takes the pending baseline, if any, and verifies it: throws
    /// `gpuCommandFailed` when it failed. The training step that consumed it
    /// calls this; so does the next baseline, for one a failed step left.
    func takeAndVerify() throws {
        let pending = lock.withLock { state -> Pending? in
            let taken = state
            state = nil
            return taken
        }
        try pending?.submission.verify()
    }

    /// Waits, without taking it, until a pending baseline of `count`
    /// positions has finished reading its inputs, so `site` may overwrite
    /// them. A baseline of another size reads other arrays: no wait.
    ///
    /// When the baseline's buffers did not complete, throws
    /// `gpuCommandFailed` naming the baseline and `site`: the GPU failed
    /// under work queued ahead of `site`'s, so `site`'s own results on the
    /// same queue are not to be trusted either. The submission stays pending,
    /// and the training step still verifies it (and throws, logs and records
    /// the fault) as if no guard had waited.
    func awaitInputsRead(count: Int, site: String) throws {
        guard let pending = lock.withLock({ $0 }), pending.count == count else { return }
        if let failure = pending.submission.awaitCompletionWithoutVerifying() {
            throw ChessNetworkError.gpuCommandFailed(
                stage: "\(GPUStage.valueBaseline.rawValue) (awaited by \(site))",
                status: failure.status, error: failure.detail)
        }
    }
}
