import Accelerate
import Darwin
import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import os

// MARK: - Errors

enum ChessTrainerError: LocalizedError {
    case lossOutputMissing
    case gradientMissing(String)
    case nonFiniteLoss(total: Float, policy: Float, value: Float, gradNorm: Float)
    case trainerWeightCountMismatch(expected: String, got: Int)
    case velocityReadbackMissing(String)
    case velocityLoadGraphFailed(String)
    /// A layer-health readback asked for a tensor `weightTensorPlan()` does
    /// not name.
    case layerHealthTensorNotInPlan(String)
    /// A layer-health readback's `graph.run` returned no value for a tensor.
    case layerHealthReadbackMissing(String)
    /// The tower is deep enough that building its gradient graph would risk
    /// overflowing even the enlarged graph-build stack. Raised *before* the
    /// build runs so it surfaces as a catchable error instead of a SIGBUS.
    case towerTooDeepToBuild(numBlocks: Int, estimatedKB: Int, limitKB: Int)
    /// A training step's Engram index feed disagrees with the network: an
    /// Engram network given no indices, or indices given to a network
    /// without Engram — a caller defect that would otherwise train on
    /// another batch's rows or fail inside MPSGraph.
    case engramIndexFeedMismatch(String)
    /// The step-line Engram table read's `graph.run` returned no value for a
    /// tensor.
    case engramTableStateReadbackMissing(String)
    /// The `[DYNAMICS]` conditional did not build as one output tensor — a
    /// graph-construction defect.
    case dynamicsGraphMalformed(String)
    /// A run's `engram_table_update` setting differs from the mode the
    /// trainer's graph was built for: a missed rebuild, which would
    /// otherwise train silently under the other mode.
    case engramTableOptimizerMismatch(built: EngramTableOptimizer, inForce: EngramTableOptimizer)
    /// A `touched_rows` training graph could not be built as planned (a
    /// table without its gathered rows, a missing compact gradient) — a
    /// graph-construction defect.
    case engramTouchedRowsGraph(String)
    /// `lossGradients` was given a malformed batch, or its pass returned
    /// something it cannot read.
    case lossGradientBatchMalformed(String)
    /// A step under `PolicyMoveCredit.valueChange` sampled a position with no
    /// finite policy credit: it was fed without one, or restored from a file.
    case policyCreditNotFinite(batchPosition: Int, credit: Float)

    var errorDescription: String? {
        switch self {
        case .lossOutputMissing:
            return "Training step ran but loss tensor was not in the result map"
        case .gradientMissing(let name):
            return "Gradient missing for variable: \(name)"
        case .nonFiniteLoss(let total, let policy, let value, let gradNorm):
            return "Non-finite loss detected: total=\(total) policy=\(policy) value=\(value) gradNorm=\(gradNorm). Weights from this step are likely poisoned; training halted."
        case .trainerWeightCountMismatch(let expected, let got):
            return "Trainer weight count mismatch: expected \(expected), got \(got)"
        case .velocityReadbackMissing(let name):
            return "Velocity tensor missing from graph.run results: \(name)"
        case .velocityLoadGraphFailed(let name):
            return "Velocity load graph.run returned empty/missing result for tensor: \(name)"
        case .layerHealthTensorNotInPlan(let name):
            return "Layer-health readback: tensor \(name) is not in the weight plan"
        case .layerHealthReadbackMissing(let name):
            return "Layer-health readback: tensor missing from graph.run results: \(name)"
        case .towerTooDeepToBuild(let numBlocks, let estimatedKB, let limitKB):
            return "Tower too deep to build gradients: \(numBlocks) residual blocks need ~\(estimatedKB) KB of build stack, over the \(limitKB) KB budget. Depth is the limit, not width or parameter count — reduce the block count."
        case .engramIndexFeedMismatch(let detail):
            return "Engram index feed: \(detail)"
        case .engramTableStateReadbackMissing(let name):
            return "Engram table read: tensor missing from graph.run results: \(name)"
        case .dynamicsGraphMalformed(let detail):
            return "Training dynamics graph malformed: \(detail)"
        case .engramTableOptimizerMismatch(let built, let inForce):
            return "the Engram table settings are \(inForce.logFields) but the trainer was built for "
                + "\(built.logFields); the trainer must be rebuilt for the settings before it trains"
        case .engramTouchedRowsGraph(let detail):
            return "Engram touched-rows training graph: \(detail)"
        case .lossGradientBatchMalformed(let detail):
            return "loss gradients: \(detail)"
        case .policyCreditNotFinite(let batchPosition, let credit):
            return "\(PolicyMoveCreditParameter.id) = \(PolicyMoveCredit.valueChange.rawValue) "
                + "(\(PolicyMoveCredit.valueChange.logToken)): position \(batchPosition) of the sampled batch has policy "
                + "credit \(credit), so it was fed without one; the step was not trained"
        }
    }
}

// MARK: - Training Step Timing

/// Per-step timing breakdown. All values in milliseconds.
struct TrainStepTiming: Sendable {
    /// CPU work to synthesize random inputs and pack them into MPSGraphTensorData.
    let dataPrepMs: Double
    /// GPU graph.run() — forward + backward + SGD weight updates.
    let gpuRunMs: Double
    /// CPU work to read the loss scalars back from the tensor results.
    let readbackMs: Double
    /// Wall time the public `trainStep(...)` call sat between
    /// "caller invoked it" and "the work began running on
    /// `executionQueue`". Captures backlog on the trainer's serial
    /// dispatch queue. Healthy sessions sit near 0; a growing value
    /// means something else is dispatching to the same queue and the
    /// trainer is queueing behind it. Diagnostic only.
    let queueWaitMs: Double
    /// Total wall-clock time for the whole step.
    let totalMs: Double
    /// Batch-mean `KL(policy_before ‖ policy_after)` in nats for this step, or
    /// `nil` on steps where the probe did not run.
    ///
    /// Measures how far one SGD step moved the policy in *function* space,
    /// which is the thing `gNorm` (parameter space) cannot tell you: a large
    /// gradient in a flat region moves the distribution barely at all, and a
    /// small one in a sharp region can move it a lot.
    var klMean: Double?
    /// Standard deviation of the per-position KL across the batch, or `nil`
    /// when the probe did not run.
    ///
    /// The companion to `klMean`, and the more diagnostic of the two: a small
    /// mean with a large spread means the update rewrote a handful of
    /// positions wholesale and left the rest untouched, which is the
    /// signature of a step dominated by outliers rather than one that
    /// generalizes.
    var klStdDev: Double?
    /// Wall-clock cost of the second (forward-only) pass used by the KL probe,
    /// or 0 on steps where the probe did not run.
    ///
    /// This is the quantity that decides whether per-step KL telemetry is
    /// affordable: measuring `KL(policy_before ‖ policy_after)` on the same
    /// minibatch requires evaluating the network again with the post-update
    /// weights, and there is no way around that second evaluation. Reported
    /// separately from `gpuRunMs` so the training step's own cost stays
    /// comparable across probe and non-probe steps.
    var klProbeMs: Double = 0
    /// Total loss (policy + value) reported by the graph — what SGD minimizes.
    /// Lets us spot NaNs / explosions at a glance.
    let loss: Float
    /// Policy-only component of the loss. Signed-advantage policy gradient:
    /// `max(0, A)·CE(played) + max(0, −A)·negativeBranch`, with `A` the
    /// RMS-normalized advantage and `negativeBranch` the complement CE, the
    /// unlikelihood or zero (`NegativeAdvantagePolicyLoss`; the negative
    /// branch's typical magnitude differs between the two forms, so pLoss
    /// levels are comparable only within one form). Both products are
    /// non-negative, so it is
    /// bounded below by 0 regardless of advantage sign; expected to be
    /// noisier than the value term.
    let policyLoss: Float
    /// Value-only component of the loss. Categorical cross-entropy of the
    /// W/D/L head against the smoothed one-hot target `oneHot(1 − z)`,
    /// per position then mean over the batch — so bounded below by 0 and
    /// roughly in [0, ln 3 ≈ 1.10] at convergence (more transiently while
    /// the head is still learning the class boundaries). NOTE: this is no
    /// longer the old MSE scale (~0.1–0.4); a value-loss curve compared
    /// across the scalar→WDL switch is not apples-to-apples.
    let valueLoss: Float
    /// Mean Shannon entropy (in nats) of the trainee's legal-move (masked)
    /// policy softmax over this batch. Range per position is
    /// [0, log(legal-move count)] nats (≈ 3.4 at 30 legal moves), not
    /// log(policySize): illegal cells are masked out. It also feeds `loss`
    /// through the entropy-bonus term.
    /// Random init sits near the ceiling; a collapsed policy heads toward 0.
    /// Watch for monotonic drift to either extreme — that's the signature
    /// of policy collapse or a stuck-at-uniform learning failure.
    let policyEntropy: Float
    let illegalMassPenalty: Float
    let policyNonNegligibleCount: Float
    /// Mean per-position count of ILLEGAL cells whose unmasked
    /// softmax probability exceeds 1/policySize. Healthy networks
    /// (legal mask doing its job) push this toward 0; a rising
    /// value signals mass leaking onto illegal cells. Pairs with
    /// `policyNonNegligibleCount` (which counts legal cells) on the
    /// "Above-uniform policy count" chart.
    let policyNonNegligibleIllegalCount: Float
    /// Global L2 norm of the flattened gradient vector across every
    /// trainable variable, computed on the GPU before clipping. When
    /// the value exceeds `ChessTrainer.gradClipMaxNorm`, the update
    /// step scales all gradients by `maxNorm / norm` so the effective
    /// step size is capped. Diagnostic only — the clip is already
    /// applied inside the graph. A value above `gradClipMaxNorm` is a
    /// clip event; steady values above it signal persistent overshoot
    /// that warrants a lower LR.
    let gradGlobalNorm: Float
    /// The cap this step was fed and why (relative gradient cap,
    /// `GradientCapPolicy`). Every consumer — step lines, `[GRAD-CLIP]`
    /// events, the recorder — reads the step's cap from here rather than from
    /// the trainer's live settings, which may have changed since the step ran.
    let gradientCap: GradientCapDecision
    /// Mean of the derived scalar value `p_win − p_loss` across the
    /// batch. No tanh — the scalar is a difference of two softmax
    /// probabilities, naturally in [-1, +1]. A healthy batch of
    /// early-training self-play positions should sit near 0 (most
    /// positions ≈ draw → p_win ≈ p_loss). Drifting away from 0 means
    /// the head is learning a systematic bias toward win or loss.
    let valueMean: Float
    /// Mean of |p_win − p_loss| across the batch. Together with
    /// `valueMean` and the W/D/L probability means below, this is the
    /// cheapest "is the value head doing anything?" probe: ≈ 0
    /// everywhere = the head is calling every position a draw (the
    /// failure WDL is meant to break out of), ≈ 1 = the head is
    /// confidently classifying win-or-loss everywhere. Range [0, 1].
    let valueAbsMean: Float
    /// Batch-mean of the value head's softmax `p_win`. Pairs with
    /// `valueProbDraw` / `valueProbLoss` (they sum to 1). `valueProbDraw`
    /// → 1.0 is the new representation's "everything is a draw" — watch
    /// it the way the old code watched `vAbs → 0`.
    let valueProbWin: Float
    let valueProbDraw: Float
    let valueProbLoss: Float

    /// Wall-clock cost of the fresh-baseline forward pass added to
    /// each real-data training step. Nil on paths that skip it
    /// (random-data sweep). Diagnostic only — included in `totalMs`.
    let freshBaselineMs: Double?

    /// L2 norm (sqrt of sum of squares) of the policy head's final
    /// 1×1 conv weight tensor (128 → 76). Tracks whether the L2
    /// weight decay is actually holding the weights that produce the
    /// policy logits in check. Monotonic growth here, especially if
    /// logit gaps on the Candidate Test panel look extreme, means the
    /// weight-decay coefficient is too small relative to the learning
    /// rate to balance the pull from pLoss. Read via a graph targetTensor
    /// rather than computed on CPU so the host never pulls the 9.8K
    /// float weight tensor back from the GPU just to measure it.
    let policyHeadWeightNorm: Float

    /// Batch mean of `max_i |logits[i]|` — the typical largest raw
    /// logit magnitude in absolute value. Pairs with `policyEntropy`:
    /// entropy can look healthy while a single runaway logit is
    /// already pre-saturating the softmax. Watch for monotonic growth
    /// much faster than `policyHeadWeightNorm`.
    let policyLogitAbsMax: Float

    /// Batch mean of softmax probability on the actually-played move.
    /// **Direction is undefined under the advantage-normalized policy
    /// loss** in this trainer: adv_normalized has zero batch-mean by
    /// construction, so ~half the positions push `p(a*)` up and ~half
    /// push it down. The unconditional mean can stay near
    /// `1/policySize` even when training is perfectly healthy,
    /// and can rise spuriously on outcome-skewed batches where the
    /// `/σ[A]` normalization amplifies tail updates. Keep for backward
    /// compatibility with prior logs and as a coarse index-mismatch
    /// probe (both conditionals flat near `1/policySize` is strong
    /// evidence of action-index misalignment), but read
    /// `playedMoveProbPosAdv` / `playedMoveProbNegAdv` for the real
    /// direction-of-learning signal. Computed graph-side as
    /// `sum(softmax * oneHot)` along the class axis, then mean over
    /// batch. Zero extra readback.
    let playedMoveProb: Float

    /// Batch-conditional mean of `p(a*)` restricted to positions where
    /// the raw advantage `A = z − vBaseline > 0`. These are the
    /// positions whose REINFORCE update pushes `p(a*)` upward, so
    /// under a correctly-wired loop with a live action-index encoding
    /// this rises monotonically from `~1/policySize` as the policy
    /// sharpens on moves that led to better-than-baseline outcomes.
    /// A plateau near `1/policySize` while `pLoss` moves is the strong
    /// action-index-mismatch signature. NaN when no batch row has
    /// `A > 0` (rare — requires a fully negative-advantage batch).
    let playedMoveProbPosAdv: Float

    /// Batch-conditional mean of `p(a*)` restricted to positions where
    /// the raw advantage `A = z − vBaseline < 0`. Complement of
    /// `playedMoveProbPosAdv`. Under a working loop this *falls* from
    /// `~1/policySize` as the policy learns to place less mass on
    /// moves that led to worse-than-baseline outcomes. Combined with
    /// the `PosAdv` conditional, the two move in opposite directions
    /// — that divergence is the actual health signal, not the
    /// unconditional mean. NaN when no batch row has `A < 0`.
    let playedMoveProbNegAdv: Float

    /// Advantage summary for this batch. `advantageMean` is the batch
    /// mean of `A = z − v_baseline`; with a perfect baseline it sits
    /// near zero. `advantageStd` is the batch stdev — large values
    /// mean high-variance policy-gradient updates. `advantageMin` /
    /// `advantageMax` capture the tails. `advantageFracPositive` is
    /// the fraction of positions with A > 0 (positions where REINFORCE
    /// pushes p(a*) up); `advantageFracSmall` is the fraction with
    /// `|A| < 0.05` — "near-zero-signal" positions whose gradient
    /// contribution is tiny. Computed graph-side as scalar reductions.
    let advantageMean: Float
    let advantageStd: Float
    let advantageMin: Float
    let advantageMax: Float
    let advantageFracPositive: Float
    let advantageFracSmall: Float

    /// Per-position advantage values for this step, one float per
    /// batch row. Used by `TrainingLiveStatsBox` to maintain a rolling
    /// window of raw values for p05/p50/p95 percentile computation.
    /// Readback cost is a single `[batch, 1]` tensor — trivial against
    /// the existing per-step readback budget. Nil on the random-data
    /// sweep path (percentile view is meaningless there).
    let advantageRaw: [Float]?

    /// Mean policy loss over the batch positions where outcome z > 0.5
    /// (the position came from a winning game). Splitting the
    /// classic `policyLoss` by outcome makes the curve unambiguous:
    /// `policyLossWin` should drift negative as the network learns to
    /// favor moves played in winning games. Nil only when no batch
    /// position satisfies the predicate (rare — a batch with zero
    /// wins).
    let policyLossWin: Float?
    /// Mean policy loss over the batch positions where z < -0.5.
    /// Should drift negative as well, since the advantage-weighted
    /// CE term flips sign for losing positions: low p(a*) on a loss
    /// is rewarded ("don't repeat that move"). Nil when no batch
    /// position has a loss outcome.
    let policyLossLoss: Float?

    /// Global L2 norm of the optimizer's velocity buffer ‖v‖ AFTER
    /// the SGD update was applied this step. With Polyak momentum,
    /// the steady-state velocity-norm under independent gradients
    /// approaches roughly ‖g‖/√(1−μ²), so reading this against
    /// `gradGlobalNorm` and `momentumCoeff` gives a direct view of
    /// how much momentum is amplifying per-step updates. Watch for
    /// monotonic growth without a corresponding ‖g‖ rise — that's a
    /// runaway-velocity event, typically caused by setting μ too
    /// high relative to LR for the current loss landscape.
    let velocityNorm: Float

    /// Position-weighted mean game length (in plies) of the minibatch THIS
    /// step pulled from the replay buffer — `SamplingResult.achievedMeanGameLength`,
    /// i.e. the mean over emitted positions of each position's whole-game length.
    /// Unlike the diagnostic block above this is valid on EVERY step (the sampler
    /// tallies it on the uniform fast path too, not just stats steps), so
    /// `recordStep` folds it into a rolling mean unconditionally. NOTE: this is
    /// *position-weighted* (a 300-ply game contributes 300 rows, a 40-ply game
    /// 40), so it sits naturally above the *game-weighted* self-play mean length;
    /// it also diverges from the raw buffer composition when the length-tilt
    /// sampling constraint is active — that divergence is the signal. `.nan` on
    /// the random-data sweep path, which never samples the replay buffer.
    let sampledBatchMeanGameLength: Double
    /// Fraction of THIS step's sampled minibatch whose game ended in a draw —
    /// `achievedDrawCount / batchSize`, in [0, 1]. The post-constraint REALIZED
    /// batch draw rate, distinct from the pre-constraint buffer draw rate on the
    /// `[STATS]` `comp=` segment: with the draw-cap constraint active this is
    /// clamped below the buffer's draw share. Also position-weighted, so longer
    /// (often drawn) games are over-represented relative to the per-game
    /// self-play draw rate. Valid on every step; `.nan` on the sweep path.
    let sampledBatchDrawFraction: Double

    /// True when this step's diagnostic outputs (policy entropy, advantage
    /// stats, played-move / value-head probabilities, weight & velocity norms,
    /// non-negligible-cell counts, outcome-split policy losses) were actually
    /// computed and read back. They are gated to stats steps — on a non-stats
    /// step the trainer omits those extra graph reductions from the target
    /// list so MPSGraph never encodes them, and the corresponding fields above
    /// are `.nan` / `nil`. `recordStep` must not fold those placeholders into
    /// the rolling means. The loss components, grad-norm, and all timing fields
    /// are valid on every step. See GPU_UTILIZATION_PLAN.md (Phase 1).
    let hasDiagnostics: Bool

    /// Batch mean of the policy head's per-position mean logit (the mean
    /// over all `policySize` logits), read BEFORE the loss centers them.
    /// This is the head's shared offset: softmax cannot see it, the loss's
    /// centering gives it zero gradient, so it should hold near where it
    /// started. Steady drift means something on the loss path is not
    /// centered. Diagnostic-step only (`.nan` otherwise, like the block
    /// above); the default keeps memberwise construction that predates it
    /// compiling, and reads as "not measured".
    var policyLogitMean: Float = .nan
    /// Batch mean of the value head's per-position mean logit, before
    /// centering — the value head's shared offset, same reading as
    /// `policyLogitMean`. On a scalar-tanh head it is the raw pre-tanh
    /// logit's mean, which is not an offset and is not centered.
    var valueLogitMean: Float = .nan
    /// Batch mean of the squared raw advantage `E[A²]` (`A = z −
    /// vBaseline`), BEFORE the policy loss floors it at
    /// `ChessTrainer.advantagePowerFloor` — read back on every step, unlike
    /// the diagnostic `advantage*` block. `sqrt` of it is the RMS the
    /// normalization divides by whenever it is above the floor; below, the
    /// floor binds. Feeds `advRMS=` / `advFloored=`. The default (`.nan`,
    /// "not measured") only keeps memberwise construction that predates it
    /// compiling; the trainer always sets it.
    var advantageMeanSquare: Float = .nan
    /// Batch mean of the weight the policy loss put on the played move's
    /// cross-entropy (`max(0, A/rms)`, or 1 under `PolicyMoveCredit.uniform`)
    /// and on the negative branch (`max(0, −A/rms)`; 0 under `uniform` and
    /// with `negative_advantage_policy_loss` off). Their sum is how
    /// hard the average position pushes the policy, which differs between
    /// credit modes at one `policy_loss_weight`. Diagnostic-step only, like
    /// `policyLogitMean`.
    var policyWeightUpMean: Float = .nan
    var policyWeightDownMean: Float = .nan
    /// Per Engram branch, in configuration order: the gate α's batch mean,
    /// spread and closed / open fractions, and the contribution ratio
    /// ‖α·v‖ / ‖h‖ over squares (`EngramBranchStepStatistics`). Read back on
    /// diagnostics steps only,
    /// like the diagnostic block; nil on other steps and on a model without
    /// Engram.
    var engramBranchStatistics: [EngramBranchStepStatistics]? = nil
}

// MARK: - Sweep Result

/// Either a measured row or a row we refused to run because it would
/// have blown past the device's working-set or single-buffer caps.
/// Once a sweep skips one batch size, every larger size is also skipped
/// (memory only grows from there) so the table still has one entry per
/// requested batch size — the skipped ones just carry our estimates
/// instead of timings.
enum SweepRow: Sendable {
    case completed(SweepResult)
    case skipped(SkippedRow)

    var batchSize: Int {
        switch self {
        case .completed(let r): return r.batchSize
        case .skipped(let r): return r.batchSize
        }
    }
}

/// A batch size we declined to actually run because our footprint estimate
/// would exceed the device caps. Carries the estimate so the caller can
/// show *why* it was skipped.
struct SkippedRow: Sendable {
    let batchSize: Int
    /// Estimated total working-set bytes for one training step at this batch size.
    let estimatedBytes: UInt64
    /// Estimated size in bytes of the largest single MTLBuffer we'd allocate.
    let largestBufferBytes: UInt64
    /// Which cap we tripped (or both).
    let exceededWorkingSet: Bool
    let exceededBufferLength: Bool
}

/// Snapshot of the Metal device's memory caps. Captured once at sweep
/// start so the UI can show "here's the ceiling and how close we are".
struct MetalDeviceMemoryLimits: Sendable {
    let recommendedMaxWorkingSet: UInt64
    let currentAllocated: UInt64
    let maxBufferLength: UInt64
}

/// Cumulative CPU and GPU time for the current process at a single
/// wall-clock instant. Subtract two samples to compute %CPU / %GPU
/// over the interval between them:
///
/// ```
/// let wallS = cur.timestamp.timeIntervalSince(prev.timestamp)
/// let cpuPct = Double(cur.cpuNs - prev.cpuNs) / (wallS * 1e9) * 100
/// ```
///
/// Percentages follow the `top` / Activity Monitor convention — they
/// are relative to one core / one GPU engine, so a fully loaded
/// multi-core CPU can report well over 100%, and a multi-engine GPU
/// can too. `cpuNs` sums user + system time; `gpuNs` sums across all
/// GPU engines for this process.
struct ProcessUsageSample: Sendable {
    /// Wall-clock instant this sample was taken. Serves as the
    /// denominator when converting nanosecond counters into a
    /// percentage over an interval.
    let timestamp: Date
    /// Cumulative user + system CPU time for this process, in
    /// nanoseconds. Read from `proc_pid_rusage(RUSAGE_INFO_V4)`,
    /// which documents both fields as nanoseconds and accumulates
    /// across every thread the process has ever spawned.
    let cpuNs: UInt64
    /// Cumulative GPU execution time for this process, in
    /// nanoseconds. Read from `task_info(TASK_POWER_INFO_V2)` —
    /// `gpu_energy.task_gpu_utilisation`, which the kernel
    /// populates from each thread's `gpu_ns` counter summed
    /// across all GPU engines.
    let gpuNs: UInt64
}

/// One row of a batch-size sweep — what we measured at one fixed batch size.
struct SweepResult: Sendable {
    let batchSize: Int
    /// Wall-clock time of the very first step at this batch size. Includes
    /// MPSGraph kernel compilation; useful to see when the JIT recompiles.
    let warmupMs: Double
    /// Number of post-warmup steps timed.
    let steps: Int
    /// Wall-clock seconds for those `steps` steps.
    let elapsedSec: Double
    /// Mean per-step total wall time across the timed steps.
    let avgStepMs: Double
    /// Mean GPU run time (subset of avgStepMs) across the timed steps.
    let avgGpuMs: Double
    /// Effective per-second training throughput. The headline number — this
    /// is what the user actually wants to compare across batch sizes.
    let positionsPerSec: Double
    /// Last loss value at this batch size, for sanity checking.
    let lastLoss: Float
    /// Peak `phys_footprint` (process-wide resident memory, including
    /// everything Metal pulled into the unified-memory pool) sampled
    /// across this row's run. Sampled by the UI heartbeat ~10× per second
    /// while the row is in flight, plus once at row start and once at
    /// row end so even very fast rows get at least two readings. This is
    /// what we feed into the linear fit that predicts subsequent rows.
    let peakResidentBytes: UInt64
}

// MARK: - Continuous Training Stats

/// Aggregated stats over a continuous training run. Updated after every step.
///
/// All time-based fields measure **training wall time only** — i.e. the sum
/// of `TrainStepTiming.totalMs` across recorded steps. This excludes
/// self-play and any idle gaps between steps, so in the real-training
/// driver (which alternates play with train) these numbers reflect
/// trainer throughput rather than session wall clock. In pure-training
/// modes they're essentially identical to session elapsed.
struct TrainingRunStats: Sendable {
    var steps: Int = 0
    var totalGpuMs: Double = 0
    var totalStepMs: Double = 0
    var minStepMs: Double = .infinity
    var maxStepMs: Double = 0
    var lastTiming: TrainStepTiming?

    mutating func record(_ t: TrainStepTiming) {
        steps += 1
        totalGpuMs += t.gpuRunMs
        totalStepMs += t.totalMs
        if t.totalMs < minStepMs { minStepMs = t.totalMs }
        if t.totalMs > maxStepMs { maxStepMs = t.totalMs }
        lastTiming = t
    }

    var avgStepMs: Double { steps > 0 ? totalStepMs / Double(steps) : 0 }
    var avgGpuMs: Double { steps > 0 ? totalGpuMs / Double(steps) : 0 }
    /// Wall-clock seconds actually spent inside `trainStep` calls.
    var trainingSeconds: Double { totalStepMs / 1000 }
    /// Training throughput in steps per second of real training time.
    var stepsPerSecond: Double {
        totalStepMs > 0 ? Double(steps) * 1000 / totalStepMs : 0
    }

    /// Training throughput in positions per second of real training time,
    /// for a given batch size. Callers pass the batch size rather than
    /// storing it on the stats struct so the same type works across the
    /// random-data path, the real-data path, and any future variable-
    /// batch paths.
    func positionsPerSecond(batchSize: Int) -> Double {
        stepsPerSecond * Double(batchSize)
    }

    /// Projected wall time for one "epoch" of 250 batches, based on average step time.
    var projectedSecPer250Steps: Double { avgStepMs * 250 / 1000 }
}

// MARK: - Training Live Stats Box

/// Lock-protected holder for live training stats, shared between a
/// background training task (writer) and the UI heartbeat (reader).
///
/// Same design as `CancelBox` for the sweep: the worker calls
/// `recordStep(_:)` after each `trainStep`, which takes the lock briefly,
/// updates the running `TrainingRunStats`, and returns — no main-actor
/// hop per step. The SwiftUI `snapshotTimer` polls `snapshot()` on the
/// heartbeat and mirrors the current values into `@State`, which is what actually
/// triggers view redraws. This decouples view-update frequency from
/// training-step rate: a 20 ms/step training loop used to fire 50
/// `MainActor.run` hops per second, now it fires zero.
///
/// The rolling-loss windows live here rather than on the view so the
/// worker can maintain them without any main-actor round-trips. Policy
/// and value losses are tracked in separate windows so the UI can show
/// which head is oscillating — the value term is now a categorical
/// cross-entropy over the W/D/L head (roughly `[0, ln 3]` at
/// convergence, transiently larger while the head is learning the
/// class boundaries), so a sustained 5× swing there means genuinely
/// unstable training, while a noisy policy term alone is usually just
/// metric noise from outcome-weighted CE.
///
/// Marked `@unchecked Sendable` for the same reason as `CancelBox` and
/// `ReplayBuffer`: a private `OSAllocatedUnfairLock` serializes all
/// state mutation and snapshot reads. Every section under it is short
/// (no I/O, no GPU work), so writers (`recordStep`, `seed`,
/// `recordError`, `resetRollingWindows`) take it synchronously and the
/// training worker waits on the UI heartbeat's snapshot read at most
/// for that read's own copy, and vice-versa.
final class TrainingLiveStatsBox: @unchecked Sendable {
    private struct RollingDoubleWindow: Sendable {
        private var storage: [Double]
        private var head: Int = 0
        private var count: Int = 0
        private var sum: Double = 0

        init(limit: Int) {
            precondition(limit > 0, "Rolling window must be positive")
            self.storage = [Double](repeating: 0, count: limit)
        }

        mutating func append(_ value: Double) {
            if count < storage.count {
                storage[count] = value
                sum += value
                count += 1
                return
            }
            sum -= storage[head]
            storage[head] = value
            sum += value
            head += 1
            if head == storage.count { head = 0 }
        }

        mutating func removeAll() {
            head = 0
            count = 0
            sum = 0
        }

        var mean: Double? {
            guard count > 0 else { return nil }
            return sum / Double(count)
        }

        /// Running sum of every value currently in the window. Paired
        /// with `size` this lets callers expose exact counts for
        /// 0/1-valued windows (e.g. the per-step skip markers for the
        /// advantage-conditional played-move probabilities, where each
        /// step appends either 0 or 1 and the total is a skip count).
        var total: Double { sum }

        /// Number of values currently in the window (capped at the
        /// window limit). Useful as the denominator when presenting a
        /// skip count scoped to the live window span.
        var size: Int { count }
    }

    /// A rolling mean over the values recorded in the last `span` trainer
    /// steps, counted back from the step of the newest value.
    ///
    /// For a metric that is not produced on every step. `RollingDoubleWindow`
    /// counts entries, which spans `limit` trainer steps only for a value
    /// appended on every step: the KL probe reports once per
    /// `kl_probe_interval` steps, so a 512-entry window held 512 probes —
    /// 51,200 trainer steps at the default interval of 100 — and the KL mean
    /// lagged the per-step loss and gNorm windows by two orders of magnitude.
    /// Counting back from the newest value rather than from the current step
    /// keeps the latest probe in the mean between probes even when the
    /// interval is longer than the span, so `[STATS]` `kl=` and the KL charts
    /// do not blank out between two probes.
    private struct StepSpanDoubleWindow: Sendable {
        private struct Entry: Sendable {
            let step: Int
            let value: Double
        }

        private let span: Int
        /// Oldest first; steps strictly increasing.
        private var entries: [Entry] = []

        init(span: Int) {
            precondition(span > 0, "Rolling window must be positive")
            self.span = span
        }

        /// Append `value`, recorded at trainer step `step`, and drop every
        /// value from before the `span` steps ending at it.
        ///
        /// Steps must strictly increase between resets. The trainer clock goes
        /// back only at a promotion's rewind, and that path clears the windows
        /// (`resetRollingWindows`) before the next step records; a step at or
        /// before the newest one means that ordering broke, and pruning by step
        /// would then keep or drop the wrong values.
        mutating func append(_ value: Double, atTrainerStep step: Int) {
            if let newest = entries.last {
                precondition(
                    step > newest.step,
                    "StepSpanDoubleWindow: step \(step) is not after the newest value's step \(newest.step); "
                        + "a trainer-clock rewind must reset the rolling windows first"
                )
            }
            entries.append(Entry(step: step, value: value))
            let oldestKeptStep = step - span + 1
            if let firstKept = entries.firstIndex(where: { $0.step >= oldestKeptStep }), firstKept > 0 {
                entries.removeFirst(firstKept)
            }
        }

        mutating func removeAll() {
            entries.removeAll(keepingCapacity: true)
        }

        /// Summed on read rather than kept as a running sum: at most `span`
        /// entries, and no rounding accumulates as values leave the window.
        var mean: Double? {
            guard !entries.isEmpty else { return nil }
            return entries.reduce(0.0) { $0 + $1.value } / Double(entries.count)
        }
    }

    /// Immutable snapshot the UI reads. All fields are value types so
    /// the snapshot is independent of further worker writes.
    struct Snapshot: Sendable {
        let stats: TrainingRunStats
        let lastTiming: TrainStepTiming?
        let rollingPolicyLoss: Double?
        let rollingValueLoss: Double?
        let rollingPolicyEntropy: Double?
        let rollingIllegalMassPenalty: Double?
        let rollingPolicyNonNegCount: Double?
        let rollingPolicyNonNegIllegalCount: Double?
        let rollingGradGlobalNorm: Double?
        let rollingValueMean: Double?
        let rollingValueAbsMean: Double?
        /// Rolling-window means of the value head's softmax W/D/L
        /// probabilities (`TrainStepTiming.valueProbWin/Draw/Loss`).
        /// They sum to ≈1. `rollingValueProbDraw → 1.0` is the new
        /// representation's "everything is a draw" collapse — surfaced
        /// on `[STATS]` as `pW=/pD=/pL=`.
        let rollingValueProbWin: Double?
        let rollingValueProbDraw: Double?
        let rollingValueProbLoss: Double?
        /// Rolling-window mean of `TrainStepTiming.policyHeadWeightNorm`.
        /// Growing over a long run alongside extreme logit concentration
        /// signals weight decay is too weak for the current learning rate.
        let rollingPolicyHeadWeightNorm: Double?
        /// Rolling-window mean of `TrainStepTiming.policyLogitAbsMax`.
        /// Batch-averaged magnitude of the largest raw logit — rises
        /// before entropy collapses, so a sharper pre-saturation signal.
        let rollingPolicyLogitAbsMax: Double?
        /// Rolling-window means of `TrainStepTiming.policyLogitMean` /
        /// `valueLogitMean` — each head's shared logit offset, read before
        /// the loss centers it. Should hold steady; drift is the signature of
        /// an uncentered loss term.
        let rollingPolicyLogitMean: Double?
        let rollingValueLogitMean: Double?
        /// Rolling-window mean of `TrainStepTiming.playedMoveProb`.
        /// Coarse action-index probe — see the field's docstring for why
        /// the unconditional mean is directionally ambiguous under the
        /// advantage-normalized policy loss.
        let rollingPlayedMoveProb: Double?
        /// Rolling-window means of the advantage-conditional played-move
        /// probabilities. `Pos` should rise and `Neg` should fall under
        /// a working loop; both staying flat near `1/policySize` is the
        /// action-index-mismatch signature.
        let rollingPlayedMoveProbPosAdv: Double?
        let rollingPlayedMoveProbNegAdv: Double?
        /// Count of steps in the current rolling window that skipped
        /// the respective conditional mean because the batch had zero
        /// positions on that side of the advantage sign (pure 0/0 →
        /// NaN). Readers should interpret the rolling conditional means
        /// as averages over `rollingPlayedMoveCondWindowSize − skipped`
        /// samples rather than the full window. Zero before any
        /// training steps have been observed — there is no "unknown"
        /// state for a skip counter.
        let rollingPlayedMoveProbPosAdvSkipped: Int
        let rollingPlayedMoveProbNegAdvSkipped: Int
        /// Total step count the skip counters are scoped to — the
        /// denominator for the "skipped K of N" presentation. Equals
        /// `min(stepsSinceReset, rollingWindow)`. Shared across the
        /// two sign-conditional skip counters since they advance in
        /// lockstep (every step appends to both). Zero before any
        /// training step has been observed.
        let rollingPlayedMoveCondWindowSize: Int
        /// Rolling-window mean of the advantage distribution
        /// summaries. `advMean` near zero and a stable `advStd` is
        /// the expected signature of a working baseline.
        let rollingAdvMean: Double?
        let rollingAdvStd: Double?
        let rollingAdvMin: Double?
        let rollingAdvMax: Double?
        let rollingAdvFracPositive: Double?
        let rollingAdvFracSmall: Double?
        /// Percentiles (p05, p50, p95) of raw per-position advantage
        /// values over the rolling window of recent training steps.
        /// Each call to `snapshot()` copies out the raw-value ring
        /// (~ window × batch floats), sorts, and reads the percentile
        /// positions. Nil while the ring is empty.
        let advantageP05: Double?
        let advantageP50: Double?
        let advantageP95: Double?
        /// Rolling-window mean policy loss restricted to win-outcome
        /// batch positions (z > 0.5). Pairs with `rollingPolicyLossLoss`
        /// to disambiguate the standard `rollingPolicyLoss` curve.
        let rollingPolicyLossWin: Double?
        /// Rolling-window mean policy loss restricted to loss-outcome
        /// batch positions (z < -0.5).
        let rollingPolicyLossLoss: Double?
        /// Rolling-window mean of `TrainStepTiming.velocityNorm` —
        /// post-update velocity-buffer L2 norm over the recent window.
        /// Surfaced on the `[STATS]` line as `vNorm=…` next to `gNorm=`
        /// so velocity-vs-gradient magnitude can be compared at a
        /// glance when raising μ. Nil before any step has executed.
        let rollingVelocityNorm: Double?
        /// Rolling-window means of the per-step policy KL and its across-batch
        /// spread (`TrainStepTiming.klMean` / `klStdDev`), in nats.
        ///
        /// Windowed over trainer steps, not probes: the last `rollingWindow`
        /// trainer steps — the span the per-step windows (losses, gNorm) cover —
        /// counted back from the newest probe's step. The mean therefore holds
        /// about `rollingWindow / kl_probe_interval` probes, and only the newest
        /// one when the interval is longer than the window. `nil` until a probe
        /// has reported since the box was made or its windows were last reset,
        /// so always `nil` with the probe disabled from the start.
        let rollingKLMean: Double?
        let rollingKLStdDev: Double?
        /// Rolling-window means of the sampled-minibatch composition —
        /// `TrainStepTiming.sampledBatchMeanGameLength` (position-weighted mean
        /// game length, plies) and `…DrawFraction` (realized post-constraint
        /// draw rate, [0,1]). Folded in on every step, so these track what the
        /// trainer is actually consuming from the replay buffer, to be plotted
        /// alongside the self-play game-length / draw-rate series. Nil before
        /// the first replay-sampled step. See the field docstrings on
        /// `TrainStepTiming` for the per-game-vs-per-position caveat.
        let rollingSampledBatchGameLength: Double?
        let rollingSampledBatchDrawFraction: Double?
        /// Rolling-window means of `TrainStepTiming` timing fields,
        /// over the last `rollingTimingWindow` steps. These intentionally
        /// shadow `TrainingRunStats.avgGpuMs` (which is cumulative across
        /// the whole session): the rolling values will track per-step
        /// degradation in real time, while the cumulative mean smears
        /// any later slowdown into the early-session average. Nil
        /// before the first step.
        let recentDataPrepMs: Double?
        let recentGpuRunMs: Double?
        let recentReadbackMs: Double?
        let recentQueueWaitMs: Double?
        let recentStepMs: Double?
        /// Number of training-step samples currently in the timing
        /// rolling window — denominator the reader should mentally
        /// divide by when interpreting the means above.
        let recentTimingSamples: Int
        let error: String?
    }

    private let lock = OSAllocatedUnfairLock()
    private var _stats = TrainingRunStats()
    private var _lastTiming: TrainStepTiming?
    private var _policyLossWindow: RollingDoubleWindow
    private var _valueLossWindow: RollingDoubleWindow
    private var _policyEntropyWindow: RollingDoubleWindow
    private var _illegalMassPenaltyWindow: RollingDoubleWindow
    private var _policyNonNegWindow: RollingDoubleWindow
    private var _policyNonNegIllegalWindow: RollingDoubleWindow
    private var _gradNormWindow: RollingDoubleWindow
    private var _valueMeanWindow: RollingDoubleWindow
    private var _valueAbsMeanWindow: RollingDoubleWindow
    private var _valueProbWinWindow: RollingDoubleWindow
    private var _valueProbDrawWindow: RollingDoubleWindow
    private var _valueProbLossWindow: RollingDoubleWindow
    private var _policyHeadWeightNormWindow: RollingDoubleWindow
    private var _policyLogitAbsMaxWindow: RollingDoubleWindow
    private var _policyLogitMeanWindow: RollingDoubleWindow
    private var _valueLogitMeanWindow: RollingDoubleWindow
    private var _playedMoveProbWindow: RollingDoubleWindow
    private var _playedMoveProbPosAdvWindow: RollingDoubleWindow
    private var _playedMoveProbNegAdvWindow: RollingDoubleWindow
    /// Per-step 0/1 skip markers for the advantage-conditional played-
    /// move probabilities. Appended on every training step — 1.0 when
    /// the conditional mean was NaN (zero batch rows on that sign of
    /// the advantage), 0.0 otherwise. `sum` of the window is the
    /// skip count in the window's span; `size` is the denominator.
    /// Having this pair lets callers surface "mean over K/N samples"
    /// rather than silently advertising the conditional mean as if
    /// it reflected every step.
    private var _playedMoveProbPosAdvSkipWindow: RollingDoubleWindow
    private var _playedMoveProbNegAdvSkipWindow: RollingDoubleWindow
    private var _advMeanWindow: RollingDoubleWindow
    private var _advStdWindow: RollingDoubleWindow
    private var _advMinWindow: RollingDoubleWindow
    private var _advMaxWindow: RollingDoubleWindow
    private var _advFracPosWindow: RollingDoubleWindow
    private var _advFracSmallWindow: RollingDoubleWindow
    private var _policyLossWinWindow: RollingDoubleWindow
    private var _policyLossLossWindow: RollingDoubleWindow
    private var _velocityNormWindow: RollingDoubleWindow
    /// KL probe windows, spanning trainer steps rather than entries — the
    /// probe reports only every `kl_probe_interval` steps
    /// (`StepSpanDoubleWindow`).
    private var _klMeanWindow: StepSpanDoubleWindow
    private var _klStdDevWindow: StepSpanDoubleWindow
    /// Realized sampled-minibatch composition windows — appended on EVERY step
    /// (not gated on `hasDiagnostics`, since the sampler tallies these on the
    /// uniform fast path too). NaN entries (the random-data sweep path) are
    /// skipped at append time so the means stay well-defined.
    private var _sampledBatchGameLengthWindow: RollingDoubleWindow
    private var _sampledBatchDrawFractionWindow: RollingDoubleWindow
    /// Rolling per-step timing windows. Sized independently of
    /// `rollingWindow` because the right horizon for "is the trainer
    /// slowing down?" is hundreds of steps, not the much smaller window
    /// the diagnostic-loss windows use. See `Self.rollingTimingWindow`.
    private var _dataPrepMsWindow: RollingDoubleWindow
    private var _gpuRunMsWindow: RollingDoubleWindow
    private var _readbackMsWindow: RollingDoubleWindow
    private var _queueWaitMsWindow: RollingDoubleWindow
    private var _stepMsWindow: RollingDoubleWindow
    /// Ring of raw per-position advantage values across the rolling
    /// window of recent steps. Capped at `advRawRingMaxCapacity`
    /// floats (see the constant for the full rationale). `snapshot()`
    /// sorts the live set for percentile extraction, and that sort
    /// runs on main via the UI heartbeat's `lock.withLock` — a larger
    /// ring was blocking main for ~150 ms per snapshot, every heartbeat
    /// tick, starving `fireCandidateProbeIfNeeded`'s MainActor hop and
    /// collapsing training throughput to ~300 moves/sec from a
    /// normal 2300 moves/sec.
    private var _advRawRing: [Float] = []
    private var _advRawRingHead: Int = 0
    private var _advRawRingFilled: Int = 0
    private var _advRawRingCapacity: Int = 0
    private var _error: String?
    private let rollingWindow: Int

    /// Hard cap on `_advRawRing` capacity in Float entries. At 32 K
    /// floats the copy + sort inside `percentiles()` runs in ~1 ms
    /// (vs. ~150 ms at the prior 2 M-entry ceiling), yet 32 K samples
    /// already pin the empirical p05/p50/p95 to within ~0.5% of the
    /// true distribution — more than tight enough for a diagnostic
    /// that's eyeballed in logs. Sized so that at the configured
    /// `TrainingBatchSize` default the ring holds
    /// `advRawRingMaxCapacity / batchSize` full batches' worth of raw
    /// advantages; at smaller batches the ring is effectively the
    /// `rollingWindow` * batchSize product anyway.
    private static let advRawRingMaxCapacity: Int = 32_768

    /// Rolling-window length for per-step timing means
    /// (`recentDataPrepMs`, `recentGpuRunMs`, etc.). The
    /// `rollingTimingWindow`-step window at typical Play-and-Train
    /// throughput (~30 steps/min on the M-series dev machine) is
    /// ~17 minutes of history — long enough to smooth
    /// out per-step jitter, short enough that a slowdown beginning at
    /// the most recent arena boundary is visible within one [STATS]
    /// emit (60 s) rather than being washed out by hours of fast
    /// early-session steps.
    static let rollingTimingWindow: Int = 512

    init(rollingWindow: Int) {
        precondition(rollingWindow > 0, "Rolling window must be positive")
        self.rollingWindow = rollingWindow
        self._policyLossWindow = RollingDoubleWindow(limit: rollingWindow)
        self._valueLossWindow = RollingDoubleWindow(limit: rollingWindow)
        self._policyEntropyWindow = RollingDoubleWindow(limit: rollingWindow)
        self._illegalMassPenaltyWindow = RollingDoubleWindow(limit: rollingWindow)
        self._policyNonNegWindow = RollingDoubleWindow(limit: rollingWindow)
        self._policyNonNegIllegalWindow = RollingDoubleWindow(limit: rollingWindow)
        self._gradNormWindow = RollingDoubleWindow(limit: rollingWindow)
        self._valueMeanWindow = RollingDoubleWindow(limit: rollingWindow)
        self._valueAbsMeanWindow = RollingDoubleWindow(limit: rollingWindow)
        self._valueProbWinWindow = RollingDoubleWindow(limit: rollingWindow)
        self._valueProbDrawWindow = RollingDoubleWindow(limit: rollingWindow)
        self._valueProbLossWindow = RollingDoubleWindow(limit: rollingWindow)
        self._policyHeadWeightNormWindow = RollingDoubleWindow(limit: rollingWindow)
        self._policyLogitAbsMaxWindow = RollingDoubleWindow(limit: rollingWindow)
        self._policyLogitMeanWindow = RollingDoubleWindow(limit: rollingWindow)
        self._valueLogitMeanWindow = RollingDoubleWindow(limit: rollingWindow)
        self._playedMoveProbWindow = RollingDoubleWindow(limit: rollingWindow)
        self._playedMoveProbPosAdvWindow = RollingDoubleWindow(limit: rollingWindow)
        self._playedMoveProbNegAdvWindow = RollingDoubleWindow(limit: rollingWindow)
        self._playedMoveProbPosAdvSkipWindow = RollingDoubleWindow(limit: rollingWindow)
        self._playedMoveProbNegAdvSkipWindow = RollingDoubleWindow(limit: rollingWindow)
        self._advMeanWindow = RollingDoubleWindow(limit: rollingWindow)
        self._advStdWindow = RollingDoubleWindow(limit: rollingWindow)
        self._advMinWindow = RollingDoubleWindow(limit: rollingWindow)
        self._advMaxWindow = RollingDoubleWindow(limit: rollingWindow)
        self._advFracPosWindow = RollingDoubleWindow(limit: rollingWindow)
        self._advFracSmallWindow = RollingDoubleWindow(limit: rollingWindow)
        self._policyLossWinWindow = RollingDoubleWindow(limit: rollingWindow)
        self._policyLossLossWindow = RollingDoubleWindow(limit: rollingWindow)
        self._velocityNormWindow = RollingDoubleWindow(limit: rollingWindow)
        self._klMeanWindow = StepSpanDoubleWindow(span: rollingWindow)
        self._klStdDevWindow = StepSpanDoubleWindow(span: rollingWindow)
        self._sampledBatchGameLengthWindow = RollingDoubleWindow(limit: rollingWindow)
        self._sampledBatchDrawFractionWindow = RollingDoubleWindow(limit: rollingWindow)
        self._dataPrepMsWindow = RollingDoubleWindow(limit: Self.rollingTimingWindow)
        self._gpuRunMsWindow = RollingDoubleWindow(limit: Self.rollingTimingWindow)
        self._readbackMsWindow = RollingDoubleWindow(limit: Self.rollingTimingWindow)
        self._queueWaitMsWindow = RollingDoubleWindow(limit: Self.rollingTimingWindow)
        self._stepMsWindow = RollingDoubleWindow(limit: Self.rollingTimingWindow)
    }

    /// Seed the stats with values from a resumed session so the
    /// step counter and other totals don't restart from zero.
    func seed(_ stats: TrainingRunStats) {
        lock.withLock {
            self._stats = stats
        }
    }

    /// Rewind or reseed the cumulative step counter without touching
    /// timing/error fields. Used after arena promotion when the
    /// trainer weights are restored to the arena-start snapshot, so
    /// future checkpoint state stays aligned with
    /// `ChessTrainer.completedTrainSteps`.
    func setStepCount(_ steps: Int) {
        lock.withLock {
            self._stats.steps = max(0, steps)
        }
    }

    /// Record one completed training step. Called from the background
    /// training task. The lock acquisition is sub-microsecond and the
    /// rolling-window bookkeeping runs synchronously under it; the UI
    /// heartbeat's `snapshot()` read takes the same lock briefly.
    func recordStep(_ timing: TrainStepTiming) {
        lock.withLock {
            self._stats.record(timing)
            // Loss components, grad-norm, and the per-step timing windows are
            // valid on EVERY step — they're weight-update-path outputs (or pure
            // timing), always read back. Append them unconditionally.
            self._policyLossWindow.append(Double(timing.policyLoss))
            self._valueLossWindow.append(Double(timing.valueLoss))
            self._illegalMassPenaltyWindow.append(Double(timing.illegalMassPenalty))
            self._gradNormWindow.append(Double(timing.gradGlobalNorm))
            self._dataPrepMsWindow.append(timing.dataPrepMs)
            self._gpuRunMsWindow.append(timing.gpuRunMs)
            self._readbackMsWindow.append(timing.readbackMs)
            self._queueWaitMsWindow.append(timing.queueWaitMs)
            self._stepMsWindow.append(timing.totalMs)

            // Sampled-batch composition — valid on EVERY step (the replay
            // sampler tallies it on the uniform fast path too), so it lives
            // here in the unconditional block rather than under the
            // `hasDiagnostics` gate. NaN-guarded for the random-data sweep
            // path, which never samples the buffer.
            if timing.sampledBatchMeanGameLength.isFinite {
                self._sampledBatchGameLengthWindow.append(timing.sampledBatchMeanGameLength)
            }
            if timing.sampledBatchDrawFraction.isFinite {
                self._sampledBatchDrawFractionWindow.append(timing.sampledBatchDrawFraction)
            }

            // The KL probe's results, on the steps that carry them. Not
            // gated on `hasDiagnostics`: the probe runs when the completed
            // step count is a multiple of `kl_probe_interval` (trainer steps
            // 1, 101, 201, …) and diagnostics on multiples of
            // `batch_stats_interval` (default 10), so under the defaults the
            // two never coincide — gated, every probe value, step 1's
            // included, was dropped and the KL charts stayed blank. A step
            // without a probe carries nil, and so does a probe that failed:
            // the trainer throws on a non-finite readback, logs
            // `[KL-PROBE] skipped this step` and reports nil. Neither is
            // appended, so a sparse metric never looks dense. No producer
            // hands over a non-finite value today; the `isFinite` checks keep
            // one that did from poisoning the mean. Each value is filed under
            // the completed-step count (`_stats.steps`, already advanced by
            // `record` above), since the KL windows span trainer steps, not
            // probes.
            if let klMean = timing.klMean, klMean.isFinite {
                self._klMeanWindow.append(klMean, atTrainerStep: self._stats.steps)
            }
            if let klStdDev = timing.klStdDev, klStdDev.isFinite {
                self._klStdDevWindow.append(klStdDev, atTrainerStep: self._stats.steps)
            }

            // The diagnostic reductions are computed only on stats steps
            // (`hasDiagnostics`); non-stats steps carry `.nan` / `nil`
            // placeholders that must not enter the rolling means. `_lastTiming`
            // — the source for the "Last Step" UI readout — is also updated only
            // here so it never surfaces a NaN entropy/advantage.
            guard timing.hasDiagnostics else { return }
            self._lastTiming = timing
            self._policyEntropyWindow.append(Double(timing.policyEntropy))
            self._policyNonNegWindow.append(Double(timing.policyNonNegligibleCount))
            self._policyNonNegIllegalWindow.append(Double(timing.policyNonNegligibleIllegalCount))
            self._valueMeanWindow.append(Double(timing.valueMean))
            self._valueAbsMeanWindow.append(Double(timing.valueAbsMean))
            self._valueProbWinWindow.append(Double(timing.valueProbWin))
            self._valueProbDrawWindow.append(Double(timing.valueProbDraw))
            self._valueProbLossWindow.append(Double(timing.valueProbLoss))
            self._policyHeadWeightNormWindow.append(Double(timing.policyHeadWeightNorm))
            self._policyLogitAbsMaxWindow.append(Double(timing.policyLogitAbsMax))
            self._policyLogitMeanWindow.append(Double(timing.policyLogitMean))
            self._valueLogitMeanWindow.append(Double(timing.valueLogitMean))
            self._playedMoveProbWindow.append(Double(timing.playedMoveProb))
            // NaN protection: the conditional means are NaN when the
            // batch has zero positions on one side of the sign — skip
            // those entries so the rolling mean stays well-defined.
            // The parallel `…SkipWindow` ring is appended on every stats
            // step (1.0 on skip, 0.0 on contribution) so consumers can
            // present the conditional mean as "mean over K/N samples"
            // rather than silently losing the skipped-batch count.
            if timing.playedMoveProbPosAdv.isFinite {
                self._playedMoveProbPosAdvWindow.append(Double(timing.playedMoveProbPosAdv))
                self._playedMoveProbPosAdvSkipWindow.append(0.0)
            } else {
                self._playedMoveProbPosAdvSkipWindow.append(1.0)
            }
            if timing.playedMoveProbNegAdv.isFinite {
                self._playedMoveProbNegAdvWindow.append(Double(timing.playedMoveProbNegAdv))
                self._playedMoveProbNegAdvSkipWindow.append(0.0)
            } else {
                self._playedMoveProbNegAdvSkipWindow.append(1.0)
            }
            self._advMeanWindow.append(Double(timing.advantageMean))
            self._advStdWindow.append(Double(timing.advantageStd))
            self._advMinWindow.append(Double(timing.advantageMin))
            self._advMaxWindow.append(Double(timing.advantageMax))
            self._advFracPosWindow.append(Double(timing.advantageFracPositive))
            self._advFracSmallWindow.append(Double(timing.advantageFracSmall))
            // Outcome-partitioned policy losses — appended only when
            // finite. The graph emits NaN for batches with zero
            // win/loss positions; skipping NaN means the rolling mean
            // stays well-defined rather than getting poisoned.
            if let pwin = timing.policyLossWin, pwin.isFinite {
                self._policyLossWinWindow.append(Double(pwin))
            }
            if let plos = timing.policyLossLoss, plos.isFinite {
                self._policyLossLossWindow.append(Double(plos))
            }
            if timing.velocityNorm.isFinite {
                self._velocityNormWindow.append(Double(timing.velocityNorm))
            }
            if let raw = timing.advantageRaw, !raw.isEmpty {
                self.pushAdvRaw(raw)
            }
        }
    }

    /// Push a batch's raw advantage values into the percentile ring.
    /// Called from within `recordStep`'s `lock.withLock` closure, so
    /// no additional serialization is needed. Capacity is grown on
    /// first use (and whenever `rollingWindow * batchSize` changes)
    /// to avoid reallocating in steady state.
    private func pushAdvRaw(_ batch: [Float]) {
        let desiredCapacity = min(
            self.rollingWindow * batch.count,
            Self.advRawRingMaxCapacity
        )
        if self._advRawRing.count != desiredCapacity {
            // First push (or batch-size change) — resize. Losing any
            // currently-held samples is fine since they were collected
            // under a different batch size and would otherwise skew
            // the distribution weighting.
            self._advRawRing = [Float](repeating: 0, count: desiredCapacity)
            self._advRawRingCapacity = desiredCapacity
            self._advRawRingHead = 0
            self._advRawRingFilled = 0
        }
        guard self._advRawRingCapacity > 0 else { return }
        for value in batch {
            self._advRawRing[self._advRawRingHead] = value
            self._advRawRingHead += 1
            if self._advRawRingHead >= self._advRawRingCapacity {
                self._advRawRingHead = 0
            }
            if self._advRawRingFilled < self._advRawRingCapacity {
                self._advRawRingFilled += 1
            }
        }
    }

    /// Record a terminal training error. Also called from the worker.
    /// The first error wins — subsequent calls are ignored so a
    /// follow-on error doesn't clobber the original cause.
    func recordError(_ message: String) {
        lock.withLock {
            if self._error == nil { self._error = message }
        }
    }

    /// Clear the rolling diagnostic windows while keeping cumulative
    /// training stats and the most recent error intact. Used after a
    /// promotion so post-promotion alarms and charts reflect the new
    /// aligned trainer/champion regime instead of inheriting the
    /// pre-promotion averages.
    func resetRollingWindows() {
        lock.withLock {
            self._lastTiming = nil
            self._policyLossWindow.removeAll()
            self._valueLossWindow.removeAll()
            self._policyEntropyWindow.removeAll()
            self._illegalMassPenaltyWindow.removeAll()
            self._policyNonNegWindow.removeAll()
            self._policyNonNegIllegalWindow.removeAll()
            self._gradNormWindow.removeAll()
            self._valueMeanWindow.removeAll()
            self._valueAbsMeanWindow.removeAll()
            self._valueProbWinWindow.removeAll()
            self._valueProbDrawWindow.removeAll()
            self._valueProbLossWindow.removeAll()
            self._policyHeadWeightNormWindow.removeAll()
            self._policyLogitAbsMaxWindow.removeAll()
            self._policyLogitMeanWindow.removeAll()
            self._valueLogitMeanWindow.removeAll()
            self._playedMoveProbWindow.removeAll()
            self._playedMoveProbPosAdvWindow.removeAll()
            self._playedMoveProbNegAdvWindow.removeAll()
            self._playedMoveProbPosAdvSkipWindow.removeAll()
            self._playedMoveProbNegAdvSkipWindow.removeAll()
            self._advMeanWindow.removeAll()
            self._advStdWindow.removeAll()
            self._advMinWindow.removeAll()
            self._advMaxWindow.removeAll()
            self._advFracPosWindow.removeAll()
            self._advFracSmallWindow.removeAll()
            self._policyLossWinWindow.removeAll()
            self._policyLossLossWindow.removeAll()
            self._velocityNormWindow.removeAll()
            self._klMeanWindow.removeAll()
            self._klStdDevWindow.removeAll()
            self._sampledBatchGameLengthWindow.removeAll()
            self._sampledBatchDrawFractionWindow.removeAll()
            self._dataPrepMsWindow.removeAll()
            self._gpuRunMsWindow.removeAll()
            self._readbackMsWindow.removeAll()
            self._queueWaitMsWindow.removeAll()
            self._stepMsWindow.removeAll()
            self._advRawRingHead = 0
            self._advRawRingFilled = 0
            // Keep _advRawRing capacity allocated — next push reuses it.
        }
    }

    /// Gets a snapshot of live stats
    func snapshot() async -> Snapshot {
        await withCheckedContinuation { (cont: CheckedContinuation<Snapshot, Never>) in
            DispatchQueue.global(qos: .default).async {
                cont.resume(returning: self.snapshot())
            }
        }
    }

    /// Snapshot all fields atomically for the UI poller.
    func snapshot() -> Snapshot {
        lock.withLock {
            let rollingPolicy = _policyLossWindow.mean
            let rollingValue = _valueLossWindow.mean
            let rollingEntropy = _policyEntropyWindow.mean
            let rollingIllegalPenalty = _illegalMassPenaltyWindow.mean
            let rollingNonNeg = _policyNonNegWindow.mean
            let rollingNonNegIllegal = _policyNonNegIllegalWindow.mean
            let rollingGradNorm = _gradNormWindow.mean
            let rollingVMean = _valueMeanWindow.mean
            let rollingVAbs = _valueAbsMeanWindow.mean
            let rollingVProbWin = _valueProbWinWindow.mean
            let rollingVProbDraw = _valueProbDrawWindow.mean
            let rollingVProbLoss = _valueProbLossWindow.mean
            let rollingPolicyHeadWNorm = _policyHeadWeightNormWindow.mean
            let rollingPLogitAbsMax = _policyLogitAbsMaxWindow.mean
            let rollingPLogitMean = _policyLogitMeanWindow.mean
            let rollingVLogitMean = _valueLogitMeanWindow.mean
            let rollingPlayedMoveP = _playedMoveProbWindow.mean
            let rollingPlayedMovePosAdv = _playedMoveProbPosAdvWindow.mean
            let rollingPlayedMoveNegAdv = _playedMoveProbNegAdvWindow.mean
            // Skip-window size is the same on the pos and neg rings
            // since both are appended on every step, so either one
            // can supply the shared denominator.
            let rollingCondWindowSize = _playedMoveProbPosAdvSkipWindow.size
            let rollingPlayedMovePosAdvSkipped = Int(_playedMoveProbPosAdvSkipWindow.total.rounded())
            let rollingPlayedMoveNegAdvSkipped = Int(_playedMoveProbNegAdvSkipWindow.total.rounded())
            let rollingAdvMean = _advMeanWindow.mean
            let rollingAdvStd = _advStdWindow.mean
            let rollingAdvMin = _advMinWindow.mean
            let rollingAdvMax = _advMaxWindow.mean
            let rollingAdvFracPos = _advFracPosWindow.mean
            let rollingAdvFracSmall = _advFracSmallWindow.mean
            let rollingPLossWin = _policyLossWinWindow.mean
            let rollingPLossLoss = _policyLossLossWindow.mean
            let rollingVNorm = _velocityNormWindow.mean
            let rollingKLMeanValue = _klMeanWindow.mean
            let rollingKLStdDevValue = _klStdDevWindow.mean
            let rollingSampledBatchLen = _sampledBatchGameLengthWindow.mean
            let rollingSampledBatchDraw = _sampledBatchDrawFractionWindow.mean
            let (advP05, advP50, advP95) = Self.percentiles(
                ring: _advRawRing,
                filled: _advRawRingFilled
            )
            return Snapshot(
                stats: _stats,
                lastTiming: _lastTiming,
                rollingPolicyLoss: rollingPolicy,
                rollingValueLoss: rollingValue,
                rollingPolicyEntropy: rollingEntropy,
                rollingIllegalMassPenalty: rollingIllegalPenalty,
                rollingPolicyNonNegCount: rollingNonNeg,
                rollingPolicyNonNegIllegalCount: rollingNonNegIllegal,
                rollingGradGlobalNorm: rollingGradNorm,
                rollingValueMean: rollingVMean,
                rollingValueAbsMean: rollingVAbs,
                rollingValueProbWin: rollingVProbWin,
                rollingValueProbDraw: rollingVProbDraw,
                rollingValueProbLoss: rollingVProbLoss,
                rollingPolicyHeadWeightNorm: rollingPolicyHeadWNorm,
                rollingPolicyLogitAbsMax: rollingPLogitAbsMax,
                rollingPolicyLogitMean: rollingPLogitMean,
                rollingValueLogitMean: rollingVLogitMean,
                rollingPlayedMoveProb: rollingPlayedMoveP,
                rollingPlayedMoveProbPosAdv: rollingPlayedMovePosAdv,
                rollingPlayedMoveProbNegAdv: rollingPlayedMoveNegAdv,
                rollingPlayedMoveProbPosAdvSkipped: rollingPlayedMovePosAdvSkipped,
                rollingPlayedMoveProbNegAdvSkipped: rollingPlayedMoveNegAdvSkipped,
                rollingPlayedMoveCondWindowSize: rollingCondWindowSize,
                rollingAdvMean: rollingAdvMean,
                rollingAdvStd: rollingAdvStd,
                rollingAdvMin: rollingAdvMin,
                rollingAdvMax: rollingAdvMax,
                rollingAdvFracPositive: rollingAdvFracPos,
                rollingAdvFracSmall: rollingAdvFracSmall,
                advantageP05: advP05,
                advantageP50: advP50,
                advantageP95: advP95,
                rollingPolicyLossWin: rollingPLossWin,
                rollingPolicyLossLoss: rollingPLossLoss,
                rollingVelocityNorm: rollingVNorm,
                rollingKLMean: rollingKLMeanValue,
                rollingKLStdDev: rollingKLStdDevValue,
                rollingSampledBatchGameLength: rollingSampledBatchLen,
                rollingSampledBatchDrawFraction: rollingSampledBatchDraw,
                recentDataPrepMs: _dataPrepMsWindow.mean,
                recentGpuRunMs: _gpuRunMsWindow.mean,
                recentReadbackMs: _readbackMsWindow.mean,
                recentQueueWaitMs: _queueWaitMsWindow.mean,
                recentStepMs: _stepMsWindow.mean,
                recentTimingSamples: _stepMsWindow.size,
                error: _error
            )
        }
    }

    /// Compute (p05, p50, p95) from the live portion of a raw-value
    /// ring. Sorts a copy of the first `filled` elements (so the
    /// caller's ring storage isn't reordered) and indexes by fraction.
    /// Returns (nil, nil, nil) when the ring is empty.
    private static func percentiles(
        ring: [Float],
        filled: Int
    ) -> (Double?, Double?, Double?) {
        guard filled > 0, filled <= ring.count else { return (nil, nil, nil) }
        var sorted = Array(ring.prefix(filled))
        sorted.sort()
        let n = sorted.count
        func pct(_ p: Double) -> Double {
            let idx = Int((p * Double(n - 1)).rounded())
            return Double(sorted[max(0, min(n - 1, idx))])
        }
        return (pct(0.05), pct(0.50), pct(0.95))
    }
}

// MARK: - Chess Trainer

/// Builds a separate training-mode copy of the chess network and runs
/// benchmark training steps against it. The trainer owns its own
/// ChessNetwork instance (with `bnMode = .training`), distinct from the
/// inference network used by Play Game / Forward Pass — that way the
/// inference network keeps its frozen-stats BN for fast play, while the
/// trainer measures realistic training-step costs through batch-stats BN
/// and the full backward graph.
///
/// Repeated trainStep() calls actually update the trainer's internal
/// weights via SGD (this is how we verified the training pipeline is
/// mechanically correct: random data, random labels, but loss still drops).
///
/// Marked @unchecked Sendable for the same reason as ChessNetwork — Metal
/// objects aren't Sendable but access is serialized externally (UI gates
/// training and inference to never overlap).
final class ChessTrainer: @unchecked Sendable {

    // MARK: Configuration

    /// Fallback cadence (in training steps) for computing the graph diagnostic
    /// reductions when `batchStatsInterval` is 0 ([BATCH-STATS] disabled). The
    /// diagnostics feed the [STATS] line and the entropy / draw-collapse alarms
    /// — not just [BATCH-STATS] — so they must keep flowing regardless of the
    /// batch-stats setting. See GPU_UTILIZATION_PLAN.md (Phase 1).
    static let diagnosticsFallbackInterval = 10

    /// The diagnostics cadence for a `batchStatsInterval`: the interval
    /// itself, or `diagnosticsFallbackInterval` when it is 0.
    static func diagnosticsInterval(batchStatsInterval: Int) -> Int {
        batchStatsInterval > 0 ? batchStatsInterval : diagnosticsFallbackInterval
    }

    /// Whether trainer step `trainerStep` runs the diagnostic reductions: a
    /// multiple of the diagnostics interval, or a fixed step-line step
    /// (`TrainingStepLineSchedule.isFixedLineStep`). The second term is what
    /// makes every step line after a segment's first carry diagnostics for
    /// any `batch_stats_interval` (one that does not divide 50 included); at
    /// the default interval 10, and at 0 (fallback 10), every fixed line step
    /// is already a multiple of 10, so the set of diagnostic steps is
    /// unchanged. A function of the trainer step only — never of where a
    /// process started — so a resumed run and the uninterrupted run run the
    /// same graph on every step.
    static func isDiagnosticsStep(trainerStep: Int, batchStatsInterval: Int) -> Bool {
        trainerStep % diagnosticsInterval(batchStatsInterval: batchStatsInterval) == 0
            || TrainingStepLineSchedule.isFixedLineStep(trainerStep: trainerStep)
    }

    /// Whether trainer step `trainerStep` collects batch metadata and
    /// computes the batch-stats summary: never when `batchStatsInterval` is
    /// 0, else a multiple of it or a fixed step-line step, so the
    /// `[BATCH-STATS]` line that rides the step line has this step's own
    /// summary. The sampler draws the same positions either way (the
    /// metadata pointers are only copied into), so this changes no draw.
    static func isBatchStatsStep(trainerStep: Int, batchStatsInterval: Int) -> Bool {
        batchStatsInterval > 0
            && (trainerStep % batchStatsInterval == 0
                || TrainingStepLineSchedule.isFixedLineStep(trainerStep: trainerStep))
    }

    /// Whether trainer step `trainerStep` computes the `[DYNAMICS]` sums on
    /// its own: every fixed step-line step (`TrainingStepLineSchedule`), the
    /// lines every path writes whatever its clock does. The segment's first
    /// line and the time-based lines are sampled on a line writer's request
    /// (`requestDynamicsSample`).
    static func isDynamicsSampleStep(trainerStep: Int) -> Bool {
        TrainingStepLineSchedule.isFixedLineStep(trainerStep: trainerStep)
    }

    /// Default per-head loss coefficients in `total_loss =
    /// valueLossWeight · valueLoss + policyLossWeight · policyLoss
    /// − entropyCoeff · policyEntropy
    /// + illegalMassWeight · illegalMassPenalty`. AlphaZero canonical is
    /// 1.0 / 1.0 (both heads weighted equally); Lc0 / KataGo expose
    /// these as `policy_loss_weight` / `value_loss_weight` and tune
    /// the ratio per training stage.
    ///
    /// Note: this engine's policy loss is REINFORCE on the played
    /// move over a `policySize`-way softmax, so its raw gradient is
    /// naturally weaker than the value head's (z−v)². If the policy
    /// head is starving for signal early, raise `policyLossWeight`
    /// (or lower `valueLossWeight`) — the prior `K=5` default did
    /// the former implicitly. Read from the declared training parameters.
    static let policyLossWeightDefault: Float = Float(PolicyLossWeight.declaredDefault)
    static let valueLossWeightDefault: Float = Float(ValueLossWeight.declaredDefault)

    /// The floor under the policy-gradient advantage's batch mean square
    /// (`E[A²]`, `A = z − vBaseline`) in the policy loss's RMS normalization:
    /// the advantage is divided by `sqrt(max(E[A²], floor) + 1e-6)`, so the
    /// divisor never falls below an RMS of 0.2. Without it a homogeneous
    /// batch (all draws against a confident draw baseline) would divide by a
    /// near-zero RMS and blow its tiny advantages up to unit power — a huge
    /// policy gradient from no real signal. Below the floor the policy
    /// gradient instead scales with the batch's own advantage power. The one
    /// definition: the training graph's constant and the step lines'
    /// `advFloored=` count (`AdvantagePowerStepLog`) both read it.
    static let advantagePowerFloor: Double = 0.04

    /// The ε under the square root of the advantage's RMS normalization:
    /// `A / sqrt(max(E[A²], advantagePowerFloor) + ε)`. One constant for the
    /// training graph and B6's audit (`NegativeAdvantageAudit`), which
    /// recomputes the normalization on the CPU.
    static let advantageNormEpsilon: Double = 1e-6

    /// The draw-penalty rewrite of a batch's outcomes: every draw (`z` exactly
    /// 0.0) becomes `−drawPenalty` when the penalty is positive. The training
    /// step's one rewrite, shared with B6's audit so the audit's advantage is
    /// the step's.
    static func applyDrawPenalty(_ drawPenalty: Float, to zs: UnsafeMutablePointer<Float>, count: Int) {
        guard drawPenalty > 0 else { return }
        let penalty = -drawPenalty
        for i in 0..<count where zs[i] == 0.0 {
            zs[i] = penalty
        }
    }

    var learningRate: Float
    /// Base batch size at which `learningRate` and `weightDecayC`
    /// are taken as-is when sqrt-batch scaling is enabled. A step
    /// with `batchSize == sqrtScaleBaseBatchSize` multiplies each
    /// scaled value by exactly 1.0, so 4096 is the no-op pivot and
    /// the UI-displayed values are the "base" values at that pivot.
    /// Smaller batches scale down by `sqrt(batchSize/4096)` and
    /// larger batches scale up by the same rule — the standard
    /// Adam-family LR rule that preserves effective per-sample
    /// update magnitude across batch-size changes.
    static let sqrtScaleBaseBatchSize: Int = 4096
    /// When true, `learningRate` as fed to the optimizer each step
    /// is `learningRate * sqrt(batchSize / sqrtScaleBaseBatchSize)`.
    /// When false, LR is fed verbatim. The property itself always
    /// stores the user-facing base value regardless of this flag —
    /// scaling is applied at write time, never persisted back. Live-
    /// editable; a flip takes effect on the next training step.
    ///
    /// Weight decay is intentionally NOT sqrt-scaled: the standard
    /// AdamW convention is to scale LR with batch size and keep
    /// weight decay fixed at the user-configured value. Scaling
    /// both would compound to a linear-in-batch effect on the
    /// combined `lr × wd` decay term per step, which is not the
    /// Adam-family rule the user asked for.
    var sqrtBatchScalingForLR: Bool
    /// Linear warmup length for the learning rate. The LR fed to
    /// the optimizer each step is multiplied by
    /// `min(1, completedTrainSteps / lrWarmupSteps)` — so step 0
    /// uses zero LR (pure warmup) and step `lrWarmupSteps` (and
    /// later) uses the full configured LR. Composes multiplicatively
    /// with `sqrtBatchScalingForLR`. Zero disables warmup entirely
    /// (multiplier is a constant 1.0). Live-editable; a change takes
    /// effect on the next training step and is evaluated against
    /// the current step count, so lowering it mid-session can
    /// instantly end warmup, while raising it re-engages warmup for
    /// the remaining `lrWarmupSteps - completedTrainSteps` steps.
    var lrWarmupSteps: Int
    var entropyRegularizationCoeff: Float
    /// Live weight-decay coefficient. Fed into the training graph
    /// every step via a scalar placeholder, so edits take effect on
    /// the next step without graph rebuild.
    ///
    /// The optimizer is SGD with Polyak momentum (`momentumCoeff` μ) plus
    /// decoupled (AdamW-style) weight decay: the decay is applied to the
    /// weights directly rather than folded into the gradient, so μ and
    /// `weightDecayC` tune independently (raising μ does not amplify decay).
    /// With μ=0 the velocity term vanishes and the per-step update for
    /// decay-eligible variables is
    /// `weight_new = (1 − lr·weightDecayC) · weight − lr · clipped_grad`.
    /// Decay is applied only to conv and FC weight matrices; BN gamma/beta
    /// and FC biases are excluded, matching the standard PyTorch / AdamW
    /// recipe for which params to decay.
    ///
    /// Lock-guarded (`SyncBox`): written from the main actor (the settings
    /// popover), read on the trainer queue. `buildFeeds` reads it once per
    /// step for both its consumers — the ordinary weights' decay and, with
    /// table decay on, the Engram tables' — so one step never decays the two
    /// at different coefficients.
    var weightDecayC: Float {
        get { _weightDecayC.value }
        set { _weightDecayC.value = newValue }
    }
    private let _weightDecayC: SyncBox<Float>
    /// Live channel-dropout rate (drop probability, 0 = off). Like the
    /// per-step scalar feeds above, the rate is FED per execution — through the
    /// `dropout_rate` placeholder — rather than stored in a graph variable, so
    /// each execution states its own: the training step binds the live buffer,
    /// and every other consumer of a training-mode graph (value baseline, BN
    /// warmup, batched/single inference) binds a preallocated zero, at which the
    /// dropout node is an exact identity. The feed requirement that implies is
    /// satisfied centrally at three sites, not at every run site — see
    /// `ChessNetwork.dropoutRateFeedPlaceholder` for why a variable could not
    /// work here (it let the value baseline read the training step's mask).
    ///
    /// Setting this property stores the clamped value synchronously and rewrites
    /// the live buffer's bytes on `executionQueue`. There is no `graph.run` and
    /// no `weightAccessLock` involved: that lock only ever serialized
    /// graph.run-against-graph.run, and the buffer write was outside it even
    /// before. The `executionQueue` hop is what makes the write safe —
    /// `runPreparedStep` holds that queue across encode → commit →
    /// waitUntilCompleted, so a write can only land strictly before an encode or
    /// strictly after GPU completion, never while the GPU is reading the buffer.
    /// If the pipelining plan ever stops waiting (GPU_UTILIZATION_PLAN Phase 3,
    /// Increment 2 — keeping N command buffers in flight), that guarantee dies
    /// and this buffer needs double-buffering or a completion-gated write.
    ///
    /// Reads return the last value pushed. Clamped to the parameter's
    /// [0, 0.95] range defensively — a rate of 1.0 would divide by zero in
    /// the inverted-dropout scale.
    var dropoutRate: Float {
        get { _dropoutRate.value }
        set { pushDropoutRateToGraph(newValue) }
    }
    private let _dropoutRate = SyncBox<Float>(0)
    /// True once a training step has bound the LIVE dropout-rate buffer (as
    /// opposed to the preallocated zero every other consumer binds). Nil until
    /// the first step runs on a graph that has dropout scaffolding.
    ///
    /// Internal purely so `DropoutGraphWiringTests` can assert it — the same
    /// carve-out `readMasterValues()` documents. See the write site in
    /// `runPreparedStep` for why no other test can observe this.
    var lastStepBoundLiveDropoutRate: Bool? { _lastStepBoundLiveDropoutRate.value }
    private let _lastStepBoundLiveDropoutRate = SyncBox<Bool?>(nil)
    /// Live gradient-clip max norm. Fed via scalar placeholder each
    /// step. If the L2 norm of the concatenated gradient vector over every
    /// trainable variable exceeds it, every gradient is scaled by
    /// `maxNorm / globalNorm`, capping the effective step against
    /// single-step blowups; under heavy policy-collapse pressure the natural
    /// norm can far exceed it, which is why it is live-tunable.
    ///
    /// Lock-guarded (`SyncBox`), like `weightDecayC`: written from the main
    /// actor, read on the trainer queue. Each step reads it once and uses
    /// that one value for its cap decision and its feed.
    var gradClipMaxNorm: Float {
        get { _gradClipMaxNorm.value }
        set { _gradClipMaxNorm.value = newValue }
    }
    private let _gradClipMaxNorm: SyncBox<Float>
    /// Live relative gradient-cap settings (mode, k, N, W, floor), written
    /// from the main actor (through `TrainerHyperparameters.apply(to:)`) and
    /// read once per real-data step on `executionQueue` when the step's cap
    /// is decided, so an edit takes effect on the next step. A `SyncBox`
    /// for the same reason as `lrMomentumCycle`: a multi-field struct in a
    /// bare `var` could tear across the main/off-main boundary and feed a
    /// step a half-applied (k, N, W) combination. The step validates the
    /// settings it read (W ≤ N) and throws on a bad pair.
    private let _relativeGradientCap: SyncBox<RelativeGradientCapSettings>
    var relativeGradientCap: RelativeGradientCapSettings {
        get { _relativeGradientCap.value }
        set { _relativeGradientCap.value = newValue }
    }
    /// Every real-data step's pre-clip global gradient norm and fed cap — the
    /// relative cap's input, and trainer state like the clock it is indexed
    /// by. Read and written ONLY on `executionQueue`: the decision, the feed,
    /// the step, the append and the clock increment are one block there, so
    /// an export (`exportGradNormHistory`, itself enqueued) can never see a
    /// history and a clock from different steps.
    private var gradNormHistory = GradientNormHistory()
    /// Live policy-loss coefficient. Multiplied into `policyLoss`
    /// before it joins the (similarly weighted) `valueLoss` term
    /// and `−entropyCoeff·policyEntropy` in `total_loss`. Fed via
    /// scalar placeholder each step (live-tunable). Behaviorally a
    /// per-head weighting on shared-trunk gradients — bigger value
    /// = trunk pulled toward minimizing policy CE, smaller = trunk
    /// follows the value-loss gradient instead. NOT a multiplier
    /// on the policy LOGITS; see `weightedPolicy` in
    /// `buildTrainingOps`.
    var policyLossWeight: Float
    /// Live value-loss coefficient. Multiplied into `valueLoss`
    /// before it joins `weightedPolicy` in `total_loss`. Pairs
    /// with `policyLossWeight`; the absolute scale of the two
    /// together is equivalent to a learning-rate multiplier, so
    /// only the ratio matters for shaping shared-trunk gradients.
    /// Mirror of Lc0 / KataGo's `value_loss_weight`.
    var valueLossWeight: Float

    /// Live illegal-mass penalty coefficient. Multiplied into
    /// `illegalMassPenalty` before it joins `total_loss` (minimizing
    /// total loss minimizes illegal mass). Start at 1.0; increase
    /// if the legal-mass diagnostic starts to walk down.
    var illegalMassPenaltyWeight: Float

    /// Label-smoothing coefficient ε for the policy CE target. Fed
    /// to the training graph each step as a scalar placeholder, so
    /// it's live-tunable.
    ///
    /// The policy CE target is built in-graph as
    ///   target = (1 − ε) · one_hot(played) + ε · uniform(legal)
    /// where `uniform(legal)` is `legalMask / |legal|` per position.
    /// At ε=0 the target collapses to one-hot (legacy behavior). At
    /// ε=0.1 the trainer reaches equilibrium with `p(played) ≈ 1 − ε`
    /// instead of the unreachable `p(played) = 1`, capping per-
    /// position concentration at a fixed level and converting the
    /// unbounded `−log p` gradient drive into a stable fixed point.
    /// The same ε also parameterizes the complement target used by
    /// complement target of the negative-advantage branch
    /// (`negativeAdvantagePolicyLoss` = `.complementCE`),
    /// so the bounded-below equilibrium holds symmetrically on both
    /// signs of the advantage.
    ///
    /// Read only while `policyLabelSmoothingMode == .fixedTotal`.
    var policyLabelSmoothingEpsilon: Float

    /// Which form the policy CE targets take — fixed total ε over all legal
    /// moves, or a constant mass per non-played legal move (see
    /// `PolicyLabelSmoothingMode` for why both exist). Fed to the training
    /// graph each step as a 1/0 scalar placeholder that selects between two
    /// target tensors built side by side, so it is live-tunable exactly like
    /// ε: a switch takes effect on the next step, with no graph rebuild.
    var policyLabelSmoothingMode: PolicyLabelSmoothingMode

    /// Per-move smoothing mass δ: in `.perMove` mode every non-played legal
    /// move's target, until the total `δ·(n − 1)` reaches
    /// `policyLabelSmoothingPerMoveCap`. The played move's floor in the
    /// complement target is that same per-alternative mass. Fed each step as
    /// a scalar placeholder.
    var policyLabelSmoothingPerMove: Float

    /// Cap on the per-move mode's total smoothing mass; above it the capped
    /// total is shared equally over the non-played legal moves. Fed each step
    /// as a scalar placeholder.
    var policyLabelSmoothingPerMoveCap: Float

    /// Label-smoothing coefficient ε for the value-head W/D/L CE
    /// target. Fed to the training graph each step as a scalar
    /// placeholder, so it's live-tunable.
    ///
    /// The value CE target is built in-graph as
    ///   target = (1 − ε) · one_hot(1 − z) + ε · (1/3)
    /// where `1 − z` maps the outcome z ∈ {+1, 0, −1} to the
    /// `[win, draw, loss]` slot. At ε=0 the target is a hard one-hot
    /// (the W/D/L equivalent of the legacy MSE-on-z target). At ε>0
    /// the loss equilibrium becomes a finite, reachable logit gap
    /// instead of `±∞`, exactly as for the policy label smoothing.
    /// Default 0 for the first WDL run; the parameter exists so a
    /// small positive value can be dialed in without rebuilding.
    var valueLabelSmoothingEpsilon: Float

    /// Polyak momentum coefficient μ. Fed into the training graph as
    /// a scalar placeholder each step (live-tunable). The optimizer
    /// update is decoupled-decay SGD with momentum:
    ///   `v_new      = μ·v_old + clipped_grad`
    ///   `weight_new = weight_old − lr·v_new − lr·decayC·weight_old`
    /// (decay term is skipped for variables flagged in
    /// `network.trainableShouldDecay`). μ=0 is equivalent to plain
    /// SGD with weight decay (the velocity term zeros out and the
    /// formula reduces to the classic update). Higher μ amplifies
    /// the effective velocity contribution to each weight step by
    /// ~1/(1−μ) in steady state under correlated gradients, so
    /// μ=0.9 still behaves like ~10× the LR on the gradient term —
    /// known to push this network into the one-hot-illegal collapse
    /// mode at the default `learningRate`. Decay is now
    /// independent of μ (decoupled form), so changing μ no longer
    /// silently amplifies decay. Start low and watch `legalMass` /
    /// `pEntLegal` before raising further.
    var momentumCoeff: Float

    /// What negative-advantage samples train the policy with (see
    /// `NegativeAdvantagePolicyLoss`). Fed into the training graph each step
    /// as a scalar selector (`graphSelectorValue`), so it is live-tunable:
    /// both the complement CE and the unlikelihood are built into the graph
    /// and the selector picks one, or neither, per step.
    ///
    ///   weightedCE = max(0, advNorm) · positiveCE
    ///              + max(0, −advNorm) · negativeBranch
    ///
    /// - `.complementCE`: `negativeBranch` is the CE against a
    ///   mirror-smoothed target that puts the (1 − ε) main mass on the
    ///   *other* legal moves and the smoothing share across all legals.
    ///   Bounded below by zero, reachable equilibrium
    ///   `p(played) → ε/|legal|` (fixed-total smoothing).
    /// - `.unlikelihood`: `negativeBranch = −log Σ_{legal j ≠ played} p_j`:
    ///   lowers the played move and every illegal cell and raises each other
    ///   legal move in proportion to its current probability; bounded below
    ///   by zero, no smoothing.
    /// - `.off`: `negativeBranch = 0` — negative-advantage samples
    ///   contribute no policy gradient, the legacy `max(0, advNorm) ·
    ///   positiveCE` clamp regime.
    ///
    /// Live-tunable: the GUI writes it on the main actor while the step that
    /// reads it (to fill the selector feed) runs on `executionQueue`, so the
    /// value lives in a lock box rather than a plain stored property.
    var negativeAdvantagePolicyLoss: NegativeAdvantagePolicyLoss {
        get { _negativeAdvantagePolicyLoss.value }
        set { _negativeAdvantagePolicyLoss.value = newValue }
    }
    private let _negativeAdvantagePolicyLoss: SyncBox<NegativeAdvantagePolicyLoss>

    /// What the policy loss measures a played move against the position's
    /// value with (`PolicyMoveCredit`). The value loss never reads it.
    ///
    /// - `.gameResult`: the outcome `z`, after the draw-penalty rewrite.
    /// - `.valueChange`: the credit stored beside each sampled position; a
    ///   position without one fails the step before any GPU work
    ///   (`ChessTrainerError.policyCreditNotFinite`).
    /// - `.uniform`: every position weighs 1, no negative branch.
    ///
    /// Not live-tunable (the stored credits belong to one mode); lock-boxed
    /// because `TrainerHyperparameters.apply` writes it off this queue.
    var policyMoveCredit: PolicyMoveCreditSettings {
        get { _policyMoveCredit.value }
        set { _policyMoveCredit.value = newValue }
    }
    private let _policyMoveCredit: SyncBox<PolicyMoveCreditSettings>

    /// Learning-rate multiplier for the Engram hash tables only
    /// (`engram_table_lr_multiplier`): each table's step uses
    /// `lr · multiplier`, every other trainable exactly `lr`. Fed each step
    /// through a scalar placeholder (`engramTableOptimizerFeeds`) built only
    /// when the network has tables, so it is live-tunable and a network
    /// without tables has no such input. Lock-boxed for the same reason as
    /// `negativeAdvantagePolicyLoss`: written on the main actor, read on
    /// `executionQueue` by `buildFeeds`.
    var engramTableLRMultiplier: Float {
        get { _engramTableLRMultiplier.value }
        set { _engramTableLRMultiplier.value = newValue }
    }
    private let _engramTableLRMultiplier = SyncBox<Float>(Float(EngramTableLRMultiplier.declaredDefault))

    /// Whether the Engram tables take the decoupled weight decay
    /// (`engram_table_weight_decay`) at `weightDecayC`. Fed each step as the
    /// tables' own decay coefficient — `weightDecayC` when on, exactly 0
    /// when off — so it is live like the coefficient itself. Every other
    /// trainable's decay is unchanged (`network.trainableShouldDecay`).
    var engramTableWeightDecay: Bool {
        get { _engramTableWeightDecay.value }
        set { _engramTableWeightDecay.value = newValue }
    }
    private let _engramTableWeightDecay = SyncBox<Bool>(EngramTableWeightDecay.declaredDefault)

    /// Whether the Engram value projections (W_V) take the decoupled weight
    /// decay (`engram_value_projection_weight_decay`) at `weightDecayC`. Fed
    /// each step as their own decay coefficient — `weightDecayC` when on
    /// (bit for bit the coefficient they took before the setting existed),
    /// exactly 0 when off — so it is live like the coefficient itself. A W_V
    /// that gets little gradient otherwise decays toward zero and keeps the
    /// memory's contribution there. Lock-boxed like `engramTableWeightDecay`.
    var engramValueProjectionWeightDecay: Bool {
        get { _engramValueProjectionWeightDecay.value }
        set { _engramValueProjectionWeightDecay.value = newValue }
    }
    private let _engramValueProjectionWeightDecay = SyncBox<Bool>(EngramValueProjectionWeightDecay.declaredDefault)

    /// The key projections' (W_K) counterpart of
    /// `engramValueProjectionWeightDecay` (`engram_key_projection_weight_decay`);
    /// inert for a branch with gate `none`, which has no key projection.
    var engramKeyProjectionWeightDecay: Bool {
        get { _engramKeyProjectionWeightDecay.value }
        set { _engramKeyProjectionWeightDecay.value = newValue }
    }
    private let _engramKeyProjectionWeightDecay = SyncBox<Bool>(EngramKeyProjectionWeightDecay.declaredDefault)

    /// Bootstrap-phase contempt knob. When `drawPenalty > 0`, every
    /// drawn game's outcome `z` is rewritten from `0.0` to
    /// `-drawPenalty` before the batch reaches the training graph —
    /// applied CPU-side in `trainStepFromReplay` (phase 3), after the
    /// replay sample is staged. `0` (default) is a no-op. All four
    /// draw types (stalemate, 50-move, threefold, insufficient
    /// material) arrive with `z == 0.0` exactly and are treated alike.
    ///
    /// The rewritten `z` reaches two consumers:
    ///
    /// (a) The policy gradient, through the advantage
    /// `normalize(z − vBaseline)` (REINFORCE-with-baseline, RMS-normalized).
    /// A drawn position reinforces its played moves only when
    /// `z − vBaseline > 0`, i.e. when `vBaseline < −drawPenalty`: the
    /// network must have expected to lose by more than `drawPenalty` for
    /// clawing back the draw to still count as a positive sample. What
    /// happens to the other drawn positions depends on
    /// `negativeAdvantagePolicyLoss`:
    ///
    /// - **`.off` (legacy clamp regime):** the per-position weight is
    ///   `max(0, advantage)` and the negative branch is dropped (see
    ///   `buildTrainingOps`: `−A·log p` is unbounded below for `A < 0`).
    ///   Because negatives are clamped to zero, `drawPenalty` can never
    ///   produce a *punishing* gradient on a draw — it only shifts draws
    ///   toward (or into) the dropped zone, so it is a *threshold on
    ///   salvaged draws*, not a penalty term. This paragraph's reasoning
    ///   holds only in this mode.
    /// - **`.complementCE` or `.unlikelihood` (the default):** a negative
    ///   advantage trains the negative branch with weight
    ///   `max(0, −advantage)`, which pushes the played move's mass onto the
    ///   other legal moves. A drawn position
    ///   with `z − vBaseline < 0` is then actively punished, and a larger
    ///   `drawPenalty` moves more draws into that branch and punishes them
    ///   harder: here it is a penalty term.
    ///
    /// (b) The value head W/D/L slot, `clamp(int(1 − z), 0, 2)`. For
    /// `drawPenalty ∈ (0, 1)`, `int(1 + drawPenalty)` truncates back
    /// to slot 1 (draw) — the value target is unchanged. Only the full
    /// `drawPenalty = 1` lands on slot 2 (loss), relabeling draws as
    /// losses and corrupting the W/D/L calibration the head exists to
    /// provide. So for any `drawPenalty < 1`, consumer (b) is inert and
    /// the entire effect is the policy-gradient effect in (a).
    ///
    /// Why "bootstrap-phase": early in a fresh run the value head is
    /// near-random (`vBaseline ≈ 0` everywhere), so a positive
    /// `drawPenalty` keeps essentially every draw below the
    /// reinforcement threshold and the policy learns predominantly
    /// from decisive wins. As the value head calibrates, confidently
    /// drawn positions converge to `vBaseline ≈ 0` and sit just under
    /// the threshold regardless of `drawPenalty` — so the knob's effect
    /// concentrates on the transient and on misjudged draws, and `0`
    /// is a reasonable steady-state default.
    var drawPenalty: Float
    /// Count of successfully-completed SGD steps this trainer has
    /// run since construction (or since a session-resume `seed`).
    /// Read by `buildFeeds` to compute the warmup multiplier before
    /// each step is fed and incremented by `runPreparedStep` after a
    /// graph run returns without throwing. Exposed to callers via
    /// `completedTrainSteps` so a session resume can pre-seed it to
    /// the persisted `trainingSteps` value — warmup then picks up
    /// mid-session instead of restarting from zero.
    ///
    /// Stored in a `SyncBox` (os_unfair_lock) rather than as a plain
    /// `Int` guarded by `executionQueue` so UI readers
    /// (`__processSnapshotTimerTick`) don't have to `.sync`
    /// onto the trainer's worker queue and wait for an in-flight
    /// SGD step — that pattern was producing 1–3 s main-thread
    /// stalls. The lock is held only across a scalar read/RMW so
    /// contention between the trainer thread and UI thread is
    /// effectively free. The lock-protected `+= 1` in
    /// `runPreparedStep` keeps the read-modify-write atomic on its
    /// own, no longer dependent on the queue invariant.
    private let _completedTrainSteps = SyncBox<Int>(0)

    /// Live LR/momentum cycling configuration (see `LRMomentumCycle` /
    /// TRAINING_DYNAMICS_PLAN.md §3). Read once per training step in
    /// `buildFeeds` — which runs off-main on `executionQueue` — and written
    /// from the main actor at session start, on each cycling edit, and on
    /// resume. Stored in a `SyncBox` (not a bare `var` like `learningRate`)
    /// because it is a multi-field struct: a bare `var` could tear a half-
    /// applied edit across the main/off-main boundary and feed a single step
    /// a mismatched (enabled / min / max) combination. The lock is held only
    /// across a struct copy, so the per-step read cost is negligible.
    /// `.disabled` until a session pushes the real config, so absent any
    /// configuration the static `learningRate` / `momentumCoeff` are used.
    private let _lrMomentumCycle = SyncBox<LRMomentumCycle>(.disabled)
    var lrMomentumCycle: LRMomentumCycle {
        get { _lrMomentumCycle.value }
        set { _lrMomentumCycle.value = newValue }
    }

    private let executionQueue = DispatchQueue(label: "drewschess.chesstrainer.serial")

    /// The SHA-256 of every batch this trainer trains on, chained per
    /// 1,000-step window (`BatchHashChain`). Fed by the replay-buffer step;
    /// read by the `[BATCH-HASH]` lines and crash dumps.
    let batchHashes = BatchHashChain()

    /// Size of the batch the last replay-buffer step sampled into the
    /// staging buffers; 0 before any. Accessed only on `executionQueue`.
    private var lastSampledBatchSize = 0

    /// A copy of the batch in the staging buffers — the one the last
    /// replay-buffer step trained on (or failed on), with outcomes after the
    /// draw-penalty rewrite once that step reached it — for a crash dump; nil
    /// before any step sampled. On the trainer's queue, so it waits for a step
    /// in flight.
    func captureLastBatch() async throws -> CapturedTrainingBatch? {
        try await enqueue {
            let batchSize = self.lastSampledBatchSize
            guard batchSize > 0,
                  let boards = self.replayBatchBoards,
                  let moves = self.replayBatchMoves,
                  let zs = self.replayBatchZs else { return nil }
            let floatsPerBoard = self.arch.inputPlanes * ChessNetwork.boardSize * ChessNetwork.boardSize
            return CapturedTrainingBatch(
                batchSize: batchSize,
                floatsPerBoard: floatsPerBoard,
                boards: Array(UnsafeBufferPointer(start: boards, count: batchSize * floatsPerBoard)),
                moves: Array(UnsafeBufferPointer(start: moves, count: batchSize)),
                outcomes: Array(UnsafeBufferPointer(start: zs, count: batchSize)),
                policyCredits: self.policyMoveCredit.mode == .valueChange
                    ? self.replayBatchPolicyCredits.map { Array(UnsafeBufferPointer(start: $0, count: batchSize)) }
                    : nil)
        }
    }

    /// Optional stable identity for the trainer's internal network.
    /// Assigned by the UI layer at Play-and-Train start (after loading
    /// champion weights) and then kept stable for the lifetime of the
    /// Play-and-Train session — it represents the "current training
    /// lineage" rather than a specific byte-exact weight snapshot.
    /// See `sampling-parameters.md` for the full rule set.
    ///
    /// Stamping it ends the window a weight replacement opened (see
    /// `weightIdentityState`).
    var identifier: ModelID? {
        didSet {
            weightIdentity.modify { $0.awaitingIdentity = false }
        }
    }

    /// How the trainer's weights relate to `identifier`, for readers that
    /// must attribute a weight export (the Lichess bot's trainer snapshots).
    struct WeightIdentityState: Sendable, Equatable {
        /// Weight replacements (reset, load, promotion) so far.
        var replacements: Int
        /// The weights were replaced and the identity that goes with them is
        /// not stamped yet: `identifier` still names the weights they
        /// replaced.
        var awaitingIdentity: Bool
    }

    private let weightIdentity = SyncBox(WeightIdentityState(replacements: 0, awaitingIdentity: false))

    /// Read before and after an export: unchanged and not awaiting identity
    /// means no replacement overlapped it, so `identifier` names the weights.
    var weightIdentityState: WeightIdentityState {
        weightIdentity.value
    }

    /// Mark the weights as replaced from outside SGD. Called before the
    /// replacement starts; stamping `identifier` afterwards closes it.
    func noteWeightsReplaced() {
        weightIdentity.modify {
            $0.replacements += 1
            $0.awaitingIdentity = true
        }
    }

    // MARK: Graph Tensors

    /// Architecture the trainer's network is built to — must match the champion
    /// it forks from. Captured at init and reused by `internalResetNetwork`.
    let arch: NetworkArchitecture
    /// MPSGraph compilation optimization level for the precompiled training
    /// executable. Defaults to `.level1` (the production setting). Exposed as an
    /// init parameter purely so the macOS-27 NaN-isolation tests can compile a
    /// `.level0` trainer and check whether the level-1 codegen path is what
    /// turns bf16 multi-step gradients non-finite.
    let executableOptimizationLevel: MPSGraphOptimization
    /// A/B knob for the macOS-27 NaN-isolation matrix: when true, every
    /// `ChessNetwork` this trainer builds calls `disableAutoLayoutConversion()`
    /// on its `MPSGraph`, opting out of the new (Xcode 27 b1 / macOS 27 beta)
    /// default that auto-converts conv layouts on the GPU. Default false leaves
    /// the production behavior unchanged. See `ChessNetwork.init`.
    let disableAutoLayoutConversion: Bool
    /// A/B knob for the macOS-27 NaN-isolation matrix: when non-nil, every
    /// `MPSGraphCompilationDescriptor` this trainer builds has its
    /// `reducedPrecisionFastMath` set to this value. `.none` forbids reduced-
    /// precision conv shortcuts (FP16 winograd intermediates, FP32->FP19/TF32
    /// operand narrowing). The documented default is already `.none`, so this is a
    /// force/verify lever, not a behavior change. Stored as the enum's raw `UInt`
    /// (the macOS-26 enum can't be named in a property on the app's deployment
    /// target); reconstructed under `#available` at the compile site. nil leaves
    /// the descriptor default.
    let reducedPrecisionFastMathRaw: UInt?
    /// Workaround for a bf16 mixed-precision GPU buffer stomp first seen under
    /// **Xcode 27 beta 1 + macOS 27 beta** (2026-06). When true (the default),
    /// the bf16 working-weight sync `working = cast(master)` is split OUT of the
    /// fused training executable and run as a SEPARATE `graph.run` after the
    /// master update's command buffer has fully completed. No-op under
    /// `.float32` (there is no second write to split).
    ///
    /// THE BUG. Under bf16, the per-trainable optimizer tail emits TWO target
    /// writes into one compiled executable: the fp32 master assign and the bf16
    /// working assign through an (unnamed) `cast` temporary (see the update loop
    /// in `buildTrainingOps`). On this beta stack that fused dual-write corrupts
    /// trainable weight buffers: the bf16 working weights read back NaN and the
    /// fp32 masters read back garbage (an exact `1.0` sentinel) from step 2 on,
    /// poisoning the whole net within a few steps. It is:
    ///   - bf16-ONLY — fp32 (single write, no master, no cast temp) is clean;
    ///   - NOT the cast op — a standalone `cast([128,32] fp32 -> bf16)` through
    ///     graph.run AND the compiled-executable path is bit-exact clean;
    ///   - intermittent / layout-sensitive — it favors the rank-2 SE fc1
    ///     `[128,32]` and fc2-bias `[1,256]` tensors, with the corrupted element
    ///     count growing with tower size (consistent with a buffer-aliasing /
    ///     liveness-planner fault around the fused dual-write, not a value bug);
    ///   - NEW with the toolchain/OS upgrade only — byte-identical source
    ///     trained bf16 for hundreds of thousands of steps before it. A stale
    ///     Metal toolchain was ruled out (reinstalling the matching one did not
    ///     help; `xcode-select` already pointed at the beta).
    ///
    /// THE FIX. Splitting the working sync into its own pass (different
    /// allocation/liveness scope, its own command buffer) takes the single-block
    /// repro from ~1,010,433 non-finite working elements to 0 across 16 steps,
    /// reproducibly. Only the *trainable* working writes are split; the BN
    /// running-stat master+working write is left fused (it never corrupted — the
    /// split A/B's full-net export, BN included, was 0 non-finite).
    ///
    /// ANE NOTE (recorded in case it matters). Throughout the bf16 runs the
    /// console spews, many times per step:
    ///     Error: ANE cannot handle intermediate tensor type fp32
    ///     Failed to create unit plist.
    /// The Apple Neural Engine is fp16-only, so it correctly refuses the fp32
    /// intermediates the bf16 path uniquely carries (masters / grad-widening
    /// casts) — MPSGraph attempts to partition onto the ANE, the ANE rejects the
    /// fp32 work, and it should fall back to GPU. That makes this most likely
    /// benign fallback noise, NOT the cause. It is not fully excluded, though:
    /// the message is about an *intermediate*, and the stomp is about the fp32
    /// master / cast-temp intermediate, so a bad ANE<->GPU partition/fallback
    /// handoff that the split happens to move off the offending boundary remains
    /// possible. The split fixes the stomp without disabling the ANE, so the two
    /// aren't distinguished; an ANE-disable test would settle it.
    ///
    /// Set false to restore the original fused single-executable path (one
    /// `graph.run` per step, faster) — do that once a future toolchain/OS fixes
    /// the underlying stomp, or to reproduce the bug for an Apple Feedback / the
    /// `MacOS27NaNIsolationTests` A/B.
    let splitWorkingWeightSync: Bool
    /// Separate `working = cast(master)` assigns, built when
    /// `splitWorkingWeightSync` is true; run as their own pass in
    /// `runPreparedStep`. Empty otherwise.
    private var workingSyncOps: [MPSGraphOperation] = []
    /// The training-mode network. Replaced only on `executionQueue`
    /// (`internalResetNetwork`), but read from many threads — human play,
    /// the probe watchers, the Lichess bot, manual promotion, the arena —
    /// so the reference lives in a lock: a read off the queue never races
    /// the replacement (an unsynchronized read of a class reference being
    /// written is undefined behavior). Which network a caller gets around a
    /// reset is a separate question: a caller that must attribute the
    /// weights checks `weightIdentityState`, or reads them through the queue
    /// (`exportWeightsWithCompletedSteps`).
    var network: ChessNetwork { networkBox.value }
    private let networkBox: SyncBox<ChessNetwork>
    private var movePlayedPlaceholder: MPSGraphTensor   // [batch] int32
    private var zPlaceholder: MPSGraphTensor            // [batch, 1] float
    private var policyCreditPlaceholder: MPSGraphTensor // [batch, 1] float — the advantage's credit
    private var policyUniformWeightPlaceholder: MPSGraphTensor // [1] scalar float (PolicyMoveCredit.graphUniformWeight: 0/1)
    private var vBaselinePlaceholder: MPSGraphTensor    // [batch, 1] float
    private var legalMaskPlaceholder: MPSGraphTensor
    private var lrPlaceholder: MPSGraphTensor           // [] scalar float
    private var entropyCoeffPlaceholder: MPSGraphTensor // [] scalar float
    private var weightDecayPlaceholder: MPSGraphTensor  // [] scalar float
    private var gradClipMaxNormPlaceholder: MPSGraphTensor // [] scalar float
    private var policyLossWeightPlaceholder: MPSGraphTensor // [] scalar float
    private var valueLossWeightPlaceholder: MPSGraphTensor  // [] scalar float
    private var illegalMassWeightPlaceholder: MPSGraphTensor // [] scalar float
    private var labelSmoothingEpsilonPlaceholder: MPSGraphTensor // [] scalar float
    private var policyLabelSmoothingPerMoveSelectorPlaceholder: MPSGraphTensor // [] scalar float (1.0 per move / 0.0 fixed total)
    private var policyLabelSmoothingPerMovePlaceholder: MPSGraphTensor // [] scalar float
    private var policyLabelSmoothingPerMoveCapPlaceholder: MPSGraphTensor // [] scalar float
    private var valueLabelSmoothingEpsilonPlaceholder: MPSGraphTensor // [] scalar float
    private var momentumPlaceholder: MPSGraphTensor     // [] scalar float — Polyak μ
    private var negativeAdvantagePolicyLossSelectorPlaceholder: MPSGraphTensor // [1] scalar float (NegativeAdvantagePolicyLoss.graphSelectorValue: 0/1/2)

    /// The two scalar inputs of the Engram tables' update — their learning-
    /// rate multiplier and their decay coefficient — with the fp32 arrays
    /// `buildFeeds` writes each step. Nil for a network without Engram
    /// tables, whose training graph then has neither input, so its update is
    /// built exactly as before the tables existed.
    private struct EngramTableOptimizerFeeds {
        let lrMultiplierPlaceholder: MPSGraphTensor
        let lrMultiplierNDArray: MPSNDArray
        let lrMultiplierTensorData: MPSGraphTensorData
        let weightDecayPlaceholder: MPSGraphTensor
        let weightDecayNDArray: MPSNDArray
        let weightDecayTensorData: MPSGraphTensorData
    }
    private var engramTableOptimizerFeeds: EngramTableOptimizerFeeds?

    /// One fp32 scalar decay-coefficient input of the training graph and the
    /// array `buildFeeds` writes each step.
    private struct ScalarDecayFeed {
        let placeholder: MPSGraphTensor
        let ndArray: MPSNDArray
        let tensorData: MPSGraphTensorData
    }
    /// The Engram value and key projections' own decay coefficients
    /// (`engram_value_projection_weight_decay`,
    /// `engram_key_projection_weight_decay`). Each is nil when the training
    /// graph has no such projection — no Engram (the graph is then built
    /// exactly as before these settings), or no key projection (gate
    /// `none`).
    private var engramValueProjectionDecayFeed: ScalarDecayFeed?
    private var engramKeyProjectionDecayFeed: ScalarDecayFeed?

    /// Per Engram branch, in configuration order, the gate and contribution
    /// statistics (`buildEngramBranchStatistics`) — computed by every step
    /// like the other diagnostic reductions and read back on diagnostics
    /// steps (`TrainStepTiming.engramBranchStatistics`). Nil without Engram.
    private var engramBranchStatisticsTensor: MPSGraphTensor?
    /// Branch names parallel to `engramBranchStatisticsTensor`'s per-branch
    /// groups.
    private var engramBranchStatisticsNames: [String] = []

    /// What every step adds to the `[ENGRAM] step` line between two step
    /// lines — rows looked up, the tables' gradient share, the gate
    /// statistics — drained by each path's step-line code
    /// (`TrainingHealthReads.engramStepLine`). Nil without Engram. Built from
    /// `arch`, which a reset keeps, so its layout never changes for this
    /// trainer.
    let engramTelemetry: EngramTelemetryLog?

    /// One Engram branch's step-line reductions over the trainer network's
    /// own tables and projections (`buildEngramTableStateTensors`).
    struct EngramTableStateTensors {
        let branch: String
        /// `[rows]` fp32 row norms, one per head.
        let rowNorms: [MPSGraphTensor]
        /// `[1]` fp32 Frobenius norms.
        let valueNorm: MPSGraphTensor
        let keyNorm: MPSGraphTensor?
    }
    /// Graph nodes no training executable targets, so they cost nothing
    /// until a step line runs them (`readEngramTableState`). Empty without
    /// Engram; rebuilt with the network on a reset.
    private var engramTableStateTensors: [EngramTableStateTensors] = []

    /// The row count of each Engram index plane, in plane order (branch then
    /// head): the ranges the synthetic step draws its random indices from.
    /// Empty without Engram.
    private let engramIndexPlaneRowCounts: [Int]

    /// The Engram table treatment the training graph is built for
    /// (`EngramTableOptimizer`: row update and table momentum; not live —
    /// plan S8). Set at construction and by
    /// `resetNetwork(initialization:engramTableOptimizer:)` /
    /// `rebuild(forEngramTableOptimizer:)`, on `executionQueue`; read
    /// anywhere. On a model without Engram tables every setting builds the
    /// same graph.
    var engramTableOptimizer: EngramTableOptimizer { _engramTableOptimizer.value }
    private let _engramTableOptimizer: SyncBox<EngramTableOptimizer>
    /// Which rows a step updates (`engramTableOptimizer.update`).
    var engramTableUpdate: EngramTableUpdate { engramTableOptimizer.update }
    /// Whether the tables keep momentum (`engramTableOptimizer.momentum`).
    var engramTableMomentum: Bool { engramTableOptimizer.momentum }
    /// Which trainables keep a velocity: the layout of `velocityVariables`
    /// and of `exportTrainerWeights()`'s velocity part.
    var velocityLayout: TrainerVelocityLayout {
        TrainerVelocityLayout(tableOptimizer: engramTableOptimizer, architecture: arch)
    }

    /// One Engram table a `touched_rows` graph updates by row: its trainable
    /// index, its `engram_indices` plane, and the four per-step inputs
    /// `EngramTouchedRows` fills (unique rows `[P]`, each lookup's slot
    /// `[B·64]`, each slot's gradient source `[P]`, the real-slot mask
    /// `[P, 1]`). Empty in `dense` mode and on a model without tables.
    struct TouchedRowTable {
        let trainableIndex: Int
        let indexPlane: Int
        let uniqueRows: MPSGraphTensor
        let slots: MPSGraphTensor
        let sources: MPSGraphTensor
        let realSlotMask: MPSGraphTensor
    }
    private var touchedRowTables: [TouchedRowTable] = []
    /// Per `[DYNAMICS]` layer, whether it trains with momentum (false for
    /// the Engram tables without table momentum), computed once per graph
    /// build (`TrainingDynamicsLayout.layerHasMomentum`).
    private var dynamicsLayerHasMomentum: [Bool] = []
    /// Per-trainable-variable momentum velocity buffers, one per trainable
    /// `velocityLayout` keeps a velocity for (every trainable except, under
    /// `touched_rows`, the Engram tables), in trainable order. Each step's update is
    /// `v_new = μ·v_old + clipped_grad` — weight decay does NOT enter the
    /// velocity; it is applied decoupled at the weight-update site (see the
    /// optimizer comment on the SGD-update loop). This list
    /// holds the `v` for each variable. Initialized to zero on graph build
    /// (so μ=0.0 reduces to plain SGD bit-exact). Persisted across
    /// `Stop`/`Continue` and session save/load via the trainer's
    /// `.dcmmodel` file (format v2+).
    private var velocityVariables: [MPSGraphTensor] = []
    /// Per-velocity load infrastructure, parallel to `velocityVariables`.
    /// Used by `loadTrainerWeights(_:)` and `resetVelocitiesToZero()`
    /// to overwrite the velocity buffers from a saved-session snapshot
    /// or to clear them on promotion. Each entry is bound to the
    /// matching velocity variable via a single assign op:
    ///   `assign(velocityVariables[i], tensor: velocityLoadPlaceholders[i])`
    /// The caller writes new bytes through `velocityLoadStaging[i]` (per
    /// load for an Engram table's velocity, resident otherwise:
    /// `VariableLoadStaging`) and runs the assign as a target op.
    private var velocityLoadPlaceholders: [MPSGraphTensor] = []
    private var velocityLoadAssignOps: [MPSGraphOperation] = []
    private var velocityLoadStaging: [VariableLoadStaging] = []
    /// fp32 master weights + master running stats (canonical mixed-precision
    /// path; empty under `.float32`). Parallel to `trainableVariables +
    /// bnRunningStatsVariables`. Persisted in the trainer session; the bf16
    /// working copies are re-derived as `cast(master)` each step.
    private var masterVariables: [MPSGraphTensor] = []
    /// Per-master load infra (fp32), parallel to `masterVariables`, for
    /// restoring persisted masters on resume. An Engram table's master is
    /// staged per load (`VariableLoadStaging`).
    private var masterLoadPlaceholders: [MPSGraphTensor] = []
    private var masterLoadAssignOps: [MPSGraphOperation] = []
    private var masterLoadStaging: [VariableLoadStaging] = []
    /// `master = cast(working, fp32)` assigns. Run once at construction and
    /// after any wholesale working-weight replacement (fresh fork / promotion)
    /// to seed the masters from the working copies.
    private var syncMastersOps: [MPSGraphOperation] = []
    private var totalLoss: MPSGraphTensor               // scalar
    /// Each trainable's loss gradient as the update consumes it, parallel to
    /// `network.trainableVariables` (a `touched_rows` table's entry is its
    /// compact row gradient). Read only by `lossGradients`; the update ops
    /// already depend on these tensors, so keeping them adds nothing.
    private var trainableGradientTensors: [MPSGraphTensor]
    private var policyLossTensor: MPSGraphTensor        // scalar
    private var valueLossTensor: MPSGraphTensor         // scalar
    private var policyEntropyTensor: MPSGraphTensor     // scalar (diagnostic)
    /// `[batch, policySize]` softmax over legal-masked logits — the sampler's
    /// own distribution. Source for both halves of the KL probe.
    private var policySoftmaxLegalTensor: MPSGraphTensor
    private var illegalMassPenaltyTensor: MPSGraphTensor // scalar (diagnostic)
    private var policyNonNegCountTensor: MPSGraphTensor // scalar (diagnostic)
    private var policyNonNegIllegalCountTensor: MPSGraphTensor // scalar (diagnostic, illegal cells)
    private var gradGlobalNormTensor: MPSGraphTensor    // scalar (diagnostic)
    private var valueMeanTensor: MPSGraphTensor         // scalar (diagnostic) — mean of p_win − p_loss
    private var valueAbsMeanTensor: MPSGraphTensor      // scalar (diagnostic) — mean |p_win − p_loss|
    private var valueProbWinTensor: MPSGraphTensor      // scalar (diagnostic) — batch-mean p_win
    private var valueProbDrawTensor: MPSGraphTensor     // scalar (diagnostic) — batch-mean p_draw
    private var valueProbLossTensor: MPSGraphTensor     // scalar (diagnostic) — batch-mean p_loss
    private var policyHeadWeightNormTensor: MPSGraphTensor // scalar (diagnostic)
    private var policyLogitAbsMaxTensor: MPSGraphTensor // scalar (diagnostic)
    private var playedMoveProbTensor: MPSGraphTensor    // scalar (diagnostic)
    private var playedMoveProbPosAdvTensor: MPSGraphTensor // scalar (diagnostic)
    private var playedMoveProbNegAdvTensor: MPSGraphTensor // scalar (diagnostic)
    private var advantageMeanTensor: MPSGraphTensor     // scalar (diagnostic)
    private var advantageStdTensor: MPSGraphTensor      // scalar (diagnostic)
    private var advantageMinTensor: MPSGraphTensor      // scalar (diagnostic)
    private var advantageMaxTensor: MPSGraphTensor      // scalar (diagnostic)
    private var advantageFracPosTensor: MPSGraphTensor  // scalar (diagnostic)
    private var advantageFracSmallTensor: MPSGraphTensor // scalar (diagnostic)
    /// [batch, 1] raw advantage tensor — read back per step so the
    /// stats box can maintain a rolling percentile window.
    private var advantageRawTensor: MPSGraphTensor
    /// Scalar pre-floor `E[A²]` of the policy loss's normalization. A lean
    /// target (every step): one fp32 scalar the graph computes anyway.
    private var advantageMeanSquareTensor: MPSGraphTensor
    /// Scalar mean policy loss restricted to batch positions where
    /// outcome z > 0.5. NaN when no win positions are in the batch.
    private var policyLossWinTensor: MPSGraphTensor
    /// Scalar mean policy loss restricted to batch positions where
    /// outcome z < -0.5. NaN when no loss positions are in the batch.
    private var policyLossLossTensor: MPSGraphTensor
    /// Scalar global L2 norm of the post-step velocity buffer ‖v_new‖.
    /// Reported on the [STATS] line so velocity magnitude growth is
    /// observable when raising μ.
    private var velocityGlobalNormTensor: MPSGraphTensor
    /// Per-tensor optimizer sums, `TrainingDynamicsSums.componentCount` per
    /// trainable tensor in graph order (`TrainingDynamics.swift`), computed
    /// inside a conditional only on a step that feeds it "on"
    /// (`isDynamicsSampleStep`); a lean target, read back only then.
    private var parameterDynamics: TrainingDynamicsGraph
    /// The sampled steps' per-layer optimizer dynamics, drained by each
    /// path's step-line code as one `[DYNAMICS]` line. Built from `arch`,
    /// which a reset keeps, so its layout never changes for this trainer.
    let dynamicsLog: TrainingDynamicsLog
    /// A line writer's request that the next real-data step compute the
    /// dynamics sums (`requestDynamicsSample`). Taken (reset) by the step
    /// that honours it, on `executionQueue`.
    private let dynamicsSampleRequested = SyncBox(false)
    /// Every real-data step's pre-floor advantage mean square since the
    /// previous step line, taken by each path's step-line code as
    /// `advRMS=` / `advFloored=` (`AdvantagePowerStepLine.swift`). Rewound
    /// with every clock change, so a promotion's discarded steps are never
    /// reported.
    let advantagePowerLog = AdvantagePowerStepLog(floor: Float(ChessTrainer.advantagePowerFloor))
    /// Scalar batch mean of the policy head's per-position mean logit,
    /// before the loss centers it. The shared offset centering holds at a
    /// constant; `[STATS]` reports it so drift stays visible.
    private var policyLogitMeanTensor: MPSGraphTensor
    /// Scalar batch mean of the value head's per-position mean logit,
    /// before centering. Same role as `policyLogitMeanTensor`.
    private var valueLogitMeanTensor: MPSGraphTensor
    /// Batch means of the policy loss's two per-position weights
    /// (`TrainStepTiming.policyWeightUpMean` / `policyWeightDownMean`).
    private var policyWeightUpMeanTensor: MPSGraphTensor
    private var policyWeightDownMeanTensor: MPSGraphTensor
    /// The training step's assigns (SGD weights, velocities, masters, BN
    /// running stats) — everything except the dropout-RNG advance, which
    /// every step issues as its own pass (`advanceDropoutRNG`).
    ///
    /// The advance stays out of the training executable because the KL
    /// probe's forward, which runs after the step on probe steps, has to draw
    /// the *same* dropout mask the training forward drew; otherwise the
    /// divergence it reports mixes the weight update with a mask change. With
    /// one executable serving every step (`trainingExecutable`), the advance
    /// is issued right after the step on ordinary steps and after the probe on
    /// probe steps: exactly once per step either way, so the mask sequence is
    /// the same on every step type (`DropoutRNGStateTests`).
    private var trainingStepAssignOps: [MPSGraphOperation]

    /// The run's `dropout` random stream. Each time a graph is built (here
    /// and on a network reset) the next draw seeds the graph's Philox state,
    /// so the mask sequence is a function of the run's master seed. Touched
    /// only on `executionQueue` (init's synchronous hop and the reset, which
    /// runs there), so it needs no lock of its own.
    private var dropoutStream: DCMRandom

    /// Steps run by the random-data `trainStep(batchSize:)` harness. That path
    /// never advances `completedTrainSteps` (a sweep must not consume the LR
    /// warmup), so the KL probe schedule needs a step index of its own there.
    /// Nothing about it is resumable — it exists only so a sweep's probe
    /// cadence means the same thing as a real run's. Touched only on
    /// `executionQueue`.
    private var syntheticTrainStepCount = 0

    /// Pre-allocated scalar ND array for the learning-rate feed.
    /// Written with the current `learningRate` on each step so
    /// the value can change between steps without rebuilding the
    /// graph. Recreated in `resetNetwork(initialization:)` alongside the feed
    /// cache so the new graph's placeholder maps to a fresh
    /// tensor-data wrapper.
    private var lrNDArray: MPSNDArray
    private var lrTensorData: MPSGraphTensorData
    private var entropyCoeffNDArray: MPSNDArray
    private var entropyCoeffTensorData: MPSGraphTensorData
    private var weightDecayNDArray: MPSNDArray
    private var weightDecayTensorData: MPSGraphTensorData
    private var gradClipMaxNormNDArray: MPSNDArray
    private var gradClipMaxNormTensorData: MPSGraphTensorData
    private var policyLossWeightNDArray: MPSNDArray
    private var policyLossWeightTensorData: MPSGraphTensorData
    private var valueLossWeightNDArray: MPSNDArray
    private var valueLossWeightTensorData: MPSGraphTensorData
    private var illegalMassWeightNDArray: MPSNDArray
    private var illegalMassWeightTensorData: MPSGraphTensorData
    private var labelSmoothingEpsilonNDArray: MPSNDArray
    private var labelSmoothingEpsilonTensorData: MPSGraphTensorData
    private var policyLabelSmoothingPerMoveSelectorNDArray: MPSNDArray
    private var policyLabelSmoothingPerMoveSelectorTensorData: MPSGraphTensorData
    private var policyLabelSmoothingPerMoveNDArray: MPSNDArray
    private var policyLabelSmoothingPerMoveTensorData: MPSGraphTensorData
    private var policyLabelSmoothingPerMoveCapNDArray: MPSNDArray
    private var policyLabelSmoothingPerMoveCapTensorData: MPSGraphTensorData
    private var valueLabelSmoothingEpsilonNDArray: MPSNDArray
    private var valueLabelSmoothingEpsilonTensorData: MPSGraphTensorData
    private var momentumNDArray: MPSNDArray
    private var momentumTensorData: MPSGraphTensorData
    private var negativeAdvantagePolicyLossSelectorNDArray: MPSNDArray
    private var negativeAdvantagePolicyLossSelectorTensorData: MPSGraphTensorData
    private var policyUniformWeightNDArray: MPSNDArray
    private var policyUniformWeightTensorData: MPSGraphTensorData

    /// Pre-allocated ND-array-backed tensor data for the three training
    /// placeholders at a given batch size, plus the pre-built
    /// `[MPSGraphTensor: MPSGraphTensorData]` feed dict the trainer
    /// hands to `graph.run`. `buildFeeds(...)` looks one of these up
    /// (or lazily creates it on the first call for each batch size)
    /// and writes new Swift-array values into the ND arrays in place,
    /// so steady-state training and the timed portion of the batch-size
    /// sweep allocate no MPS objects and no Swift dictionaries per
    /// step. The warmup step of a new batch size pays the allocation
    /// exactly once.
    private struct BatchFeeds {
        let boardND: MPSNDArray
        let boardTD: MPSGraphTensorData
        let moveND: MPSNDArray
        let moveTD: MPSGraphTensorData
        let zND: MPSNDArray
        let zTD: MPSGraphTensorData
        let policyCreditND: MPSNDArray
        let policyCreditTD: MPSGraphTensorData
        let vBaselineND: MPSNDArray
        let vBaselineTD: MPSGraphTensorData
        let legalMaskND: MPSNDArray
        let legalMaskTD: MPSGraphTensorData
        /// `[batch, totalHeads, 8, 8]` Int32 Engram row indices, written by
        /// `buildFeeds` every step; nil for a network without Engram.
        let engramIndicesND: MPSNDArray?
        /// The `touched_rows` inputs (`TouchedRowTable`), written by
        /// `buildFeeds` from the same indices every step; nil in `dense`
        /// mode and without Engram.
        let touchedRows: TouchedRowBatchFeeds?
        let feedsDict: [MPSGraphTensor: MPSGraphTensorData]

        /// Reusable host-side bf16 staging for the four real-valued
        /// feeds (board, z, vBaseline, legalMask) when the network dtype
        /// is narrower than Float32 (bf16/fp16). The per-ply self-play
        /// and replay paths always produce these as Float32, but every
        /// one of their graph placeholders is declared at
        /// `the net's compute dtype` — so the matching ND array storage is
        /// that same width, and each step must narrow Float32 → dtype
        /// bits before `writeBytes`. Each buffer is allocated once per
        /// batch size, sized to its tensor's element count, and reused
        /// every step so the timed training loop stays allocation-free,
        /// exactly like the ND arrays themselves.
        ///
        /// All four are `nil` when `the net's compute dtype == .float32`:
        /// there each ND array is Float32 too, so the host hands its raw
        /// Float32 bytes straight through with no conversion or scratch.
        ///
        /// The move feed never needs staging — it is int32 on both the
        /// host and the placeholder, so its Int32 bytes are always fed
        /// raw regardless of `the net's compute dtype`.
        let boardStaging: UnsafeMutableBufferPointer<UInt16>?
        let zStaging: UnsafeMutableBufferPointer<UInt16>?
        let vBaselineStaging: UnsafeMutableBufferPointer<UInt16>?
        let legalMaskStaging: UnsafeMutableBufferPointer<UInt16>?
    }

    /// Deallocate the four bf16 staging buffers a `BatchFeeds` owns.
    /// Each `UnsafeMutableBufferPointer` was hand-allocated in
    /// `feedsForBatch` (and is nil on `.float32`), so it must be
    /// explicitly freed when the owning `BatchFeeds` leaves the cache —
    /// on `resetNetwork`'s cache drop and on `deinit`. The ND arrays /
    /// tensor-data wrappers are ARC-managed and need no manual free.
    /// One batch size's `touched_rows` inputs: the compactor (with its
    /// reused scratch) and, per table, the arrays its four placeholders are
    /// fed from.
    private struct TouchedRowBatchFeeds {
        struct TableFeed {
            let table: TouchedRowTable
            let uniqueRows: MPSNDArray
            let slots: MPSNDArray
            let sources: MPSNDArray
            let realSlotMask: MPSNDArray
        }
        let compactor: EngramTouchedRows
        let tables: [TableFeed]
    }

    /// Write all of `values` into `array` (sized for exactly them). The
    /// touched-rows arrays always hold at least one element (a slot count
    /// is at least 1, a batch at least 64 lookups).
    private static func writeWholeArray<Element>(_ values: [Element], into array: MPSNDArray) {
        values.withUnsafeBufferPointer { buffer in
            guard let base = buffer.baseAddress, !buffer.isEmpty else {
                preconditionFailure("a touched-rows feed array holds at least one element")
            }
            array.writeBytes(UnsafeMutableRawPointer(mutating: base), strideBytes: nil)
        }
    }

    private static func freeBatchFeedsStaging(_ feeds: BatchFeeds) {
        for staging in [feeds.boardStaging, feeds.zStaging, feeds.vBaselineStaging, feeds.legalMaskStaging] {
            if let staging {
                staging.deinitialize()
                staging.deallocate()
            }
        }
    }
    private var feedCache: [Int: BatchFeeds] = [:]

    /// Compiled training-step executables, one per batch size. Built lazily on
    /// first use and reused for the trainer network's lifetime;
    /// `resetNetwork` clears them alongside `feedCache`. Accessed only on
    /// `executionQueue` (same as `feedCache`), so no extra locking. See
    /// GPU_UTILIZATION_PLAN.md (Phase 2).
    ///
    /// One executable serves every step type. It always computes the
    /// diagnostic reductions and always writes the KL probe's stash; which
    /// steps read the diagnostics back (`isDiagnosticsStep`) and which run the
    /// probe's forward (`isKLProbeStep`) is decided per step, outside the
    /// executable. It used to be one executable per (batch, diagnostics,
    /// KL stash) — up to four — and each compiled MPSGraph executable keeps
    /// its own heap for its intermediates, allocated at its first run and
    /// never returned: 4.1–4.6 GB each for a 6×3×3@64 net at batch 4096, so a
    /// run using three variants paid the training graph's working memory
    /// three times (≈ 12.5 GB). Measured with `--train-variant-benchmark`
    /// (experiments/20261122-memory-footprint): always computing the
    /// diagnostics costs ≈ 1.7 ms of GPU per step and the stash ≈ 0.5 ms
    /// (≈ 0.9 % together, 366.3 → 369.7 ms), for ≈ 8 GB less GPU memory.
    private var trainingExecutables: [Int: CheckedExecutable] = [:]
    /// Training-executable compiles awaiting their first step, for the
    /// `[GPU-ALLOC]` line each writes. Same `executionQueue` discipline as
    /// `trainingExecutables`, and cleared with it.
    private var trainingAllocationLedger = GPUAllocationFirstRunLedger<Int>()
    /// KL-probe subgraphs (per batch size) awaiting their first probe run.
    private var klProbeAllocationLedger = GPUAllocationFirstRunLedger<Int>()

    /// Mirror of `feedCache.count` updated on every cache mutation so a
    /// reader on a different queue can observe the size without
    /// touching the dictionary itself. Exposed via `feedCacheCount`
    /// for the periodic `[STATS]` line — a stable count of 1 across a
    /// session means the trainer is calling MPSGraph with one feed
    /// shape (i.e. shape-variance is not the cause of any pipeline
    /// re-specialization MPSGraph is doing).
    private let _feedCacheCount = SyncBox<Int>(0)
    var feedCacheCount: Int { _feedCacheCount.value }

    /// Readback scratch for the per-step scalar outputs (`totalLoss`,
    /// `policyLoss`, `valueLoss`, and the diagnostic `policyEntropy`).
    /// `runPreparedStep` asks MPSGraph to write each scalar directly
    /// into its slot here so the hot path does not allocate a fresh
    /// `[Float](1)` per output per step. Allocated once in `init` and
    /// freed in `deinit`; `resetNetwork` does not touch it (the scalar
    /// type is network-independent).
    private let lossReadbackScratchPtr: UnsafeMutablePointer<Float>
    private static let lossReadbackSlotTotal: Int = 0
    private static let lossReadbackSlotPolicy: Int = 1
    private static let lossReadbackSlotValue: Int = 2
    private static let lossReadbackSlotEntropy: Int = 3
    private static let lossReadbackSlotIllegalMassPenalty: Int = 4
    private static let lossReadbackSlotNonNeg: Int = 5
    private static let lossReadbackSlotGradNorm: Int = 6
    private static let lossReadbackSlotValueMean: Int = 7
    private static let lossReadbackSlotValueAbsMean: Int = 8
    private static let lossReadbackSlotPolicyHeadWNorm: Int = 9
    private static let lossReadbackSlotPLogitAbsMax: Int = 10
    private static let lossReadbackSlotPlayedMoveProb: Int = 11
    private static let lossReadbackSlotAdvMean: Int = 12
    private static let lossReadbackSlotAdvStd: Int = 13
    private static let lossReadbackSlotAdvMin: Int = 14
    private static let lossReadbackSlotAdvMax: Int = 15
    private static let lossReadbackSlotAdvFracPos: Int = 16
    private static let lossReadbackSlotAdvFracSmall: Int = 17
    private static let lossReadbackSlotPlayedMoveProbPosAdv: Int = 18
    private static let lossReadbackSlotPlayedMoveProbNegAdv: Int = 19
    private static let lossReadbackSlotPolicyLossWin: Int = 20
    private static let lossReadbackSlotPolicyLossLoss: Int = 21
    private static let lossReadbackSlotNonNegIllegal: Int = 22
    private static let lossReadbackSlotVelocityNorm: Int = 23
    private static let lossReadbackSlotValueProbWin: Int = 24
    private static let lossReadbackSlotValueProbDraw: Int = 25
    private static let lossReadbackSlotValueProbLoss: Int = 26
    private static let lossReadbackSlotPolicyLogitMean: Int = 27
    private static let lossReadbackSlotValueLogitMean: Int = 28
    private static let lossReadbackSlotAdvantageMeanSquare: Int = 29
    private static let lossReadbackSlotPolicyWeightUpMean: Int = 30
    private static let lossReadbackSlotPolicyWeightDownMean: Int = 31
    private static let lossReadbackSlotCount: Int = 32

    /// Reusable host-side staging buffers for replay-buffer samples.
    /// The trainer owns these buffers so real-data training can hop
    /// onto `executionQueue`, sample directly into stable storage, and
    /// feed MPSGraph without any additional ownership-transfer copy.
    private var replayBatchCapacity: Int = 0
    private var replayBatchBoards: UnsafeMutablePointer<Float>?
    private var replayBatchMoves: UnsafeMutablePointer<Int32>?
    private var replayBatchZs: UnsafeMutablePointer<Float>?
    /// The sampled positions' stored credits; filled only by a step under
    /// `PolicyMoveCredit.valueChange`.
    private var replayBatchPolicyCredits: UnsafeMutablePointer<Float>?
    private var replayBatchLegalMasks: UnsafeMutablePointer<Float>?

    // Per-position observability metadata staging buffers — populated
    // only on stats-collection batches (every Nth, when
    // `batchStatsInterval > 0`). Allocated alongside the training
    // buffers so they're sized in lock-step with batchSize.
    private var replayBatchPlies: UnsafeMutablePointer<UInt16>?
    private var replayBatchGameLengths: UnsafeMutablePointer<UInt16>?
    private var replayBatchTaus: UnsafeMutablePointer<Float>?
    private var replayBatchHashes: UnsafeMutablePointer<UInt64>?
    private var replayBatchWorkerGameIds: UnsafeMutablePointer<UInt32>?
    private var replayBatchMaterialCounts: UnsafeMutablePointer<UInt8>?

    /// How often (in training steps) to compute the per-batch statistics
    /// and the graph diagnostics (`isBatchStatsStep` / `isDiagnosticsStep`
    /// add the fixed step-line steps). 0: no batch statistics; diagnostics
    /// every `diagnosticsFallbackInterval` steps. The `[BATCH-STATS]` line
    /// itself is written by the step-line writers (`BatchStatsLogLine`), not
    /// here. Live-tunable from the UI or from
    /// `TrainingParameters.batchStatsInterval`.
    var batchStatsInterval: Int = 10

    /// The latest batch-stats summary and its unique-position percent, as
    /// one value: written on the trainer's queue on every batch-stats step,
    /// read by the step-line writers (the CLI runners between steps, the
    /// GUI ticker task on every line) and the GUI `results.json` recorder.
    /// Under one lock so a reader never sees a summary from one step with
    /// a percent from another.
    private struct LatestBatchStats: Sendable {
        var summary: ReplayBuffer.BatchStatsSummary?
        var uniquePct: Double
    }
    private let latestBatchStats = SyncBox(LatestBatchStats(summary: nil, uniquePct: .nan))

    /// Last computed unique-position percent (0..1) for surfacing in
    /// the regular `[STATS]` line. NaN until the first stats-collection
    /// batch lands.
    var lastBatchStatsUniquePct: Double { latestBatchStats.value.uniquePct }
    /// Last full batch-stats summary (its `step` says which trainer step it
    /// describes). Nil until the first stats batch lands.
    var lastBatchStatsSummary: ReplayBuffer.BatchStatsSummary? { latestBatchStats.value.summary }

    // Per-step phase timings, accumulated within the current
    // batchStatsInterval window. Reset on every emit. Touched only
    // from inside `enqueue { ... }` closures (the trainer's serial
    // executor), so plain `var` is sufficient.
    private var phase1WallTimesMs: [Double] = []
    private var phase2WallTimesMs: [Double] = []
    private var phase3WallTimesMs: [Double] = []
    private var legalMaskLoopMsTimes: [Double] = []
    /// Pipeline-feasibility probe (GPU_UTILIZATION_PLAN Phase 3): pure CPU
    /// `executable.encode(...)` time vs the `commit + waitUntilCompleted` GPU
    /// wall, per training step. The encode call is documented async (returns
    /// after encoding, before the GPU runs), so these cleanly separate
    /// CPU-encode from GPU-execution — the number that decides whether a
    /// single-encoder pipeline can outpace the GPU (encode ≪ gpuWait) or whether
    /// we need parallel encoders / it's GPU-bound. Accumulated per step, emitted
    /// as `[ENCODE-COST]` on diagnostics steps.
    private var encodeMsTimes: [Double] = []
    private var gpuWaitMsTimes: [Double] = []
    /// Inter-step wall time: gap from the moment one training batch
    /// completes (after phase 3) to the same moment of the next.
    /// Captures everything `p1ms + p2ms + p3ms` doesn't — caller-side
    /// dispatch latency, awaits between phases, replay-ratio-controller
    /// throttle sleeps, any idle time before the next call lands. The
    /// first step has no prior reference so its delta is skipped.
    private var interStepWallTimesMs: [Double] = []
    /// Wall-clock time at which the most recent training step completed
    /// (end of phase 3). 0 means "no prior step yet" — used to skip
    /// the first delta after session start.
    private var lastTrainStepCompletedAt: CFAbsoluteTime = 0

    // Cached scratch for the synthetic-data sweep path
    // (`internalTrainStep(batchSize:)`). Reused across calls instead
    // of being freshly allocated each step.
    private var syntheticBoards: [Float] = []
    private var syntheticMoves: [Int32] = []
    private var syntheticZs: [Float] = []
    private var syntheticVBaselines: [Float] = []
    private var syntheticLegalMasks: [Float] = []
    private var syntheticEngramIndices: [Int32] = []

    // MARK: Init

    init(
        dropoutStream: DCMRandom,
        // Every production trainer is built through `TrainerHyperparameters`
        // with explicit values; these defaults serve tests and the timing
        // sweeps, and each training-parameter default is read from its
        // declaration so the two cannot drift apart.
        learningRate: Float = Float(LearningRate.declaredDefault),
        entropyRegularizationCoeff: Float = Float(EntropyBonus.declaredDefault),
        drawPenalty: Float = Float(DrawPenalty.declaredDefault),
        weightDecayC: Float = Float(WeightDecay.declaredDefault),
        gradClipMaxNorm: Float = Float(GradClipMaxNorm.declaredDefault),
        relativeGradientCap: RelativeGradientCapSettings = .declaredDefaults,
        policyLossWeight: Float = ChessTrainer.policyLossWeightDefault,
        valueLossWeight: Float = ChessTrainer.valueLossWeightDefault,
        illegalMassPenaltyWeight: Float = Float(IllegalMassWeight.declaredDefault),
        policyLabelSmoothingEpsilon: Float = Float(PolicyLabelSmoothingEpsilon.declaredDefault),
        policyLabelSmoothingMode: PolicyLabelSmoothingMode = PolicyLabelSmoothingMode(
            persistedRawValue: PolicyLabelSmoothingModeParameter.declaredDefault
        ),
        policyLabelSmoothingPerMove: Float = Float(PolicyLabelSmoothingPerMove.declaredDefault),
        policyLabelSmoothingPerMoveCap: Float = Float(PolicyLabelSmoothingPerMoveCap.declaredDefault),
        valueLabelSmoothingEpsilon: Float = Float(ValueLabelSmoothingEpsilon.declaredDefault),
        momentumCoeff: Float = Float(MomentumCoeff.declaredDefault),
        negativeAdvantagePolicyLoss: NegativeAdvantagePolicyLoss = NegativeAdvantagePolicyLoss(
            persistedRawValue: NegativeAdvantagePolicyLossParameter.declaredDefault
        ),
        policyMoveCredit: PolicyMoveCreditSettings = PolicyMoveCreditSettings(
            mode: PolicyMoveCredit(persistedRawValue: PolicyMoveCreditParameter.declaredDefault),
            lambda: PolicyMoveCreditLambda.declaredDefault
        ),
        sqrtBatchScalingForLR: Bool = SqrtBatchScalingLR.declaredDefault,
        lrWarmupSteps: Int = LRWarmupSteps.declaredDefault,
        arch: NetworkArchitecture = .current,
        initialization: WeightInitialization,
        executableOptimizationLevel: MPSGraphOptimization = .level1,
        splitWorkingWeightSync: Bool = true,
        disableAutoLayoutConversion: Bool = false,
        reducedPrecisionFastMathRaw: UInt? = nil,
        engramTableOptimizer: EngramTableOptimizer = .denseWithMomentum
    ) throws {
        self._engramTableOptimizer = SyncBox(engramTableOptimizer)
        self.dropoutStream = dropoutStream
        self.learningRate = learningRate
        self.entropyRegularizationCoeff = entropyRegularizationCoeff
        self.drawPenalty = drawPenalty
        self._weightDecayC = SyncBox(weightDecayC)
        self._gradClipMaxNorm = SyncBox(gradClipMaxNorm)
        self._relativeGradientCap = SyncBox(relativeGradientCap)
        self.policyLossWeight = policyLossWeight
        self.valueLossWeight = valueLossWeight
        self.illegalMassPenaltyWeight = illegalMassPenaltyWeight
        self.policyLabelSmoothingEpsilon = policyLabelSmoothingEpsilon
        self.policyLabelSmoothingMode = policyLabelSmoothingMode
        self.policyLabelSmoothingPerMove = policyLabelSmoothingPerMove
        self.policyLabelSmoothingPerMoveCap = policyLabelSmoothingPerMoveCap
        self.valueLabelSmoothingEpsilon = valueLabelSmoothingEpsilon
        self.momentumCoeff = momentumCoeff
        self._negativeAdvantagePolicyLoss = SyncBox(negativeAdvantagePolicyLoss)
        self._policyMoveCredit = SyncBox(policyMoveCredit)
        self.sqrtBatchScalingForLR = sqrtBatchScalingForLR
        self.lrWarmupSteps = lrWarmupSteps
        self.arch = arch
        self.engramIndexPlaneRowCounts = arch.engram?.branches.flatMap { $0.heads.map(\.rows) } ?? []
        self.executableOptimizationLevel = executableOptimizationLevel
        self.splitWorkingWeightSync = splitWorkingWeightSync
        self.disableAutoLayoutConversion = disableAutoLayoutConversion
        self.reducedPrecisionFastMathRaw = reducedPrecisionFastMathRaw
        let net = try ChessNetwork(arch: arch, bnMode: .training, initialization: initialization,
                                   disableAutoLayoutConversion: disableAutoLayoutConversion,
                                   reducedPrecisionFastMathRaw: reducedPrecisionFastMathRaw)
        net.commandQueue.label = "ChessTrainer.net(init)"
        self.networkBox = SyncBox(net)
        // Layer names for `[DYNAMICS]`: the plan's trainable entries, which the
        // network build checked position for position against its trainable
        // variables (`validateAgainstPlan`; trainables come first in the plan).
        // Derived from the architecture, so any model this app builds is
        // covered — groups, SE styles, head styles alike.
        let trainableTensorNames = arch.weightTensorPlan().prefix(net.trainableVariables.count).map(\.name)
        let dynamicsLayout = TrainingDynamicsLayout(tensorNames: Array(trainableTensorNames))
        self.dynamicsLog = TrainingDynamicsLog(layout: dynamicsLayout)
        self.engramTelemetry = try arch.engram.map { configuration in
            EngramTelemetryLog(window: try EngramTelemetryWindow(
                configuration: configuration, trainableTensorNames: Array(trainableTensorNames)))
        }
        let built = try withLargeBuildStack {
            try Self.buildTrainingOps(network: net, splitTrainableWorkingSync: splitWorkingWeightSync,
                                      engramTableOptimizer: engramTableOptimizer)
        }
        self.movePlayedPlaceholder = built.movePlayed
        self.zPlaceholder = built.z
        self.policyCreditPlaceholder = built.policyCredit
        self.policyUniformWeightPlaceholder = built.policyUniformWeight
        self.vBaselinePlaceholder = built.vBaseline
        self.legalMaskPlaceholder = built.legalMask
        self.lrPlaceholder = built.lr
        self.entropyCoeffPlaceholder = built.entropyCoeff
        self.weightDecayPlaceholder = built.weightDecay
        self.gradClipMaxNormPlaceholder = built.gradClipMaxNorm
        self.policyLossWeightPlaceholder = built.policyLossWeight
        self.valueLossWeightPlaceholder = built.valueLossWeight
        self.illegalMassWeightPlaceholder = built.illegalMassWeight
        self.labelSmoothingEpsilonPlaceholder = built.labelSmoothingEpsilon
        self.policyLabelSmoothingPerMoveSelectorPlaceholder = built.policyLabelSmoothingPerMoveSelector
        self.policyLabelSmoothingPerMovePlaceholder = built.policyLabelSmoothingPerMove
        self.policyLabelSmoothingPerMoveCapPlaceholder = built.policyLabelSmoothingPerMoveCap
        self.valueLabelSmoothingEpsilonPlaceholder = built.valueLabelSmoothingEpsilon
        self.momentumPlaceholder = built.momentum
        self.negativeAdvantagePolicyLossSelectorPlaceholder = built.negativeAdvantagePolicyLossSelector
        self.engramTableOptimizerFeeds = Self.makeEngramTableOptimizerFeeds(
            lrMultiplier: built.engramTableLRMultiplier, weightDecay: built.engramTableWeightDecay,
            device: net.metalDevice)
        self.engramValueProjectionDecayFeed = Self.makeScalarDecayFeed(
            built.engramValueProjectionWeightDecay, label: "trainer.scalar.engramValueProjectionWeightDecay",
            device: net.metalDevice)
        self.engramKeyProjectionDecayFeed = Self.makeScalarDecayFeed(
            built.engramKeyProjectionWeightDecay, label: "trainer.scalar.engramKeyProjectionWeightDecay",
            device: net.metalDevice)
        self.engramBranchStatisticsTensor = built.engramBranchStatistics
        self.engramBranchStatisticsNames = net.engramBranchTensors.map(\.name)
        self.velocityVariables = built.velocityVariables
        self.touchedRowTables = built.touchedRowTables
        self.dynamicsLayerHasMomentum = dynamicsLayout.layerHasMomentum(
            momentumFreeTensors: built.momentumFreeTrainableIndices)
        self.velocityLoadPlaceholders = built.velocityLoadPlaceholders
        self.velocityLoadAssignOps = built.velocityLoadAssignOps
        self.velocityLoadStaging = built.velocityLoadStaging
        self.masterVariables = built.masterVariables
        self.engramTableStateTensors = try Self.buildEngramTableStateTensors(
            network: net, masterVariables: built.masterVariables)
        self.masterLoadPlaceholders = built.masterLoadPlaceholders
        self.masterLoadAssignOps = built.masterLoadAssignOps
        self.masterLoadStaging = built.masterLoadStaging
        self.syncMastersOps = built.syncMastersOps
        self.totalLoss = built.totalLoss
        self.policyLossTensor = built.policyLoss
        self.valueLossTensor = built.valueLoss
        self.policyEntropyTensor = built.policyEntropy
        self.policySoftmaxLegalTensor = built.policySoftmaxLegal
        self.illegalMassPenaltyTensor = built.illegalMassPenalty
        self.policyNonNegCountTensor = built.policyNonNegCount
        self.policyNonNegIllegalCountTensor = built.policyNonNegIllegalCount
        self.gradGlobalNormTensor = built.gradGlobalNorm
        self.trainableGradientTensors = built.trainableGradients
        self.valueMeanTensor = built.valueMean
        self.valueAbsMeanTensor = built.valueAbsMean
        self.valueProbWinTensor = built.valueProbWin
        self.valueProbDrawTensor = built.valueProbDraw
        self.valueProbLossTensor = built.valueProbLoss
        self.policyHeadWeightNormTensor = built.policyHeadWeightNorm
        self.policyLogitAbsMaxTensor = built.policyLogitAbsMax
        self.playedMoveProbTensor = built.playedMoveProb
        self.playedMoveProbPosAdvTensor = built.playedMoveProbPosAdv
        self.playedMoveProbNegAdvTensor = built.playedMoveProbNegAdv
        self.advantageMeanTensor = built.advantageMean
        self.advantageStdTensor = built.advantageStd
        self.advantageMinTensor = built.advantageMin
        self.advantageMaxTensor = built.advantageMax
        self.advantageFracPosTensor = built.advantageFracPos
        self.advantageFracSmallTensor = built.advantageFracSmall
        self.advantageRawTensor = built.advantageRaw
        self.advantageMeanSquareTensor = built.advantageMeanSquare
        self.policyLossWinTensor = built.policyLossWin
        self.policyLossLossTensor = built.policyLossLoss
        self.velocityGlobalNormTensor = built.velocityGlobalNorm
        self.parameterDynamics = built.parameterDynamics
        self.policyLogitMeanTensor = built.policyLogitMean
        self.valueLogitMeanTensor = built.valueLogitMean
        self.policyWeightUpMeanTensor = built.policyWeightUpMean
        self.policyWeightDownMeanTensor = built.policyWeightDownMean
        self.trainingStepAssignOps = built.assignOps
        // Experiment: when the working-weight sync is split out of the fused
        // executable, build the separate `working = cast(master)` assigns here
        // (no-op / empty unless splitWorkingWeightSync && bf16).
        if splitWorkingWeightSync {
            self.workingSyncOps = Self.buildWorkingSyncOps(
                net: net, masterVariables: built.masterVariables, arch: arch,
                touchedRowTables: built.touchedRowTables)
        }

        // Scalar ND arrays for the hyperparameter feeds, reused every step.
        // Every scalar hyperparameter placeholder (lr, entropyCoeff,
        // weightDecay, gradClipMaxNorm, the policy/value/illegal loss
        // weights, the label-smoothing epsilons, the per-move policy
        // smoothing selector / mass / cap, momentum,
        // negative-advantage policy loss selector) is fp32 in the graph build — the optimizer
        // scalars because the update runs in fp32, the loss-side ones because
        // the loss path runs in the heads' fp32 tail dtype — so every ND array
        // is fp32 and `buildFeeds` writes the raw `Float`, unrounded.
        let scalarFeedDesc = MPSNDArrayDescriptor(
            dataType: .float32,
            shape: [1]
        )
        let lrND = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        lrND.label = "trainer.scalar.lr (init)"
        self.lrNDArray = lrND
        self.lrTensorData = MPSGraphTensorData(lrND)
        let entropyND = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        entropyND.label = "trainer.scalar.entropyCoeff (init)"
        self.entropyCoeffNDArray = entropyND
        self.entropyCoeffTensorData = MPSGraphTensorData(entropyND)
        let weightDecayND = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        weightDecayND.label = "trainer.scalar.weightDecay (init)"
        self.weightDecayNDArray = weightDecayND
        self.weightDecayTensorData = MPSGraphTensorData(weightDecayND)
        let gradClipND = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        gradClipND.label = "trainer.scalar.gradClipMaxNorm (init)"
        self.gradClipMaxNormNDArray = gradClipND
        self.gradClipMaxNormTensorData = MPSGraphTensorData(gradClipND)
        let policyLossWeightND = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        policyLossWeightND.label = "trainer.scalar.policyLossWeight (init)"
        self.policyLossWeightNDArray = policyLossWeightND
        self.policyLossWeightTensorData = MPSGraphTensorData(policyLossWeightND)
        let valueLossWeightND = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        valueLossWeightND.label = "trainer.scalar.valueLossWeight (init)"
        self.valueLossWeightNDArray = valueLossWeightND
        self.valueLossWeightTensorData = MPSGraphTensorData(valueLossWeightND)
        let illegalMassWeightND = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        illegalMassWeightND.label = "trainer.scalar.illegalMassWeight (init)"
        self.illegalMassWeightNDArray = illegalMassWeightND
        self.illegalMassWeightTensorData = MPSGraphTensorData(illegalMassWeightND)
        let labelSmoothingND = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        labelSmoothingND.label = "trainer.scalar.labelSmoothingEpsilon (init)"
        self.labelSmoothingEpsilonNDArray = labelSmoothingND
        self.labelSmoothingEpsilonTensorData = MPSGraphTensorData(labelSmoothingND)
        let perMoveSelectorND = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        perMoveSelectorND.label = "trainer.scalar.policyLabelSmoothingPerMoveSelector (init)"
        self.policyLabelSmoothingPerMoveSelectorNDArray = perMoveSelectorND
        self.policyLabelSmoothingPerMoveSelectorTensorData = MPSGraphTensorData(perMoveSelectorND)
        let perMoveND = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        perMoveND.label = "trainer.scalar.policyLabelSmoothingPerMove (init)"
        self.policyLabelSmoothingPerMoveNDArray = perMoveND
        self.policyLabelSmoothingPerMoveTensorData = MPSGraphTensorData(perMoveND)
        let perMoveCapND = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        perMoveCapND.label = "trainer.scalar.policyLabelSmoothingPerMoveCap (init)"
        self.policyLabelSmoothingPerMoveCapNDArray = perMoveCapND
        self.policyLabelSmoothingPerMoveCapTensorData = MPSGraphTensorData(perMoveCapND)
        let valueLabelSmoothingND = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        valueLabelSmoothingND.label = "trainer.scalar.valueLabelSmoothingEpsilon (init)"
        self.valueLabelSmoothingEpsilonNDArray = valueLabelSmoothingND
        self.valueLabelSmoothingEpsilonTensorData = MPSGraphTensorData(valueLabelSmoothingND)
        let momentumND = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        momentumND.label = "trainer.scalar.momentum (init)"
        self.momentumNDArray = momentumND
        self.momentumTensorData = MPSGraphTensorData(momentumND)
        let negativeAdvantagePolicyLossSelectorND = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        negativeAdvantagePolicyLossSelectorND.label = "trainer.scalar.negativeAdvantagePolicyLossSelector (init)"
        self.negativeAdvantagePolicyLossSelectorNDArray = negativeAdvantagePolicyLossSelectorND
        self.negativeAdvantagePolicyLossSelectorTensorData = MPSGraphTensorData(negativeAdvantagePolicyLossSelectorND)
        let policyUniformWeightND = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        policyUniformWeightND.label = "trainer.scalar.policyUniformWeight (init)"
        self.policyUniformWeightNDArray = policyUniformWeightND
        self.policyUniformWeightTensorData = MPSGraphTensorData(policyUniformWeightND)

        let lossPtr = UnsafeMutablePointer<Float>.allocate(
            capacity: Self.lossReadbackSlotCount
        )
        lossPtr.initialize(repeating: 0, count: Self.lossReadbackSlotCount)
        self.lossReadbackScratchPtr = lossPtr

        // Seed the fp32 masters from the freshly-built (He/Glorot-init) bf16
        // working weights so the first trainStep accumulates from the real
        // init, not from zero. No-op under `.float32`. Not yet on
        // `executionQueue`, so wrap in a sync hop. The dropout RNG state is
        // seeded in the same hop (no-op on graphs without dropout nodes).
        try executionQueue.sync {
            try self.runSyncMastersOnQueue()
            try self.runDropoutSeedOnQueue()
        }
    }

    deinit {
        // Free the bf16 staging each cached BatchFeeds owns (nil on
        // .float32). The ND arrays themselves are ARC-managed.
        for (_, feeds) in feedCache {
            Self.freeBatchFeedsStaging(feeds)
        }
        lossReadbackScratchPtr.deinitialize(count: Self.lossReadbackSlotCount)
        lossReadbackScratchPtr.deallocate()
        if let ptr = replayBatchBoards {
            ptr.deinitialize(count: replayBatchCapacity * arch.inputPlanes * ChessNetwork.boardSize * ChessNetwork.boardSize)
            ptr.deallocate()
        }
        if let ptr = replayBatchMoves {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchZs {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchPolicyCredits {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchLegalMasks {                              // <-- add
            ptr.deinitialize(count: replayBatchCapacity * ChessNetwork.policySize)
            ptr.deallocate()
        }
        if let ptr = replayBatchPlies {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchGameLengths {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchTaus {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchHashes {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchWorkerGameIds {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchMaterialCounts {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
    }

    /// Tear down the current training-mode network and build a fresh one
    /// initialized as `initialization` says: a drawn or given init seed (the
    /// start of a sweep, so each run starts from fresh weights rather than
    /// whatever the previous run left behind), or `overwrittenByLoad` when the
    /// caller loads trainer weights right after. Throws if the underlying
    /// ChessNetwork init fails (Metal/device problems) or if gradient lookup
    /// fails for any trainable variable.
    func resetNetwork(initialization: WeightInitialization) async throws {
        noteWeightsReplaced()
        try await enqueue {
            try self.internalResetNetwork(initialization: initialization)
        }
    }

    /// `resetNetwork(initialization:)` building the new training graph for
    /// `engramTableOptimizer` (plan S8: the GUI's start paths, which reset and
    /// then load anyway, build for the run's settings here).
    func resetNetwork(initialization: WeightInitialization, engramTableOptimizer: EngramTableOptimizer) async throws {
        noteWeightsReplaced()
        let previous = self.engramTableOptimizer
        try await enqueue {
            self._engramTableOptimizer.value = engramTableOptimizer
            try self.internalResetNetwork(initialization: initialization)
        }
        if previous != engramTableOptimizer, TrainerVelocityLayout.hasEngramTables(arch) {
            SessionLogger.shared.log(
                "[PARAM] engram table optimizer: trainer rebuilt \(previous.logFields) -> \(engramTableOptimizer.logFields) "
                + "(Engram model; network reset for a load)")
        }
    }

    /// Throws unless the trainer's graph is built for `inForce` — the check a
    /// run start makes after building or rebuilding the trainer, so a missed
    /// rebuild is a refused start, never training under other settings.
    func requireEngramTableOptimizer(_ inForce: EngramTableOptimizer) throws {
        let built = engramTableOptimizer
        guard built == inForce else {
            throw ChessTrainerError.engramTableOptimizerMismatch(built: built, inForce: inForce)
        }
    }

    /// Rebuild the training graph for `optimizer`, keeping everything the
    /// trainer holds: weights and fp32 masters, velocity (converted to the
    /// new layout, `loadTrainerWeights`), the completed-step clock, the
    /// gradient-norm history, the dropout Philox state and the dropout
    /// stream. The GUI's continue-after-Stop and keep-trainer starts use it
    /// when the settings changed since the trainer was built (plan S8). The
    /// batch-hash chain and the advantage-power window restart, as on any
    /// network reset. A no-op when the settings already match, or on a model
    /// without Engram tables, whose graph they do not change (only the
    /// recorded settings are updated). Caller MUST have paused training.
    /// Returns whether the graph was rebuilt.
    @discardableResult
    func rebuild(forEngramTableOptimizer optimizer: EngramTableOptimizer) async throws -> Bool {
        let previous = engramTableOptimizer
        guard previous != optimizer else { return false }
        guard TrainerVelocityLayout.hasEngramTables(arch) else {
            try await enqueue { self._engramTableOptimizer.value = optimizer }
            return false
        }
        let previousLayout = velocityLayout
        // The rebuild keeps the weights, so it keeps their identity: re-stamp
        // it after the reset and load mark the weights replaced, or exports
        // that attribute the weights (analysis, the Lichess bot's trainer
        // snapshots) would refuse the trainer until another operation stamps
        // it — and a Continue or Keep Trainer start stamps none.
        // Only an identity that named these weights is re-stamped: a trainer
        // already awaiting its identity keeps waiting (its `identifier`
        // still names weights it replaced).
        let identity = weightIdentityState.awaitingIdentity ? nil : identifier
        let state = try await exportTrainerWeights()
        let dropoutState = try await captureDropoutState()
        let stream = try await dropoutStreamState()
        let history = try await exportGradNormHistory()
        let clock = completedTrainSteps
        try await resetNetwork(initialization: .overwrittenByLoad, engramTableOptimizer: optimizer)
        try await loadTrainerWeights(state)
        completedTrainSteps = clock
        try await restoreDropoutState(dropoutState)
        try await restoreDropoutStreamState(stream)
        try await restoreGradNormHistory(history)
        if let identity { identifier = identity }
        SessionLogger.shared.log(
            "[PARAM] engram table optimizer: trainer rebuilt \(previous.logFields) -> \(optimizer.logFields) (Engram "
            + "model; weights, masters, clock, dropout and gradient-norm history kept; velocity layout "
            + "\(previousLayout.logToken) -> \(velocityLayout.logToken))")
        return true
    }

    private func internalResetNetwork(initialization: WeightInitialization) throws {
        let net = try ChessNetwork(arch: arch, bnMode: .training, initialization: initialization,
                                   disableAutoLayoutConversion: disableAutoLayoutConversion,
                                   reducedPrecisionFastMathRaw: reducedPrecisionFastMathRaw)
        net.commandQueue.label = "ChessTrainer.net(reset)"
        networkBox.value = net
        let built = try withLargeBuildStack {
            try Self.buildTrainingOps(network: net, splitTrainableWorkingSync: self.splitWorkingWeightSync,
                                      engramTableOptimizer: self.engramTableOptimizer)
        }
        self.movePlayedPlaceholder = built.movePlayed
        self.zPlaceholder = built.z
        self.policyCreditPlaceholder = built.policyCredit
        self.policyUniformWeightPlaceholder = built.policyUniformWeight
        self.vBaselinePlaceholder = built.vBaseline
        self.legalMaskPlaceholder = built.legalMask
        self.lrPlaceholder = built.lr
        self.entropyCoeffPlaceholder = built.entropyCoeff
        self.weightDecayPlaceholder = built.weightDecay
        self.gradClipMaxNormPlaceholder = built.gradClipMaxNorm
        self.policyLossWeightPlaceholder = built.policyLossWeight
        self.valueLossWeightPlaceholder = built.valueLossWeight
        self.illegalMassWeightPlaceholder = built.illegalMassWeight
        self.labelSmoothingEpsilonPlaceholder = built.labelSmoothingEpsilon
        self.policyLabelSmoothingPerMoveSelectorPlaceholder = built.policyLabelSmoothingPerMoveSelector
        self.policyLabelSmoothingPerMovePlaceholder = built.policyLabelSmoothingPerMove
        self.policyLabelSmoothingPerMoveCapPlaceholder = built.policyLabelSmoothingPerMoveCap
        self.valueLabelSmoothingEpsilonPlaceholder = built.valueLabelSmoothingEpsilon
        self.momentumPlaceholder = built.momentum
        self.negativeAdvantagePolicyLossSelectorPlaceholder = built.negativeAdvantagePolicyLossSelector
        self.engramTableOptimizerFeeds = Self.makeEngramTableOptimizerFeeds(
            lrMultiplier: built.engramTableLRMultiplier, weightDecay: built.engramTableWeightDecay,
            device: net.metalDevice)
        self.engramValueProjectionDecayFeed = Self.makeScalarDecayFeed(
            built.engramValueProjectionWeightDecay, label: "trainer.scalar.engramValueProjectionWeightDecay",
            device: net.metalDevice)
        self.engramKeyProjectionDecayFeed = Self.makeScalarDecayFeed(
            built.engramKeyProjectionWeightDecay, label: "trainer.scalar.engramKeyProjectionWeightDecay",
            device: net.metalDevice)
        self.engramBranchStatisticsTensor = built.engramBranchStatistics
        self.engramBranchStatisticsNames = net.engramBranchTensors.map(\.name)
        self.velocityVariables = built.velocityVariables
        self.touchedRowTables = built.touchedRowTables
        self.dynamicsLayerHasMomentum = dynamicsLog.layout.layerHasMomentum(
            momentumFreeTensors: built.momentumFreeTrainableIndices)
        self.velocityLoadPlaceholders = built.velocityLoadPlaceholders
        self.velocityLoadAssignOps = built.velocityLoadAssignOps
        self.velocityLoadStaging = built.velocityLoadStaging
        self.masterVariables = built.masterVariables
        self.engramTableStateTensors = try Self.buildEngramTableStateTensors(
            network: net, masterVariables: built.masterVariables)
        self.masterLoadPlaceholders = built.masterLoadPlaceholders
        self.masterLoadAssignOps = built.masterLoadAssignOps
        self.masterLoadStaging = built.masterLoadStaging
        self.syncMastersOps = built.syncMastersOps
        self.totalLoss = built.totalLoss
        self.policyLossTensor = built.policyLoss
        self.valueLossTensor = built.valueLoss
        self.policyEntropyTensor = built.policyEntropy
        self.policySoftmaxLegalTensor = built.policySoftmaxLegal
        self.illegalMassPenaltyTensor = built.illegalMassPenalty
        self.policyNonNegCountTensor = built.policyNonNegCount
        self.policyNonNegIllegalCountTensor = built.policyNonNegIllegalCount
        self.gradGlobalNormTensor = built.gradGlobalNorm
        self.trainableGradientTensors = built.trainableGradients
        self.valueMeanTensor = built.valueMean
        self.valueAbsMeanTensor = built.valueAbsMean
        self.valueProbWinTensor = built.valueProbWin
        self.valueProbDrawTensor = built.valueProbDraw
        self.valueProbLossTensor = built.valueProbLoss
        self.policyHeadWeightNormTensor = built.policyHeadWeightNorm
        self.policyLogitAbsMaxTensor = built.policyLogitAbsMax
        self.playedMoveProbTensor = built.playedMoveProb
        self.playedMoveProbPosAdvTensor = built.playedMoveProbPosAdv
        self.playedMoveProbNegAdvTensor = built.playedMoveProbNegAdv
        self.advantageMeanTensor = built.advantageMean
        self.advantageStdTensor = built.advantageStd
        self.advantageMinTensor = built.advantageMin
        self.advantageMaxTensor = built.advantageMax
        self.advantageFracPosTensor = built.advantageFracPos
        self.advantageFracSmallTensor = built.advantageFracSmall
        self.advantageRawTensor = built.advantageRaw
        self.advantageMeanSquareTensor = built.advantageMeanSquare
        self.policyLossWinTensor = built.policyLossWin
        self.policyLossLossTensor = built.policyLossLoss
        self.velocityGlobalNormTensor = built.velocityGlobalNorm
        self.parameterDynamics = built.parameterDynamics
        self.policyLogitMeanTensor = built.policyLogitMean
        self.valueLogitMeanTensor = built.valueLogitMean
        self.policyWeightUpMeanTensor = built.policyWeightUpMean
        self.policyWeightDownMeanTensor = built.policyWeightDownMean
        self.trainingStepAssignOps = built.assignOps
        // Rebuild the split working-sync ops against the fresh network (stale
        // ops from the previous net must not be reused).
        self.workingSyncOps = splitWorkingWeightSync
            ? Self.buildWorkingSyncOps(net: net, masterVariables: built.masterVariables, arch: arch,
                                       touchedRowTables: built.touchedRowTables)
            : []
        // Rebuild the scalar feeds against the new network's device so the
        // new graph's placeholders map to fresh wrappers. All fp32, as in the
        // designated init.
        let scalarFeedDesc = MPSNDArrayDescriptor(
            dataType: .float32,
            shape: [1]
        )
        self.lrNDArray = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        self.lrNDArray.label = "trainer.scalar.lr (reset)"
        self.lrTensorData = MPSGraphTensorData(lrNDArray)
        self.entropyCoeffNDArray = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        self.entropyCoeffNDArray.label = "trainer.scalar.entropyCoeff (reset)"
        self.entropyCoeffTensorData = MPSGraphTensorData(entropyCoeffNDArray)
        self.weightDecayNDArray = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        self.weightDecayNDArray.label = "trainer.scalar.weightDecay (reset)"
        self.weightDecayTensorData = MPSGraphTensorData(weightDecayNDArray)
        self.gradClipMaxNormNDArray = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        self.gradClipMaxNormNDArray.label = "trainer.scalar.gradClipMaxNorm (reset)"
        self.gradClipMaxNormTensorData = MPSGraphTensorData(gradClipMaxNormNDArray)
        self.policyLossWeightNDArray = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        self.policyLossWeightNDArray.label = "trainer.scalar.policyLossWeight (reset)"
        self.policyLossWeightTensorData = MPSGraphTensorData(policyLossWeightNDArray)
        self.valueLossWeightNDArray = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        self.valueLossWeightNDArray.label = "trainer.scalar.valueLossWeight (reset)"
        self.valueLossWeightTensorData = MPSGraphTensorData(valueLossWeightNDArray)
        self.illegalMassWeightNDArray = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        self.illegalMassWeightNDArray.label = "trainer.scalar.illegalMassWeight (reset)"
        self.illegalMassWeightTensorData = MPSGraphTensorData(illegalMassWeightNDArray)
        self.labelSmoothingEpsilonNDArray = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        self.labelSmoothingEpsilonNDArray.label = "trainer.scalar.labelSmoothingEpsilon (reset)"
        self.labelSmoothingEpsilonTensorData = MPSGraphTensorData(labelSmoothingEpsilonNDArray)
        self.policyLabelSmoothingPerMoveSelectorNDArray = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        self.policyLabelSmoothingPerMoveSelectorNDArray.label = "trainer.scalar.policyLabelSmoothingPerMoveSelector (reset)"
        self.policyLabelSmoothingPerMoveSelectorTensorData = MPSGraphTensorData(policyLabelSmoothingPerMoveSelectorNDArray)
        self.policyLabelSmoothingPerMoveNDArray = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        self.policyLabelSmoothingPerMoveNDArray.label = "trainer.scalar.policyLabelSmoothingPerMove (reset)"
        self.policyLabelSmoothingPerMoveTensorData = MPSGraphTensorData(policyLabelSmoothingPerMoveNDArray)
        self.policyLabelSmoothingPerMoveCapNDArray = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        self.policyLabelSmoothingPerMoveCapNDArray.label = "trainer.scalar.policyLabelSmoothingPerMoveCap (reset)"
        self.policyLabelSmoothingPerMoveCapTensorData = MPSGraphTensorData(policyLabelSmoothingPerMoveCapNDArray)
        self.valueLabelSmoothingEpsilonNDArray = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        self.valueLabelSmoothingEpsilonNDArray.label = "trainer.scalar.valueLabelSmoothingEpsilon (reset)"
        self.valueLabelSmoothingEpsilonTensorData = MPSGraphTensorData(valueLabelSmoothingEpsilonNDArray)
        self.momentumNDArray = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        self.momentumNDArray.label = "trainer.scalar.momentum (reset)"
        self.momentumTensorData = MPSGraphTensorData(momentumNDArray)
        self.negativeAdvantagePolicyLossSelectorNDArray = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        self.negativeAdvantagePolicyLossSelectorNDArray.label = "trainer.scalar.negativeAdvantagePolicyLossSelector (reset)"
        self.negativeAdvantagePolicyLossSelectorTensorData = MPSGraphTensorData(negativeAdvantagePolicyLossSelectorNDArray)
        self.policyUniformWeightNDArray = MPSNDArray(device: net.metalDevice, descriptor: scalarFeedDesc)
        self.policyUniformWeightNDArray.label = "trainer.scalar.policyUniformWeight (reset)"
        self.policyUniformWeightTensorData = MPSGraphTensorData(policyUniformWeightNDArray)
        // The cached ND arrays were allocated against the old network's
        // device and are keyed by batch size against the old graph's
        // placeholders. Drop the cache so the first trainStep after
        // reset rebuilds against the fresh network. Free the manually-
        // allocated bf16 staging buffers each cached BatchFeeds owns
        // first, since `removeAll` only drops the struct references and
        // would otherwise leak the raw allocations.
        for (_, feeds) in feedCache {
            Self.freeBatchFeedsStaging(feeds)
        }
        feedCache.removeAll()
        _feedCacheCount.value = 0
        // The compiled executables reference this trainer network's graph and
        // variables; a rebuilt network invalidates them. Drop them so the next
        // step recompiles against the fresh graph.
        trainingExecutables.removeAll()
        trainingAllocationLedger.removeAll()
        // The KL-probe subgraphs were built into the replaced graph too (their
        // stash assign is a target of the training executable), so they go
        // with it.
        klProbeGraphs.removeAll()
        klProbeAllocationLedger.removeAll()
        // Fresh weights ⇒ the LR-warmup schedule must restart from
        // step 0. Without this, the warmup multiplier (a function of
        // `_completedTrainSteps / lrWarmupSteps`) jumps ahead of the
        // immature network and drives oversized first-step updates.
        _completedTrainSteps.value = 0
        batchHashes.reset()
        advantagePowerLog.rewind(toTrainerStep: 0)
        // The gradient-norm history belongs to the trajectory these weights
        // replace; a fresh network starts its own (warm-up from empty).
        gradNormHistory = GradientNormHistory()

        // Seed the fp32 masters from the new network's freshly-built working
        // weights. Already on `executionQueue` (via `enqueue`), so run
        // directly. No-op under `.float32`. Re-seed the dropout RNG state
        // for the new graph as well.
        try runSyncMastersOnQueue()
        try runDropoutSeedOnQueue()
        // Re-apply the configured dropout rate to the NEW network. The rate
        // lives in a per-network buffer that is built holding 0, while
        // `_dropoutRate` (the value every reader sees) survives the reset — so
        // without this a reset silently drops training to rate 0 while still
        // reporting the configured rate. Pre-dated the fed-placeholder change:
        // the old graph variable was likewise built at 0 and never re-pushed.
        // Written directly rather than through `dropoutRate`'s setter because
        // we are already on `executionQueue`; the setter would enqueue a second
        // hop behind this one and log a redundant `[PARAM]` line.
        if let liveRateNDArray = network.dropoutRateLiveNDArray {
            var rate = _dropoutRate.value
            liveRateNDArray.writeBytes(&rate, strideBytes: nil)
        }
    }

    /// Build the training subgraph (loss + gradients + SGD assigns) on top
    /// of the given network's forward graph. Returns the placeholders, loss
    /// tensor, and assign ops the caller needs to run a training step.
    /// Throws `ChessTrainerError.gradientMissing` if any trainable variable
    /// fails gradient lookup — that would mean the autodiff couldn't reach
    /// it from the loss, which is a network-construction bug we want to
    /// surface immediately rather than silently train without it.
    /// Build the standalone `working = cast(master)` assign for each TRAINABLE
    /// (indices [0, trainableCount) of `masterVariables`), used by the
    /// split-working-sync experiment. Reads the master variable (which the main
    /// step already updated) and casts it into the bf16 working variable, in a
    /// separate graph pass. Empty on `.float32` (no masters).
    private static func buildWorkingSyncOps(
        net: ChessNetwork, masterVariables: [MPSGraphTensor], arch: NetworkArchitecture,
        touchedRowTables: [TouchedRowTable]
    ) -> [MPSGraphOperation] {
        let dtype = ChessNetwork.mpsDataType(for: arch)
        guard dtype != .float32 else { return [] }
        let g = net.graph
        // ALL persistent working vars — trainables THEN bn running stats — in the
        // same order as `masterVariables`, so master[i] feeds working[i]. The bn
        // running-stat sync is included (its fused dual-write is the same stomp
        // pattern as the trainable one — see the macOS-27 repro); covering only
        // trainables left a corrupting path uncovered.
        let working = net.trainableVariables + net.bnRunningStatsVariables
        var ops: [MPSGraphOperation] = []
        ops.reserveCapacity(working.count)
        var touchedTableByTrainable: [Int: TouchedRowTable] = [:]
        for table in touchedRowTables { touchedTableByTrainable[table.trainableIndex] = table }
        for i in 0..<working.count {
            // A touched-rows table re-derives only the rows the step updated
            // (the same unique rows the step scattered into its master; plan
            // S6): the rest of its working copy already equals cast(master),
            // since neither changed. Fed the step's unique rows.
            if let table = touchedTableByTrainable[i] {
                let rows = g.gather(withUpdatesTensor: masterVariables[i], indicesTensor: table.uniqueRows,
                                    axis: 0, batchDimensions: 0, name: "split_working_touched_rows_\(i)")
                let synced = g.cast(rows, to: working[i].dataType, name: "split_working_sync_\(i)")
                let scattered = g.scatterWithData(working[i], updates: synced, indices: table.uniqueRows,
                                                  axis: 0, mode: .set, name: "split_working_scatter_\(i)")
                ops.append(g.assign(working[i], tensor: scattered, name: "split_working_assign_\(i)"))
                continue
            }
            // Each working variable in its own dtype: the compute dtype, or an
            // Engram table's storage dtype (an fp32 table in a bf16 model).
            let synced = g.cast(masterVariables[i], to: working[i].dataType, name: "split_working_sync_\(i)")
            ops.append(g.assign(working[i], tensor: synced, name: "split_working_assign_\(i)"))
        }
        return ops
    }

    /// Which of `network`'s trainables are Engram hash tables, parallel to
    /// `trainableVariables`. Read from the architecture's tensor plan — the
    /// one authority for what each position is, which the network build
    /// checked against its variables position for position
    /// (`validateAgainstPlan`; trainables lead the plan).
    static func engramTableTrainableFlags(of network: ChessNetwork) -> [Bool] {
        network.arch.weightTensorPlan()
            .prefix(network.trainableVariables.count)
            .map { $0.kind == .embeddingTable }
    }

    /// Per Engram branch, the step line's reductions over the trainer
    /// network's own tables and projections: each head's per-row L2 norms
    /// (`[rows]`, from `[rows, width]`), and the value and key projections'
    /// Frobenius norms. In fp32 whatever the storage dtype. Read from the fp32
    /// masters under the mixed-precision path (the authoritative values a save
    /// persists, as `readLayerHealthLiveState` does), else the working
    /// variables. Built once with the training graph and targeted only by
    /// `readEngramTableState`, so a training step never computes them (the
    /// plan's "read back on step-line steps only"). Empty without Engram.
    static func buildEngramTableStateTensors(
        network: ChessNetwork, masterVariables: [MPSGraphTensor]
    ) throws -> [EngramTableStateTensors] {
        guard let engram = network.arch.engram else { return [] }
        let plan = network.arch.weightTensorPlan()
        let persistent = network.trainableVariables + network.bnRunningStatsVariables
        guard persistent.count == plan.count else {
            throw ChessTrainerError.trainerWeightCountMismatch(
                expected: "\(plan.count) persistent variables (weightTensorPlan)", got: persistent.count)
        }
        let sources = masterVariables.isEmpty ? persistent : masterVariables
        guard sources.count == plan.count else {
            throw ChessTrainerError.trainerWeightCountMismatch(
                expected: "\(plan.count) fp32 masters (weightTensorPlan)", got: sources.count)
        }
        var planIndexByName: [String: Int] = [:]
        for (index, spec) in plan.enumerated() { planIndexByName[spec.name] = index }
        let graph = network.graph
        func wideSource(_ name: String) throws -> MPSGraphTensor {
            guard let index = planIndexByName[name] else { throw ChessTrainerError.layerHealthTensorNotInPlan(name) }
            let t = sources[index]
            return t.dataType == .float32 ? t : graph.cast(t, to: .float32, name: nil)
        }
        func frobeniusNorm(_ name: String) throws -> MPSGraphTensor {
            let flat = graph.reshape(try wideSource(name), shape: [-1], name: nil)
            return graph.reshape(
                graph.squareRoot(with: graph.reductionSum(
                    with: graph.multiplication(flat, flat, name: nil), axis: 0, name: nil), name: nil),
                shape: [1], name: nil)
        }
        return try engram.branches.map { branch in
            let rowNorms = try branch.heads.indices.map { head -> MPSGraphTensor in
                let table = try wideSource(branch.tableTensorName(head: head))
                let squares = graph.reductionSum(with: graph.multiplication(table, table, name: nil), axis: 1, name: nil)
                return graph.reshape(graph.squareRoot(with: squares, name: nil),
                                     shape: [NSNumber(value: branch.heads[head].rows)],
                                     name: "\(branch.name)_table\(head)_row_norms")
            }
            return EngramTableStateTensors(
                branch: branch.name,
                rowNorms: rowNorms,
                valueNorm: try frobeniusNorm(branch.valueTensorName),
                keyNorm: branch.gate.hasKeyProjection ? try frobeniusNorm(branch.keyTensorName) : nil)
        }
    }

    /// The epsilon under ‖h‖ in the contribution ratio ‖α·v‖ / (‖h‖ + ε):
    /// keeps the ratio finite on an all-zero trunk square, and is far below
    /// any non-degenerate trunk norm (a normalised trunk has ‖h‖ ≈ √C).
    static let engramContributionRatioEpsilon: Float = 1e-6

    /// The `[DYNAMICS]` sums behind one conditional (owner decision
    /// 2026-12-04: computed only on the steps that write a step line).
    ///
    /// Why a conditional inside the one training executable rather than a
    /// second executable without the sums: every compiled executable keeps
    /// its own heap for its intermediates (several GB at batch 4096; see
    /// `trainingExecutables`), and an `if` whose predicate is fed per step
    /// costs little on the steps that take the empty branch.
    ///
    /// What the region reads, and why (measured, macOS 27.2, M5 Max): a
    /// variable read inside an `if` region sees the value this run's assigns
    /// wrote — the region runs after them, and neither an identity nor a
    /// control dependency taken outside it changed that in the full training
    /// graph. So the region reads the update's own operands, computed outside
    /// it before the assigns: the gradient, μ·v_old, the update Δw and the
    /// tensor's ‖v_new‖², and the weight variable only for w_new. The sums
    /// are then exact pre-update quantities, never a reconstruction:
    ///
    /// - Σg·(μ·v_old) and Σ(μ·v_old)²: their cosine is cos(g, v_old) for
    ///   μ > 0; at μ = 0 the incoming momentum does not enter the step and
    ///   the cosine is undefined;
    /// - Σ(Δw)² from the update itself, and Σw_old² from w_new + Δw (one
    ///   fp32 rounding of w_old, ulp-level in a norm).
    ///
    /// Cost: μ·v_old and Δw are written to memory on every step, sampled or
    /// not, so the region can read them (two passes over the parameters).
    /// `TrainingDynamicsSampleTests` checks every value against the masters
    /// and momentum read before and after a step, at the decay boundary
    /// lr·d = 1 and at a momentum too small to survive v_new's rounding, and
    /// that a step computes the same weights whether it samples or not.
    /// The per-table inputs of a `touched_rows` graph (`TouchedRowTable`),
    /// one per Engram table trainable in trainable order; empty under
    /// `dense` or without tables, in which case the graph gets no new input.
    private static func makeTouchedRowTables(
        network: ChessNetwork, engramTableFlags: [Bool], engramTableUpdate: EngramTableUpdate, graph: MPSGraph
    ) throws -> [TouchedRowTable] {
        guard engramTableUpdate == .touchedRows else { return [] }
        var tables: [TouchedRowTable] = []
        for branch in network.engramBranchTensors {
            for (head, table) in branch.tables.enumerated() {
                guard let index = network.trainableVariables.firstIndex(where: { $0 === table }),
                      engramTableFlags[index] else {
                    throw ChessTrainerError.engramTouchedRowsGraph(
                        "\(branch.name) head \(head): the table is not an Engram table trainable")
                }
                let label = "\(branch.name)_table\(head)_touched"
                tables.append(TouchedRowTable(
                    trainableIndex: index,
                    indexPlane: branch.firstIndexPlane + head,
                    uniqueRows: graph.placeholder(shape: [-1], dataType: .int32, name: "\(label)_unique_rows"),
                    slots: graph.placeholder(shape: [-1], dataType: .int32, name: "\(label)_slots"),
                    sources: graph.placeholder(shape: [-1], dataType: .int32, name: "\(label)_sources"),
                    realSlotMask: graph.placeholder(shape: [-1, 1], dataType: .float32, name: "\(label)_real_slot_mask")))
            }
        }
        let flagged = engramTableFlags.filter { $0 }.count
        guard tables.count == flagged else {
            throw ChessTrainerError.engramTouchedRowsGraph(
                "\(tables.count) branch tables for \(flagged) Engram table trainables")
        }
        return tables.sorted { $0.trainableIndex < $1.trainableIndex }
    }

    /// Each touched-rows table's gathered rows (the network's `gatherRows`
    /// output), by trainable index.
    private static func engramHeadRowsByTrainable(
        network: ChessNetwork, tables: [TouchedRowTable]
    ) throws -> [Int: MPSGraphTensor] {
        var result: [Int: MPSGraphTensor] = [:]
        for branch in network.engramBranchTensors {
            guard branch.tables.count == branch.headRows.count else {
                throw ChessTrainerError.engramTouchedRowsGraph("\(branch.name): tables and gathered rows differ in count")
            }
            for (table, rows) in zip(branch.tables, branch.headRows) {
                if let index = network.trainableVariables.firstIndex(where: { $0 === table }),
                   tables.contains(where: { $0.trainableIndex == index }) {
                    result[index] = rows
                }
            }
        }
        guard result.count == tables.count else {
            throw ChessTrainerError.engramTouchedRowsGraph("\(tables.count - result.count) tables without gathered rows")
        }
        return result
    }

    /// `dU`, `[P, width]` in the table's dtype: each unique row's gradient,
    /// the sum of its lookups' `dRows` — a scatter-add of `dRows` by slot onto
    /// zeros, in the table's dtype, the operation the dense table gradient
    /// (MPSGraph's gather gradient) accumulates duplicates with, into P rows
    /// instead of all rows. Phase 0 (`EngramSparseUpdateFeasibilityTests`)
    /// measured it bit-equal to the dense gradient's rows for bf16 tables;
    /// fp32 duplicate accumulation is unordered in both (plan R1). Padding
    /// slots no lookup points to stay 0.
    ///
    /// Why not the plan's compact proxy (`∂/∂proxy` of
    /// `Σ gather(gather(table, U), slots) ⊙ dRows`): the training graph's
    /// slot count depends on the batch, so `U` is fed with a dynamic shape,
    /// and with it MPSGraph aborts building that second gradient ("Couldn't
    /// get gradient Tensor for tensor of op : mps_gather", measured
    /// 2026-12-05 with a standalone probe; the phase-0 spike, with static
    /// shapes, built it). The zeros take their shape from `U` at run time
    /// (`shapeOf`), so nothing here needs a static shape.
    private static func touchedRowGradient(
        table: MPSGraphTensor, rowGradient: MPSGraphTensor, touched: TouchedRowTable, graph: MPSGraph
    ) throws -> MPSGraphTensor {
        guard let width = table.shape?.last else {
            throw ChessTrainerError.engramTouchedRowsGraph("\(table.operation.name) has no static width")
        }
        let slotCount = graph.shapeOf(touched.uniqueRows, name: nil)
        let widthTensor = graph.constant(Double(width.intValue), shape: [1], dataType: .int32)
        let shape = graph.concatTensors([slotCount, widthTensor], dimension: 0, name: nil)
        let zeros = graph.broadcast(graph.constant(0, dataType: rowGradient.dataType), shapeTensor: shape, name: nil)
        return graph.scatterWithData(zeros, updates: rowGradient, indices: touched.slots,
                                     axis: 0, mode: .add, name: nil)
    }

    private static func buildTrainingDynamics(
        graph: MPSGraph,
        device: MTLDevice,
        inputs: [TrainingDynamicsGraph.TensorInputs]
    ) throws -> TrainingDynamicsGraph {
        let flag = graph.placeholder(shape: [1], dataType: .float32, name: "dynamics_sample_flag")
        let predicate = graph.greaterThan(flag, graph.constant(0.5, dataType: .float32), name: "dynamics_sample")
        let count = inputs.count * TrainingDynamicsSums.componentCount
        func flatSum(_ tensor: MPSGraphTensor) -> MPSGraphTensor {
            graph.reductionSum(with: graph.reshape(tensor, shape: [-1], name: nil), axis: 0, name: nil)
        }
        let sampled = graph.if(
            predicate,
            then: {
                var sums: [MPSGraphTensor] = []
                sums.reserveCapacity(count)
                for tensorInputs in inputs {
                    switch tensorInputs {
                    case .momentum(let input):
                        let gradF = input.gradient.dataType == .float32
                            ? input.gradient : graph.cast(input.gradient, to: .float32, name: nil)
                        let oldWeight = graph.addition(input.optWeightAfterStep, input.update, name: nil)
                        // `TrainingDynamicsSums` order.
                        sums.append(flatSum(graph.square(with: gradF, name: nil)))
                        sums.append(flatSum(graph.multiplication(gradF, input.scaledOldVelocity, name: nil)))
                        sums.append(flatSum(graph.square(with: input.scaledOldVelocity, name: nil)))
                        sums.append(input.newVelocitySquaredSum)
                        sums.append(flatSum(graph.square(with: input.update, name: nil)))
                        sums.append(flatSum(graph.square(with: oldWeight, name: nil)))
                    case .withoutMomentum(let input):
                        // No momentum: the velocity sums are zero (printed
                        // n/a, `TrainingDynamicsSample`).
                        let gradF = input.gradient.dataType == .float32
                            ? input.gradient : graph.cast(input.gradient, to: .float32, name: nil)
                        let oldWeight = graph.addition(input.optWeightAfterStep, input.update, name: nil)
                        let zero = graph.constant(0, shape: [1], dataType: .float32)
                        sums.append(flatSum(graph.square(with: gradF, name: nil)))
                        sums.append(zero)
                        sums.append(zero)
                        sums.append(zero)
                        sums.append(flatSum(graph.square(with: input.update, name: nil)))
                        sums.append(flatSum(graph.square(with: oldWeight, name: nil)))
                    case .touchedRows(let input):
                        // No momentum: the three velocity sums are zero (the
                        // reading prints them n/a, `TrainingDynamicsSample`).
                        // Δw and the row values over real slots only (padding
                        // repeats the last row); Σw_old² over the whole table
                        // = Σw_new² (the variable, which inside the region
                        // holds the scattered values) − Σ_rows w_new² + Σ_rows w_old².
                        let gradF = input.uniqueRowGradient.dataType == .float32
                            ? input.uniqueRowGradient : graph.cast(input.uniqueRowGradient, to: .float32, name: nil)
                        func maskedSum(_ t: MPSGraphTensor) -> MPSGraphTensor {
                            flatSum(graph.multiplication(graph.square(with: t, name: nil), input.realSlotMask, name: nil))
                        }
                        let zero = graph.constant(0, shape: [1], dataType: .float32)
                        sums.append(flatSum(graph.square(with: gradF, name: nil)))
                        sums.append(zero)
                        sums.append(zero)
                        sums.append(zero)
                        sums.append(maskedSum(input.update))
                        let wholeNew = flatSum(graph.square(with: input.optWeightAfterStep, name: nil))
                        sums.append(graph.addition(
                            graph.subtraction(wholeNew, maskedSum(input.newRows), name: nil),
                            maskedSum(input.oldRows), name: nil))
                    }
                }
                return [graph.concatTensors(sums, dimension: 0, name: "parameter_dynamics")]
            },
            else: {
                [graph.constant(0, shape: [NSNumber(value: count)], dataType: .float32)]
            },
            name: "parameter_dynamics_if")
        guard sampled.count == 1 else {
            throw ChessTrainerError.dynamicsGraphMalformed("the conditional returned \(sampled.count) tensors, expected 1")
        }
        return TrainingDynamicsGraph(sums: sampled[0], flagPlaceholder: flag, device: device)
    }

    /// Per Engram branch, in `branches` order,
    /// `EngramBranchStepStatistics.graphComponentCount` fp32 scalars
    /// concatenated into one tensor: the batch means of the gate α, of α², of
    /// α below `gateClosedBelow` and of α above `gateOpenAbove` (1, 1, 0, 1
    /// for gate `none`, where α is 1 by definition), and the mean over
    /// positions and squares of ‖α·v‖ / (‖h‖ + ε) — how loud the memory is
    /// relative to the trunk it is added to, the norms over the C channels at
    /// each square. The four gate numbers are one small reduction each over
    /// the `[B, 1, 8, 8]` gate; the ratio one over `[B, C, 8, 8]`; all in fp32
    /// whatever the compute dtype. Nil without branches. Feeds nothing back.
    private static func buildEngramBranchStatistics(
        _ branches: [ChessNetwork.EngramBranchTensors], graph: MPSGraph
    ) -> MPSGraphTensor? {
        guard !branches.isEmpty else { return nil }
        func wide(_ t: MPSGraphTensor) -> MPSGraphTensor {
            t.dataType == .float32 ? t : graph.cast(t, to: .float32, name: nil)
        }
        func channelNorm(_ t: MPSGraphTensor) -> MPSGraphTensor {
            let w = wide(t)
            return graph.squareRoot(
                with: graph.reductionSum(with: graph.multiplication(w, w, name: nil), axis: 1, name: nil), name: nil)
        }
        func batchMean(_ t: MPSGraphTensor) -> MPSGraphTensor {
            graph.reshape(graph.mean(of: t, axes: [0, 1, 2, 3], name: nil), shape: [1], name: nil)
        }
        func fraction(_ condition: MPSGraphTensor) -> MPSGraphTensor {
            batchMean(graph.cast(condition, to: .float32, name: nil))
        }
        var parts: [MPSGraphTensor] = []
        parts.reserveCapacity(branches.count * EngramBranchStepStatistics.graphComponentCount)
        for branch in branches {
            if let gate = branch.gate {
                let alpha = wide(gate)
                parts.append(batchMean(alpha))
                parts.append(batchMean(graph.multiplication(alpha, alpha, name: nil)))
                parts.append(fraction(graph.lessThan(
                    alpha, graph.constant(Double(EngramBranchStepStatistics.gateClosedBelow), dataType: .float32),
                    name: nil)))
                parts.append(fraction(graph.greaterThan(
                    alpha, graph.constant(Double(EngramBranchStepStatistics.gateOpenAbove), dataType: .float32),
                    name: nil)))
            } else {
                // Gate `none`: α is 1 at every square.
                for value in [1.0, 1.0, 0.0, 1.0] {
                    parts.append(graph.constant(value, shape: [1], dataType: .float32))
                }
            }
            let epsilon = graph.constant(Double(engramContributionRatioEpsilon), dataType: .float32)
            let ratio = graph.division(
                channelNorm(branch.contribution),
                graph.addition(channelNorm(branch.trunk), epsilon, name: nil), name: nil)
            parts.append(batchMean(ratio))
        }
        return graph.concatTensors(parts, dimension: 0, name: "engram_branch_statistics")
    }

    /// The fp32 arrays behind the Engram tables' two update inputs; nil when
    /// the training graph has neither (no tables). Both placeholders or
    /// neither: `buildTrainingOps` builds them together.
    private static func makeEngramTableOptimizerFeeds(
        lrMultiplier: MPSGraphTensor?, weightDecay: MPSGraphTensor?, device: MTLDevice
    ) -> EngramTableOptimizerFeeds? {
        guard let lrMultiplier, let weightDecay else {
            precondition(lrMultiplier == nil && weightDecay == nil,
                         "buildTrainingOps builds both Engram table inputs or neither")
            return nil
        }
        let desc = MPSNDArrayDescriptor(dataType: .float32, shape: [1])
        let lrND = MPSNDArray(device: device, descriptor: desc)
        lrND.label = "trainer.scalar.engramTableLRMultiplier"
        let decayND = MPSNDArray(device: device, descriptor: desc)
        decayND.label = "trainer.scalar.engramTableWeightDecay"
        return EngramTableOptimizerFeeds(
            lrMultiplierPlaceholder: lrMultiplier, lrMultiplierNDArray: lrND,
            lrMultiplierTensorData: MPSGraphTensorData(lrND),
            weightDecayPlaceholder: weightDecay, weightDecayNDArray: decayND,
            weightDecayTensorData: MPSGraphTensorData(decayND))
    }

    /// An Engram branch's projection with its own decay setting.
    enum EngramProjectionRole: Sendable, Equatable {
        /// W_V, `<branch>.value.weight` (`engram_value_projection_weight_decay`).
        case value
        /// W_K, `<branch>.key.weight` (`engram_key_projection_weight_decay`).
        case key
    }

    /// The fp32 array behind one projection decay-coefficient input; nil
    /// when the training graph has no such input.
    private static func makeScalarDecayFeed(
        _ placeholder: MPSGraphTensor?, label: String, device: MTLDevice
    ) -> ScalarDecayFeed? {
        guard let placeholder else { return nil }
        let nd = MPSNDArray(device: device, descriptor: MPSNDArrayDescriptor(dataType: .float32, shape: [1]))
        nd.label = label
        return ScalarDecayFeed(placeholder: placeholder, ndArray: nd, tensorData: MPSGraphTensorData(nd))
    }

    /// Which of `network`'s trainables are Engram value or key projections,
    /// parallel to `trainableVariables` (nil: neither). Read from the
    /// architecture's tensor plan by the branches' tensor names, the one
    /// authority for what each position is (as `engramTableTrainableFlags`).
    static func engramProjectionTrainableRoles(of network: ChessNetwork) -> [EngramProjectionRole?] {
        let plan = network.arch.weightTensorPlan().prefix(network.trainableVariables.count)
        guard let engram = network.arch.engram else { return plan.map { _ in nil } }
        var roleByName: [String: EngramProjectionRole] = [:]
        for branch in engram.branches {
            roleByName[branch.valueTensorName] = .value
            if branch.gate.hasKeyProjection {
                roleByName[branch.keyTensorName] = .key
            }
        }
        return plan.map { roleByName[$0.name] }
    }

    private static func buildTrainingOps(
        network: ChessNetwork,
        splitTrainableWorkingSync: Bool,
        engramTableOptimizer: EngramTableOptimizer
    ) throws -> (
        movePlayed: MPSGraphTensor,
        z: MPSGraphTensor,
        /// What the advantage measures the played move with, `[batch, 1]`.
        policyCredit: MPSGraphTensor,
        /// 1: every position weighs 1 and no negative branch; 0: the
        /// advantage weights. Shape `[1]`.
        policyUniformWeight: MPSGraphTensor,
        vBaseline: MPSGraphTensor,
        legalMask: MPSGraphTensor, // legal moves mask
        lr: MPSGraphTensor,
        entropyCoeff: MPSGraphTensor,
        weightDecay: MPSGraphTensor,
        gradClipMaxNorm: MPSGraphTensor,
        policyLossWeight: MPSGraphTensor,
        valueLossWeight: MPSGraphTensor,
        illegalMassWeight: MPSGraphTensor,
        labelSmoothingEpsilon: MPSGraphTensor,
        policyLabelSmoothingPerMoveSelector: MPSGraphTensor,
        policyLabelSmoothingPerMove: MPSGraphTensor,
        policyLabelSmoothingPerMoveCap: MPSGraphTensor,
        valueLabelSmoothingEpsilon: MPSGraphTensor,
        momentum: MPSGraphTensor,
        negativeAdvantagePolicyLossSelector: MPSGraphTensor,
        velocityVariables: [MPSGraphTensor],
        /// The tables updated by row (`touched_rows`); empty otherwise.
        touchedRowTables: [TouchedRowTable],
        /// The trainables trained without momentum (the Engram tables when
        /// `engram_table_momentum` is off): no velocity variable.
        momentumFreeTrainableIndices: Set<Int>,
        velocityLoadPlaceholders: [MPSGraphTensor],
        velocityLoadAssignOps: [MPSGraphOperation],
        velocityLoadStaging: [VariableLoadStaging],
        masterVariables: [MPSGraphTensor],
        masterLoadPlaceholders: [MPSGraphTensor],
        masterLoadAssignOps: [MPSGraphOperation],
        masterLoadStaging: [VariableLoadStaging],
        syncMastersOps: [MPSGraphOperation],
        totalLoss: MPSGraphTensor,
        policyLoss: MPSGraphTensor,
        valueLoss: MPSGraphTensor,
        policyEntropy: MPSGraphTensor,
        /// Per-position softmax over the LEGAL-masked policy logits,
        /// `[batch, policySize]`. The KL probe needs the distribution the
        /// sampler would actually draw from, which is the masked one — the raw
        /// softmax includes illegal mass that never reaches a move.
        policySoftmaxLegal: MPSGraphTensor,
        illegalMassPenalty: MPSGraphTensor,
        policyNonNegCount: MPSGraphTensor,
        policyNonNegIllegalCount: MPSGraphTensor,
        gradGlobalNorm: MPSGraphTensor,
        /// Each trainable's gradient of the total loss as the update uses it
        /// (parallel to `trainableVariables`), kept for the numerics audit's
        /// `lossGradients`; already in the graph for the update.
        trainableGradients: [MPSGraphTensor],
        valueMean: MPSGraphTensor,
        valueAbsMean: MPSGraphTensor,
        valueProbWin: MPSGraphTensor,
        valueProbDraw: MPSGraphTensor,
        valueProbLoss: MPSGraphTensor,
        policyHeadWeightNorm: MPSGraphTensor,
        policyLogitAbsMax: MPSGraphTensor,
        playedMoveProb: MPSGraphTensor,
        playedMoveProbPosAdv: MPSGraphTensor,
        playedMoveProbNegAdv: MPSGraphTensor,
        advantageMean: MPSGraphTensor,
        advantageStd: MPSGraphTensor,
        advantageMin: MPSGraphTensor,
        advantageMax: MPSGraphTensor,
        advantageFracPos: MPSGraphTensor,
        advantageFracSmall: MPSGraphTensor,
        advantageRaw: MPSGraphTensor,
        /// Batch mean of `A²`, before the floor — the power the policy
        /// loss's normalization divides by when it is above the floor.
        advantageMeanSquare: MPSGraphTensor,
        policyLossWin: MPSGraphTensor,
        policyLossLoss: MPSGraphTensor,
        velocityGlobalNorm: MPSGraphTensor,
        /// Per-tensor optimizer sums (`TrainingDynamicsSums` order), `[6 × N]`,
        /// behind the conditional that computes them only on sampled steps.
        parameterDynamics: TrainingDynamicsGraph,
        /// Batch mean of the per-position mean policy logit, BEFORE the
        /// loss's centering — the policy head's shared offset. Scalar.
        policyLogitMean: MPSGraphTensor,
        /// Batch mean of the per-position mean value logit, before
        /// centering — the value head's shared offset. Scalar.
        valueLogitMean: MPSGraphTensor,
        /// Batch means of the policy loss's per-position weights on the
        /// played move's cross-entropy and on the negative branch. Scalars.
        policyWeightUpMean: MPSGraphTensor,
        policyWeightDownMean: MPSGraphTensor,
        /// The Engram tables' learning-rate multiplier and decay-coefficient
        /// placeholders; nil when the network has no Engram table.
        engramTableLRMultiplier: MPSGraphTensor?,
        engramTableWeightDecay: MPSGraphTensor?,
        /// The Engram value / key projections' decay-coefficient
        /// placeholders; nil when the network has no such projection.
        engramValueProjectionWeightDecay: MPSGraphTensor?,
        engramKeyProjectionWeightDecay: MPSGraphTensor?,
        /// `[2 × branches]` fp32 per-branch statistics
        /// (`buildEngramBranchStatistics`); nil without Engram.
        engramBranchStatistics: MPSGraphTensor?,
        assignOps: [MPSGraphOperation]
    ) {
        // Stack-overflow backstop for pathologically deep towers — see
        // `graphBuildStackBytes`. Autodiff stack appetite scales with depth:
        // empirically a 100-block tower already overflowed the ~512 KB default
        // stack (so > ~5 KB/block), and 150 blocks recursed ~1,419 frames deep.
        // We build on a 64 MB stack, but it is still finite, so refuse — with a
        // catchable error rather than a SIGBUS — any tower whose estimated
        // appetite exceeds 75% of that budget. The per-block figure is
        // deliberately pessimistic (8 KB).
        let estimatedBytesPerBlock = 8 << 10
        let fixedBuildOverheadBytes = 512 << 10
        let estimatedBuildBytes =
            network.arch.numBlocks * estimatedBytesPerBlock + fixedBuildOverheadBytes
        let buildBudgetBytes = graphBuildStackBytes * 3 / 4
        if estimatedBuildBytes > buildBudgetBytes {
            throw ChessTrainerError.towerTooDeepToBuild(
                numBlocks: network.arch.numBlocks,
                estimatedKB: estimatedBuildBytes / 1024,
                limitKB: buildBudgetBytes / 1024
            )
        }

        let graph = network.graph
        let dtype = ChessNetwork.mpsDataType(for: network.arch)
        // The loss path's dtype: the heads' fp32 tails (`ChessNetwork.headTailDataType`).
        // Every head output this function reads is fp32, so the targets, masks,
        // advantage, per-position losses and every reported scalar are built in
        // fp32 too. The compute dtype survives only where the graph meets the
        // tower's variables — the gradients, the working-weight sync, and the
        // policy weight-norm read.
        let lossDType = HeadLossGraph.dataType

        // --- fp32 accumulation for reductions over compute-dtype tensors ---
        //
        // Under a narrow `dtype` (bf16) a gradient, or a variable read,
        // carries an 8-bit mantissa. A `reductionSum` over thousands of such
        // elements accumulates in that same narrow type, and once the running
        // total dwarfs an individual addend by more than half a bf16 ULP the
        // addend is silently dropped — so a sum over a large weight gradient
        // loses its tail and comes out biased low. That directly corrupts the
        // global gradient norm that gates clipping.
        //
        // `widenForReduction` lifts such a tensor to fp32 *before* the reduce
        // so the accumulator is fp32. It keys off the tensor's own dtype, so
        // it is the identity on anything already fp32 (the whole loss path, a
        // `.float32` build).
        let widenForReduction: (MPSGraphTensor) -> MPSGraphTensor = { t in
            t.dataType == .float32 ? t : graph.cast(t, to: .float32, name: nil)
        }

        // --- Placeholders for training targets ---

        let movePlayed = graph.placeholder(
            shape: [-1],
            dataType: .int32,
            name: "move_played"
        )
        // z / vBaseline / legalMask are fed as fp32 and consumed as fp32: the
        // loss path runs in `lossDType`, so there is no narrowing cast. The
        // host write is a raw memcpy (see `feedsForBatch`).
        let z = graph.placeholder(
            shape: [-1, 1],
            dataType: lossDType,
            name: "z_outcome"
        )
        // The credit the policy advantage measures the played move with
        // (`PolicyMoveCredit`). Its own input, beside `z`, because only the
        // policy loss may see it: the value loss and the outcome-split
        // diagnostics stay on the game result. A leaf like `vBaseline`, so
        // no gradient reaches the values it was computed from.
        let policyCredit = graph.placeholder(
            shape: [-1, 1],
            dataType: lossDType,
            name: "policy_credit"
        )
        let policyUniformWeight = graph.placeholder(
            shape: [1],
            dataType: lossDType,
            name: "policy_uniform_weight"
        )
        // vBaseline: the value-head's own prediction of this position,
        // fed as a placeholder so autodiff can't walk back into the value
        // head from the policy loss. MPSGraph has no stopGradient op, so
        // feeding the baseline in externally is how we get detach
        // semantics (the placeholder is a leaf). The baseline forward
        // writes the fp32 `valueOutput` straight into this feed, and it
        // stays fp32 through to the advantage: narrowing it would round
        // `z − v(s)` for every position.
        let vBaseline = graph.placeholder(
            shape: [-1, 1],
            dataType: lossDType,
            name: "v_baseline"
        )

        let legalMask = graph.placeholder(
            shape: [-1, NSNumber(value: ChessNetwork.policySize)],
            dataType: lossDType,
            name: "legal_move_mask"
        )

        // --- Policy logit centering ---
        //
        // The policy logits carry a per-position shared offset — a constant
        // added to all of a position's logits. Softmax ignores it, so the
        // loss exerts no force on it and it drifts; left alone it grows to
        // magnitudes where the compute dtype's rounding step swallows the real
        // differences between moves. Subtracting each position's mean over
        // all `policySize` logits before any softmax or cross-entropy makes
        // the gradient along that shared direction exactly zero,
        // `1ᵀ(I − 11ᵀ/N)g = 0`, whatever the targets, so the offset can no
        // longer be driven. The mean, not the max: `reductionMaximum` has no
        // gradient rule in this graph, and this tensor is on the loss path.
        //
        // Centered ONCE, over all logits, BEFORE masking: the CE and the
        // illegal-mass term read all logits, and masking afterwards keeps the
        // masked cells' huge negative bias out of the mean. The legal-only
        // softmaxes (entropy, played-move probability, the KL probe) are
        // shift-invariant, so they read the same distribution either way.
        //
        // The pre-centering mean itself is the monitoring signal
        // (`policyLogitMean`), and `pLogitAbsMax` keeps reading the raw
        // tensor, so both still report the head's true output magnitudes.
        let (policyLogitsCentered, policyLogitMeanPerPos) = HeadLossGraph.centerLogits(
            network.policyOutput, graph: graph, name: "policy_logits"
        )
        let policyLogitMeanTensor = graph.mean(
            of: policyLogitMeanPerPos,
            axes: [0, 1],
            name: "policy_logit_mean"
        )

        // Build masked logits: illegal positions get a huge negative bias,
        // added to the centered logits. The loss path is fp32, whose exponent
        // range holds that bias exactly, so its exponential underflows to
        // zero and the masked cells carry no softmax mass.
        let oneConst = graph.constant(1.0, dataType: lossDType)
        let illegalMask = graph.subtraction(oneConst, legalMask, name: "illegal_mask")
        let largeNeg = graph.constant(-1e9, dataType: lossDType)
        let additiveMask = graph.multiplication(illegalMask, largeNeg, name: "additive_mask")
        let maskedLogits = graph.addition(policyLogitsCentered, additiveMask, name: "masked_logits")

        // --- Policy loss: signed-advantage CE with positive + complement targets ---
        //
        //   L = mean(
        //          max(0,  advNorm) · CE(smoothedTarget,    p)
        //        + max(0, -advNorm) · negativeBranch(p)
        //   )
        //
        // `negativeBranch` is the complement CE `CE(complementTarget, p)`,
        // the unlikelihood `−log Σ_{legal j ≠ played} p_j`, or zero, picked
        // per step by a fed selector (`NegativeAdvantagePolicyLoss`).
        //
        // Three structural pieces, each motivated by a distinct past
        // failure mode (the first two by the divergence analysed in
        // CHECK_NEXT.md, the third by the *opposite* failure — illegal
        // mass saturating at ~0.997):
        //
        // 1. Label-smoothed target. The CE labels are no longer a hard
        //    one-hot at the played move; they're a smoothed distribution
        //          target = (1 − ε) · oneHot(played) + ε · uniform(legal)
        //    where `uniform(legal)` puts equal mass on every legal cell
        //    and zero on illegal cells. At ε = 0 this is bit-exact the
        //    legacy one-hot. At ε > 0 the loss equilibrium becomes
        //    `p(played) = 1 − ε + ε/|legal|` per position — a finite,
        //    reachable fixed point. With a one-hot target the equilibrium
        //    sits at `p(played) = 1`, which requires `logit(played) = +∞`;
        //    that's the unreachable-attractor that drives `pLogitAbsMax`
        //    into the tens of thousands and the run into divergence. The
        //    smoothed target replaces it with an attainable fixed point
        //    whose gradient self-corrects (passing `p(played) > 1 − ε`
        //    flips the sign of the played-cell gradient).
        //
        // 2. Signed-advantage split with complementary CE on the
        //    negative branch (built further down). The naïve form
        //    `advNorm · −log p(played)` is **unbounded below** when
        //    `advNorm < 0` (as p → 0, log p → −∞, so the whole
        //    expression → −∞ with a non-vanishing gradient on the
        //    played logit — no stopping condition; observed earlier
        //    in `dcm_log_20260509-155952.txt`, pLoss = −64868 before
        //    abort, full analysis in CHECK_NEXT.md). The replacement
        //    drives the negative branch with a *complementary* CE
        //    against a mirrored smoothed target — main mass on the
        //    OTHER legal moves, ε share spread across all legals —
        //    weighted by `max(0, −advNorm)`. Both terms are
        //    non-negative; total loss is bounded below by zero
        //    regardless of advantage sign. Equilibria: positive
        //    branch attracts `p(played) → 1 − ε + ε/|legal|`,
        //    negative branch attracts `p(played) → ε/|legal|`.
        //    The `negativeAdvantagePolicyLoss` selector can instead
        //    train the negative branch with the unlikelihood loss
        //    (also bounded below by zero), or switch it off to
        //    re-engage the legacy positive-only clamp regime — at
        //    runtime, with no graph rebuild.
        //
        // 3. The CE softmax is over the **unmasked** policy logits
        //    (`network.policyOutput`, centered), NOT the legal-masked logits.
        //    Commit `acc5340` had fed `maskedLogits` here, reasoning
        //    that masking would stop mass accumulating on illegal cells.
        //    It did the opposite: with `maskedLogits`, the softmax over
        //    illegal cells is ≈0 *by the −1e9 bias*, so
        //    `∂CE/∂(illegal logit) ≈ softmax_masked − target ≈ 0 − 0 = 0`
        //    — the CE became blind to illegal logits and they drifted up
        //    unopposed (the entropy bonus is also masked, and the
        //    softmax-mass `illegalMassPenalty` has gradient ∝ p, which
        //    → 0 once illegal mass ≈ 1, so there was *no* effective
        //    restoring force; `pIllM` parked at ~0.997 for entire runs).
        //    Over the raw logits the legal-only target is still zero on
        //    illegal cells — the CE can never *reward* illegal mass —
        //    but now `∂CE/∂(illegal logit) = softmax_raw(illegal) − 0
        //    = softmax_raw(illegal) ∈ [0, 1]`, a bounded gradient that
        //    always pushes illegal logits down and vanishes only once
        //    illegal mass is genuinely ≈ 0 (the correct fixed point).
        //    `maskedLogits` is still built — the entropy bonus, move
        //    selection, and the legal-cell diagnostics all legitimately
        //    need it — only the CE input changed back.
        //
        // Together: the policy loss is now structurally identical to a
        // supervised classifier with label smoothing on the positive-
        // advantage subset of positions, training over the full (legal +
        // illegal) logit vector. The value head still trains on all
        // positions via its categorical-CE term (built below from
        // `network.valueLogits`, independent of the policy path) — only
        // the policy gradient is gated.
        //
        // The graph still uses MPSGraph's fused `softMaxCrossEntropy`
        // because (a) it has an autodiff rule (manual stable
        // log-softmax with max-subtract would compile but blow up in
        // `gradientForPrimaryTensor` since `reductionMaximum` has no
        // gradient), and (b) it accepts arbitrary label tensors, not
        // just one-hots — passing a smoothed target shape-matches the
        // op without any other changes.

        // Label-smoothing ε — scalar placeholder so it's live-tunable.
        // Declared next to its only consumer (the smoothed-target build
        // below) rather than in the bottom-of-function placeholder
        // block, because we need the value to construct the target
        // before the CE op runs. fp32, fed the raw `Float`: a compute-dtype
        // ε would be rounded on the host before it ever reached the target.
        let labelSmoothingEpsilonTensor = graph.placeholder(
            shape: [1],
            dataType: lossDType,
            name: "policy_label_smoothing_epsilon"
        )
        // The per-move smoothing form's three scalars, fed the same way and
        // for the same reason. The mode is a 1/0 selector rather than a
        // build-time branch so that it stays live-tunable like ε: both target
        // forms are built and the selector picks one per step. The unused
        // form costs a handful of elementwise ops over `[batch, policySize]`,
        // negligible next to the tower, and `select` passes the chosen form
        // through unchanged, so fixed-total mode trains on the same targets
        // it did before the per-move form existed.
        let policyLabelSmoothingPerMoveSelectorTensor = graph.placeholder(
            shape: [1],
            dataType: lossDType,
            name: "policy_label_smoothing_per_move_selector"
        )
        let policyLabelSmoothingPerMoveTensor = graph.placeholder(
            shape: [1],
            dataType: lossDType,
            name: "policy_label_smoothing_per_move"
        )
        let policyLabelSmoothingPerMoveCapTensor = graph.placeholder(
            shape: [1],
            dataType: lossDType,
            name: "policy_label_smoothing_per_move_cap"
        )

        // Positive and complement targets, fp32 and renormalized to sum to
        // exactly 1; see `HeadLossGraph.policyTargets` for their shape and
        // equilibria in both smoothing modes, and for why a single-legal-move
        // position gets zero complement weight (`complementTargetValid`)
        // instead of a target.
        let policyTargets = HeadLossGraph.policyTargets(
            graph: graph,
            movePlayed: movePlayed,
            legalMask: legalMask,
            labelSmoothing: HeadLossGraph.PolicyLabelSmoothingInputs(
                perMoveSelector: policyLabelSmoothingPerMoveSelectorTensor,
                epsilon: labelSmoothingEpsilonTensor,
                perMove: policyLabelSmoothingPerMoveTensor,
                perMoveCap: policyLabelSmoothingPerMoveCapTensor
            ),
            policySize: ChessNetwork.policySize
        )
        let oneHot = policyTargets.oneHot
        let smoothedTarget = policyTargets.smoothed

        // Centered policy logits, NOT `maskedLogits` — the CE must see the
        // illegal cells in order to drive their softmax mass to zero.
        // See structural piece 3 in the comment block above (and the
        // `acc5340` backfire it describes). Centered so the shared offset
        // gets zero gradient (see "Policy logit centering").
        let ceLossRaw = graph.softMaxCrossEntropy(
            policyLogitsCentered,
            labels: smoothedTarget,
            axis: 1,
            reuctionType: .none,
            name: "policy_ce_raw"
        )

        // softMaxCrossEntropy with .none reduces the class axis, leaving
        // one loss per batch element. Reshape to [batch, 1] so it lines up
        // with z for the outcome-weighted multiply.
        let negLogProb = graph.reshape(
            ceLossRaw,
            shape: [-1, 1],
            name: "policy_ce_per_pos"
        )
        // The negative-advantage branch per position: the complement CE
        // (same centered-logit softmax base as the positive-target CE, so
        // the illegal-mass pressure stays in effect on both branches), the
        // unlikelihood, or zero, as the fed selector picks this step
        // (`NegativeAdvantagePolicyLoss.graphSelectorValue`; fp32, the loss
        // dtype). Both losses are always built so the choice is
        // live-tunable; both are zero on single-legal-move positions
        // (`PolicyTargets.complementValid`). Combined with the positive
        // branch via the signed-advantage split below.
        let negativeAdvantagePolicyLossSelectorTensor = graph.placeholder(
            shape: [1],
            dataType: lossDType,
            name: "negative_advantage_policy_loss_selector"
        )
        let negativeBranchPerPosition = HeadLossGraph.negativeAdvantagePolicyLossPerPosition(
            graph: graph,
            centeredLogits: policyLogitsCentered,
            targets: policyTargets,
            selector: negativeAdvantagePolicyLossSelectorTensor
        )
        // No per-position CE clamp here. Two prior approaches and why
        // they were both rejected, kept for reference because the
        // tradeoffs are non-obvious:
        //
        //   (a) Hard `graph.clamp(CE, upper: log(policySize))` had zero
        //       gradient outside its bounds, so the high-magnitude
        //       `−log p(a*)` terms that should teach the policy to
        //       broaden produced no gradient at all. Removed in the
        //       19d8ab6 commit on this hypothesis.
        //   (b) No clamp at all (post-19d8ab6, pre-this-change). The
        //       reasoning was that the global gNorm clip plus
        //       `softMaxCrossEntropy`'s internal log-sum-exp stability
        //       would bound things. That reasoning was wrong: with
        //       signed-advantage multiplication, the loss is unbounded
        //       below, the gradient on the played logit does not
        //       vanish as `p(played) → 0`, gNorm clip preserves
        //       direction so every clipped step pushes the same way,
        //       and momentum integrates the consistent direction into
        //       a 5+ orders-of-magnitude logit blowup over ~1 hour of
        //       training (observed in dcm_log_20260509-155952.txt;
        //       full analysis in CHECK_NEXT.md).
        //
        // The current fix bounds the loss at a structural level
        // instead — label smoothing (above) gives both CE branches a
        // reachable fixed point, and the signed-advantage split with
        // complementary CE on the negative branch (below) keeps both
        // signs of advantage bounded below by zero without dropping
        // any samples. At convergence the per-position positive CE
        // settles near the positive-target entropy (`H(positive) ≈
        // 0.64 nats` for the current ε=`policyLabelSmoothingEpsilon`
        // default, |legal|≈30) and the complement CE settles near the
        // complement-target entropy, which is *higher* than the
        // positive-target entropy because the (1−ε) main mass spreads
        // over `(|legal|−1)` cells in the complement vs 1 cell in the
        // positive target (e.g. `H(complement) ≈ 3.4 nats` at the same
        // ε default, |legal|≈30). Different equilibrium *magnitudes*, but
        // both equilibria are reachable and bounded — that's what
        // matters for stability; absolute magnitude isn't a divergence
        // signal here.
        // Either can be transiently *large* — up to ≈ log(ChessNetwork.policySize)
        // nats while raw softmax mass is still mostly on illegal
        // cells, the post-`acc5340` recovery regime — but a large CE
        // *value* is not a large *update*: the CE's gradient on every
        // logit (legal or illegal) is `softmax_raw − target ∈ [−1, 1]`,
        // a hard bound that holds regardless of how concentrated the raw
        // softmax is. So no graph-level CE clamp is needed, and feeding
        // raw rather than masked logits adds no divergence vector — if
        // anything it's stabilizing, since the illegal-logit gradient
        // (`= softmax_raw(illegal) ≥ 0`) actively drains the mass that
        // would otherwise inflate `pLogitAbsMax`.
        // --- Advantage baseline: (z − vBaseline) · −log p(a*) ---
        //
        // `vBaseline` is a placeholder fed, each step, with a fresh
        // forward pass of the current trainer network over the batch
        // positions (staged in `trainStepFromReplay` phase 3 — the
        // ReplayBuffer no longer carries a per-position baseline
        // column; the WDL rewrite made the play-time-frozen baseline
        // obsolete, on-disk format v6→v7). Feeding it through a
        // placeholder is the MPSGraph-compatible way to "detach"
        // (MPSGraph has no stopGradient op, verified empirically in
        // the 22:35 CDT gradient-stop experiment: `variableFromTensor`
        // + `read` does not block backward flow), so no gradient flows
        // from the policy loss back through the baseline. The advantage
        // formulation reduces policy-gradient variance by 5–20× per
        // standard REINFORCE-with-baseline literature, with zero bias:
        // the baseline only has to be a function of state, which the
        // network's own value estimate is.
        // The advantage's credit is `z` itself unless the run trains on
        // stored credits (`PolicyMoveCredit`).
        let advantage = graph.subtraction(policyCredit, vBaseline, name: "advantage")
        // Per-batch advantage standardization: `A / RMS(A)`
        // before multiplying into the policy loss. Stabilizes the
        // policy-gradient magnitude batch-to-batch.
        //
        // DEPRECATED: Centering (subtracting E[A]) was found to cause
        // policy collapse in draw-heavy regimes by inverting the
        // signal for draws. We now preserve the absolute sign of the
        // advantage while still dividing by the magnitude to keep
        // step sizes comparable batch-to-batch.
        //
        // REFINED: We use the Root Mean Square (RMS) for normalization
        // rather than Standard Deviation (σ). Standard Deviation
        // subtracts the mean, which acts as a "Bias Amplifier" after
        // a weight rewind (where E[A] is large and σ is small, leading
        // to a massive multiplier). RMS measures total power and
        // correctly scales the update regardless of systematic bias.
        //
        // MPSGraph has no stopGradient — but advantage is a pure
        // function of placeholders (`policyCredit`, `vBaseline`), so no gradient
        // path flows through `rms` back into trainable variables.
        // That's what makes this the "safe" standardization:
        // it adjusts the forward value used as the REINFORCE weight,
        // never touches the autograd path.
        //
        // ε of 1e-6 is conservative. We floor the power at
        // `advantagePowerFloor` (rms 0.2) via `graph.maximum` so that a
        // homogeneous batch (e.g. all draws) doesn't produce an infinite
        // gradient. The pre-floor mean square is a lean target, read back
        // every step for the step lines' `advRMS=` / `advFloored=`.
        let advantageSq = graph.square(
            with: advantage,
            name: "advantage_sq"
        )
        let advantageMS = graph.mean(
            of: advantageSq,
            axes: [0, 1],
            name: "advantage_mean_square"
        )
        let advantagePowerFloor = graph.constant(Self.advantagePowerFloor, dataType: lossDType)
        let advantagePowerForNorm = graph.maximum(
            advantageMS,
            advantagePowerFloor,
            name: "advantage_power_for_norm"
        )
        let advantageNormEps = graph.constant(Self.advantageNormEpsilon, dataType: lossDType)
        let advantageRMSForNorm = graph.squareRoot(
            with: graph.addition(
                advantagePowerForNorm,
                advantageNormEps,
                name: "advantage_rms_sum"
            ),
            name: "advantage_rms_for_norm"
        )
        let advantageNormalized = graph.division(
            advantage,
            advantageRMSForNorm,
            name: "advantage_normalized"
        )
        // Signed-advantage policy gradient.
        //
        //   weightedCE = max(0, advNorm) · positiveCE
        //              + max(0, −advNorm) · negativeBranch
        //
        // Both products are non-negative by construction (the complement
        // CE and the unlikelihood are both ≥ 0), so the total policy loss
        // is bounded below by 0 regardless of advantage sign. Equilibria:
        //   • Positive branch (advNorm > 0): p(played) → (1 − ε) + ε/|legal|
        //     — the legacy smoothed-CE attractor.
        //   • Complement CE (advNorm < 0): p(played) → ε/|legal|
        //     — structural mirror of the positive attractor; the
        //     (1 − ε) main mass redistributes over `(|legal| − 1)`
        //     other legal moves. Per-other-legal target mass therefore
        //     `(1 − ε)/(|legal| − 1) + ε/|legal|`, NOT the same as the
        //     positive branch's per-played mass — the structural form
        //     mirrors but the per-cell magnitudes (and hence the
        //     complement-target entropy) don't.
        //   • Unlikelihood (advNorm < 0): p(played) → 0 with a vanishing
        //     pull (∝ p(played)); the other legal moves keep their
        //     relative order.
        //
        // The form is a runtime selector so the user can A/B the two
        // negative branches and the legacy positive-only clamp regime
        // without recompiling. Off multiplies the branch by exactly 0 and
        // we recover `max(0, advNorm) · positiveCE` — the historical "wins
        // teach, losses contribute nothing" form.
        //
        // The diagnostic `policyLossWin` / `policyLossLoss` split
        // below (z-sign masked means of `weightedCE`) reports the
        // per-sign loss CONTRIBUTION rather than only the positive
        // branch's. With a negative branch live, `policyLossLoss`
        // becomes the rolling negative-A signal — off, it is
        // identically zero since loss positions clamp out; on, it's the
        // headline "is the network learning from losses and draws as
        // well as wins" diagnostic. Its magnitude depends on the form:
        // the complement CE settles near the complement-target entropy
        // (several nats), the unlikelihood near 0.
        let signedAdvantagePolicy = HeadLossGraph.advantageWeightedPolicyLoss(
            graph: graph,
            advantage: advantageNormalized,
            uniformWeight: policyUniformWeight,
            playedMoveLoss: negLogProb,
            negativeBranchLoss: negativeBranchPerPosition
        )
        let weightedCE = signedAdvantagePolicy.lossPerPosition
        let policyWeightUpMeanTensor = graph.mean(of: signedAdvantagePolicy.weightUp, axes: [0, 1], name: "policy_weight_up_mean")
        // With the negative branch off, nothing is pushed down whatever the
        // advantage says, so the reported weight is 0.
        let policyWeightDownMeanTensor = graph.mean(
            of: graph.multiplication(
                signedAdvantagePolicy.weightDown,
                HeadLossGraph.negativeBranchEnabled(
                    graph: graph, selector: negativeAdvantagePolicyLossSelectorTensor, name: "policy_weight_down_enabled"),
                name: "policy_weight_down_applied"),
            axes: [0, 1],
            name: "policy_weight_down_mean"
        )
        let policyLoss = graph.mean(
            of: weightedCE,
            axes: [0, 1],
            name: "policy_loss"
        )

        // --- Outcome-partitioned policy loss (diagnostic only) ---
        //
        // Split the batch policy loss by the sign of `z` (the
        // play-time outcome) so the curve can be read unambiguously:
        //   `policyLossWin` = mean over z > +0.5
        //   `policyLossLoss` = mean over z < -0.5
        // The mean computation is `sum(weightedCE * mask) / sum(mask)`.
        // We add a tiny epsilon to the denominator so a batch with
        // zero wins (or zero losses) returns 0 instead of NaN; that
        // case is rare but does happen near the start of a session.
        // These tensors are diagnostic-only — they're fetched via
        // `targetTensors`, never feed back into `totalLoss`, so
        // autodiff doesn't walk into them. fp32 like the rest of the loss
        // path, so the batch sums keep their tails.
        let zPosThreshold = graph.constant(0.5, dataType: lossDType)
        let zNegThreshold = graph.constant(-0.5, dataType: lossDType)
        let maskWin = graph.cast(
            graph.greaterThan(z, zPosThreshold, name: "z_gt_pos_thresh"),
            to: lossDType,
            name: "mask_win"
        )
        let maskLoss = graph.cast(
            graph.lessThan(z, zNegThreshold, name: "z_lt_neg_thresh"),
            to: lossDType,
            name: "mask_loss"
        )
        let weightedCEWin = graph.multiplication(weightedCE, maskWin, name: "weighted_ce_win")
        let weightedCELoss = graph.multiplication(weightedCE, maskLoss, name: "weighted_ce_loss")
        let winSum = graph.reductionSum(with: weightedCEWin, axes: [0, 1], name: "weighted_ce_win_sum")
        let lossSum = graph.reductionSum(with: weightedCELoss, axes: [0, 1], name: "weighted_ce_loss_sum")
        let winMaskSum = graph.reductionSum(with: maskWin, axes: [0, 1], name: "mask_win_sum")
        let lossMaskSum = graph.reductionSum(with: maskLoss, axes: [0, 1], name: "mask_loss_sum")
        let denomEps = graph.constant(1e-6, dataType: lossDType)
        let policyLossWin = graph.division(
            winSum,
            graph.addition(winMaskSum, denomEps, name: "mask_win_sum_eps"),
            name: "policy_loss_win"
        )
        let policyLossLoss = graph.division(
            lossSum,
            graph.addition(lossMaskSum, denomEps, name: "mask_loss_sum_eps"),
            name: "policy_loss_loss"
        )

        // --- Value loss: categorical cross-entropy over W/D/L logits ---
        //
        // The value head emits 3 raw logits per position
        // (`network.valueLogits`, shape [batch, 3], slot order
        // [win, draw, loss]). The training target is a one-hot over the
        // play-time outcome z ∈ {+1, 0, −1}, mapped to a slot by
        // `idx = 1 − z` (z=+1→0 win, z=0→1 draw, z=−1→2 loss),
        // optionally label-smoothed by `value_label_smoothing_epsilon`:
        //      target = (1 − ε)·oneHot(1−z) + ε·(1/3)
        // Loss = mean over batch of −Σ_c target_c · logSoftmax(logits)_c
        // (i.e. `softMaxCrossEntropy` with reductionType .none, then mean).
        //
        // Why CE-over-WDL instead of MSE-on-a-tanh-scalar: on a
        // draw-heavy self-play buffer the scalar tanh head collapsed to
        // ≈0 ("everything is a draw") and stopped producing useful
        // gradient — the arena plateau-at-parity in the build-893 run.
        // A 3-way classifier keeps a usable gradient because the draw
        // class is just one of three competing logits. See
        // wdl-value-head.md. `network.valueLogits` is referenced only
        // here (the policy loss never touches it) and this CE never
        // references the policy logits, so the two losses keep disjoint
        // autograd subgraphs joined only at the shared trunk — same as
        // the old MSE term.
        //
        // NOTE on `draw_penalty`: by the time `z` reaches the graph it
        // may have been rewritten from 0.0 to `-drawPenalty` for drawn
        // positions (see `trainStepFromReplay` phase 3). With the
        // default `drawPenalty = 0` that's a no-op. For any
        // `drawPenalty ∈ (0, 1)`, `int(1 − z)` truncates back to slot 1
        // (draw), so the value target here is unchanged — the contempt
        // effect lives entirely in the policy-gradient path, not this
        // CE. Only the full `drawPenalty = 1` lands on slot 2 (loss),
        // relabeling drawn positions as losses; that is the one setting
        // where the value target stops matching the true game result.
        // Documented so it isn't mistaken for a bug.

        // value_label_smoothing_epsilon — scalar placeholder, live-tunable;
        // declared here next to its only consumer (the smoothed target).
        // fp32 and fed the raw `Float`, like the policy ε.
        let valueLabelSmoothingEpsilonTensor = graph.placeholder(
            shape: [1],
            dataType: lossDType,
            name: "value_label_smoothing_epsilon"
        )
        // Per-position mean of the value logits over the classes, BEFORE
        // centering — the value head's shared offset, reported as
        // `valueLogitMean` for both head styles. Only the W/D/L loss reads
        // the centered logits; on the scalar head they are left unconsumed.
        let (valueLogitsCentered, valueLogitMeanPerPos) = HeadLossGraph.centerLogits(
            network.valueLogits, graph: graph, name: "value_logits"
        )
        let valueLogitMeanTensor = graph.mean(
            of: valueLogitMeanPerPos,
            axes: [0, 1],
            name: "value_logit_mean"
        )

        // The value loss depends on the head style. The W/D/L softmax head
        // trains with categorical cross-entropy against a smoothed one-hot
        // on the outcome slot; the scalar tanh head trains with MSE between
        // its `tanh` scalar and the outcome `z` directly. Both still feed
        // the same `valueLoss` scalar downstream.
        let valueLoss: MPSGraphTensor
        switch network.arch.valueHeadStyle {
        case .wdlSoftmax:
            // Smoothed one-hot on slot `1 − z`, fp32 and renormalized to sum
            // to exactly 1: a rounded `1/3` leaves a residue that pushes all
            // three logits together — the shared offset — every step. See
            // `HeadLossGraph.valueTarget` for the slot mapping, including a
            // `drawPenalty`-rewritten z.
            let valueSmoothedTarget = HeadLossGraph.valueTarget(
                graph: graph,
                z: z,
                epsilon: valueLabelSmoothingEpsilonTensor,
                classes: network.arch.valueHeadClasses
            )
            // The CE reads the centered logits, for the same reason as the
            // policy: the shared direction's gradient becomes exactly zero,
            // so the offset cannot drift. Only this head style: centering
            // the scalar head's single logit would pin it at 0.
            // softMaxCrossEntropy has an autodiff rule and accepts an
            // arbitrary (here: smoothed) label tensor — same reasoning as
            // the policy CE above.
            let valueCEPerPos = graph.softMaxCrossEntropy(
                valueLogitsCentered,
                labels: valueSmoothedTarget,
                axis: 1,
                reuctionType: .none,
                name: "value_ce_raw"
            )
            // .none reduces the class axis → one loss per batch element
            // ([batch]); reshape to [batch, 1] so the mean lines up with
            // the rest of the scalar reductions.
            let valueCEPerPosReshaped = graph.reshape(valueCEPerPos, shape: [-1, 1], name: "value_ce_per_pos")
            valueLoss = graph.mean(of: valueCEPerPosReshaped, axes: [0, 1], name: "value_loss")

        case .scalarTanh:
            // MSE between the tanh value scalar (`network.valueOutput`, which
            // is the raw tanh for this head style) and the outcome target z.
            // Label smoothing is a W/D/L-distribution concept and does not
            // apply here, so `valueLabelSmoothingEpsilonTensor` is unused on
            // this path (still created + fed so the graph/feed shape is
            // stable across head styles).
            let valueDiff = graph.subtraction(network.valueOutput, z, name: "value_tanh_diff")
            let valueSq = graph.multiplication(valueDiff, valueDiff, name: "value_tanh_sq")
            valueLoss = graph.mean(of: valueSq, axes: [0, 1], name: "value_loss")
        }

        // --- Value-head output diagnostics ---
        //
        // `network.valueOutput` is now the derived scalar p_win − p_loss
        // (no tanh). `valueMean` near 0 = healthy on an early-training,
        // draw-heavy buffer (most positions ≈ draw → p_win ≈ p_loss).
        // `valueAbsMean` near 1 = the head confidently classifies
        // win-or-loss everywhere. The W/D/L probability means
        // (`valueProbWin/Draw/Loss` = batch means of the three softmax
        // columns of `network.valueProbs`) are the direct collapse
        // probe: `valueProbDraw → 1.0` is the new representation's
        // "everything is a draw" — the exact failure the WDL head is
        // meant to break out of, watch it like the old `vAbs`. All are
        // diagnostic-only `targetTensors`, never on the totalLoss
        // autograd path.
        let valueMean = graph.mean(
            of: network.valueOutput,
            axes: [0, 1],
            name: "value_mean"
        )
        let valueAbs = graph.absolute(with: network.valueOutput, name: "value_abs")
        let valueAbsMean = graph.mean(
            of: valueAbs,
            axes: [0, 1],
            name: "value_abs_mean"
        )
        // W/D/L probability means exist only for the 3-column softmax head;
        // the scalar tanh head's `valueProbs` is a single column, so slicing
        // columns 1/2 would be out of bounds. Report zeros there so the
        // stats readback slots stay well-formed (the UI's W/D/L row simply
        // reads flat for a tanh net).
        let valueProbWin: MPSGraphTensor
        let valueProbDraw: MPSGraphTensor
        let valueProbLoss: MPSGraphTensor
        switch network.arch.valueHeadStyle {
        case .wdlSoftmax:
            let valueProbWinCol = graph.sliceTensor(network.valueProbs, dimension: 1, start: 0, length: 1, name: "value_prob_win_col")
            let valueProbDrawCol = graph.sliceTensor(network.valueProbs, dimension: 1, start: 1, length: 1, name: "value_prob_draw_col")
            let valueProbLossCol = graph.sliceTensor(network.valueProbs, dimension: 1, start: 2, length: 1, name: "value_prob_loss_col")
            valueProbWin = graph.mean(of: valueProbWinCol, axes: [0, 1], name: "value_prob_win")
            valueProbDraw = graph.mean(of: valueProbDrawCol, axes: [0, 1], name: "value_prob_draw")
            valueProbLoss = graph.mean(of: valueProbLossCol, axes: [0, 1], name: "value_prob_loss")
        case .scalarTanh:
            // No W/D/L distribution for a 1-logit tanh head; report zeros. These
            // MUST be three DISTINCT graph tensors: the diagnostic readback keys
            // its results dict by tensor, and an anonymous `graph.constant(0)`
            // can be interned by MPSGraph into a single shared tensor — which
            // would duplicate-key the dictionary and trap on every stats step.
            // Three separate multiplication ops (real tensor × 0) are guaranteed
            // distinct tensor objects that all evaluate to 0.
            let zeroScale = graph.constant(0.0, dataType: lossDType)
            valueProbWin = graph.multiplication(valueMean, zeroScale, name: "value_prob_win_inactive")
            valueProbDraw = graph.multiplication(valueAbsMean, zeroScale, name: "value_prob_draw_inactive")
            valueProbLoss = graph.multiplication(valueMean, zeroScale, name: "value_prob_loss_inactive")
        }

        // --- Policy entropy ---
        //
        // H(p) = −Σ p · log p over the legal-move (masked) softmax, per
        // position, then mean across batch. Range per position is
        // [0, log(legal-move count)] nats — illegal cells carry no mass, so
        // the 4864-cell log(policySize) ≈ 8.49 is not the ceiling. Random
        // init sits near the ceiling, a collapsed policy heads toward 0.
        //
        // This tensor serves two roles: a diagnostic read via run-time
        // fetch AND a predecessor of totalLoss via the entropy
        // regularization term below. Because it flows into totalLoss,
        // every op on this path must have an MPSGraph autograd rule —
        // that rules out the max-subtracted logsumexp construction
        // (reductionMaximum has no gradient implementation). Built
        // here from graph.softMax (has gradient) plus log(p+ε) so
        // autodiff can walk the whole path cleanly. softMax is
        // numerically stable internally, and the ε clamp keeps
        // log/log-gradient finite on moves where p underflows to 0.
        //
        // ε = 1e-7 rather than 1e-10: in exact math the chain-rule
        // p factor on the outer multiply cancels the 1/x blowup of
        // log's local gradient (upstream grad for log(p+ε) is p, so
        // the composed contribution is p/(p+ε) ∈ [0,1]). That bound
        // holds regardless of ε, so a looser floor is free insurance
        // against FP32 edge cases without meaningfully biasing the
        // entropy estimate — at uniform init each p ≈ 1/4864 ≈ 2e-4,
        // well above 1e-7, so the clamp only bites once the policy
        // is already near-collapsed (at which point the pEnt alarm
        // has fired anyway). MPSGraph as of macOS 26.4 SDK still
        // exposes no stopGradient/detach, so feeding labels through
        // a placeholder or rebuilding as log-softmax-from-logits
        // (max-subtract needs reductionMaximum → no gradient) remain
        // closed off; the ε-bumped form is the available mitigation.
        //
        // NOTE: We use MASKED logits for the entropy bonus. This
        // encourages exploration within the set of legal moves without
        // perversely rewarding mass placement on illegal moves (the
        // prior unmasked form acted as an attractor for the ~4834
        // illegal cells). This is the *opposite* of the policy CE,
        // which is over the RAW logits (structural piece 3 above): the
        // CE has a legal-only *target* so it can never reward illegal
        // mass and it *must* see the raw logits to push them down; the
        // entropy bonus has no target — it just rewards spreading — so
        // over raw logits it would pay to spread onto the illegal cells.
        // CE → raw, entropy bonus → masked.
        let softmaxLegal = graph.softMax(
            with: maskedLogits,
            axis: 1,
            name: "policy_softmax_legal"
        )
        // The whole log-path of the entropy (the `+ε` clamp, the `log`, and
        // the `p·log p` product) runs in fp32 — the loss path's dtype, since
        // the policy logits come out of the head's fp32 tail. The
        // clamp is ε = 1e-7, but fp16's smallest *normal* is 2⁻¹⁴ ≈ 6.1e-5,
        // so in fp16 the constant 1e-7 is a denormal — and MPS flushes fp16
        // denormals to zero, which silently voids the clamp. A masked
        // (illegal) cell then has softmax = 0, so softmax+ε = 0,
        // log(0) = −∞, and p·log p = 0·(−∞) = NaN. Because this scalar feeds
        // `total_loss` through the entropy regularizer, that NaN poisons the
        // total and the gradient even when the regularizer coefficient is 0
        // (0·NaN = NaN). Widening to fp32 first keeps ε representable (fp32
        // min normal ≈ 1.2e-38) so the clamp does its job. bf16 was never
        // broken here — its exponent range matches fp32, so 1e-7 was always
        // representable — but it computes the per-element log-path more
        // accurately in fp32 too.
        let softmaxLegalForLog = softmaxLegal
        let logEpsConst = graph.constant(1e-7, dataType: .float32)
        let softmaxClampedLegal = graph.addition(
            softmaxLegalForLog,
            logEpsConst,
            name: "policy_softmax_legal_clamped"
        )
        let logSoftmaxLegal = graph.logarithm(
            with: softmaxClampedLegal,
            name: "policy_log_softmax_legal"
        )
        let pLogPLegal = graph.multiplication(
            softmaxLegalForLog,
            logSoftmaxLegal,
            name: "p_log_p_legal"
        )
        // `pLogPLegal` is fp32; reduce the per-position entropy (a sum over
        // every p·log p term) and batch mean in fp32. The scalar feeds
        // `total_loss` via the entropy regularizer and is read back as `pEnt`.
        let negEntropyPerPos = graph.reductionSum(
            with: pLogPLegal,
            axis: 1,
            name: "neg_entropy_per_pos_f32"
        )
        let entropyPerPos = graph.negative(
            with: negEntropyPerPos,
            name: "entropy_per_pos_f32"
        )
        let policyEntropy = graph.mean(
            of: entropyPerPos,
            axes: [0, 1],
            name: "policy_entropy"
        )

        // --- Illegal mass penalty ---
        //
        // Directly penalizes probability mass that leaks past the mask.
        // Unlike the entropy bonus, this has a stable attractor at
        // 100% legal mass. Minimizing total loss minimizes this term.
        // Over the centered logits: the same distribution as the raw ones,
        // with the shared direction's gradient removed.
        let unmaskedSoftmax = graph.softMax(
            with: policyLogitsCentered,
            axis: 1,
            name: "policy_softmax_unmasked"
        )
        // The per-position illegal-mass sum and the batch mean accumulate in
        // fp32 (the loss path's dtype); this term joins `total_loss` and is
        // the `[STATS]` illegal-mass signal, so its tail must survive.
        let illegalMassPerPos = graph.reductionSum(
            with: graph.multiplication(
                unmaskedSoftmax,
                illegalMask,
                name: "policy_illegal_mass_per_pos_masked"
            ),
            axis: 1,
            name: "policy_illegal_mass_per_pos"
        )
        let illegalMassPenalty = graph.mean(
            of: illegalMassPerPos,
            axes: [0, 1],
            name: "illegal_mass_penalty"
        )

        // --- Policy non-negligible count (diagnostic) ---
        //
        // Count of softmax entries above 1/policySize (the uniform
        // probability), averaged across the batch. Starts near
        // ~policySize/2 with random init and drops as the policy
        // concentrates on promising moves. Like entropy, this is
        // diagnostic-only and not in totalLoss.
        let nonNegThreshold = graph.constant(
            1.0 / Double(ChessNetwork.policySize),
            dataType: lossDType
        )
        // Legal-cell count: cells whose MASKED softmax is above
        // 1/policySize. The masked softmax is renormalized over legal
        // cells (illegals get ~0 after the -1e9 bias), so anything
        // above 1/policySize here is necessarily a legal cell with
        // meaningful mass.
        let aboveThreshold = graph.greaterThan(
            softmaxLegal,
            nonNegThreshold,
            name: "policy_above_thresh"
        )
        let aboveFloat = graph.cast(
            aboveThreshold,
            to: lossDType,
            name: "policy_above_float"
        )
        let countPerPos = graph.reductionSum(
            with: aboveFloat,
            axis: 1,
            name: "policy_nonneg_per_pos"
        )
        let policyNonNegCount = graph.mean(
            of: countPerPos,
            axes: [0, 1],
            name: "policy_nonneg_count"
        )

        // Illegal-cell count: cells whose UNMASKED softmax is above
        // 1/policySize, restricted to illegal positions via the mask.
        // A healthy network with the legal mask doing its job sees
        // illegal mass approach 0, so this count should trend toward
        // 0 over training. A rising illegal-above-uniform count is a
        // direct signal that mass is leaking onto illegal cells.
        let unmaskedAboveThreshold = graph.greaterThan(
            unmaskedSoftmax,
            nonNegThreshold,
            name: "policy_above_thresh_unmasked"
        )
        let unmaskedAboveFloat = graph.cast(
            unmaskedAboveThreshold,
            to: lossDType,
            name: "policy_above_float_unmasked"
        )
        // Multiply by the illegal mask (per-position vector with 1.0
        // at illegal indices, 0.0 at legal). Sum gives per-position
        // count of illegal cells above uniform.
        let illegalAboveFloat = graph.multiplication(
            unmaskedAboveFloat,
            illegalMask,
            name: "policy_above_illegal_per_cell"
        )
        let illegalCountPerPos = graph.reductionSum(
            with: illegalAboveFloat,
            axis: 1,
            name: "policy_nonneg_illegal_per_pos"
        )
        let policyNonNegIllegalCount = graph.mean(
            of: illegalCountPerPos,
            axes: [0, 1],
            name: "policy_nonneg_illegal_count"
        )

        // --- Policy logit-magnitude probe (diagnostic) ---
        //
        // Batch mean of `max_i |logits[i]|`. Pre-saturation early
        // warning: entropy alone can look healthy while a single
        // runaway logit is already pulling the softmax toward a
        // one-hot, so a direct measurement of the largest logit
        // magnitude complements `policyEntropy`. Diagnostic only —
        // not on the totalLoss autograd path, so the lack of a
        // gradient for `reductionMaximum` is fine. Reads the head's raw
        // output, not the loss's centered copy, so it keeps reporting the
        // magnitudes the network actually emits.
        let policyLogitAbs = graph.absolute(
            with: network.policyOutput,
            name: "policy_logit_abs"
        )
        let policyLogitAbsMaxPerPos = graph.reductionMaximum(
            with: policyLogitAbs,
            axis: 1,
            name: "policy_logit_abs_max_per_pos"
        )
        let policyLogitAbsMax = graph.mean(
            of: policyLogitAbsMaxPerPos,
            axes: [0, 1],
            name: "policy_logit_abs_max"
        )

        // --- Played-move probability (diagnostic) ---
        //
        // Per-position probability the softmax assigns to the actually
        // played move: `softmax[movePlayed]`, computed as
        // `sum(softmax * oneHot)` along the class axis. Reuses the
        // existing `oneHot` and `softmax` tensors so no new materialization
        // is needed.
        //
        // The **unconditional** batch mean of this quantity is directionally
        // ambiguous under this trainer's advantage-normalized policy loss.
        // `advantage_normalized = advantage / RMS(advantage)` preserves the
        // sign of `advantage`, so positions with `z > vBaseline` pull
        // `p(a*)` up and positions with `z < vBaseline` pull it down.
        // Whether the batch's unconditional `p(a*)` mean trends up,
        // down, or stays flat depends on the win/draw/loss mix and the
        // value-head calibration — it can sit near `1/policySize` even
        // when learning is healthy, especially in the draw-heavy regime
        // where most positions have `z ≈ 0`. We keep it as a coarse
        // index-mismatch probe (both conditionals flat near `1/policySize`
        // is strong evidence of action-index misalignment) and emit two
        // **advantage-sign-conditional** means as the real direction-of-
        // learning signal: `playedMoveProbPosAdv` (conditioned on
        // `advantage > 0`) should rise and `playedMoveProbNegAdv`
        // (conditioned on `advantage < 0`) should fall as training
        // progresses. The divergence between the two is the health
        // signal, not the raw mean.
        let playedSoftmaxMasked = graph.multiplication(
            softmaxLegal,
            oneHot,
            name: "played_softmax_masked"
        )
        let playedProbPerPos = graph.reductionSum(
            with: playedSoftmaxMasked,
            axis: 1,
            name: "played_prob_per_pos"
        )
        let playedMoveProbTensor = graph.mean(
            of: playedProbPerPos,
            axes: [0, 1],
            name: "played_move_prob"
        )

        // Advantage-sign masks on the raw advantage `A = z - vBaseline`
        // (not the batch-normalized form — we want the intrinsic sign
        // of the REINFORCE weight for the diagnostic, not a post-
        // centering reclassification). Shape [batch, 1], same as
        // `advantage` and `playedProbPerPos`.
        let zeroConstPlayedProb = graph.constant(0.0, dataType: lossDType)
        let playedPosMaskBool = graph.greaterThan(
            advantage,
            zeroConstPlayedProb,
            name: "played_prob_pos_mask_bool"
        )
        let playedPosMask = graph.cast(
            playedPosMaskBool,
            to: lossDType,
            name: "played_prob_pos_mask"
        )
        let playedNegMaskBool = graph.lessThan(
            advantage,
            zeroConstPlayedProb,
            name: "played_prob_neg_mask_bool"
        )
        let playedNegMask = graph.cast(
            playedNegMaskBool,
            to: lossDType,
            name: "played_prob_neg_mask"
        )
        // Conditional mean = E[p(a*) · 1[A>0]] / E[1[A>0]]. Using batch
        // means rather than raw sums keeps the scale identical to the
        // unconditional `played_move_prob` so the three metrics are
        // directly comparable in logs. Division by zero (no batch row
        // has A>0) yields NaN; the Swift-side `recordStep` guards on
        // `isFinite` before pushing into the rolling window.
        let playedProbPosTensor = graph.multiplication(
            playedProbPerPos,
            playedPosMask,
            name: "played_prob_pos"
        )
        let playedProbNegTensor = graph.multiplication(
            playedProbPerPos,
            playedNegMask,
            name: "played_prob_neg"
        )
        let playedPosProductMean = graph.mean(
            of: playedProbPosTensor,
            axes: [0, 1],
            name: "played_prob_pos_product_mean"
        )
        let playedNegProductMean = graph.mean(
            of: playedProbNegTensor,
            axes: [0, 1],
            name: "played_prob_neg_product_mean"
        )
        let playedPosFrac = graph.mean(
            of: playedPosMask,
            axes: [0, 1],
            name: "played_prob_pos_frac"
        )
        let playedNegFrac = graph.mean(
            of: playedNegMask,
            axes: [0, 1],
            name: "played_prob_neg_frac"
        )
        let playedMoveProbPosAdvTensor = graph.division(
            playedPosProductMean,
            playedPosFrac,
            name: "played_move_prob_pos_adv"
        )
        let playedMoveProbNegAdvTensor = graph.division(
            playedNegProductMean,
            playedNegFrac,
            name: "played_move_prob_neg_adv"
        )

        // --- Advantage-distribution scalars (diagnostic) ---
        //
        // `advantage` is the [batch, 1] per-position `credit − vBaseline`
        // term that weights the policy loss. Its distribution tells
        // us whether the baseline is absorbing outcome variance
        // (advantageMean near 0, small std = good) or biasing
        // updates in one direction (mean far from 0), and whether
        // updates have the right dynamic range (std, min, max).
        //
        // None of these scalars flow into totalLoss — they are
        // diagnostic-only `targetTensors`, so `reductionMinimum` /
        // `reductionMaximum`'s missing autograd rules aren't an
        // issue.
        let advantageMeanTensor = graph.mean(
            of: advantage,
            axes: [0, 1],
            name: "advantage_mean"
        )
        let advantageSqForStd = graph.square(
            with: advantage,
            name: "advantage_sq"
        )
        let advantageMeanSq = graph.mean(
            of: advantageSqForStd,
            axes: [0, 1],
            name: "advantage_mean_sq"
        )
        // Var = E[A²] − (E[A])². Use unbiased? No — the batch is not
        // a sample of an unknown population; it's just this batch.
        // Biased (population) variance is the natural descriptor.
        let advantageMeanSquared = graph.multiplication(
            advantageMeanTensor,
            advantageMeanTensor,
            name: "advantage_mean_squared"
        )
        let advantageVar = graph.subtraction(
            advantageMeanSq,
            advantageMeanSquared,
            name: "advantage_var"
        )
        // Clamp to zero before sqrt — E[A²] − E[A]² is nonnegative
        // in exact arithmetic but can go slightly negative under
        // float rounding when the batch is extremely homogeneous.
        let zeroConst = graph.constant(0.0, dataType: lossDType)
        let advantageVarClamped = graph.maximum(
            advantageVar,
            zeroConst,
            name: "advantage_var_clamped"
        )
        let advantageStdTensor = graph.squareRoot(
            with: advantageVarClamped,
            name: "advantage_std"
        )
        let advantageMinTensor = graph.reductionMinimum(
            with: advantage,
            axes: [0, 1],
            name: "advantage_min"
        )
        let advantageMaxTensor = graph.reductionMaximum(
            with: advantage,
            axes: [0, 1],
            name: "advantage_max"
        )
        // frac(A > 0): cast comparison to float, mean over batch.
        let advantageGreaterZero = graph.greaterThan(
            advantage,
            zeroConst,
            name: "advantage_pos_mask"
        )
        let advantageGreaterZeroFloat = graph.cast(
            advantageGreaterZero,
            to: lossDType,
            name: "advantage_pos_mask_float"
        )
        let advantageFracPosTensor = graph.mean(
            of: advantageGreaterZeroFloat,
            axes: [0, 1],
            name: "advantage_frac_pos"
        )
        // frac(|A| < 0.05): "near-zero-signal" positions whose
        // policy-gradient contribution is tiny. Threshold 0.05
        // picked as a small fixed cutoff — positions
        // where the fresh baseline already predicts z closely are
        // "well-learned" and shouldn't update much.
        let advantageAbs = graph.absolute(with: advantage, name: "advantage_abs")
        let smallThreshold = graph.constant(0.05, dataType: lossDType)
        let advantageSmallMask = graph.lessThan(
            advantageAbs,
            smallThreshold,
            name: "advantage_small_mask"
        )
        let advantageSmallMaskFloat = graph.cast(
            advantageSmallMask,
            to: lossDType,
            name: "advantage_small_mask_float"
        )
        let advantageFracSmallTensor = graph.mean(
            of: advantageSmallMaskFloat,
            axes: [0, 1],
            name: "advantage_frac_small"
        )

        // --- Total loss ---
        //
        // Policy loss is REINFORCE on the played move over a `policySize`-way
        // softmax, so its gradient is naturally much weaker than the
        // value head's (z−v)² gradient. Scale the policy term up by K
        // so both heads get meaningful gradient during the pre-MCTS
        // bootstrap phase of training.
        //
        // K is applied as a true coefficient on policyLoss only — no
        // global normalizer, because dividing the sum divides every
        // term and cancels the relative boost. If the larger effective
        // learning rate on the shared trunk causes instability, lower
        // the LR rather than adding a normalizer. Live-tunable via
        // the `policyLossWeight` placeholder so the user can dial it
        // down if the amplified policy gradient is the source of
        // gradient-clip saturation.
        // The four optimizer-update scalars (lr, weight decay, grad-clip
        // max-norm, momentum below) are declared **fp32 regardless of
        // `dtype`**. They are consumed only by the optimizer update, which
        // runs in fp32 in the canonical bf16 path (fp32 master weights — see
        // the SGD/EMA construction below). Feeding them as bf16 and casting
        // up would only recover the bf16-narrowed value (e.g. lr=1e-3 →
        // 0.0009766); an fp32 placeholder fed the raw `Float` keeps them
        // exact. The loss-side scalars (the loss weights, entropy
        // coefficient, both ε, complement enable) are fp32 too, as the loss
        // path's dtype. Every scalar feed NDArray is therefore sized fp32 in
        // `init` and `buildFeeds` writes the raw `Float`.
        let lrTensor = graph.placeholder(
            shape: [1],
            dataType: .float32,
            name: "learning_rate"
        )
        let entropyCoeffTensor = graph.placeholder(
            shape: [1],
            dataType: lossDType,
            name: "entropy_regularization_coeff"
        )
        let weightDecayTensor = graph.placeholder(
            shape: [1],
            dataType: .float32,
            name: "weight_decay_coeff"
        )
        let gradClipMaxNormTensor = graph.placeholder(
            shape: [1],
            dataType: .float32,
            name: "grad_clip_max_norm"
        )
        let policyLossWeightTensor = graph.placeholder(
            shape: [1],
            dataType: lossDType,
            name: "policy_loss_weight"
        )
        let valueLossWeightTensor = graph.placeholder(
            shape: [1],
            dataType: lossDType,
            name: "value_loss_weight"
        )
        let illegalMassWeightTensor = graph.placeholder(
            shape: [1],
            dataType: lossDType,
            name: "illegal_mass_weight"
        )
        // Polyak momentum coefficient μ. μ=0 reduces the velocity term
        // to zero (μ·v_old = 0), so the update collapses to plain
        // SGD-with-decoupled-decay bit-exact. μ=0.9 still amplifies
        // the gradient term by ~1/(1−μ) = 10× in steady state under
        // correlated gradients — pair with a proportional LR drop or
        // expect collapse. Decay is decoupled from velocity so
        // changing μ does NOT amplify weight decay. Live-tunable via
        // the placeholder so the user can dial it without rebuilding
        // the graph.
        let momentumTensor = graph.placeholder(
            shape: [1],
            dataType: .float32,
            name: "momentum_coeff"
        )
        // Engram tables' own update inputs, fp32 like the other optimizer
        // scalars, built only when the network has a table (plan
        // `ENGRAM_MEMORY_PLAN.md` Training): a network without tables gets
        // no new input and its update graph is exactly what it was.
        let engramTableFlags = Self.engramTableTrainableFlags(of: network)
        let hasEngramTables = engramTableFlags.contains(true)
        let engramTableLRMultiplierTensor: MPSGraphTensor? = hasEngramTables
            ? graph.placeholder(shape: [1], dataType: .float32, name: "engram_table_lr_multiplier")
            : nil
        let engramTableWeightDecayTensor: MPSGraphTensor? = hasEngramTables
            ? graph.placeholder(shape: [1], dataType: .float32, name: "engram_table_weight_decay_coeff")
            : nil
        // The Engram projections' own decay coefficients, built only when
        // the network has that projection: a network without Engram gets no
        // new input and its update graph is exactly what it was.
        let engramProjectionRoles = Self.engramProjectionTrainableRoles(of: network)
        let engramValueProjectionWeightDecayTensor: MPSGraphTensor? = engramProjectionRoles.contains(.value)
            ? graph.placeholder(shape: [1], dataType: .float32, name: "engram_value_projection_weight_decay_coeff")
            : nil
        let engramKeyProjectionWeightDecayTensor: MPSGraphTensor? = engramProjectionRoles.contains(.key)
            ? graph.placeholder(shape: [1], dataType: .float32, name: "engram_key_projection_weight_decay_coeff")
            : nil
        let engramTableLearningRate: MPSGraphTensor? = engramTableLRMultiplierTensor.map {
            graph.multiplication(lrTensor, $0, name: "engram_table_learning_rate")
        }
        let weightedPolicy = graph.multiplication(
            policyLossWeightTensor,
            policyLoss,
            name: "weighted_policy_loss"
        )
        let weightedValue = graph.multiplication(
            valueLossWeightTensor,
            valueLoss,
            name: "weighted_value_loss"
        )
        let entropyPenalty = graph.multiplication(
            entropyCoeffTensor,
            policyEntropy,
            name: "entropy_regularization_term"
        )
        let illegalPenalty = graph.multiplication(
            illegalMassWeightTensor,
            illegalMassPenalty,
            name: "illegal_mass_penalty_term"
        )
        let lossWithoutRegularization = graph.addition(
            weightedValue,
            weightedPolicy,
            name: "loss_without_regularization"
        )
        let lossWithEntropy = graph.subtraction(
            lossWithoutRegularization,
            entropyPenalty,
            name: "loss_minus_entropy"
        )
        let totalLossTensor = graph.addition(
            lossWithEntropy,
            illegalPenalty,
            name: "total_loss"
        )

        // --- Gradients w.r.t. trainable variables ---
        //
        // Under `touched_rows` (`EngramTableUpdate.touchedRows`, plan S3) each
        // Engram table is replaced in the gradient list by its gathered rows,
        // giving `dRows`, one row per lookup; the per-unique-row gradient `dU`
        // is then MPSGraph's own gather gradient taken against a compact proxy
        // (`touchedRowGradient`), so no `[rows, width]` table gradient exists.
        // Under `dense` the list is the trainables, as it always was.
        let touchedRowTables = try Self.makeTouchedRowTables(
            network: network, engramTableFlags: engramTableFlags, engramTableUpdate: engramTableOptimizer.update, graph: graph)
        var touchedTableByTrainable: [Int: TouchedRowTable] = [:]
        for table in touchedRowTables { touchedTableByTrainable[table.trainableIndex] = table }
        // Without table momentum (`engram_table_momentum` off, which
        // `touched_rows` requires) the tables keep no velocity (owner request
        // 2026-12-05; decision S2 for touched rows). Empty otherwise, so a
        // dense run with momentum builds exactly its old graph.
        let momentumFreeTrainableIndices: Set<Int> = engramTableOptimizer.momentum
            ? [] : Set(engramTableFlags.indices.filter { engramTableFlags[$0] })
        let headRowsByTrainable = try Self.engramHeadRowsByTrainable(network: network, tables: touchedRowTables)
        let gradientSources: [MPSGraphTensor] = touchedRowTables.isEmpty
            ? network.trainableVariables
            : network.trainableVariables.enumerated().map { index, variable in
                headRowsByTrainable[index] ?? variable
            }
        let grads = graph.gradients(
            of: totalLossTensor,
            with: gradientSources,
            name: "gradients"
        )
        // Each trainable's gradient as the optimizer and the global norm use
        // it: the variable's own gradient, or a touched-rows table's `dU`
        // (`[P, width]`, zero on padding slots: the dense gradient's non-zero
        // rows, so the norm sums the same values).
        var tensorGradients: [MPSGraphTensor] = []
        tensorGradients.reserveCapacity(network.trainableVariables.count)
        for (i, variable) in network.trainableVariables.enumerated() {
            if let table = touchedTableByTrainable[i] {
                guard let headRows = headRowsByTrainable[i], let rowGradient = grads[headRows] else {
                    throw ChessTrainerError.gradientMissing(
                        variable.operation.name.isEmpty ? "trainable[\(i)] (gathered rows)" : "\(variable.operation.name) (gathered rows)")
                }
                tensorGradients.append(try Self.touchedRowGradient(
                    table: variable, rowGradient: rowGradient, touched: table, graph: graph))
            } else {
                guard let grad = grads[variable] else {
                    throw ChessTrainerError.gradientMissing(
                        variable.operation.name.isEmpty ? "trainable[\(i)]" : variable.operation.name
                    )
                }
                tensorGradients.append(grad)
            }
        }

        // --- Global L2 norm across all gradients ---
        //
        // Compute once, reused in (a) the clip-scale denominator and
        // (b) the readback path so the UI can see the pre-clip norm
        // on every step.
        //
        // Per-variable: flatten → square → reduce-sum to a scalar.
        // Then sum all per-variable scalars and take sqrt to get the
        // global L2 norm.
        var gradSumOfSquares: MPSGraphTensor?
        var firstGradVariableName: String?
        for (i, variable) in network.trainableVariables.enumerated() {
            let grad = tensorGradients[i]
            if firstGradVariableName == nil {
                firstGradVariableName = variable.operation.name
            }
            // Square + sum-of-squares in fp32: a single conv gradient is
            // ~147K elements, and bf16 accumulation drops every addend
            // that falls below half an ULP of the running total — biasing
            // the global norm low and weakening the clip it gates.
            let flat = graph.reshape(grad, shape: [-1], name: nil)
            let sq = graph.square(with: widenForReduction(flat), name: nil)
            let scalar = graph.reductionSum(with: sq, axis: 0, name: nil)
            if let accum = gradSumOfSquares {
                gradSumOfSquares = graph.addition(accum, scalar, name: nil)
            } else {
                gradSumOfSquares = scalar
            }
        }
        // Non-empty `trainableVariables` is a precondition — every
        // network built by `ChessNetwork` exposes its weights. If it
        // is somehow empty, training is meaningless; surface the
        // first-variable mismatch rather than hand back a graph with
        // no update ops.
        guard let gradSumOfSquaresTensor = gradSumOfSquares else {
            throw ChessTrainerError.gradientMissing(
                firstGradVariableName ?? "(no trainable variables)"
            )
        }
        // `shape: [-1]` on a rank-0 scalar would fail — but every
        // gradient tensor has at least one element, so `sq` is at
        // least shape `[1]` after flatten-then-square, and
        // reductionSum over axis 0 gives shape `[1]`. The global
        // accumulator has the same shape.
        // fp32, like every reported scalar: it feeds the fp32 clip math
        // (the clip scalars are fp32) and the fp32 host readback.
        let gradGlobalNorm = graph.squareRoot(
            with: gradSumOfSquaresTensor,
            name: "grad_global_norm"
        )

        // --- Policy head final-conv weight L2 norm (diagnostic) ---
        //
        // Tracks the magnitude of the specific tensor whose logit-scale
        // growth is the mechanism behind extreme policy concentration:
        // large ||W||₂ means at least one row can produce outsized
        // logits and saturate the softmax on one move. Read via
        // targetTensor alongside losses so the host never pulls the
        // full 9.8K-float weight buffer back each step.
        //
        // `graph.read(variable)` explicitly materializes the variable's
        // current value as a tensor before the reshape. Reshaping a
        // variable reference directly works in most MPSGraph paths, but
        // has been observed to cause `mps.placeholder` lowering issues
        // in some runtime configurations. The read is zero-cost at
        // runtime (variables are already resident) and keeps the
        // downstream op chain fully tensor-valued.
        let policyWeightsRead = graph.read(
            network.policyHeadFinalWeights,
            name: "policy_weights_read"
        )
        let policyWeightFlat = graph.reshape(
            policyWeightsRead,
            shape: [-1],
            name: "policy_weight_flat"
        )
        // fp32-accumulate the sum-of-squares (same bf16-tail rationale as
        // the gradient norm); the scalar stays fp32 for the host readback.
        let policyWeightSq = graph.square(
            with: widenForReduction(policyWeightFlat),
            name: "policy_weight_sq"
        )
        let policyWeightSqSum = graph.reductionSum(
            with: policyWeightSq,
            axis: 0,
            name: "policy_weight_sq_sum"
        )
        let policyHeadWeightNormTensor = graph.squareRoot(
            with: policyWeightSqSum,
            name: "policy_weight_norm"
        )

        // --- Gradient clip scale: maxNorm / max(norm, maxNorm) ---
        //
        // Equivalent to `min(1, maxNorm / norm)`. When `norm ≤ maxNorm`
        // the scale is 1 (no-op); above the threshold the scale
        // shrinks so the resulting update has L2 norm exactly
        // `maxNorm`. No epsilon needed because `max(norm, maxNorm)`
        // is always ≥ maxNorm > 0.
        // Computed in fp32 (both operands fp32): the fp32 grad norm and the
        // fp32 `gradClipMaxNorm` scalar. `clipScale` is therefore fp32 and is
        // applied to the fp32 gradient in the update loop below.
        let clipDenom = graph.maximum(
            gradGlobalNorm,
            gradClipMaxNormTensor,
            name: "grad_clip_denom"
        )
        let clipScale = graph.division(
            gradClipMaxNormTensor,
            clipDenom,
            name: "grad_clip_scale"
        )

        // --- SGD updates with decoupled weight decay, clipped gradients, Polyak momentum ---
        //
        // v_new       = μ · v_old + clipped_grad
        // weight_new  = weight − lr · v_new − lr · decayC · weight        (if shouldDecay)
        // weight_new  = weight − lr · v_new                                (otherwise)
        //
        // Decoupled weight decay (Loshchilov & Hutter 2017, the "AdamW"
        // paper). Decay is applied directly to the weight at update
        // time, NOT folded into the gradient before momentum. This
        // means the effective decay strength does NOT scale with
        // 1/(1−μ) the way the legacy PyTorch-default coupled L2 form
        // did — μ and decayC tune independently. At μ = 0 this
        // reduces bit-exact to plain SGD with weight decay (since
        // both forms collapse to the same `lr · (grad + decayC · weight)`
        // expression when the velocity term zeros out).
        //
        // Decay is applied only to variables flagged in
        // `network.trainableShouldDecay` — conv and FC weight matrices
        // — and skipped for BN gamma/beta and biases per the standard
        // PyTorch / AdamW recipe.
        //
        // Velocity variables are allocated here as MPSGraph variables on
        // the same graph as the trainable weights, with shape matching
        // each weight and zero-initial values. They are mutable state —
        // assigned every step. Persisted across save/load via
        // `exportTrainerWeights()` / `loadTrainerWeights(_:)`
        // (file format `ModelCheckpointFile` v2). On promotion the
        // velocities are zeroed via `resetVelocitiesToZero()` because
        // the trainer's weights are entirely replaced, so the
        // previously-accumulated velocity vector points against a
        // weight surface that no longer exists.
        //
        // The learning rate, weight decay, and momentum are all scalar
        // placeholders (not constants), so they can be changed between
        // steps without rebuilding the graph. Each training step feeds
        // the current values via the pre-allocated NDArrays.

        // Optimizer state is fp32 (the canonical mixed-precision path). Under
        // a reduced-precision `dtype` (bf16) the working weights the forward
        // graph multiplies stay bf16, but the optimizer keeps an fp32 *master*
        // of every persistent tensor and accumulates updates into it, so a
        // per-step step below a bf16 ULP isn't rounded away; the bf16 working
        // copy is re-derived each step as `cast(master)`. Under `.float32`
        // there is no separate master (working weights are the master) and
        // this collapses to the prior plain path.
        let useMaster = dtype != .float32
        // fp32 zero-init bytes for an fp32 variable of `count` elements.
        func fp32Zeros(_ count: Int) -> Data { Data(count: count * MemoryLayout<Float>.size) }

        // Velocity buffers — always fp32 (momentum accumulates gradients; bf16
        // here would suffer the same ULP loss as the weight update). One per
        // trainable, parallel to `network.trainableVariables`.
        var velocities: [MPSGraphTensor] = []
        velocities.reserveCapacity(network.trainableVariables.count)
        // Per-velocity load infrastructure built in lockstep with
        // velocity allocation so the index spaces align.
        var velLoadPlaceholders: [MPSGraphTensor] = []
        var velLoadAssignOps: [MPSGraphOperation] = []
        var velLoadStaging: [VariableLoadStaging] = []
        velLoadPlaceholders.reserveCapacity(network.trainableVariables.count)
        velLoadAssignOps.reserveCapacity(network.trainableVariables.count)
        velLoadStaging.reserveCapacity(network.trainableVariables.count)
        // Each persistent variable's plan kind, by position (the network
        // build checked plan and variables against each other; trainables
        // lead, running stats follow): decides each staging array's
        // residency (`VariableLoadStaging.residency(for:)`).
        let persistentKinds = network.arch.weightTensorPlan().map(\.kind)
        // A touched-rows table has no momentum, so no velocity (owner
        // decision S2): `velocities` holds one per remaining trainable, in
        // trainable order, and `velocityPosition` finds a trainable's.
        var velocityPosition: [Int: Int] = [:]
        for (i, variable) in network.trainableVariables.enumerated() where !momentumFreeTrainableIndices.contains(i) {
            velocityPosition[i] = velocities.count
            guard let shape = variable.shape else {
                throw ChessTrainerError.gradientMissing(
                    "trainable[\(i)] has no static shape; cannot allocate velocity"
                )
            }
            let elementCount = shape.reduce(1) { $0 * $1.intValue }
            let varName = variable.operation.name.isEmpty
                ? "trainable_\(i)"
                : variable.operation.name
            let velocity = graph.variable(
                with: fp32Zeros(elementCount),
                shape: shape,
                dataType: .float32,
                name: "\(varName)_velocity"
            )
            velocities.append(velocity)

            // Build the velocity-load placeholder + assign op for this
            // variable. Used by `loadTrainerWeights` and
            // `resetVelocitiesToZero` to overwrite the velocity buffer
            // out-of-band from the SGD update path.
            let loadPh = graph.placeholder(
                shape: shape,
                dataType: .float32,
                name: "\(varName)_velocity_load"
            )
            let loadAssign = graph.assign(velocity, tensor: loadPh, name: "\(varName)_velocity_load_assign")
            velLoadPlaceholders.append(loadPh)
            velLoadAssignOps.append(loadAssign)

            velLoadStaging.append(VariableLoadStaging(
                device: network.metalDevice, dataType: .float32, shape: shape,
                label: "trainer.velocityLoad.\(varName)\(shape.map(\.intValue))",
                residency: VariableLoadStaging.residency(for: persistentKinds[i])))
        }

        // fp32 master weights + master running stats (only under reduced
        // precision). Built parallel to the network's full persistent state —
        // `trainableVariables` first, then `bnRunningStatsVariables` — so the
        // index space matches `exportTrainerWeights`'s base ordering and one
        // load-infra set covers both. Indices [0, nTrainable) are SGD-updated
        // weight masters; [nTrainable, …) are EMA-updated running-stat
        // masters. `syncMastersOps` seeds each master from its current working
        // value (`master = cast(working, fp32)`); run once at construction and
        // after any wholesale weight replacement.
        let allPersistent = network.trainableVariables + network.bnRunningStatsVariables
        var masterVariables: [MPSGraphTensor] = []
        var masterLoadPlaceholders: [MPSGraphTensor] = []
        var masterLoadAssignOps: [MPSGraphOperation] = []
        var masterLoadStaging: [VariableLoadStaging] = []
        var syncMastersOps: [MPSGraphOperation] = []
        if useMaster {
            masterVariables.reserveCapacity(allPersistent.count)
            for (i, working) in allPersistent.enumerated() {
                guard let shape = working.shape else {
                    throw ChessTrainerError.gradientMissing(
                        "persistent[\(i)] has no static shape; cannot allocate fp32 master"
                    )
                }
                let elementCount = shape.reduce(1) { $0 * $1.intValue }
                let baseName = working.operation.name.isEmpty ? "persistent_\(i)" : working.operation.name
                let master = graph.variable(
                    with: fp32Zeros(elementCount),
                    shape: shape,
                    dataType: .float32,
                    name: "\(baseName)_master"
                )
                masterVariables.append(master)
                // master <- cast(working, fp32): seeds the master from the
                // working copy at init / after a weight replacement.
                let synced = graph.cast(working, to: .float32, name: nil)
                syncMastersOps.append(graph.assign(master, tensor: synced, name: "\(baseName)_master_sync"))
                // fp32 load infra for restoring a persisted master.
                let loadPh = graph.placeholder(shape: shape, dataType: .float32, name: "\(baseName)_master_load")
                masterLoadPlaceholders.append(loadPh)
                masterLoadAssignOps.append(graph.assign(master, tensor: loadPh, name: "\(baseName)_master_load_assign"))
                masterLoadStaging.append(VariableLoadStaging(
                    device: network.metalDevice, dataType: .float32, shape: shape,
                    label: "trainer.masterLoad.\(baseName)\(shape.map(\.intValue))",
                    residency: VariableLoadStaging.residency(for: persistentKinds[i])))
            }
        }

        var ops: [MPSGraphOperation] = []
        // Two assigns per variable now (velocity + weight) plus the BN
        // running-stats appended below.
        ops.reserveCapacity(network.trainableVariables.count * 2)
        precondition(
            network.trainableShouldDecay.count == network.trainableVariables.count,
            "ChessNetwork.trainableShouldDecay must align 1:1 with trainableVariables"
        )
        // Diagnostic: global L2 norm of the post-step velocity buffer
        // ‖v_new‖. Built up as the sum of per-velocity squared sums
        // alongside the SGD update, so MPSGraph fuses it into the same
        // training pass without a second graph.run. Reported on the
        // [STATS] line so the user can see velocity magnitude growth
        // directly when raising μ.
        var velSumOfSquares: MPSGraphTensor?
        // Per-layer dynamics (`TrainingDynamics.swift`): per tensor, in
        // `TrainingDynamicsSums` order, Σg² (raw, pre-clip), Σg·v_old,
        // Σv_old², Σv_new², Σ(Δw)², Σw². Built after this loop inside one
        // conditional (`buildTrainingDynamics`), from the tensors recorded
        // here, so a step that does not ask for them skips their passes.
        var dynamicsInputs: [TrainingDynamicsGraph.TensorInputs] = []
        dynamicsInputs.reserveCapacity(network.trainableVariables.count)
        // The one definition of a tensor's step coefficients: its learning
        // rate and its decoupled decay coefficient (nil: no decay term).
        // An Engram table steps at `lr · multiplier` with the tables' own fed
        // decay coefficient (`weightDecayC` when `engram_table_weight_decay`
        // is on, exactly 0 when off, which leaves `momentumStep + 0` =
        // `momentumStep`); the multiplier scales decay too, as a
        // per-parameter-group LR does in decoupled SGD/AdamW.
        func stepCoefficients(index i: Int) -> (learningRate: MPSGraphTensor, decay: MPSGraphTensor?) {
            if engramTableFlags[i] {
                guard let tableLR = engramTableLearningRate, let tableDecay = engramTableWeightDecayTensor else {
                    preconditionFailure("Engram table update inputs are built whenever a table trainable exists")
                }
                return (tableLR, tableDecay)
            }
            // An Engram value / key projection steps at `lr` with its own fed
            // decay coefficient: `weightDecayC` when its decay setting is on
            // (the same value the shared coefficient carries, so the step is
            // bit for bit what it was before the setting existed), exactly 0
            // when off.
            if let role = engramProjectionRoles[i] {
                precondition(network.trainableShouldDecay[i],
                             "Engram projections are in the decayed group (ChessNetwork.engramBranch)")
                let projectionDecay: MPSGraphTensor?
                switch role {
                case .value: projectionDecay = engramValueProjectionWeightDecayTensor
                case .key: projectionDecay = engramKeyProjectionWeightDecayTensor
                }
                guard let projectionDecay else {
                    preconditionFailure("an Engram projection's decay input is built whenever the projection exists")
                }
                return (lrTensor, projectionDecay)
            }
            return (lrTensor, network.trainableShouldDecay[i] ? weightDecayTensor : nil)
        }
        for (i, variable) in network.trainableVariables.enumerated() {
            let grad = tensorGradients[i]
            if let table = touchedTableByTrainable[i] {
                // Touched rows (plan S2, S5): per unique row, the dense update
                // at μ = 0 in the same fp32 op order — lr·(clip·g), plus
                // lr·(w·d) — on the rows the batch looked up, scattered into
                // the update target; every other row is not written. Padded
                // slots repeat the last real row and take its gradient
                // (`sources`), so their writes carry the same bits.
                let slotGradient = graph.gather(withUpdatesTensor: grad, indicesTensor: table.sources,
                                                axis: 0, batchDimensions: 0, name: nil)
                let gradF = slotGradient.dataType == .float32
                    ? slotGradient : graph.cast(slotGradient, to: .float32, name: nil)
                let optWeight = useMaster ? masterVariables[i] : variable
                let clippedGrad = graph.multiplication(gradF, clipScale, name: nil)
                let oldRows = graph.gather(withUpdatesTensor: optWeight, indicesTensor: table.uniqueRows,
                                           axis: 0, batchDimensions: 0, name: nil)
                let coefficients = stepCoefficients(index: i)
                let momentumStep = graph.multiplication(coefficients.learningRate, clippedGrad, name: nil)
                let totalStep: MPSGraphTensor
                if let decay = coefficients.decay {
                    let decayScaled = graph.multiplication(oldRows, decay, name: nil)
                    let decayStep = graph.multiplication(coefficients.learningRate, decayScaled, name: nil)
                    totalStep = graph.addition(momentumStep, decayStep, name: nil)
                } else {
                    totalStep = momentumStep
                }
                let newRows = graph.subtraction(oldRows, totalStep, name: nil)
                ops.append(graph.assign(optWeight, tensor: graph.scatterWithData(
                    optWeight, updates: newRows, indices: table.uniqueRows, axis: 0, mode: .set, name: nil), name: nil))
                dynamicsInputs.append(.touchedRows(TrainingDynamicsGraph.TouchedRowsInputs(
                    uniqueRowGradient: grad, update: totalStep, oldRows: oldRows, newRows: newRows,
                    realSlotMask: table.realSlotMask, optWeightAfterStep: optWeight)))
                if useMaster && !splitTrainableWorkingSync {
                    // The fused working sync, for the updated rows only.
                    ops.append(graph.assign(variable, tensor: graph.scatterWithData(
                        variable, updates: graph.cast(newRows, to: variable.dataType, name: nil),
                        indices: table.uniqueRows, axis: 0, mode: .set, name: nil), name: nil))
                }
                continue
            }
            if momentumFreeTrainableIndices.contains(i) {
                // A dense table without momentum: every row steps by
                // lr·(clip·g) (+ lr·(w·d)), the dense update at μ = 0 in the
                // same fp32 op order (`v_new = μ·v_old + g` is then `g`); a row
                // the batch did not look up has g = 0.
                let gradF = grad.dataType == .float32 ? grad : graph.cast(grad, to: .float32, name: nil)
                let optWeight = useMaster ? masterVariables[i] : variable
                let clippedGrad = graph.multiplication(gradF, clipScale, name: nil)
                let coefficients = stepCoefficients(index: i)
                let momentumStep = graph.multiplication(coefficients.learningRate, clippedGrad, name: nil)
                let totalStep: MPSGraphTensor
                if let decay = coefficients.decay {
                    let decayScaled = graph.multiplication(optWeight, decay, name: nil)
                    let decayStep = graph.multiplication(coefficients.learningRate, decayScaled, name: nil)
                    totalStep = graph.addition(momentumStep, decayStep, name: nil)
                } else {
                    totalStep = momentumStep
                }
                let updated = graph.subtraction(optWeight, totalStep, name: nil)
                ops.append(graph.assign(optWeight, tensor: updated, name: nil))
                dynamicsInputs.append(.withoutMomentum(TrainingDynamicsGraph.WithoutMomentumInputs(
                    gradient: grad, update: totalStep, optWeightAfterStep: optWeight)))
                if useMaster && !splitTrainableWorkingSync {
                    ops.append(graph.assign(variable, tensor: graph.cast(updated, to: variable.dataType, name: nil), name: nil))
                }
                continue
            }
            guard let position = velocityPosition[i] else {
                preconditionFailure("every trainable trained with momentum has a velocity")
            }
            let velocity = velocities[position]
            // All optimizer math runs in fp32. Under bf16 the gradient is
            // bf16; cast it up. `clipScale` / `lrTensor` / `momentumTensor` /
            // `weightDecayTensor` are fp32 already (see above).
            // Keyed on the gradient's own dtype: identical to `useMaster` for
            // every compute-dtype variable, and no cast for an Engram table
            // stored fp32 inside a narrower model.
            let gradF = grad.dataType == .float32 ? grad : graph.cast(grad, to: .float32, name: nil)
            // Update target: the fp32 master under bf16, else the (fp32)
            // weight variable itself. The step (lr · v_new + decoupled decay)
            // is computed in fp32 and accumulated into it; under bf16 the
            // working weight is then re-synced as cast(master).
            let optWeight = useMaster ? masterVariables[i] : variable
            // Apply the global L2 clip scale to this gradient.
            let clippedGrad = graph.multiplication(gradF, clipScale, name: nil)
            // Polyak momentum: v_new = μ · v_old + clippedGrad.
            // Weight decay does NOT enter the velocity (decoupled form).
            let scaledOldVelocity = graph.multiplication(velocity, momentumTensor, name: nil)
            let newVelocity = graph.addition(scaledOldVelocity, clippedGrad, name: nil)
            let coefficients = stepCoefficients(index: i)
            let momentumStep = graph.multiplication(coefficients.learningRate, newVelocity, name: nil)
            let totalStep: MPSGraphTensor
            if let decay = coefficients.decay {
                let decayScaled = graph.multiplication(optWeight, decay, name: nil)
                let decayStep = graph.multiplication(coefficients.learningRate, decayScaled, name: nil)
                totalStep = graph.addition(momentumStep, decayStep, name: nil)
            } else {
                totalStep = momentumStep
            }
            let velocityAssign = graph.assign(velocity, tensor: newVelocity, name: nil)
            ops.append(velocityAssign)
            // Accumulate ‖v_new‖² for the global velocity-norm diagnostic.
            // Uses the symbolic newVelocity (matching the reasoning at the
            // weight-update site below: assigning a variable does not
            // invalidate value-typed references to the assigned tensor).
            // newVelocity is already fp32 (velocity is fp32), so no widen.
            let velFlat = graph.reshape(newVelocity, shape: [-1], name: nil)
            let velSq = graph.square(with: velFlat, name: nil)
            let velScalar = graph.reductionSum(with: velSq, axis: 0, name: nil)
            if let accum = velSumOfSquares {
                velSumOfSquares = graph.addition(accum, velScalar, name: nil)
            } else {
                velSumOfSquares = velScalar
            }
            let updated = graph.subtraction(optWeight, totalStep, name: nil)
            ops.append(graph.assign(optWeight, tensor: updated, name: nil))
            // The dynamics conditional reads the update's own operands, as
            // the step computed them before its assigns: the gradient, μ·v_old
            // (`scaledOldVelocity`), the update `totalStep`, and the new
            // weight (the variable, which inside the region already holds
            // it), plus this tensor's ‖v_new‖² scalar. Never the momentum or
            // weight variable for an old value: read inside an MPSGraph `if`
            // region a variable holds this step's assigned value (see
            // `buildTrainingDynamics`).
            dynamicsInputs.append(.momentum(TrainingDynamicsGraph.MomentumInputs(
                gradient: grad, scaledOldVelocity: scaledOldVelocity, update: totalStep,
                optWeightAfterStep: optWeight, newVelocitySquaredSum: velScalar)))
            if useMaster && !splitTrainableWorkingSync {
                // Re-derive the bf16 working weight the forward graph reads.
                // Skipped under the split experiment: the working sync runs as a
                // separate pass (`workingSyncOps`) after the master update, so
                // this fused dual-write executable isn't built.
                // In the variable's own dtype: the compute dtype, or an Engram
                // table's storage dtype (fp32 inside a narrower model).
                ops.append(graph.assign(variable, tensor: graph.cast(updated, to: variable.dataType, name: nil), name: nil))
            }
        }

        // BN running-stat EMA. Under bf16 the trainer owns it in fp32 — an
        // fp32 master running stat per BN mean/var, EMA-accumulated from the
        // freshly-computed batch stats (`network.bnBatchMean/VarTensors`,
        // available in training mode), then re-synced to the bf16 working
        // running-stat variable the inference-mode normalize / champions read.
        // The network's own bf16 EMA assigns are skipped in this mode. Under
        // `.float32` we use the network's EMA assigns directly (already fp32).
        if useMaster {
            let nTrainable = network.trainableVariables.count
            let layerCount = network.bnBatchMeanTensors.count
            precondition(
                network.bnRunningStatsVariables.count == layerCount * 2,
                "bnRunningStatsVariables must be mean,var-interleaved (2 per BN layer)"
            )
            // EMA: running = 0.99 · running + 0.01 · batch (matches
            // ChessNetwork.batchNorm), accumulated in fp32.
            let emaMomentum = graph.constant(0.99, dataType: .float32)
            let emaComplement = graph.constant(0.01, dataType: .float32)
            for layer in 0..<layerCount {
                let batchStat = [network.bnBatchMeanTensors[layer], network.bnBatchVarTensors[layer]]
                for half in 0..<2 {
                    let runIdx = layer * 2 + half
                    let workingStat = network.bnRunningStatsVariables[runIdx]
                    let statMaster = masterVariables[nTrainable + runIdx]
                    // The policy pre-block's batch stats are already fp32 (its
                    // normalize runs in the fp32 head tail).
                    let batchF = batchStat[half].dataType == .float32 ? batchStat[half] : graph.cast(batchStat[half], to: .float32, name: nil)
                    let scaledOld = graph.multiplication(statMaster, emaMomentum, name: nil)
                    let scaledNew = graph.multiplication(batchF, emaComplement, name: nil)
                    let updatedStat = graph.addition(scaledOld, scaledNew, name: nil)
                    ops.append(graph.assign(statMaster, tensor: updatedStat, name: nil))
                    if !splitTrainableWorkingSync {
                        // Fused bf16 working-stat sync. Skipped under the split:
                        // the bn working stat is re-derived from its master in the
                        // separate `workingSyncOps` pass (see `buildWorkingSyncOps`),
                        // same as the trainable weights — its fused dual-write is the
                        // same macOS-27 stomp pattern.
                        ops.append(graph.assign(workingStat, tensor: graph.cast(updatedStat, to: dtype, name: nil), name: nil))
                    }
                }
            }
        } else {
            ops.append(contentsOf: network.bnRunningStatsAssignOps)
        }

        // Finalize the velocity-norm scalar. Same precondition as
        // gradGlobalNorm: trainableVariables is non-empty so the
        // accumulator is always populated.
        guard let velSumOfSquaresTensor = velSumOfSquares else {
            throw ChessTrainerError.gradientMissing(
                "(no trainable variables for velocity-norm)"
            )
        }
        let velocityGlobalNormTensor = graph.squareRoot(
            with: velSumOfSquaresTensor,
            name: "velocity_global_norm"
        )
        let parameterDynamics = try Self.buildTrainingDynamics(
            graph: graph, device: network.metalDevice, inputs: dynamicsInputs)
        let engramBranchStatisticsTensor = Self.buildEngramBranchStatistics(network.engramBranchTensors, graph: graph)

        return (
            movePlayed, z, policyCredit, policyUniformWeight, vBaseline, legalMask,
            lrTensor, entropyCoeffTensor, weightDecayTensor, gradClipMaxNormTensor, policyLossWeightTensor,
            valueLossWeightTensor,
            illegalMassWeightTensor,
            labelSmoothingEpsilonTensor,
            policyLabelSmoothingPerMoveSelectorTensor,
            policyLabelSmoothingPerMoveTensor,
            policyLabelSmoothingPerMoveCapTensor,
            valueLabelSmoothingEpsilonTensor,
            momentumTensor,
            negativeAdvantagePolicyLossSelectorTensor,
            velocities,
            touchedRowTables,
            momentumFreeTrainableIndices,
            velLoadPlaceholders, velLoadAssignOps, velLoadStaging,
            masterVariables, masterLoadPlaceholders, masterLoadAssignOps, masterLoadStaging, syncMastersOps,
            totalLossTensor, policyLoss, valueLoss,
            policyEntropy, softmaxLegal, illegalMassPenalty, policyNonNegCount, policyNonNegIllegalCount, gradGlobalNorm,
            tensorGradients, valueMean, valueAbsMean,
            valueProbWin, valueProbDraw, valueProbLoss,
            policyHeadWeightNormTensor,
            policyLogitAbsMax, playedMoveProbTensor,
            playedMoveProbPosAdvTensor, playedMoveProbNegAdvTensor,
            advantageMeanTensor, advantageStdTensor, advantageMinTensor, advantageMaxTensor,
            advantageFracPosTensor, advantageFracSmallTensor,
            advantage,
            advantageMS,
            policyLossWin, policyLossLoss,
            velocityGlobalNormTensor,
            parameterDynamics,
            policyLogitMeanTensor, valueLogitMeanTensor,
            policyWeightUpMeanTensor, policyWeightDownMeanTensor,
            engramTableLRMultiplierTensor, engramTableWeightDecayTensor,
            engramValueProjectionWeightDecayTensor, engramKeyProjectionWeightDecayTensor,
            engramBranchStatisticsTensor,
            ops
        )
    }

    // MARK: - Loss gradients (numerics audit only)

    /// One batch's training-loss gradients, read back without applying them.
    struct LossGradientReadback: Sendable {
        /// Per trainable, in `network.trainableVariables` order, widened to
        /// fp32 from the graph's own gradient dtype.
        let gradients: [[Float]]
        /// The dtype each gradient was computed in.
        let gradientFormats: [NumericFormat]
        let totalLoss: Float
        let policyLoss: Float
        let valueLoss: Float
    }

    /// The training loss's gradient for every trainable on one batch, as a
    /// training step computes it — the training graph's own gradient tensors,
    /// fed by `buildFeeds`, the step's value baseline
    /// (`computeValueBaselineGPU`), its draw penalty and the caller's legal
    /// masks — read back without running the update: no weight, velocity,
    /// master or BatchNorm running-statistic assign runs, dropout is bound to
    /// its zero rate and its RNG state is never advanced, and the step clock,
    /// gradient-norm history and telemetry are untouched.
    ///
    /// For the numerics audit's backward-pass check only
    /// (`NumericsAudit+Gradients.swift`), on a trainer the audit builds for
    /// itself. A training step never calls it; the gradient tensors it reads
    /// are the ones the update already builds (`trainableGradientTensors`), so
    /// it adds nothing to the training graph.
    ///
    /// `boards`: `moves.count` positions' planes; `moves`: each position's
    /// played move (policy index); `zs`: the game result from the side to
    /// move (+1 / 0 / −1, before the draw penalty); `legalMasks`:
    /// `moves.count × policySize`, 1 at each legal move.
    func lossGradients(boards: [Float], moves: [Int32], zs: [Float], legalMasks: [Float]) async throws -> LossGradientReadback {
        let batchSize = moves.count
        // A `touched_rows` table's gradient is its compact row form, not the
        // table's; the audit compares whole-tensor gradients.
        guard touchedRowTables.isEmpty else {
            throw ChessTrainerError.lossGradientBatchMalformed(
                "the trainer updates Engram tables by touched rows; build it with dense table updates")
        }
        let floatsPerBoard = arch.inputPlanes * ChessNetwork.boardSize * ChessNetwork.boardSize
        guard batchSize > 0, boards.count == batchSize * floatsPerBoard, zs.count == batchSize,
              legalMasks.count == batchSize * ChessNetwork.policySize else {
            throw ChessTrainerError.lossGradientBatchMalformed(
                "\(batchSize) moves, \(boards.count) plane values (\(floatsPerBoard) per position), \(zs.count) outcomes, "
                + "\(legalMasks.count) legal-mask values")
        }
        // The batch's Engram indices, computed once and fed to both the
        // baseline and the gradient pass, as a training step does.
        let engramIndices: [Int32]? = try await enqueue { [self] in
            try network.requireLoadedWeights("lossGradients")
            return try network.engramIndexInput.map { input in
                var indices = [Int32](repeating: 0, count: try input.indexer.outputCount(positions: batchSize))
                try boards.withUnsafeBufferPointer { planes in
                    try indices.withUnsafeMutableBufferPointer { out in
                        try input.indexer.computeIndices(positions: batchSize, planes: planes, into: out)
                    }
                }
                return indices
            }
        }
        nonisolated(unsafe) var baselineResult: MPSGraphTensorData? = nil
        try await network.computeValueBaselineGPU(batchBoards: boards, count: batchSize, engramIndices: engramIndices) { td in
            baselineResult = td
        }
        guard let baselineResult else {
            throw ChessTrainerError.lossGradientBatchMalformed("the value-baseline forward yielded no result")
        }
        let baseline = VBaselineHandoff(tensorData: baselineResult)
        return try await enqueue { [self, baseline] in
            try network.convolutionWeightGradientSplit.requireCorrectWeightGradients(batchSize: batchSize)
            var outcomes = zs
            var feeds: [MPSGraphTensor: MPSGraphTensorData] = try outcomes.withUnsafeMutableBufferPointer { outcomeBuffer in
                guard let outcomePointer = outcomeBuffer.baseAddress else {
                    throw ChessTrainerError.lossGradientBatchMalformed("no outcomes")
                }
                Self.applyDrawPenalty(drawPenalty, to: outcomePointer, count: batchSize)
                return try boards.withUnsafeBufferPointer { boardBuffer in
                    try moves.withUnsafeBufferPointer { moveBuffer in
                        try legalMasks.withUnsafeBufferPointer { maskBuffer in
                            guard let boardPointer = boardBuffer.baseAddress, let movePointer = moveBuffer.baseAddress,
                                  let maskPointer = maskBuffer.baseAddress else {
                                throw ChessTrainerError.lossGradientBatchMalformed("an empty batch buffer")
                            }
                            return try Self.withOptionalBuffer(engramIndices) { indexPointer in
                                try buildFeeds(BatchFeedsInput(
                                    batchSize: batchSize, boards: boardPointer, moves: movePointer,
                                    zs: UnsafePointer(outcomePointer), policyCredits: UnsafePointer(outcomePointer),
                                    vBaselines: nil, legalMasks: maskPointer,
                                    engramIndices: indexPointer, gradientCapFeed: gradClipMaxNorm))
                            }
                        }
                    }
                }
            }
            feeds[vBaselinePlaceholder] = baseline.tensorData
            // The zero rate: this pass never drops a channel, so it draws
            // nothing from the dropout stream and leaves its state alone.
            if let ratePlaceholder = network.dropoutRateFeedPlaceholder, let zeroRate = network.dropoutRateZeroTensorData {
                feeds[ratePlaceholder] = zeroRate
            }
            let lossTensors = [totalLoss, policyLossTensor, valueLossTensor]
            return try autoreleasepool {
                // On the large-stack thread: compiling the gradient ops
                // traverses the whole training DAG, like the step's compile.
                let graph = network.graph, queue = network.commandQueue
                let targets = trainableGradientTensors + lossTensors, runFeeds = feeds
                let results = try withLargeBuildStack {
                    try GPUSubmission.runGraph(
                        graph, on: queue, feeds: runFeeds, targetTensors: targets, targetOperations: nil,
                        stage: .lossGradient, work: .positions(batchSize))
                }
                // The baseline this pass read was committed without a wait;
                // a failed baseline fails the pass, as it fails a step.
                try network.verifyPendingValueBaseline()
                func values(_ tensor: MPSGraphTensor, _ what: String) throws -> (values: [Float], format: NumericFormat) {
                    guard let data = results[tensor] else { throw ChessTrainerError.gradientMissing(what) }
                    let count = data.shape.reduce(1) { $0 * $1.intValue }
                    let format: NumericFormat
                    switch data.dataType {
                    case .float32: format = .fp32
                    case .bFloat16: format = .bf16
                    case .float16: format = .fp16
                    default: throw ChessTrainerError.lossGradientBatchMalformed("\(what) has data type \(data.dataType)")
                    }
                    return (ChessNetwork.readFloats(from: data, count: count, dataType: data.dataType), format)
                }
                var gradients: [[Float]] = []
                var formats: [NumericFormat] = []
                gradients.reserveCapacity(trainableGradientTensors.count)
                for (index, tensor) in trainableGradientTensors.enumerated() {
                    let variable = network.trainableVariables[index].operation.name
                    let read = try values(tensor, "∂L/∂\(variable)")
                    gradients.append(read.values)
                    formats.append(read.format)
                }
                func scalar(_ tensor: MPSGraphTensor, _ what: String) throws -> Float {
                    guard let first = try values(tensor, what).values.first else {
                        throw ChessTrainerError.lossGradientBatchMalformed("\(what) is empty")
                    }
                    return first
                }
                return LossGradientReadback(
                    gradients: gradients, gradientFormats: formats,
                    totalLoss: try scalar(totalLoss, "total loss"),
                    policyLoss: try scalar(policyLossTensor, "policy loss"),
                    valueLoss: try scalar(valueLossTensor, "value loss"))
            }
        }
    }

    // MARK: - Training Step

    /// Run a single training step on a batch of randomly synthesized data.
    /// Returns timing breakdown and the loss scalar. Repeated calls update
    /// this trainer's internal network weights via SGD — that's how we
    /// verified the training pipeline is mechanically correct (random data
    /// + random labels + monotonically decreasing loss). The trainer's
    /// internal network is **not** the inference network, so these updates
    /// don't affect Play Game or Forward Pass.
    ///
    /// Runs with the full diagnostic readback and the `[DYNAMICS]` sums
    /// (`includeDiagnostics: true, includeDynamics: true`: a step-line step),
    /// so its measured step matches historical sweeps, which computed the
    /// sums on every step.
    func trainStep(batchSize: Int) async throws -> TrainStepTiming {
        try await trainStep(batchSize: batchSize, includeDiagnostics: true, includeDynamics: true)
    }

    /// `trainStep(batchSize:)` with the diagnostic readback and the
    /// `[DYNAMICS]` sums chosen by the caller instead of always done.
    ///
    /// Exists for `--train-variant-benchmark`, which times each step type: the
    /// real-data step picks diagnostics from the step-line schedule
    /// (`isDiagnosticsStep`) and the dynamics sums from the step-line steps
    /// (`isDynamicsSampleStep` and line writers' requests), which a benchmark
    /// cannot pin to one value, and this random-data step otherwise always
    /// does both. Whether the step runs the KL probe needs no parameter: it
    /// follows `klProbeInterval` exactly as in training (1 = every step, 0 =
    /// never). Everything else is the production step (`runPreparedStep`).
    func trainStep(batchSize: Int, includeDiagnostics: Bool, includeDynamics: Bool) async throws -> TrainStepTiming {
        let dispatchedAt = CFAbsoluteTimeGetCurrent()
        return try await enqueue {
            let queueWaitMs = (CFAbsoluteTimeGetCurrent() - dispatchedAt) * 1000
            return try self.internalTrainStep(
                batchSize: batchSize,
                includeDiagnostics: includeDiagnostics,
                includeDynamics: includeDynamics,
                queueWaitMs: queueWaitMs
            )
        }
    }

    /// What compiling the training executable cost, measured around the
    /// compile alone (`compileSyntheticTrainingExecutable`).
    struct TrainingExecutableCompilation: Sendable {
        /// The executable was already in the cache; nothing compiled, so the
        /// time and allocation figures describe a cache hit.
        let alreadyCompiled: Bool
        /// Wall time of the compile, including the KL probe subgraph's lazy
        /// build (its stash is compiled into the executable).
        let compileMs: Double
        /// `MTLDevice.currentAllocatedSize` just before the compile, after the
        /// batch's synthetic feeds were staged.
        let gpuAllocatedBytesBeforeCompile: UInt64
        /// `MTLDevice.currentAllocatedSize` just after the compile.
        let gpuAllocatedBytesAfterCompile: UInt64
    }

    /// Compile (and cache) the training executable the random-data step
    /// `trainStep(batchSize:includeDiagnostics:)` would compile on its first
    /// run at `batchSize` — without running a step.
    ///
    /// Exists for `--train-variant-benchmark`, which reports device memory
    /// before compile, after compile and after the first run separately; a
    /// step compiles and runs in one call, so the compile needs its own entry.
    /// It goes through the production pieces — the synthetic feed staging,
    /// `trainingStepFeeds`, `trainingStepTargets` and `trainingExecutable` —
    /// so the cached executable is exactly the one the step then finds; a
    /// separately assembled feed or target list could cache a mismatched
    /// executable the real step would then run. Changes no weights, optimizer
    /// or RNG state the training math reads (the staged synthetic inputs are
    /// overwritten by every step).
    func compileSyntheticTrainingExecutable(batchSize: Int) async throws -> TrainingExecutableCompilation {
        try await enqueue {
            try self.network.requireLoadedWeights("compileSyntheticTrainingExecutable")
            try self.network.convolutionWeightGradientSplit.requireCorrectWeightGradients(batchSize: batchSize)
            // The dynamics switch's value does not change the compiled
            // executable (it is fed per step), so either value compiles the
            // executable every step type then finds.
            let feeds = self.trainingStepFeeds(binding: try self.stageSyntheticFeeds(
                batchSize: batchSize, gradientCapFeed: self.gradClipMaxNorm), sampleDynamics: false)
            let targets = self.trainingStepTargets()
            let alreadyCompiled = self.trainingExecutables[batchSize] != nil
            let compileStart = CFAbsoluteTimeGetCurrent()
            let (_, allocation) = try GPUAllocationChange.measure(on: self.network.metalDevice) {
                try self.trainingExecutable(batchSize: batchSize, targets: targets, feeds: feeds)
            }
            let compileMs = (CFAbsoluteTimeGetCurrent() - compileStart) * 1000
            return TrainingExecutableCompilation(
                alreadyCompiled: alreadyCompiled,
                compileMs: compileMs,
                gpuAllocatedBytesBeforeCompile: allocation.bytesBefore,
                gpuAllocatedBytesAfterCompile: allocation.bytesAfter
            )
        }
    }

    /// Asks the next real-data training step to compute the `[DYNAMICS]`
    /// sums (and with them the Engram tables' gradient share), for a step
    /// line the caller is about to write. Idempotent until a step takes it;
    /// the random-data step (`trainStep(batchSize:…)`) neither takes nor
    /// needs it.
    func requestDynamicsSample() {
        dynamicsSampleRequested.value = true
    }

    /// Whether the step becoming `trainerStep` samples the dynamics, taking
    /// any pending request. On `executionQueue`, in the step's own turn.
    private func takeDynamicsSampleDecision(trainerStep: Int) -> Bool {
        let requested = dynamicsSampleRequested.mutate { pending -> Bool in
            let was = pending
            pending = false
            return was
        }
        return requested || Self.isDynamicsSampleStep(trainerStep: trainerStep)
    }

    /// Observed / seeded completed-step count. Getter and setter
    /// both go through the underlying `SyncBox` (os_unfair_lock):
    /// the read returns whatever the most recent training-step
    /// increment published; the setter is the session-resume path,
    /// where assigning a non-negative value overwrites the counter
    /// so warmup scaling resumes mid-session. Reading does NOT
    /// touch `executionQueue`, so a UI poll never blocks on an
    /// in-flight SGD step.
    var completedTrainSteps: Int {
        get { _completedTrainSteps.value }
        set {
            _completedTrainSteps.value = max(0, newValue)
            // A restored clock comes with restored weights: the batch-hash
            // chain of the replaced trajectory must not continue.
            batchHashes.reset()
            // Nor may the step lines report its steps above the clock.
            advantagePowerLog.rewind(toTrainerStep: max(0, newValue))
        }
    }

    /// The training network's weights with the number of SGD steps they
    /// include. Runs on the trainer's queue, where each step's weight writes
    /// and its count increment are one block, so the pair can't straddle a
    /// step. The export itself runs on the network's queue; the trainer's
    /// queue holds no weight lock while it waits. This pairs weights with
    /// SGD steps only: a replacement from outside SGD (promotion, reset,
    /// load) is detected through `weightIdentityState`.
    func exportWeightsWithCompletedSteps() async throws -> (weights: [[Float]], completedSteps: Int) {
        try await enqueue { [self] in
            (try network.exportWeightsBlocking(), _completedTrainSteps.value)
        }
    }

    // MARK: - Analysis export

    /// Everything the analyzers read from the trainer, taken in one turn of
    /// `executionQueue` (`exportAnalysisState()`).
    struct AnalysisState: Sendable {
        /// Graph variable names in export order: the trainables, then the BN
        /// running statistics.
        let names: [String]
        /// How many leading entries of `names` are trainables.
        let trainableCount: Int
        /// Carries the policy tail precision the weights were built under.
        let architecture: NetworkArchitecture
        /// Working weights in the compute dtype, parallel to `names`.
        let weights: [[Float]]
        /// SGD steps the weights include.
        let completedSteps: Int
        /// fp32 masters parallel to `names`; nil when the trainer computes in
        /// fp32 and keeps none.
        let masters: [[Float]]?
        /// Optimizer velocity, one tensor per trainable `velocityLayout`
        /// keeps a velocity for, in trainable order.
        let velocity: [[Float]]
        /// Which trainables `velocity` covers: a trainer whose Engram tables
        /// train without momentum keeps none for them (`TrainerVelocityLayout`).
        let velocityLayout: TrainerVelocityLayout
    }

    /// The working weights, the step count, the fp32 masters and the optimizer
    /// velocity, read in ONE turn of `executionQueue` — the queue every SGD
    /// step runs on and completes its GPU work in, with its step-count
    /// increment — so all of them describe the same step.
    ///
    /// Why one turn: the analyzers used to read the masters and the velocity
    /// in later turns than the weights, so SGD steps landed between the reads
    /// and a numerics audit compared one step's working weights with a later
    /// step's masters and velocity. Why no pause: nothing read here is written
    /// off this queue except by a weight replacement (reset, load, promotion
    /// rewind), which the caller detects through `weightIdentityState`; the
    /// working-weight export runs on the network's queue under
    /// `weightAccessLock`, as in `exportWeightsWithCompletedSteps`, and no
    /// holder of that lock waits on this queue. The variable names and the
    /// architecture (with its tail precision) are read in the same turn because
    /// `internalResetNetwork` replaces `network` on this queue.
    ///
    /// Costs two extra GPU readbacks (masters, velocity — each the size of the
    /// weights), which delay the next SGD step by that much.
    func exportAnalysisState() async throws -> AnalysisState {
        try await enqueue { [self] in
            let network = self.network
            let weights = try network.exportWeightsBlocking()
            let completedSteps = _completedTrainSteps.value
            let masters = try internalReadMasterValues()
            let velocity = try internalReadVelocityValues()
            let trainableCount = network.trainableVariables.count
            let names = (network.trainableVariables + network.bnRunningStatsVariables).map { $0.operation.name }
            guard weights.count == names.count else {
                throw ChessTrainerError.trainerWeightCountMismatch(
                    expected: "\(names.count) network tensors (trainables + BN running statistics)", got: weights.count)
            }
            guard masters.isEmpty || masters.count == names.count else {
                throw ChessTrainerError.trainerWeightCountMismatch(
                    expected: "\(names.count) fp32 masters (one per network tensor)", got: masters.count)
            }
            // The layout is read in this turn: the table optimizer changes
            // only on this queue (`resetNetwork`, `rebuild`), together with
            // `velocityVariables`.
            let layout = velocityLayout
            let expectedVelocityCount = layout.velocityTrainableIndices(network.arch).count
            guard velocity.count == expectedVelocityCount else {
                throw ChessTrainerError.trainerWeightCountMismatch(
                    expected: "\(expectedVelocityCount) velocity tensors (layout \(layout.logToken))", got: velocity.count)
            }
            return AnalysisState(
                names: names, trainableCount: trainableCount, architecture: network.arch,
                weights: weights,
                completedSteps: completedSteps, masters: masters.isEmpty ? nil : masters,
                velocity: velocity, velocityLayout: layout)
        }
    }

    /// Off-main async getter for `completedTrainSteps`. The lock read
    /// runs on a global executor so the awaiter (typically the main
    /// actor) is never synchronously blocked.
    func asyncCompletedTrainSteps() async -> Int {
        let start = Date()
        return await withCheckedContinuation { (cont: CheckedContinuation<Int, Never>) in
            let inContinuation = Date()
            DispatchQueue.global(qos: .userInitiated).async {
                let dispatched = Date()
                let result = self._completedTrainSteps.value
                let now = Date()
                let total = now.timeIntervalSince(start)
                if total > 0.05 {
                    let pre = inContinuation.timeIntervalSince(start)
                    let queue = dispatched.timeIntervalSince(inContinuation)
                    let work = now.timeIntervalSince(dispatched)
                    print(String(format: "[DISPATCH-LATENCY] asyncCompletedTrainSteps: total=%.2fms (pre=%.2fms queue=%.2fms work=%.2fms)", total*1000, pre*1000, queue*1000, work*1000))
                }
                cont.resume(returning: result)
            }
        }
    }

    /// Off-main async variant of `effectiveLearningRate(forBatchSize:completedSteps:)`.
    /// The (potential) lock read runs on a global executor so the
    /// awaiter is never synchronously blocked.
    func asyncEffectiveLearningRate(forBatchSize batchSize: Int, completedSteps: Int? = nil) async -> Float {
        let start = Date()
        return await withCheckedContinuation { (cont: CheckedContinuation<Float, Never>) in
            let inContinuation = Date()
            DispatchQueue.global(qos: .userInitiated).async {
                let dispatched = Date()
                let result = self.effectiveLearningRate(
                    forBatchSize: batchSize,
                    completedSteps: completedSteps
                )
                let now = Date()
                let total = now.timeIntervalSince(start)
                if total > 0.05 {
                    let pre = inContinuation.timeIntervalSince(start)
                    let queue = dispatched.timeIntervalSince(inContinuation)
                    let work = now.timeIntervalSince(dispatched)
                    print(String(format: "[DISPATCH-LATENCY] asyncEffectiveLearningRate: total=%.2fms (pre=%.2fms queue=%.2fms work=%.2fms)", total*1000, pre*1000, queue*1000, work*1000))
                }
                cont.resume(returning: result)
            }
        }
    }

    /// Effective learning rate that the optimizer is currently being
    /// fed, given the active warmup multiplier and (optionally) the
    /// sqrt-batch scaling rule. Mirrors the in-graph math at
    /// `buildFeeds` step time so a status-bar readout matches what the
    /// training step is actually applying. When `completedSteps` is
    /// nil the function reads the step count from the `SyncBox` (still
    /// not from `executionQueue`, so a status-bar readout never blocks
    /// on an in-flight SGD step). Pass an explicit value when the
    /// caller already has a snapshot of the step count and wants both
    /// the count and the LR to reflect the same observation — e.g.
    /// the UI heartbeat that publishes `TrainerWarmupSnapshot`, where
    /// reading the SyncBox twice would otherwise let the count and LR
    /// disagree by one training step.
    func effectiveLearningRate(forBatchSize batchSize: Int, completedSteps: Int? = nil) -> Float {
        fedSchedule(forBatchSize: batchSize, completedSteps: completedSteps ?? _completedTrainSteps.value).learningRate
    }

    /// Effective Polyak momentum the optimizer is currently being fed:
    /// the cycle's linear value when momentum cycling is active, otherwise
    /// the static `momentumCoeff`. Mirrors the `buildFeeds` resolution so a
    /// status-bar readout matches what the SGD step applies. Like
    /// `effectiveLearningRate`, reads the step count from the `SyncBox`
    /// (never `executionQueue`), so a UI readout never blocks on an
    /// in-flight step; pass `completedSteps` to pin it to the same
    /// observation as a co-published LR.
    func effectiveMomentum(completedSteps: Int? = nil) -> Float {
        // The batch size scales only the learning rate; momentum ignores it.
        fedSchedule(forBatchSize: Self.sqrtScaleBaseBatchSize,
                    completedSteps: completedSteps ?? _completedTrainSteps.value).momentum
    }

    /// The learning rate and momentum fed at trainer clock `completedSteps`
    /// for a batch of `batchSize`: `LRMomentumCycleReadout`, the one
    /// function the readouts above, `buildFeeds` and the lineage record's
    /// `schedule_at_save` all use (plan O-18), so a status readout, the SGD
    /// step and the record cannot compute different values. The cycle
    /// configuration is read once, so both channels come from one untorn
    /// copy of it.
    private func fedSchedule(forBatchSize batchSize: Int, completedSteps: Int) -> LRMomentumCycleReadout.Fed {
        LRMomentumCycleReadout.values(
            completedTrainSteps: completedSteps, lrWarmupSteps: lrWarmupSteps, cycle: _lrMomentumCycle.value,
            staticLearningRate: learningRate, staticMomentum: momentumCoeff, batchSize: batchSize,
            sqrtBatchScaling: sqrtBatchScalingForLR, sqrtScaleBaseBatchSize: Self.sqrtScaleBaseBatchSize)
    }

    private func internalTrainStep(
        batchSize: Int,
        includeDiagnostics: Bool,
        includeDynamics: Bool,
        queueWaitMs: Double = 0
    ) throws -> TrainStepTiming {
        try network.requireLoadedWeights("trainStep")
        // A real batch staged by a phase 1 whose step never landed is not
        // this step's: this step's landing must not count its lookups.
        engramTelemetry?.discardStagedLookups()
        let totalStart = CFAbsoluteTimeGetCurrent()
        let stepIndex = syntheticTrainStepCount
        syntheticTrainStepCount += 1

        // --- Data prep: synthesize random boards, moves, outcomes ---

        // Read once: the one cap this step feeds and reports.
        let hardMax = gradClipMaxNorm
        let prepStart = CFAbsoluteTimeGetCurrent()
        let feeds = try stageSyntheticFeeds(batchSize: batchSize, gradientCapFeed: hardMax)
        let prepMs = (CFAbsoluteTimeGetCurrent() - prepStart) * 1000
        return try runPreparedStep(
            feeds: feeds,
            prepMs: prepMs,
            queueWaitMs: queueWaitMs,
            totalStart: totalStart,
            batchSize: batchSize,
            includeDiagnostics: includeDiagnostics,
            sampleDynamics: includeDynamics,
            klProbeStepIndex: stepIndex,
            gradientCap: .hardMaxOnly(hardMax: hardMax)
        )
    }

    /// Fill the trainer-owned synthetic scratch with random boards, moves and
    /// outcomes and stage them into this batch size's cached feeds — the
    /// random-data step's inputs, shared by `internalTrainStep` and
    /// `compileSyntheticTrainingExecutable` so a pre-compiled
    /// executable is built from exactly the feeds (and feed shapes) the step
    /// then runs with. Must run on `executionQueue`.
    ///
    /// Engram: the random planes are not boards the indexer accepts (it
    /// refuses any plane value other than 0 or 1), so the synthetic step draws
    /// each index uniformly from its own head's rows instead. That keeps what
    /// the step measures — every head's gather, its gradient and the dense
    /// table update at the batch's real shapes — with lookups spread over
    /// the whole table, which is the random-data step's point; the rows a
    /// real board would select matter only for real data.
    ///
    /// `gradientCapFeed`: the hard max the caller read once and also reports
    /// (the synthetic path records no gradient-norm history, so only the
    /// hard max applies).
    private func stageSyntheticFeeds(
        batchSize: Int, gradientCapFeed: Float
    ) throws -> [MPSGraphTensor: MPSGraphTensorData] {
        let floatsPerBoard = arch.inputPlanes * ChessNetwork.boardSize * ChessNetwork.boardSize
        let totalBoardFloats = batchSize * floatsPerBoard
        let totalMaskFloats = batchSize * ChessNetwork.policySize

        // Reuse trainer-owned synthetic scratch across sweep calls.
        // Reallocate only when batchSize changes.
        if syntheticBoards.count != totalBoardFloats {
            syntheticBoards = [Float](repeating: 0, count: totalBoardFloats)
        }
        if syntheticMoves.count != batchSize {
            syntheticMoves = [Int32](repeating: 0, count: batchSize)
        }
        if syntheticZs.count != batchSize {
            syntheticZs = [Float](repeating: 0, count: batchSize)
        }
        if syntheticVBaselines.count != batchSize {
            // vBaselines: all zeros for the random-data sweep. An
            // all-zero baseline degrades the advantage formulation to
            // `z * negLogProb`, which is exactly what the random-data
            // smoke test measured historically — so losses stay
            // comparable to prior sweep runs.
            syntheticVBaselines = [Float](repeating: 0, count: batchSize)
        }
        if syntheticLegalMasks.count != totalMaskFloats {
            // All-ones (no masking) for the synthetic-data path; the
            // additive mask term then evaluates to 0 everywhere and
            // the graph behaves identically to the pre-masking
            // version. The real per-position legal mask is built in
            // `trainStepFromReplay`.
            syntheticLegalMasks = [Float](repeating: 1.0, count: totalMaskFloats)
        }
        Self.fillRandomFloats(&syntheticBoards)
        // Random move indices in [0, policySize). One per batch row.
        for i in 0..<batchSize {
            syntheticMoves[i] = Int32.random(in: 0..<Int32(ChessNetwork.policySize))
        }
        // Random outcomes from {-1, 0, +1} so the loss includes all three
        // signed regimes (push up, push down, no contribution).
        for i in 0..<batchSize {
            syntheticZs[i] = Float(Int.random(in: 0..<3) - 1)
        }
        if !engramIndexPlaneRowCounts.isEmpty {
            let squares = ChessNetwork.boardSize * ChessNetwork.boardSize
            let planes = engramIndexPlaneRowCounts.count
            if syntheticEngramIndices.count != batchSize * planes * squares {
                syntheticEngramIndices = [Int32](repeating: 0, count: batchSize * planes * squares)
            }
            for position in 0..<batchSize {
                for (plane, rows) in engramIndexPlaneRowCounts.enumerated() {
                    let base = (position * planes + plane) * squares
                    for square in 0..<squares {
                        syntheticEngramIndices[base + square] = Int32(Int.random(in: 0..<rows))
                    }
                }
            }
        }

        // Unbox the cached arrays into raw pointers and feed
        // them through the shared pointer-based `buildFeeds` /
        // `runPreparedStep` pipeline.
        return try syntheticBoards.withUnsafeBufferPointer { boardsBuf in
            try syntheticMoves.withUnsafeBufferPointer { movesBuf in
                try syntheticZs.withUnsafeBufferPointer { zsBuf in
                    try syntheticVBaselines.withUnsafeBufferPointer { vBaseBuf in
                        try syntheticLegalMasks.withUnsafeBufferPointer { legalMasksBuf in
                            // The arrays were allocated just above
                            // with positive batch size, so their
                            // `baseAddress`es are guaranteed non-nil.
                            guard
                                let boardsBase = boardsBuf.baseAddress,
                                let movesBase = movesBuf.baseAddress,
                                let zsBase = zsBuf.baseAddress,
                                let vBaseBase = vBaseBuf.baseAddress,
                                let legalMasksBase = legalMasksBuf.baseAddress
                            else {
                                preconditionFailure(
                                    "ChessTrainer.trainStep(batchSize:): non-empty inputs should have baseAddress"
                                )
                            }
                            return try syntheticEngramIndices.withUnsafeBufferPointer { indicesBuf in
                                let engramIndices: UnsafePointer<Int32>?
                                if engramIndexPlaneRowCounts.isEmpty {
                                    engramIndices = nil
                                } else {
                                    guard let base = indicesBuf.baseAddress else {
                                        preconditionFailure("the synthetic Engram indices were sized above for a positive batch")
                                    }
                                    engramIndices = base
                                }
                                return try buildFeeds(BatchFeedsInput(
                                    batchSize: batchSize,
                                    boards: boardsBase,
                                    moves: movesBase,
                                    zs: zsBase,
                                    // Synthetic positions have no game to
                                    // compute a credit from.
                                    policyCredits: zsBase,
                                    vBaselines: vBaseBase,
                                    legalMasks: legalMasksBase,
                                    engramIndices: engramIndices,
                                    gradientCapFeed: gradientCapFeed
                                ))
                            }
                        }
                    }
                }
            }
        }
    }

    /// Run a single training step on a batch sampled directly from the
    /// replay buffer into trainer-owned staging storage. Returns `nil`
    /// when the buffer has not yet accumulated `batchSize` positions.
    ///
    /// **Fresh-baseline forward pass:** before the actual training
    /// step runs, this method does a forward-only pass on the
    /// trainer's CURRENT network to compute v(s) for every position
    /// in the batch. Those fresh v values fill the trainer's
    /// `vBaseline` staging buffer, so the policy-gradient advantage
    /// `(z - vBaseline)` reflects the trainer's current belief. (The
    /// replay buffer no longer stores any play-time baseline — the
    /// W/D/L value-head rewrite made it dead, since the derived value
    /// scalar is now recomputed here every step.)
    ///
    /// Why this is necessary: MPSGraph has no `stop_gradient` op, so
    /// computing v(s) inside the same training graph as both the
    /// value-loss target AND the policy-baseline causes gradient to
    /// leak back through the baseline path into the tower (verified
    /// empirically — see `MPSGraphGradientSemanticsTests`). The
    /// `vBaseline` placeholder mechanism that's already in the
    /// training graph IS a stop-gradient boundary; we just feed
    /// fresher values into it via this extra forward pass.
    ///
    /// Cost: ~33% extra forward FLOPs per training step. Worth it
    /// because the previous behavior used random-init values forever
    /// (until promotion happened), causing seed-dependent training
    /// dynamics and biasing draw advantages toward positive (which
    /// reinforced shuffle moves).
    func trainStep(
        replayBuffer: ReplayBuffer,
        batchSize: Int
    ) async throws -> TrainStepTiming? {
        // Phase 1 (trainer queue): sample into the staging buffers and
        // copy the boards out as a Sendable [Float] for the cross-queue
        // hop into the network's evaluate.
        struct Phase1: Sendable {
            let boardsCopy: [Float]
            /// The batch's Engram row indices, computed once here from the
            /// sampled boards and used by both the value baseline (phase 2)
            /// and the training step (phase 3) — recheck R5. Nil without
            /// Engram.
            let engramIndices: [Int32]?
            let isStatsStep: Bool
            let includeDiagnostics: Bool
            /// Position-weighted mean game length and draw fraction of the
            /// minibatch this step sampled — carried out of phase 1 (the only
            /// layer that sees the `SamplingResult`) so phase 3 can stamp them
            /// onto `TrainStepTiming` for the rolling chart windows.
            let sampledBatchMeanGameLength: Double
            let sampledBatchDrawFraction: Double
            /// Whether phase 3 trains on the credits this phase sampled, or
            /// on the outcomes: one read of the setting for the whole step.
            let trainsOnStoredCredits: Bool
        }
        let phase1: Phase1? = try await enqueue { [batchSize] in
            try self.network.requireLoadedWeights("trainStep")
            let phase1Start = CFAbsoluteTimeGetCurrent()
            self.ensureReplayBatchCapacity(batchSize)
            guard
                let boards = self.replayBatchBoards,
                let moves = self.replayBatchMoves,
                let zs = self.replayBatchZs,
                let policyCredits = self.replayBatchPolicyCredits,
                let plies = self.replayBatchPlies,
                let gameLengths = self.replayBatchGameLengths,
                let taus = self.replayBatchTaus,
                let hashes = self.replayBatchHashes,
                let workerGameIds = self.replayBatchWorkerGameIds,
                let materials = self.replayBatchMaterialCounts
            else {
                preconditionFailure("ChessTrainer.ensureReplayBatchCapacity should populate replay staging buffers")
            }
            // Whether THIS step computes batch-stats — gates whether
            // the metadata buffers get filled. The interval is read
            // here on the trainer queue so toggling 0->N from the UI
            // takes effect immediately on the next step without
            // racing the in-flight one.
            let interval = self.batchStatsInterval
            let nextStep = self._completedTrainSteps.value + 1
            let isStatsStep = Self.isBatchStatsStep(trainerStep: nextStep, batchStatsInterval: interval)
            // Graph diagnostics are gated separately from batch stats: they
            // coincide with stats steps when `batchStatsInterval` is set, but
            // fall back to a fixed cadence when it's 0 so the step lines and
            // the entropy alarms never lose their inputs.
            let includeDiagnostics = Self.isDiagnosticsStep(trainerStep: nextStep, batchStatsInterval: interval)
            let trainsOnStoredCredits = self.policyMoveCredit.mode == .valueChange
            let didSample = replayBuffer.sample(
                count: batchSize,
                intoBoards: boards,
                moves: moves,
                zs: zs,
                plies: isStatsStep ? plies : nil,
                gameLengths: isStatsStep ? gameLengths : nil,
                taus: isStatsStep ? taus : nil,
                hashes: isStatsStep ? hashes : nil,
                workerGameIds: isStatsStep ? workerGameIds : nil,
                materialCounts: isStatsStep ? materials : nil,
                policyCredits: trainsOnStoredCredits ? policyCredits : nil
            )
            guard didSample else { return nil }
            self.lastSampledBatchSize = batchSize
            // Before any GPU work: a position fed without a credit would
            // turn the whole batch's normalization, and then the weights,
            // non-finite.
            if trainsOnStoredCredits {
                for position in 0..<batchSize where !policyCredits[position].isFinite {
                    throw ChessTrainerError.policyCreditNotFinite(batchPosition: position, credit: policyCredits[position])
                }
            }
            // Realized composition of the batch this step just drew, for the
            // rolling sampled-batch chart windows (mean game length + draw
            // rate). `lastSamplingResult()` is populated on EVERY sample — the
            // uniform fast path tallies it too, not just the stats-step
            // constrained path — and the trainer serializes steps, so nothing
            // re-samples between here and the phase-3 `recordStep`. Read once,
            // on the trainer queue, while we hold the batch.
            let samplingResult = replayBuffer.lastSamplingResult()
            let sampledBatchMeanGameLength = samplingResult.achievedMeanGameLength
            let sampledBatchDrawFraction = samplingResult.batchSize > 0
                ? Double(samplingResult.achievedDrawCount) / Double(samplingResult.batchSize)
                : Double.nan
            // Compute batch stats up-front (cheap, ~1 ms) BEFORE the heavy
            // GPU work fires. Doing it here keeps it on the trainer queue
            // (no cross-queue ownership of the metadata pointers) and means
            // a stats failure can't interrupt training. The `[BATCH-STATS]`
            // line is written by the step-line writers, from this summary.
            if isStatsStep {
                let summary = replayBuffer.computeBatchStats(
                    step: nextStep,
                    batchSize: batchSize,
                    plies: plies,
                    gameLengths: gameLengths,
                    taus: taus,
                    hashes: hashes,
                    workerGameIds: workerGameIds,
                    materialCounts: materials,
                    zs: zs
                )
                self.latestBatchStats.value = LatestBatchStats(summary: summary, uniquePct: summary.uniquePct)

                // Surface composition-constraint deviations: stratum
                // clamps on the draw cap (in either direction), length
                // targets below the shortest resident game, and the
                // attempt-budget fallback. Gated on `isStatsStep` so log
                // volume tracks `batch_stats_interval`; only fires when
                // there's something to report.
                let sr = replayBuffer.lastSamplingResult()
                if sr.wasDegraded {
                    let reqD = String(format: "%.1f", sr.requestedDrawPercent)
                    let gotD = String(format: "%.1f", sr.achievedDrawPercent)
                    let mlen = String(format: "%.1f", sr.achievedMeanGameLength)
                    let infeasible = sr.lengthTargetInfeasible ? "Y" : "N"
                    let budget = sr.attemptBudgetHit ? "Y" : "N"
                    let line = "[SAMPLER] step=\(nextStep) batch=\(sr.batchSize)"
                        + " req=(K=\(sr.constraints.maxPerGame) D=\(reqD)% T=\(sr.constraints.targetMeanGameLengthPlies))"
                        + " got=(D=\(gotD)% maxG=\(sr.achievedMaxPerGame) mlen=\(mlen))"
                        + " flags=(infeasible_target=\(infeasible) shortest_resident=\(sr.shortestResidentLength) budget_hit=\(budget))"
                    SessionLogger.shared.log(line)
                }
            }
            let floatsPerBoard = self.arch.inputPlanes * ChessNetwork.boardSize * ChessNetwork.boardSize
            let totalFloats = batchSize * floatsPerBoard
            let boardsCopy = Array(UnsafeBufferPointer(start: boards, count: totalFloats))
            // On this queue, never inside a Task: the indexer's parallel
            // chunks are ordinary dispatch work. A malformed board (a
            // replay-buffer defect) throws the indexer's named error here,
            // before any GPU work.
            // With the telemetry, the same pass also writes each position's
            // placement fingerprint (the `[ENGRAM] step` line's distinct
            // positions) from the squares it decodes anyway — no second
            // read of the planes.
            let telemetry = self.engramTelemetry
            var placements: [UInt64] = []
            let engramIndices: [Int32]? = try self.network.engramIndexInput.map { input in
                var indices = [Int32](repeating: 0, count: try input.indexer.outputCount(positions: batchSize))
                let planes = UnsafeBufferPointer(start: boards, count: totalFloats)
                try indices.withUnsafeMutableBufferPointer { out in
                    if telemetry != nil {
                        placements = [UInt64](repeating: 0, count: batchSize)
                        try placements.withUnsafeMutableBufferPointer {
                            try input.indexer.computeIndices(positions: batchSize, planes: planes, into: out, placements: $0)
                        }
                    } else {
                        try input.indexer.computeIndices(positions: batchSize, planes: planes, into: out)
                    }
                }
                return indices
            }
            // Which rows this batch looks up, for the `[ENGRAM] step` line's
            // row usage (an observer: the telemetry window only). Staged,
            // not counted: they count when this step's update lands
            // (`runPreparedStep`), so a step line drained between this phase
            // and phase 3 never counts lookups whose update it cannot see.
            if let engramIndices, let telemetry {
                try telemetry.stageLookups(indices: engramIndices, positions: batchSize, placements: placements)
            }
            self.phase1WallTimesMs.append((CFAbsoluteTimeGetCurrent() - phase1Start) * 1000)
            return Phase1(
                boardsCopy: boardsCopy,
                engramIndices: engramIndices,
                isStatsStep: isStatsStep,
                includeDiagnostics: includeDiagnostics,
                sampledBatchMeanGameLength: sampledBatchMeanGameLength,
                sampledBatchDrawFraction: sampledBatchDrawFraction,
                trainsOnStoredCredits: trainsOnStoredCredits
            )
        }
        guard let phase1 else { return nil }

        // Phase 2 (network queue, async): forward-only pass on the
        // trainer's network to compute v(s) for every position. We
        // discard the policy output and keep only the value scalars.
        let freshBaselineStart = CFAbsoluteTimeGetCurrent()
        // GPU→GPU baseline handoff: run a value-only forward on the trainer's
        // current network and KEEP the per-position v(s) in a network-owned GPU
        // buffer, handed back here without a CPU readback. Phase 3 feeds that
        // buffer straight into the training step's vBaseline placeholder (see
        // `runPreparedStep`), eliminating the old `Array(valuesBuf)` copy +
        // staging re-write. Numerically identical to the old path — same v(s),
        // just no CPU round-trip. `nonisolated(unsafe)` mirrors the prior
        // `freshValues` pattern: the await fully completes the forward (its `run`
        // waits) before phase 3 reads the buffer, so the single assignment is
        // safe; it is then boxed (`VBaselineHandoff`) to cross the enqueue hop.
        nonisolated(unsafe) var vBaselineResult: MPSGraphTensorData? = nil
        try await network.computeValueBaselineGPU(
            batchBoards: phase1.boardsCopy,
            count: batchSize,
            engramIndices: phase1.engramIndices
        ) { td in
            vBaselineResult = td
        }
        let freshBaselineMs = (CFAbsoluteTimeGetCurrent() - freshBaselineStart) * 1000
        guard let vBaselineResult else {
            preconditionFailure("ChessTrainer phase 2: value-baseline forward did not yield a result buffer")
        }
        let vBaselineHandoff = VBaselineHandoff(tensorData: vBaselineResult)

        // Phase 3 (trainer queue): apply draw penalty, build feeds, run
        // the training graph. The vBaseline is no longer staged from the
        // host — it rides in `vBaselineHandoff.tensorData`, the GPU buffer
        // phase 2's value-only forward wrote, bound directly to the
        // vBaseline placeholder in `runPreparedStep` (GPU→GPU handoff).
        let dispatchedAtPhase3 = CFAbsoluteTimeGetCurrent()
        let isStatsStep = phase1.isStatsStep
        let includeDiagnostics = phase1.includeDiagnostics
        let sampledBatchMeanGameLength = phase1.sampledBatchMeanGameLength
        let sampledBatchDrawFraction = phase1.sampledBatchDrawFraction
        let boardsForHash = phase1.boardsCopy
        let engramIndices = phase1.engramIndices
        let trainsOnStoredCredits = phase1.trainsOnStoredCredits
        return try await enqueue { [batchSize, vBaselineHandoff, freshBaselineMs, dispatchedAtPhase3, isStatsStep, includeDiagnostics, sampledBatchMeanGameLength, sampledBatchDrawFraction, boardsForHash, engramIndices, trainsOnStoredCredits] in
            let phase3Start = CFAbsoluteTimeGetCurrent()
            let phase3QueueWaitMs = (phase3Start - dispatchedAtPhase3) * 1000
            let totalStart = phase3Start
            let prepStart = phase3Start

            guard
                let boards = self.replayBatchBoards,
                let moves = self.replayBatchMoves,
                let zs = self.replayBatchZs,
                let policyCredits = self.replayBatchPolicyCredits,
                let masks = self.replayBatchLegalMasks
            else {
                preconditionFailure("ChessTrainer staging buffers vanished between phases")
            }

            // The fresh per-position v(s) lives in `vBaselineHandoff.tensorData`
            // (a GPU buffer produced by phase 2's value-only forward) and is
            // bound straight into the training step below — no CPU staging copy.

            // Draw-penalty rewrite: draws arrive with z=0.0 exactly
            // (see `MPSChessPlayer.onGameEnded` — the four draw
            // results all assign `0.0` with no float arithmetic in
            // between). When `drawPenalty > 0`, substitute
            // `-drawPenalty` for every drawn position in this batch.
            // Mutating the replay staging buffer in place is safe —
            // it's private to the trainer and is fully overwritten by
            // the next `sample()` call.
            // One read: the test and the value come from one setting even
            // when the popover writes it mid-step.
            Self.applyDrawPenalty(self.drawPenalty, to: zs, count: batchSize)

            // The batch's hash (Part B of the GPU fault forensics plan): the
            // exact boards, moves and outcomes this step trains on, hashed on
            // the chain's own queue from copies (the staging buffers are
            // overwritten by the next `sample()`), so the step never waits.
            self.batchHashes.submit(
                trainerStep: self._completedTrainSteps.value + 1,
                boards: boardsForHash,
                moves: Array(UnsafeBufferPointer(start: moves, count: batchSize)),
                outcomes: Array(UnsafeBufferPointer(start: zs, count: batchSize)))

            // NEW: populate the legal-move mask for each position in the batch.
            let policySize = ChessNetwork.policySize
            let floatsPerBoard = self.arch.inputPlanes * ChessNetwork.boardSize * ChessNetwork.boardSize

            // Zero the entire mask buffer first — cheaper than zeroing per-row inside
            // the loop, and the legal-move generator will overwrite the legal indices.
            let totalMaskFloats = batchSize * policySize
            masks.update(repeating: 0.0, count: totalMaskFloats)

            // Time the legal-mask construction loop (decode-board +
            // MoveGenerator.legalMoves + scatter) to inform the Part 2
            // decision on whether to cache legal-move indices in the
            // replay buffer. Aggregated across the current stats window
            // and emitted as `[LEGAL-COST]` on each `isStatsStep`.
            let legalMaskLoopStart = CFAbsoluteTimeGetCurrent()
            for pos in 0..<batchSize {
                let boardPtr = boards.advanced(by: pos * floatsPerBoard)
                let state = BoardEncoder.decodeSynthetic(from: boardPtr)
                let legalMoves = MoveGenerator.legalMoves(for: state)
                let maskBase = pos * policySize
                for move in legalMoves {
                    let idx = PolicyEncoding.policyIndex(move, currentPlayer: .white)
                    precondition(
                        idx >= 0 && idx < policySize,
                        "PolicyEncoding.policyIndex returned out-of-range index \(idx) for legal move \(move); policySize=\(policySize)"
                    )
                    masks[maskBase + idx] = 1.0
                }
            }
            self.legalMaskLoopMsTimes.append((CFAbsoluteTimeGetCurrent() - legalMaskLoopStart) * 1000)

            if self._completedTrainSteps.value == 0 {
                for pos in 0..<min(8, batchSize) {
                    let movedIdx = Int(moves[pos])
                    let inLegalMask = masks[pos * ChessNetwork.policySize + movedIdx] == 1.0
                    var legalCount: Int = 0
                    for i in 0..<ChessNetwork.policySize {
                        if masks[pos * ChessNetwork.policySize + i] == 1.0 { legalCount += 1 }
                    }
                    SessionLogger.shared.log(
                        "[MASK CHECK] pos=\(pos) movedIdx=\(movedIdx) inLegalMask=\(inLegalMask) legalCount=\(legalCount)"
                    )
                }
            }
//
//            // One-shot at step 200: confirm the additive -1e9 mask is
//            // actually wiping illegal-cell mass. Computes
//            // `softmax(maskedLogits)` for the first batch position
//            // (using the same -1e9 constant the graph uses) and reports
//            // the summed mass over legal vs. illegal indices. A healthy
//            // run shows legal_sum ≈ 1.0 and illegal_sum ≈ 0.0; a non-
//            // zero illegal_sum here would mean the mask isn't reaching
//            // the loss path. Uses `freshPolicy` (raw logits captured
//            // from the phase-2 forward pass) so no extra GPU work is
//            // spent on the probe.
//            if self._completedTrainSteps == 200 {
//                let policySize = ChessNetwork.policySize
//                let largeNeg: Float = -1e9
//                let logitsBase = 0 // first batch position
//                let maskBase = 0
//                var maxMaskedLogit: Float = -.infinity
//                for i in 0..<policySize {
//                    let mask = masks[maskBase + i]
//                    let masked = freshPolicy[logitsBase + i] + (1 - mask) * largeNeg
//                    if masked > maxMaskedLogit { maxMaskedLogit = masked }
//                }
//                var expSum: Double = 0
//                var legalExpSum: Double = 0
//                var illegalExpSum: Double = 0
//                var legalCount: Int = 0
//                for i in 0..<policySize {
//                    let mask = masks[maskBase + i]
//                    let masked = freshPolicy[logitsBase + i] + (1 - mask) * largeNeg
//                    let e = Double(expf(masked - maxMaskedLogit))
//                    expSum += e
//                    if mask == 1.0 {
//                        legalExpSum += e
//                        legalCount += 1
//                    } else {
//                        illegalExpSum += e
//                    }
//                }
//                let legalSum = expSum > 0 ? legalExpSum / expSum : 0
//                let illegalSum = expSum > 0 ? illegalExpSum / expSum : 0
//                SessionLogger.shared.log(
//                    String(
//                        format: "[MASKED-SOFTMAX] step=200 pos=0 legalCount=%d legal_sum=%.6e illegal_sum=%.6e",
//                        legalCount, legalSum, illegalSum
//                    )
//                )
//            }

            // The step's gradient cap, decided here — on this queue, in the
            // same block as the feed, the run, the history append and the
            // clock increment below — so the decision reads exactly the
            // history of the steps before this one and an export can never
            // fall between them. The contiguity check runs first, before the
            // step can move any weight: a history that does not end at the
            // clock belongs to another trajectory.
            try self.gradNormHistory.checkContinues(toTrainerStep: self._completedTrainSteps.value + 1)
            let gradientCap = GradientCapPolicy.decide(
                configuration: try self.relativeGradientCap.validated(),
                hardMax: self.gradClipMaxNorm,
                history: self.gradNormHistory,
                nextTrainerStep: self._completedTrainSteps.value + 1
            )
            // The indices phase 1 computed from these boards — the ones the
            // value baseline already ran on — not a second computation.
            let feeds = try Self.withOptionalBuffer(engramIndices) { engramIndicesPointer in
                try self.buildFeeds(BatchFeedsInput(
                    batchSize: batchSize,
                    boards: UnsafePointer(boards),
                    moves: UnsafePointer(moves),
                    zs: UnsafePointer(zs),
                    // The outcomes after the draw-penalty rewrite above, or
                    // the credits phase 1 sampled with the batch.
                    policyCredits: UnsafePointer(trainsOnStoredCredits ? policyCredits : zs),
                    vBaselines: nil,   // fed via GPU→GPU handoff; bound in runPreparedStep
                    legalMasks: UnsafePointer(masks),
                    engramIndices: engramIndicesPointer,
                    gradientCapFeed: gradientCap.fedCap
                ))
            }
            let prepMs = (CFAbsoluteTimeGetCurrent() - prepStart) * 1000

            // Run the training step. The returned timing has nil
            // fresh-baseline fields; we patch them in below.
            let baseTiming = try self.runPreparedStep(
                feeds: feeds,
                prepMs: prepMs,
                queueWaitMs: phase3QueueWaitMs,
                totalStart: totalStart,
                batchSize: batchSize,
                vBaselineOverride: vBaselineHandoff.tensorData,
                // Diagnostic graph reductions on the diagnostics cadence
                // (== stats steps when batchStatsInterval > 0; a fixed
                // fallback when it's 0) — see GPU_UTILIZATION_PLAN.md (Phase 1).
                includeDiagnostics: includeDiagnostics,
                // The `[DYNAMICS]` sums on a fixed step-line step or when a
                // line writer asked for them; decided here, on this queue,
                // so the request is taken by the step that runs.
                sampleDynamics: self.takeDynamicsSampleDecision(trainerStep: self._completedTrainSteps.value + 1),
                // The step's position in the run, read on this queue before
                // the increment below: the same index on resume as in the
                // uninterrupted run.
                klProbeStepIndex: self._completedTrainSteps.value,
                gradientCap: gradientCap
            )

            // Record the step's pre-clip norm (read back and checked finite
            // inside `runPreparedStep`) and the cap it was fed, before the
            // clock increment and in the same block, so history and clock
            // move together. A discontinuity means some path moved the clock
            // without the history — a bug; the error stops training rather
            // than mixing two trajectories in one median.
            try self.gradNormHistory.append(
                trainerStep: self._completedTrainSteps.value + 1,
                preClipNorm: baseTiming.gradGlobalNorm,
                fedCap: gradientCap.fedCap
            )
            // The step's advantage power for the next step line, keyed by
            // the same trainer step as the history entry above. Telemetry
            // only; it throws solely when the clock moved back without a
            // rewind, the same bug the history's contiguity check catches.
            try self.advantagePowerLog.record(
                trainerStep: self._completedTrainSteps.value + 1,
                meanSquare: baseTiming.advantageMeanSquare
            )

            // Count a successfully-completed real-data SGD step, for
            // the LR-warmup multiplier in `buildFeeds`. Only real-
            // data steps advance warmup — the random-data
            // `trainStep(batchSize:)` path (used by GPU-sweep
            // diagnostics and continuous-training smoke tests) runs
            // `runPreparedStep` too, but warmup there would consume
            // the ramp-up against meaningless random labels, leaving
            // real Play-and-Train starting with a post-warmup LR.
            //
            // `modify` makes the read-modify-write atomic under the
            // SyncBox's os_unfair_lock. Even though this site only
            // runs from inside an `enqueue { ... }` block today, an
            // off-queue `+= 1` would race with the public setter
            // (which writes through the same SyncBox) — the lock
            // protects the increment in its own right rather than
            // relying on the queue invariant.
            self._completedTrainSteps.modify { $0 += 1 }

            // Accumulate phase timings for the current stats window.
            let completionTime = CFAbsoluteTimeGetCurrent()
            self.phase2WallTimesMs.append(freshBaselineMs)
            self.phase3WallTimesMs.append((completionTime - phase3Start) * 1000)
            // Inter-step delta: wall time from the previous step's
            // completion to this step's completion. Skips the first
            // step (no prior reference) so the accumulator only holds
            // genuine inter-step gaps. Window is reset alongside the
            // phase timings on each isStatsStep emit below.
            if self.lastTrainStepCompletedAt > 0 {
                self.interStepWallTimesMs.append(
                    (completionTime - self.lastTrainStepCompletedAt) * 1000
                )
            }
            self.lastTrainStepCompletedAt = completionTime

            // On every isStatsStep, emit one [LEGAL-COST] line with
            // P50/P99 of each accumulator and clear them. Gates the
            // future replay-buffer legal-mask caching decision.
            if isStatsStep {
                let p1Count = self.phase1WallTimesMs.count
                let p2Count = self.phase2WallTimesMs.count
                let p3Count = self.phase3WallTimesMs.count
                let lmCount = self.legalMaskLoopMsTimes.count
                let isCount = self.interStepWallTimesMs.count
                let p1p50 = Self.percentile(self.phase1WallTimesMs, 0.50)
                let p1p99 = Self.percentile(self.phase1WallTimesMs, 0.99)
                let p2p50 = Self.percentile(self.phase2WallTimesMs, 0.50)
                let p2p99 = Self.percentile(self.phase2WallTimesMs, 0.99)
                let p3p50 = Self.percentile(self.phase3WallTimesMs, 0.50)
                let p3p99 = Self.percentile(self.phase3WallTimesMs, 0.99)
                let lmp50 = Self.percentile(self.legalMaskLoopMsTimes, 0.50)
                let lmp99 = Self.percentile(self.legalMaskLoopMsTimes, 0.99)
                let isp50 = Self.percentile(self.interStepWallTimesMs, 0.50)
                let isp99 = Self.percentile(self.interStepWallTimesMs, 0.99)
                // Wall-time accounting: interStep is the end-to-end
                // measurement (step completion → next step completion).
                // `phaseSum = p1+p2+p3`. `gap = interStep − phaseSum`
                // surfaces dispatch latency / await overhead / replay-
                // ratio sleeps — i.e. everything we'd miss if we only
                // summed the phases. Computed at P50 for the headline
                // number; consumers can inspect the raw distributions
                // above for tail behavior.
                let phaseSumP50 = p1p50 + p2p50 + p3p50
                let gapP50 = isp50.isFinite ? isp50 - phaseSumP50 : .nan
                let line = "[LEGAL-COST]"
                    + " step=\(self._completedTrainSteps.value)"
                    + " batch=\(batchSize)"
                    + " window=(p1=\(p1Count) p2=\(p2Count) p3=\(p3Count) lm=\(lmCount) is=\(isCount))"
                    + String(format: " p1ms=(p50=%.2f p99=%.2f)", p1p50, p1p99)
                    + String(format: " p2ms=(p50=%.2f p99=%.2f)", p2p50, p2p99)
                    + String(format: " p3ms=(p50=%.2f p99=%.2f)", p3p50, p3p99)
                    + String(format: " legalMaskMs=(p50=%.2f p99=%.2f)", lmp50, lmp99)
                    + String(format: " legalMaskPerPosUs=(p50=%.1f p99=%.1f)",
                        (lmp50 / Double(batchSize)) * 1000.0,
                        (lmp99 / Double(batchSize)) * 1000.0)
                    + String(format: " interStepMs=(p50=%.2f p99=%.2f)", isp50, isp99)
                    + String(format: " gapMs=(p50=%.2f)", gapP50)
                SessionLogger.shared.log(line)
                self.phase1WallTimesMs.removeAll(keepingCapacity: true)
                self.phase2WallTimesMs.removeAll(keepingCapacity: true)
                self.phase3WallTimesMs.removeAll(keepingCapacity: true)
                self.legalMaskLoopMsTimes.removeAll(keepingCapacity: true)
                self.interStepWallTimesMs.removeAll(keepingCapacity: true)
            }

            return TrainStepTiming(
                dataPrepMs: baseTiming.dataPrepMs,
                gpuRunMs: baseTiming.gpuRunMs,
                readbackMs: baseTiming.readbackMs,
                queueWaitMs: baseTiming.queueWaitMs,
                // Include the fresh-baseline forward-pass time so the
                // replay-ratio controller (and any downstream throughput
                // calculation) sees the true wall-clock cost of one
                // training step. `freshBaselineMs` is also kept as a
                // separate diagnostic field for visibility, but
                // `totalMs` is the user-facing "this step took N ms"
                // figure that controllers throttle against.
                totalMs: baseTiming.totalMs + freshBaselineMs,
                // Carry the KL probe's results through the rebuild. These are
                // Optional with an implicit nil default, so omitting them here
                // compiles cleanly and silently drops the metric — which is
                // exactly what happened: the [KL-PROBE] log line is emitted
                // inside `runPreparedStep`, before this rebuild, so the probe
                // looked healthy while every downstream consumer (rolling
                // windows, [STATS], the charts) received nil.
                klMean: baseTiming.klMean,
                klStdDev: baseTiming.klStdDev,
                klProbeMs: baseTiming.klProbeMs,
                loss: baseTiming.loss,
                policyLoss: baseTiming.policyLoss,
                valueLoss: baseTiming.valueLoss,
                policyEntropy: baseTiming.policyEntropy,
                illegalMassPenalty: baseTiming.illegalMassPenalty,
                policyNonNegligibleCount: baseTiming.policyNonNegligibleCount,
                policyNonNegligibleIllegalCount: baseTiming.policyNonNegligibleIllegalCount,
                gradGlobalNorm: baseTiming.gradGlobalNorm,
                gradientCap: baseTiming.gradientCap,
                valueMean: baseTiming.valueMean,
                valueAbsMean: baseTiming.valueAbsMean,
                valueProbWin: baseTiming.valueProbWin,
                valueProbDraw: baseTiming.valueProbDraw,
                valueProbLoss: baseTiming.valueProbLoss,
                freshBaselineMs: freshBaselineMs,
                policyHeadWeightNorm: baseTiming.policyHeadWeightNorm,
                policyLogitAbsMax: baseTiming.policyLogitAbsMax,
                playedMoveProb: baseTiming.playedMoveProb,
                playedMoveProbPosAdv: baseTiming.playedMoveProbPosAdv,
                playedMoveProbNegAdv: baseTiming.playedMoveProbNegAdv,
                advantageMean: baseTiming.advantageMean,
                advantageStd: baseTiming.advantageStd,
                advantageMin: baseTiming.advantageMin,
                advantageMax: baseTiming.advantageMax,
                advantageFracPositive: baseTiming.advantageFracPositive,
                advantageFracSmall: baseTiming.advantageFracSmall,
                advantageRaw: baseTiming.advantageRaw,
                policyLossWin: baseTiming.policyLossWin,
                policyLossLoss: baseTiming.policyLossLoss,
                velocityNorm: baseTiming.velocityNorm,
                // Stamp the realized batch composition phase 1 measured off the
                // `SamplingResult` (baseTiming carries `.nan` placeholders — the
                // inner step runner never sees the sample).
                sampledBatchMeanGameLength: sampledBatchMeanGameLength,
                sampledBatchDrawFraction: sampledBatchDrawFraction,
                hasDiagnostics: baseTiming.hasDiagnostics,
                policyLogitMean: baseTiming.policyLogitMean,
                valueLogitMean: baseTiming.valueLogitMean,
                advantageMeanSquare: baseTiming.advantageMeanSquare,
                policyWeightUpMean: baseTiming.policyWeightUpMean,
                policyWeightDownMean: baseTiming.policyWeightDownMean,
                engramBranchStatistics: baseTiming.engramBranchStatistics
            )
        }
    }

    /// Snapshot of the current policy's mass distribution over legal
    /// moves, computed over a fresh sample of `sampleSize` positions
    /// from `replayBuffer`. Used by the periodic STATS emit to log a
    /// number that is robust to policy sharpening: as training
    /// progresses, the softmax mass the network places on the legal
    /// move set rises from `~n_legal/policySize` (random init, most
    /// mass on illegal cells) toward 1.0. An index-mismatch bug would
    /// pin this near the random-init value even as other losses move.
    ///
    /// Returns nil when the replay buffer hasn't accumulated
    /// `sampleSize` positions yet.
    ///
    /// **Pass `inferenceNetwork` in production.** When provided, the
    /// probe copies the trainer's current weights into it and runs
    /// the forward pass on the inference-mode network — this keeps
    /// the probe from triggering the training-mode BN's running-mean /
    /// running-variance assign ops, which would otherwise drift the
    /// trainer's running statistics every time a probe fires. Callers
    /// should hand in the app-level `probeInferenceNetwork` (the same
    /// one used by candidate-test probes). The nil path runs the pass
    /// directly against `self.network` and IS affected by BN-stat
    /// pollution — and, at a nonzero channel-dropout rate, by live dropout
    /// randomly masking the probe's policy/legal-mass output — retained only
    /// so the function remains callable in contexts that haven't been
    /// migrated (tests, exploratory code). Production call sites must always
    /// pass `inferenceNetwork`.
    func legalMassSnapshot(
        replayBuffer: ReplayBuffer,
        sampleSize: Int,
        inferenceNetwork: ChessMPSNetwork? = nil
    ) async throws -> LegalMassSnapshot? {
        // Sample boards on the trainer queue so we reuse the same
        // replay-buffer concurrency guards as trainStep. We only
        // need the boards — moves/zs are ignored for this probe.
        struct Sampled: Sendable {
            let boards: [Float]
            let count: Int
        }
        let sampled: Sampled? = try await enqueue { [sampleSize] in
            // Probe-private scratch — deliberately NOT the trainStep staging
            // buffers (`replayBatchBoards/Moves/Zs`). A probe and an in-flight
            // `trainStep` share this serial queue, but `trainStep` frees the
            // queue during its Phase-2 cross-queue await; sampling into the
            // shared staging in that window would overwrite the live batch that
            // Phase 3 then trains against a now-stale vBaseline (wrong
            // advantages). Dedicated buffers, freed on return, eliminate it.
            // `Array(...)` copies the data out before the `defer` deallocates
            // (defer runs after the return value is built), so the copy is safe.
            let floatsPerBoard = self.arch.inputPlanes * ChessNetwork.boardSize * ChessNetwork.boardSize
            let total = sampleSize * floatsPerBoard
            let boards = UnsafeMutablePointer<Float>.allocate(capacity: total)
            let moves = UnsafeMutablePointer<Int32>.allocate(capacity: sampleSize)
            let zs = UnsafeMutablePointer<Float>.allocate(capacity: sampleSize)
            defer { boards.deallocate(); moves.deallocate(); zs.deallocate() }
            let ok = replayBuffer.sample(
                count: sampleSize,
                intoBoards: boards,
                moves: moves,
                zs: zs
            )
            guard ok else { return nil }
            return Sampled(
                boards: Array(UnsafeBufferPointer(start: boards, count: total)),
                count: sampleSize
            )
        }
        guard let sampled else { return nil }

        // Forward-only pass. Returns raw logits (not softmaxed) in
        // position-major layout.
        //
        // When an inference network is provided, mirror the trainer's
        // current weights into it first (same pattern candidate-test
        // probes use — see `fireCandidateProbeIfNeeded`). The forward
        // pass then runs on the inference-mode network, which does
        // NOT append running-stat assign ops. Without this redirect,
        // every probe call would subtly mutate the trainer's own BN
        // running statistics via the training-mode graph's assigns,
        // and multiple probe callers firing at different cadences
        // (STATS logger 60 s, collapse detector 15 s) compound into a
        // stall where SGD batches see a BN distribution that has
        // drifted away from the one they're trying to normalize —
        // the policy head's legal-mass signal flatlines near 1.0.
        // `nonisolated(unsafe)` so the `var` can be mutated from
        // inside the `@Sendable` consume closure. Safe because the
        // await suspends this task for the closure window.
        nonisolated(unsafe) var policy: [Float] = []
        if let inferenceNetwork {
            let weights = try await network.exportWeights()
            try await inferenceNetwork.loadWeights(weights)
            try await inferenceNetwork.evaluateBatched(
                batchBoards: sampled.boards,
                count: sampled.count
            ) { policyBuf, _, _ in
                policy = Array(policyBuf)
            }
        } else {
            try await network.evaluateBatched(
                batchBoards: sampled.boards,
                count: sampled.count
            ) { policyBuf, _, _ in
                policy = Array(policyBuf)
            }
        }

        let floatsPerBoard = arch.inputPlanes * ChessNetwork.boardSize * ChessNetwork.boardSize
        let policySize = ChessNetwork.policySize

        var legalMassSum: Double = 0
        var top1LegalCount: Int = 0
        var positionsWithLegal: Int = 0
        // Sum of per-position legal-masked Shannon entropies (in nats).
        // Distinct from the full-policy `pEnt`: it's computed over the
        // legal-only renormalized softmax, so a high value means
        // "policy is diffuse across legal moves" (early-training,
        // healthy) and a low value means "policy is concentrating
        // among legal moves" (mid-training, healthy goal). When the
        // network has placed essentially all mass on illegal cells,
        // legalEntropy still reads a finite value because we
        // renormalize — but the legalMass denominator is tiny, so
        // pEntLegal alone shouldn't be treated as a collapse signal;
        // pair it with legalMass to interpret.
        var legalEntropySum: Double = 0

        // CPU decode + softmax + mask on legal indices.
        // Pre-allocated `expScratch` (policySize floats) is reused per
        // position to hold the exp(logit - max) values, fed to vDSP
        // for the sum/legal-sum and to the entropy loop for legal-cell
        // probabilities. Max/argmax via `vDSP_maxvi`, exp via
        // `vvexpf`, sums via `vDSP_sve`.
        var expScratch = [Float](repeating: 0, count: policySize)
        sampled.boards.withUnsafeBufferPointer { boardsBuf in
            guard let boardsBase = boardsBuf.baseAddress else { return }
            policy.withUnsafeBufferPointer { policyBuf in
                guard let policyBase = policyBuf.baseAddress else { return }
                expScratch.withUnsafeMutableBufferPointer { eBuf in
                    guard let eBase = eBuf.baseAddress else { return }
                    let policyLen = vDSP_Length(policySize)
                    for pos in 0..<sampled.count {
                        let boardPtr = boardsBase.advanced(by: pos * floatsPerBoard)
                        let state = BoardEncoder.decodeSynthetic(from: boardPtr)
                        let legalMoves = MoveGenerator.legalMoves(for: state)
                        guard !legalMoves.isEmpty else { continue }
                        positionsWithLegal += 1

                        let policyRow = policyBase.advanced(by: pos * policySize)

                        // Max + argmax in one pass.
                        var maxLogit: Float = 0
                        var argmaxIdx: vDSP_Length = 0
                        vDSP_maxvi(policyRow, 1, &maxLogit, &argmaxIdx, policyLen)
                        let argmax = Int(argmaxIdx)

                        // expScratch[i] = exp(policyRow[i] - maxLogit)
                        var negMax = -maxLogit
                        vDSP_vsadd(policyRow, 1, &negMax, eBase, 1, policyLen)
                        var expCount = Int32(policySize)
                        vvexpf(eBase, eBase, &expCount)

                        var expSumF: Float = 0
                        vDSP_sve(eBase, 1, &expSumF, policyLen)
                        let expSum: Double = Double(expSumF)

                        // Sum softmax mass over the legal set, using
                        // already-computed exp values in expScratch.
                        var legalExpSum: Double = 0
                        var legalIndexSet = Set<Int>()
                        legalIndexSet.reserveCapacity(legalMoves.count)
                        for move in legalMoves {
                            let idx = PolicyEncoding.policyIndex(move, currentPlayer: .white)
                            guard idx >= 0, idx < policySize else { continue }
                            if legalIndexSet.insert(idx).inserted {
                                legalExpSum += Double(eBase[idx])
                            }
                        }
                        let legalMass = expSum > 0 ? legalExpSum / expSum : 0
                        legalMassSum += legalMass
                        if legalIndexSet.contains(argmax) {
                            top1LegalCount += 1
                        }

                        // Legal-masked Shannon entropy. Renormalize
                        // the legal-only softmax mass to sum to 1 by
                        // dividing each legal-cell exp by
                        // `legalExpSum`, then compute -Σ p · log p in
                        // nats. Skip when legalExpSum is zero (network
                        // has no probability on any legal cell — rare
                        // numerical edge case).
                        if legalExpSum > 0 {
                            var ent: Double = 0
                            for idx in legalIndexSet {
                                let pUn = Double(eBase[idx])
                                let p = pUn / legalExpSum
                                if p > 0 { ent -= p * log(p) }
                            }
                            legalEntropySum += ent
                        }
                    }
                }
            }
        }

        guard positionsWithLegal > 0 else { return nil }
        return LegalMassSnapshot(
            sampleSize: positionsWithLegal,
            legalMass: legalMassSum / Double(positionsWithLegal),
            top1LegalFraction: Double(top1LegalCount) / Double(positionsWithLegal),
            legalEntropy: legalEntropySum / Double(positionsWithLegal)
        )
    }

    /// Result of `legalMassSnapshot`: batch-averaged softmax mass on
    /// the legal move set and batch fraction where the full-policy
    /// argmax corresponds to a legal move.
    struct LegalMassSnapshot: Sendable {
        let sampleSize: Int
        /// Batch-mean softmax probability mass placed on legal cells.
        /// Range [0, 1]. `legalMoves.count / policySize` at random init
        /// (~0.006 with ~30 legal moves), rising toward 1.0 as the
        /// policy sharpens on the rules.
        let legalMass: Double
        /// Fraction of positions where the full-4864-way argmax
        /// corresponds to a legal move. Rank-based sanity signal.
        let top1LegalFraction: Double
        /// Batch-mean Shannon entropy (in nats) of the legal-only
        /// renormalized softmax. log(N_legal) at random init for a
        /// position with N_legal legal moves (~3.4 nats for 30 legal
        /// moves), shrinking toward 0 as the policy concentrates on
        /// preferred legal moves. Distinguishes "diffuse across
        /// legal moves" (early-training, fine) from "concentrating
        /// onto a single legal move" (mid-training, the goal) — the
        /// full-policy `pEnt` cannot make this distinction because
        /// it conflates legal vs illegal mass.
        let legalEntropy: Double
    }

    private func ensureReplayBatchCapacity(_ needed: Int) {
        guard needed > replayBatchCapacity else { return }

        if let ptr = replayBatchBoards {
            ptr.deinitialize(count: replayBatchCapacity * arch.inputPlanes * ChessNetwork.boardSize * ChessNetwork.boardSize)
            ptr.deallocate()
        }
        if let ptr = replayBatchMoves {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchZs {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchPolicyCredits {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchLegalMasks {                              // <-- add
            ptr.deinitialize(count: replayBatchCapacity * ChessNetwork.policySize)
            ptr.deallocate()
        }

        if let ptr = replayBatchPlies {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchGameLengths {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchTaus {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchHashes {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchWorkerGameIds {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }
        if let ptr = replayBatchMaterialCounts {
            ptr.deinitialize(count: replayBatchCapacity)
            ptr.deallocate()
        }

        let floatsPerBoard = arch.inputPlanes * ChessNetwork.boardSize * ChessNetwork.boardSize
        let boardSlots = needed * floatsPerBoard
        let newBoards = UnsafeMutablePointer<Float>.allocate(capacity: boardSlots)
        newBoards.initialize(repeating: 0, count: boardSlots)
        replayBatchBoards = newBoards

        let newMoves = UnsafeMutablePointer<Int32>.allocate(capacity: needed)
        newMoves.initialize(repeating: 0, count: needed)
        replayBatchMoves = newMoves

        let newZs = UnsafeMutablePointer<Float>.allocate(capacity: needed)
        newZs.initialize(repeating: 0, count: needed)
        replayBatchZs = newZs

        let newPolicyCredits = UnsafeMutablePointer<Float>.allocate(capacity: needed)
        newPolicyCredits.initialize(repeating: ReplayBuffer.policyCreditNotComputed, count: needed)
        replayBatchPolicyCredits = newPolicyCredits

        let maskFloats = needed * ChessNetwork.policySize                 // <-- add
        let newMasks = UnsafeMutablePointer<Float>.allocate(capacity: maskFloats)
        newMasks.initialize(repeating: 0, count: maskFloats)
        replayBatchLegalMasks = newMasks

        let newPlies = UnsafeMutablePointer<UInt16>.allocate(capacity: needed)
        newPlies.initialize(repeating: 0, count: needed)
        replayBatchPlies = newPlies

        let newGameLengths = UnsafeMutablePointer<UInt16>.allocate(capacity: needed)
        newGameLengths.initialize(repeating: 0, count: needed)
        replayBatchGameLengths = newGameLengths

        let newTaus = UnsafeMutablePointer<Float>.allocate(capacity: needed)
        newTaus.initialize(repeating: 0, count: needed)
        replayBatchTaus = newTaus

        let newHashes = UnsafeMutablePointer<UInt64>.allocate(capacity: needed)
        newHashes.initialize(repeating: 0, count: needed)
        replayBatchHashes = newHashes

        let newWorkerGameIds = UnsafeMutablePointer<UInt32>.allocate(capacity: needed)
        newWorkerGameIds.initialize(repeating: 0, count: needed)
        replayBatchWorkerGameIds = newWorkerGameIds

        let newMaterialCounts = UnsafeMutablePointer<UInt8>.allocate(capacity: needed)
        newMaterialCounts.initialize(repeating: 0, count: needed)
        replayBatchMaterialCounts = newMaterialCounts

        replayBatchCapacity = needed
    }

    // MARK: - Trainer State Persistence (weights + BN running stats + momentum velocity)
    //
    // The trainer's persistent state for a session save is:
    //   - all `network.trainableVariables` weights
    //   - all `network.bnRunningStatsVariables` running stats
    //   - all `velocityVariables` (one per trainable, momentum velocity)
    //
    // Saved as a single flat `[[Float]]` of length
    //   trainables.count + bnRunningStats.count + velocityVariables.count
    // ordered exactly as listed above. The file format
    // (`ModelCheckpointFile` v2) records this as the same flat tensor
    // list — no schema change beyond version bump.
    //
    // Thread-safety: every read and write of trainer state runs on
    // `executionQueue`, where SGD steps run and `internalResetNetwork`
    // replaces the variables, so each graph.run falls between whole steps.
    // The export reads base weights and velocity in ONE turn
    // (`exportTrainerWeights`), so they describe the same step. A load is
    // several turns (masters, working weights on the network's queue,
    // velocity), so callers still pause training around a load — a step
    // between those turns would train on half-loaded state — and pause it
    // around a save so the step counters, replay buffer and champion the
    // save records beside the weights don't move either.

    /// Total expected weight count for a v2 trainer state.
    private var trainerWeightCountV2: Int {
        network.trainableVariables.count + network.bnRunningStatsVariables.count + velocityVariables.count
    }

    /// Total expected weight count for base network state: trainables
    /// plus BN running stats, with no optimizer velocity.
    private var trainerWeightCountV1: Int {
        network.trainableVariables.count + network.bnRunningStatsVariables.count
    }

    /// Read all trainer state (weights + bn + velocities) into a flat
    /// `[[Float]]` array suitable for `ModelCheckpointFile.weights`.
    /// Caller MUST have paused training (and ideally self-play) before
    /// calling. See class comment for thread-safety contract. Every part is
    /// read through a load-gated reader, so a trainer built for loaded
    /// weights throws `weightsNotLoaded` until its load.
    func exportTrainerWeights() async throws -> [[Float]] {
        // One turn of `executionQueue`: base and velocity describe the same
        // step, and `masterVariables` / `network` are read on the queue that
        // replaces them. The working-weight export waits on the network's
        // queue from here, the same edge `exportWeightsWithCompletedSteps`
        // uses (nothing on that queue ever waits on this one).
        try await enqueue { [self] in
            // Base portion: under the canonical mixed-precision path emit the
            // fp32 *masters* (full precision — that's the whole point of
            // persisting them) in place of the bf16 working weights; they're
            // parallel to `trainableVariables + bnRunningStatsVariables`, so
            // the count and on-disk layout are identical to the bf16-native
            // export. Under `.float32` there are no masters, so the working
            // weights are the full-precision values.
            let baseWeights: [[Float]] = masterVariables.isEmpty
                ? try network.exportWeightsBlocking()
                : try internalReadMasterValues()
            return baseWeights + (try internalReadVelocityValues())
        }
    }

    /// Load exact trainer state (weights + bn + velocities) from a
    /// flat `[[Float]]` array previously produced by
    /// `exportTrainerWeights()`.
    /// Caller MUST have paused training before calling.
    ///
    /// `weights` may carry either velocity layout (`TrainerVelocityLayout`,
    /// identified by its tensor count): a state saved under the other
    /// `engram_table_update` mode is converted to this trainer's — the
    /// tables' velocity dropped (into `touched_rows`) or started at zero
    /// (into `dense`), each logged — the faithful translation of the same
    /// optimizer state (`TrainerVelocityLayout.converted`).
    func loadTrainerWeights(_ weights: [[Float]]) async throws {
        noteWeightsReplaced()
        let v1Count = trainerWeightCountV1
        let targetLayout = velocityLayout
        let sourceLayout: TrainerVelocityLayout
        do {
            guard let layout = try TrainerVelocityLayout(trainerTensorCount: weights.count, architecture: arch) else {
                throw ChessTrainerError.trainerWeightCountMismatch(
                    expected: "\(trainerWeightCountV2) (full trainer state: \(v1Count) base + \(velocityVariables.count) velocity)",
                    got: weights.count)
            }
            sourceLayout = layout
        } catch let error as TrainerVelocityLayout.LayoutError {
            throw ChessTrainerError.trainerWeightCountMismatch(
                expected: "\(trainerWeightCountV2) (full trainer state: \(v1Count) base + \(velocityVariables.count) velocity): \(error)",
                got: weights.count)
        }

        let baseWeights = Array(weights.prefix(v1Count))
        let velocityWeights = try sourceLayout.converted(
            Array(weights.suffix(weights.count - v1Count)), to: targetLayout, architecture: arch)
        if sourceLayout != targetLayout {
            switch targetLayout {
            case .everyTrainableExceptEngramTables:
                SessionLogger.shared.log(
                    "[PARAM] engram table velocity: dropped (the trainer state has table velocity; this trainer is "
                    + "built for \(engramTableOptimizer.logFields), which keeps none)")
            case .everyTrainable:
                SessionLogger.shared.log(
                    "[PARAM] engram table velocity: starts at zero (the trainer state was saved without table "
                    + "momentum, which keeps none; this trainer is built for \(engramTableOptimizer.logFields))")
            }
        }
        // The base portion is the fp32 masters under the mixed-precision path.
        // Restore them, then load the bf16 working weights as the rounded
        // masters (`loadWeights` narrows fp32→bf16), so the working/master
        // invariant holds without a separate master→working sync. Under
        // `.float32` (no masters) this is just the working-weight load.
        if !masterVariables.isEmpty {
            try await writeMasterValues(baseWeights)
        }
        try await network.loadWeights(baseWeights)
        try await writeVelocityValues(velocityWeights)
    }

    /// Initialize a trainer from base/champion network weights and
    /// intentionally discard optimizer velocity. This is for fresh
    /// forks and explicit reset-from-champion flows only; session
    /// resume must use `loadTrainerWeights(_:)` so missing velocity
    /// fails loudly instead of being invented as zero.
    func loadBaseWeightsResetVelocity(_ weights: [[Float]]) async throws {
        noteWeightsReplaced()
        let expected = trainerWeightCountV1
        guard weights.count == expected else {
            throw ChessTrainerError.trainerWeightCountMismatch(
                expected: "\(expected) (base network state)",
                got: weights.count
            )
        }
        try await network.loadWeights(weights)
        // Seed the fp32 masters directly from the loaded values, not by
        // re-deriving from the bf16-rounded working copy — lossless, so any
        // fp32 precision in `weights` survives (for a bf16 champion fork the
        // input is already bf16-aligned, so it's identical). The working copy
        // is the bf16-rounded `weights`; the master is `weights` exactly.
        // No-op under `.float32` (no masters).
        if !masterVariables.isEmpty {
            try await writeMasterValues(weights)
        }
        try await resetVelocitiesToZero()
        // A branch: new weights and zero velocity start a new trajectory, so
        // the previous one's gradient norms are not this run's reference.
        try await enqueue { self.gradNormHistory = GradientNormHistory() }
    }

    /// Overwrite all velocity buffers with zeros. Retained as an
    /// escape hatch for callers that explicitly want to discard
    /// momentum (e.g. tests). Promotion no longer uses this path —
    /// it now snapshots velocity at arena-start and restores that
    /// snapshot on promotion (`exportVelocitySnapshot()` /
    /// `loadVelocitySnapshot(_:)`), which keeps the optimizer's
    /// accumulated gradient signal aligned with the validated
    /// candidate weights instead of throwing it away.
    func resetVelocitiesToZero() async throws {
        // Build a zeros payload sized per velocity tensor.
        var zeroed: [[Float]] = []
        zeroed.reserveCapacity(velocityVariables.count)
        for v in velocityVariables {
            let count = try ChessNetwork.elementCount(of: v)
            zeroed.append([Float](repeating: 0, count: count))
        }
        try await writeVelocityValues(zeroed)
    }

    /// Read the optimizer's per-trainable velocity buffers into a flat
    /// `[[Float]]` (one sub-array per trainable variable, parallel to
    /// `network.trainableVariables`). Used at arena start to snapshot
    /// the velocity that built the candidate weights, then restored
    /// on promotion via `loadVelocitySnapshot(_:)`. The readback runs on
    /// `executionQueue`, between SGD steps; the arena pauses training
    /// anyway, so the snapshot matches the candidate it exported. Throws
    /// `weightsNotLoaded` for a trainer built for loaded weights until its
    /// load.
    func exportVelocitySnapshot() async throws -> [[Float]] {
        try await readVelocityValues()
    }

    /// Overwrite all velocity buffers from a previously-captured
    /// snapshot produced by `exportVelocitySnapshot()`. Caller must
    /// have paused training. Throws if the snapshot's per-tensor
    /// element counts don't match the current trainer's velocity
    /// shapes — protects against loading a snapshot taken from a
    /// trainer with a different architecture.
    func loadVelocitySnapshot(_ snapshot: [[Float]]) async throws {
        try await writeVelocityValues(snapshot)
    }

    /// Read current velocity values via a single graph.run targeting all
    /// velocity variables. Runs on `executionQueue`, between SGD steps; a
    /// caller pairing it with reads in other turns pauses training.
    private func readVelocityValues() async throws -> [[Float]] {
        try await enqueue { [self] in try internalReadVelocityValues() }
    }

    /// Body of `readVelocityValues`; must run on `executionQueue`, where
    /// `internalResetNetwork` replaces `velocityVariables` and `network`.
    private func internalReadVelocityValues() throws -> [[Float]] {
        guard !velocityVariables.isEmpty else { return [] }
        // A trainer built for loaded weights holds zero velocity
        // until its load; refuse to export it as trained state.
        try network.requireLoadedWeights("readVelocityValues")
        return try autoreleasepool {
            let results = try GPUSubmission.runGraph(
                network.graph,
                on: network.commandQueue,
                feeds: network.dummyInputFeeds,
                targetTensors: velocityVariables,
                targetOperations: nil,
                stage: .velocityRead,
                work: .notPerPosition
            )
            var out: [[Float]] = []
            out.reserveCapacity(velocityVariables.count)
            for v in velocityVariables {
                guard let data = results[v] else {
                    throw ChessTrainerError.velocityReadbackMissing(v.operation.name)
                }
                let count = try ChessNetwork.elementCount(of: v)
                // Velocity is fp32 (canonical mixed-precision path).
                out.append(ChessNetwork.readFloatsFP32(from: data, count: count))
            }
            return out
        }
    }

    /// Write velocity values via a single graph.run that drives all
    /// velocity-load assign ops. Internal helper for both
    /// `loadTrainerWeights` and `resetVelocitiesToZero`. Caller must
    /// have paused training.
    private func writeVelocityValues(_ weights: [[Float]]) async throws {
        guard weights.count == velocityVariables.count else {
            throw ChessTrainerError.trainerWeightCountMismatch(
                expected: "\(velocityVariables.count) velocity tensors",
                got: weights.count
            )
        }
        // Validate sizes up-front so a mismatch fails before we start
        // writing into shared NDArrays.
        for (i, v) in velocityVariables.enumerated() {
            let expected = try ChessNetwork.elementCount(of: v)
            guard weights[i].count == expected else {
                throw ChessTrainerError.trainerWeightCountMismatch(
                    expected: "velocity[\(i)] (\(v.operation.name)): \(expected) floats",
                    got: weights[i].count
                )
            }
        }
        return try await withCheckedThrowingContinuation { continuation in
            executionQueue.async { [self] in
                do {
                    try autoreleasepool {
                        var feeds = network.dummyInputFeeds
                        feeds.reserveCapacity(velocityVariables.count + network.dummyInputFeeds.count)
                        for i in 0..<velocityVariables.count {
                            // Velocity is fp32 (canonical mixed-precision path).
                            feeds[velocityLoadPlaceholders[i]] = velocityLoadStaging[i].feed {
                                ChessNetwork.writeFloatsFP32(weights[i], into: $0)
                            }
                        }
                        // graph.run requires at least one target tensor.
                        // Use the first velocity variable as a dummy read —
                        // its post-assign value is whatever we just wrote,
                        // which we discard. A missing entry in the result
                        // dict is MPSGraph's CPU-side signal of a failed
                        // GPU run; surface it as a thrown error so a
                        // poisoned velocity load can't pass silently.
                        let results = try GPUSubmission.runGraph(
                            network.graph,
                            on: network.commandQueue,
                            feeds: feeds,
                            targetTensors: [velocityVariables[0]],
                            targetOperations: velocityLoadAssignOps,
                            stage: .velocityWrite,
                            work: .notPerPosition
                        )
                        guard results[velocityVariables[0]] != nil else {
                            throw ChessTrainerError.velocityLoadGraphFailed(
                                velocityVariables[0].operation.name
                            )
                        }
                    }
                    continuation.resume(returning: ())
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    /// Read the fp32 master values (weights + running stats), parallel to
    /// `trainableVariables + bnRunningStatsVariables`. Empty under `.float32`
    /// (no masters). Runs on `executionQueue`, between SGD steps; a caller
    /// pairing it with reads in other turns (or the network-queue working
    /// export) pauses training — `exportAnalysisState()` reads them in one.
    /// Internal (not private) so the macOS-27 NaN-isolation tests can compare
    /// master-vs-working weight norms to localize the bf16 divergence.
    func readMasterValues() async throws -> [[Float]] {
        try await enqueue { [self] in try internalReadMasterValues() }
    }

    /// Body of `readMasterValues`; must run on `executionQueue`, where
    /// `internalResetNetwork` replaces `masterVariables` and `network`.
    private func internalReadMasterValues() throws -> [[Float]] {
        guard !masterVariables.isEmpty else { return [] }
        // A trainer built for loaded weights holds zero masters
        // until its load; `exportTrainerWeights` would otherwise
        // hand them to a save as the trained weights.
        try network.requireLoadedWeights("readMasterValues")
        return try autoreleasepool {
            let results = try GPUSubmission.runGraph(
                network.graph,
                on: network.commandQueue,
                feeds: network.dummyInputFeeds,
                targetTensors: masterVariables,
                targetOperations: nil,
                stage: .masterRead,
                work: .notPerPosition
            )
            var out: [[Float]] = []
            out.reserveCapacity(masterVariables.count)
            for v in masterVariables {
                guard let data = results[v] else {
                    throw ChessTrainerError.velocityReadbackMissing(v.operation.name)
                }
                let count = try ChessNetwork.elementCount(of: v)
                out.append(ChessNetwork.readFloatsFP32(from: data, count: count))
            }
            return out
        }
    }

    /// Write fp32 master values via the master-load assign ops. Caller must
    /// have paused training. After this, sync the working weights with
    /// `syncWorkingFromMasters` is NOT needed — `loadTrainerWeights` loads the
    /// base working weights separately; this only restores the masters.
    private func writeMasterValues(_ weights: [[Float]]) async throws {
        guard weights.count == masterVariables.count else {
            throw ChessTrainerError.trainerWeightCountMismatch(
                expected: "\(masterVariables.count) master tensors",
                got: weights.count
            )
        }
        for (i, v) in masterVariables.enumerated() {
            let expected = try ChessNetwork.elementCount(of: v)
            guard weights[i].count == expected else {
                throw ChessTrainerError.trainerWeightCountMismatch(
                    expected: "master[\(i)] (\(v.operation.name)): \(expected) floats",
                    got: weights[i].count
                )
            }
        }
        return try await withCheckedThrowingContinuation { continuation in
            executionQueue.async { [self] in
                do {
                    try autoreleasepool {
                        var feeds = network.dummyInputFeeds
                        feeds.reserveCapacity(masterVariables.count + network.dummyInputFeeds.count)
                        for i in 0..<masterVariables.count {
                            feeds[masterLoadPlaceholders[i]] = masterLoadStaging[i].feed {
                                ChessNetwork.writeFloatsFP32(weights[i], into: $0)
                            }
                        }
                        let results = try GPUSubmission.runGraph(
                            network.graph,
                            on: network.commandQueue,
                            feeds: feeds,
                            targetTensors: [masterVariables[0]],
                            targetOperations: masterLoadAssignOps,
                            stage: .masterWrite,
                            work: .notPerPosition
                        )
                        guard results[masterVariables[0]] != nil else {
                            throw ChessTrainerError.velocityLoadGraphFailed(masterVariables[0].operation.name)
                        }
                    }
                    continuation.resume(returning: ())
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    // MARK: - Layer-health live readback

    /// What the live `[LAYER-HEALTH]` tier reads: the named tensors and the
    /// completed-step count they describe, captured together on the trainer
    /// queue so the step label can never drift from the values.
    struct LayerHealthLiveState: Sendable {
        /// `LayerHealth.liveStateTensorNames(for:)` → values.
        let tensors: [String: [Float]]
        let completedTrainSteps: Int
    }

    /// Read every BN site's γ/β/running stats and every ReZero α — the live
    /// layer-health tier's input, a few KB — in one `graph.run`.
    ///
    /// Runs on `executionQueue`, the same serial queue every SGD step runs
    /// on (and waits for its GPU work to complete on), so the read always
    /// lands BETWEEN steps and can never observe a half-applied update — the
    /// exportWeights/SGD race this project has already been bitten by. Unlike
    /// `exportTrainerWeights`, the caller does NOT need to pause training.
    ///
    /// Source: the fp32 masters under the mixed-precision path (the
    /// authoritative values `exportTrainerWeights` persists, and where the
    /// running-stat EMA accumulates), else the working variables.
    func readLayerHealthLiveState() async throws -> LayerHealthLiveState {
        let names = LayerHealth.liveStateTensorNames(for: arch)
        return try await enqueue { [self] in
            try autoreleasepool {
                try internalReadLayerHealthLiveState(names: names)
            }
        }
    }

    /// The step line's read of the Engram tables and projections
    /// (`buildEngramTableStateTensors`) with the trainer's completed-step
    /// clock read in the same queue turn: each head's row-norm distribution
    /// and the projections' norms, per branch. Empty without Engram.
    ///
    /// Same pattern as `readTrainableVelocity`: enqueued on `executionQueue`
    /// between SGD steps, one `graph.run` fed the dummy inference input whose
    /// targets are only the reductions — no operation is targeted, so nothing
    /// is assigned, no dropout op is encoded and no trainer, optimizer, buffer
    /// or RNG state changes (probe isolation). The row norms come back as one
    /// fp32 vector per head (4 MiB at 2²⁰ rows) and are summarized here, on
    /// the queue (one vDSP sort per head), never inside a task.
    func readEngramTableState() async throws -> (states: [EngramBranchTableState], completedTrainSteps: Int) {
        try await enqueue { [self] in
            try autoreleasepool {
                try internalReadEngramTableState()
            }
        }
    }

    /// One step line's Engram cut (`readEngramStepLineCut`).
    struct EngramStepLineCut: Sendable {
        let completedTrainSteps: Int
        let windows: [EngramBranchWindowReading]
        /// The table read, or why it failed (the line then prints `--` for
        /// the norms; the window readings stand).
        let tables: Result<[EngramBranchTableState], Error>
    }

    /// The step line's whole Engram read in one turn of `executionQueue`:
    /// drain the telemetry window, read the tables and projections, and the
    /// completed-step clock. Every SGD step's update and its telemetry
    /// landing are one queue turn, so the window holds exactly the steps
    /// whose updates the tables show, and the clock names the last of them.
    /// nil without Engram, and nil when `onlyIfStepsLanded` and no step
    /// landed since the previous drain (a final flush after a step line
    /// that already covered the last step reads nothing).
    ///
    /// `dynamicsSample` is the `[DYNAMICS]` sample the same step line drained
    /// (nil when it had none): the tables' gradient share is read from it, so
    /// the line's two readings describe one step.
    func readEngramStepLineCut(onlyIfStepsLanded: Bool, dynamicsSample: TrainingDynamicsSample?) async -> EngramStepLineCut? {
        guard let telemetry = engramTelemetry else { return nil }
        return await withCheckedContinuation { (continuation: CheckedContinuation<EngramStepLineCut?, Never>) in
            executionQueue.async { [self] in
                guard !onlyIfStepsLanded || telemetry.landedStepsSinceDrain > 0 else {
                    continuation.resume(returning: nil)
                    return
                }
                let windows = telemetry.drain(gradientSample: dynamicsSample)
                let tables = Result { try autoreleasepool { try internalReadEngramTableState().states } }
                continuation.resume(returning: EngramStepLineCut(
                    completedTrainSteps: _completedTrainSteps.value, windows: windows, tables: tables))
            }
        }
    }

    private func internalReadEngramTableState() throws -> (states: [EngramBranchTableState], completedTrainSteps: Int) {
        let groups = engramTableStateTensors
        guard !groups.isEmpty else { return ([], _completedTrainSteps.value) }
        // A trainer built for loaded weights holds zeros until its load,
        // which would read as tables that never started.
        try network.requireLoadedWeights("readEngramTableState")
        let targets = groups.flatMap { group in
            group.rowNorms + [group.valueNorm] + (group.keyNorm.map { [$0] } ?? [])
        }
        let results = try GPUSubmission.runGraph(
            network.graph,
            on: network.commandQueue,
            feeds: network.dummyInputFeeds,
            targetTensors: targets,
            targetOperations: nil,
            stage: .engramTableStateRead,
            work: .notPerPosition
        )
        func read(_ tensor: MPSGraphTensor) throws -> [Float] {
            guard let data = results[tensor] else {
                throw ChessTrainerError.engramTableStateReadbackMissing(tensor.operation.name)
            }
            return ChessNetwork.readFloatsFP32(from: data, count: try ChessNetwork.elementCount(of: tensor))
        }
        func scalar(_ tensor: MPSGraphTensor) throws -> Double {
            guard let value = try read(tensor).first else {
                throw ChessTrainerError.engramTableStateReadbackMissing(tensor.operation.name)
            }
            return Double(value)
        }
        let states = try groups.map { group in
            EngramBranchTableState(
                branch: group.branch,
                heads: try group.rowNorms.map { EngramRowNormSummary.summarize(try read($0)) },
                valueWeightNorm: try scalar(group.valueNorm),
                keyWeightNorm: try group.keyNorm.map(scalar))
        }
        return (states, _completedTrainSteps.value)
    }

    /// Read one trainable tensor's optimizer velocity, with the trainer's
    /// completed-step clock read in the same queue turn — the training-health
    /// monitor's dedicated value-FC1 read (`value.fc1.weight`, alarms plan
    /// D6, every 1,000 trainer steps where no save's checkpoint pass covers
    /// the interval).
    ///
    /// Same pattern as `readLayerHealthLiveState`: enqueued on
    /// `executionQueue`, the queue every SGD step runs on, so it lands
    /// between steps and never observes a half-applied update, and the
    /// caller does not pause training. One `graph.run` whose only target is
    /// that velocity variable, fed the dummy inference input: no operation
    /// is targeted, so nothing is assigned, no dropout op is encoded (no
    /// RNG advance) and the weights, velocity, BN statistics and replay
    /// buffer are untouched (probe isolation; pinned by
    /// `ValueFC1VelocityReadTests`). Velocity is fp32 on every path.
    func readTrainableVelocity(named name: String) async throws -> (velocity: [Float], completedTrainSteps: Int) {
        let trainableNames = arch.trainableTensorPlan().map(\.name)
        guard let index = trainableNames.firstIndex(of: name) else {
            throw ChessTrainerError.layerHealthTensorNotInPlan(name)
        }
        return try await enqueue { [self] in
            try autoreleasepool {
                // A trainer built for loaded weights holds zero velocity
                // until its load, which would read as every unit dead.
                try network.requireLoadedWeights("readTrainableVelocity")
                // `velocityVariables` is one per trainable the layout keeps a
                // velocity for, in `trainableTensorPlan()` order (the order
                // the saved velocity tensors are named in).
                let velocityIndices = velocityLayout.velocityTrainableIndices(arch)
                guard velocityVariables.count == velocityIndices.count else {
                    throw ChessTrainerError.trainerWeightCountMismatch(
                        expected: "\(velocityIndices.count) velocity variables (\(velocityLayout.logToken))",
                        got: velocityVariables.count)
                }
                guard let position = velocityIndices.firstIndex(of: index) else {
                    throw ChessTrainerError.velocityReadbackMissing("\(name) (no velocity under \(velocityLayout.logToken))")
                }
                let variable = velocityVariables[position]
                let results = try GPUSubmission.runGraph(
                    network.graph,
                    on: network.commandQueue,
                    feeds: network.dummyInputFeeds,
                    targetTensors: [variable],
                    targetOperations: nil,
                    stage: .trainableVelocityRead,
                    work: .notPerPosition
                )
                guard let data = results[variable] else {
                    throw ChessTrainerError.velocityReadbackMissing(variable.operation.name)
                }
                let count = try ChessNetwork.elementCount(of: variable)
                return (ChessNetwork.readFloatsFP32(from: data, count: count), _completedTrainSteps.value)
            }
        }
    }

    /// Body of `readLayerHealthLiveState`; must run on `executionQueue`.
    /// Refuses a trainer still waiting for its weight load, whose zero-filled
    /// variables would read as every channel dead.
    private func internalReadLayerHealthLiveState(names: [String]) throws -> LayerHealthLiveState {
        try network.requireLoadedWeights("readLayerHealthLiveState")
        let plan = arch.weightTensorPlan()
        let persistent = network.trainableVariables + network.bnRunningStatsVariables
        guard persistent.count == plan.count else {
            throw ChessTrainerError.trainerWeightCountMismatch(
                expected: "\(plan.count) persistent variables (weightTensorPlan)", got: persistent.count)
        }
        let readsMasters = !masterVariables.isEmpty
        let sources = readsMasters ? masterVariables : persistent
        guard sources.count == plan.count else {
            throw ChessTrainerError.trainerWeightCountMismatch(
                expected: "\(plan.count) fp32 masters (weightTensorPlan)", got: sources.count)
        }
        var planIndexByName: [String: Int] = [:]
        planIndexByName.reserveCapacity(plan.count)
        for (index, spec) in plan.enumerated() {
            planIndexByName[spec.name] = index
        }
        var targets: [MPSGraphTensor] = []
        targets.reserveCapacity(names.count)
        for name in names {
            guard let index = planIndexByName[name] else {
                throw ChessTrainerError.layerHealthTensorNotInPlan(name)
            }
            targets.append(sources[index])
        }
        let results = try GPUSubmission.runGraph(
            network.graph,
            on: network.commandQueue,
            feeds: network.dummyInputFeeds,
            targetTensors: targets,
            targetOperations: nil,
            stage: .layerHealthRead,
            work: .notPerPosition
        )
        var tensors: [String: [Float]] = [:]
        tensors.reserveCapacity(names.count)
        for (name, variable) in zip(names, targets) {
            guard let data = results[variable] else {
                throw ChessTrainerError.layerHealthReadbackMissing(variable.operation.name)
            }
            let count = try ChessNetwork.elementCount(of: variable)
            // Masters are fp32 regardless of the compute dtype; a working
            // variable is read in its own dtype.
            tensors[name] = readsMasters
                ? ChessNetwork.readFloatsFP32(from: data, count: count)
                : ChessNetwork.readFloats(from: data, count: count, dataType: variable.dataType)
        }
        return LayerHealthLiveState(tensors: tensors, completedTrainSteps: _completedTrainSteps.value)
    }

    /// Seed the fp32 masters from the current bf16 working weights/stats
    /// (`master = cast(working, fp32)`). No-op under `.float32`. Run after any
    /// wholesale working-weight replacement (fresh fork / promotion) so the
    /// masters don't keep training from stale values. Caller must have paused
    /// training. (Init uses the synchronous `runSyncMastersAtInit`.)
    func syncMastersFromWorking() async throws {
        guard !syncMastersOps.isEmpty, !masterVariables.isEmpty else { return }
        return try await withCheckedThrowingContinuation { continuation in
            executionQueue.async { [self] in
                do {
                    try autoreleasepool {
                        let results = try GPUSubmission.runGraph(
                            network.graph,
                            on: network.commandQueue,
                            feeds: network.dummyInputFeeds,
                            targetTensors: [masterVariables[0]],
                            targetOperations: syncMastersOps,
                            stage: .syncMastersFromWorking,
                            work: .notPerPosition
                        )
                        guard results[masterVariables[0]] != nil else {
                            throw ChessTrainerError.velocityLoadGraphFailed("master_sync")
                        }
                    }
                    continuation.resume(returning: ())
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    /// Run the master-seed ops on the **current** thread (caller owns the
    /// queue): masters are built zero-initialized, so they must equal the
    /// working weights before the first trainStep or the first update would
    /// overwrite the He-init weights with `cast(0 − lr·v)`. No-op under
    /// `.float32`. `init` wraps this in `executionQueue.sync`;
    /// `internalResetNetwork` (already on `executionQueue`) calls it directly.
    private func runSyncMastersOnQueue() throws {
        guard !syncMastersOps.isEmpty, let first = masterVariables.first else { return }
        try autoreleasepool {
            _ = try GPUSubmission.runGraph(
                network.graph,
                on: network.commandQueue,
                feeds: network.dummyInputFeeds,
                targetTensors: [first],
                targetOperations: syncMastersOps,
                stage: .syncMastersFromWorking,
                work: .notPerPosition
            )
        }
    }

    /// Push a new dropout rate into the buffer the training step binds to the
    /// graph's `dropout_rate` placeholder. Stores the clamped value immediately
    /// (so readers see it) and rewrites the buffer asynchronously on
    /// `executionQueue`, serialized behind any in-flight training step. Logs the
    /// application so a mid-run change is visible in the session log next to its
    /// effects.
    ///
    /// This used to run a `graph.run` to assign a graph variable. With the rate
    /// fed per execution there is no graph state to update — only the live
    /// buffer's bytes — so the whole assign/`weightAccessLock` dance is gone.
    /// The `executionQueue` hop remains, and is load-bearing: the training step
    /// binds this exact buffer, so writing it off-queue would race an
    /// encode-in-flight.
    private func pushDropoutRateToGraph(_ rate: Float) {
        let clamped = min(max(rate, 0.0), 0.95)
        _dropoutRate.value = clamped
        // Eligibility gate only. The buffer is a non-Sendable MPS class
        // instance, so it must not be captured into the `@Sendable`
        // `executionQueue.async` closure as a local — the closure re-reads it
        // through `self.network`, the same channel used for
        // `graph`/`commandQueue`. It is a `let` on `ChessNetwork`, so the
        // reference is stable for the network's lifetime.
        guard network.dropoutRateLiveNDArray != nil else {
            SessionLogger.shared.log(
                "[PARAM] dropoutRate set on a network without dropout scaffolding — ignored (inference-mode graph?)"
            )
            return
        }
        executionQueue.async {
            guard let nda = self.network.dropoutRateLiveNDArray else { return }
            var v = clamped
            nda.writeBytes(&v, strideBytes: nil)
            // Names the trainer (its network's command-queue label): a process
            // can hold more than one, and a line from the behavior
            // fingerprint's recipe trainer (which trains at 0.1 by design) must
            // not read as the run's own rate.
            SessionLogger.shared.log(Self.dropoutRateAppliedLogLine(rate: clamped, owner: self.network.gpuOwnerName))
        }
    }

    /// The `[PARAM]` line a dropout-rate push logs once the training graph's
    /// buffer holds the rate.
    static func dropoutRateAppliedLogLine(rate: Float, owner: String) -> String {
        "[PARAM] dropoutRate applied to training graph of \(owner): " + String(format: "%.4f", rate)
    }

    /// Seed the graph's dropout Philox state from the next draw of the run's
    /// `dropout` stream, on the **current** thread (caller owns the queue). The
    /// state variable is built zero-filled; without this the per-block random
    /// draws would all start from the degenerate zero state. No-op on graphs
    /// without dropout scaffolding (inference networks).
    private func runDropoutSeedOnQueue() throws {
        guard network.dropoutRngStateVariable != nil else { return }
        // `randomPhiloxStateTensor(withSeed:)` takes a non-negative `Int`.
        let seed = Int(dropoutStream.next() >> 1)
        let state = try DropoutPhiloxState.derived(
            fromSeed: seed, device: network.metalDevice, commandQueue: network.commandQueue
        )
        try writeDropoutStateOnQueue(state)
    }

    /// Write `state` into the graph's dropout Philox state variable, on the
    /// current thread (caller owns the queue). Same dummy-input feed pattern
    /// as `runSyncMastersOnQueue`, under the network's weight-access lock like
    /// the KL probe's separate advance.
    private func writeDropoutStateOnQueue(_ state: DropoutPhiloxState) throws {
        guard let seedOp = network.dropoutRngSeedOp,
              let stateVar = network.dropoutRngStateVariable,
              let stateFeed = network.dropoutRngStateFeedPlaceholder else {
            throw DropoutPhiloxStateError.noDropoutScaffolding
        }
        network.weightAccessLock.wait()
        defer { network.weightAccessLock.signal() }
        try autoreleasepool {
            _ = try GPUSubmission.runGraph(
                network.graph,
                on: network.commandQueue,
                feeds: network.dummyInputFeeds.merging(
                    [stateFeed: state.tensorData(device: network.metalDevice)]) { _, stateData in stateData },
                targetTensors: [stateVar],
                targetOperations: [seedOp],
                stage: .dropoutStateWrite,
                work: .notPerPosition
            )
        }
    }

    /// Read the graph's dropout Philox state, on the current thread (caller
    /// owns the queue).
    private func readDropoutStateOnQueue() throws -> DropoutPhiloxState {
        guard let stateVar = network.dropoutRngStateVariable else {
            throw DropoutPhiloxStateError.noDropoutScaffolding
        }
        network.weightAccessLock.wait()
        defer { network.weightAccessLock.signal() }
        let result = try autoreleasepool {
            try GPUSubmission.runGraph(
                network.graph,
                on: network.commandQueue,
                feeds: network.dummyInputFeeds,
                targetTensors: [stateVar],
                targetOperations: nil,
                stage: .dropoutStateRead,
                work: .notPerPosition
            )
        }
        guard let data = result[stateVar] else {
            throw DropoutPhiloxStateError.missingResult
        }
        return try DropoutPhiloxState(reading: data)
    }

    /// The dropout Philox state the next training step will start from.
    /// Serialized behind any step in flight on `executionQueue`; for a state
    /// consistent with saved weights the caller pauses training first, as for
    /// `exportTrainerWeights()`.
    func captureDropoutState() async throws -> DropoutPhiloxState {
        try await enqueue { try self.readDropoutStateOnQueue() }
    }

    /// Make `state` the dropout Philox state the next training step starts
    /// from, so the run continues the mask sequence `state` was captured in.
    /// Caller pauses training first.
    func restoreDropoutState(_ state: DropoutPhiloxState) async throws {
        try await enqueue { try self.writeDropoutStateOnQueue(state) }
    }

    /// The gradient-norm history the next real-data step decides its cap
    /// from. Serialized behind any step in flight on `executionQueue`; for a
    /// history consistent with saved weights and clock the caller pauses
    /// training first, as for `captureDropoutState()`.
    func exportGradNormHistory() async throws -> GradientNormHistory {
        try await enqueue { self.gradNormHistory }
    }

    /// Make `history` the one the next real-data step decides its cap from.
    /// It must be empty or end exactly at the trainer's current clock (set
    /// the clock first): a history from another point of the trajectory
    /// would give caps the saved run never fed. Caller pauses training first.
    func restoreGradNormHistory(_ history: GradientNormHistory) async throws {
        try await enqueue {
            let clock = self._completedTrainSteps.value
            try history.checkEnds(atTrainerClock: clock)
            self.gradNormHistory = history
            self._gradNormHistoryRestorePoint.modify { $0 = (generation: $0.generation + 1, trainerStep: clock) }
        }
    }

    /// How many times the history was restored (an exact resume, a
    /// promotion's rewind) and the trainer clock of the latest restore. A
    /// step-line window that has not seen the latest generation restarts at
    /// that clock, so a rewind never drops or repeats a step in
    /// `gNormMax=` / `clips=`.
    var gradNormHistoryRestorePoint: (generation: Int, trainerStep: Int) { _gradNormHistoryRestorePoint.value }
    private let _gradNormHistoryRestorePoint = SyncBox<(generation: Int, trainerStep: Int)>((generation: 0, trainerStep: 0))

    /// Begin a run's dropout mask sequence: `stream` (the run's `dropout`
    /// stream) replaces the trainer's, and its first draw seeds the graph's
    /// Philox state, exactly as a newly built trainer seeds itself. The GUI's
    /// trainer outlives runs — it is built once and reused by every
    /// Play-and-Train run of the launch — so each run start calls this; the
    /// headless runners build their trainer with the run's stream instead.
    /// Caller pauses training first.
    func beginDropoutStream(_ stream: DCMRandom) async throws {
        try await enqueue {
            self.dropoutStream = stream
            try self.runDropoutSeedOnQueue()
        }
    }

    /// The `dropout` stream's position: what the next reseed of the graph's
    /// Philox state (a training-graph rebuild) draws from. Saved with the
    /// trainer state so an exact resume continues the stream, not only the
    /// current mask sequence. Caller pauses training first.
    func dropoutStreamState() async throws -> DCMRandom {
        try await enqueue { self.dropoutStream }
    }

    /// Continue the `dropout` stream from a saved position without reseeding
    /// the graph — the graph's Philox state is restored separately
    /// (`restoreDropoutState`). Caller pauses training first.
    func restoreDropoutStreamState(_ state: DCMRandom) async throws {
        try await enqueue { self.dropoutStream = state }
    }

    /// Suspend until every unit of work already enqueued on `executionQueue` has
    /// finished. The queue is serial and FIFO, so a block appended here cannot
    /// begin until everything submitted before it has completed — which is
    /// exactly the question "has the asynchronous half of an async setter landed
    /// yet?".
    ///
    /// Internal rather than private so the tests can see it, the same carve-out
    /// `readMasterValues()` documents. It exists because several setters —
    /// `dropoutRate` above all — apply asynchronously by design (the write must
    /// not race an encode in flight), which otherwise leaves an observer no way
    /// to know the value landed except guessing at a clock. That matters most
    /// across objects: the rate is written on THIS queue while the value
    /// baseline runs on `ChessNetwork.executionQueue`, so there is no incidental
    /// ordering between them to lean on.
    ///
    /// Cannot deadlock: it suspends the caller rather than blocking a thread, so
    /// it is safe even from work already running on this queue.
    func awaitPendingWork() async {
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            executionQueue.async { continuation.resume() }
        }
    }

    private func enqueue<T: Sendable>(_ work: @Sendable @escaping () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            executionQueue.async {
                do {
                    continuation.resume(returning: try work())
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    /// Pack one training step's raw float/int32 buffers into the feed
    /// dictionary the graph expects. Shared by the random-data and
    /// real-data paths so they can't drift out of sync.
    ///
    /// The ND-array wrappers *and* the feeds dictionary for this batch
    /// size are allocated once on first use and cached in `feedCache`;
    /// every subsequent call at the same batch size reuses them by
    /// writing new values into the ND-array storage in place via
    /// `writeBytes` and returning the cached dict unchanged. The
    /// batch-size sweep's warmup step covers the first allocation;
    /// the timed window then runs allocation-free.
    ///
    /// Takes raw pointers so both the `[Float]`-backed random-data
    /// path and the `ReplayBuffer`-backed real-data path can feed
    /// through without any Swift Array CoW concerns.
    ///
    /// Wrapped in `BatchFeedsInput` (rather than six positional args, four of
    /// which are same-typed `UnsafePointer<Float>`) so the compiler binds the
    /// batch's board / z / value-baseline / legal-mask buffers by name — a
    /// future refactor can't silently swap two of them and still produce a
    /// shaped batch. The struct is constructed at the call site and consumed
    /// synchronously; the pointers it holds must outlive the call (the
    /// caller's `withUnsafeBufferPointer` scope), exactly as before.
    struct BatchFeedsInput {
        let batchSize: Int
        let boards: UnsafePointer<Float>
        let moves: UnsafePointer<Int32>
        let zs: UnsafePointer<Float>
        /// What the policy advantage measures the played move with: the
        /// sampled credits under `PolicyMoveCredit.valueChange`, `zs` itself
        /// otherwise.
        let policyCredits: UnsafePointer<Float>
        /// `nil` on the real-data path: the vBaseline is supplied as a GPU buffer
        /// (the value-only forward's output) and bound directly in
        /// `runPreparedStep`, so there is no CPU vBaseline to stage. Non-nil only
        /// on the random-data sweep path, which has no baseline forward.
        let vBaselines: UnsafePointer<Float>?
        let legalMasks: UnsafePointer<Float>
        /// The batch's Engram row indices (`EngramIndexer` layout,
        /// `[batchSize, totalHeads, 8, 8]`): required on an Engram network,
        /// nil on any other. Computed by the caller — once per batch, from
        /// the sampled boards on the real-data path (the value baseline reads
        /// the same indices), drawn at random on the synthetic path.
        let engramIndices: UnsafePointer<Int32>?
        /// What the `gradClipMaxNorm` placeholder is fed this step: the
        /// relative cap decision's `fedCap` on the real-data path, the hard
        /// max on the synthetic one. One writer, one placeholder.
        let gradientCapFeed: Float
    }

    /// `@unchecked Sendable` wrapper so the value-only forward's GPU result
    /// buffer (an `MPSGraphTensorData`, not `Sendable`) can cross the phase-2 →
    /// phase-3 `enqueue` hop. Safe because the await fully completes the forward
    /// (its `run` waits) before phase 3 reads the buffer. Same pattern as
    /// `ChessNetwork.BatchBoardSource`.
    private struct VBaselineHandoff: @unchecked Sendable {
        let tensorData: MPSGraphTensorData
    }

    /// `body` with a pointer to `values`' elements, or nil when `values` is
    /// nil. Precondition: a non-nil array is non-empty (an index array always
    /// holds at least one position's planes).
    private static func withOptionalBuffer<Element, Result>(
        _ values: [Element]?, _ body: (UnsafePointer<Element>?) throws -> Result
    ) rethrows -> Result {
        guard let values else { return try body(nil) }
        return try values.withUnsafeBufferPointer { buffer in
            guard let base = buffer.baseAddress, !buffer.isEmpty else {
                preconditionFailure("an Engram index array holds at least one position's planes")
            }
            return try body(base)
        }
    }

    private func buildFeeds(_ input: BatchFeedsInput) throws -> [MPSGraphTensor: MPSGraphTensorData] {
        let cached = try feedsForBatch(input.batchSize)
        // Engram indices: the network's index input takes exactly the batch's
        // indices, and a network without Engram takes none.
        switch (cached.engramIndicesND, input.engramIndices) {
        case (let nd?, let indices?):
            nd.writeBytes(UnsafeMutableRawPointer(mutating: indices), strideBytes: nil)
            // Under `touched_rows`, the compact form of the same indices
            // (`EngramTouchedRows`; its named errors on a malformed index).
            if let touched = cached.touchedRows {
                let count = input.batchSize * engramIndexPlaneRowCounts.count * EngramIndexer.squareCount
                try touched.compactor.compute(indices: UnsafeBufferPointer(start: indices, count: count))
                for feed in touched.tables {
                    let head = touched.compactor.heads[feed.table.indexPlane]
                    Self.writeWholeArray(head.uniqueRows, into: feed.uniqueRows)
                    Self.writeWholeArray(head.slots, into: feed.slots)
                    Self.writeWholeArray(head.sources, into: feed.sources)
                    Self.writeWholeArray(head.realSlotMask, into: feed.realSlotMask)
                }
            }
        case (nil, nil):
            break
        case (.some, nil):
            throw ChessTrainerError.engramIndexFeedMismatch(
                "the network has Engram branches but the training step was given no indices")
        case (nil, .some):
            throw ChessTrainerError.engramIndexFeedMismatch(
                "the training step was given Engram indices for a network without Engram")
        }

        // The four real-valued feeds (board, z, vBaseline, legalMask)
        // each have a graph placeholder declared at
        // `the net's compute dtype`, so their ND-array storage is that
        // width. On `.float32` the host's Float32 source bytes go
        // straight through, zero-copy. On a narrower dtype (bf16) the
        // Float32 source is the wrong width, so narrow it into the
        // per-batch-size staging buffer first and feed that. The staging
        // width matches the ND array's dtype, so the `writeBytes` byte
        // count lines up. `writeRealValuedFeed` branches once on dtype.
        let boardElementCount = input.batchSize
            * arch.inputPlanes
            * ChessNetwork.boardSize
            * ChessNetwork.boardSize
        writeRealValuedFeed(cached.boardND, from: input.boards, count: boardElementCount, staging: cached.boardStaging)
        writeRealValuedFeed(cached.zND, from: input.zs, count: input.batchSize, staging: cached.zStaging)
        writeRealValuedFeed(cached.policyCreditND, from: input.policyCredits, count: input.batchSize, staging: nil)
        // vBaseline: only the random-data sweep path stages it from the host. The
        // real-data path passes `nil` and binds the value-only forward's GPU
        // buffer directly in `runPreparedStep` (GPU→GPU handoff), so there is
        // nothing to write here and `cached.vBaselineND` is left untouched (its
        // dict entry is overridden at bind time).
        if let vBaselines = input.vBaselines {
            writeRealValuedFeed(cached.vBaselineND, from: vBaselines, count: input.batchSize, staging: cached.vBaselineStaging)
        }
        writeRealValuedFeed(cached.legalMaskND, from: input.legalMasks, count: input.batchSize * ChessNetwork.policySize, staging: cached.legalMaskStaging)
        // move is int32 on both host and placeholder — always raw.
        cached.moveND.writeBytes(
            UnsafeMutableRawPointer(mutating: input.moves),
            strideBytes: nil
        )
        // Write the current learning rate and weight decay into the
        // scalar feeds. Two independent multipliers can kick in on
        // the LR side: sqrt-batch scaling (matches Adam-family
        // batch-size rules around the 4096 pivot) and linear warmup
        // over `lrWarmupSteps` steps (LR lerps from 0 → base over
        // that count, evaluated against `_completedTrainSteps.value`).
        // They compose multiplicatively — e.g. step 250 with a 500-
        // step warmup at batch=2048 is `lr * 0.707 * 0.5 = lr * 0.354`.
        //
        // Weight decay is intentionally NOT batch-scaled — the
        // standard AdamW convention keeps the configured weight
        // decay fixed across batch sizes. The user-visible base LR
        // stays authoritative; scaling and warmup are applied here
        // at write time only, never persisted back.
        // Snapshot the step count and the cycling config once, so warmup,
        // the LR cycle, and the momentum cycle all key off the same step and
        // a single consistent (untorn) config read.
        //
        // Base LR: the cycle's geometric value when LR cycling is active,
        // otherwise the static configured learning rate; sqrt-batch scaling
        // and warmup compose multiplicatively on top — enabling LR cycling
        // overrides the static base, not the multipliers. The cycle starts
        // after warmup (see `LRMomentumCycle.cycleStep`), so during warmup
        // the ramp lands exactly on the cycle's starting value. One schedule
        // evaluation feeds both channels, so LR and momentum can never come
        // from different envelope positions. `fedSchedule` computes it, the
        // same function the readouts and the lineage record use.
        let fed = fedSchedule(forBatchSize: input.batchSize, completedSteps: _completedTrainSteps.value)
        let lr = fed.learningRate
        // Every scalar hyperparameter ND array is fp32 (its graph
        // placeholder is fp32), so `writeScalarFeed` writes the raw `Float`.
        // It still branches on the array's own dtype, so a narrow array could
        // never be handed 4-byte Float bytes.
        writeScalarFeed(lrNDArray, value: lr)
        writeScalarFeed(entropyCoeffNDArray, value: entropyRegularizationCoeff)
        // One read for every decay feed below (see `weightDecayC`).
        let weightDecay = weightDecayC
        writeScalarFeed(weightDecayNDArray, value: weightDecay)
        writeScalarFeed(gradClipMaxNormNDArray, value: input.gradientCapFeed)
        writeScalarFeed(policyLossWeightNDArray, value: policyLossWeight)
        writeScalarFeed(valueLossWeightNDArray, value: valueLossWeight)
        writeScalarFeed(illegalMassWeightNDArray, value: illegalMassPenaltyWeight)
        writeScalarFeed(labelSmoothingEpsilonNDArray, value: policyLabelSmoothingEpsilon)
        writeScalarFeed(policyLabelSmoothingPerMoveSelectorNDArray, value: policyLabelSmoothingMode.graphSelectorValue)
        writeScalarFeed(policyLabelSmoothingPerMoveNDArray, value: policyLabelSmoothingPerMove)
        writeScalarFeed(policyLabelSmoothingPerMoveCapNDArray, value: policyLabelSmoothingPerMoveCap)
        writeScalarFeed(valueLabelSmoothingEpsilonNDArray, value: valueLabelSmoothingEpsilon)
        // Momentum: the cycle's linear value when momentum cycling is active,
        // otherwise the static configured coefficient, offset by warmup
        // exactly like the LR channel so the two stay in phase.
        writeScalarFeed(momentumNDArray, value: fed.momentum)
        writeScalarFeed(negativeAdvantagePolicyLossSelectorNDArray, value: negativeAdvantagePolicyLoss.graphSelectorValue)
        writeScalarFeed(policyUniformWeightNDArray, value: policyMoveCredit.mode.graphUniformWeight)
        // Engram tables' own update inputs: their LR multiplier, and their
        // decay coefficient — the shared coefficient when table decay is on,
        // exactly 0 when off (read once, so the pair comes from one setting).
        if let tableFeeds = engramTableOptimizerFeeds {
            writeScalarFeed(tableFeeds.lrMultiplierNDArray, value: engramTableLRMultiplier)
            writeScalarFeed(tableFeeds.weightDecayNDArray, value: engramTableWeightDecay ? weightDecay : 0)
        }
        // Engram projections' decay coefficients: the shared coefficient
        // when their setting is on, exactly 0 when off.
        if let valueFeed = engramValueProjectionDecayFeed {
            writeScalarFeed(valueFeed.ndArray, value: engramValueProjectionWeightDecay ? weightDecay : 0)
        }
        if let keyFeed = engramKeyProjectionDecayFeed {
            writeScalarFeed(keyFeed.ndArray, value: engramKeyProjectionWeightDecay ? weightDecay : 0)
        }

        return cached.feedsDict
    }

    /// Write a Float32 host buffer into an ND array whose storage is
    /// `the net's compute dtype`. On `.float32` this is a zero-copy raw
    /// `writeBytes` of the Float32 source. On a narrower dtype (bf16)
    /// the source is narrowed element-by-element into the supplied
    /// reusable `staging` buffer first, then `staging`'s bytes are fed —
    /// the staging width matches the ND array, so the byte count lines
    /// up. `staging` must be non-nil and sized to `count` on a narrow
    /// dtype (allocated once per batch size in `feedsForBatch`); it is
    /// `nil` on `.float32`.
    /// Branches on the **ND array's own** dtype, not `the net's compute dtype`.
    /// All four real-valued feeds (board, z, vBaseline, legalMask) are fp32 —
    /// the board narrows to the compute dtype by an in-graph `cast`, and the
    /// other three are consumed in fp32 by the loss path — so on the bf16
    /// build every call takes the fp32 raw-passthrough branch and `staging`
    /// is `nil`. The bf16 staging branch
    /// is retained (general against a future narrow-dtype feed) but is
    /// currently unexercised. Same dtype-of-the-array discipline as
    /// `writeScalarFeed`.
    private func writeRealValuedFeed(
        _ ndArray: MPSNDArray,
        from floatPtr: UnsafePointer<Float>,
        count: Int,
        staging: UnsafeMutableBufferPointer<UInt16>?
    ) {
        switch ndArray.dataType {
        case .float32:
            ndArray.writeBytes(UnsafeMutableRawPointer(mutating: floatPtr), strideBytes: nil)
        case .bFloat16:
            guard let staging, let stagingBase = staging.baseAddress, staging.count >= count else {
                fatalError("ChessTrainer.writeRealValuedFeed: bf16 staging missing or undersized (have \(staging?.count ?? -1), need \(count))")
            }
            for elementIndex in 0..<count {
                stagingBase[elementIndex] = ChessNetwork.float32ToBFloat16Bits(floatPtr[elementIndex])
            }
            ndArray.writeBytes(UnsafeMutableRawPointer(stagingBase), strideBytes: nil)
        case .float16:
            guard let staging, let stagingBase = staging.baseAddress, staging.count >= count else {
                fatalError("ChessTrainer.writeRealValuedFeed: fp16 staging missing or undersized (have \(staging?.count ?? -1), need \(count))")
            }
            var srcImg = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: floatPtr),
                height: 1,
                width: vImagePixelCount(count),
                rowBytes: count * MemoryLayout<Float>.size
            )
            var dstImg = vImage_Buffer(
                data: stagingBase,
                height: 1,
                width: vImagePixelCount(count),
                rowBytes: count * MemoryLayout<UInt16>.size
            )
            _ = vImageConvert_PlanarFtoPlanar16F(&srcImg, &dstImg, 0)
            ndArray.writeBytes(UnsafeMutableRawPointer(stagingBase), strideBytes: nil)
        default:
            fatalError("ChessTrainer.writeRealValuedFeed: no host-side converter for ND array dtype \(ndArray.dataType)")
        }
    }

    /// Write a single Float32 scalar into a 1-element ND array. On an fp32
    /// array the raw `Float` bytes are written directly; on a narrow array
    /// the value is narrowed to a single `UInt16` on the stack and that is
    /// written. No reusable staging is needed — one element fits in a local.
    private func writeScalarFeed(_ ndArray: MPSNDArray, value: Float) {
        // Branch on the ND array's *own* dtype, not the static network
        // dtype. Every scalar feed is fp32 today (see buildTrainingOps), so
        // every call takes the raw 4-byte `Float` branch.
        switch ndArray.dataType {
        case .float32:
            var v = value
            ndArray.writeBytes(&v, strideBytes: nil)
        case .bFloat16:
            var bits = ChessNetwork.float32ToBFloat16Bits(value)
            ndArray.writeBytes(&bits, strideBytes: nil)
        case .float16:
            var bits = Float16(value).bitPattern
            ndArray.writeBytes(&bits, strideBytes: nil)
        default:
            fatalError("ChessTrainer.writeScalarFeed: no host-side converter for dtype \(ndArray.dataType)")
        }
    }

    /// Return the cached `BatchFeeds` for `batchSize`, allocating it
    /// lazily on first use. The three ND arrays are sized exactly for
    /// this batch size; the wrappers and the feeds dict are built
    /// once per size and kept for the trainer's lifetime (or until
    /// `resetNetwork(initialization:)` clears the cache).
    private func feedsForBatch(_ batchSize: Int) throws -> BatchFeeds {
        if let existing = feedCache[batchSize] {
            return existing
        }
        let mtlDevice = network.metalDevice

        // The board feed is always fp32: it feeds the network's fp32
        // `inputPlaceholder`, which narrows to the compute dtype on the GPU
        // (`board_input_cast`). So the board ND is Float32 regardless of the
        // network dtype, and its host write is a raw passthrough — no bf16
        // staging, like z / vBaseline / legalMask below.
        let boardDesc = MPSNDArrayDescriptor(
            dataType: .float32,
            shape: [
                NSNumber(value: batchSize),
                NSNumber(value: arch.inputPlanes),
                NSNumber(value: ChessNetwork.boardSize),
                NSNumber(value: ChessNetwork.boardSize)
            ]
        )
        let boardND = MPSNDArray(device: mtlDevice, descriptor: boardDesc)
        // Label every NDArray we hand to MPSGraph so subsequent Metal-
        // trace captures can identify which buffer is which by name.
        // Without these, Xcode's trace UI just shows hex addresses
        // for each `setBuffer:` call, which is unreadable when chasing
        // "which feed is the source of the late MTLBuffer creation?"
        boardND.label = "trainer.feed.board[\(batchSize)]"
        let boardTD = MPSGraphTensorData(boardND)

        let moveDesc = MPSNDArrayDescriptor(
            dataType: .int32,
            shape: [NSNumber(value: batchSize)]
        )
        let moveND = MPSNDArray(device: mtlDevice, descriptor: moveDesc)
        moveND.label = "trainer.feed.movePlayed[\(batchSize)]"
        let moveTD = MPSGraphTensorData(moveND)

        // z / vBaseline / legalMask ND arrays are fp32, like the board:
        // their graph placeholders are fp32 and the loss path consumes them
        // in fp32 (see `buildTrainingOps`). So the ND storage is Float32
        // regardless of the network dtype, and the host write is a raw
        // Float32 passthrough — no per-batch-size bf16 staging.
        let zDesc = MPSNDArrayDescriptor(
            dataType: .float32,
            shape: [NSNumber(value: batchSize), 1]
        )
        let zND = MPSNDArray(device: mtlDevice, descriptor: zDesc)
        zND.label = "trainer.feed.z[\(batchSize)]"
        let zTD = MPSGraphTensorData(zND)

        // The policy credit: z's shape and dtype, its own array.
        let policyCreditND = MPSNDArray(device: mtlDevice, descriptor: zDesc)
        policyCreditND.label = "trainer.feed.policyCredit[\(batchSize)]"
        let policyCreditTD = MPSGraphTensorData(policyCreditND)

        // vBaseline ND array — same shape as z, one scalar per row (fp32).
        let vBaselineDesc = MPSNDArrayDescriptor(
            dataType: .float32,
            shape: [NSNumber(value: batchSize), 1]
        )
        let vBaselineND = MPSNDArray(device: mtlDevice, descriptor: vBaselineDesc)
        vBaselineND.label = "trainer.feed.vBaseline[\(batchSize)]"
        let vBaselineTD = MPSGraphTensorData(vBaselineND)

        let legalMaskDesc = MPSNDArrayDescriptor(
            dataType: .float32,
            shape: [NSNumber(value: batchSize), NSNumber(value: ChessNetwork.policySize)]
        )
        let legalMaskND = MPSNDArray(device: mtlDevice, descriptor: legalMaskDesc)
        legalMaskND.label = "trainer.feed.legalMask[\(batchSize)]"
        let legalMaskTD = MPSGraphTensorData(legalMaskND)

        // Engram row indices: the training graph's second input on an Engram
        // network, the same placeholder its inference entry points feed.
        let engramIndicesND: MPSNDArray? = network.engramIndexInput.map { input in
            let desc = MPSNDArrayDescriptor(
                dataType: .int32,
                shape: [NSNumber(value: batchSize), NSNumber(value: input.indexer.totalHeads),
                        NSNumber(value: ChessNetwork.boardSize), NSNumber(value: ChessNetwork.boardSize)])
            let nd = MPSNDArray(device: mtlDevice, descriptor: desc)
            nd.label = "trainer.feed.engramIndices[\(batchSize)]"
            return nd
        }

        // Pre-build the feeds dictionary so `buildFeeds` can return it
        // unchanged on every subsequent call at this batch size. The
        // keys (graph placeholders) and values (tensor data wrappers)
        // are all stable for the lifetime of the trainer network;
        // `resetNetwork` clears `feedCache` so a new trainer network
        // rebuilds fresh entries against its own placeholders.
        var feedsDict: [MPSGraphTensor: MPSGraphTensorData] = [
            network.inputPlaceholder: boardTD,
            movePlayedPlaceholder: moveTD,
            zPlaceholder: zTD,
            policyCreditPlaceholder: policyCreditTD,
            policyUniformWeightPlaceholder: policyUniformWeightTensorData,
            vBaselinePlaceholder: vBaselineTD,
            legalMaskPlaceholder: legalMaskTD,
            lrPlaceholder: lrTensorData,
            entropyCoeffPlaceholder: entropyCoeffTensorData,
            weightDecayPlaceholder: weightDecayTensorData,
            gradClipMaxNormPlaceholder: gradClipMaxNormTensorData,
            policyLossWeightPlaceholder: policyLossWeightTensorData,
            valueLossWeightPlaceholder: valueLossWeightTensorData,
            illegalMassWeightPlaceholder: illegalMassWeightTensorData,
            labelSmoothingEpsilonPlaceholder: labelSmoothingEpsilonTensorData,
            policyLabelSmoothingPerMoveSelectorPlaceholder: policyLabelSmoothingPerMoveSelectorTensorData,
            policyLabelSmoothingPerMovePlaceholder: policyLabelSmoothingPerMoveTensorData,
            policyLabelSmoothingPerMoveCapPlaceholder: policyLabelSmoothingPerMoveCapTensorData,
            valueLabelSmoothingEpsilonPlaceholder: valueLabelSmoothingEpsilonTensorData,
            momentumPlaceholder: momentumTensorData,
            negativeAdvantagePolicyLossSelectorPlaceholder: negativeAdvantagePolicyLossSelectorTensorData
        ]
        if let input = network.engramIndexInput, let engramIndicesND {
            feedsDict[input.placeholder] = MPSGraphTensorData(engramIndicesND)
        }
        if let tableFeeds = engramTableOptimizerFeeds {
            feedsDict[tableFeeds.lrMultiplierPlaceholder] = tableFeeds.lrMultiplierTensorData
            feedsDict[tableFeeds.weightDecayPlaceholder] = tableFeeds.weightDecayTensorData
        }
        if let valueFeed = engramValueProjectionDecayFeed {
            feedsDict[valueFeed.placeholder] = valueFeed.tensorData
        }
        if let keyFeed = engramKeyProjectionDecayFeed {
            feedsDict[keyFeed.placeholder] = keyFeed.tensorData
        }
        var touchedRows: TouchedRowBatchFeeds? = nil
        if !touchedRowTables.isEmpty {
            let compactor = try EngramTouchedRows(headRowCounts: engramIndexPlaneRowCounts, batchSize: batchSize)
            func array(_ dataType: MPSDataType, _ shape: [Int], _ label: String) -> MPSNDArray {
                let nd = MPSNDArray(device: mtlDevice, descriptor: MPSNDArrayDescriptor(
                    dataType: dataType, shape: shape.map { NSNumber(value: $0) }))
                nd.label = "trainer.feed.\(label)[\(batchSize)]"
                return nd
            }
            var tables: [TouchedRowBatchFeeds.TableFeed] = []
            for table in touchedRowTables {
                let head = compactor.heads[table.indexPlane]
                let feed = TouchedRowBatchFeeds.TableFeed(
                    table: table,
                    uniqueRows: array(.int32, [head.slotCount], "engramTouched\(table.indexPlane).uniqueRows"),
                    slots: array(.int32, [compactor.lookupsPerHead], "engramTouched\(table.indexPlane).slots"),
                    sources: array(.int32, [head.slotCount], "engramTouched\(table.indexPlane).sources"),
                    realSlotMask: array(.float32, [head.slotCount, 1], "engramTouched\(table.indexPlane).realSlotMask"))
                feedsDict[table.uniqueRows] = MPSGraphTensorData(feed.uniqueRows)
                feedsDict[table.slots] = MPSGraphTensorData(feed.slots)
                feedsDict[table.sources] = MPSGraphTensorData(feed.sources)
                feedsDict[table.realSlotMask] = MPSGraphTensorData(feed.realSlotMask)
                tables.append(feed)
            }
            touchedRows = TouchedRowBatchFeeds(compactor: compactor, tables: tables)
        }

        // All four real-valued feeds are fp32 and narrowed to the compute
        // dtype on the GPU by an in-graph `cast` (board via
        // `board_input_cast`; z / vBaseline / legalMask via the casts added
        // in `buildTrainingOps`). So none needs host-side bf16 staging — the
        // host write is a raw Float32 memcpy through the `.float32` branch of
        // `writeRealValuedFeed`, regardless of the network dtype.
        let boardStaging: UnsafeMutableBufferPointer<UInt16>? = nil
        let zStaging: UnsafeMutableBufferPointer<UInt16>? = nil
        let vBaselineStaging: UnsafeMutableBufferPointer<UInt16>? = nil
        let legalMaskStaging: UnsafeMutableBufferPointer<UInt16>? = nil

        let feeds = BatchFeeds(
            boardND: boardND,
            boardTD: boardTD,
            moveND: moveND,
            moveTD: moveTD,
            zND: zND,
            zTD: zTD,
            policyCreditND: policyCreditND,
            policyCreditTD: policyCreditTD,
            vBaselineND: vBaselineND,
            vBaselineTD: vBaselineTD,
            legalMaskND: legalMaskND,
            legalMaskTD: legalMaskTD,
            engramIndicesND: engramIndicesND,
            touchedRows: touchedRows,
            feedsDict: feedsDict,
            boardStaging: boardStaging,
            zStaging: zStaging,
            vBaselineStaging: vBaselineStaging,
            legalMaskStaging: legalMaskStaging
        )
        feedCache[batchSize] = feeds
        _feedCacheCount.value = feedCache.count
        return feeds
    }

    // MARK: - KL probe (second forward pass)

    /// How often to run the KL probe's second forward pass, in training steps.
    /// `0` (the default) disables it entirely.
    ///
    /// Live-tunable and seeded from `TrainingParameters.klProbeInterval`, the
    /// same shape as `batchStatsInterval`: the training loop re-reads it on its
    /// reconcile pass, so turning the probe on or off mid-run takes effect on
    /// the next step rather than the next session. Every step writes the
    /// stash (one executable serves every step type; see
    /// `trainingExecutables`), so the interval decides only which steps run the
    /// probe's forward.
    var klProbeInterval: Int = 0

    /// Per-batch-size KL probe subgraph: the stash variable, the assign that
    /// fills it during the training step, and the two readback scalars.
    ///
    /// Built lazily per batch size because an MPSGraph *variable* needs a
    /// concrete shape, while the graph's own tensors carry a `-1` batch dim.
    ///
    /// One stash variable is allocated per distinct batch size ever trained at
    /// (whether or not the probe is on: every step writes it) and is never
    /// released — the graph owns it for the trainer's lifetime.
    /// Steady-state training uses a single batch size, so that is one
    /// allocation; a harness that sweeps sizes pays for each.
    private struct KLProbeGraph {
        /// `[batch, policySize]` fp32 holder for `policy_before`.
        let previousPolicy: MPSGraphTensor
        /// Writes the pre-update masked softmax into `previousPolicy`. Runs as
        /// a target operation of the *training* executable, so it captures the
        /// distribution before the SGD assigns land.
        let stashAssign: MPSGraphOperation
        /// Batch-mean KL(previous ‖ current), nats. Scalar.
        let klMean: MPSGraphTensor
        /// Batch-mean of KL², for deriving the variance host-side as
        /// `E[KL²] − E[KL]²` without a second pass over the batch.
        let klMeanSquare: MPSGraphTensor
    }

    private var klProbeGraphs: [Int: KLProbeGraph] = [:]

    /// Build (once per batch size) the stash variable and the divergence
    /// reductions.
    ///
    /// **Direction.** `KL(before ‖ current)` — expectation taken under the
    /// *pre-update* policy. That is the "how much did this step move the
    /// distribution I was actually sampling from" reading, and it is the
    /// direction that stays finite when the new policy drives a move's
    /// probability to zero: `p·log(p/q)` weights by `p`, so cells the old
    /// policy never used cannot blow it up.
    ///
    /// **Both forwards draw the same dropout mask, by construction.** The
    /// mask comes from an RNG state variable advanced once per step. Advanced
    /// inside the training executable, the probe's forward — which runs after
    /// the step — would draw a *different* mask, and the reported divergence
    /// would be the weight change plus a mask change with no way to separate
    /// them. So the training executable leaves the advance out
    /// (`trainingStepAssignOps`) and every step issues it separately
    /// (`advanceDropoutRNG`): on a probe step once the probe's forward is
    /// done. Both passes therefore see identical masks and the KL isolates the
    /// weight update, at any dropout rate; the stream still advances exactly
    /// once per step, so training is unchanged.
    /// (At rate 0 the question is moot anyway — every dropout node is an exact
    /// identity; see `ChessNetwork.dropoutRateFeedPlaceholder`.) The
    /// `[KL-PROBE]` line still reports the live rate as context.
    ///
    /// **Epsilon.** Both logs are clamped at 1e-7 in fp32, for the same reason
    /// the entropy path is: a legal-masked softmax has exact zeros in every
    /// illegal cell, and `0·log(0/0)` is NaN. In fp32 the clamp is
    /// representable (fp16 would flush it to zero — see the entropy comment).
    /// Cells where `p_before ≈ 0` contribute ≈ 0 regardless, which is the
    /// correct limit.
    private func klProbeGraph(batchSize: Int) -> KLProbeGraph {
        if let existing = klProbeGraphs[batchSize] { return existing }
        let (built, buildAllocation) = GPUAllocationChange.measure(on: network.metalDevice) {
            buildKLProbeGraph(batchSize: batchSize)
        }
        klProbeGraphs[batchSize] = built
        klProbeAllocationLedger.recordCompile(of: batchSize, buildAllocation)
        return built
    }

    /// `klProbeGraph`'s build of a batch size's subgraph (not cached here).
    private func buildKLProbeGraph(batchSize: Int) -> KLProbeGraph {

        let graph = network.graph
        let policySize = network.arch.policySize

        let previousPolicy = graph.variable(
            with: Data(count: batchSize * policySize * MemoryLayout<Float>.size),
            shape: [NSNumber(value: batchSize), NSNumber(value: policySize)],
            dataType: .float32,
            name: "kl_previous_policy_\(batchSize)"
        )

        // fp32 throughout: this is a difference of logs of small numbers, and
        // the whole point of the metric is resolving small moves. The legal
        // softmax is already fp32 (the loss path's dtype); the precondition
        // pins that, since the stash variable is fp32.
        precondition(
            policySoftmaxLegalTensor.dataType == .float32,
            "klProbeGraph: legal softmax is \(policySoftmaxLegalTensor.dataType), expected fp32"
        )
        let current32 = policySoftmaxLegalTensor
        let stashAssign = graph.assign(previousPolicy, tensor: current32, name: "kl_stash_\(batchSize)")

        let eps = graph.constant(1e-7, dataType: .float32)
        let pClamped = graph.addition(previousPolicy, eps, name: nil)
        let qClamped = graph.addition(current32, eps, name: nil)
        let logRatio = graph.subtraction(
            graph.logarithm(with: pClamped, name: nil),
            graph.logarithm(with: qClamped, name: nil),
            name: nil
        )
        // Σ_j p_j · log(p_j / q_j) over the policy axis → per-position KL.
        let perPosition = graph.reductionSum(
            with: graph.multiplication(previousPolicy, logRatio, name: nil),
            axis: 1,
            name: "kl_per_position_\(batchSize)"
        )
        let klMean = graph.mean(of: perPosition, axes: [0, 1], name: "kl_mean_\(batchSize)")
        let klMeanSquare = graph.mean(
            of: graph.square(with: perPosition, name: nil),
            axes: [0, 1],
            name: "kl_mean_square_\(batchSize)"
        )

        let built = KLProbeGraph(
            previousPolicy: previousPolicy,
            stashAssign: stashAssign,
            klMean: klMean,
            klMeanSquare: klMeanSquare
        )
        SessionLogger.shared.log(
            "[KL-PROBE] built subgraph batch=\(batchSize) policySize=\(policySize) "
            + "stash=\(batchSize * policySize * MemoryLayout<Float>.size / (1024 * 1024))MB"
        )
        return built
    }

    /// Whether the step with 0-based index `stepIndex` runs the KL probe:
    /// the first step of a fresh run, then every `interval` steps; never when
    /// `interval` is 0. The index is the step's own position in the run
    /// (`completedTrainSteps` before it, or the random-data harness's count),
    /// not a counter of this process, so a resumed run probes on the same
    /// steps the uninterrupted run would have — and since the probe step
    /// changes when the dropout advance is issued (never how many), the
    /// schedule must not depend on when the process started.
    static func isKLProbeStep(stepIndex: Int, interval: Int) -> Bool {
        interval > 0 && stepIndex % interval == 0
    }

    /// Return the compiled training-step executable for `batchSize`,
    /// compiling and caching it on first use. Must run on `executionQueue`
    /// (same discipline as `feedCache`/`trainingExecutables`).
    ///
    /// The concrete feed shapes are derived from the live feed tensor data
    /// (`feeds`) — the graph placeholders carry `-1` batch dims, but the
    /// executable is specialized to this batch size, which is the whole point
    /// (no per-call shape re-specialization). `trainingStepAssignOps` are
    /// compiled in as target operations so the SGD weight update runs as part
    /// of the executable, exactly as it did under `graph.run`; the targets are
    /// every output any step reads (`trainingStepTargets`), and the KL stash
    /// assign is compiled in too, so every step type runs this one executable
    /// (see `trainingExecutables` for why).
    private func trainingExecutable(
        batchSize: Int,
        targets: [MPSGraphTensor],
        feeds: [MPSGraphTensor: MPSGraphTensorData]
    ) throws -> CheckedExecutable {
        if let existing = trainingExecutables[batchSize] {
            return existing
        }
        var feedShapes: [MPSGraphTensor: MPSGraphShapedType] = [:]
        feedShapes.reserveCapacity(feeds.count)
        for (placeholder, tensorData) in feeds {
            feedShapes[placeholder] = MPSGraphShapedType(
                shape: tensorData.shape,
                dataType: placeholder.dataType
            )
        }
        let des = MPSGraphCompilationDescriptor()
        des.optimizationLevel = self.executableOptimizationLevel
        if self.disableAutoLayoutConversion, #available(macOS 27.0, *) {
            des.disableAutoLayoutConversion()
        }
        // Record what MPSGraph defaults reducedPrecisionFastMath to (answers
        // "is the compiler silently allowing FP16 winograd / FP19 shortcuts?"),
        // then apply the A/B override if one was requested.
        if #available(macOS 26.0, *) {
            SessionLogger.shared.log(
                "[EXEC] reducedPrecisionFastMath default=\(des.reducedPrecisionFastMath.rawValue) override=\(self.reducedPrecisionFastMathRaw.map(String.init) ?? "nil")"
            )
            if let reducedPrecisionFastMathRaw = self.reducedPrecisionFastMathRaw {
                des.reducedPrecisionFastMath = MPSGraphReducedPrecisionFastMath(rawValue: reducedPrecisionFastMathRaw)
            }
        }
        // Every step stashes its pre-update masked softmax for the KL probe,
        // which reads it only on probe steps.
        //
        // Ordering is guaranteed by dataflow, not by luck: the stash's input
        // is `policySoftmaxLegal`, a value computed during the forward from
        // the weights as they were read; the SGD assigns consume gradients
        // derived from that same forward, so they cannot execute before the
        // forward has read the weights. The stashed distribution is therefore
        // always the pre-update one, whatever order MPSGraph picks for the
        // assign itself.
        //
        // The dropout-RNG advance is not a target: the probe's forward has to
        // draw the same mask the training forward drew, so the advance is
        // issued after the step (after the probe on probe steps;
        // `advanceDropoutRNG`).
        let targetOps = self.trainingStepAssignOps + [klProbeGraph(batchSize: batchSize).stashAssign]
        // Compile on the large-stack thread too: like autodiff, MPSGraph's
        // compile traverses the full op DAG (now including the gradient ops),
        // so a deep tower can overflow the default dispatch-worker stack here as
        // well. See `withLargeBuildStack`.
        try CheckedExecutable.requireCompileFeeds(
            of: network.graph, feedShapes, targetTensors: targets, targetOperations: targetOps, stage: .trainingStep)
        let (compiled, compileAllocation) = try GPUAllocationChange.measure(on: network.metalDevice) {
            try withLargeBuildStack {
                self.network.graph.compile(
                    with: MPSGraphDevice(mtlDevice: self.network.metalDevice),
                    feeds: feedShapes,
                    targetTensors: targets,
                    targetOperations: targetOps,
                    compilationDescriptor: des
                )
            }
        }
        let executable = try CheckedExecutable(compiled, compiledFrom: feedShapes, stage: .trainingStep)
        trainingExecutables[batchSize] = executable
        trainingAllocationLedger.recordCompile(of: batchSize, compileAllocation)
        SessionLogger.shared.log(
            "[EXEC] compiled training executable batch=\(batchSize) targets=\(targets.count) (diagnostics and KL stash included)"
        )
        return executable
    }

    /// Advance the dropout RNG once: the pass every training step issues after
    /// its executable (which leaves the advance out; see
    /// `trainingStepAssignOps`) — right after the step on an ordinary step,
    /// after the KL probe's forward on a probe step. Nothing to do for an
    /// architecture without dropout. A GPU failure of the advance throws: the
    /// Philox state may then hold garbage, so the step fails as a GPU fault
    /// like the step's own submission. Must run on `executionQueue`.
    private func advanceDropoutRNG(feeds: [MPSGraphTensor: MPSGraphTensorData], batchSize: Int) throws {
        guard let advance = network.dropoutRngAdvanceOp,
              let stateVariable = network.dropoutRngStateVariable else { return }
        // `advance`'s value (`finalState` in ChessNetwork's builder) is chained
        // through `g.shapeOf(input, ...)` to size each block's dropout mask,
        // which makes it depend on `network.inputPlaceholder` even though only
        // its *shape* matters, not its contents. `feeds: [:]` left that
        // placeholder unfed — the runtime then tried to execute the bare
        // placeholder node itself and aborted (`failed assertion 'Unsupported
        // MPS operation mps.placeholder'`). Feeding this step's own board input
        // (rather than some dummy) also keeps the batch size the mask shapes
        // are computed against equal to the batch size that actually consumed
        // randomness this step, so the RNG stream advances by the right amount.
        //
        // Uncompiled `graph.encode`, like the probe: compiling a pruned
        // subgraph of the training graph is what produced that same
        // placeholder assertion for the KL probe.
        guard let inputData = feeds[network.inputPlaceholder] else {
            // The step that just ran consumed this feed, so its absence is a
            // defect here, not a property of the data.
            preconditionFailure("ChessTrainer.advanceDropoutRNG: the step's feeds have no board input")
        }
        // On an Engram network the step's indices too: a branch before a
        // dropout block puts the gather on the path those mask shapes are
        // read from, and they are this step's own indices, like the board.
        var advanceFeeds: [MPSGraphTensor: MPSGraphTensorData] = [network.inputPlaceholder: inputData]
        if let indexPlaceholder = network.engramIndexInput?.placeholder {
            guard let indexData = feeds[indexPlaceholder] else {
                preconditionFailure("ChessTrainer.advanceDropoutRNG: an Engram step's feeds have no index input")
            }
            advanceFeeds[indexPlaceholder] = indexData
        }
        try GPUSubmission.requireFeeds(of: network.graph, advanceFeeds, targetTensors: [stateVariable],
                                       targetOperations: [advance], stage: .dropoutAdvance)
        let advanceSubmission = try GPUSubmission(queue: network.commandQueue, stage: .dropoutAdvance, work: .positions(batchSize))
        network.weightAccessLock.wait()
        _ = network.graph.encode(
            to: advanceSubmission.commandBuffer,
            feeds: advanceFeeds,
            targetTensors: [stateVariable],
            targetOperations: [advance],
            executionDescriptor: advanceSubmission.graphExecutionDescriptor
        )
        advanceSubmission.commit()
        advanceSubmission.waitUntilCompleted()
        network.weightAccessLock.signal()
        try advanceSubmission.verify()
    }

    /// The training step's feeds: the caller's, with the live dropout rate
    /// bound over the zero `ChessNetwork` bakes into its own feed dicts (see
    /// `runPreparedStep` for why the binding lives at this chokepoint) and
    /// the `[DYNAMICS]` switch for this step. Shared by `runPreparedStep` and
    /// the benchmark's compile-only path so the executable's feed shapes are
    /// the same either way (the switch's value never changes its shape).
    private func trainingStepFeeds(
        binding incomingFeeds: [MPSGraphTensor: MPSGraphTensorData],
        sampleDynamics: Bool
    ) -> [MPSGraphTensor: MPSGraphTensorData] {
        var feeds = incomingFeeds
        feeds[parameterDynamics.flagPlaceholder] = parameterDynamics.flag(sample: sampleDynamics)
        if let ratePlaceholder = network.dropoutRateFeedPlaceholder,
           let liveRate = network.dropoutRateLiveTensorData {
            feeds[ratePlaceholder] = liveRate
        }
        return feeds
    }

    /// The training executable's target tensors — the one definition
    /// `runPreparedStep` and the benchmark's compile-only path both use, so an
    /// executable compiled ahead of a step is the one the step would have
    /// compiled.
    private func trainingStepTargets() -> [MPSGraphTensor] {
        // Lean outputs (loss components + grad-norm) are on the weight-update
        // path and read back every step. The diagnostic reductions — several
        // over the full [batch, policySize] logit tensor — feed only the
        // periodic [STATS] line and charts; they are computed on every step
        // (≈ 1.7 ms of GPU at batch 4096, measured) so one executable serves
        // every step (`trainingExecutables`), and read back only on
        // diagnostics steps.
        let leanTargets: [MPSGraphTensor] = [
            totalLoss, policyLossTensor, valueLossTensor,
            illegalMassPenaltyTensor, gradGlobalNormTensor,
            parameterDynamics.sums, advantageMeanSquareTensor
        ]
        let diagnosticTargets: [MPSGraphTensor] = [
            policyEntropyTensor, policyNonNegCountTensor, policyNonNegIllegalCountTensor,
            valueMeanTensor, valueAbsMeanTensor,
            valueProbWinTensor, valueProbDrawTensor, valueProbLossTensor,
            policyHeadWeightNormTensor,
            policyLogitAbsMaxTensor, playedMoveProbTensor,
            playedMoveProbPosAdvTensor, playedMoveProbNegAdvTensor,
            advantageMeanTensor, advantageStdTensor, advantageMinTensor, advantageMaxTensor,
            advantageFracPosTensor, advantageFracSmallTensor,
            advantageRawTensor,
            policyLossWinTensor, policyLossLossTensor,
            velocityGlobalNormTensor,
            policyLogitMeanTensor, valueLogitMeanTensor,
            policyWeightUpMeanTensor, policyWeightDownMeanTensor
        ]
        // The Engram branch statistics ride with the diagnostics: computed
        // every step, read back on diagnostics steps (absent without Engram,
        // so a plain network's targets are unchanged).
        let engramTargets: [MPSGraphTensor] = engramBranchStatisticsTensor.map { [$0] } ?? []
        return leanTargets + diagnosticTargets + engramTargets
    }

    /// Run the forward + backward + SGD update graph with the given feeds
    /// and read the loss scalar back. The two public `trainStep` entry
    /// points share this so they produce identical timing breakdowns.
    private func runPreparedStep(
        feeds incomingFeeds: [MPSGraphTensor: MPSGraphTensorData],
        prepMs: Double,
        queueWaitMs: Double,
        totalStart: CFAbsoluteTime,
        batchSize: Int,
        vBaselineOverride: MPSGraphTensorData? = nil,
        includeDiagnostics: Bool,
        sampleDynamics: Bool,
        klProbeStepIndex: Int,
        gradientCap: GradientCapDecision
    ) throws -> TrainStepTiming {
        // The fp32 conv weight-gradient workaround splits convolutions for the
        // planned batch; the graph's batch axis is dynamic, so the plan can't see
        // the batch actually fed. A step above the largest batch the graph's fp32
        // weight gradients are correct for stops training here instead of
        // training on a wrong gradient.
        try network.convolutionWeightGradientSplit.requireCorrectWeightGradients(batchSize: batchSize)
        // The training step is the ONE execution that applies dropout, so it is
        // the one that binds the live rate; every other consumer of this graph
        // binds the preallocated zero (see `dropoutRateFeedPlaceholder`).
        //
        // Why here and not baked into `buildFeeds`' cached dictionary, which
        // would avoid a copy-on-write copy per step: the copy is ~150 ns against
        // a ~660 ms step (1 part in 4.4 million — the staging writes in
        // `buildFeeds` itself cost ~20 ms, five orders of magnitude more), so
        // there is nothing to win. What this placement buys is that the
        // assignment is an OVERRIDE rather than a default. `ChessNetwork` bakes
        // the ZERO rate into its own cached feed dicts, so the plausible future
        // mistake is a caller assembling feeds by copying that pattern; done
        // here, the live rate overwrites that zero and training stays correct.
        // Baked into `buildFeeds`, the same mistake would train dropout-free
        // with no crash and no log line.
        //
        // Attaching it at this chokepoint also means both `runPreparedStep`
        // entry points get it, and the feed shapes derived below carry it into
        // the compiled executable automatically.
        let feeds = trainingStepFeeds(binding: incomingFeeds, sampleDynamics: sampleDynamics)
        if let ratePlaceholder = network.dropoutRateFeedPlaceholder,
           let liveRate = network.dropoutRateLiveTensorData {
            // Record that this step bound the LIVE rate rather than the zero.
            // An identity compare plus one unfair-lock write, i.e. nanoseconds
            // against a ~660 ms step. It exists because nothing else can see
            // this: every dropout suite passes unchanged if this binding is
            // dropped or points at `dropoutRateZeroTensorData`, and the result
            // would be training silently running dropout-free. A numeric
            // end-to-end check is not available as an alternative — both
            // `trainStep` entry points synthesize or sample their data
            // randomly, so a weights-diverged assertion would pass for the
            // wrong reason.
            _lastStepBoundLiveDropoutRate.value = (feeds[ratePlaceholder] === liveRate)
        }
        // Wrap the graph.run + readback in an autoreleasepool so the
        // results dictionary and its MPSGraphTensorData values — which
        // are returned autoreleased by MPSGraph — drain each step
        // instead of piling up until the enclosing long-lived training
        // Task returns. Without this, multi-hour sessions accumulate
        // massive VM-range allocations (seen as ~420 GB virtual vs
        // ~5 GB resident) and the main thread spends progressively
        // more time in deferred Obj-C releases.
        return try autoreleasepool {
        let gpuStart = CFAbsoluteTimeGetCurrent()
        let targets = trainingStepTargets()
        // Decided once, here: the probe block below and the dropout advance's
        // placement (after the probe on a probe step, right after the step
        // otherwise) must agree.
        let klStepIndex = klProbeStepIndex
        // Snapshot once: this is live-tunable, and both uses below must agree
        // on a single value even if the parameter changes mid-step.
        let klInterval = klProbeInterval
        let isKLProbeStep = Self.isKLProbeStep(stepIndex: klStepIndex, interval: klInterval)
        // Phase 2: run through a compiled MPSGraphExecutable (one per batch
        // size, serving every step type) rather than `graph.run`, which re-derives the
        // execution plan each call. The executable shares the graph's weight
        // variables — bidirectional, proven in
        // MPSGraphExecutableVariableSemanticsTests — so loadWeights / promotion
        // / checkpoint reads still observe the trainer's in-place updates and
        // vice versa. The compiled step is numerically identical to graph.run
        // (MPSGraphExecutableTrainingEquivalenceTests). See
        // GPU_UTILIZATION_PLAN.md (Phase 2).
        let executable = try trainingExecutable(batchSize: batchSize, targets: targets, feeds: feeds)
        // Bind inputs in the executable's OWN feed order (ordering-safe: we map
        // each of the executable's feed tensors to its bound data rather than
        // guessing positions).
        // GPU→GPU vBaseline handoff: when the caller supplies a baseline
        // buffer (the real-data path's value-only forward output), bind it
        // directly to the vBaseline placeholder instead of the cached
        // CPU-staged feed — no CPU round-trip. fp32 [batch,1], matching the
        // placeholder. See GPU_UTILIZATION_PLAN.md.
        let overrides: [MPSGraphTensor: MPSGraphTensorData] = vBaselineOverride.map { [vBaselinePlaceholder: $0] } ?? [:]
        let inputs = try executable.inputs(from: feeds, overriding: overrides, stage: .trainingStep)
        // Phase 3, Increment 1: encode into a command buffer we own, commit,
        // and wait — instead of the synchronous `executable.run`. Functionally
        // identical to `run` (which is encode+commit+wait internally) and the
        // same perf at 1-deep; the point is to establish the
        // encode/commit/completion plumbing so Increment 2 can stop waiting and
        // keep N command buffers in flight. `MPSCommandBuffer` wraps a raw
        // MTLCommandBuffer and conforms to MTLCommandBuffer, so commit/wait work
        // on it directly. Equivalence to `run` is locked by
        // testExecutableEncodeToCommandBufferMatchesRun.
        let stepSubmission = try GPUSubmission(queue: network.commandQueue, stage: .trainingStep, work: .positions(batchSize))
        // Pipeline-feasibility probe: time the (async, CPU-only) encode call
        // separately from commit + GPU wait. encodeMs is pure CPU encode;
        // gpuWaitMs is commit + GPU execution + wait. Their ratio decides the
        // Phase 3 architecture. The executable was already compiled by
        // `trainingExecutable` above, so no compile cost is folded into encodeMs.
        let firstRunAllocation = trainingAllocationLedger.beginFirstRun(of: batchSize, device: network.metalDevice)
        let encodeStart = CFAbsoluteTimeGetCurrent()
        let resultArray = executable.executable.encode(
            to: stepSubmission.commandBuffer,
            inputs: inputs,
            results: nil,
            executionDescriptor: stepSubmission.executableExecutionDescriptor
        )
        let encodeMs = (CFAbsoluteTimeGetCurrent() - encodeStart) * 1000
        let gpuWaitStart = CFAbsoluteTimeGetCurrent()
        // Serialize this SGD weight-write against concurrent `exportWeights`
        // reads (probe paths run `graph.run` on the network queue). Held only
        // across commit→wait — the GPU section that writes the variables — and
        // released before the readback. Throw-free between wait/signal, so the
        // signal is always reached. See `ChessNetwork.weightAccessLock`.
        //
        // Note the lock guards the fp32 *masters* here; the bf16/fp16 *working*
        // variables are re-derived under a second lock section below (the
        // working-sync `graph.run`). `internalExportWeights` reads the working
        // variables, so between these two sections an export can observe working
        // weights that lag the masters by one SGD step. That is benign for the
        // probe (which mirrors approximate weights into an inference net), but
        // it is why the lock does not make export and SGD strictly atomic.
        network.weightAccessLock.wait()
        stepSubmission.commit()
        stepSubmission.waitUntilCompleted()
        network.weightAccessLock.signal()
        // `waitUntilCompleted` returns whether or not the GPU did the work. A
        // failed step (a GPU reset discarding its buffers, out of memory, a
        // timeout) leaves garbage in the result tensors below and partly
        // updated weights: verify the step, then the value baseline it read,
        // before reading anything back. Either failure throws
        // `gpuCommandFailed`, which every training path treats as a GPU fault
        // (crash dump, then abort).
        try stepSubmission.verify()
        // From here the step's weight update has landed, so the step owes the
        // dropout stream exactly one advance on every way out of it — a throw
        // included (a lost value baseline, a missing output, a non-finite
        // loss), as when the advance ran inside the step's own executable. The
        // normal path advances once (`advanceDropoutOnce`); a throw issues the
        // advance it still owes and then rethrows (`failAfterStepLanded`).
        var dropoutAdvanced = false
        func advanceDropoutOnce() throws {
            guard !dropoutAdvanced else { return }
            dropoutAdvanced = true
            try advanceDropoutRNG(feeds: feeds, batchSize: batchSize)
        }
        func failAfterStepLanded(_ error: Error) throws -> Never {
            if !dropoutAdvanced {
                do {
                    try advanceDropoutOnce()
                } catch let advanceError {
                    // The step's own error is the one reported; the advance's
                    // failure is logged beside it, never dropped.
                    SessionLogger.shared.log(
                        "[ALARM] dropout RNG advance after a failed training step also failed: \(advanceError) (step error: \(error))")
                }
            }
            throw error
        }
        do {
            try network.verifyPendingValueBaseline()
        } catch {
            try failAfterStepLanded(error)
        }
        firstRunAllocation?.finish(owner: network.gpuOwnerName, graph: "training", key: "batch=\(batchSize)")
        // Split working-weight sync (bf16 stomp workaround; see
        // `splitWorkingWeightSync`): the main executable updated the fp32 masters
        // but did NOT re-derive the bf16 working weights. Do that now in a
        // SEPARATE GPU pass — its own command buffer, after the master writes
        // have fully completed (waitUntilCompleted above) — so the cast
        // temporary lives in a different allocation scope than the fused
        // dual-write that stomps on the Xcode-27/macOS-27 beta stack. The sync
        // ops depend only on the master variables, except a touched-rows
        // table's, which re-derives the step's unique rows and is fed them
        // (the step's own arrays, so the pass syncs exactly the rows the step
        // wrote). Empty (skipped) under `.float32` and when the flag is off.
        if !workingSyncOps.isEmpty {
            var syncFeeds: [MPSGraphTensor: MPSGraphTensorData] = [:]
            for table in touchedRowTables {
                guard let uniqueRows = feeds[table.uniqueRows] else {
                    try failAfterStepLanded(ChessTrainerError.engramTouchedRowsGraph(
                        "the step's feeds hold no unique rows for trainable \(table.trainableIndex)"))
                }
                syncFeeds[table.uniqueRows] = uniqueRows
            }
            // Non-empty targetTensors (read back one variable, ignored) avoids
            // any empty-target edge case; the real work is the targetOperations
            // (the working = cast(master) assigns).
            let dummyTarget = network.trainableVariables[0]
            // A checked submission (instead of the high-level `graph.run`,
            // which reports no status) SO WE CAN CHECK IT.
            // If this pass faults (OOM/timeout/kernel error) the bf16/fp16
            // working weights silently stay stale while the fp32 masters have
            // already advanced — the next step would then train against a
            // working/master mismatch. Surface it loudly instead, mirroring the
            // main step's `.error` check above. encode+commit+wait is functionally
            // identical to `graph.run`.
            let syncSubmission: GPUSubmission
            do {
                try GPUSubmission.requireFeeds(of: network.graph, syncFeeds, targetTensors: [dummyTarget],
                                               targetOperations: workingSyncOps, stage: .workingWeightSync)
                syncSubmission = try GPUSubmission(queue: network.commandQueue, stage: .workingWeightSync, work: .notPerPosition)
            } catch {
                try failAfterStepLanded(error)
            }
            network.weightAccessLock.wait()
            _ = network.graph.encode(
                to: syncSubmission.commandBuffer,
                feeds: syncFeeds,
                targetTensors: [dummyTarget],
                targetOperations: workingSyncOps,
                executionDescriptor: syncSubmission.graphExecutionDescriptor
            )
            syncSubmission.commit()
            syncSubmission.waitUntilCompleted()
            network.weightAccessLock.signal()
            do {
                try syncSubmission.verify()
            } catch {
                try failAfterStepLanded(error)
            }
        }
        // An ordinary step advances the dropout RNG now — the point where the
        // advance used to run inside the step's own executable, so it is timed
        // with the step as before and precedes every later read (the
        // non-finite halt below, a save, a crash dump). A probe step advances
        // after its probe instead.
        if !isKLProbeStep {
            try advanceDropoutOnce()
        }
        let gpuWaitMs = (CFAbsoluteTimeGetCurrent() - gpuWaitStart) * 1000
        encodeMsTimes.append(encodeMs)
        gpuWaitMsTimes.append(gpuWaitMs)
        if includeDiagnostics {
            SessionLogger.shared.log(
                "[ENCODE-COST] step=\(_completedTrainSteps.value) batch=\(batchSize)"
                + " n=\(encodeMsTimes.count)"
                + String(format: " encodeMs=(p50=%.2f p99=%.2f)",
                         Self.percentile(encodeMsTimes, 0.50), Self.percentile(encodeMsTimes, 0.99))
                + String(format: " gpuWaitMs=(p50=%.2f p99=%.2f)",
                         Self.percentile(gpuWaitMsTimes, 0.50), Self.percentile(gpuWaitMsTimes, 0.99))
            )
            encodeMsTimes.removeAll(keepingCapacity: true)
            gpuWaitMsTimes.removeAll(keepingCapacity: true)
        }
        // `encode` returns results in the compiled targetTensors order (same as
        // `run`), so zip restores the tensor→data dictionary the readback expects.
        let results = Dictionary(uniqueKeysWithValues: zip(targets, resultArray))
        let gpuMs = (CFAbsoluteTimeGetCurrent() - gpuStart) * 1000

        let readbackStart = CFAbsoluteTimeGetCurrent()
        // Lean outputs are present every step (on the weight-update path).
        guard
            let totalData = results[totalLoss],
            let policyData = results[policyLossTensor],
            let valueData = results[valueLossTensor],
            let illegalPenaltyData = results[illegalMassPenaltyTensor],
            let gradNormData = results[gradGlobalNormTensor],
            let advantageMeanSquareData = results[advantageMeanSquareTensor]
        else {
            try failAfterStepLanded(ChessTrainerError.lossOutputMissing)
        }
        // The trainer step this update becomes: the clock is incremented by
        // the caller after this returns (real data), so it is the next one.
        let landedTrainerStep = _completedTrainSteps.value + 1
        // Per-tensor dynamics sums (fp32, a few hundred floats), only on a
        // sampled step: on any other the conditional returned zeros, which
        // are never read. A wrong length is a build/layout mismatch — a bug
        // — so it fails the step rather than logging garbage.
        var dynamicsSums: [Float]?
        if sampleDynamics {
            guard let dynamicsData = results[parameterDynamics.sums] else {
                try failAfterStepLanded(ChessTrainerError.lossOutputMissing)
            }
            let dynamicsCount = dynamicsData.shape.reduce(1) { $0 * Int(truncating: $1) }
            var sums = [Float](repeating: 0, count: dynamicsCount)
            sums.withUnsafeMutableBufferPointer { buf in
                if let base = buf.baseAddress, dynamicsCount > 0 {
                    ChessNetwork.readFloatsFP32(from: dynamicsData, into: base, count: dynamicsCount)
                }
            }
            dynamicsSums = sums
        }
        do {
            if let dynamicsSums {
                try dynamicsLog.record(trainerStep: landedTrainerStep, stepSums: dynamicsSums,
                                       layerHasMomentum: dynamicsLayerHasMomentum)
            }
            // The update landed: the batch's staged Engram lookups count now.
            // (The tables' gradient share is read at the step line from the
            // `[DYNAMICS]` sample that line drains.)
            try engramTelemetry?.recordLandedStep()
        } catch {
            try failAfterStepLanded(error)
        }
        // Every scalar the training graph reports is fp32 (the loss path runs
        // in the heads' fp32 tail dtype), so each is a raw fp32 read.
        ChessNetwork.readFloatsFP32(
            from: totalData,
            into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotTotal),
            count: 1
        )
        ChessNetwork.readFloatsFP32(
            from: policyData,
            into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotPolicy),
            count: 1
        )
        ChessNetwork.readFloatsFP32(
            from: valueData,
            into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotValue),
            count: 1
        )
        ChessNetwork.readFloatsFP32(
            from: illegalPenaltyData,
            into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotIllegalMassPenalty),
            count: 1
        )
        ChessNetwork.readFloatsFP32(
            from: gradNormData,
            into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotGradNorm),
            count: 1
        )
        ChessNetwork.readFloatsFP32(
            from: advantageMeanSquareData,
            into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotAdvantageMeanSquare),
            count: 1
        )

        // Diagnostic outputs are computed on every step (one executable serves
        // every step type) but read back only on stats steps. Read them all
        // here under one guard; the per-field Buf values below are `.nan` on
        // the other steps.
        var advRawValues: [Float] = []
        var engramBranchStatistics: [EngramBranchStepStatistics]?
        if includeDiagnostics {
            guard
                let entropyData = results[policyEntropyTensor],
                let nonNegData = results[policyNonNegCountTensor],
                let nonNegIllegalData = results[policyNonNegIllegalCountTensor],
                let valueMeanData = results[valueMeanTensor],
                let valueAbsMeanData = results[valueAbsMeanTensor],
                let valueProbWinData = results[valueProbWinTensor],
                let valueProbDrawData = results[valueProbDrawTensor],
                let valueProbLossData = results[valueProbLossTensor],
                let policyHeadWNormData = results[policyHeadWeightNormTensor],
                let pLogitAbsMaxData = results[policyLogitAbsMaxTensor],
                let playedMoveProbData = results[playedMoveProbTensor],
                let playedMoveProbPosAdvData = results[playedMoveProbPosAdvTensor],
                let playedMoveProbNegAdvData = results[playedMoveProbNegAdvTensor],
                let advMeanData = results[advantageMeanTensor],
                let advStdData = results[advantageStdTensor],
                let advMinData = results[advantageMinTensor],
                let advMaxData = results[advantageMaxTensor],
                let advFracPosData = results[advantageFracPosTensor],
                let advFracSmallData = results[advantageFracSmallTensor],
                let advRawData = results[advantageRawTensor],
                let policyLossWinData = results[policyLossWinTensor],
                let policyLossLossData = results[policyLossLossTensor],
                let velocityNormData = results[velocityGlobalNormTensor],
                let policyLogitMeanData = results[policyLogitMeanTensor],
                let valueLogitMeanData = results[valueLogitMeanTensor],
                let policyWeightUpMeanData = results[policyWeightUpMeanTensor],
                let policyWeightDownMeanData = results[policyWeightDownMeanTensor]
            else {
                try failAfterStepLanded(ChessTrainerError.lossOutputMissing)
            }
            ChessNetwork.readFloatsFP32(from: entropyData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotEntropy), count: 1)
            ChessNetwork.readFloatsFP32(from: nonNegData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotNonNeg), count: 1)
            ChessNetwork.readFloatsFP32(from: nonNegIllegalData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotNonNegIllegal), count: 1)
            ChessNetwork.readFloatsFP32(from: valueMeanData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotValueMean), count: 1)
            ChessNetwork.readFloatsFP32(from: valueAbsMeanData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotValueAbsMean), count: 1)
            ChessNetwork.readFloatsFP32(from: valueProbWinData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotValueProbWin), count: 1)
            ChessNetwork.readFloatsFP32(from: valueProbDrawData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotValueProbDraw), count: 1)
            ChessNetwork.readFloatsFP32(from: valueProbLossData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotValueProbLoss), count: 1)
            ChessNetwork.readFloatsFP32(from: policyHeadWNormData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotPolicyHeadWNorm), count: 1)
            ChessNetwork.readFloatsFP32(from: pLogitAbsMaxData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotPLogitAbsMax), count: 1)
            ChessNetwork.readFloatsFP32(from: playedMoveProbData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotPlayedMoveProb), count: 1)
            ChessNetwork.readFloatsFP32(from: playedMoveProbPosAdvData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotPlayedMoveProbPosAdv), count: 1)
            ChessNetwork.readFloatsFP32(from: playedMoveProbNegAdvData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotPlayedMoveProbNegAdv), count: 1)
            ChessNetwork.readFloatsFP32(from: advMeanData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotAdvMean), count: 1)
            ChessNetwork.readFloatsFP32(from: advStdData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotAdvStd), count: 1)
            ChessNetwork.readFloatsFP32(from: advMinData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotAdvMin), count: 1)
            ChessNetwork.readFloatsFP32(from: advMaxData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotAdvMax), count: 1)
            ChessNetwork.readFloatsFP32(from: advFracPosData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotAdvFracPos), count: 1)
            ChessNetwork.readFloatsFP32(from: advFracSmallData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotAdvFracSmall), count: 1)
            ChessNetwork.readFloatsFP32(from: policyLossWinData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotPolicyLossWin), count: 1)
            ChessNetwork.readFloatsFP32(from: policyLossLossData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotPolicyLossLoss), count: 1)
            ChessNetwork.readFloatsFP32(from: velocityNormData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotVelocityNorm), count: 1)
            ChessNetwork.readFloatsFP32(from: policyLogitMeanData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotPolicyLogitMean), count: 1)
            ChessNetwork.readFloatsFP32(from: valueLogitMeanData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotValueLogitMean), count: 1)
            ChessNetwork.readFloatsFP32(from: policyWeightUpMeanData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotPolicyWeightUpMean), count: 1)
            ChessNetwork.readFloatsFP32(from: policyWeightDownMeanData, into: lossReadbackScratchPtr.advanced(by: Self.lossReadbackSlotPolicyWeightDownMean), count: 1)
            // Raw per-position advantage — batch-sized vector. Read into a
            // fresh [Float] since the size depends on the runtime batch.
            let advRawBatchSize: Int = advRawData.shape.reduce(1) { acc, dim in
                acc * Int(truncating: dim)
            }
            advRawValues = [Float](repeating: 0, count: advRawBatchSize)
            if advRawBatchSize > 0 {
                advRawValues.withUnsafeMutableBufferPointer { buf in
                    if let base = buf.baseAddress {
                        ChessNetwork.readFloatsFP32(from: advRawData, into: base, count: advRawBatchSize)
                    }
                }
            }
            if let statisticsTensor = engramBranchStatisticsTensor {
                guard let statisticsData = results[statisticsTensor] else {
                    try failAfterStepLanded(ChessTrainerError.lossOutputMissing)
                }
                let perBranch = EngramBranchStepStatistics.graphComponentCount
                let components = ChessNetwork.readFloatsFP32(
                    from: statisticsData, count: engramBranchStatisticsNames.count * perBranch)
                let statistics = engramBranchStatisticsNames.enumerated().map { index, name in
                    EngramBranchStepStatistics(
                        branch: name,
                        graphComponents: components[(index * perBranch)..<((index + 1) * perBranch)])
                }
                engramBranchStatistics = statistics
                if let engramTelemetry {
                    do {
                        try engramTelemetry.recordGateStatistics(statistics)
                    } catch {
                        try failAfterStepLanded(error)
                    }
                }
            }
        }
        let totalBufValue = lossReadbackScratchPtr[Self.lossReadbackSlotTotal]
        let policyBufValue = lossReadbackScratchPtr[Self.lossReadbackSlotPolicy]
        let valueBufValue = lossReadbackScratchPtr[Self.lossReadbackSlotValue]
        let illegalPenaltyBufValue = lossReadbackScratchPtr[Self.lossReadbackSlotIllegalMassPenalty]
        let gradNormBufValue = lossReadbackScratchPtr[Self.lossReadbackSlotGradNorm]
        let advantageMeanSquareBufValue = lossReadbackScratchPtr[Self.lossReadbackSlotAdvantageMeanSquare]
        // Diagnostic Buf values: the live scratch slot on stats steps, `.nan`
        // otherwise (nothing was read back, so the slots are stale).
        let entropyBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotEntropy] : Float.nan
        let nonNegBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotNonNeg] : Float.nan
        let nonNegIllegalBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotNonNegIllegal] : Float.nan
        let valueMeanBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotValueMean] : Float.nan
        let valueAbsMeanBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotValueAbsMean] : Float.nan
        let valueProbWinBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotValueProbWin] : Float.nan
        let valueProbDrawBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotValueProbDraw] : Float.nan
        let valueProbLossBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotValueProbLoss] : Float.nan
        let policyHeadWNormBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotPolicyHeadWNorm] : Float.nan
        let pLogitAbsMaxBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotPLogitAbsMax] : Float.nan
        let playedMoveProbBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotPlayedMoveProb] : Float.nan
        let playedMoveProbPosAdvBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotPlayedMoveProbPosAdv] : Float.nan
        let playedMoveProbNegAdvBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotPlayedMoveProbNegAdv] : Float.nan
        let advMeanBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotAdvMean] : Float.nan
        let advStdBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotAdvStd] : Float.nan
        let advMinBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotAdvMin] : Float.nan
        let advMaxBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotAdvMax] : Float.nan
        let advFracPosBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotAdvFracPos] : Float.nan
        let advFracSmallBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotAdvFracSmall] : Float.nan
        let policyLossWinBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotPolicyLossWin] : Float.nan
        let policyLossLossBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotPolicyLossLoss] : Float.nan
        let velocityNormBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotVelocityNorm] : Float.nan
        let policyLogitMeanBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotPolicyLogitMean] : Float.nan
        let valueLogitMeanBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotValueLogitMean] : Float.nan
        let policyWeightUpMeanBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotPolicyWeightUpMean] : Float.nan
        let policyWeightDownMeanBufValue = includeDiagnostics ? lossReadbackScratchPtr[Self.lossReadbackSlotPolicyWeightDownMean] : Float.nan
        let readbackMs = (CFAbsoluteTimeGetCurrent() - readbackStart) * 1000

        // Health check: any NaN/Inf in the headline loss or grad scalars means
        // this step's weight update has already corrupted the network (the
        // optimizer assigns ran inside the step's executable). We can't undo
        // that, but we can stop compounding the damage by halting right here.
        // The six checked values are the ones printed in [STATS] and used to
        // drive alarms; checking valueMean + entropy too catches broader
        // corruption signatures that leave the top-level losses oddly finite.
        if !totalBufValue.isFinite
            || !policyBufValue.isFinite
            || !valueBufValue.isFinite
            || !gradNormBufValue.isFinite
            || (includeDiagnostics && (!valueMeanBufValue.isFinite || !entropyBufValue.isFinite)) {
            SessionLogger.shared.log(
                "[ALARM] loss non-finite: total=\(totalBufValue) policy=\(policyBufValue) value=\(valueBufValue) grad=\(gradNormBufValue) vMean=\(valueMeanBufValue) pEnt=\(entropyBufValue)"
            )
            try failAfterStepLanded(ChessTrainerError.nonFiniteLoss(
                total: totalBufValue,
                policy: policyBufValue,
                value: valueBufValue,
                gradNorm: gradNormBufValue
            ))
        }

        // --- KL probe: the second forward pass ---
        //
        // Runs AFTER the training step's command buffer has completed, so the
        // shared weight variables now hold the post-update weights. That makes
        // this evaluation `policy_after` on the same minibatch the step just
        // trained on — the other half of `KL(policy_before ‖ policy_after)`.
        //
        // Timed separately and excluded from `gpuRunMs` so a probe step's
        // training cost stays directly comparable to a non-probe step's. The
        // measured value is the whole point: it decides whether per-step KL
        // telemetry is affordable, or whether it has to be amortized over an
        // interval the way `[BATCH-STATS]` is.
        var klProbeMs: Double = 0
        var klMean: Double?
        var klStdDev: Double?
        if isKLProbeStep {
            // EVERYTHING in here is telemetry, so nothing in here may abort a
            // training step. By the time we get here the weights have already
            // been updated and the step is a success; throwing now would
            // destroy an otherwise-good multi-hour run to report a diagnostic.
            // Hence the blanket catch, and hence no `preconditionFailure` on
            // any of these paths — a missing feed or a failed compile costs
            // this step's metric and nothing else.
            do {
                let klStart = CFAbsoluteTimeGetCurrent()
                // Uncompiled, uncached `graph.run` — the same pattern
                // `readVelocityValues` and the dropout-RNG advance below use —
                // rather than a separately-compiled `MPSGraphExecutable`.
                // Compiling this heavily-pruned forward-only subgraph (two
                // scalars, most of the training feed dict unreachable) left a
                // dangling placeholder the MPS runtime couldn't schedule:
                // `failed assertion 'Unsupported MPS operation
                // mps.placeholder'`, a fatal `abort()` no `catch` here could
                // stop. `graph.run` re-derives the needed subgraph fresh each
                // call with no persistent compiled-executable state to go
                // stale, at the cost of the recompile itself — acceptable
                // here since two scalars is a tiny target relative to the
                // training step it rides alongside.
                let probe = klProbeGraph(batchSize: batchSize)
                let targets = [probe.klMean, probe.klMeanSquare]
                // Only the placeholders the two KL scalars depend on: `feeds`
                // is the whole training-step feed dict (labels, advantage,
                // LR, ...), most of which a forward-only readout never
                // touches. The submissions' own feed check walks the same way.
                let reachable = Set(GraphFeedRequirementCache.reachablePlaceholders(
                    of: network.graph, targetTensors: targets, targetOperations: [], stoppingAt: []))
                var runFeeds: [MPSGraphTensor: MPSGraphTensorData] = [:]
                runFeeds.reserveCapacity(reachable.count)
                for (placeholder, tensorData) in feeds where reachable.contains(placeholder) {
                    if let vBaselineOverride, placeholder === vBaselinePlaceholder {
                        runFeeds[placeholder] = vBaselineOverride
                    } else {
                        runFeeds[placeholder] = tensorData
                    }
                }
                // Take the same weight lock as the training step: this reads
                // the variables an `exportWeights` probe could be writing.
                // Wait inside the lock, verify after it (the lock section
                // must not throw).
                try GPUSubmission.requireFeeds(of: network.graph, runFeeds, targetTensors: targets,
                                               targetOperations: nil, stage: .klProbe)
                let klSubmission = try GPUSubmission(queue: network.commandQueue, stage: .klProbe, work: .positions(batchSize))
                let klFirstRunAllocation = klProbeAllocationLedger.beginFirstRun(
                    of: batchSize, device: network.metalDevice)
                network.weightAccessLock.wait()
                let klResults = network.graph.encode(
                    to: klSubmission.commandBuffer,
                    feeds: runFeeds,
                    targetTensors: targets,
                    targetOperations: nil,
                    executionDescriptor: klSubmission.graphExecutionDescriptor
                )
                klSubmission.commit()
                klSubmission.waitUntilCompleted()
                network.weightAccessLock.signal()
                try klSubmission.verify()
                klFirstRunAllocation?.finish(owner: network.gpuOwnerName, graph: "klProbe", key: "batch=\(batchSize)")

                guard let meanData = klResults[probe.klMean],
                      let meanSquareData = klResults[probe.klMeanSquare] else {
                    throw ChessTrainerError.lossOutputMissing
                }
                // Two fp32 scalars. The KL reductions are built in fp32
                // regardless of the compute dtype, so this is a raw read with
                // no conversion.
                let meanScalar = ChessNetwork.readFloatsFP32(from: meanData, count: 1)[0]
                let meanSquareScalar = ChessNetwork.readFloatsFP32(from: meanSquareData, count: 1)[0]
                guard meanScalar.isFinite, meanSquareScalar.isFinite else {
                    throw ChessTrainerError.lossOutputMissing
                }
                // Var(KL) = E[KL²] − E[KL]². Clamped at 0: the identity is
                // exact in real arithmetic, but the two means are reduced
                // independently, so rounding can put the difference a hair
                // below zero when the true variance is ~0 — which is exactly
                // what a tiny-learning-rate step looks like.
                let variance = max(0, Double(meanSquareScalar) - Double(meanScalar) * Double(meanScalar))
                klMean = Double(meanScalar)
                klStdDev = variance.squareRoot()
                klProbeMs = (CFAbsoluteTimeGetCurrent() - klStart) * 1000
            } catch {
                // Log once per failure and carry on with no metric for this
                // step. `klMean`/`klStdDev` stay nil, which every consumer
                // already treats as "not measured".
                SessionLogger.shared.log("[KL-PROBE] skipped this step: \(error)")
                klProbeMs = 0
                klMean = nil
                klStdDev = nil
            }

            // The dropout-RNG advance this step's executable left out, issued
            // now that the probe's forward has drawn the training forward's
            // mask, so the step still advances the stream exactly once and the
            // NEXT step draws a fresh mask.
            //
            // Outside the do/catch on purpose: if the probe failed we lose the
            // metric, but the RNG must still move or the next step silently
            // reuses this step's mask — a correctness bug in training, caused
            // by telemetry, which is precisely what must not happen.
            try advanceDropoutOnce()
        }

        let totalMs = (CFAbsoluteTimeGetCurrent() - totalStart) * 1000

        // One line per probe, carrying everything the A/B needs: the training
        // step's own GPU time (unchanged by the probe), the probe's cost, and
        // the resulting overhead both per probe and amortized over the probe
        // interval. `overhead` is the number that decides the feature.
        if klProbeMs > 0 {
            let pct = gpuMs > 0 ? klProbeMs / gpuMs * 100 : 0
            // `kl` is the step's movement in function space; `klSd/kl` is how
            // unevenly that movement was spread across the batch.
            let ratio = (klMean ?? 0) > 0 ? (klStdDev ?? 0) / (klMean ?? 1) : 0
            SessionLogger.shared.log(String(
                format: "[KL-PROBE] step=%d batch=%d kl=%.6f klSd=%.6f klSd/kl=%.2f drop=%.3f "
                    + "gpu=%.1fms probe=%.1fms overhead=%.1f%% amortized@%d=%.2f%%",
                klStepIndex, batchSize,
                klMean ?? Double.nan, klStdDev ?? Double.nan, ratio, Double(dropoutRate),
                gpuMs, klProbeMs, pct,
                klInterval, pct / Double(max(1, klInterval))
            ))
        }

        return TrainStepTiming(
            dataPrepMs: prepMs,
            gpuRunMs: gpuMs,
            readbackMs: readbackMs,
            queueWaitMs: queueWaitMs,
            totalMs: totalMs,
            klMean: klMean,
            klStdDev: klStdDev,
            klProbeMs: klProbeMs,
            loss: totalBufValue,
            policyLoss: policyBufValue,
            valueLoss: valueBufValue,
            policyEntropy: entropyBufValue,
            illegalMassPenalty: illegalPenaltyBufValue,
            policyNonNegligibleCount: nonNegBufValue,
            policyNonNegligibleIllegalCount: nonNegIllegalBufValue,
            gradGlobalNorm: gradNormBufValue,
            gradientCap: gradientCap,
            valueMean: valueMeanBufValue,
            valueAbsMean: valueAbsMeanBufValue,
            valueProbWin: valueProbWinBufValue,
            valueProbDraw: valueProbDrawBufValue,
            valueProbLoss: valueProbLossBufValue,
            // Default — the real-data path overwrites this at the outer
            // trainStep level once it has computed the fresh baseline.
            // The random-data sweep path leaves it nil.
            freshBaselineMs: nil,
            policyHeadWeightNorm: policyHeadWNormBufValue,
            policyLogitAbsMax: pLogitAbsMaxBufValue,
            playedMoveProb: playedMoveProbBufValue,
            playedMoveProbPosAdv: playedMoveProbPosAdvBufValue,
            playedMoveProbNegAdv: playedMoveProbNegAdvBufValue,
            advantageMean: advMeanBufValue,
            advantageStd: advStdBufValue,
            advantageMin: advMinBufValue,
            advantageMax: advMaxBufValue,
            advantageFracPositive: advFracPosBufValue,
            advantageFracSmall: advFracSmallBufValue,
            advantageRaw: includeDiagnostics ? advRawValues : nil,
            policyLossWin: policyLossWinBufValue.isFinite ? policyLossWinBufValue : nil,
            policyLossLoss: policyLossLossBufValue.isFinite ? policyLossLossBufValue : nil,
            velocityNorm: velocityNormBufValue,
            // Batch composition isn't known at this layer — it comes from the
            // replay-buffer `sample()` call up in phase 1. The real-data path's
            // outer trainStep overwrites both at the phase-3 level (mirroring
            // `freshBaselineMs`); the random-data sweep path never samples the
            // replay buffer, so leaving them `.nan` is correct (and `recordStep`
            // skips non-finite values).
            sampledBatchMeanGameLength: .nan,
            sampledBatchDrawFraction: .nan,
            hasDiagnostics: includeDiagnostics,
            policyLogitMean: policyLogitMeanBufValue,
            valueLogitMean: valueLogitMeanBufValue,
            advantageMeanSquare: advantageMeanSquareBufValue,
            policyWeightUpMean: policyWeightUpMeanBufValue,
            policyWeightDownMean: policyWeightDownMeanBufValue,
            engramBranchStatistics: engramBranchStatistics
        )
        }  // autoreleasepool
    }

    // MARK: - Batch Size Sweep

    /// Run a batch-size sweep. For each size in `sizes`:
    ///   1. Run one warmup step (which pays MPSGraph kernel-compile cost
    ///      the first time a new batch shape is seen — measured separately
    ///      so it doesn't pollute the throughput number).
    ///   2. Loop trainStep until `targetSecondsPerSize` elapsed (or a step
    ///      cap is hit, whichever comes first).
    ///   3. Compute average per-step time and positions/sec from the timed
    ///      window only.
    ///
    /// `progress` is called from the worker thread before each step so the
    /// UI can show "currently sweeping batch=X, step Y, elapsed Z". Pass
    /// `cancelled` from the UI to stop a sweep early — checked between steps.
    ///
    /// The trainer's network is **not** reset by this method. Callers that
    /// want fresh weights should call `resetNetwork(initialization:)` first. Loss across a
    /// long sweep will drift downward as SGD overfits the random inputs;
    /// that's harmless for timing purposes.
    func runSweep(
        sizes: [Int],
        targetSecondsPerSize: Double,
        maxStepsPerSize: Int = 10_000,
        cancelled: @Sendable () -> Bool = { false },
        progress: @Sendable (Int, Int, Double) -> Void = { _, _, _ in },
        recordPeakSampleNow: @Sendable () -> Void = {},
        consumeRowPeak: @Sendable () -> UInt64 = { 0 },
        onRowCompleted: @Sendable (SweepRow) -> Void = { _ in }
    ) async throws -> [SweepRow] {
        var results: [SweepRow] = []
        results.reserveCapacity(sizes.count)

        // Read device caps once. They're fixed for the lifetime of the
        // process so it's safe to cache for the whole sweep.
        let device = network.metalDevice
        let workingSetCap = device.recommendedMaxWorkingSetSize
        let bufferCap = UInt64(device.maxBufferLength)
        // Skip threshold: 80% of the smaller of the two caps. The "lesser"
        // bit is deliberately conservative — on this hardware
        // maxBufferLength is well under recommendedMaxWorkingSetSize, so
        // capping the *total* estimate against the smaller of the two
        // gives a safety margin even though the comparison mixes
        // different things (total vs. single-buffer). Better to skip a
        // borderline batch than to take down the machine.
        let safetyFraction = 0.80
        let estimateThreshold = UInt64(Double(min(workingSetCap, bufferCap)) * safetyFraction)
        // Once we cross either threshold, every larger batch size will too —
        // latch this so we stop trying instead of crashing the machine.
        var skipFromHere = false
        // Empirically observed (batch, currentAllocatedSize) pairs from rows
        // we've already run. We fit a line through these to predict the
        // next batch's working-set footprint instead of guessing from the
        // network architecture — the architectural estimate was wildly
        // pessimistic compared to what MPSGraph actually allocates.
        var allocSamples: [(batch: Int, bytes: UInt64)] = []

        for batchSize in sizes {
            if cancelled() { break }

            // Largest single MTLBuffer we'll ask Metal for. Exact, not
            // estimated: the trainer literally uploads a
            // [batch, arch.maxBlockChannels, ChessNetwork.boardSize, ChessNetwork.boardSize]
            // float32 activation tensor and that's the biggest buffer in
            // the graph (beats the [batch, policySize] policy tensors and
            // the [batch, inputPlanes, ChessNetwork.boardSize, ChessNetwork.boardSize] input).
            let largestBufferBytes = Self.largestBufferBytes(forBatchSize: batchSize, arch: arch)
            // Working-set prediction comes from a least-squares fit over
            // the rows we've already run. Returns nil before we have any
            // data to fit, in which case we don't skip on this criterion.
            let predictedBytes = Self.predictAllocatedBytes(
                forBatchSize: batchSize,
                from: allocSamples
            )

            let exceedsBuffer = largestBufferBytes > bufferCap
            let exceedsWorkingSet: Bool
            if let predictedBytes {
                exceedsWorkingSet = predictedBytes > estimateThreshold
            } else {
                exceedsWorkingSet = false
            }
            if exceedsWorkingSet || exceedsBuffer {
                skipFromHere = true
            }

            if skipFromHere {
                let skipped = SkippedRow(
                    batchSize: batchSize,
                    estimatedBytes: predictedBytes ?? 0,
                    largestBufferBytes: largestBufferBytes,
                    exceededWorkingSet: exceedsWorkingSet,
                    exceededBufferLength: exceedsBuffer
                )
                let row = SweepRow.skipped(skipped)
                results.append(row)
                onRowCompleted(row)
                continue
            }

            // Drop a peak sample right before warmup so even rows that
            // finish between heartbeats get a baseline reading.
            recordPeakSampleNow()

            // Warmup: first call at this batch size pays whatever per-shape
            // compile cost MPSGraph charges. Time it but don't count it
            // toward the throughput number.
            let warmup = try await trainStep(batchSize: batchSize)
            if cancelled() { break }
            recordPeakSampleNow()

            var timedSteps = 0
            var totalStepMs: Double = 0
            var totalGpuMs: Double = 0
            var lastLoss: Float = warmup.loss
            let runStart = CFAbsoluteTimeGetCurrent()

            while !cancelled() && timedSteps < maxStepsPerSize {
                let elapsed = CFAbsoluteTimeGetCurrent() - runStart
                if elapsed >= targetSecondsPerSize { break }
                progress(batchSize, timedSteps, elapsed)

                let timing = try await trainStep(batchSize: batchSize)
                timedSteps += 1
                totalStepMs += timing.totalMs
                totalGpuMs += timing.gpuRunMs
                lastLoss = timing.loss
            }

            let elapsed = CFAbsoluteTimeGetCurrent() - runStart
            let avgStepMs = timedSteps > 0 ? totalStepMs / Double(timedSteps) : 0
            let avgGpuMs = timedSteps > 0 ? totalGpuMs / Double(timedSteps) : 0
            let positions = timedSteps * batchSize
            let positionsPerSec = elapsed > 0 ? Double(positions) / elapsed : 0

            // Final sample before we read the peak — captures whatever
            // resident memory the just-finished steps left behind.
            recordPeakSampleNow()
            let peakResident = consumeRowPeak()
            // Feed the empirical linear fit that predicts the next row's
            // footprint. The fit only sees what we actually observed, no
            // architectural fudge factors.
            allocSamples.append((batch: batchSize, bytes: peakResident))

            let row = SweepRow.completed(
                SweepResult(
                    batchSize: batchSize,
                    warmupMs: warmup.totalMs,
                    steps: timedSteps,
                    elapsedSec: elapsed,
                    avgStepMs: avgStepMs,
                    avgGpuMs: avgGpuMs,
                    positionsPerSec: positionsPerSec,
                    lastLoss: lastLoss,
                    peakResidentBytes: peakResident
                )
            )
            results.append(row)
            // Fire after the row is complete so the UI can show partial
            // results as the sweep advances rather than waiting for the
            // whole sweep to finish.
            onRowCompleted(row)
        }

        // The sweep ran training-mode forward passes against random
        // (non-chess) inputs, so the BN running-stat EMA variables now
        // reflect the per-channel statistics of noise. Leaving them in
        // that state would silently miscalibrate any subsequent
        // `loadWeights` into an inference network. Reset back to fresh
        // random weights + factory BN stats (zero mean, unit var) so the
        // trainer is in a clean state for whatever runs next.
        try await self.resetNetwork(initialization: .drawnSeed())

        return results
    }

    // MARK: - Footprint Helpers

    /// Exact size of the largest single MTLBuffer the trainer requests at
    /// this batch size — one
    /// [batch, arch.maxBlockChannels, ChessNetwork.boardSize, ChessNetwork.boardSize]
    /// float32 activation tensor. That's larger than the [batch, policySize]
    /// policy tensors and the [batch, inputPlanes, ChessNetwork.boardSize,
    /// ChessNetwork.boardSize] input, so it's the buffer that would first hit
    /// `maxBufferLength`. This is an architectural fact, not a guess.
    static func largestBufferBytes(forBatchSize batchSize: Int, arch: NetworkArchitecture) -> UInt64 {
        let floatBytes = MemoryLayout<Float>.size
        let spatial = ChessNetwork.boardSize * ChessNetwork.boardSize
        // Activation-size worst case: a feature-skip concat (tower_out + source) can be
        // wider than the widest block, so use maxActivationChannels, not maxBlockChannels.
        let channels = arch.maxActivationChannels
        return UInt64(channels * spatial * floatBytes) * UInt64(batchSize)
    }

    /// Predict `currentAllocatedSize` for `batchSize` from the
    /// (batch, allocated) pairs already observed during this sweep.
    /// Returns nil before we have any samples to fit.
    ///
    /// With a single sample we draw a line from the origin through it
    /// (slope-only). With two or more samples we use ordinary least
    /// squares on (batch, bytes), which automatically captures both the
    /// per-sample slope and any fixed overhead. No fudge factors — what
    /// MPSGraph actually allocated is what we extrapolate from.
    static func predictAllocatedBytes(
        forBatchSize batchSize: Int,
        from samples: [(batch: Int, bytes: UInt64)]
    ) -> UInt64? {
        if samples.isEmpty { return nil }

        let target = Double(batchSize)
        if samples.count == 1 {
            let only = samples[0]
            let perSample = Double(only.bytes) / Double(only.batch)
            return UInt64(max(0, perSample * target))
        }

        let n = Double(samples.count)
        var sumX = 0.0
        var sumY = 0.0
        var sumXY = 0.0
        var sumXX = 0.0
        for s in samples {
            let x = Double(s.batch)
            let y = Double(s.bytes)
            sumX += x
            sumY += y
            sumXY += x * y
            sumXX += x * x
        }
        let denom = n * sumXX - sumX * sumX
        // denom is zero only if all sample batch sizes are identical —
        // which can't happen here since the sweep monotonically increases
        // batch size — but fall back to the slope-from-origin rule rather
        // than dividing by zero.
        guard denom != 0 else {
            let perSample = sumY / sumX
            return UInt64(max(0, perSample * target))
        }
        let slope = (n * sumXY - sumX * sumY) / denom
        let intercept = (sumY - slope * sumX) / n
        let predicted = slope * target + intercept
        return UInt64(max(0, predicted))
    }

    /// Off-main async variant of `currentPhysFootprintBytes()`. The
    /// `task_info` kernel call runs on a global executor so the
    /// awaiter (typically the main actor) is never synchronously
    /// blocked.
    static func getAppMemoryFootprintBytes() async -> UInt64 {
        await withCheckedContinuation { (cont: CheckedContinuation<UInt64, Never>) in
            DispatchQueue.global(qos: .default).async {
                cont.resume(returning: Self.currentPhysFootprintBytes())
            }
        }
    }

    /// `readPhysFootprintBytes()`, with a failed read as 0. For the
    /// samplers (sweep row peaks, the heartbeat's memory readout): they
    /// sample on a hot path and a missed reading is recoverable. A
    /// caller that reports the value as a measurement (the `[MEM]` line)
    /// uses `readPhysFootprintBytes()`, so a failed read stays
    /// distinguishable from a footprint of zero.
    static func currentPhysFootprintBytes() -> UInt64 {
        switch readPhysFootprintBytes() {
        case .success(let bytes):
            return bytes
        case .failure:
            return 0
        }
    }

    /// Why `readPhysFootprintBytes()` has no reading: what `task_info`
    /// returned instead of `KERN_SUCCESS`.
    struct PhysFootprintReadError: Error, Sendable, Equatable {
        let kernReturn: kern_return_t
    }

    /// Read the process-wide `phys_footprint` from
    /// `task_info(TASK_VM_INFO)`, or the kernel's refusal. On Apple
    /// Silicon's unified memory architecture this captures everything the
    /// process is holding onto — CPU buffers and Metal-managed GPU memory
    /// alike — so it's a strictly better high-water-mark proxy than
    /// `MTLDevice.currentAllocatedSize`, which only sees memory that's
    /// still live at the moment you query it. The one place the kernel
    /// is asked.
    static func readPhysFootprintBytes() -> Result<UInt64, PhysFootprintReadError> {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size
        )
        let kr = withUnsafeMutablePointer(to: &info) { infoPtr in
            infoPtr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(
                    mach_task_self_,
                    task_flavor_t(TASK_VM_INFO),
                    intPtr,
                    &count
                )
            }
        }
        guard kr == KERN_SUCCESS else {
            return .failure(PhysFootprintReadError(kernReturn: kr))
        }
        return .success(UInt64(info.phys_footprint))
    }

    /// Sample cumulative CPU and GPU time for the current process.
    /// Two kernel reads: `proc_pid_rusage` for CPU time (documented
    /// to return nanoseconds in `ri_user_time` / `ri_system_time`),
    /// and `task_info(TASK_POWER_INFO_V2)` for
    /// `gpu_energy.task_gpu_utilisation` (also nanoseconds, summed
    /// across all GPU engines). Returns `nil` if either call fails —
    /// the caller polls out-of-band, so a dropped sample just skips
    /// one update tick.
    /// Cached Mach timebase for converting `mach_absolute_time`
    /// ticks to nanoseconds. Constant for the lifetime of the
    /// process, so one init + atomic read from then on. The
    /// `mach_timebase_info` API is documented to always succeed
    /// on Apple hardware and return non-zero numer/denom (typical
    /// values: Intel 1/1, Apple Silicon 125/3), but we still
    /// precondition both fields non-zero — a zero denom would
    /// produce a misleading integer-division-by-zero trap deeper
    /// in `sampleCurrentProcessUsage` rather than a clear failure.
    private static let machTimebase: mach_timebase_info_data_t = {
        var t = mach_timebase_info_data_t()
        let rc = mach_timebase_info(&t)
        precondition(
            rc == KERN_SUCCESS && t.numer > 0 && t.denom > 0,
            "mach_timebase_info failed or returned zero numer/denom; "
                + "rc=\(rc), numer=\(t.numer), denom=\(t.denom)"
        )
        return t
    }()

    /// Off-main async variant of `sampleCurrentProcessUsage()`. Both
    /// `task_info` kernel calls run on a global executor so the
    /// awaiter (typically the main actor) is never synchronously
    /// blocked.
    static func asyncSampleCurrentProcessUsage() async -> ProcessUsageSample? {
        await withCheckedContinuation { (cont: CheckedContinuation<ProcessUsageSample?, Never>) in
            DispatchQueue.global(qos: .userInitiated).async {
                cont.resume(returning: Self.sampleCurrentProcessUsage())
            }
        }
    }

    static func sampleCurrentProcessUsage() -> ProcessUsageSample? {
        // CPU time: use TASK_ABSOLUTETIME_INFO, which exposes
        // `total_user` + `total_system` summed across BOTH live
        // and terminated threads. The previous TASK_THREAD_TIMES_INFO
        // flavor only reported LIVE-thread time, so every time a
        // self-play worker, save task, or arena game-runner thread
        // exited its accumulated time disappeared from the counter.
        // If the drop between two polls exceeded the live threads'
        // newly-accumulated time, `sample.cpuNs < prev.cpuNs` and
        // the caller clamped `cpuDelta` to 0 → CPU% blipped to 0 %
        // until live threads accumulated enough time to cover the
        // loss. ABSOLUTETIME_INFO is monotonic and fixes that.
        //
        // Values are in `mach_absolute_time` ticks; convert to
        // nanoseconds via the cached timebase (numer / denom).
        var abstime = task_absolutetime_info_data_t()
        var abstimeCount = mach_msg_type_number_t(
            MemoryLayout<task_absolutetime_info_data_t>.size / MemoryLayout<natural_t>.size
        )
        let abstimeRC = withUnsafeMutablePointer(to: &abstime) { ptr -> kern_return_t in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(abstimeCount)) { intPtr in
                task_info(
                    mach_task_self_,
                    task_flavor_t(TASK_ABSOLUTETIME_INFO),
                    intPtr,
                    &abstimeCount
                )
            }
        }
        guard abstimeRC == KERN_SUCCESS else { return nil }

        let tb = machTimebase
        let totalTicks = abstime.total_user &+ abstime.total_system
        // ticks * numer / denom → nanoseconds. Intermediate product
        // fits in UInt64 comfortably: numer/denom on Apple Silicon
        // is 125/3, so total_ticks * 125 overflows at ~1.47e17 ns =
        // ~4.6 years of continuous runtime — not a real concern.
        let cpuNs = totalTicks &* UInt64(tb.numer) / UInt64(tb.denom)

        // GPU time: task_info(TASK_POWER_INFO_V2) → gpu_energy.
        var power = task_power_info_v2_data_t()
        var powerCount = mach_msg_type_number_t(
            MemoryLayout<task_power_info_v2_data_t>.size / MemoryLayout<natural_t>.size
        )
        let powerRC = withUnsafeMutablePointer(to: &power) { infoPtr -> kern_return_t in
            infoPtr.withMemoryRebound(to: integer_t.self, capacity: Int(powerCount)) { intPtr in
                task_info(
                    mach_task_self_,
                    task_flavor_t(TASK_POWER_INFO_V2),
                    intPtr,
                    &powerCount
                )
            }
        }
        guard powerRC == KERN_SUCCESS else { return nil }

        return ProcessUsageSample(
            timestamp: Date(),
            cpuNs: cpuNs,
            gpuNs: power.gpu_energy.task_gpu_utilisation
        )
    }

    /// Stats and limits for the current Metal device's memory
    func currentMetalMemoryLimits() async -> MetalDeviceMemoryLimits {
        await withCheckedContinuation { [network] (cont: CheckedContinuation<MetalDeviceMemoryLimits, Never>) in
            DispatchQueue.global(qos: .default).async {
                let device = network.metalDevice
                let deviceMemoryCaps = MetalDeviceMemoryLimits(
                    recommendedMaxWorkingSet: device.recommendedMaxWorkingSetSize,
                    currentAllocated: UInt64(device.currentAllocatedSize),
                    maxBufferLength: UInt64(device.maxBufferLength)
                )
                cont.resume(returning: deviceMemoryCaps)
            }
        }
    }


    // MARK: - Random Fill

    /// Fill a float buffer with pseudo-random values in [0, 1) using a fast
    /// inline LCG. Avoids the cost of arc4random_buf + conversion for the
    /// ~1.15M floats per batch we need. Quality doesn't matter — we only need
    /// non-zero, non-uniform values to exercise the same compute paths real
    /// data would.
    private static func fillRandomFloats(_ buffer: inout [Float]) {
        var rng: UInt64 = UInt64.random(in: 0...UInt64.max) | 1
        let scale: Float = Float(1.0 / 4294967296.0)
        buffer.withUnsafeMutableBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            for i in 0..<buf.count {
                rng = rng &* 6364136223846793005 &+ 1442695040888963407
                let high = UInt32(truncatingIfNeeded: rng >> 32)
                base[i] = Float(high) * scale
            }
        }
    }

    /// Single-percentile helper over a `[Double]` accumulator. Sorts
    /// a copy (caller's storage isn't reordered) and indexes by
    /// fraction. Returns `.nan` on empty input.
    fileprivate static func percentile(_ samples: [Double], _ p: Double) -> Double {
        guard !samples.isEmpty else { return .nan }
        let sorted = samples.sorted()
        let idx = Int((p * Double(sorted.count - 1)).rounded())
        return sorted[max(0, min(sorted.count - 1, idx))]
    }
}
