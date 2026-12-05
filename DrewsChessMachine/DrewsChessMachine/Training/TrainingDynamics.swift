import Foundation
import MetalPerformanceShadersGraph
import os

/// Per-layer optimizer dynamics, measured on the step-line steps and logged
/// as one `[DYNAMICS]` line per step line (owner request 2026-11-08; sampled
/// rather than accumulated since owner decision 2026-12-04).
///
/// Why it exists: the step line's `gNorm=` is one global number, dominated by
/// whichever few large tensors are noisiest. It cannot say *where* a change
/// happened — whether a rise is every layer growing together, one layer
/// running away, or a shift from one set of layers to another. R-elitecyc's
/// gNorm rose 0.40 → 0.92 and only an offline read of 152 checkpoints'
/// momentum buffers could place it (`experiments/20261108-elitecyc-heldout`
/// §4). This makes the same reading live, with the gradient itself (which a
/// checkpoint does not hold) and the update actually applied.
///
/// What the training graph reports per trainable tensor, on a sampled step
/// (`ChessTrainer`'s optimizer loop, one fp32 vector of
/// `TrainingDynamicsSums.componentCount` sums per tensor):
///
/// - Σg² — the raw (pre-clip) gradient, the same gradient `gNorm` sums;
/// - Σg·(μ·v_old) — gradient against the momentum the step carries over;
/// - Σ(μ·v_old)², Σv_new² — that carried momentum, and the buffer after the
///   step;
/// - Σ(Δw)² — the update actually subtracted (lr·v_new plus decoupled decay);
/// - Σw² — the weights the update applies to, before it.
///
/// Per layer (a tensor's name without its trailing `.weight` / `.bias`, so a
/// BN's γ and β or an FC's weight and bias are one layer) the sample yields:
///
/// - `g` = ‖g‖ and `v` = ‖v_new‖;
/// - `dww` = ‖Δw‖ / ‖w‖, the relative update — the layer's real learning
///   speed. For a conv followed by BN the raw gradient scales with 1/‖w‖, so
///   ‖g‖ alone misreads a shrinking layer as a more active one; the ratio
///   does not;
/// - `cos` = cos(g, v_old): near 1 when successive gradients keep pushing
///   the same way (a streak, drift-chasing), near 0 when the gradient is
///   noise against the momentum, negative when it reverses it (oscillation).
///   Undefined (`-`) when the gradient or the incoming momentum is 0, or μ
///   is 0 (the sums carry μ·v_old; see `TrainingDynamicsSums`).
///
/// A tensor trained without momentum — an Engram table with
/// `engram_table_momentum` off, which `touched_rows` requires — has no
/// velocity, so its layer prints `v:n/a,cos:n/a`, never a 0 standing in for
/// a value that does not exist. Under touched rows its `g` is ‖g‖ over the
/// looked-up rows (the dense gradient's only non-zero rows) and `dww` the
/// update over those rows against the whole table's ‖w‖. In the whole-network (`all`)
/// reading such a tensor's velocity is zero, which it is.
///
/// Why one step instead of every step (owner decision 2026-12-04): the six
/// sums are five extra passes over every parameter, 10⁸ table numbers on
/// the Engram experiment's model. Measured afterwards (2026-12-04, GPU
/// shared with another run): a sampled step costs about 20 ms more than an
/// unsampled one there, within the run-to-run spread — the sums were not
/// what made Engram steps slower. The training graph now computes them inside
/// a conditional (`ChessTrainer`'s `TrainingDynamicsGraph`) only on a step
/// that asks for them: every fixed step-line step
/// (`TrainingStepLineSchedule.isFixedLineStep`), and any step a line writer
/// requests (`ChessTrainer.requestDynamicsSample`) — the command-line runners
/// for every step that may write the next line
/// (`TrainingStepLineSchedule.shouldSampleStep`; the line itself is still
/// decided at the step's end, so lines and results.json rows do not move),
/// the GUI shortly before its time-based line is due (its ticker polls
/// asynchronously, so that sample is a step or a few before the line; the
/// line names the step the
/// values come from). What it gives up: the window's mean and max — a burst
/// between two lines no longer shows. The gradient clip, the global norms
/// and the update itself are computed every step, as before; none of them
/// reads these sums.
struct TrainingDynamicsLayout: Sendable, Equatable {
    /// One per logged layer, in first-appearance order of the tensor names.
    let layerNames: [String]
    /// For each trainable tensor (graph order), the index of its layer.
    let layerIndexOfTensor: [Int]

    /// Groups tensor names into layers by dropping a trailing `.weight` /
    /// `.bias` component; any other name is its own layer.
    init(tensorNames: [String]) {
        var names: [String] = []
        var indexOfName: [String: Int] = [:]
        var layerIndexOfTensor: [Int] = []
        layerIndexOfTensor.reserveCapacity(tensorNames.count)
        for tensorName in tensorNames {
            let layer = Self.layerName(ofTensor: tensorName)
            if let existing = indexOfName[layer] {
                layerIndexOfTensor.append(existing)
            } else {
                indexOfName[layer] = names.count
                layerIndexOfTensor.append(names.count)
                names.append(layer)
            }
        }
        self.layerNames = names
        self.layerIndexOfTensor = layerIndexOfTensor
    }

    /// Per layer, whether any of its tensors trains with momentum, given
    /// the graph-order indices of the tensors that do not. Computed once per
    /// training-graph build (the trainer keeps it), not per sampled step.
    func layerHasMomentum(momentumFreeTensors: Set<Int>) -> [Bool] {
        var hasMomentum = [Bool](repeating: false, count: layerNames.count)
        for tensor in layerIndexOfTensor.indices where !momentumFreeTensors.contains(tensor) {
            hasMomentum[layerIndexOfTensor[tensor]] = true
        }
        return hasMomentum
    }

    static func layerName(ofTensor tensorName: String) -> String {
        for suffix in [".weight", ".bias"] where tensorName.hasSuffix(suffix) && tensorName.count > suffix.count {
            return String(tensorName.dropLast(suffix.count))
        }
        return tensorName
    }
}

/// The per-tensor sums one step reports, in the order the graph writes them.
/// The two old-velocity sums are of μ·v_old, the operand the update uses
/// (`ChessTrainer.buildTrainingDynamics`): only their cosine is reported,
/// which is cos(g, v_old) for μ > 0 and undefined at μ = 0.
enum TrainingDynamicsSums {
    static let gradientSquared = 0
    static let gradientDotOldVelocity = 1
    static let oldVelocitySquared = 2
    static let newVelocitySquared = 3
    static let updateSquared = 4
    static let weightSquared = 5
    static let componentCount = 6
}

/// One sampled step's per-layer reading: pure (`TrainingDynamicsLog` keeps
/// the latest one under a lock). Every rule is pinned by
/// `TrainingDynamicsTests`.
struct TrainingDynamicsSample: Sendable, Equatable {
    enum RecordError: Error, Equatable {
        /// The step's vector is not `tensorCount × componentCount` long.
        case wrongLength(expected: Int, got: Int)
    }

    /// One layer's reading at the sampled step. nil fields are undefined
    /// there (see `TrainingDynamicsLayout`'s doc).
    struct LayerReading: Sendable, Equatable {
        let gradientNorm: Double
        let velocityNorm: Double
        /// ‖Δw‖ / ‖w‖; nil when ‖w‖ = 0.
        let relativeUpdate: Double?
        /// cos(g, v_old), clamped to [−1, 1]; nil when ‖g‖ or ‖v_old‖ is 0.
        let cosine: Double?
        /// False for a layer whose every tensor trains without momentum:
        /// `velocityNorm` and `cosine` do not apply (printed `n/a`).
        let hasMomentum: Bool
    }

    /// The trainer step whose update these sums describe.
    let trainerStep: Int
    let layout: TrainingDynamicsLayout
    /// Sums the graph reported as NaN or ±∞, over every tensor.
    let nonFiniteSums: Int
    /// One per layer in `layout.layerNames` order; nil for a layer with a
    /// non-finite sum (printed `nonfinite`, never a number made from it).
    let layers: [LayerReading?]
    /// The whole network as one layer (all tensors' sums added); nil when
    /// any sum is non-finite.
    let network: LayerReading?
    /// Σg² per trainable tensor (graph order), as reported: what the Engram
    /// step line reads the tables' gradient share from, so a line's
    /// `[DYNAMICS]` and `grad_share=` come from one sample.
    let tensorGradientSquared: [Float]

    /// The reading of one step's per-tensor sums (`TrainingDynamicsSums`
    /// order, tensors in graph order), every tensor trained with momentum.
    init(trainerStep: Int, layout: TrainingDynamicsLayout, stepSums sums: [Float]) throws {
        try self.init(trainerStep: trainerStep, layout: layout, stepSums: sums,
                      layerHasMomentum: [Bool](repeating: true, count: layout.layerNames.count))
    }

    /// The reading of one step's per-tensor sums; `layerHasMomentum` (one per
    /// layer, `TrainingDynamicsLayout.layerHasMomentum`) is false for a layer
    /// whose tensors train without momentum (their velocity sums are zero and
    /// mean nothing).
    init(trainerStep: Int, layout: TrainingDynamicsLayout, stepSums sums: [Float],
         layerHasMomentum: [Bool]) throws {
        guard layerHasMomentum.count == layout.layerNames.count else {
            throw RecordError.wrongLength(expected: layout.layerNames.count, got: layerHasMomentum.count)
        }
        let tensorCount = layout.layerIndexOfTensor.count
        let components = TrainingDynamicsSums.componentCount
        let expected = tensorCount * components
        guard sums.count == expected else {
            throw RecordError.wrongLength(expected: expected, got: sums.count)
        }
        var perLayer = [Double](repeating: 0, count: layout.layerNames.count * components)
        var layerFinite = [Bool](repeating: true, count: layout.layerNames.count)
        var whole = [Double](repeating: 0, count: components)
        var nonFinite = 0
        for tensor in 0..<tensorCount {
            let layer = layout.layerIndexOfTensor[tensor]
            for component in 0..<components {
                let value = sums[tensor * components + component]
                guard value.isFinite else {
                    nonFinite += 1
                    layerFinite[layer] = false
                    continue
                }
                perLayer[layer * components + component] += Double(value)
                whole[component] += Double(value)
            }
        }
        self.trainerStep = trainerStep
        self.layout = layout
        self.tensorGradientSquared = (0..<tensorCount).map { sums[$0 * components + TrainingDynamicsSums.gradientSquared] }
        self.nonFiniteSums = nonFinite
        self.layers = layout.layerNames.indices.map { layer in
            guard layerFinite[layer] else { return nil }
            return Self.reading(Array(perLayer[(layer * components)..<((layer + 1) * components)]),
                                hasMomentum: layerHasMomentum[layer])
        }
        self.network = nonFinite == 0 ? Self.reading(whole, hasMomentum: true) : nil
    }

    private static func reading(_ s: [Double], hasMomentum: Bool) -> LayerReading {
        let gradientNorm = s[TrainingDynamicsSums.gradientSquared].squareRoot()
        let oldVelocityNorm = s[TrainingDynamicsSums.oldVelocitySquared].squareRoot()
        let weightNorm = s[TrainingDynamicsSums.weightSquared].squareRoot()
        var cosine: Double?
        if gradientNorm > 0 && oldVelocityNorm > 0 {
            // Rounding can push |cos| a hair past 1; clamp it.
            let raw = s[TrainingDynamicsSums.gradientDotOldVelocity] / (gradientNorm * oldVelocityNorm)
            cosine = min(1, max(-1, raw))
        }
        return LayerReading(
            gradientNorm: gradientNorm,
            velocityNorm: s[TrainingDynamicsSums.newVelocitySquared].squareRoot(),
            relativeUpdate: weightNorm > 0 ? s[TrainingDynamicsSums.updateSquared].squareRoot() / weightNorm : nil,
            cosine: hasMomentum ? cosine : nil,
            hasMomentum: hasMomentum)
    }

    /// The `[DYNAMICS]` line: `trainerStep=<N> nonFinite=<k>` then, for the
    /// whole network (`all`) and each layer in graph order,
    /// `<layer>=g:<‖g‖>,v:<‖v‖>,dww:<‖Δw‖/‖w‖>,cos:<cos>` — `-` for an
    /// undefined value, `nonfinite` for a layer with a non-finite sum.
    var line: String {
        var parts = ["[DYNAMICS] trainerStep=\(trainerStep) nonFinite=\(nonFiniteSums)"]
        parts.append("all=" + Self.fields(network))
        for (index, name) in layout.layerNames.enumerated() {
            parts.append("\(name)=" + Self.fields(layers[index]))
        }
        return parts.joined(separator: " ")
    }

    static func fields(_ reading: LayerReading?) -> String {
        guard let r = reading else { return "nonfinite" }
        func number(_ value: Double) -> String { String(format: "%.4g", value) }
        guard r.hasMomentum else {
            return "g:\(number(r.gradientNorm)),v:n/a,dww:\(r.relativeUpdate.map(number) ?? "-"),cos:n/a"
        }
        return "g:\(number(r.gradientNorm)),v:\(number(r.velocityNorm))"
            + ",dww:\(r.relativeUpdate.map(number) ?? "-"),cos:\(r.cosine.map(number) ?? "-")"
    }
}

/// The trainer's latest sample under a lock: the trainer records on its
/// execution queue after each sampled step; a path's step-line code drains
/// it from wherever it runs. One per trainer, so GUI, corpus replay and
/// train-vs-UCI read the same samples.
///
/// One slot, not a queue: a line reports the newest sample since the previous
/// line. Two samples between lines happen only when the GUI's ticker misses
/// a fixed step's poll or a requested sample lands next to a fixed step; the
/// older one is then not logged (`replacedUndrained` counts them on the next
/// line's sample, never silently).
final class TrainingDynamicsLog: @unchecked Sendable {
    private struct State {
        var latest: TrainingDynamicsSample?
        var replacedUndrained = 0
    }
    private let lock = OSAllocatedUnfairLock(initialState: State())
    let layout: TrainingDynamicsLayout

    init(layout: TrainingDynamicsLayout) {
        self.layout = layout
    }

    /// Keeps one sampled step's reading as the latest. A wrong-length vector
    /// is a build/layout mismatch and throws.
    func record(trainerStep: Int, stepSums sums: [Float]) throws {
        try record(trainerStep: trainerStep, stepSums: sums,
                   layerHasMomentum: [Bool](repeating: true, count: layout.layerNames.count))
    }

    /// `record(trainerStep:stepSums:)` for a trainer whose layers' momentum
    /// is `layerHasMomentum` (`TrainingDynamicsLayout.layerHasMomentum`,
    /// computed once per graph build).
    func record(trainerStep: Int, stepSums sums: [Float], layerHasMomentum: [Bool]) throws {
        let sample = try TrainingDynamicsSample(trainerStep: trainerStep, layout: layout, stepSums: sums,
                                                layerHasMomentum: layerHasMomentum)
        lock.withLock { state in
            if state.latest != nil { state.replacedUndrained += 1 }
            state.latest = sample
        }
    }

    /// The newest sample since the previous drain and how many undrained
    /// samples it displaced (nil if none); the slot is then empty.
    func drain() -> (sample: TrainingDynamicsSample, replacedUndrained: Int)? {
        lock.withLock { state in
            guard let sample = state.latest else { return nil }
            let replaced = state.replacedUndrained
            state.latest = nil
            state.replacedUndrained = 0
            return (sample, replaced)
        }
    }

    /// A drained sample's `[DYNAMICS]` line, with ` replacedUndrained=<n>`
    /// appended when newer samples displaced older ones in between.
    static func line(_ drained: (sample: TrainingDynamicsSample, replacedUndrained: Int)) -> String {
        drained.sample.line + (drained.replacedUndrained > 0 ? " replacedUndrained=\(drained.replacedUndrained)" : "")
    }

    /// The step line's one drain: its `[DYNAMICS]` line and the sample (nil:
    /// none) that the line's `[ENGRAM] step` gradient share is then read
    /// from, so the two can never describe different steps.
    ///
    /// `requiringStep`: the command-line runners pass their line's trainer
    /// step — a sample from another step (one taken for a time-based line
    /// that then fell on a later step) is reported and discarded instead of
    /// standing in for this line's. The GUI passes nil: its sample is the
    /// newest since its previous line, named by its own step.
    func takeStepLineSample(lineTrainerStep: Int, requiringStep: Int?) -> (line: String, sample: TrainingDynamicsSample?) {
        guard let drained = drain() else {
            return (Self.noSampleLine(lineTrainerStep: lineTrainerStep), nil)
        }
        if let requiringStep, drained.sample.trainerStep != requiringStep {
            return (Self.noSampleLine(lineTrainerStep: lineTrainerStep)
                        + " discardedSampleStep=\(drained.sample.trainerStep)", nil)
        }
        return (Self.line(drained), drained.sample)
    }

    /// The `[DYNAMICS]` line of a step line with no sample to report (none
    /// landed since the previous line, e.g. a resumed session's first GUI
    /// line before its requested sample's step ran): written so the absence
    /// reads as what it is, beside a `grad_share=--`.
    static func noSampleLine(lineTrainerStep: Int) -> String {
        "[DYNAMICS] noSample lineTrainerStep=\(lineTrainerStep)"
    }
}

/// The training graph's `[DYNAMICS]` sums and the per-step switch that
/// computes them (`ChessTrainer.buildTrainingDynamics`).
///
/// The switch is an fp32 `[1]` placeholder (the training graph's other
/// per-step inputs are fp32 scalars too) compared against 0.5 for the
/// conditional's predicate; the two values it is ever fed are built once
/// here, so a step binds one of two resident buffers and writes nothing.
struct TrainingDynamicsGraph {
    /// What the conditional reads for one trainable tensor, by how it trains.
    enum TensorInputs {
        case momentum(MomentumInputs)
        case withoutMomentum(WithoutMomentumInputs)
        case touchedRows(TouchedRowsInputs)
    }

    /// A tensor stepped whole without momentum (an Engram table under
    /// `engram_table_momentum` off and `dense`).
    struct WithoutMomentumInputs {
        let gradient: MPSGraphTensor
        /// Δw (fp32).
        let update: MPSGraphTensor
        /// Read inside the conditional it holds w_new.
        let optWeightAfterStep: MPSGraphTensor
    }

    /// A tensor stepped whole with momentum: the update's operands as the
    /// step computed them, before its assigns.
    struct MomentumInputs {
        /// The gradient as the backward pass produced it (any dtype).
        let gradient: MPSGraphTensor
        /// μ·v_old, the momentum the step carries over (fp32).
        let scaledOldVelocity: MPSGraphTensor
        /// Δw, the step subtracted from the weight (fp32).
        let update: MPSGraphTensor
        /// The weight the update applies to (the fp32 master under reduced
        /// precision); read inside the conditional it holds w_new.
        let optWeightAfterStep: MPSGraphTensor
        /// Σv_new² of this tensor, the scalar the global velocity norm sums.
        let newVelocitySquaredSum: MPSGraphTensor
    }

    /// An Engram table under `touched_rows` (no momentum): per padded slot
    /// `[P, W]`, as the step computed them before its scatters.
    struct TouchedRowsInputs {
        /// Per unique row, the gradient the batch gave it (the dense
        /// gradient's non-zero rows; padding slots hold zero).
        let uniqueRowGradient: MPSGraphTensor
        /// Δw per slot (fp32; padding slots repeat the last real row's).
        let update: MPSGraphTensor
        /// w_old and w_new per slot (fp32).
        let oldRows: MPSGraphTensor
        let newRows: MPSGraphTensor
        /// `[P, 1]` fp32, 1 for a real slot, 0 for padding.
        let realSlotMask: MPSGraphTensor
        /// The whole updated weight (the fp32 master under reduced
        /// precision); read inside the conditional it holds w_new.
        let optWeightAfterStep: MPSGraphTensor
    }

    /// `[componentCount × trainables]`: the sums on a sampled step, zeros
    /// (never read) on any other.
    let sums: MPSGraphTensor
    let flagPlaceholder: MPSGraphTensor
    let sampleTensorData: MPSGraphTensorData
    let skipTensorData: MPSGraphTensorData

    init(sums: MPSGraphTensor, flagPlaceholder: MPSGraphTensor, device: MTLDevice) {
        self.sums = sums
        self.flagPlaceholder = flagPlaceholder
        self.sampleTensorData = Self.flagData(1, device: device, label: "trainer.scalar.dynamicsSample(on)")
        self.skipTensorData = Self.flagData(0, device: device, label: "trainer.scalar.dynamicsSample(off)")
    }

    /// The flag's data for a step that does (`true`) or does not sample.
    func flag(sample: Bool) -> MPSGraphTensorData {
        sample ? sampleTensorData : skipTensorData
    }

    private static func flagData(_ value: Float, device: MTLDevice, label: String) -> MPSGraphTensorData {
        let array = MPSNDArray(device: device, descriptor: MPSNDArrayDescriptor(dataType: .float32, shape: [1]))
        array.label = label
        var stored = value
        array.writeBytes(&stored, strideBytes: nil)
        return MPSGraphTensorData(array)
    }
}
