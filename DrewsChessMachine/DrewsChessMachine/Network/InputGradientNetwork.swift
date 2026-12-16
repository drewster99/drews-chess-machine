import Foundation
import MetalPerformanceShadersGraph

/// F5, the input-gradient graph (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`
/// F5, phase 9): ∂(frozen logit margin)/∂(input planes), built into an fp32
/// inference network the way `GraphAudit` builds `gradients(of:with:)`.
///
/// **The margin.** For a position with accepted moves A (those legal in it)
/// and a frozen rival r, margin = logsumexp(z_A) − z_r over the raw policy
/// logits z: `PolicyMargin`'s frozen margin, the quantity A6 attributes.
/// MPSGraph has no gradient rule for `reductionMaximum` and no stop-gradient,
/// so a hand-built stable logsumexp cannot sit on a differentiated path
/// (`HeadLossGraph.unlikelihoodPerPosition` met the same limit). The fused
/// `softMaxCrossEntropy` supplies it: with t uniform over A and every cell
/// outside A pushed to −1e9 (for logits far below 1e9 in magnitude those
/// cells carry no softmax mass; every pass checks the margin against
/// `PolicyMargin` on its own logits, `InputGradientNetwork.marginsAgree`),
/// CE(t, z + mask) = lse_A(z) − Σ t·z. Adding Σ (t − e_r)·z
/// leaves lse_A(z) − z_r. Its gradient with respect to z is softmax_A(z) − e_r,
/// the margin's own.
///
/// **Why fp32.** The gradient is wanted of the network's function, not of its
/// bf16 rounding: a bf16 backward pass would round every activation and every
/// partial product. The fp32 network holds the checkpoint's stored weights
/// (fp32 tensors, which bf16 production rounds), so it differs from production
/// in the weights' and the activations' precision; how much is measured and
/// bounded
/// (`InputGradientNetwork.maximumSolveDifferenceFraction`), never assumed 0.
///
/// **Positions are independent.** BN runs on its running statistics and SE
/// pools within a position, so the gradient of the batch's summed margin with
/// respect to a position's planes is that position's own margin gradient.
///
/// **Engram.** An Engram branch's rows are gathered at indices hashed from the
/// planes on the CPU and fed as Int32, so the gradient does not reach the
/// planes through the memory: on an Engram model it is "trunk only", and
/// occlusion is the method (`InputGradientNetwork.trunkOnly`).
struct InputGradientGraph {
    /// `[batch, policySize]` fp32: each position's uniform target over its
    /// accepted moves (`InputGradientNetwork.acceptedTargets`); 0 elsewhere.
    let acceptedTargetPlaceholder: MPSGraphTensor
    /// `[batch]` Int32: each position's frozen rival policy index.
    let rivalPlaceholder: MPSGraphTensor
    /// `[batch]` fp32: logsumexp(z_A) − z_r.
    let margin: MPSGraphTensor
    /// The margin's gradient with respect to the board input, the input's
    /// shape (`[batch, planes, 8, 8]`).
    let inputGradient: MPSGraphTensor

    /// The additive mask that keeps a cell out of the accepted softmax: the
    /// legal-move masking's value (exp(z − 1e9 − max) underflows to 0 for any
    /// logit far below 1e9; each pass checks the margin it gives).
    static let excludedCellBias: Double = -1e9

    init(graph g: MPSGraph, input: MPSGraphTensor, policyLogits z: MPSGraphTensor) {
        let policySize = NSNumber(value: ChessNetwork.policySize)
        let target = g.placeholder(shape: [-1, policySize], dataType: .float32, name: "input_gradient_accepted_target")
        let rival = g.placeholder(shape: [-1], dataType: .int32, name: "input_gradient_rival")
        let rivalOneHot = g.oneHot(withIndicesTensor: rival, depth: ChessNetwork.policySize, dataType: .float32,
                                   name: "input_gradient_rival_one_hot")
        let zero = g.constant(0, dataType: .float32)
        let excluded = g.constant(Self.excludedCellBias, dataType: .float32)
        let accepted = g.greaterThan(target, zero, name: "input_gradient_accepted")
        let mask = g.select(predicate: accepted, trueTensor: zero, falseTensor: excluded, name: "input_gradient_accepted_mask")
        let acceptedLogits = g.addition(z, mask, name: "input_gradient_accepted_logits")
        // lse_A(z) − Σ t·z.
        let crossEntropy = g.softMaxCrossEntropy(acceptedLogits, labels: target, axis: 1, reuctionType: .none,
                                                 name: "input_gradient_accepted_ce")
        // Σ (t − e_r)·z.
        let linear = g.reductionSum(
            with: g.multiplication(g.subtraction(target, rivalOneHot, name: "input_gradient_weights"), z,
                                   name: "input_gradient_weighted_logits"),
            axis: 1, name: "input_gradient_linear")
        let margin = g.reshape(
            g.addition(g.reshape(crossEntropy, shape: [-1, 1], name: "input_gradient_ce_column"), linear,
                       name: "input_gradient_margin_column"),
            shape: [-1], name: "input_gradient_margin")
        let total = g.reductionSum(with: margin, axes: [0], name: "input_gradient_margin_sum")
        let gradients = g.gradients(of: total, with: [input], name: "input_gradient")
        guard let inputGradient = gradients[input] else {
            preconditionFailure("MPSGraph returned no gradient for the board input, which the margin reads")
        }
        acceptedTargetPlaceholder = target
        rivalPlaceholder = rival
        self.margin = margin
        self.inputGradient = inputGradient
    }
}

/// Building and reading F5's network: the pure parts the saliency command
/// (`SaliencyCLI`) and the tests share.
enum InputGradientNetwork {
    /// The fp32 network's solve bits may differ from production's on at most
    /// this fraction of puzzles (decision in `insight-plan-notes.md` "Phase
    /// 9"): the analysis network differs from production by name (fp32
    /// activations), bounded and recorded.
    static let maximumSolveDifferenceFraction = 0.02

    /// The finite-difference check's step on a continuous plane, and its
    /// tolerance: |FD − g| ≤ relative·max(|g|, |FD|) + absolute. R-mxrv's
    /// margin is strongly curved in the halfmove-clock plane (all 64 squares
    /// move together): on 48 large-set puzzles the central difference's median
    /// relative error was 5 % at a step of 1e-2 and 0.15 % at 1e-3, where fp32
    /// rounding still sits below it (0.13 % at 3e-4;
    /// `experiments/20261214-network-insight/phase9/fd-step-diagnostic.txt`).
    static let finiteDifferenceStep: Float = 1e-3
    static let finiteDifferenceRelativeTolerance = 5e-2
    static let finiteDifferenceAbsoluteTolerance = 2e-3
    /// The share of positions whose plane-17 check must agree (curvature left
    /// at the step, and ReLU kinks in a ReLU model).
    static let finiteDifferenceRequiredAgreement = 0.99

    /// |FD − g| / max(|g|, |FD|, absolute tolerance): the check's error on one
    /// position, for the reports' distribution.
    static func relativeError(gradient: Double, finiteDifference: Double) -> Double {
        abs(finiteDifference - gradient) / max(abs(gradient), abs(finiteDifference), finiteDifferenceAbsoluteTolerance)
    }

    /// The fp32 input-gradient network of `architecture` holding `weights`
    /// (a model file's base tensors: trainables then BN running statistics).
    static func make(architecture: NetworkArchitecture, weights: [[Float]], label: String) throws -> ChessNetwork {
        let fp32 = try architecture.withComputeDataType(.float32, tail: nil)
        let network = try ChessNetwork(arch: fp32, bnMode: .inference, initialization: .overwrittenByLoad)
        try network.enableInputGradient()
        network.commandQueue.label = label
        let baseCount = network.trainableVariables.count + network.bnRunningStatsVariables.count
        guard weights.count >= baseCount else {
            throw ChessNetworkError.weightPlanMismatch("the weights hold \(weights.count) tensors, fewer than the network's \(baseCount)")
        }
        try runBlocking { try await network.loadWeights(Array(weights.prefix(baseCount))) }
        return network
    }

    /// Whether a gradient of `architecture` reaches the planes only through
    /// the trunk (an Engram branch's rows are hashed from the planes on the
    /// CPU, so the memory path has no gradient).
    static func trunkOnly(_ architecture: NetworkArchitecture) -> Bool {
        !(architecture.engram?.branches.isEmpty ?? true)
    }

    /// Each position's uniform target over `accepted` (policy indices),
    /// `positions × policySize`. A position with no accepted index is refused:
    /// its margin does not exist.
    static func acceptedTargets(_ accepted: [[Int]]) throws -> [Float] {
        let size = ChessNetwork.policySize
        var out = [Float](repeating: 0, count: accepted.count * size)
        for (row, indices) in accepted.enumerated() {
            let unique = Set(indices)
            guard !unique.isEmpty, unique.allSatisfy({ (0..<size).contains($0) }) else {
                throw ChessNetworkError.inputGradientRefused("position \(row) has no accepted move in 0..<\(size)")
            }
            let weight = 1 / Float(unique.count)
            for index in unique { out[row * size + index] = weight }
        }
        return out
    }

    /// The first row of `targets` that is not a distribution (non-negative,
    /// summing to 1 within fp32 rounding) with mass off its rival, or nil.
    /// The graph's margin is lse_A − z_r only for such a target.
    static func firstInvalidTargetRow(_ targets: [Float], rivals: [Int32]) -> Int? {
        let size = ChessNetwork.policySize
        for row in rivals.indices {
            var sum = 0.0
            var valid = targets[row * size + Int(rivals[row])] == 0
            for k in (row * size)..<((row + 1) * size) {
                let t = targets[k]
                guard t.isFinite, t >= 0 else { valid = false; break }
                sum += Double(t)
            }
            if !valid || abs(sum - 1) > 1e-5 { return row }
        }
        return nil
    }

    /// The largest |graph margin − `PolicyMargin`'s frozen margin of the same
    /// logits| a pass may show: the graph computes it in fp32 through a fused
    /// softmax with a finite −1e9 mask, `PolicyMargin` in Float64 over the
    /// accepted moves and the rival only. Beyond it (a logit so large the mask
    /// no longer excludes its cell) the pass is refused.
    static let marginAgreementTolerance = 1e-3

    static func marginsAgree(graph: Double, reference: Double) -> Bool {
        graph.isFinite && reference.isFinite && abs(graph - reference) <= marginAgreementTolerance * max(1, abs(reference))
    }

    /// How far below the best accepted logit every masked cell must stay for
    /// the mask to exclude it: exp(−50) ≈ 2e-22 of softmax mass. A matching
    /// margin alone does not prove it (a masked cell tied with the accepted
    /// ones halves their gradient while the margin's log 2 vanishes in a 1e9
    /// margin), so each row is checked on its logits.
    static let maskExclusionMargin: Float = 50

    /// Whether every cell outside the accepted moves, pushed down by the mask
    /// in Float as the graph does, stays `maskExclusionMargin` below the best
    /// accepted logit, compared in Double (Float spacing near 1e9 is 64, so a
    /// Float comparison could not see a gap of 50) (`logits` is one
    /// position's raw policy).
    static func maskExcludes(logits: ArraySlice<Float>, accepted: [Int]) -> Bool {
        let acceptedCells = Set(accepted)
        guard let best = accepted.map({ logits[logits.startIndex + $0] }).max() else { return false }
        var excludedTop = -Float.infinity
        for (offset, logit) in logits.enumerated() where !acceptedCells.contains(offset) {
            excludedTop = max(excludedTop, logit)
        }
        guard excludedTop > -.infinity else { return true }
        let masked = excludedTop + Float(InputGradientGraph.excludedCellBias)
        return Double(best) - Double(masked) >= Double(maskExclusionMargin)
    }

    /// The plane of `encoding` whose analyzer label is `label`
    /// (`InputEncoding.planes`, the one per-plane table).
    static func planeIndex(analyzerLabel label: String, encoding: InputEncoding) -> Int? {
        encoding.planes.firstIndex { $0.analyzerLabel == label }
    }

    /// Gradient × input of one position, split as A6 reports it: per board
    /// square over the `.perSquare` planes only, and one "whole-board planes"
    /// number for every broadcast and constant plane (castling, halfmove
    /// clock, repetition, the edge marker), which describes the whole board
    /// and is never spread over squares. Their sum is Σ g·x over every
    /// element.
    struct Attribution: Equatable, Sendable {
        /// By `GameState.board` square (row 0 = rank 8).
        let squares: [Double]
        let wholeBoard: Double
    }

    /// `gradient` and `planes` are one position's `[planes, 8, 8]` (encoder
    /// frame); `mover` maps encoder squares back to board squares.
    static func attribution(gradient: ArraySlice<Float>, planes: ArraySlice<Float>, encoding: InputEncoding,
                            mover: PieceColor) -> Attribution {
        let table = encoding.planes
        precondition(gradient.count == table.count * 64 && planes.count == gradient.count,
                     "attribution of \(gradient.count) gradient and \(planes.count) plane values for \(table.count) planes")
        let g0 = gradient.startIndex
        let x0 = planes.startIndex
        var squares = [Double](repeating: 0, count: 64)
        var wholeBoard = 0.0
        let boardSquare = (0..<64).map { ActivationPatching.boardSquare(encoder: $0, mover: mover) }
        for (plane, description) in table.enumerated() {
            for square in 0..<64 {
                let k = plane * 64 + square
                let product = Double(gradient[g0 + k]) * Double(planes[x0 + k])
                switch description.fill {
                case .perSquare: squares[boardSquare[square]] += product
                case .broadcast, .constant: wholeBoard += product
                }
            }
        }
        return Attribution(squares: squares, wholeBoard: wholeBoard)
    }

    /// Whether a central difference agrees with the gradient it checks.
    static func agrees(gradient: Double, finiteDifference: Double) -> Bool {
        guard gradient.isFinite, finiteDifference.isFinite else { return false }
        let scale = max(abs(gradient), abs(finiteDifference))
        return abs(finiteDifference - gradient) <= finiteDifferenceRelativeTolerance * scale + finiteDifferenceAbsoluteTolerance
    }

    /// `boards` (`count` positions) with plane `plane` moved by `delta` on
    /// every square.
    static func shifting(plane: Int, by delta: Float, in boards: [Float], planesPerPosition: Int) -> [Float] {
        var out = boards
        let width = planesPerPosition * 64
        for row in 0..<(boards.count / width) {
            for square in 0..<64 { out[row * width + plane * 64 + square] += delta }
        }
        return out
    }
}
