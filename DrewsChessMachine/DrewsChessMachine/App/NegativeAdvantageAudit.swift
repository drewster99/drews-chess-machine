import Foundation

/// B6, the negative-advantage audit's arithmetic
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, "B1-B6"): what the
/// unlikelihood branch of the policy loss pushes on, per sample, from one
/// forward pass of an offline trainer snapshot (`NegativeAdvantageAuditCLI`).
///
/// **The two branches** (`ChessTrainer`'s policy loss, `HeadLossGraph`), per
/// sample with normalized advantage Â and p = softmax over every policy cell
/// (the loss reads the raw, centered logits, not the legal-masked ones):
/// - positive: `max(0, Â) · CE(t, p)`, t the fixed-total label-smoothed
///   target `(1 − ε)·onehot(played) + ε·uniform(legal)`, renormalized;
/// - unlikelihood: `max(0, −Â) · valid · −log Σ_{legal j ≠ played} p_j`,
///   `valid` = more than one legal move.
///
/// **Their gradients at the logits are analytic** (labelled so: a gradient
/// share at the logits, not at the parameters): ∂CE(t, p)/∂z = p − t, and
/// ∂(−log Σ_S p)/∂z = p − q with q = p restricted to S and renormalized. The
/// plan wrote the positive branch with the one-hot target; the trainer's
/// target is smoothed, and ε = 0 gives the plan's form. Centering the logits
/// changes neither (both gradients sum to zero over the cells).
///
/// **The advantage** is the trainer's: `A = z − v`, z the outcome after the
/// trainer's draw-penalty rewrite (`ChessTrainer.applyDrawPenalty`), v the
/// trainer network's own value baseline (`computeValueBaselineGPU`, the
/// function the training step uses); normalized by
/// `sqrt(max(E[A²], advantagePowerFloor) + advantageNormEpsilon)` over the
/// batch, the training graph's constants.
enum NegativeAdvantageAudit {
    /// The batch's raw advantages, their mean square (before the floor, as
    /// the trainer reports `advantageMeanSquare`) and the normalized ones.
    static func advantages(outcomes z: [Float], baseline v: [Float]) -> (raw: [Double], meanSquare: Double, normalized: [Double]) {
        let raw = zip(z, v).map { Double($0) - Double($1) }
        let meanSquare = raw.isEmpty ? 0 : raw.reduce(0.0) { $0 + $1 * $1 } / Double(raw.count)
        let rms = (max(meanSquare, ChessTrainer.advantagePowerFloor) + ChessTrainer.advantageNormEpsilon).squareRoot()
        return (raw, meanSquare, raw.map { $0 / rms })
    }

    /// Softmax over every cell, in Float64.
    static func softmax(_ logits: [Float]) -> [Double] {
        let top = Double(logits.max() ?? 0)
        var out = logits.map { exp(Double($0) - top) }
        let total = out.reduce(0, +)
        for i in out.indices { out[i] /= total }
        return out
    }

    /// The fixed-total positive target over `cells` cells.
    static func positiveTarget(cells: Int, legal: [Int], played: Int, epsilon: Double) -> [Double] {
        var target = [Double](repeating: 0, count: cells)
        let share = epsilon / Double(max(legal.count, 1))
        for index in legal { target[index] += share }
        target[played] += 1 - epsilon
        let total = target.reduce(0, +)
        return target.map { $0 / total }
    }

    /// The positive branch's loss term (unweighted): CE(t, softmax(z)).
    static func positiveLoss(logits: [Float], legal: [Int], played: Int, epsilon: Double) -> Double {
        let p = softmax(logits)
        let t = positiveTarget(cells: logits.count, legal: legal, played: played, epsilon: epsilon)
        return zip(t, p).reduce(0.0) { $1.0 > 0 ? $0 - $1.0 * log($1.1) : $0 }
    }

    /// The unlikelihood term (unweighted): −log Σ_{legal j ≠ played} p_j, 0
    /// with a single legal move.
    static func unlikelihoodLoss(logits: [Float], legal: [Int], played: Int) -> Double {
        let others = legal.filter { $0 != played }
        guard !others.isEmpty else { return 0 }
        let p = softmax(logits)
        return -log(others.reduce(0.0) { $0 + p[$1] })
    }

    /// Both branches' gradients at the logits, weighted by their advantage
    /// factors (`max(0, Â)`, `max(0, −Â)·valid`).
    static func branchGradients(logits: [Float], legal: [Int], played: Int, normalizedAdvantage a: Double,
                                epsilon: Double) -> (positive: [Double], negative: [Double]) {
        let p = softmax(logits)
        let positiveWeight = max(0, a)
        let others = legal.filter { $0 != played }
        let negativeWeight = others.isEmpty ? 0 : max(0, -a)
        var positive = [Double](repeating: 0, count: logits.count)
        if positiveWeight > 0 {
            let t = positiveTarget(cells: logits.count, legal: legal, played: played, epsilon: epsilon)
            for i in positive.indices { positive[i] = positiveWeight * (p[i] - t[i]) }
        }
        var negative = [Double](repeating: 0, count: logits.count)
        if negativeWeight > 0 {
            let mass = others.reduce(0.0) { $0 + p[$1] }
            for i in negative.indices { negative[i] = negativeWeight * p[i] }
            for j in others { negative[j] -= negativeWeight * p[j] / mass }
        }
        return (positive, negative)
    }

    static func norm(_ values: [Double]) -> Double {
        values.reduce(0.0) { $0 + $1 * $1 }.squareRoot()
    }
}
