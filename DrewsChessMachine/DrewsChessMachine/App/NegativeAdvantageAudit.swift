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
        // log p from the log-sum-exp, finite where p itself underflows.
        let normalizer = logSumExp(logits.map(Double.init))
        let t = positiveTarget(cells: logits.count, legal: legal, played: played, epsilon: epsilon)
        return zip(t, logits).reduce(0.0) { $1.0 > 0 ? $0 - $1.0 * (Double($1.1) - normalizer) : $0 }
    }

    /// The unlikelihood term (unweighted): −log Σ_{legal j ≠ played} p_j =
    /// logsumexp(z) − logsumexp(z over the other legal moves), as the graph
    /// computes it (two log-sum-exps, finite even when the other moves'
    /// probabilities underflow); 0 with a single legal move.
    static func unlikelihoodLoss(logits: [Float], legal: [Int], played: Int) -> Double {
        let others = legal.filter { $0 != played }
        guard !others.isEmpty else { return 0 }
        return logSumExp(logits.map(Double.init)) - logSumExp(others.map { Double(logits[$0]) })
    }

    static func logSumExp(_ values: [Double]) -> Double {
        guard let top = values.max() else { return -.infinity }
        return top + log(values.reduce(0.0) { $0 + exp($1 - top) })
    }

    /// The softmax restricted to `cells` (its own maximum subtracted), as a
    /// map from cell to probability.
    static func restrictedSoftmax(_ logits: [Float], cells: [Int]) -> [Int: Double] {
        guard let top = cells.map({ Double(logits[$0]) }).max() else { return [:] }
        let weights = cells.map { exp(Double(logits[$0]) - top) }
        let total = weights.reduce(0, +)
        return Dictionary(uniqueKeysWithValues: zip(cells, weights.map { $0 / total }))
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
            for i in positive.indices where i != played { positive[i] = positiveWeight * (p[i] - t[i]) }
            // The components sum to zero; the played cell's is formed from the
            // others, not as p − t of two numbers near 1, which would round a
            // tiny gradient away.
            positive[played] = -positive.indices.reduce(0.0) { $1 == played ? $0 : $0 + positive[$1] }
        }
        var negative = [Double](repeating: 0, count: logits.count)
        if negativeWeight > 0 {
            // ∂/∂z of −log Σ_S p = p − q, q = p restricted to S (the other
            // legal moves) and renormalized. On S, p_j − q_j = −q_j · P(not S):
            // computed so, never as the difference of two numbers near 1, and
            // q from S's own log-sum-exp, so neither underflow nor rounding
            // loses the gradient. Off S the gradient is p itself.
            let q = restrictedSoftmax(logits, cells: others)
            let outside = p.indices.reduce(0.0) { q[$1] == nil ? $0 + p[$1] : $0 }
            for i in negative.indices { negative[i] = q[i].map { -negativeWeight * $0 * outside } ?? negativeWeight * p[i] }
        }
        return (positive, negative)
    }

    /// The Euclidean norm, scaled by the largest magnitude first so tiny
    /// components do not square to zero (nor huge ones to infinity).
    static func norm(_ values: [Double]) -> Double {
        let scale = values.reduce(0.0) { max($0, abs($1)) }
        guard scale > 0, scale.isFinite else { return scale }
        return scale * values.reduce(0.0) { $0 + ($1 / scale) * ($1 / scale) }.squareRoot()
    }
}
