import Foundation

/// The policy's logit margin of a puzzle's right move(s) over the strongest
/// other legal move (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, F2):
/// computed from the raw policy logits while scoring, in Float64, over the
/// legal moves only.
///
/// With A = the accepted moves that are legal (a multi-answer puzzle has
/// several) and R = every other legal move, margin = logsumexp(z_A) − max(z_R).
/// The softmax normalizer cancels, so the margin is a property of the logits
/// themselves, not of the probabilities the stored NLL is read from: that NLL
/// is floored at 1e-8 (`ProbeBookmoveNLL`, at most 18.42 nats) and the stored
/// top 5 can omit the rival, so neither can give the margin back.
///
/// The rival is argmax over R (ties to the lowest policy index, so the same
/// logits always name the same rival). The margin is NaN when A or R is empty:
/// a puzzle whose every legal move is accepted, or whose accepted move is not
/// legal in the record's encoding.
///
/// The **frozen margin** is logsumexp(z_A) − z_{r₀}, with r₀ the rival recorded
/// by a reference pass: a map's site intact pass, so every arm of a comparison
/// is measured against the same legal pair, or the record itself for a probe
/// (`FrozenReference.ownRival`). A reference rival that is not legal here (a
/// board edit removed it) gives NaN and `frozenRivalRemoved`.
///
/// One function computes both — `--probe-model`, the ablation scorer and the
/// live passes all call `compute` — so no two consumers can disagree about
/// what a margin is.
enum PolicyMargin {
    /// The rival the frozen margin is measured against.
    enum FrozenReference: Sendable, Equatable {
        /// The record is its own reference (a probe record): frozen = own margin.
        case ownRival
        /// A reference pass's recorded rival policy index; nil when that pass
        /// had none (its margin was NaN), which makes the frozen margin NaN.
        case rival(Int?)
    }

    /// One legal move's raw policy logit, at its encoder-frame policy index.
    struct LegalMoveLogit: Sendable {
        let move: ChessMove
        let policyIndex: Int
        let logit: Float
    }

    struct Result: Sendable {
        /// Policy index of the strongest non-accepted legal move; nil when R
        /// or A is empty.
        let rival: Int?
        /// logsumexp(z_A) − max(z_R); NaN when unavailable.
        let margin: Double
        /// logsumexp(z_A) − z_{r₀}; NaN when unavailable.
        let frozenMargin: Double
        /// The reference rival exists but is not a legal move here.
        let frozenRivalRemoved: Bool
    }

    static func compute(logits: [LegalMoveLogit], accepted: Set<Int>, frozen: FrozenReference) -> Result {
        var acceptedLogits: [Double] = []
        var rival: (index: Int, logit: Double)?
        var logitByIndex: [Int: Double] = [:]
        logitByIndex.reserveCapacity(logits.count)
        for entry in logits {
            let z = Double(entry.logit)
            logitByIndex[entry.policyIndex] = z
            if accepted.contains(entry.policyIndex) {
                acceptedLogits.append(z)
            } else if let current = rival {
                if z > current.logit || (z == current.logit && entry.policyIndex < current.index) {
                    rival = (entry.policyIndex, z)
                }
            } else {
                rival = (entry.policyIndex, z)
            }
        }
        guard !acceptedLogits.isEmpty, let rival else {
            // No margin; a reference rival that is not a legal move here is
            // still reported removed.
            var removed = false
            if case .rival(.some(let reference)) = frozen { removed = logitByIndex[reference] == nil }
            return Result(rival: nil, margin: .nan, frozenMargin: .nan, frozenRivalRemoved: removed)
        }
        let lse = logSumExp(acceptedLogits)
        let margin = lse - rival.logit
        switch frozen {
        case .ownRival:
            return Result(rival: rival.index, margin: margin, frozenMargin: margin, frozenRivalRemoved: false)
        case .rival(nil):
            return Result(rival: rival.index, margin: margin, frozenMargin: .nan, frozenRivalRemoved: false)
        case .rival(.some(let reference)):
            // A reference rival that is an accepted move here cannot happen for
            // the same puzzle (it was chosen from R), so only legality is asked.
            guard let z = logitByIndex[reference], !accepted.contains(reference) else {
                return Result(rival: rival.index, margin: margin, frozenMargin: .nan, frozenRivalRemoved: true)
            }
            return Result(rival: rival.index, margin: margin, frozenMargin: lse - z, frozenRivalRemoved: false)
        }
    }

    /// log Σ exp(x), shifted by the maximum so no term overflows.
    static func logSumExp(_ values: [Double]) -> Double {
        guard let top = values.max() else { return -.infinity }
        var sum = 0.0
        for value in values { sum += exp(value - top) }
        return top + log(sum)
    }
}
