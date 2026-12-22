import Foundation

/// What decides how hard, and in which direction, a trained position pushes
/// the policy toward its played move (`policy_move_credit`).
///
/// **Why it exists.** The policy loss weights each position by an advantage
/// `A = credit − v(s)`. With the game's final result as the credit, every
/// move of a won game is pushed up and every move of a lost game down, so a
/// good move in a lost game and a mistake in a won one get the wrong sign.
/// Measured on 6,652 corpus moves, that signal correlates with how much each
/// move really gave away at only 0.10; the change of the network's own value
/// over the following plies correlates at 0.24
/// (`documentation/plans-active/MOVE_CREDIT_SIGNAL_PLAN.md`,
/// `experiments/20261222-move-credit-signal`).
///
/// The value head trains on the game result in every mode: the credit
/// reaches the policy loss only.
///
/// **Why it is not live-tunable.** `valueChange` needs a credit stored beside
/// every buffered position, computed when the game was fed, so a buffer
/// filled under another mode has none to sample.
///
/// Stored as an `Int` at the persistence boundary only, like
/// `NegativeAdvantagePolicyLoss`; logs and `results.json` carry `logToken`.
public enum PolicyMoveCredit: Int, CaseIterable, Sendable {
    /// The credit is the game's result from the mover's side (after the
    /// draw-penalty rewrite) — how every run trained before this setting.
    case gameResult = 0
    /// The credit is the λ-return of the network's own values along the game
    /// (`PolicyMoveCreditSettings.lambdaReturns`).
    case valueChange = 1
    /// No advantage at all: every position's weight is 1 and the negative
    /// branch is off — plain cross-entropy on the played moves.
    case uniform = 2

    /// Short, stable token for logs and `results.json`.
    public var logToken: String {
        switch self {
        case .gameResult: return "game_result"
        case .valueChange: return "value_change"
        case .uniform: return "uniform"
        }
    }

    /// The value fed to the training graph's `policy_uniform_weight`
    /// placeholder: 1 replaces the advantage weights by 1 (up) and 0 (down),
    /// 0 leaves them as computed. `gameResult` and `valueChange` differ only
    /// in the credit they are fed, never in the graph.
    var graphUniformWeight: Float {
        switch self {
        case .gameResult, .valueChange: return 0
        case .uniform: return 1
        }
    }

    /// Closed range of raw values this enum covers, for pinning against the
    /// `policy_move_credit` parameter definition.
    public static var parameterRawValueRange: ClosedRange<Int> {
        let raws = allCases.map(\.rawValue)
        guard let low = raws.min(), let high = raws.max() else {
            preconditionFailure("PolicyMoveCredit must have at least one case")
        }
        return low...high
    }

    /// Converts a persisted raw value. The parameter's declared range is
    /// checked before every path that reaches this and pinned to
    /// `parameterRawValueRange` by test, so an unrepresentable value is a
    /// programmer error and traps rather than training another signal than
    /// the one configured.
    public init(persistedRawValue raw: Int) {
        guard let mode = PolicyMoveCredit(rawValue: raw) else {
            preconditionFailure(
                "policy_move_credit raw value \(raw) has no PolicyMoveCredit case; "
                + "the parameter's declared range and \(PolicyMoveCredit.self) have drifted apart")
        }
        self = mode
    }
}

/// The two move-credit settings, which only mean something together: the
/// mode, and the λ `valueChange` computes its credits with.
struct PolicyMoveCreditSettings: Sendable, Equatable {
    var mode: PolicyMoveCredit
    /// `policy_move_credit_lambda`, read only in `valueChange`. At 1 the
    /// credit is the game's result; at 0 it is the value one ply later.
    var lambda: Double

    /// Whether the credits depend on network values, i.e. on which weights
    /// evaluated the game when it was fed. At λ = 1 every credit is the
    /// game's result whatever the values were.
    var dependsOnNetworkValues: Bool { mode == .valueChange && lambda < 1 }

    /// The fields of the hyperparameter log lines. λ is written only where
    /// it is read.
    var logFields: String {
        switch mode {
        case .gameResult, .uniform: return "moveCredit=\(mode.logToken)"
        case .valueChange: return "moveCredit=\(mode.logToken) moveCreditLambda=" + String(format: "%g", lambda)
        }
    }

    /// Refuses a draw penalty beside `valueChange`: the penalty is a rewrite
    /// of drawn results at sampling time, which the credits stored at feed
    /// time never see, so it would be silently ignored.
    func requireCompatible(drawPenalty: Float) throws {
        guard mode == .valueChange, drawPenalty != 0 else { return }
        throw PolicyMoveCreditError.drawPenaltyUnsupported(drawPenalty: drawPenalty)
    }

    /// Refuses every mode but `gameResult` on a training path that computes
    /// no credits (Play-and-Train, `--train-vs-uci`). `path` names it.
    func requireGameResult(trainingPath path: String) throws {
        guard mode != .gameResult else { return }
        throw PolicyMoveCreditError.unsupportedTrainingPath(path: path, mode: mode)
    }

    /// Each ply's credit from its own mover's side: the λ-return of
    /// `values` along one finished game (generalized advantage estimation
    /// plus the value it is measured against).
    ///
    ///     G(last) = the game's result for the last mover
    ///     G(t)    = −[ (1 − λ)·v(t + 1) + λ·G(t + 1) ]
    ///
    /// The minus sign turns the opponent's view of the next position into
    /// the mover's. `values[t]` is the network's `p_win − p_loss` for the
    /// side to move at ply `t`; `values[0]` is never read by a credit
    /// (it is the baseline the first move is judged against).
    ///
    /// Accumulated in `Double`: a game is hundreds of plies long.
    static func lambdaReturns(values: [Float], lambda: Double, lastMoverOutcome: Float) -> [Float] {
        precondition((0...1).contains(lambda), "policy_move_credit_lambda \(lambda) is outside 0...1")
        guard !values.isEmpty else { return [] }
        var credits = [Float](repeating: lastMoverOutcome, count: values.count)
        var credit = Double(lastMoverOutcome)
        for ply in stride(from: values.count - 2, through: 0, by: -1) {
            credit = -((1 - lambda) * Double(values[ply + 1]) + lambda * credit)
            credits[ply] = Float(credit)
        }
        return credits
    }
}

/// Why a move-credit configuration cannot train.
enum PolicyMoveCreditError: LocalizedError, Equatable {
    case drawPenaltyUnsupported(drawPenalty: Float)
    case unsupportedTrainingPath(path: String, mode: PolicyMoveCredit)

    var errorDescription: String? {
        switch self {
        case .drawPenaltyUnsupported(let drawPenalty):
            return "\(PolicyMoveCreditParameter.id) = \(PolicyMoveCredit.valueChange.rawValue) "
                + "(\(PolicyMoveCredit.valueChange.logToken)) cannot be combined with \(DrawPenalty.id) = \(drawPenalty): "
                + "the credits are computed when a game is fed, before the draw penalty applies; set \(DrawPenalty.id) to 0"
        case .unsupportedTrainingPath(let path, let mode):
            return "\(PolicyMoveCreditParameter.id) = \(mode.rawValue) (\(mode.logToken)) is supported by --replay-corpus only, "
                + "not by \(path); set it to \(PolicyMoveCredit.gameResult.rawValue) (\(PolicyMoveCredit.gameResult.logToken))"
        }
    }
}
