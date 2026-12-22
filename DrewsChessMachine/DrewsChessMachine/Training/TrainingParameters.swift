import Foundation
import Observation
import TrainingParametersMacroSupport

// MARK: - ParameterType

public enum ParameterType: String, Codable, Sendable {
    case bool
    case int
    case double
    /// Full-range unsigned 64-bit (a random seed). Written as a decimal
    /// string everywhere it is serialized (see `ParameterValue.jsonValue`).
    case uint64
    /// The LR cycle's keyframe list (`lr_cycle_keyframes`): an array of
    /// `{step, peak, trough, momentum_at_peak, momentum_at_trough}` objects
    /// wherever it is serialized; validated by `LRKeyframeSchedule.validated()`.
    case lrKeyframes
}

// MARK: - ParameterValue

public enum ParameterValue: Codable, Equatable, Sendable {
    case bool(Bool)
    case int(Int)
    case double(Double)
    case uint64(UInt64)
    case lrKeyframes(LRKeyframeSchedule)

    public var type: ParameterType {
        switch self {
        case .bool: .bool
        case .int: .int
        case .double: .double
        case .uint64: .uint64
        case .lrKeyframes: .lrKeyframes
        }
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()

        if let x = try? c.decode(Bool.self) {
            self = .bool(x)
        } else if let x = try? c.decode(Int.self) {
            self = .int(x)
        } else if let x = try? c.decode(Double.self) {
            self = .double(x)
        } else if let text = try? c.decode(String.self) {
            // The only string-encoded kind: a full-range UInt64 written as a
            // decimal string so no reader rounds it through a Double.
            guard let x = UInt64(strictDecimal: text) else {
                throw DecodingError.dataCorruptedError(
                    in: c, debugDescription: "\"\(text)\" is not a decimal UInt64 parameter value"
                )
            }
            self = .uint64(x)
        } else if c.decodeNil() == false, let x = Self.decodeKeyframesIfArray(c) {
            // The only array-valued kind.
            self = .lrKeyframes(x)
        } else {
            throw DecodingError.typeMismatch(
                ParameterValue.self,
                .init(codingPath: decoder.codingPath, debugDescription: "Unsupported parameter value")
            )
        }
    }

    /// The keyframe list, when the container holds one; nil for any other
    /// shape (the caller then reports the value as unsupported).
    private static func decodeKeyframesIfArray(_ c: SingleValueDecodingContainer) -> LRKeyframeSchedule? {
        do {
            return try c.decode(LRKeyframeSchedule.self)
        } catch {
            return nil
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()

        switch self {
        case .bool(let x): try c.encode(x)
        case .int(let x): try c.encode(x)
        case .double(let x): try c.encode(x)
        case .uint64(let x): try c.encode(String(x))
        case .lrKeyframes(let x): try c.encode(x)
        }
    }

    /// The value as a `JSONSerialization` object: the number or Bool itself,
    /// and a UInt64 as its decimal string (JSON numbers are doubles in many
    /// readers, which would silently drop the low bits of a seed above 2^53).
    /// The one encoding every JSON writer of parameters uses.
    public var jsonValue: Any {
        switch self {
        case .bool(let x): x
        case .int(let x): x
        case .double(let x): x
        case .uint64(let x): String(x)
        case .lrKeyframes(let x): x.keyframes.map { k -> [String: Any] in
            ["step": k.step, "peak": k.peak, "trough": k.trough,
             "momentum_at_peak": k.momentumAtPeak, "momentum_at_trough": k.momentumAtTrough]
        }
        }
    }

    /// Parse one value of a parameters JSON object (`JSONSerialization`
    /// output) — the kind reader of `parametersObject(fromJSON:)`, which every
    /// parameter JSON reader goes through (it replaces each `.double` with
    /// the exactly-parsed value). `NSNumber` bridging is treacherous (`as? Bool`
    /// succeeds for any number, so `1` would read as `true`), so the kind is
    /// taken from the number's `objCType`: true/false are char-typed
    /// ("c"/"B"), JSON doubles are "d"/"f", everything else is an integer. A
    /// string is accepted only as a decimal UInt64, digits only
    /// (`UInt64(strictDecimal:)`). Whether the kind matches
    /// the key is checked later, by the definition's `validate`.
    public init(jsonValue: Any, id: String) throws {
        if let n = jsonValue as? NSNumber {
            switch String(cString: n.objCType) {
            case "c", "B": self = .bool(n.boolValue)
            case "d", "f": self = .double(n.doubleValue)
            // An unsigned 64-bit number: `intValue` would wrap one above
            // `Int.max` to a negative value, so that one is read as unsigned.
            case "Q":
                let unsigned = n.uint64Value
                self = unsigned <= UInt64(Int.max) ? .int(Int(unsigned)) : .uint64(unsigned)
            default: self = .int(n.intValue)
            }
        } else if let text = jsonValue as? String {
            guard let x = UInt64(strictDecimal: text) else { throw TrainingConfigError.wrongType(id: id) }
            self = .uint64(x)
        } else if let array = jsonValue as? [Any] {
            self = .lrKeyframes(try Self.keyframes(fromJSONArray: array, id: id))
        } else {
            throw TrainingConfigError.wrongType(id: id)
        }
    }

    /// An array of keyframe objects as `JSONSerialization` (or a property
    /// list) delivers it. Each object needs exactly the five keys; `step` an
    /// integer, the others numbers. The doubles here are only as exact as
    /// `NSNumber` delivers them; `parametersObject(fromJSON:)` replaces them
    /// with the exactly-parsed values, as it does for every top-level double.
    /// Not validated here (see `TrainingParameterDefinition.validate`).
    static func keyframes(fromJSONArray array: [Any], id: String) throws -> LRKeyframeSchedule {
        let expectedKeys: Set<String> = ["step", "peak", "trough", "momentum_at_peak", "momentum_at_trough"]
        var frames: [LRKeyframe] = []
        for element in array {
            guard let object = element as? [String: Any], Set(object.keys) == expectedKeys else {
                throw TrainingConfigError.wrongType(id: id)
            }
            func number(_ key: String) throws -> Double {
                guard let n = object[key] as? NSNumber, !["c", "B"].contains(String(cString: n.objCType)) else {
                    throw TrainingConfigError.wrongType(id: id)
                }
                return n.doubleValue
            }
            guard let stepNumber = object["step"] as? NSNumber,
                  !["c", "B", "d", "f"].contains(String(cString: stepNumber.objCType)) else {
                throw TrainingConfigError.wrongType(id: id)
            }
            frames.append(LRKeyframe(step: stepNumber.intValue, peak: try number("peak"), trough: try number("trough"),
                                     momentumAtPeak: try number("momentum_at_peak"),
                                     momentumAtTrough: try number("momentum_at_trough")))
        }
        return LRKeyframeSchedule(keyframes: frames)
    }
}

// MARK: - NumericRange

public struct NumericRange<T: Codable & Comparable & Sendable>: Codable, Sendable {
    public var min: T
    public var max: T

    public init(min: T, max: T) {
        self.min = min
        self.max = max
    }

    public func contains(_ value: T) -> Bool {
        value >= min && value <= max
    }
}

// MARK: - TrainingParameterDefinition

public struct TrainingParameterDefinition: Sendable {
    public let id: String
    public let name: String
    public let description: String
    public let type: ParameterType
    public let defaultValue: ParameterValue
    public let intRange: NumericRange<Int>?
    public let doubleRange: NumericRange<Double>?
    public let uint64Range: NumericRange<UInt64>?
    public let category: String
    public let liveTunable: Bool

    public init(
        id: String,
        name: String,
        description: String,
        type: ParameterType,
        defaultValue: ParameterValue,
        intRange: NumericRange<Int>? = nil,
        doubleRange: NumericRange<Double>? = nil,
        uint64Range: NumericRange<UInt64>? = nil,
        category: String,
        liveTunable: Bool
    ) {
        self.id = id
        self.name = name
        self.description = description
        self.type = type
        self.defaultValue = defaultValue
        self.intRange = intRange
        self.doubleRange = doubleRange
        self.uint64Range = uint64Range
        self.category = category
        self.liveTunable = liveTunable
    }

    public func validate(_ value: ParameterValue) throws {
        switch (type, value) {
        case (.bool, .bool):
            return

        case (.int, .int(let x)):
            if let intRange, !intRange.contains(x) {
                throw TrainingConfigError.outOfRange(id: id, value: "\(x)")
            }

        case (.double, .double(let x)):
            if let doubleRange, !doubleRange.contains(x) {
                throw TrainingConfigError.outOfRange(id: id, value: "\(x)")
            }

        case (.double, .int(let x)):
            // Tolerate JSON ints for double-typed parameters.
            let asDouble = Double(x)
            if let doubleRange, !doubleRange.contains(asDouble) {
                throw TrainingConfigError.outOfRange(id: id, value: "\(asDouble)")
            }

        case (.uint64, .uint64(let x)):
            if let uint64Range, !uint64Range.contains(x) {
                throw TrainingConfigError.outOfRange(id: id, value: "\(x)")
            }

        case (.lrKeyframes, .lrKeyframes(let schedule)):
            do {
                try schedule.validated()
            } catch {
                throw TrainingConfigError.invalidValue(id: id, reason: "\(error)")
            }

        case (.uint64, .int(let x)) where x >= 0:
            // Tolerate a non-negative JSON integer for a UInt64 parameter
            // (exact up to `Int.max`); the app itself writes a decimal string.
            if let uint64Range, !uint64Range.contains(UInt64(x)) {
                throw TrainingConfigError.outOfRange(id: id, value: "\(x)")
            }

        default:
            throw TrainingConfigError.wrongType(id: id)
        }
    }
}

// MARK: - TrainingConfigError

/// `LocalizedError` so `error.localizedDescription` — what every CLI error
/// path prints — carries the real message ("Value 0.02 is out of range for
/// parameter 'self_play_target_tau'") instead of Foundation's generic
/// "(DrewsChessMachine.TrainingConfigError error 2.)".
public enum TrainingConfigError: Error, CustomStringConvertible, LocalizedError {
    case unknownParameter(id: String)
    case wrongType(id: String)
    case outOfRange(id: String, value: String)
    /// A structured value (the LR keyframe list) its own validator refused.
    case invalidValue(id: String, reason: String)

    public var description: String {
        switch self {
        case .unknownParameter(let id):
            "Unknown parameter '\(id)'"
        case .wrongType(let id):
            "Wrong value type for parameter '\(id)'"
        case .outOfRange(let id, let value):
            "Value \(value) is out of range for parameter '\(id)'"
        case .invalidValue(let id, let reason):
            "Invalid value for parameter '\(id)': \(reason)"
        }
    }

    public var errorDescription: String? { description }
}

// MARK: - TrainingParameterKey

public protocol TrainingParameterKey: Sendable {
    associatedtype Value: Sendable & Equatable
    static var id: String { get }
    static var definition: TrainingParameterDefinition { get }
    static func encode(_ value: Value) -> ParameterValue
    static func decode(_ value: ParameterValue) throws -> Value
    /// What a session resume applies when the saved checkpoint carries no
    /// value for this key — declared per key through `@TrainingParameter`'s
    /// `absentValue:` and applied by `TrainingParameterResolution` (the one
    /// resolver every resume path uses).
    static var absentValue: TrainingParameterAbsence<Value> { get }
}

// MARK: - Declared-range validation (the one validator)
//
// Every writer of a training parameter checks the value against the range
// declared in its `@TrainingParameter` — the single source of truth — through
// these helpers: the `--parameters` loader (`applyOne`), the UserDefaults load
// (`read`), the singleton's setters (`commitAssignment`) and the settings
// popovers (`parsedInDeclaredRange` / `snappedToDeclaredRange`). Before they
// existed the popovers restated each range as literals, and several had
// drifted from the declarations (the τ fields accepted values below the
// declared minimum), so the UI accepted values the loader rejects. The one
// intentional exception is session resume, which restores a session's own
// saved values even outside today's range — see
// `TrainingParameters.restoreFromSession`.

public extension TrainingParameterKey {
    /// Throw `TrainingConfigError` unless `value` has the declared type and
    /// lies inside the declared range.
    static func validateAgainstDeclaration(_ value: Value) throws {
        try definition.validate(encode(value))
    }

    /// True when `value` passes `validateAgainstDeclaration(_:)`.
    static func isWithinDeclaration(_ value: Value) -> Bool {
        do {
            try validateAgainstDeclaration(value)
            return true
        } catch {
            return false
        }
    }

    /// The default declared in the key's `@TrainingParameter`, as the key's
    /// typed value. For controls (an edit field's placeholder, a stepper's
    /// value when its text does not parse) that must show the real default
    /// rather than restate it as a literal — those copies drift every time the
    /// declared default changes. A default that does not decode as its own
    /// key's type is a programmer error in the declaration, so it traps.
    static var declaredDefault: Value {
        do {
            return try decode(definition.defaultValue)
        } catch {
            preconditionFailure("default value for \(id) does not round-trip through decode: \(error)")
        }
    }
}

public extension TrainingParameterKey where Value == Double {
    /// Parse an edit field: the finite number it holds if that number is
    /// inside the declared range, else nil (the caller flags the field).
    static func parsedInDeclaredRange(_ text: String) -> Double? {
        guard let value = Double(text.trimmingCharacters(in: .whitespaces)),
              value.isFinite,
              isWithinDeclaration(value) else { return nil }
        return value
    }

    /// The declared range as a `ClosedRange`, for controls (a `Stepper`'s
    /// bounds) that must agree with the validator rather than restate the
    /// range as literals. Only for keys declared with a range.
    static var declaredClosedRange: ClosedRange<Double> {
        guard let range = definition.doubleRange else {
            preconditionFailure("\(id) is declared without a range")
        }
        return range.min...range.max
    }

    /// `value` pulled inside the declared range. Only for stepper-style
    /// controls whose arrows can overshoot an end; typed values go through
    /// `parsedInDeclaredRange(_:)` and are rejected, not clamped.
    static func snappedToDeclaredRange(_ value: Double) -> Double {
        guard let range = definition.doubleRange else { return value }
        return Swift.min(range.max, Swift.max(range.min, value))
    }
}

public extension TrainingParameterKey where Value == Int {
    /// Parse an edit field: the integer it holds if that integer is inside
    /// the declared range, else nil (the caller flags the field).
    static func parsedInDeclaredRange(_ text: String) -> Int? {
        guard let value = Int(text.trimmingCharacters(in: .whitespaces)),
              isWithinDeclaration(value) else { return nil }
        return value
    }

    /// The declared range as a `ClosedRange`, for controls (a `Stepper`'s
    /// bounds) that must agree with the validator rather than restate the
    /// range as literals. Only for keys declared with a range.
    static var declaredClosedRange: ClosedRange<Int> {
        guard let range = definition.intRange else {
            preconditionFailure("\(id) is declared without a range")
        }
        return range.min...range.max
    }

    /// `value` pulled inside the declared range. Only for stepper-style
    /// controls; typed values go through `parsedInDeclaredRange(_:)`.
    static func snappedToDeclaredRange(_ value: Int) -> Int {
        guard let range = definition.intRange else { return value }
        return Swift.min(range.max, Swift.max(range.min, value))
    }
}

public extension TrainingParameterKey where Value == UInt64 {
    /// Parse an edit field: the decimal UInt64 it holds (digits only, after
    /// trimming surrounding spaces) if that value is inside the declared
    /// range, else nil (the caller flags the field).
    static func parsedInDeclaredRange(_ text: String) -> UInt64? {
        guard let value = UInt64(strictDecimal: text.trimmingCharacters(in: .whitespaces)),
              isWithinDeclaration(value) else { return nil }
        return value
    }
}

// MARK: - Parameter keys (macro-driven)

@TrainingParameter(
    name: "Entropy Bonus",
    description: "Entropy regularization coefficient. Higher keeps the policy diverse longer; too high stalls learning.",
    default: 0.0,
    range: 0.0...0.1,
    category: "Optimizer",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum EntropyBonus: TrainingParameterKey {}

@TrainingParameter(
    name: "Illegal Mass Penalty Weight",
    description: "Weight for the penalty term that pushes probability mass off illegal moves. Start at 1.0; increase if illegal mass leaks.",
    default: 1.0,
    range: 0.0...100.0,
    category: "Optimizer",
    liveTunable: true,
    absentValue: .preFeature(0.0)
)
public enum IllegalMassWeight: TrainingParameterKey {}

@TrainingParameter(
    name: "Policy Label Smoothing ε",
    description: "Label-smoothing coefficient on the policy CE target. ε=0 = one-hot played-move target (original behavior). ε=0.1 = (1−ε) at played + ε spread uniformly over legal moves; caps per-position concentration at p(played)=1−ε, structurally prevents delta-policy collapse. Range [0, 0.9].",
    default: 0.1,
    range: 0.0...0.9,
    category: "Optimizer",
    liveTunable: true,
    absentValue: .preFeature(0.0)
)
public enum PolicyLabelSmoothingEpsilon: TrainingParameterKey {}

// MARK: Policy label smoothing mode (fixed total vs per move)
//
// `Policy Label Smoothing ε` is read only in fixed-total mode; the per-move
// mass δ and its cap are read only in per-move mode. All three are fed to the
// training graph every step (like ε), so all are live-tunable and a mode
// switch takes effect on the next step. See `PolicyLabelSmoothingMode` and
// `documentation/plans-active/POLICY_LABEL_SMOOTHING_EXPERIMENTS.md`.

@TrainingParameter(
    name: "Policy Label Smoothing Mode",
    description: "How the policy CE target spreads its label-smoothing mass over the legal moves: 0 = fixed total (Policy Label Smoothing ε is the total, split evenly over all legal moves, so the mass per alternative shrinks as the number of legal moves grows), 1 = per move (every non-played legal move gets Policy Label Smoothing Per Move δ, so the total grows with the number of legal moves, capped at Policy Label Smoothing Per Move Cap and shared equally above it). Fixed total ignores δ and the cap; per move ignores ε.",
    default: 0,
    range: 0...1,
    category: "Optimizer",
    id: "policy_label_smoothing_mode",
    liveTunable: true,
    absentValue: .preFeature(0)
)
public enum PolicyLabelSmoothingModeParameter: TrainingParameterKey {}

@TrainingParameter(
    name: "Policy Label Smoothing Per Move δ",
    description: "Per-move label-smoothing mass, used only when Policy Label Smoothing Mode = 1 (per move). Every non-played legal move gets δ and the played move gets the rest: target = (1 − δ·(n−1))·one_hot(played) + δ·(other legal moves), n = number of legal moves, so the trained gap between the played move and each alternative is nearly independent of n. The total δ·(n−1) is capped by Policy Label Smoothing Per Move Cap. A position with one legal move gets an exact one-hot. δ=0 = one-hot. Range [0, 0.05].",
    default: 0.0033,
    range: 0.0...0.05,
    category: "Optimizer",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum PolicyLabelSmoothingPerMove: TrainingParameterKey {}

@TrainingParameter(
    name: "Policy Label Smoothing Per Move Cap",
    description: "Cap on the total per-move smoothing mass δ·(n−1), used only when Policy Label Smoothing Mode = 1 (per move). Wide positions (up to ~218 legal moves) would otherwise give the played move little or no target mass. Above the cap the capped total is shared equally over the non-played legal moves. In the complement (negative-advantage) target the played move gets the same per-alternative mass, min(δ, cap/(n−1)), so it never gets more than any other legal move. Same ceiling as Policy Label Smoothing ε. Range [0, 0.9].",
    default: 0.5,
    range: 0.0...0.9,
    category: "Optimizer",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum PolicyLabelSmoothingPerMoveCap: TrainingParameterKey {}

@TrainingParameter(
    name: "Value Label Smoothing ε",
    description: "Label-smoothing coefficient on the value-head W/D/L cross-entropy target. The target is built in-graph as (1−ε)·one_hot(1−z) + ε·(1/3), where 1−z maps the play-time outcome z ∈ {+1,0,−1} to the [win,draw,loss] slot. ε=0 = hard one-hot on the game result. ε>0 gives the value CE a reachable finite-logit equilibrium instead of ±∞, the same way Policy Label Smoothing does for the policy CE. Range [0, 0.5].",
    default: 0.013,
    range: 0.0...0.5,
    category: "Optimizer",
    liveTunable: true,
    absentValue: .preFeature(0.0)
)
public enum ValueLabelSmoothingEpsilon: TrainingParameterKey {}

@TrainingParameter(
    name: "Gradient Clip Max Norm",
    description: "Global L2 norm cap for gradient clipping. Above this, gradients are scaled down before the SGD step.",
    default: 15.0,
    range: 0.1...1000.0,
    category: "Optimizer",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum GradClipMaxNorm: TrainingParameterKey {}

// MARK: Relative gradient cap
//
// A per-step cap relative to the run's own recent pre-clip gradient norms:
// cap = min(Gradient Clip Max Norm, max(floor, k × median of the last N
// real-data steps' pre-clip norms)), applied once the window holds W entries.
// The hard max stays in force; the relative term only tightens it. The mode is
// the feature switch, so it alone is `.preFeature(0)` (`off` is what every run
// before it did); k, N, W and the floor are inert while the mode resolves to
// `off`, the LR-cycle dependents' convention (`.currentSetting`). Design and
// evidence: `documentation/plans-active/RELATIVE_GRADIENT_CAP_PLAN.md`.

@TrainingParameter(
    name: "Relative Gradient Cap Mode",
    description: "Relative gradient-norm cap: 0 = off (only Gradient Clip Max Norm clips), 1 = log only (the relative cap is computed and every step it would clip is logged as [GRAD-CLIP] … applied=false, but the hard max is what is fed), 2 = clip (the step's cap is min(Gradient Clip Max Norm, max(Relative Gradient Cap Floor, k × median)), where the median is of the pre-clip global gradient norms of the last N real-data SGD steps; applied once the window holds at least W entries).",
    default: 1,
    range: 0...2,
    category: "Optimizer",
    id: "relative_grad_clip_mode",
    liveTunable: true,
    absentValue: .preFeature(0)
)
public enum RelativeGradClipMode: TrainingParameterKey {}

@TrainingParameter(
    name: "Relative Gradient Cap k",
    description: "Multiple k of the trailing median pre-clip gradient norm in the relative cap min(Gradient Clip Max Norm, max(floor, k × median)). Read only when Relative Gradient Cap Mode is log only or clip.",
    default: 3.0,
    range: 1.0...20.0,
    category: "Optimizer",
    id: "relative_grad_clip_multiple",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum RelativeGradClipMultiple: TrainingParameterKey {}

@TrainingParameter(
    name: "Relative Gradient Cap Window N",
    description: "Number of most recent real-data SGD steps N whose pre-clip global gradient norms the relative cap takes the median of. Must be ≥ Relative Gradient Cap Min History W.",
    default: 1000,
    range: 100...10000,
    category: "Optimizer",
    id: "relative_grad_clip_window_steps",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum RelativeGradClipWindowSteps: TrainingParameterKey {}

@TrainingParameter(
    name: "Relative Gradient Cap Min History W",
    description: "Warm-up: the relative cap applies only once the window holds at least W recorded steps (until then only Gradient Clip Max Norm clips); until the window fills it takes the median of the steps it has. Must be ≤ Relative Gradient Cap Window N.",
    default: 100,
    range: 10...10000,
    category: "Optimizer",
    id: "relative_grad_clip_min_history_steps",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum RelativeGradClipMinHistorySteps: TrainingParameterKey {}

@TrainingParameter(
    name: "Relative Gradient Cap Floor",
    description: "Lower bound on the relative term: cap = min(Gradient Clip Max Norm, max(floor, k × median)). Keeps a run whose gradients have shrunk (a nearly dead network) from being clipped at a tiny multiple of its tiny norms. A floor at or above Gradient Clip Max Norm makes the relative term inert.",
    default: 0.5,
    range: 0.01...100.0,
    category: "Optimizer",
    id: "relative_grad_clip_floor",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum RelativeGradClipFloor: TrainingParameterKey {}

@TrainingParameter(
    name: "Weight Decay",
    description: "L2 weight decay coefficient. Couples with batch size and the number of update steps per epoch.",
    default: 0.0003,
    range: 0.0...0.1,
    category: "Optimizer",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum WeightDecay: TrainingParameterKey {}

@TrainingParameter(
    name: "Dropout Rate",
    description: "Probability that a residual-branch CHANNEL is dropped (spatial dropout at the WRN slot inside every block, between the conv2-side activation and conv2; inverted scaling so train-time expectations match the dropout-free inference graphs). 0 disables: the graph nodes are exact identities at measurably zero cost. NOTE this is the DROP probability (PyTorch/Keras convention) — the 2014 paper and older tutorials quote the complement (retention p), so their p=0.5-0.8 equals 0.2-0.5 here. Conv-channel dropout typically wants far less than FC-era defaults; with continuous fresh self-play data there is little overfitting to fight, so treat nonzero values as an experiment, not a default.",
    default: 0.0,
    range: 0.0...0.95,
    category: "Optimizer",
    liveTunable: true,
    absentValue: .preFeature(0.0)
)
public enum DropoutRate: TrainingParameterKey {}

@TrainingParameter(
    name: "Policy Loss Weight",
    description: "Per-component weighting on the POLICY-LOSS TENSOR inside total_loss = valueLossWeight · valueLoss + policyLossWeight · policyLoss − entropyCoeff · policyEntropy. Pairs with valueLossWeight. Higher values shift shared-trunk gradients toward policy fitting and away from the value head's W/D/L cross-entropy: at policyLossWeight = valueLossWeight = 1 the trunk is pulled equally by both heads (AlphaZero canonical); at policyLossWeight=5+ the policy head dominates trunk shaping and the value head trails. NOT a multiplier on policy logits — that's a common misreading. Without MCTS-quality policy targets (this engine has none), values above ~3 amplify policy-target noise faster than the value head can supply a useful baseline.",
    default: 1.0,
    range: 0.0...20.0,
    category: "Optimizer",
    id: "policy_loss_weight",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum PolicyLossWeight: TrainingParameterKey {}

@TrainingParameter(
    name: "Value Loss Weight",
    description: "Per-component weighting on the VALUE-LOSS TENSOR inside total_loss = valueLossWeight · valueLoss + policyLossWeight · policyLoss − entropyCoeff · policyEntropy. Mirrors policyLossWeight: at 1.0 the value head's W/D/L categorical-cross-entropy term feeds the trunk at its natural magnitude (AlphaZero canonical); raising it makes the trunk prioritize value fitting over policy fitting. Lc0/KataGo expose the same knob as `value_loss_weight`. The two weights only matter relative to each other plus the entropy term — scaling both by the same factor is equivalent to scaling the learning rate. NOTE: post-2026-05-12 the value loss is CE-scale (~[0, ln 3] at convergence), not the old MSE scale (~0.1–0.4), so the value term's contribution is a bit larger at the same weight — consider a value lower than 1.0 for early WDL runs.",
    default: 1.0,
    range: 0.0...20.0,
    category: "Optimizer",
    id: "value_loss_weight",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum ValueLossWeight: TrainingParameterKey {}

@TrainingParameter(
    name: "Learning Rate",
    description: "SGD-with-momentum optimizer learning rate. Lower is slower but more stable. Pairs with sqrt_batch_scaling_lr. Note: under the bf16 weight path, updates below the bf16 weight ULP (~0.8% of a weight's magnitude) round away, so LRs much below ~1e-3 are largely no-ops.",
    default: 1.0e-3,
    range: 1.0e-7...1.0,
    category: "Optimizer",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum LearningRate: TrainingParameterKey {}

@TrainingParameter(
    name: "Momentum Coefficient",
    description: "Polyak momentum μ for SGD. 0.0 disables momentum (pure SGD); higher μ accumulates more gradient history. The optimizer uses decoupled weight decay (AdamW-style), so μ and Weight Decay tune independently — raising μ no longer amplifies decay. Effective step size in correlated-gradient regimes still scales ~1/(1−μ), so a high μ paired with the existing LR can be too aggressive — pair μ jumps with a proportional LR drop. Start low (≤0.5) and watch legalMass / pEntLegal before raising further.",
    default: 0.9,
    range: 0.0...0.99,
    category: "Optimizer",
    liveTunable: true,
    absentValue: .preFeature(0.0)
)
public enum MomentumCoeff: TrainingParameterKey {}

@TrainingParameter(
    name: "Sqrt-Batch Scaling LR",
    description: "When true, scales the effective learning rate by sqrt(batch / referenceBatch). Standard practice when scaling SGD-with-momentum by batch size.",
    default: true,
    category: "Optimizer",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum SqrtBatchScalingLR: TrainingParameterKey {}

// MARK: Negative-advantage policy loss
//
// Replaced the Bool `signed_advantage_complement_ce` (true -> 1 complement
// CE, false -> 0 off), converted on every read of an old form
// (`LegacySignedAdvantageComplementCE`). See `NegativeAdvantagePolicyLoss`.

@TrainingParameter(
    name: "Negative-Advantage Policy Loss",
    description: "What a negative-advantage sample (the game went worse than the value head expected) trains the policy with, weighted by max(0, −A): 0 = off (negative samples contribute no policy gradient; only positive-advantage samples teach the policy), 1 = complement CE (cross-entropy against the complement target: the (1−ε) main mass spread evenly over the other legal moves, the label-smoothing share over all legal moves, so the played move keeps a floor; every other legal move is pulled toward the same mass), 2 = unlikelihood (−log of the probability the policy gives the other legal moves, Σ p over the legal moves except the played one, over the same unmasked softmax: lowers the played move and every illegal move, and raises each other legal move in proportion to its current probability, keeping their order; no label smoothing, and its pull on the played move fades as that move's probability falls). Both are bounded below by zero and zero on a position with one legal move. The negative branch's loss magnitude differs between 1 and 2 (the complement CE settles near the complement target's entropy, several nats; the unlikelihood near 0), so pLoss levels compare only within one form. A change takes effect on the next training step.",
    default: 2,
    range: 0...2,
    category: "Optimizer",
    id: "negative_advantage_policy_loss",
    liveTunable: true,
    absentValue: .preFeature(0)
)
public enum NegativeAdvantagePolicyLossParameter: TrainingParameterKey {}

// MARK: Policy move credit
//
// What the policy loss judges a played move by (`PolicyMoveCredit`,
// `documentation/plans-active/MOVE_CREDIT_SIGNAL_PLAN.md`). Neither is
// live-tunable: the credits of mode 1 are computed when a game is fed and
// stored beside its positions. No settings UI on purpose — only corpus
// replay trains modes 1 and 2, and the GUI's own training refuses them.

@TrainingParameter(
    name: "Policy Move Credit",
    description: "What a played move is judged by in the policy loss, whose weight per position is the advantage A = credit − v(position): 0 = game_result (the credit is the game's final result for the mover, so every move of a won game is pushed up and every move of a lost game down), 1 = value_change (the credit is the λ-return of the network's own value along the game: how the position's value changed over the plies after the move, blended with the result by Policy Move Credit λ; computed when a game is fed, by an inference copy of the trainer refreshed every 25 trainer steps), 2 = uniform (plain cross-entropy: every position weighs 1 and the negative-advantage branch is off). The value head trains on the game result in every mode. 1 and 2 are supported by --replay-corpus only; Play-and-Train and --train-vs-uci refuse them. 1 cannot be combined with a non-zero Draw Penalty. The mean policy weight per position differs between modes (≈ 0.87, ≈ 0.68 and 1.0 measured on one model), so compare modes at equal weight by scaling Policy Loss Weight.",
    default: 0,
    range: 0...2,
    category: "Optimizer",
    id: "policy_move_credit",
    liveTunable: false,
    absentValue: .preFeature(0)
)
public enum PolicyMoveCreditParameter: TrainingParameterKey {}

@TrainingParameter(
    name: "Policy Move Credit λ",
    description: "How far ahead Policy Move Credit = 1 (value_change) looks: the credit of a move is G(t) = −[(1−λ)·v(t+1) + λ·G(t+1)], with G of the last move = the game's result. λ = 1 is the game's result for every move; λ = 0 is the value one ply later; 0.8 averages over roughly the next 5 plies. Not read in the other modes. Range [0, 1].",
    default: 0.8,
    range: 0.0...1.0,
    category: "Optimizer",
    liveTunable: false,
    absentValue: .preFeature(0.8)
)
public enum PolicyMoveCreditLambda: TrainingParameterKey {}

// MARK: Engram table training treatment
//
// How the optimizer treats Engram hash tables (`EngramConfiguration`,
// `documentation/plans-active/ENGRAM_MEMORY_PLAN.md` Training). Both act only
// on a model with Engram branches; every other trainable, and every model
// without Engram, is untouched, so a run without tables is unaffected by
// either: their pre-feature value is their default.

@TrainingParameter(
    name: "Engram Table LR Multiplier",
    description: "Learning-rate multiplier for Engram hash tables only: each table's SGD step (momentum term and, when Engram Table Weight Decay is on, its decay term) uses learning rate × this value; every other trainable uses the learning rate unchanged. A table row gets a gradient only on the steps whose batch looks it up (under Engram Table Update dense its momentum keeps moving it for a while after; under touched rows it moves only on those steps), so a multiplier above 1 lets rarely seen rows learn faster. 0 freezes the tables. No effect on a model without Engram. A change takes effect on the next training step.",
    default: 1.0,
    range: 0.0...1000.0,
    category: "Optimizer",
    id: "engram_table_lr_multiplier",
    liveTunable: true,
    absentValue: .preFeature(1.0)
)
public enum EngramTableLRMultiplier: TrainingParameterKey {}

@TrainingParameter(
    name: "Engram Table Weight Decay",
    description: "Whether Engram hash tables take the (decoupled) weight decay every other decayed weight takes, at the same Weight Decay coefficient. Off by default. Under Engram Table Update dense, decay shrinks every row on every step, while a rarely seen row gets a gradient only on the few steps that look it up, so decay would erase what it learned; under touched rows a row decays only on the steps that look it up (decay in proportion to how often it is used). No effect on a model without Engram. A change takes effect on the next training step.",
    default: false,
    category: "Optimizer",
    id: "engram_table_weight_decay",
    liveTunable: true,
    absentValue: .preFeature(false)
)
public enum EngramTableWeightDecay: TrainingParameterKey {}

@TrainingParameter(
    name: "Engram Value Projection Weight Decay",
    description: "Whether each Engram branch's value projection (W_V, the tensor <branch>.value.weight) takes the (decoupled) weight decay every other decayed weight takes, at the same Weight Decay coefficient. On by default, the behavior before this setting existed. Off: W_V steps by its momentum step alone (its gradient and momentum are unchanged) and nothing else changes. A value projection that gets little gradient shrinks steadily under decay, which keeps the memory's contribution near zero. No effect on a model without Engram. A change takes effect on the next training step.",
    default: true,
    category: "Optimizer",
    id: "engram_value_projection_weight_decay",
    liveTunable: true,
    absentValue: .preFeature(true)
)
public enum EngramValueProjectionWeightDecay: TrainingParameterKey {}

@TrainingParameter(
    name: "Engram Key Projection Weight Decay",
    description: "Whether each Engram branch's key projection (W_K, the tensor <branch>.key.weight, which feeds the key_value_dot gate) takes the (decoupled) weight decay every other decayed weight takes, at the same Weight Decay coefficient. On by default, the behavior before this setting existed. Off: W_K steps by its momentum step alone (its gradient and momentum are unchanged) and nothing else changes. A branch with gate none has no key projection, so this has no effect on it. No effect on a model without Engram. A change takes effect on the next training step.",
    default: true,
    category: "Optimizer",
    id: "engram_key_projection_weight_decay",
    liveTunable: true,
    absentValue: .preFeature(true)
)
public enum EngramKeyProjectionWeightDecay: TrainingParameterKey {}

@TrainingParameter(
    name: "Engram Table Update",
    description: "Which rows of the Engram hash tables a training step updates: 0 = dense (every row, every step: momentum keeps moving a row on the steps after its last lookup, and decay, when on, shrinks every row every step), 1 = touched rows (only the rows the step's batch looks up, each by learning rate × Engram Table LR Multiplier × its gradient, with no momentum: a row moves only on steps that look it up, by exactly what dense does at momentum 0; every other row stays bit for bit; with Engram Table Weight Decay on, a row decays only when looked up). Without momentum a looked-up row's total movement is about 1 / (1 − momentum) times smaller than dense's at the same multiplier. Touched rows requires Engram Table Momentum off (refused otherwise). Every other trainable keeps momentum in both modes. The mode decides which training graph the trainer builds: a change applies at the next Play-and-Train start (the trainer is rebuilt with its state) or the next command-line run. No effect on a model without Engram.",
    default: 0,
    range: 0...1,
    category: "Optimizer",
    id: "engram_table_update",
    liveTunable: false,
    absentValue: .preFeature(0)
)
public enum EngramTableUpdateParameter: TrainingParameterKey {}

@TrainingParameter(
    name: "Engram Table Momentum",
    description: "Whether Engram hash tables keep momentum (on, default) or step without it (off: each table row steps by learning rate × Engram Table LR Multiplier × its clipped gradient, the update at momentum 0, and the tables keep no velocity). Every other trainable keeps momentum either way. Engram Table Update touched rows trains the tables without momentum, so it requires this off; the combination touched rows with momentum on is refused at a run start. Without momentum a gradient's total movement of a row is about 1 / (1 − momentum) times smaller than with it at the same multiplier. Decides the training graph: a change applies at the next Play-and-Train start (the trainer is rebuilt with its state; table velocity is dropped, or started at zero) or the next command-line run. No effect on a model without Engram.",
    default: true,
    category: "Optimizer",
    id: "engram_table_momentum",
    liveTunable: false,
    absentValue: .preFeature(true)
)
public enum EngramTableMomentum: TrainingParameterKey {}

@TrainingParameter(
    name: "LR Warmup Steps",
    description: "Number of training steps over which the learning rate linearly ramps from zero to its target.",
    default: 1000,
    range: 0...100000,
    category: "Optimizer",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum LRWarmupSteps: TrainingParameterKey {}

@TrainingParameter(
    name: "Draw Penalty",
    description: "Contempt factor. When greater than 0, each drawn game's training outcome is rewritten from 0 to −drawPenalty before it reaches the trainer, so draws train as partial losses and the network is discouraged from drawing. 0 (default) leaves draws neutral; 1.0 trains draws as full losses. Negative values have no effect.",
    default: 0.0,
    range: 0.0...1.0,
    category: "Optimizer",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum DrawPenalty: TrainingParameterKey {}

@TrainingParameter(
    name: "Self-Play Start Tau",
    description: "Initial sampling temperature for self-play games at game-total ply 0 (the starting position). Decays toward target by self_play_tau_decay_per_ply each game-total ply (i.e. each half-move from either side advances the schedule).",
    default: 0.2,
    range: 0.01...5.0,
    category: "Self-Play Sampling",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum SelfPlayStartTau: TrainingParameterKey {}

@TrainingParameter(
    name: "Self-Play Target Tau",
    description: "Floor sampling temperature for self-play games — start_tau decays toward this value.",
    default: 0.02,
    range: 0.01...5.0,
    category: "Self-Play Sampling",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum SelfPlayTargetTau: TrainingParameterKey {}

@TrainingParameter(
    name: "Self-Play Tau Decay Per Ply",
    description: "Decay applied to tau on every game-total ply (each half-move from either side), moving start_tau toward target_tau during a self-play game. tau(ply) = max(target_tau, start_tau − decay·ply).",
    default: 0.02,
    range: 0.0...1.0,
    category: "Self-Play Sampling",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum SelfPlayTauDecayPerPly: TrainingParameterKey {}

@TrainingParameter(
    name: "Self-Play Draw Keep Fraction",
    description: "Fraction of self-play games ending in a draw that are pushed into the replay buffer at game end. 1.0 = keep every drawn game (legacy behavior, no filtering); 0.0 = discard every drawn game (only decisive games train). Decisive (checkmate) games are always kept regardless of this knob. The replay-ratio controller targets the EMITTED positions/sec rate, so dropping draws automatically slows training to keep the cons/prod ratio at target.",
    default: 1.0,
    range: 0.0...1.0,
    category: "Self-Play Sampling",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum SelfPlayDrawKeepFraction: TrainingParameterKey {}

@TrainingParameter(
    name: "Self-Play Max Plies Per Game",
    description: "Self-play games are auto-terminated when they reach this many plies. Acts as a safety net against games that fail to terminate via the 50-move rule or 3-fold repetition. Terminated games are NOT emitted — they're counted as 'dropped' in the Played stats and never reach the replay buffer. Applies to self-play only — arena games are not affected.",
    default: 450,
    range: 25...500,
    category: "Self-Play Sampling",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum SelfPlayMaxPliesPerGame: TrainingParameterKey {}

@TrainingParameter(
    name: "Draw-Watch pDraw Threshold",
    description: "Per-ply pDraw value (W/D/L softmax draw slot) a self-play position must clear to count toward the draw-watch streak. When N consecutive plies in the same game clear this threshold (N from 'Draw-Watch Streak Length', default 8), the game is flagged on the Draw-watch chart tile. With the 'Terminate flagged games' toggle off (default) flagging is purely observational; with it on, the game is dropped immediately on flag fire. Lowering this catches more games (and earlier); raising it tightens the precision-toward-draw calibration.",
    default: 0.985,
    range: 0.5...1.0,
    category: "Self-Play Sampling",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum DrawWatchPDrawThreshold: TrainingParameterKey {}

@TrainingParameter(
    name: "Terminate Draw-Watched Games",
    description: "When ON: self-play games whose N-ply pDraw streak completes are dropped on the spot — same drop path as ply-cap-terminated games (no flush to the replay buffer, counted as 'dropped' in the [STATS] outcomes). Saves the GPU/throughput cost of playing out games the network has already decided are drawn. When OFF (default): the draw-watch is purely observational; games play to natural termination. Toggling this OFF mid-session lets the calibration metric on the Draw-watch chart tile resume showing flag→draw precision (a meaningless metric when termination is engaged because every flagged game is forced to a draw).",
    default: false,
    category: "Self-Play Sampling",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum DrawWatchTerminateGames: TrainingParameterKey {}

@TrainingParameter(
    name: "Draw-Watch Streak Length",
    description: "Number of consecutive plies a self-play position must clear the pDraw threshold to count as a draw-watch flag. Lowering this fires flags earlier (catches more games, with looser confidence in their draw nature); raising it requires the network to be sustained-confident for longer (fewer flags but tighter calibration). Default 8 is a reasonable balance — long enough to filter out one-off pDraw spikes, short enough to catch the network's confident-draw signal before games drag on. Lives alongside the threshold + terminate toggle in Self-Play Sampling; all three are re-read by the driver on every tick.",
    default: 8,
    range: 2...32,
    category: "Self-Play Sampling",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum DrawWatchStreakLength: TrainingParameterKey {}

@TrainingParameter(
    name: "Arena Start Tau",
    description: "Initial sampling temperature for arena games. Decays toward Arena Target Tau by Arena Tau Decay Per Ply each game-total ply.",
    default: 0.2,
    range: 0.01...5.0,
    category: "Arena",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum ArenaStartTau: TrainingParameterKey {}

@TrainingParameter(
    name: "Arena Target Tau",
    description: "Floor sampling temperature for arena games.",
    default: 0.02,
    range: 0.01...5.0,
    category: "Arena",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum ArenaTargetTau: TrainingParameterKey {}

@TrainingParameter(
    name: "Arena Tau Decay Per Ply",
    description: "Decay applied to tau on every game-total ply (each half-move from either side), moving arena start_tau toward target_tau.",
    default: 0.02,
    range: 0.0...1.0,
    category: "Arena",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum ArenaTauDecayPerPly: TrainingParameterKey {}

@TrainingParameter(
    name: "Replay Ratio Target",
    description: "Target ratio of consumed (training) positions to produced (self-play) positions. ReplayRatioController auto-adjusts step delay to track this.",
    default: 0.48,
    range: 0.01...100.0,
    category: "Replay Buffer",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum ReplayRatioTarget: TrainingParameterKey {}

@TrainingParameter(
    name: "Replay Ratio Auto Adjust",
    description: "Whether ReplayRatioController auto-tunes the trainer step delay to track Replay Ratio Target.",
    default: false,
    category: "Replay Buffer",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum ReplayRatioAutoAdjust: TrainingParameterKey {}

@TrainingParameter(
    name: "Record Self-Play Games",
    description: "Record completed (post-draw-filter) self-play games to a reusable game corpus under Corpora/. Read once at run start (not live-tunable).",
    default: false,
    category: "Self-Play Sampling",
    liveTunable: false,
    absentValue: .currentSetting
)
public enum RecordSelfPlayGames: TrainingParameterKey {}

@TrainingParameter(
    name: "Self-Play Concurrency",
    description: "Parallel self-play game count. More = faster replay-buffer fill but more GPU contention.",
    default: 180,
    range: 1...8192,
    category: "Training Window",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum SelfPlayConcurrency: TrainingParameterKey {}

@TrainingParameter(
    name: "Training Step Delay (ms)",
    description: "Delay between trainer SGD steps in milliseconds. Auto-adjusted by ReplayRatioController when auto-adjust is on.",
    default: 0,
    range: 0...3000,
    category: "Training Window",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingStepDelayMs: TrainingParameterKey {}

@TrainingParameter(
    name: "Self-Play Delay (ms)",
    description: "Per-game-per-worker delay between self-play games in milliseconds. Used only when replay-ratio auto-adjust is OFF; auto-adjust on lets the controller manage it.",
    default: 0,
    range: 0...3000,
    category: "Training Window",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum SelfPlayDelayMs: TrainingParameterKey {}

@TrainingParameter(
    name: "Training Batch Size",
    description: "SGD minibatch size. Couples with learning_rate (scaled via sqrt_batch_scaling_lr) and weight_decay.",
    default: 4096,
    range: 32...65536,
    category: "Training Window",
    liveTunable: false,
    absentValue: .refuseExact
)
public enum TrainingBatchSize: TrainingParameterKey {}

@TrainingParameter(
    name: "Replay Buffer Capacity",
    description: "Maximum number of positions retained in the FIFO replay buffer.",
    default: 1000000,
    range: 1000...10000000,
    category: "Replay Buffer",
    liveTunable: false,
    absentValue: .refuseExact
)
public enum ReplayBufferCapacity: TrainingParameterKey {}

@TrainingParameter(
    name: "Replay Buffer Min Positions Before Training",
    description: "Number of self-play positions accumulated before the trainer starts pulling minibatches.",
    default: 500000,
    range: 0...10000000,
    category: "Replay Buffer",
    liveTunable: false,
    absentValue: .currentSetting
)
public enum ReplayBufferMinPositionsBeforeTraining: TrainingParameterKey {}

@TrainingParameter(
    name: "Max Plies From Any 1 Game",
    description: "Cap on how many plies may be drawn from any single game (self-play, corpus or engine game) within one training batch. Decorrelates the minibatch by forcing it to span many distinct games rather than letting one long marathon dominate. At the default (10), the cap is essentially always active for long games at typical batch sizes (e.g. 4096); near the range max (400), the cap rarely binds.",
    default: 10,
    range: 1...400,
    category: "Replay Buffer",
    liveTunable: true,
    absentValue: .declaredRangeMaximum
)
public enum MaxPliesFromAnyOneGame: TrainingParameterKey {}

@TrainingParameter(
    name: "Target Sampled Game Length (plies)",
    description: "When > 0, the batch sampler exponentially down-weights positions from long games so the position-weighted mean game length of the sampled batch approaches this value (in plies). 0 disables the length tilt, and any value at or above the buffer's natural mean game length leaves the batch effectively untilted. To de-weight shuffle-draw marathons, set it below the buffer's natural mean.",
    default: 999,
    range: 0...10000,
    category: "Replay Buffer",
    liveTunable: true,
    absentValue: .refuseExact
)
public enum TargetSampledGameLengthPlies: TrainingParameterKey {}

@TrainingParameter(
    name: "Max Draws Per Batch (%)",
    description: "Ceiling on the percentage of positions in a training batch that come from drawn games. If the buffer holds fewer drawn positions than the cap allows, the batch simply contains fewer (no padding); freed slots go to positions from decisive games. 100 disables the cap.",
    default: 100,
    range: 0...100,
    category: "Replay Buffer",
    liveTunable: true,
    absentValue: .preFeature(100)
)
public enum MaxDrawPercentPerBatch: TrainingParameterKey {}

@TrainingParameter(
    name: "Stratify Training Batches By Game Phase",
    description: "Stratify training minibatches by game phase. When ON, each batch is drawn with roughly equal weight from four game-phase buckets defined by NON-PAWN piece count: 0–4 (deep endgame), 5–8 (late endgame), 9–14 (middlegame), 15–22 (full piece set). This compensates for the replay buffer's natural skew toward late-endgame positions, where the trainer otherwise sees ~2× as many endgame as middlegame samples. The per-batch draw-percent cap and per-game K cap do NOT apply while this is on (V1 limitation) — the UI grays those controls out with an inline banner while stratification is on. Bucket distribution converges to balanced as the buffer fills; the popover's per-batch mini-chart shows the realized mix vs the buffer's natural mix.",
    default: false,
    category: "Replay Buffer",
    liveTunable: true,
    absentValue: .preFeature(false)
)
public enum ReplayBufferStratifyByMaterial: TrainingParameterKey {}

@TrainingParameter(
    name: "Arena Promote Threshold",
    description: "Minimum candidate score (in [0, 1]) required to promote the candidate over the champion.",
    default: 0.53,
    range: 0.5...1.0,
    category: "Arena",
    liveTunable: false,
    absentValue: .currentSetting
)
public enum ArenaPromoteThreshold: TrainingParameterKey {}

@TrainingParameter(
    name: "Arena Games Per Tournament",
    description: "Number of candidate-vs-champion games per arena run. Higher = tighter Wilson confidence interval.",
    default: 400,
    range: 4...10000,
    category: "Arena",
    liveTunable: false,
    absentValue: .currentSetting
)
public enum ArenaGamesPerTournament: TrainingParameterKey {}

@TrainingParameter(
    name: "Arena Auto Interval (sec)",
    description: "Automatic arena interval in seconds; the play-and-train loop schedules a new arena every N seconds.",
    default: 900.0,
    range: 60.0...86400.0,
    category: "Arena",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum ArenaAutoIntervalSec: TrainingParameterKey {}

@TrainingParameter(
    name: "Candidate Probe Interval (sec)",
    description: "Interval between candidate forward-pass probes for collapse-detection telemetry.",
    default: 15.0,
    range: 1.0...3600.0,
    category: "Collapse Detection",
    liveTunable: false,
    absentValue: .currentSetting
)
public enum CandidateProbeIntervalSec: TrainingParameterKey {}

@TrainingParameter(
    name: "Legal-Mass Collapse Threshold",
    description: "If illegal_mass_sum stays at or above this for the no-improvement window, the run early-bails.",
    default: 0.99,
    range: 0.5...1.0,
    category: "Collapse Detection",
    liveTunable: false,
    absentValue: .currentSetting
)
public enum LegalMassCollapseThreshold: TrainingParameterKey {}

@TrainingParameter(
    name: "Legal-Mass Collapse Grace (sec)",
    description: "Post-training-start grace window during which legal-mass collapse early-bail is suppressed.",
    default: 600.0,
    range: 0.0...86400.0,
    category: "Collapse Detection",
    liveTunable: false,
    absentValue: .currentSetting
)
public enum LegalMassCollapseGraceSeconds: TrainingParameterKey {}

@TrainingParameter(
    name: "Legal-Mass Collapse No-Improvement Probes",
    description: "Number of consecutive collapsed probes (after grace) before the run early-bails.",
    default: 8,
    range: 1...1000,
    category: "Collapse Detection",
    liveTunable: false,
    absentValue: .currentSetting
)
public enum LegalMassCollapseNoImprovementProbes: TrainingParameterKey {}

@TrainingParameter(
    name: "Arena Concurrency",
    description: "Number of concurrent arena games. Higher = faster arena throughput at cost of GPU contention.",
    default: 400,
    range: 1...1024,
    category: "Arena",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum ArenaConcurrency: TrainingParameterKey {}

// MARK: Arena promotion criterion (score threshold vs SPRT)
//
// The SPRT knobs below are inert while the criterion is Score Threshold, and
// `Arena Games Per Tournament` is inert while it is SPRT: a sequential test
// decides its own sample size, and capping it at a fixed count destroys the
// calibration the test exists to provide (measured: ~0.6% accept where β
// promises 95%). See `documentation/arena-sprt.md`.
//
// All are `liveTunable: false`. The likelihood ratio is only meaningful
// against hypotheses fixed for the whole test, so these are snapshotted at
// arena start and a mid-arena edit takes effect on the next arena.

@TrainingParameter(
    name: "Arena Promotion Criterion",
    description: "Which rule decides promotion: 0 = score threshold (candidate score over a fixed game count must clear Arena Promote Threshold), 1 = SPRT (sequential test of elo0 vs elo1 at error rates alpha/beta, running until the evidence crosses a bound). SPRT ignores Arena Games Per Tournament and Arena Promote Threshold.",
    default: 1,
    range: 0...1,
    category: "Arena",
    id: "arena_promotion_criterion",
    liveTunable: false,
    absentValue: .preFeature(0)
)
public enum ArenaPromotionCriterionParameter: TrainingParameterKey {}

@TrainingParameter(
    name: "Arena SPRT elo0 (H0)",
    description: "SPRT null hypothesis, in Elo: the candidate is exactly this many Elo stronger than the champion. Usually 0 -- 'no improvement'. Must be below elo1.",
    default: 0.0,
    range: -50.0...50.0,
    category: "Arena",
    liveTunable: false,
    absentValue: .currentSetting
)
public enum ArenaSPRTElo0: TrainingParameterKey {}

@TrainingParameter(
    name: "Arena SPRT elo1 (H1)",
    description: "SPRT alternative hypothesis, in Elo: the smallest improvement the test is asked to detect. Smaller values need far more games (simulated at an 0.85 draw rate: ~720 median games at 10 Elo, ~190 at 20, ~60 at 35).",
    default: 10.0,
    range: -50.0...50.0,
    category: "Arena",
    liveTunable: false,
    absentValue: .currentSetting
)
public enum ArenaSPRTElo1: TrainingParameterKey {}

@TrainingParameter(
    name: "Arena SPRT alpha",
    description: "SPRT type I error rate: long-run probability of promoting a candidate that is only elo0 strong. Lower = stricter promotion, more games per decision.",
    default: 0.05,
    range: 0.001...0.5,
    category: "Arena",
    liveTunable: false,
    absentValue: .currentSetting
)
public enum ArenaSPRTAlpha: TrainingParameterKey {}

@TrainingParameter(
    name: "Arena SPRT beta",
    description: "SPRT type II error rate: long-run probability of rejecting a candidate that genuinely is elo1 strong. Lower = fewer missed improvements, more games per decision. alpha + beta must be below 1.",
    default: 0.05,
    range: 0.001...0.5,
    category: "Arena",
    liveTunable: false,
    absentValue: .currentSetting
)
public enum ArenaSPRTBeta: TrainingParameterKey {}

@TrainingParameter(
    name: "Arena SPRT Min Games",
    description: "Games that must complete before the SPRT may fire at all. Guards against an early streak crossing a boundary on almost no evidence.",
    default: 32,
    range: 2...10000,
    category: "Arena",
    liveTunable: false,
    absentValue: .currentSetting
)
public enum ArenaSPRTMinGames: TrainingParameterKey {}

@TrainingParameter(
    name: "Arena SPRT Max Games",
    description: "Runaway guard for the SPRT; 0 means unbounded. Reaching it with the evidence still between the bounds is INCONCLUSIVE and never promotes. Set it far above the expected decision point -- hitting it routinely means elo0 and elo1 are too close together, not that the candidate is bad.",
    default: 20000,
    range: 0...1000000,
    category: "Arena",
    liveTunable: false,
    absentValue: .currentSetting
)
public enum ArenaSPRTMaxGames: TrainingParameterKey {}


@TrainingParameter(
    name: "Batch Stats Interval",
    description: "Compute the per-batch statistics and the graph diagnostics (policy entropy, value W/D/L, played-move probability) every N training steps, and on every fixed step-line step (every 50 through trainer step 1000, then every 1000). 0: no batch statistics; the diagnostics then run every 10 steps. The [BATCH-STATS] line is written with the step lines ([STATS] / [REPLAY] / [VS-UCI]), not on every statistics step. Cost is ~1ms per evaluated batch.",
    default: 10,
    range: 0...10000,
    category: "Observability",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum BatchStatsInterval: TrainingParameterKey {}

@TrainingParameter(
    name: "Step Line Interval (sec)",
    description: "The step lines ([STATS] in the app, [REPLAY] for corpus replay, [VS-UCI] for train-vs-UCI) are written at a segment's first step, every 50 trainer steps through trainer step 1000, at every trainer step that is a multiple of 1000, and on the first diagnostics step at least this many seconds after the previous line (any line restarts the interval). The [BATCH-STATS] line and the live [LAYER-HEALTH] readout ride the step line. Logging only: it changes no training math. Read live by the app; the command-line paths read it once at start.",
    default: 180.0,
    range: 10.0...86400.0,
    category: "Observability",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum StepLineIntervalSec: TrainingParameterKey {}

@TrainingParameter(
    name: "KL Probe Interval",
    description: "Measure KL(policy before the SGD step || policy after) on the training minibatch every N steps, and chart it with its across-batch spread. 0 disables. This is the only metric that shows how far a step moves the policy in FUNCTION space -- gNorm measures the step in parameter space, and the two diverge: a large gradient across a flat region barely moves the distribution, a small one across a sharp region can move it a lot. Costs one extra forward pass on probe steps only (roughly 8-11% of a training step at batch 4096, so ~1% at interval 10). The probe holds the dropout RNG steady across both of its forward passes, so the measurement isolates the weight update at any dropout rate.",
    default: 100,
    range: 0...10000,
    category: "Observability",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum KLProbeInterval: TrainingParameterKey {}

// MARK: - LR / Momentum cycling (TRAINING_DYNAMICS_PLAN.md §3)
//
// Two independent repeating cycles — one for the learning rate (geometric
// interpolation between absolute endpoints), one for Polyak momentum (linear).
// The phase is a pure function of the trainer's global step, offset so the
// cycle begins when LR warmup ends, so resume is seamless. See `LRMomentumCycle.swift` for the math. Inverse coupling (high
// LR ↔ low momentum) is recovered either by enabling the momentum cycle with
// `momentum_cycle_invert = true` at an equal period, or — without having to
// keep the two in agreement by hand — by `momentum_follows_lr_cycle`, which
// drives momentum from the LR cycle's own phase. The LR cycle's peak and
// trough (and the follow-mode momentum bounds) come from `lr_cycle_keyframes`,
// so a long open-ended run anneals in whatever stages it is given.

@TrainingParameter(
    name: "LR Cycle Enabled",
    description: "Enable the repeating learning-rate cycle. When on, the base LR each step is set by the cycle (geometric interpolation between the trough and peak that LR Cycle Keyframes set, over LR Cycle Period Steps) instead of the static Learning Rate, then composed with the √batch multiplier. The cycle begins when LR warmup ends; during warmup the LR ramps linearly up to the cycle's starting value. Overrides the static base-LR schedule while enabled.",
    default: true,
    category: "LR/Momentum Cycling",
    id: "lr_cycle_enabled",
    liveTunable: true,
    absentValue: .preFeature(false)
)
public enum LRCycleEnabled: TrainingParameterKey {}

@TrainingParameter(
    name: "LR Cycle Period (steps)",
    description: "Full up-then-down period of the LR cycle, in optimizer steps. A sensible default is 2–8× the replay-buffer turnover (bufferCapacity / batchSize), the self-play analog of an epoch.",
    default: 20000,
    range: 1...10000000,
    category: "LR/Momentum Cycling",
    id: "lr_cycle_period_steps",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum LRCyclePeriodSteps: TrainingParameterKey {}

@TrainingParameter(
    name: "LR Cycle Count",
    description: "Number of LR cycles (counted from the end of warmup) to run before freezing at the cycle boundary (the trough, or the peak when inverted). 0 = unbounded (repeat forever), the default for open-ended self-play.",
    default: 0,
    range: 0...1000000,
    category: "LR/Momentum Cycling",
    id: "lr_cycle_count",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum LRCycleCount: TrainingParameterKey {}

@TrainingParameter(
    name: "LR Cycle Keyframes",
    description: "The LR cycle's peak and trough over the run, as keyframes: each sets, at a trainer step, the peak and trough LR the cycle swings between and — when momentum follows the LR cycle — the momentum at the LR peak and at the LR trough. Between keyframes the LR bounds move geometrically and the momentum bounds linearly; after the last keyframe they hold. The first keyframe is at step 0; steps strictly increase, none past 2,000,000,000; at most 64. Each trough > 0, peak ≥ trough, peak ≤ 10; momentum 0…0.99 with momentum at the peak ≤ momentum at the trough. A trough below 1e-4 barely moves the bf16 working weights (documentation/plans-active/LR_KEYFRAMES_PLAN.md).",
    default: LRKeyframeSchedule(keyframes: [
        LRKeyframe(step: 0, peak: 0.1, trough: 0.001, momentumAtPeak: 0.85, momentumAtTrough: 0.95),
        LRKeyframe(step: 1000, peak: 0.1, trough: 0.001, momentumAtPeak: 0.85, momentumAtTrough: 0.95),
        LRKeyframe(step: 1_001_000, peak: 1.0e-4, trough: 1.0e-6, momentumAtPeak: 0.90, momentumAtTrough: 0.95),
    ]),
    category: "LR/Momentum Cycling",
    id: "lr_cycle_keyframes",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum LRCycleKeyframes: TrainingParameterKey {}



@TrainingParameter(
    name: "LR Cycle Invert",
    description: "Flip the LR waveform so the cycle starts at its peak and dips to its trough at the midpoint. Default ON, so each cycle opens with a high-LR burst and anneals down into the trough before the next one.",
    default: true,
    category: "LR/Momentum Cycling",
    id: "lr_cycle_invert",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum LRCycleInvert: TrainingParameterKey {}

@TrainingParameter(
    name: "Momentum Cycle Enabled",
    description: "Enable the repeating Polyak-momentum cycle. When on, the momentum coefficient each step is set by the cycle (linear interpolation between Momentum Cycle Min and Max) instead of the static Momentum Coefficient. Like the LR cycle, it begins when LR warmup ends and holds its starting value during warmup.",
    default: true,
    category: "LR/Momentum Cycling",
    id: "momentum_cycle_enabled",
    liveTunable: true,
    absentValue: .preFeature(false)
)
public enum MomentumCycleEnabled: TrainingParameterKey {}

@TrainingParameter(
    name: "Momentum Cycle Period (steps)",
    description: "Full up-then-down period of the momentum cycle, in optimizer steps. Set equal to the LR Cycle Period (with Momentum Cycle Invert on) for Smith-style inverse coupling — high LR paired with low momentum.",
    default: 1000,
    range: 1...10000000,
    category: "LR/Momentum Cycling",
    id: "momentum_cycle_period_steps",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum MomentumCyclePeriodSteps: TrainingParameterKey {}

@TrainingParameter(
    name: "Momentum Cycle Count",
    description: "Number of momentum cycles (counted from the end of warmup) before freezing at the cycle boundary. 0 = unbounded (the default).",
    default: 0,
    range: 0...1000000,
    category: "LR/Momentum Cycling",
    id: "momentum_cycle_count",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum MomentumCycleCount: TrainingParameterKey {}

@TrainingParameter(
    name: "Momentum Cycle Min",
    description: "Polyak momentum at the cycle's low point (the period midpoint when inverted, where LR peaks). Smith's recommendation is ~0.85.",
    default: 0.75,
    range: 0.0...0.99,
    category: "LR/Momentum Cycling",
    id: "momentum_cycle_min",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum MomentumCycleMin: TrainingParameterKey {}

@TrainingParameter(
    name: "Momentum Cycle Max",
    description: "Polyak momentum at the cycle's high point (the period boundaries when inverted, where LR bottoms). Smith's recommendation is ~0.95.",
    default: 0.9,
    range: 0.0...0.99,
    category: "LR/Momentum Cycling",
    id: "momentum_cycle_max",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum MomentumCycleMax: TrainingParameterKey {}

@TrainingParameter(
    name: "Momentum Cycle Invert",
    description: "Flip the momentum waveform so it starts at Momentum Cycle Max and dips to Min at the midpoint. Default OFF. Turned on at a period equal to the LR Cycle Period, this makes momentum the inverse of LR (high LR ↔ low momentum), Smith's super-convergence coupling.",
    default: false,
    category: "LR/Momentum Cycling",
    id: "momentum_cycle_invert",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum MomentumCycleInvert: TrainingParameterKey {}




@TrainingParameter(
    name: "Momentum Follows LR Cycle",
    description: "When on (and momentum cycling is enabled), momentum uses the LR cycle's period and phase, inverted: lowest at the LR peak, highest at the LR trough. Its low and high bounds are the keyframes' momentum at the LR peak and at the LR trough. The separate momentum cycle's period, count, min, max and invert settings are then ignored. Requires the LR cycle to be enabled; otherwise the static momentum coefficient applies.",
    default: true,
    category: "LR/Momentum Cycling",
    id: "momentum_follows_lr_cycle",
    liveTunable: true,
    absentValue: .preFeature(false)
)
public enum MomentumFollowsLRCycle: TrainingParameterKey {}





// MARK: - Sessions / autosave policy

@TrainingParameter(
    name: "Periodic Autosave Interval (sec)",
    description: "Cadence of the periodic full-session autosave while Play-and-Train is active, in seconds. The default 21600 = 6 hours. Read live: the heartbeat reconciles a mid-session change against the running PeriodicSaveController and re-anchors the next-save deadline, so a shorter interval takes effect without restarting Play-and-Train. Does not affect manual saves or post-promotion autosaves.",
    default: 21600.0,
    range: 60.0...604800.0,
    category: "Sessions",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum PeriodicAutosaveIntervalSec: TrainingParameterKey {}

@TrainingParameter(
    name: "Max Periodic Autosaves Kept",
    description: "Retention cap on the number of periodic and post-promotion autosaves (`-periodic.dcmsession` and `-promote.dcmsession`, which includes Promote Trainee Now saves) kept on disk, counted as one pool across every session in the Sessions folder. After each successful periodic or post-promotion save, the pool is ranked newest first by the timestamp in the folder name and every autosave beyond this count is deleted. The save just written and the current resume target are never deleted, nor is any folder whose name and session.json do not agree on a minted session ID. Default 3. 0 = unlimited (no pruning). Manual (`-manual`) and signal (`-sigusr2`) saves are never pruned by this knob. Applies only when Automatic Save Pruning Enabled is on (and the build does not force pruning off); otherwise nothing is pruned whatever this cap says.",
    default: 3,
    range: 0...10000,
    category: "Sessions",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum MaxPeriodicAutosavesKept: TrainingParameterKey {}

@TrainingParameter(
    name: "Automatic Save Pruning Enabled",
    description: "Turns on the automatic-save retention pool: after each successful periodic or post-promotion save, delete the oldest `-periodic.dcmsession` and `-promote.dcmsession` folders, across every session, beyond Max Periodic Autosaves Kept (with that knob's protections — the save just written, the resume target, and unverified folders are never deleted). Off by default: no automatic save is ever deleted. NOTE: the current build forces pruning off regardless of this setting (a code-level kill switch, `CheckpointPaths.automaticSavePruningForcedOff`), so turning this on has no effect until a build lifts that switch; every periodic or post-promotion save logs a `[PRUNE] skipped` line naming the reason.",
    default: false,
    category: "Sessions",
    id: "automatic_save_pruning_enabled",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum AutomaticSavePruningEnabled: TrainingParameterKey {}

@TrainingParameter(
    name: "Session Save Include Replay Buffer",
    description: "Whether automatic session saves write the replay buffer (`replay_buffer.bin`, several GB at the usual capacities) into the session folder: the GUI's periodic, post-promotion and SIGUSR2 saves. A manual File > Save Session asks each time, starting from this setting. Off by default: a save holds the weights, optimizer state and run state, and a resume from it refills the buffer from new games before training continues, reported as `[RESUME] NOT EXACT: buffer`. On: the buffer is saved and a resume restores it. Read at each save.",
    default: false,
    category: "Sessions",
    id: "session_save_include_replay_buffer",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum SessionSaveIncludeReplayBuffer: TrainingParameterKey {}

// MARK: Training health alarms (TRAINING_HEALTH_ALARMS_PLAN.md, Part K)
//
// Operational knobs: they decide what the training-health monitor logs and
// whether an alarm stops the run, never the training math, so a resume
// keeps the live setting when a checkpoint has none (`.currentSetting`).
// The thresholds are declared constants (`TrainingHealthThresholds`, owner
// decision OD-14), not parameters. The GUI reads these at every
// evaluation; the command-line paths once at start.

@TrainingParameter(
    name: "Training Health Alarms Enabled",
    description: "Run the training-health checks on every training path (GUI Play-and-Train, corpus replay, train-vs-UCI): fourteen rules over every SGD step and the layer-health reads, logged as [ALARM] health lines and a [HEALTH] check line every Training Health Check Interval steps. Off: no evaluation at all, and one [HEALTH] alarms disabled line at run start. The checks only observe: no random draws, no change to the trainer, optimizer or replay buffer.",
    default: true,
    category: "Health",
    id: "training_health_alarms_enabled",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthAlarmsEnabled: TrainingParameterKey {}

@TrainingParameter(
    name: "Training Health Check Interval (steps)",
    description: "Trainer steps between [HEALTH] check lines (counters, cost, active alarms), the reminder line of every active alarm, and the rate limit of the worsen lines. The rules themselves are evaluated every 50 trainer steps whatever this is.",
    default: 1000,
    range: 50...100000,
    category: "Health",
    id: "training_health_check_interval_steps",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthCheckIntervalSteps: TrainingParameterKey {}

@TrainingParameter(
    name: "Training Health Learning Grace (steps)",
    description: "Trainer steps added to LR Warmup Steps before the illegal_mass rule's not-learned form applies (window median illegal mass still at or above 0.5). Its regression form and every damage rule apply from the first evaluation.",
    default: 1000,
    range: 0...100000,
    category: "Health",
    id: "training_health_learning_grace_steps",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthLearningGraceSteps: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Non-Finite",
    description: "What the non_finite alarm (a NaN or infinite value in the batch-norm state, ReZero α, any checkpointed tensor, or a step's loss, illegal mass or gradient norm. Critical only) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_non_finite",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionNonFinite: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Dead Channels",
    description: "What the dead_channels alarm (parked batch-norm channels (dead for ReLU / leaky ReLU, the pass-through equivalent for SiLU / GELU). Warning on any; critical at 5% of all such channels or 20% of one site's) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_dead_channels",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionDeadChannels: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Value FC1 Zero Velocity",
    description: "What the value_fc1_zero_velocity alarm (value-head FC1 units whose optimizer velocity is exactly zero (dead ReLU units). Warning at 5% of the units, critical at 50%; checked every 1000 trainer steps; applies only to a ReLU value hidden layer) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_value_fc1_zero_velocity",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionValueFC1ZeroVelocity: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Illegal Mass",
    description: "What the illegal_mass alarm (the window median of the illegal-move probability mass regressing after it was learned, or not learned past warmup plus the learning grace. Critical only) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_illegal_mass",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionIllegalMass: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Gradient Collapse",
    description: "What the gradient_collapse alarm (the window median of the pre-clip gradient norm below 0.1. Critical only) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_gradient_collapse",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionGradientCollapse: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Loss Spike",
    description: "What the loss_spike alarm (the window's loss against the median loss of the 1000 trainer steps before it (median 1.5x or maximum 3x). Warning only, so 1 (stop on critical) never stops) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_loss_spike",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionLossSpike: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Policy Offset Drift",
    description: "What the policy_offset_drift alarm (the window median of |policy logit mean| at or above 3. Warning only, so 1 (stop on critical) never stops) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_policy_offset_drift",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionPolicyOffsetDrift: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: BN Running Variance Runaway",
    description: "What the bn_running_variance_runaway alarm (the largest batch-norm running-variance max/median ratio at or above 1000. Warning only, so 1 (stop on critical) never stops) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_bn_running_variance_runaway",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionBatchNormRunningVarianceRunaway: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Gradient Spike",
    description: "What the gradient_spike alarm (the window's largest pre-clip gradient norm at or above 5x the median of the 1000 trainer steps before it. Warning only, so 1 (stop on critical) never stops) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_gradient_spike",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionGradientSpike: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Divergence",
    description: "What the divergence alarm (the window medians of policy entropy and gradient norm: critical when entropy < 0.5 or gNorm > 500, warning when entropy < 1.0 together with gNorm > 50 — the GUI banner's divergence condition) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_divergence",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionDivergence: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Value Saturation",
    description: "What the value_saturation alarm (the window median of the value head's mean |p_win − p_loss|: warning at 0.97, critical at 0.995 — the GUI banner's value-saturation condition) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_value_saturation",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionValueSaturation: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Value Draw Saturation",
    description: "What the value_draw_saturation alarm (the window median of the value head's mean p_draw: warning at 0.92, critical at 0.97 (a fresh head starts at 0.75) — the GUI banner's draw condition) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_value_draw_saturation",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionValueDrawSaturation: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Legal Mass Stall",
    description: "What the legal_mass_stall alarm (window median illegal mass above Legal-Mass Collapse Threshold on Legal-Mass Collapse No-Improvement Probes consecutive evaluations with no improvement, past warmup plus the learning grace — the GUI legal-mass probe's condition. Critical only) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_legal_mass_stall",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionLegalMassStall: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: BN Running Variance Jump",
    description: "What the bn_running_variance_jump alarm (a batch-norm channel's running variance at ≥ 10× its site's median that rose ≥ 10× above its lowest value in the previous 1,000 trainer steps — critical when the channel is at ≥ 100× — or the number of channels at ≥ 10× rising to at least twice, and at least 5 more than, its lowest in the previous 1,000 trainer steps; judged from the learning gate on) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_bn_running_variance_jump",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionBatchNormRunningVarianceJump: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Engram Memory Ignored",
    description: "What the engram_memory_ignored alarm (Engram models only: past warmup plus the learning grace, a branch's step-line window gate mean below 0.02 or its value projection's norm below 1e-4 — the memory never engaged; warning only; thresholds provisional) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_engram_memory_ignored",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionEngramMemoryIgnored: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Engram Memory Dominant",
    description: "What the engram_memory_dominant alarm (Engram models only: a branch's step-line window mean of the contribution ratio ‖α·v‖/‖h‖ above 1.0 on three step lines spanning at least 100 trainer steps — the memory louder than the trunk; warning only; thresholds provisional) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_engram_memory_dominant",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionEngramMemoryDominant: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Engram Table Runaway",
    description: "What the engram_table_runaway alarm (Engram models only: a table's largest row norm at or above 50× its starting scale std·√width (warning), or any non-finite table value (critical), read on step lines; thresholds provisional) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_engram_table_runaway",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionEngramTableRunaway: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Engram Gradient Dominance",
    description: "What the engram_gradient_dominance alarm (Engram models only: the tables' share of the squared global gradient norm above 0.5 on three step lines spanning at least 100 trainer steps — the global clip then throttles the trunk; warning only; thresholds provisional) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_engram_gradient_dominance",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionEngramGradientDominance: TrainingParameterKey {}

@TrainingParameter(
    name: "Health Action: Engram Index Anomaly",
    description: "What the engram_index_anomaly alarm (Engram models only: in a step-line window, a head's distinct rows looked up below 1% of min(lookups, rows) (warning), or below half of min(64, rows) — fewer rows than one position's 64 distinct keys — or any index outside the table (critical): an indexing or hashing defect; thresholds provisional) does besides logging: 0 = log only (default), 1 = also stop the run while it is active at critical, 2 = also stop the run while it is active at any severity. A stop ends a command-line run through its final save (exit status 35) and suspends GUI training.",
    default: 0,
    range: 0...2,
    category: "Health",
    id: "training_health_action_engram_index_anomaly",
    liveTunable: true,
    absentValue: .currentSetting
)
public enum TrainingHealthActionEngramIndexAnomaly: TrainingParameterKey {}

// MARK: Reproducibility (determinism plan, Part A3.2)
//
// One master seed per run; every random stream (replay-buffer draws, each
// self-play / arena / train-vs-UCI game, probe subsets) derives from it by
// name. Not live-tunable: the seed is fixed for the life of a run. See
// `RunRandomSeed` (the one resolver) and `RandomSeedMode`.

@TrainingParameter(
    name: "Random Seed Mode",
    description: "Where a run's master seed comes from: 0 = unseeded (a seed is drawn at run start), 1 = seeded (Random Seed is used). Either way the run uses the seeded random streams and logs its seed on the [RUN] line, so an unseeded run can be replayed by giving its logged seed back (seeded mode, or --seed on the command line, which overrides both settings).",
    default: 0,
    range: 0...1,
    category: "Reproducibility",
    id: "random_seed_mode",
    liveTunable: false,
    absentValue: .preFeature(0)
)
public enum RandomSeedModeParameter: TrainingParameterKey {}

@TrainingParameter(
    name: "Random Seed",
    description: "The master seed used when Random Seed Mode = 1 (seeded); ignored, and logged as ignored, when unseeded. A whole number from 0 to 18446744073709551615, written in parameters.json as a decimal string (JSON numbers are doubles in many readers, which would drop the low bits of a large seed). Every random stream of the run — replay-buffer draws, each game's moves, probe subsets — derives from it by name, so the same seed on the same build, device and data reproduces the same draws.",
    default: UInt64(0),
    range: 0...UInt64.max,
    category: "Reproducibility",
    id: "random_seed",
    liveTunable: false,
    absentValue: .refuseExact
)
public enum RandomSeed: TrainingParameterKey {}

// MARK: - TrainingParametersSnapshot

public struct TrainingParametersSnapshot: Sendable {
    fileprivate let values: [String: ParameterValue]

    public func value<K: TrainingParameterKey>(for key: K.Type) -> K.Value {
        let raw = values[K.id] ?? K.definition.defaultValue
        do {
            return try K.decode(raw)
        } catch {
            // Stored value validated on insert; should never happen. If the
            // baked-in default itself doesn't round-trip, that's a programmer
            // error in the parameter declaration — surface it loudly rather
            // than crash with an opaque `try!`.
            do {
                return try K.decode(K.definition.defaultValue)
            } catch {
                preconditionFailure("default value for \(K.id) does not round-trip through decode: \(error)")
            }
        }
    }

    public subscript<K: TrainingParameterKey>(_ key: K.Type) -> K.Value {
        value(for: key)
    }

    /// Untyped {id: ParameterValue} view of the snapshot. Used for diffing
    /// before/after when applying a JSON override, and for save/load
    /// that needs to iterate by id rather than by typed key.
    public func rawValueMap() -> [String: ParameterValue] {
        values
    }

    /// Every parameter at its declared default with `overrides` applied —
    /// a snapshot that does not depend on anyone's saved settings, for
    /// computations that must be reproducible (the resume-equivalence
    /// harness). Each override is validated against its declaration; an
    /// unknown id or out-of-range value throws.
    public nonisolated static func declaredDefaults(
        overriding overrides: [String: ParameterValue]
    ) throws -> TrainingParametersSnapshot {
        try TrainingParameters.validate(overrides)
        var values = Dictionary(uniqueKeysWithValues: TrainingParameters.allDefinitions.map { ($0.id, $0.defaultValue) })
        for (id, value) in overrides { values[id] = value }
        return TrainingParametersSnapshot(values: values)
    }

    /// This snapshot with `key`'s value replaced by `value`, as it is: no
    /// check against today's declared range. It exists for recording a value
    /// that was *in force* — a resumed checkpoint's schedule
    /// (`adoptingSchedule(_:)`), or a value a run captured at its start —
    /// which is what trained the weights even when the declaration's range
    /// has narrowed since. Anything that takes a value *from a user or a
    /// file to apply* goes through the validators instead
    /// (`declaredDefaults(overriding:)`, `TrainingParameters.validate`).
    /// The key's type makes the stored value's type right by construction.
    public func replacing<K: TrainingParameterKey>(_ key: K.Type, with value: K.Value) -> TrainingParametersSnapshot {
        var replaced = values
        replaced[K.id] = K.encode(value)
        return TrainingParametersSnapshot(values: replaced)
    }
}

// Typed accessors on the snapshot — keep parallel with the stored properties on TrainingParameters.
public extension TrainingParametersSnapshot {
    var entropyBonus: Double { value(for: EntropyBonus.self) }
    var illegalMassWeight: Double { value(for: IllegalMassWeight.self) }
    var policyLabelSmoothingEpsilon: Double { value(for: PolicyLabelSmoothingEpsilon.self) }
    var policyLabelSmoothingMode: PolicyLabelSmoothingMode {
        PolicyLabelSmoothingMode(persistedRawValue: value(for: PolicyLabelSmoothingModeParameter.self))
    }
    var policyLabelSmoothingPerMove: Double { value(for: PolicyLabelSmoothingPerMove.self) }
    var policyLabelSmoothingPerMoveCap: Double { value(for: PolicyLabelSmoothingPerMoveCap.self) }
    var valueLabelSmoothingEpsilon: Double { value(for: ValueLabelSmoothingEpsilon.self) }
    var gradClipMaxNorm: Double { value(for: GradClipMaxNorm.self) }
    var relativeGradClipMode: Int { value(for: RelativeGradClipMode.self) }
    var relativeGradClipMultiple: Double { value(for: RelativeGradClipMultiple.self) }
    var relativeGradClipWindowSteps: Int { value(for: RelativeGradClipWindowSteps.self) }
    var relativeGradClipMinHistorySteps: Int { value(for: RelativeGradClipMinHistorySteps.self) }
    var relativeGradClipFloor: Double { value(for: RelativeGradClipFloor.self) }
    var weightDecay: Double { value(for: WeightDecay.self) }
    var dropoutRate: Double { value(for: DropoutRate.self) }
    var policyLossWeight: Double { value(for: PolicyLossWeight.self) }
    var valueLossWeight: Double { value(for: ValueLossWeight.self) }
    var learningRate: Double { value(for: LearningRate.self) }
    var momentumCoeff: Double { value(for: MomentumCoeff.self) }
    var sqrtBatchScalingLR: Bool { value(for: SqrtBatchScalingLR.self) }
    var negativeAdvantagePolicyLoss: NegativeAdvantagePolicyLoss {
        NegativeAdvantagePolicyLoss(persistedRawValue: value(for: NegativeAdvantagePolicyLossParameter.self))
    }
    var policyMoveCredit: PolicyMoveCredit {
        PolicyMoveCredit(persistedRawValue: value(for: PolicyMoveCreditParameter.self))
    }
    var policyMoveCreditLambda: Double { value(for: PolicyMoveCreditLambda.self) }
    var engramTableLRMultiplier: Double { value(for: EngramTableLRMultiplier.self) }
    var engramTableWeightDecay: Bool { value(for: EngramTableWeightDecay.self) }
    var engramValueProjectionWeightDecay: Bool { value(for: EngramValueProjectionWeightDecay.self) }
    var engramKeyProjectionWeightDecay: Bool { value(for: EngramKeyProjectionWeightDecay.self) }
    var engramTableUpdate: EngramTableUpdate {
        EngramTableUpdate(persistedRawValue: value(for: EngramTableUpdateParameter.self))
    }
    var engramTableMomentum: Bool { value(for: EngramTableMomentum.self) }
    var lrWarmupSteps: Int { value(for: LRWarmupSteps.self) }
    var drawPenalty: Double { value(for: DrawPenalty.self) }
    var selfPlayStartTau: Double { value(for: SelfPlayStartTau.self) }
    var selfPlayTargetTau: Double { value(for: SelfPlayTargetTau.self) }
    var selfPlayTauDecayPerPly: Double { value(for: SelfPlayTauDecayPerPly.self) }
    var selfPlayDrawKeepFraction: Double { value(for: SelfPlayDrawKeepFraction.self) }
    var selfPlayMaxPliesPerGame: Int { value(for: SelfPlayMaxPliesPerGame.self) }
    var recordSelfPlayGames: Bool { value(for: RecordSelfPlayGames.self) }
    var drawWatchPDrawThreshold: Double { value(for: DrawWatchPDrawThreshold.self) }
    var drawWatchTerminateGames: Bool { value(for: DrawWatchTerminateGames.self) }
    var drawWatchStreakLength: Int { value(for: DrawWatchStreakLength.self) }
    var arenaStartTau: Double { value(for: ArenaStartTau.self) }
    var arenaTargetTau: Double { value(for: ArenaTargetTau.self) }
    var arenaTauDecayPerPly: Double { value(for: ArenaTauDecayPerPly.self) }
    var replayRatioTarget: Double { value(for: ReplayRatioTarget.self) }
    var replayRatioAutoAdjust: Bool { value(for: ReplayRatioAutoAdjust.self) }
    var selfPlayConcurrency: Int { value(for: SelfPlayConcurrency.self) }
    var trainingStepDelayMs: Int { value(for: TrainingStepDelayMs.self) }
    var selfPlayDelayMs: Int { value(for: SelfPlayDelayMs.self) }
    var trainingBatchSize: Int { value(for: TrainingBatchSize.self) }
    var replayBufferCapacity: Int { value(for: ReplayBufferCapacity.self) }
    var replayBufferMinPositionsBeforeTraining: Int { value(for: ReplayBufferMinPositionsBeforeTraining.self) }
    var maxPliesFromAnyOneGame: Int { value(for: MaxPliesFromAnyOneGame.self) }
    var targetSampledGameLengthPlies: Int { value(for: TargetSampledGameLengthPlies.self) }
    var maxDrawPercentPerBatch: Int { value(for: MaxDrawPercentPerBatch.self) }
    var replayBufferStratifyByMaterial: Bool { value(for: ReplayBufferStratifyByMaterial.self) }
    var arenaPromoteThreshold: Double { value(for: ArenaPromoteThreshold.self) }
    var arenaGamesPerTournament: Int { value(for: ArenaGamesPerTournament.self) }
    var arenaAutoIntervalSec: Double { value(for: ArenaAutoIntervalSec.self) }
    var candidateProbeIntervalSec: Double { value(for: CandidateProbeIntervalSec.self) }
    var legalMassCollapseThreshold: Double { value(for: LegalMassCollapseThreshold.self) }
    var legalMassCollapseGraceSeconds: Double { value(for: LegalMassCollapseGraceSeconds.self) }
    var legalMassCollapseNoImprovementProbes: Int { value(for: LegalMassCollapseNoImprovementProbes.self) }
    var arenaConcurrency: Int { value(for: ArenaConcurrency.self) }
    var arenaPromotionCriterion: ArenaPromotionCriterion {
        ArenaPromotionCriterion(persistedRawValue: value(for: ArenaPromotionCriterionParameter.self))
    }
    var arenaSPRTElo0: Double { value(for: ArenaSPRTElo0.self) }
    var arenaSPRTElo1: Double { value(for: ArenaSPRTElo1.self) }
    var arenaSPRTAlpha: Double { value(for: ArenaSPRTAlpha.self) }
    var arenaSPRTBeta: Double { value(for: ArenaSPRTBeta.self) }
    var arenaSPRTMinGames: Int { value(for: ArenaSPRTMinGames.self) }
    var arenaSPRTMaxGames: Int { value(for: ArenaSPRTMaxGames.self) }
    var batchStatsInterval: Int { value(for: BatchStatsInterval.self) }
    var klProbeInterval: Int { value(for: KLProbeInterval.self) }
    var stepLineIntervalSec: Double { value(for: StepLineIntervalSec.self) }
    var lrCycleEnabled: Bool { value(for: LRCycleEnabled.self) }
    var lrCyclePeriodSteps: Int { value(for: LRCyclePeriodSteps.self) }
    var lrCycleCount: Int { value(for: LRCycleCount.self) }
    var lrCycleKeyframes: LRKeyframeSchedule { value(for: LRCycleKeyframes.self) }
    var lrCycleInvert: Bool { value(for: LRCycleInvert.self) }
    var momentumCycleEnabled: Bool { value(for: MomentumCycleEnabled.self) }
    var momentumCyclePeriodSteps: Int { value(for: MomentumCyclePeriodSteps.self) }
    var momentumCycleCount: Int { value(for: MomentumCycleCount.self) }
    var momentumCycleMin: Double { value(for: MomentumCycleMin.self) }
    var momentumCycleMax: Double { value(for: MomentumCycleMax.self) }
    var momentumCycleInvert: Bool { value(for: MomentumCycleInvert.self) }
    var momentumFollowsLRCycle: Bool { value(for: MomentumFollowsLRCycle.self) }
    var periodicAutosaveIntervalSec: Double { value(for: PeriodicAutosaveIntervalSec.self) }
    var maxPeriodicAutosavesKept: Int { value(for: MaxPeriodicAutosavesKept.self) }
    var automaticSavePruningEnabled: Bool { value(for: AutomaticSavePruningEnabled.self) }
    var sessionSaveIncludeReplayBuffer: Bool { value(for: SessionSaveIncludeReplayBuffer.self) }
    var trainingHealthAlarmsEnabled: Bool { value(for: TrainingHealthAlarmsEnabled.self) }
    var trainingHealthCheckIntervalSteps: Int { value(for: TrainingHealthCheckIntervalSteps.self) }
    var trainingHealthLearningGraceSteps: Int { value(for: TrainingHealthLearningGraceSteps.self) }
    var randomSeedMode: RandomSeedMode {
        RandomSeedMode(persistedRawValue: value(for: RandomSeedModeParameter.self))
    }
    var randomSeed: UInt64 { value(for: RandomSeed.self) }

}


// `arenaSPRTConfig()` returns `ArenaSPRT.SPRTConfig`, which is internal, so it
// cannot sit in the public accessor extension above.
extension TrainingParametersSnapshot {

    /// The action parameter of one training-health rule, as the typed enum.
    /// The one mapping from a rule to its parameter key on the snapshot side
    /// (`TrainingParameters.trainingHealthActionKeyPath(for:)` is the
    /// singleton's).
    func trainingHealthAction(for rule: TrainingHealthRule) -> TrainingHealthAction {
        let raw: Int
        switch rule {
        case .nonFinite: raw = value(for: TrainingHealthActionNonFinite.self)
        case .deadChannels: raw = value(for: TrainingHealthActionDeadChannels.self)
        case .valueFC1ZeroVelocity: raw = value(for: TrainingHealthActionValueFC1ZeroVelocity.self)
        case .illegalMass: raw = value(for: TrainingHealthActionIllegalMass.self)
        case .gradientCollapse: raw = value(for: TrainingHealthActionGradientCollapse.self)
        case .lossSpike: raw = value(for: TrainingHealthActionLossSpike.self)
        case .policyOffsetDrift: raw = value(for: TrainingHealthActionPolicyOffsetDrift.self)
        case .batchNormRunningVarianceRunaway: raw = value(for: TrainingHealthActionBatchNormRunningVarianceRunaway.self)
        case .gradientSpike: raw = value(for: TrainingHealthActionGradientSpike.self)
        case .divergence: raw = value(for: TrainingHealthActionDivergence.self)
        case .valueSaturation: raw = value(for: TrainingHealthActionValueSaturation.self)
        case .valueDrawSaturation: raw = value(for: TrainingHealthActionValueDrawSaturation.self)
        case .legalMassStall: raw = value(for: TrainingHealthActionLegalMassStall.self)
        case .batchNormRunningVarianceJump: raw = value(for: TrainingHealthActionBatchNormRunningVarianceJump.self)
        case .engramMemoryIgnored: raw = value(for: TrainingHealthActionEngramMemoryIgnored.self)
        case .engramMemoryDominant: raw = value(for: TrainingHealthActionEngramMemoryDominant.self)
        case .engramTableRunaway: raw = value(for: TrainingHealthActionEngramTableRunaway.self)
        case .engramGradientDominance: raw = value(for: TrainingHealthActionEngramGradientDominance.self)
        case .engramIndexAnomaly: raw = value(for: TrainingHealthActionEngramIndexAnomaly.self)
        }
        return TrainingHealthAction(persistedRawValue: raw)
    }
}

extension TrainingParametersSnapshot {

    /// Builds the validated SPRT configuration these parameters describe.
    ///
    /// Per-field ranges are enforced by the parameter definitions, but the
    /// cross-field constraints (`elo1 > elo0`, `alpha + beta < 1`,
    /// `minGames <= maxGames`) are relationships the registry cannot express,
    /// and a `parameters.json` or CLI override can set each field to a legal
    /// value while making the pair meaningless. `ArenaSPRT.SPRTConfig`'s
    /// throwing init is the single place those are checked, so this rethrows
    /// rather than repairing the combination: an arena that cannot form a
    /// valid test must say so, not quietly run a different test.
    func arenaSPRTConfig() throws -> ArenaSPRT.SPRTConfig {
        try ArenaSPRT.SPRTConfig(
            elo0: arenaSPRTElo0,
            elo1: arenaSPRTElo1,
            alpha: arenaSPRTAlpha,
            beta: arenaSPRTBeta,
            minGames: arenaSPRTMinGames,
            maxGames: arenaSPRTMaxGames
        )
    }
}

// MARK: - TrainingParameters singleton

@MainActor
@Observable
public final class TrainingParameters {
    public static let shared = TrainingParameters()

    // Stored properties — one per parameter. didSet persists to UserDefaults.
    // @Observable instruments these for SwiftUI re-renders.
    public var entropyBonus: Double { didSet { if !Self.commitAssignment(EntropyBonus.self, value: entropyBonus, oldValue: oldValue) { entropyBonus = oldValue } } }
    public var illegalMassWeight: Double { didSet { if !Self.commitAssignment(IllegalMassWeight.self, value: illegalMassWeight, oldValue: oldValue) { illegalMassWeight = oldValue } } }
    public var policyLabelSmoothingEpsilon: Double { didSet { if !Self.commitAssignment(PolicyLabelSmoothingEpsilon.self, value: policyLabelSmoothingEpsilon, oldValue: oldValue) { policyLabelSmoothingEpsilon = oldValue } } }
    /// Stored as the enum rather than its raw value so no use site ever sees
    /// the persisted integer; the `didSet` unwraps it at the persistence
    /// boundary, which is the only place the raw form is meaningful.
    public var policyLabelSmoothingMode: PolicyLabelSmoothingMode {
        didSet {
            if !Self.commitAssignment(PolicyLabelSmoothingModeParameter.self, value: policyLabelSmoothingMode.rawValue, oldValue: oldValue.rawValue) {
                policyLabelSmoothingMode = oldValue
            }
        }
    }
    public var policyLabelSmoothingPerMove: Double { didSet { if !Self.commitAssignment(PolicyLabelSmoothingPerMove.self, value: policyLabelSmoothingPerMove, oldValue: oldValue) { policyLabelSmoothingPerMove = oldValue } } }
    public var policyLabelSmoothingPerMoveCap: Double { didSet { if !Self.commitAssignment(PolicyLabelSmoothingPerMoveCap.self, value: policyLabelSmoothingPerMoveCap, oldValue: oldValue) { policyLabelSmoothingPerMoveCap = oldValue } } }
    public var valueLabelSmoothingEpsilon: Double { didSet { if !Self.commitAssignment(ValueLabelSmoothingEpsilon.self, value: valueLabelSmoothingEpsilon, oldValue: oldValue) { valueLabelSmoothingEpsilon = oldValue } } }
    public var gradClipMaxNorm: Double { didSet { if !Self.commitAssignment(GradClipMaxNorm.self, value: gradClipMaxNorm, oldValue: oldValue) { gradClipMaxNorm = oldValue } } }
    public var relativeGradClipMode: Int { didSet { if !Self.commitAssignment(RelativeGradClipMode.self, value: relativeGradClipMode, oldValue: oldValue) { relativeGradClipMode = oldValue } } }
    public var relativeGradClipMultiple: Double { didSet { if !Self.commitAssignment(RelativeGradClipMultiple.self, value: relativeGradClipMultiple, oldValue: oldValue) { relativeGradClipMultiple = oldValue } } }
    public var relativeGradClipWindowSteps: Int { didSet { if !Self.commitAssignment(RelativeGradClipWindowSteps.self, value: relativeGradClipWindowSteps, oldValue: oldValue) { relativeGradClipWindowSteps = oldValue } } }
    public var relativeGradClipMinHistorySteps: Int { didSet { if !Self.commitAssignment(RelativeGradClipMinHistorySteps.self, value: relativeGradClipMinHistorySteps, oldValue: oldValue) { relativeGradClipMinHistorySteps = oldValue } } }
    public var relativeGradClipFloor: Double { didSet { if !Self.commitAssignment(RelativeGradClipFloor.self, value: relativeGradClipFloor, oldValue: oldValue) { relativeGradClipFloor = oldValue } } }
    public var weightDecay: Double { didSet { if !Self.commitAssignment(WeightDecay.self, value: weightDecay, oldValue: oldValue) { weightDecay = oldValue } } }
    public var dropoutRate: Double { didSet { if !Self.commitAssignment(DropoutRate.self, value: dropoutRate, oldValue: oldValue) { dropoutRate = oldValue } } }
    public var policyLossWeight: Double { didSet { if !Self.commitAssignment(PolicyLossWeight.self, value: policyLossWeight, oldValue: oldValue) { policyLossWeight = oldValue } } }
    public var valueLossWeight: Double { didSet { if !Self.commitAssignment(ValueLossWeight.self, value: valueLossWeight, oldValue: oldValue) { valueLossWeight = oldValue } } }
    public var learningRate: Double { didSet { if !Self.commitAssignment(LearningRate.self, value: learningRate, oldValue: oldValue) { learningRate = oldValue } } }
    public var momentumCoeff: Double { didSet { if !Self.commitAssignment(MomentumCoeff.self, value: momentumCoeff, oldValue: oldValue) { momentumCoeff = oldValue } } }
    public var sqrtBatchScalingLR: Bool { didSet { if !Self.commitAssignment(SqrtBatchScalingLR.self, value: sqrtBatchScalingLR, oldValue: oldValue) { sqrtBatchScalingLR = oldValue } } }
    /// Stored as the enum; the `didSet` unwraps it at the persistence
    /// boundary, like `policyLabelSmoothingMode`.
    public var negativeAdvantagePolicyLoss: NegativeAdvantagePolicyLoss {
        didSet {
            if !Self.commitAssignment(NegativeAdvantagePolicyLossParameter.self, value: negativeAdvantagePolicyLoss.rawValue, oldValue: oldValue.rawValue) {
                negativeAdvantagePolicyLoss = oldValue
            }
        }
    }
    /// Stored as the enum, like `negativeAdvantagePolicyLoss`.
    public var policyMoveCredit: PolicyMoveCredit {
        didSet {
            if !Self.commitAssignment(PolicyMoveCreditParameter.self, value: policyMoveCredit.rawValue, oldValue: oldValue.rawValue) {
                policyMoveCredit = oldValue
            }
        }
    }
    public var policyMoveCreditLambda: Double { didSet { if !Self.commitAssignment(PolicyMoveCreditLambda.self, value: policyMoveCreditLambda, oldValue: oldValue) { policyMoveCreditLambda = oldValue } } }
    public var engramTableLRMultiplier: Double { didSet { if !Self.commitAssignment(EngramTableLRMultiplier.self, value: engramTableLRMultiplier, oldValue: oldValue) { engramTableLRMultiplier = oldValue } } }
    public var engramTableWeightDecay: Bool { didSet { if !Self.commitAssignment(EngramTableWeightDecay.self, value: engramTableWeightDecay, oldValue: oldValue) { engramTableWeightDecay = oldValue } } }
    public var engramValueProjectionWeightDecay: Bool { didSet { if !Self.commitAssignment(EngramValueProjectionWeightDecay.self, value: engramValueProjectionWeightDecay, oldValue: oldValue) { engramValueProjectionWeightDecay = oldValue } } }
    public var engramKeyProjectionWeightDecay: Bool { didSet { if !Self.commitAssignment(EngramKeyProjectionWeightDecay.self, value: engramKeyProjectionWeightDecay, oldValue: oldValue) { engramKeyProjectionWeightDecay = oldValue } } }
    /// Stored as the enum; the `didSet` unwraps it at the persistence
    /// boundary, like `negativeAdvantagePolicyLoss`.
    public var engramTableUpdate: EngramTableUpdate {
        didSet {
            if !Self.commitAssignment(EngramTableUpdateParameter.self, value: engramTableUpdate.rawValue, oldValue: oldValue.rawValue) {
                engramTableUpdate = oldValue
            }
        }
    }
    public var engramTableMomentum: Bool { didSet { if !Self.commitAssignment(EngramTableMomentum.self, value: engramTableMomentum, oldValue: oldValue) { engramTableMomentum = oldValue } } }
    public var lrWarmupSteps: Int { didSet { if !Self.commitAssignment(LRWarmupSteps.self, value: lrWarmupSteps, oldValue: oldValue) { lrWarmupSteps = oldValue } } }
    public var drawPenalty: Double { didSet { if !Self.commitAssignment(DrawPenalty.self, value: drawPenalty, oldValue: oldValue) { drawPenalty = oldValue } } }
    public var selfPlayStartTau: Double { didSet { if !Self.commitAssignment(SelfPlayStartTau.self, value: selfPlayStartTau, oldValue: oldValue) { selfPlayStartTau = oldValue } } }
    public var selfPlayTargetTau: Double { didSet { if !Self.commitAssignment(SelfPlayTargetTau.self, value: selfPlayTargetTau, oldValue: oldValue) { selfPlayTargetTau = oldValue } } }
    public var selfPlayTauDecayPerPly: Double { didSet { if !Self.commitAssignment(SelfPlayTauDecayPerPly.self, value: selfPlayTauDecayPerPly, oldValue: oldValue) { selfPlayTauDecayPerPly = oldValue } } }
    public var selfPlayDrawKeepFraction: Double { didSet { if !Self.commitAssignment(SelfPlayDrawKeepFraction.self, value: selfPlayDrawKeepFraction, oldValue: oldValue) { selfPlayDrawKeepFraction = oldValue } } }
    public var selfPlayMaxPliesPerGame: Int { didSet { if !Self.commitAssignment(SelfPlayMaxPliesPerGame.self, value: selfPlayMaxPliesPerGame, oldValue: oldValue) { selfPlayMaxPliesPerGame = oldValue } } }
    public var recordSelfPlayGames: Bool { didSet { if !Self.commitAssignment(RecordSelfPlayGames.self, value: recordSelfPlayGames, oldValue: oldValue) { recordSelfPlayGames = oldValue } } }
    public var drawWatchPDrawThreshold: Double { didSet { if !Self.commitAssignment(DrawWatchPDrawThreshold.self, value: drawWatchPDrawThreshold, oldValue: oldValue) { drawWatchPDrawThreshold = oldValue } } }
    public var drawWatchTerminateGames: Bool { didSet { if !Self.commitAssignment(DrawWatchTerminateGames.self, value: drawWatchTerminateGames, oldValue: oldValue) { drawWatchTerminateGames = oldValue } } }
    public var drawWatchStreakLength: Int { didSet { if !Self.commitAssignment(DrawWatchStreakLength.self, value: drawWatchStreakLength, oldValue: oldValue) { drawWatchStreakLength = oldValue } } }
    public var arenaStartTau: Double { didSet { if !Self.commitAssignment(ArenaStartTau.self, value: arenaStartTau, oldValue: oldValue) { arenaStartTau = oldValue } } }
    public var arenaTargetTau: Double { didSet { if !Self.commitAssignment(ArenaTargetTau.self, value: arenaTargetTau, oldValue: oldValue) { arenaTargetTau = oldValue } } }
    public var arenaTauDecayPerPly: Double { didSet { if !Self.commitAssignment(ArenaTauDecayPerPly.self, value: arenaTauDecayPerPly, oldValue: oldValue) { arenaTauDecayPerPly = oldValue } } }
    public var replayRatioTarget: Double { didSet { if !Self.commitAssignment(ReplayRatioTarget.self, value: replayRatioTarget, oldValue: oldValue) { replayRatioTarget = oldValue } } }
    public var replayRatioAutoAdjust: Bool { didSet { if !Self.commitAssignment(ReplayRatioAutoAdjust.self, value: replayRatioAutoAdjust, oldValue: oldValue) { replayRatioAutoAdjust = oldValue } } }
    public var selfPlayConcurrency: Int { didSet { if !Self.commitAssignment(SelfPlayConcurrency.self, value: selfPlayConcurrency, oldValue: oldValue) { selfPlayConcurrency = oldValue } } }
    public var trainingStepDelayMs: Int { didSet { if !Self.commitAssignment(TrainingStepDelayMs.self, value: trainingStepDelayMs, oldValue: oldValue) { trainingStepDelayMs = oldValue } } }
    public var selfPlayDelayMs: Int { didSet { if !Self.commitAssignment(SelfPlayDelayMs.self, value: selfPlayDelayMs, oldValue: oldValue) { selfPlayDelayMs = oldValue } } }
    public var trainingBatchSize: Int { didSet { if !Self.commitAssignment(TrainingBatchSize.self, value: trainingBatchSize, oldValue: oldValue) { trainingBatchSize = oldValue } } }
    public var replayBufferCapacity: Int { didSet { if !Self.commitAssignment(ReplayBufferCapacity.self, value: replayBufferCapacity, oldValue: oldValue) { replayBufferCapacity = oldValue } } }
    public var replayBufferMinPositionsBeforeTraining: Int { didSet { if !Self.commitAssignment(ReplayBufferMinPositionsBeforeTraining.self, value: replayBufferMinPositionsBeforeTraining, oldValue: oldValue) { replayBufferMinPositionsBeforeTraining = oldValue } } }
    public var maxPliesFromAnyOneGame: Int { didSet { if !Self.commitAssignment(MaxPliesFromAnyOneGame.self, value: maxPliesFromAnyOneGame, oldValue: oldValue) { maxPliesFromAnyOneGame = oldValue } } }
    public var targetSampledGameLengthPlies: Int { didSet { if !Self.commitAssignment(TargetSampledGameLengthPlies.self, value: targetSampledGameLengthPlies, oldValue: oldValue) { targetSampledGameLengthPlies = oldValue } } }
    public var maxDrawPercentPerBatch: Int { didSet { if !Self.commitAssignment(MaxDrawPercentPerBatch.self, value: maxDrawPercentPerBatch, oldValue: oldValue) { maxDrawPercentPerBatch = oldValue } } }
    public var replayBufferStratifyByMaterial: Bool { didSet { if !Self.commitAssignment(ReplayBufferStratifyByMaterial.self, value: replayBufferStratifyByMaterial, oldValue: oldValue) { replayBufferStratifyByMaterial = oldValue } } }
    public var arenaPromoteThreshold: Double { didSet { if !Self.commitAssignment(ArenaPromoteThreshold.self, value: arenaPromoteThreshold, oldValue: oldValue) { arenaPromoteThreshold = oldValue } } }
    public var arenaGamesPerTournament: Int { didSet { if !Self.commitAssignment(ArenaGamesPerTournament.self, value: arenaGamesPerTournament, oldValue: oldValue) { arenaGamesPerTournament = oldValue } } }
    public var arenaAutoIntervalSec: Double { didSet { if !Self.commitAssignment(ArenaAutoIntervalSec.self, value: arenaAutoIntervalSec, oldValue: oldValue) { arenaAutoIntervalSec = oldValue } } }
    public var candidateProbeIntervalSec: Double { didSet { if !Self.commitAssignment(CandidateProbeIntervalSec.self, value: candidateProbeIntervalSec, oldValue: oldValue) { candidateProbeIntervalSec = oldValue } } }
    public var legalMassCollapseThreshold: Double { didSet { if !Self.commitAssignment(LegalMassCollapseThreshold.self, value: legalMassCollapseThreshold, oldValue: oldValue) { legalMassCollapseThreshold = oldValue } } }
    public var legalMassCollapseGraceSeconds: Double { didSet { if !Self.commitAssignment(LegalMassCollapseGraceSeconds.self, value: legalMassCollapseGraceSeconds, oldValue: oldValue) { legalMassCollapseGraceSeconds = oldValue } } }
    public var legalMassCollapseNoImprovementProbes: Int { didSet { if !Self.commitAssignment(LegalMassCollapseNoImprovementProbes.self, value: legalMassCollapseNoImprovementProbes, oldValue: oldValue) { legalMassCollapseNoImprovementProbes = oldValue } } }
    public var arenaConcurrency: Int { didSet { if !Self.commitAssignment(ArenaConcurrency.self, value: arenaConcurrency, oldValue: oldValue) { arenaConcurrency = oldValue } } }
    /// Stored as the enum rather than its raw value so no use site ever sees
    /// the persisted integer; the `didSet` unwraps it at the persistence
    /// boundary, which is the only place the raw form is meaningful.
    public var arenaPromotionCriterion: ArenaPromotionCriterion {
        didSet {
            if !Self.commitAssignment(ArenaPromotionCriterionParameter.self, value: arenaPromotionCriterion.rawValue, oldValue: oldValue.rawValue) {
                arenaPromotionCriterion = oldValue
            }
        }
    }
    public var arenaSPRTElo0: Double { didSet { if !Self.commitAssignment(ArenaSPRTElo0.self, value: arenaSPRTElo0, oldValue: oldValue) { arenaSPRTElo0 = oldValue } } }
    public var arenaSPRTElo1: Double { didSet { if !Self.commitAssignment(ArenaSPRTElo1.self, value: arenaSPRTElo1, oldValue: oldValue) { arenaSPRTElo1 = oldValue } } }
    public var arenaSPRTAlpha: Double { didSet { if !Self.commitAssignment(ArenaSPRTAlpha.self, value: arenaSPRTAlpha, oldValue: oldValue) { arenaSPRTAlpha = oldValue } } }
    public var arenaSPRTBeta: Double { didSet { if !Self.commitAssignment(ArenaSPRTBeta.self, value: arenaSPRTBeta, oldValue: oldValue) { arenaSPRTBeta = oldValue } } }
    public var arenaSPRTMinGames: Int { didSet { if !Self.commitAssignment(ArenaSPRTMinGames.self, value: arenaSPRTMinGames, oldValue: oldValue) { arenaSPRTMinGames = oldValue } } }
    public var arenaSPRTMaxGames: Int { didSet { if !Self.commitAssignment(ArenaSPRTMaxGames.self, value: arenaSPRTMaxGames, oldValue: oldValue) { arenaSPRTMaxGames = oldValue } } }
    public var batchStatsInterval: Int { didSet { if !Self.commitAssignment(BatchStatsInterval.self, value: batchStatsInterval, oldValue: oldValue) { batchStatsInterval = oldValue } } }
    public var klProbeInterval: Int { didSet { if !Self.commitAssignment(KLProbeInterval.self, value: klProbeInterval, oldValue: oldValue) { klProbeInterval = oldValue } } }
    public var stepLineIntervalSec: Double { didSet { if !Self.commitAssignment(StepLineIntervalSec.self, value: stepLineIntervalSec, oldValue: oldValue) { stepLineIntervalSec = oldValue } } }
    public var lrCycleEnabled: Bool { didSet { if !Self.commitAssignment(LRCycleEnabled.self, value: lrCycleEnabled, oldValue: oldValue) { lrCycleEnabled = oldValue } } }
    public var lrCyclePeriodSteps: Int { didSet { if !Self.commitAssignment(LRCyclePeriodSteps.self, value: lrCyclePeriodSteps, oldValue: oldValue) { lrCyclePeriodSteps = oldValue } } }
    public var lrCycleCount: Int { didSet { if !Self.commitAssignment(LRCycleCount.self, value: lrCycleCount, oldValue: oldValue) { lrCycleCount = oldValue } } }
    public var lrCycleKeyframes: LRKeyframeSchedule { didSet { if !Self.commitAssignment(LRCycleKeyframes.self, value: lrCycleKeyframes, oldValue: oldValue) { lrCycleKeyframes = oldValue } } }
    public var lrCycleInvert: Bool { didSet { if !Self.commitAssignment(LRCycleInvert.self, value: lrCycleInvert, oldValue: oldValue) { lrCycleInvert = oldValue } } }
    public var momentumCycleEnabled: Bool { didSet { if !Self.commitAssignment(MomentumCycleEnabled.self, value: momentumCycleEnabled, oldValue: oldValue) { momentumCycleEnabled = oldValue } } }
    public var momentumCyclePeriodSteps: Int { didSet { if !Self.commitAssignment(MomentumCyclePeriodSteps.self, value: momentumCyclePeriodSteps, oldValue: oldValue) { momentumCyclePeriodSteps = oldValue } } }
    public var momentumCycleCount: Int { didSet { if !Self.commitAssignment(MomentumCycleCount.self, value: momentumCycleCount, oldValue: oldValue) { momentumCycleCount = oldValue } } }
    public var momentumCycleMin: Double { didSet { if !Self.commitAssignment(MomentumCycleMin.self, value: momentumCycleMin, oldValue: oldValue) { momentumCycleMin = oldValue } } }
    public var momentumCycleMax: Double { didSet { if !Self.commitAssignment(MomentumCycleMax.self, value: momentumCycleMax, oldValue: oldValue) { momentumCycleMax = oldValue } } }
    public var momentumCycleInvert: Bool { didSet { if !Self.commitAssignment(MomentumCycleInvert.self, value: momentumCycleInvert, oldValue: oldValue) { momentumCycleInvert = oldValue } } }
    public var momentumFollowsLRCycle: Bool { didSet { if !Self.commitAssignment(MomentumFollowsLRCycle.self, value: momentumFollowsLRCycle, oldValue: oldValue) { momentumFollowsLRCycle = oldValue } } }
    public var periodicAutosaveIntervalSec: Double { didSet { if !Self.commitAssignment(PeriodicAutosaveIntervalSec.self, value: periodicAutosaveIntervalSec, oldValue: oldValue) { periodicAutosaveIntervalSec = oldValue } } }
    public var maxPeriodicAutosavesKept: Int { didSet { if !Self.commitAssignment(MaxPeriodicAutosavesKept.self, value: maxPeriodicAutosavesKept, oldValue: oldValue) { maxPeriodicAutosavesKept = oldValue } } }
    public var automaticSavePruningEnabled: Bool { didSet { if !Self.commitAssignment(AutomaticSavePruningEnabled.self, value: automaticSavePruningEnabled, oldValue: oldValue) { automaticSavePruningEnabled = oldValue } } }
    public var sessionSaveIncludeReplayBuffer: Bool { didSet { if !Self.commitAssignment(SessionSaveIncludeReplayBuffer.self, value: sessionSaveIncludeReplayBuffer, oldValue: oldValue) { sessionSaveIncludeReplayBuffer = oldValue } } }
    public var trainingHealthAlarmsEnabled: Bool { didSet { if !Self.commitAssignment(TrainingHealthAlarmsEnabled.self, value: trainingHealthAlarmsEnabled, oldValue: oldValue) { trainingHealthAlarmsEnabled = oldValue } } }
    public var trainingHealthCheckIntervalSteps: Int { didSet { if !Self.commitAssignment(TrainingHealthCheckIntervalSteps.self, value: trainingHealthCheckIntervalSteps, oldValue: oldValue) { trainingHealthCheckIntervalSteps = oldValue } } }
    public var trainingHealthLearningGraceSteps: Int { didSet { if !Self.commitAssignment(TrainingHealthLearningGraceSteps.self, value: trainingHealthLearningGraceSteps, oldValue: oldValue) { trainingHealthLearningGraceSteps = oldValue } } }
    // One action per training-health rule, stored as the enum; the raw
    // value appears only at the persistence boundary.
    public var trainingHealthActionNonFinite: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionNonFinite.self, value: trainingHealthActionNonFinite.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionNonFinite = oldValue } } }
    public var trainingHealthActionDeadChannels: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionDeadChannels.self, value: trainingHealthActionDeadChannels.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionDeadChannels = oldValue } } }
    public var trainingHealthActionValueFC1ZeroVelocity: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionValueFC1ZeroVelocity.self, value: trainingHealthActionValueFC1ZeroVelocity.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionValueFC1ZeroVelocity = oldValue } } }
    public var trainingHealthActionIllegalMass: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionIllegalMass.self, value: trainingHealthActionIllegalMass.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionIllegalMass = oldValue } } }
    public var trainingHealthActionGradientCollapse: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionGradientCollapse.self, value: trainingHealthActionGradientCollapse.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionGradientCollapse = oldValue } } }
    public var trainingHealthActionLossSpike: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionLossSpike.self, value: trainingHealthActionLossSpike.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionLossSpike = oldValue } } }
    public var trainingHealthActionPolicyOffsetDrift: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionPolicyOffsetDrift.self, value: trainingHealthActionPolicyOffsetDrift.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionPolicyOffsetDrift = oldValue } } }
    public var trainingHealthActionBatchNormRunningVarianceRunaway: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionBatchNormRunningVarianceRunaway.self, value: trainingHealthActionBatchNormRunningVarianceRunaway.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionBatchNormRunningVarianceRunaway = oldValue } } }
    public var trainingHealthActionGradientSpike: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionGradientSpike.self, value: trainingHealthActionGradientSpike.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionGradientSpike = oldValue } } }
    public var trainingHealthActionDivergence: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionDivergence.self, value: trainingHealthActionDivergence.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionDivergence = oldValue } } }
    public var trainingHealthActionValueSaturation: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionValueSaturation.self, value: trainingHealthActionValueSaturation.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionValueSaturation = oldValue } } }
    public var trainingHealthActionValueDrawSaturation: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionValueDrawSaturation.self, value: trainingHealthActionValueDrawSaturation.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionValueDrawSaturation = oldValue } } }
    public var trainingHealthActionLegalMassStall: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionLegalMassStall.self, value: trainingHealthActionLegalMassStall.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionLegalMassStall = oldValue } } }
    public var trainingHealthActionBatchNormRunningVarianceJump: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionBatchNormRunningVarianceJump.self, value: trainingHealthActionBatchNormRunningVarianceJump.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionBatchNormRunningVarianceJump = oldValue } } }
    public var trainingHealthActionEngramMemoryIgnored: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionEngramMemoryIgnored.self, value: trainingHealthActionEngramMemoryIgnored.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionEngramMemoryIgnored = oldValue } } }
    public var trainingHealthActionEngramMemoryDominant: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionEngramMemoryDominant.self, value: trainingHealthActionEngramMemoryDominant.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionEngramMemoryDominant = oldValue } } }
    public var trainingHealthActionEngramTableRunaway: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionEngramTableRunaway.self, value: trainingHealthActionEngramTableRunaway.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionEngramTableRunaway = oldValue } } }
    public var trainingHealthActionEngramGradientDominance: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionEngramGradientDominance.self, value: trainingHealthActionEngramGradientDominance.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionEngramGradientDominance = oldValue } } }
    public var trainingHealthActionEngramIndexAnomaly: TrainingHealthAction { didSet { if !Self.commitAssignment(TrainingHealthActionEngramIndexAnomaly.self, value: trainingHealthActionEngramIndexAnomaly.rawValue, oldValue: oldValue.rawValue) { trainingHealthActionEngramIndexAnomaly = oldValue } } }
    /// Stored as the enum; the raw value appears only at the persistence
    /// boundary (see `RandomSeedMode`).
    public var randomSeedMode: RandomSeedMode {
        didSet {
            if !Self.commitAssignment(RandomSeedModeParameter.self, value: randomSeedMode.rawValue, oldValue: oldValue.rawValue) {
                randomSeedMode = oldValue
            }
        }
    }
    public var randomSeed: UInt64 { didSet { if !Self.commitAssignment(RandomSeed.self, value: randomSeed, oldValue: oldValue) { randomSeed = oldValue } } }

    /// Stored preferences found unusable at launch (wrong type or outside the
    /// declared range). The app starts on each one's declared default (a
    /// `--parameters` file or a resumed session may then set its own); the
    /// settings list shows them until the user resets each one
    /// (`resetInvalidStoredSetting(id:)`), which repairs only the stored
    /// entry and leaves the value in effect alone.
    public private(set) var invalidStoredSettings: [InvalidStoredSetting]

    private init() {
        // Read each value from UserDefaults (or definition default if absent / invalid).
        // didSet does not fire on initial assignment in init — which is what we want.
        self.entropyBonus = Self.read(EntropyBonus.self)
        self.illegalMassWeight = Self.read(IllegalMassWeight.self)
        self.policyLabelSmoothingEpsilon = Self.read(PolicyLabelSmoothingEpsilon.self)
        self.policyLabelSmoothingMode = PolicyLabelSmoothingMode(
            persistedRawValue: Self.read(PolicyLabelSmoothingModeParameter.self)
        )
        self.policyLabelSmoothingPerMove = Self.read(PolicyLabelSmoothingPerMove.self)
        self.policyLabelSmoothingPerMoveCap = Self.read(PolicyLabelSmoothingPerMoveCap.self)
        self.valueLabelSmoothingEpsilon = Self.read(ValueLabelSmoothingEpsilon.self)
        self.gradClipMaxNorm = Self.read(GradClipMaxNorm.self)
        self.relativeGradClipMode = Self.read(RelativeGradClipMode.self)
        self.relativeGradClipMultiple = Self.read(RelativeGradClipMultiple.self)
        self.relativeGradClipWindowSteps = Self.read(RelativeGradClipWindowSteps.self)
        self.relativeGradClipMinHistorySteps = Self.read(RelativeGradClipMinHistorySteps.self)
        self.relativeGradClipFloor = Self.read(RelativeGradClipFloor.self)
        self.weightDecay = Self.read(WeightDecay.self)
        self.dropoutRate = Self.read(DropoutRate.self)
        self.policyLossWeight = Self.read(PolicyLossWeight.self)
        self.valueLossWeight = Self.read(ValueLossWeight.self)
        self.learningRate = Self.read(LearningRate.self)
        self.momentumCoeff = Self.read(MomentumCoeff.self)
        self.sqrtBatchScalingLR = Self.read(SqrtBatchScalingLR.self)
        self.negativeAdvantagePolicyLoss = NegativeAdvantagePolicyLoss(
            persistedRawValue: Self.read(NegativeAdvantagePolicyLossParameter.self)
        )
        self.policyMoveCredit = PolicyMoveCredit(persistedRawValue: Self.read(PolicyMoveCreditParameter.self))
        self.policyMoveCreditLambda = Self.read(PolicyMoveCreditLambda.self)
        self.engramTableLRMultiplier = Self.read(EngramTableLRMultiplier.self)
        self.engramTableWeightDecay = Self.read(EngramTableWeightDecay.self)
        self.engramValueProjectionWeightDecay = Self.read(EngramValueProjectionWeightDecay.self)
        self.engramKeyProjectionWeightDecay = Self.read(EngramKeyProjectionWeightDecay.self)
        self.engramTableUpdate = EngramTableUpdate(persistedRawValue: Self.read(EngramTableUpdateParameter.self))
        self.engramTableMomentum = Self.read(EngramTableMomentum.self)
        self.lrWarmupSteps = Self.read(LRWarmupSteps.self)
        self.drawPenalty = Self.read(DrawPenalty.self)
        self.selfPlayStartTau = Self.read(SelfPlayStartTau.self)
        self.selfPlayTargetTau = Self.read(SelfPlayTargetTau.self)
        self.selfPlayTauDecayPerPly = Self.read(SelfPlayTauDecayPerPly.self)
        self.selfPlayDrawKeepFraction = Self.read(SelfPlayDrawKeepFraction.self)
        self.selfPlayMaxPliesPerGame = Self.read(SelfPlayMaxPliesPerGame.self)
        self.recordSelfPlayGames = Self.read(RecordSelfPlayGames.self)
        self.drawWatchPDrawThreshold = Self.read(DrawWatchPDrawThreshold.self)
        self.drawWatchTerminateGames = Self.read(DrawWatchTerminateGames.self)
        self.drawWatchStreakLength = Self.read(DrawWatchStreakLength.self)
        self.arenaStartTau = Self.read(ArenaStartTau.self)
        self.arenaTargetTau = Self.read(ArenaTargetTau.self)
        self.arenaTauDecayPerPly = Self.read(ArenaTauDecayPerPly.self)
        self.replayRatioTarget = Self.read(ReplayRatioTarget.self)
        self.replayRatioAutoAdjust = Self.read(ReplayRatioAutoAdjust.self)
        self.selfPlayConcurrency = Self.read(SelfPlayConcurrency.self)
        self.trainingStepDelayMs = Self.read(TrainingStepDelayMs.self)
        self.selfPlayDelayMs = Self.read(SelfPlayDelayMs.self)
        self.trainingBatchSize = Self.read(TrainingBatchSize.self)
        self.replayBufferCapacity = Self.read(ReplayBufferCapacity.self)
        self.replayBufferMinPositionsBeforeTraining = Self.read(ReplayBufferMinPositionsBeforeTraining.self)
        self.maxPliesFromAnyOneGame = Self.read(MaxPliesFromAnyOneGame.self)
        self.targetSampledGameLengthPlies = Self.read(TargetSampledGameLengthPlies.self)
        self.maxDrawPercentPerBatch = Self.read(MaxDrawPercentPerBatch.self)
        self.replayBufferStratifyByMaterial = Self.read(ReplayBufferStratifyByMaterial.self)
        self.arenaPromoteThreshold = Self.read(ArenaPromoteThreshold.self)
        self.arenaGamesPerTournament = Self.read(ArenaGamesPerTournament.self)
        self.arenaAutoIntervalSec = Self.read(ArenaAutoIntervalSec.self)
        self.candidateProbeIntervalSec = Self.read(CandidateProbeIntervalSec.self)
        self.legalMassCollapseThreshold = Self.read(LegalMassCollapseThreshold.self)
        self.legalMassCollapseGraceSeconds = Self.read(LegalMassCollapseGraceSeconds.self)
        self.legalMassCollapseNoImprovementProbes = Self.read(LegalMassCollapseNoImprovementProbes.self)
        self.arenaConcurrency = Self.read(ArenaConcurrency.self)
        self.arenaPromotionCriterion = ArenaPromotionCriterion(
            persistedRawValue: Self.read(ArenaPromotionCriterionParameter.self)
        )
        self.arenaSPRTElo0 = Self.read(ArenaSPRTElo0.self)
        self.arenaSPRTElo1 = Self.read(ArenaSPRTElo1.self)
        self.arenaSPRTAlpha = Self.read(ArenaSPRTAlpha.self)
        self.arenaSPRTBeta = Self.read(ArenaSPRTBeta.self)
        self.arenaSPRTMinGames = Self.read(ArenaSPRTMinGames.self)
        self.arenaSPRTMaxGames = Self.read(ArenaSPRTMaxGames.self)
        self.batchStatsInterval = Self.read(BatchStatsInterval.self)
        self.klProbeInterval = Self.read(KLProbeInterval.self)
        self.stepLineIntervalSec = Self.read(StepLineIntervalSec.self)
        self.lrCycleEnabled = Self.read(LRCycleEnabled.self)
        self.lrCyclePeriodSteps = Self.read(LRCyclePeriodSteps.self)
        self.lrCycleCount = Self.read(LRCycleCount.self)
        self.lrCycleKeyframes = Self.read(LRCycleKeyframes.self)
        self.lrCycleInvert = Self.read(LRCycleInvert.self)
        self.momentumCycleEnabled = Self.read(MomentumCycleEnabled.self)
        self.momentumCyclePeriodSteps = Self.read(MomentumCyclePeriodSteps.self)
        self.momentumCycleCount = Self.read(MomentumCycleCount.self)
        self.momentumCycleMin = Self.read(MomentumCycleMin.self)
        self.momentumCycleMax = Self.read(MomentumCycleMax.self)
        self.momentumCycleInvert = Self.read(MomentumCycleInvert.self)
        self.momentumFollowsLRCycle = Self.read(MomentumFollowsLRCycle.self)
        self.periodicAutosaveIntervalSec = Self.read(PeriodicAutosaveIntervalSec.self)
        self.maxPeriodicAutosavesKept = Self.read(MaxPeriodicAutosavesKept.self)
        self.automaticSavePruningEnabled = Self.read(AutomaticSavePruningEnabled.self)
        self.sessionSaveIncludeReplayBuffer = Self.read(SessionSaveIncludeReplayBuffer.self)
        self.trainingHealthAlarmsEnabled = Self.read(TrainingHealthAlarmsEnabled.self)
        self.trainingHealthCheckIntervalSteps = Self.read(TrainingHealthCheckIntervalSteps.self)
        self.trainingHealthLearningGraceSteps = Self.read(TrainingHealthLearningGraceSteps.self)
        self.trainingHealthActionNonFinite = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionNonFinite.self))
        self.trainingHealthActionDeadChannels = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionDeadChannels.self))
        self.trainingHealthActionValueFC1ZeroVelocity = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionValueFC1ZeroVelocity.self))
        self.trainingHealthActionIllegalMass = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionIllegalMass.self))
        self.trainingHealthActionGradientCollapse = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionGradientCollapse.self))
        self.trainingHealthActionLossSpike = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionLossSpike.self))
        self.trainingHealthActionPolicyOffsetDrift = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionPolicyOffsetDrift.self))
        self.trainingHealthActionBatchNormRunningVarianceRunaway = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionBatchNormRunningVarianceRunaway.self))
        self.trainingHealthActionGradientSpike = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionGradientSpike.self))
        self.trainingHealthActionDivergence = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionDivergence.self))
        self.trainingHealthActionValueSaturation = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionValueSaturation.self))
        self.trainingHealthActionValueDrawSaturation = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionValueDrawSaturation.self))
        self.trainingHealthActionLegalMassStall = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionLegalMassStall.self))
        self.trainingHealthActionBatchNormRunningVarianceJump = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionBatchNormRunningVarianceJump.self))
        self.trainingHealthActionEngramMemoryIgnored = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionEngramMemoryIgnored.self))
        self.trainingHealthActionEngramMemoryDominant = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionEngramMemoryDominant.self))
        self.trainingHealthActionEngramTableRunaway = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionEngramTableRunaway.self))
        self.trainingHealthActionEngramGradientDominance = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionEngramGradientDominance.self))
        self.trainingHealthActionEngramIndexAnomaly = TrainingHealthAction(persistedRawValue: Self.read(TrainingHealthActionEngramIndexAnomaly.self))
        self.randomSeedMode = RandomSeedMode(persistedRawValue: Self.read(RandomSeedModeParameter.self))
        self.randomSeed = Self.read(RandomSeed.self)
        self.invalidStoredSettings = Self.invalidStoredValuesFound.value.values.sorted { $0.id < $1.id }
    }

    // MARK: Snapshot

    public func snapshot() -> TrainingParametersSnapshot {
        TrainingParametersSnapshot(values: collectValues())
    }

    private func collectValues() -> [String: ParameterValue] {
        var v: [String: ParameterValue] = [:]
        v[EntropyBonus.id] = EntropyBonus.encode(entropyBonus)
        v[IllegalMassWeight.id] = IllegalMassWeight.encode(illegalMassWeight)
        v[PolicyLabelSmoothingEpsilon.id] = PolicyLabelSmoothingEpsilon.encode(policyLabelSmoothingEpsilon)
        v[PolicyLabelSmoothingModeParameter.id] = PolicyLabelSmoothingModeParameter.encode(policyLabelSmoothingMode.rawValue)
        v[PolicyLabelSmoothingPerMove.id] = PolicyLabelSmoothingPerMove.encode(policyLabelSmoothingPerMove)
        v[PolicyLabelSmoothingPerMoveCap.id] = PolicyLabelSmoothingPerMoveCap.encode(policyLabelSmoothingPerMoveCap)
        v[ValueLabelSmoothingEpsilon.id] = ValueLabelSmoothingEpsilon.encode(valueLabelSmoothingEpsilon)
        v[GradClipMaxNorm.id] = GradClipMaxNorm.encode(gradClipMaxNorm)
        v[RelativeGradClipMode.id] = RelativeGradClipMode.encode(relativeGradClipMode)
        v[RelativeGradClipMultiple.id] = RelativeGradClipMultiple.encode(relativeGradClipMultiple)
        v[RelativeGradClipWindowSteps.id] = RelativeGradClipWindowSteps.encode(relativeGradClipWindowSteps)
        v[RelativeGradClipMinHistorySteps.id] = RelativeGradClipMinHistorySteps.encode(relativeGradClipMinHistorySteps)
        v[RelativeGradClipFloor.id] = RelativeGradClipFloor.encode(relativeGradClipFloor)
        v[WeightDecay.id] = WeightDecay.encode(weightDecay)
        v[DropoutRate.id] = DropoutRate.encode(dropoutRate)
        v[PolicyLossWeight.id] = PolicyLossWeight.encode(policyLossWeight)
        v[ValueLossWeight.id] = ValueLossWeight.encode(valueLossWeight)
        v[LearningRate.id] = LearningRate.encode(learningRate)
        v[MomentumCoeff.id] = MomentumCoeff.encode(momentumCoeff)
        v[SqrtBatchScalingLR.id] = SqrtBatchScalingLR.encode(sqrtBatchScalingLR)
        v[NegativeAdvantagePolicyLossParameter.id] = NegativeAdvantagePolicyLossParameter.encode(negativeAdvantagePolicyLoss.rawValue)
        v[PolicyMoveCreditParameter.id] = PolicyMoveCreditParameter.encode(policyMoveCredit.rawValue)
        v[PolicyMoveCreditLambda.id] = PolicyMoveCreditLambda.encode(policyMoveCreditLambda)
        v[EngramTableLRMultiplier.id] = EngramTableLRMultiplier.encode(engramTableLRMultiplier)
        v[EngramTableWeightDecay.id] = EngramTableWeightDecay.encode(engramTableWeightDecay)
        v[EngramValueProjectionWeightDecay.id] = EngramValueProjectionWeightDecay.encode(engramValueProjectionWeightDecay)
        v[EngramKeyProjectionWeightDecay.id] = EngramKeyProjectionWeightDecay.encode(engramKeyProjectionWeightDecay)
        v[EngramTableUpdateParameter.id] = EngramTableUpdateParameter.encode(engramTableUpdate.rawValue)
        v[EngramTableMomentum.id] = EngramTableMomentum.encode(engramTableMomentum)
        v[LRWarmupSteps.id] = LRWarmupSteps.encode(lrWarmupSteps)
        v[DrawPenalty.id] = DrawPenalty.encode(drawPenalty)
        v[SelfPlayStartTau.id] = SelfPlayStartTau.encode(selfPlayStartTau)
        v[SelfPlayTargetTau.id] = SelfPlayTargetTau.encode(selfPlayTargetTau)
        v[SelfPlayTauDecayPerPly.id] = SelfPlayTauDecayPerPly.encode(selfPlayTauDecayPerPly)
        v[SelfPlayDrawKeepFraction.id] = SelfPlayDrawKeepFraction.encode(selfPlayDrawKeepFraction)
        v[SelfPlayMaxPliesPerGame.id] = SelfPlayMaxPliesPerGame.encode(selfPlayMaxPliesPerGame)
        v[RecordSelfPlayGames.id] = RecordSelfPlayGames.encode(recordSelfPlayGames)
        v[DrawWatchPDrawThreshold.id] = DrawWatchPDrawThreshold.encode(drawWatchPDrawThreshold)
        v[DrawWatchTerminateGames.id] = DrawWatchTerminateGames.encode(drawWatchTerminateGames)
        v[DrawWatchStreakLength.id] = DrawWatchStreakLength.encode(drawWatchStreakLength)
        v[ArenaStartTau.id] = ArenaStartTau.encode(arenaStartTau)
        v[ArenaTargetTau.id] = ArenaTargetTau.encode(arenaTargetTau)
        v[ArenaTauDecayPerPly.id] = ArenaTauDecayPerPly.encode(arenaTauDecayPerPly)
        v[ReplayRatioTarget.id] = ReplayRatioTarget.encode(replayRatioTarget)
        v[ReplayRatioAutoAdjust.id] = ReplayRatioAutoAdjust.encode(replayRatioAutoAdjust)
        v[SelfPlayConcurrency.id] = SelfPlayConcurrency.encode(selfPlayConcurrency)
        v[TrainingStepDelayMs.id] = TrainingStepDelayMs.encode(trainingStepDelayMs)
        v[SelfPlayDelayMs.id] = SelfPlayDelayMs.encode(selfPlayDelayMs)
        v[TrainingBatchSize.id] = TrainingBatchSize.encode(trainingBatchSize)
        v[ReplayBufferCapacity.id] = ReplayBufferCapacity.encode(replayBufferCapacity)
        v[ReplayBufferMinPositionsBeforeTraining.id] = ReplayBufferMinPositionsBeforeTraining.encode(replayBufferMinPositionsBeforeTraining)
        v[MaxPliesFromAnyOneGame.id] = MaxPliesFromAnyOneGame.encode(maxPliesFromAnyOneGame)
        v[TargetSampledGameLengthPlies.id] = TargetSampledGameLengthPlies.encode(targetSampledGameLengthPlies)
        v[MaxDrawPercentPerBatch.id] = MaxDrawPercentPerBatch.encode(maxDrawPercentPerBatch)
        v[ReplayBufferStratifyByMaterial.id] = ReplayBufferStratifyByMaterial.encode(replayBufferStratifyByMaterial)
        v[ArenaPromoteThreshold.id] = ArenaPromoteThreshold.encode(arenaPromoteThreshold)
        v[ArenaGamesPerTournament.id] = ArenaGamesPerTournament.encode(arenaGamesPerTournament)
        v[ArenaAutoIntervalSec.id] = ArenaAutoIntervalSec.encode(arenaAutoIntervalSec)
        v[CandidateProbeIntervalSec.id] = CandidateProbeIntervalSec.encode(candidateProbeIntervalSec)
        v[LegalMassCollapseThreshold.id] = LegalMassCollapseThreshold.encode(legalMassCollapseThreshold)
        v[LegalMassCollapseGraceSeconds.id] = LegalMassCollapseGraceSeconds.encode(legalMassCollapseGraceSeconds)
        v[LegalMassCollapseNoImprovementProbes.id] = LegalMassCollapseNoImprovementProbes.encode(legalMassCollapseNoImprovementProbes)
        v[ArenaConcurrency.id] = ArenaConcurrency.encode(arenaConcurrency)
        v[ArenaPromotionCriterionParameter.id] = ArenaPromotionCriterionParameter.encode(arenaPromotionCriterion.rawValue)
        v[ArenaSPRTElo0.id] = ArenaSPRTElo0.encode(arenaSPRTElo0)
        v[ArenaSPRTElo1.id] = ArenaSPRTElo1.encode(arenaSPRTElo1)
        v[ArenaSPRTAlpha.id] = ArenaSPRTAlpha.encode(arenaSPRTAlpha)
        v[ArenaSPRTBeta.id] = ArenaSPRTBeta.encode(arenaSPRTBeta)
        v[ArenaSPRTMinGames.id] = ArenaSPRTMinGames.encode(arenaSPRTMinGames)
        v[ArenaSPRTMaxGames.id] = ArenaSPRTMaxGames.encode(arenaSPRTMaxGames)
        v[BatchStatsInterval.id] = BatchStatsInterval.encode(batchStatsInterval)
        v[KLProbeInterval.id] = KLProbeInterval.encode(klProbeInterval)
        v[StepLineIntervalSec.id] = StepLineIntervalSec.encode(stepLineIntervalSec)
        v[LRCycleEnabled.id] = LRCycleEnabled.encode(lrCycleEnabled)
        v[LRCyclePeriodSteps.id] = LRCyclePeriodSteps.encode(lrCyclePeriodSteps)
        v[LRCycleCount.id] = LRCycleCount.encode(lrCycleCount)
        v[LRCycleKeyframes.id] = LRCycleKeyframes.encode(lrCycleKeyframes)
        v[LRCycleInvert.id] = LRCycleInvert.encode(lrCycleInvert)
        v[MomentumCycleEnabled.id] = MomentumCycleEnabled.encode(momentumCycleEnabled)
        v[MomentumCyclePeriodSteps.id] = MomentumCyclePeriodSteps.encode(momentumCyclePeriodSteps)
        v[MomentumCycleCount.id] = MomentumCycleCount.encode(momentumCycleCount)
        v[MomentumCycleMin.id] = MomentumCycleMin.encode(momentumCycleMin)
        v[MomentumCycleMax.id] = MomentumCycleMax.encode(momentumCycleMax)
        v[MomentumCycleInvert.id] = MomentumCycleInvert.encode(momentumCycleInvert)
        v[MomentumFollowsLRCycle.id] = MomentumFollowsLRCycle.encode(momentumFollowsLRCycle)
        v[PeriodicAutosaveIntervalSec.id] = PeriodicAutosaveIntervalSec.encode(periodicAutosaveIntervalSec)
        v[MaxPeriodicAutosavesKept.id] = MaxPeriodicAutosavesKept.encode(maxPeriodicAutosavesKept)
        v[AutomaticSavePruningEnabled.id] = AutomaticSavePruningEnabled.encode(automaticSavePruningEnabled)
        v[SessionSaveIncludeReplayBuffer.id] = SessionSaveIncludeReplayBuffer.encode(sessionSaveIncludeReplayBuffer)
        v[TrainingHealthAlarmsEnabled.id] = TrainingHealthAlarmsEnabled.encode(trainingHealthAlarmsEnabled)
        v[TrainingHealthCheckIntervalSteps.id] = TrainingHealthCheckIntervalSteps.encode(trainingHealthCheckIntervalSteps)
        v[TrainingHealthLearningGraceSteps.id] = TrainingHealthLearningGraceSteps.encode(trainingHealthLearningGraceSteps)
        v[TrainingHealthActionNonFinite.id] = TrainingHealthActionNonFinite.encode(trainingHealthActionNonFinite.rawValue)
        v[TrainingHealthActionDeadChannels.id] = TrainingHealthActionDeadChannels.encode(trainingHealthActionDeadChannels.rawValue)
        v[TrainingHealthActionValueFC1ZeroVelocity.id] = TrainingHealthActionValueFC1ZeroVelocity.encode(trainingHealthActionValueFC1ZeroVelocity.rawValue)
        v[TrainingHealthActionIllegalMass.id] = TrainingHealthActionIllegalMass.encode(trainingHealthActionIllegalMass.rawValue)
        v[TrainingHealthActionGradientCollapse.id] = TrainingHealthActionGradientCollapse.encode(trainingHealthActionGradientCollapse.rawValue)
        v[TrainingHealthActionLossSpike.id] = TrainingHealthActionLossSpike.encode(trainingHealthActionLossSpike.rawValue)
        v[TrainingHealthActionPolicyOffsetDrift.id] = TrainingHealthActionPolicyOffsetDrift.encode(trainingHealthActionPolicyOffsetDrift.rawValue)
        v[TrainingHealthActionBatchNormRunningVarianceRunaway.id] = TrainingHealthActionBatchNormRunningVarianceRunaway.encode(trainingHealthActionBatchNormRunningVarianceRunaway.rawValue)
        v[TrainingHealthActionGradientSpike.id] = TrainingHealthActionGradientSpike.encode(trainingHealthActionGradientSpike.rawValue)
        v[TrainingHealthActionDivergence.id] = TrainingHealthActionDivergence.encode(trainingHealthActionDivergence.rawValue)
        v[TrainingHealthActionValueSaturation.id] = TrainingHealthActionValueSaturation.encode(trainingHealthActionValueSaturation.rawValue)
        v[TrainingHealthActionValueDrawSaturation.id] = TrainingHealthActionValueDrawSaturation.encode(trainingHealthActionValueDrawSaturation.rawValue)
        v[TrainingHealthActionLegalMassStall.id] = TrainingHealthActionLegalMassStall.encode(trainingHealthActionLegalMassStall.rawValue)
        v[TrainingHealthActionBatchNormRunningVarianceJump.id] = TrainingHealthActionBatchNormRunningVarianceJump.encode(trainingHealthActionBatchNormRunningVarianceJump.rawValue)
        v[TrainingHealthActionEngramMemoryIgnored.id] = TrainingHealthActionEngramMemoryIgnored.encode(trainingHealthActionEngramMemoryIgnored.rawValue)
        v[TrainingHealthActionEngramMemoryDominant.id] = TrainingHealthActionEngramMemoryDominant.encode(trainingHealthActionEngramMemoryDominant.rawValue)
        v[TrainingHealthActionEngramTableRunaway.id] = TrainingHealthActionEngramTableRunaway.encode(trainingHealthActionEngramTableRunaway.rawValue)
        v[TrainingHealthActionEngramGradientDominance.id] = TrainingHealthActionEngramGradientDominance.encode(trainingHealthActionEngramGradientDominance.rawValue)
        v[TrainingHealthActionEngramIndexAnomaly.id] = TrainingHealthActionEngramIndexAnomaly.encode(trainingHealthActionEngramIndexAnomaly.rawValue)
        v[RandomSeedModeParameter.id] = RandomSeedModeParameter.encode(randomSeedMode.rawValue)
        v[RandomSeed.id] = RandomSeed.encode(randomSeed)
        return v
    }

    // MARK: Apply (from JSON load, from CLI)

    /// Applies a value map (e.g. from a parsed parameters.json) to the singleton.
    /// Each value goes through the typed setter so validation runs and SwiftUI sees the mutation.
    /// Unknown ids: throw `unknownParameter`. Out-of-range / wrong-type: throw the corresponding error.
    ///
    /// All-or-nothing: the whole map is validated before anything is
    /// assigned, so a rejected file leaves the singleton exactly as it was
    /// instead of half-applied in dictionary order.
    public func apply(_ values: [String: ParameterValue]) throws {
        try Self.validate(values)
        try checkRelativeGradientCapPair(afterApplying: values)
        try checkEngramTableOptimizerPair(afterApplying: values)
        for (id, raw) in values {
            try applyOne(id: id, raw: raw)
        }
    }

    /// Validate a value map against the declared parameters without applying
    /// it. Ids are checked in sorted order so the reported error is the same
    /// on every run.
    public nonisolated static func validate(_ values: [String: ParameterValue]) throws {
        let definitionsByID = Dictionary(uniqueKeysWithValues: allKeys.map { ($0.id, $0.definition) })
        for id in values.keys.sorted() {
            guard let definition = definitionsByID[id], let raw = values[id] else {
                throw TrainingConfigError.unknownParameter(id: id)
            }
            try definition.validate(raw)
        }
    }

    /// The relative gradient cap's one cross-parameter rule, W ≤ N, over the
    /// values the singleton would hold after `values` is applied (a file may
    /// set either key alone). Per-key validation cannot see it, and a pair
    /// that broke it would reach a trainer; refused before anything is
    /// assigned, naming both ids.
    private func checkRelativeGradientCapPair(afterApplying values: [String: ParameterValue]) throws {
        let window = try values[RelativeGradClipWindowSteps.id].map(RelativeGradClipWindowSteps.decode)
            ?? relativeGradClipWindowSteps
        let minimumHistory = try values[RelativeGradClipMinHistorySteps.id].map(RelativeGradClipMinHistorySteps.decode)
            ?? relativeGradClipMinHistorySteps
        guard minimumHistory <= window else {
            throw RelativeGradientCapConfigurationError.minimumHistoryAboveWindow(
                minimumHistorySteps: minimumHistory, windowSteps: window)
        }
    }

    /// `engram_table_update` touched rows requires `engram_table_momentum`
    /// off (`EngramTableOptimizer`), over the values the singleton would hold
    /// after `values` is applied (a file may set either key alone); refused
    /// before anything is assigned, so a refused file leaves the settings as
    /// they were.
    private func checkEngramTableOptimizerPair(afterApplying values: [String: ParameterValue]) throws {
        let update = try values[EngramTableUpdateParameter.id]
            .map { EngramTableUpdate(persistedRawValue: try EngramTableUpdateParameter.decode($0)) } ?? engramTableUpdate
        let momentum = try values[EngramTableMomentum.id].map(EngramTableMomentum.decode) ?? engramTableMomentum
        _ = try EngramTableOptimizer(update: update, momentum: momentum)
    }

    private func applyOne(id: String, raw: ParameterValue) throws {
        switch id {
        case EntropyBonus.id:
            try EntropyBonus.definition.validate(raw); entropyBonus = try EntropyBonus.decode(raw)
        case IllegalMassWeight.id:
            try IllegalMassWeight.definition.validate(raw); illegalMassWeight = try IllegalMassWeight.decode(raw)
        case PolicyLabelSmoothingEpsilon.id:
            try PolicyLabelSmoothingEpsilon.definition.validate(raw); policyLabelSmoothingEpsilon = try PolicyLabelSmoothingEpsilon.decode(raw)
        case PolicyLabelSmoothingModeParameter.id:
            try PolicyLabelSmoothingModeParameter.definition.validate(raw)
            policyLabelSmoothingMode = PolicyLabelSmoothingMode(
                persistedRawValue: try PolicyLabelSmoothingModeParameter.decode(raw)
            )
        case PolicyLabelSmoothingPerMove.id:
            try PolicyLabelSmoothingPerMove.definition.validate(raw); policyLabelSmoothingPerMove = try PolicyLabelSmoothingPerMove.decode(raw)
        case PolicyLabelSmoothingPerMoveCap.id:
            try PolicyLabelSmoothingPerMoveCap.definition.validate(raw); policyLabelSmoothingPerMoveCap = try PolicyLabelSmoothingPerMoveCap.decode(raw)
        case ValueLabelSmoothingEpsilon.id:
            try ValueLabelSmoothingEpsilon.definition.validate(raw); valueLabelSmoothingEpsilon = try ValueLabelSmoothingEpsilon.decode(raw)
        case GradClipMaxNorm.id:
            try GradClipMaxNorm.definition.validate(raw); gradClipMaxNorm = try GradClipMaxNorm.decode(raw)
        case RelativeGradClipMode.id:
            try RelativeGradClipMode.definition.validate(raw); relativeGradClipMode = try RelativeGradClipMode.decode(raw)
        case RelativeGradClipMultiple.id:
            try RelativeGradClipMultiple.definition.validate(raw); relativeGradClipMultiple = try RelativeGradClipMultiple.decode(raw)
        case RelativeGradClipWindowSteps.id:
            try RelativeGradClipWindowSteps.definition.validate(raw); relativeGradClipWindowSteps = try RelativeGradClipWindowSteps.decode(raw)
        case RelativeGradClipMinHistorySteps.id:
            try RelativeGradClipMinHistorySteps.definition.validate(raw); relativeGradClipMinHistorySteps = try RelativeGradClipMinHistorySteps.decode(raw)
        case RelativeGradClipFloor.id:
            try RelativeGradClipFloor.definition.validate(raw); relativeGradClipFloor = try RelativeGradClipFloor.decode(raw)
        case WeightDecay.id:
            try WeightDecay.definition.validate(raw); weightDecay = try WeightDecay.decode(raw)
        case DropoutRate.id:
            try DropoutRate.definition.validate(raw); dropoutRate = try DropoutRate.decode(raw)
        case PolicyLossWeight.id:
            try PolicyLossWeight.definition.validate(raw); policyLossWeight = try PolicyLossWeight.decode(raw)
        case ValueLossWeight.id:
            try ValueLossWeight.definition.validate(raw); valueLossWeight = try ValueLossWeight.decode(raw)
        case LearningRate.id:
            try LearningRate.definition.validate(raw); learningRate = try LearningRate.decode(raw)
        case MomentumCoeff.id:
            try MomentumCoeff.definition.validate(raw); momentumCoeff = try MomentumCoeff.decode(raw)
        case SqrtBatchScalingLR.id:
            try SqrtBatchScalingLR.definition.validate(raw); sqrtBatchScalingLR = try SqrtBatchScalingLR.decode(raw)
        case NegativeAdvantagePolicyLossParameter.id:
            try NegativeAdvantagePolicyLossParameter.definition.validate(raw)
            negativeAdvantagePolicyLoss = NegativeAdvantagePolicyLoss(
                persistedRawValue: try NegativeAdvantagePolicyLossParameter.decode(raw)
            )
        case PolicyMoveCreditParameter.id:
            try PolicyMoveCreditParameter.definition.validate(raw)
            policyMoveCredit = PolicyMoveCredit(persistedRawValue: try PolicyMoveCreditParameter.decode(raw))
        case PolicyMoveCreditLambda.id:
            try PolicyMoveCreditLambda.definition.validate(raw); policyMoveCreditLambda = try PolicyMoveCreditLambda.decode(raw)
        case EngramTableLRMultiplier.id:
            try EngramTableLRMultiplier.definition.validate(raw); engramTableLRMultiplier = try EngramTableLRMultiplier.decode(raw)
        case EngramTableWeightDecay.id:
            try EngramTableWeightDecay.definition.validate(raw); engramTableWeightDecay = try EngramTableWeightDecay.decode(raw)
        case EngramValueProjectionWeightDecay.id:
            try EngramValueProjectionWeightDecay.definition.validate(raw)
            engramValueProjectionWeightDecay = try EngramValueProjectionWeightDecay.decode(raw)
        case EngramKeyProjectionWeightDecay.id:
            try EngramKeyProjectionWeightDecay.definition.validate(raw)
            engramKeyProjectionWeightDecay = try EngramKeyProjectionWeightDecay.decode(raw)
        case EngramTableUpdateParameter.id:
            try EngramTableUpdateParameter.definition.validate(raw)
            engramTableUpdate = EngramTableUpdate(persistedRawValue: try EngramTableUpdateParameter.decode(raw))
        case EngramTableMomentum.id:
            try EngramTableMomentum.definition.validate(raw); engramTableMomentum = try EngramTableMomentum.decode(raw)
        case LRWarmupSteps.id:
            try LRWarmupSteps.definition.validate(raw); lrWarmupSteps = try LRWarmupSteps.decode(raw)
        case DrawPenalty.id:
            try DrawPenalty.definition.validate(raw); drawPenalty = try DrawPenalty.decode(raw)
        case SelfPlayStartTau.id:
            try SelfPlayStartTau.definition.validate(raw); selfPlayStartTau = try SelfPlayStartTau.decode(raw)
        case SelfPlayTargetTau.id:
            try SelfPlayTargetTau.definition.validate(raw); selfPlayTargetTau = try SelfPlayTargetTau.decode(raw)
        case SelfPlayTauDecayPerPly.id:
            try SelfPlayTauDecayPerPly.definition.validate(raw); selfPlayTauDecayPerPly = try SelfPlayTauDecayPerPly.decode(raw)
        case SelfPlayDrawKeepFraction.id:
            try SelfPlayDrawKeepFraction.definition.validate(raw); selfPlayDrawKeepFraction = try SelfPlayDrawKeepFraction.decode(raw)
        case SelfPlayMaxPliesPerGame.id:
            try SelfPlayMaxPliesPerGame.definition.validate(raw); selfPlayMaxPliesPerGame = try SelfPlayMaxPliesPerGame.decode(raw)
        case RecordSelfPlayGames.id:
            try RecordSelfPlayGames.definition.validate(raw); recordSelfPlayGames = try RecordSelfPlayGames.decode(raw)
        case DrawWatchPDrawThreshold.id:
            try DrawWatchPDrawThreshold.definition.validate(raw); drawWatchPDrawThreshold = try DrawWatchPDrawThreshold.decode(raw)
        case DrawWatchTerminateGames.id:
            try DrawWatchTerminateGames.definition.validate(raw); drawWatchTerminateGames = try DrawWatchTerminateGames.decode(raw)
        case DrawWatchStreakLength.id:
            try DrawWatchStreakLength.definition.validate(raw); drawWatchStreakLength = try DrawWatchStreakLength.decode(raw)
        case ArenaStartTau.id:
            try ArenaStartTau.definition.validate(raw); arenaStartTau = try ArenaStartTau.decode(raw)
        case ArenaTargetTau.id:
            try ArenaTargetTau.definition.validate(raw); arenaTargetTau = try ArenaTargetTau.decode(raw)
        case ArenaTauDecayPerPly.id:
            try ArenaTauDecayPerPly.definition.validate(raw); arenaTauDecayPerPly = try ArenaTauDecayPerPly.decode(raw)
        case ReplayRatioTarget.id:
            try ReplayRatioTarget.definition.validate(raw); replayRatioTarget = try ReplayRatioTarget.decode(raw)
        case ReplayRatioAutoAdjust.id:
            try ReplayRatioAutoAdjust.definition.validate(raw); replayRatioAutoAdjust = try ReplayRatioAutoAdjust.decode(raw)
        case SelfPlayConcurrency.id:
            try SelfPlayConcurrency.definition.validate(raw); selfPlayConcurrency = try SelfPlayConcurrency.decode(raw)
        case TrainingStepDelayMs.id:
            try TrainingStepDelayMs.definition.validate(raw); trainingStepDelayMs = try TrainingStepDelayMs.decode(raw)
        case SelfPlayDelayMs.id:
            try SelfPlayDelayMs.definition.validate(raw); selfPlayDelayMs = try SelfPlayDelayMs.decode(raw)
        case TrainingBatchSize.id:
            try TrainingBatchSize.definition.validate(raw); trainingBatchSize = try TrainingBatchSize.decode(raw)
        case ReplayBufferCapacity.id:
            try ReplayBufferCapacity.definition.validate(raw); replayBufferCapacity = try ReplayBufferCapacity.decode(raw)
        case ReplayBufferMinPositionsBeforeTraining.id:
            try ReplayBufferMinPositionsBeforeTraining.definition.validate(raw); replayBufferMinPositionsBeforeTraining = try ReplayBufferMinPositionsBeforeTraining.decode(raw)
        case MaxPliesFromAnyOneGame.id:
            try MaxPliesFromAnyOneGame.definition.validate(raw); maxPliesFromAnyOneGame = try MaxPliesFromAnyOneGame.decode(raw)
        case TargetSampledGameLengthPlies.id:
            try TargetSampledGameLengthPlies.definition.validate(raw); targetSampledGameLengthPlies = try TargetSampledGameLengthPlies.decode(raw)
        case MaxDrawPercentPerBatch.id:
            try MaxDrawPercentPerBatch.definition.validate(raw); maxDrawPercentPerBatch = try MaxDrawPercentPerBatch.decode(raw)
        case ReplayBufferStratifyByMaterial.id:
            try ReplayBufferStratifyByMaterial.definition.validate(raw); replayBufferStratifyByMaterial = try ReplayBufferStratifyByMaterial.decode(raw)
        case ArenaPromoteThreshold.id:
            try ArenaPromoteThreshold.definition.validate(raw); arenaPromoteThreshold = try ArenaPromoteThreshold.decode(raw)
        case ArenaGamesPerTournament.id:
            try ArenaGamesPerTournament.definition.validate(raw); arenaGamesPerTournament = try ArenaGamesPerTournament.decode(raw)
        case ArenaAutoIntervalSec.id:
            try ArenaAutoIntervalSec.definition.validate(raw); arenaAutoIntervalSec = try ArenaAutoIntervalSec.decode(raw)
        case CandidateProbeIntervalSec.id:
            try CandidateProbeIntervalSec.definition.validate(raw); candidateProbeIntervalSec = try CandidateProbeIntervalSec.decode(raw)
        case LegalMassCollapseThreshold.id:
            try LegalMassCollapseThreshold.definition.validate(raw); legalMassCollapseThreshold = try LegalMassCollapseThreshold.decode(raw)
        case LegalMassCollapseGraceSeconds.id:
            try LegalMassCollapseGraceSeconds.definition.validate(raw); legalMassCollapseGraceSeconds = try LegalMassCollapseGraceSeconds.decode(raw)
        case LegalMassCollapseNoImprovementProbes.id:
            try LegalMassCollapseNoImprovementProbes.definition.validate(raw); legalMassCollapseNoImprovementProbes = try LegalMassCollapseNoImprovementProbes.decode(raw)
        case ArenaConcurrency.id:
            try ArenaConcurrency.definition.validate(raw); arenaConcurrency = try ArenaConcurrency.decode(raw)
        case ArenaPromotionCriterionParameter.id:
            try ArenaPromotionCriterionParameter.definition.validate(raw)
            arenaPromotionCriterion = ArenaPromotionCriterion(
                persistedRawValue: try ArenaPromotionCriterionParameter.decode(raw)
            )
        case ArenaSPRTElo0.id:
            try ArenaSPRTElo0.definition.validate(raw); arenaSPRTElo0 = try ArenaSPRTElo0.decode(raw)
        case ArenaSPRTElo1.id:
            try ArenaSPRTElo1.definition.validate(raw); arenaSPRTElo1 = try ArenaSPRTElo1.decode(raw)
        case ArenaSPRTAlpha.id:
            try ArenaSPRTAlpha.definition.validate(raw); arenaSPRTAlpha = try ArenaSPRTAlpha.decode(raw)
        case ArenaSPRTBeta.id:
            try ArenaSPRTBeta.definition.validate(raw); arenaSPRTBeta = try ArenaSPRTBeta.decode(raw)
        case ArenaSPRTMinGames.id:
            try ArenaSPRTMinGames.definition.validate(raw); arenaSPRTMinGames = try ArenaSPRTMinGames.decode(raw)
        case ArenaSPRTMaxGames.id:
            try ArenaSPRTMaxGames.definition.validate(raw); arenaSPRTMaxGames = try ArenaSPRTMaxGames.decode(raw)
        case BatchStatsInterval.id:
            try BatchStatsInterval.definition.validate(raw); batchStatsInterval = try BatchStatsInterval.decode(raw)
        case StepLineIntervalSec.id:
            try StepLineIntervalSec.definition.validate(raw); stepLineIntervalSec = try StepLineIntervalSec.decode(raw)
        case KLProbeInterval.id:
            try KLProbeInterval.definition.validate(raw); klProbeInterval = try KLProbeInterval.decode(raw)
        case LRCycleEnabled.id:
            try LRCycleEnabled.definition.validate(raw); lrCycleEnabled = try LRCycleEnabled.decode(raw)
        case LRCyclePeriodSteps.id:
            try LRCyclePeriodSteps.definition.validate(raw); lrCyclePeriodSteps = try LRCyclePeriodSteps.decode(raw)
        case LRCycleCount.id:
            try LRCycleCount.definition.validate(raw); lrCycleCount = try LRCycleCount.decode(raw)
        case LRCycleKeyframes.id:
            try LRCycleKeyframes.definition.validate(raw); lrCycleKeyframes = try LRCycleKeyframes.decode(raw)
        case LRCycleInvert.id:
            try LRCycleInvert.definition.validate(raw); lrCycleInvert = try LRCycleInvert.decode(raw)
        case MomentumCycleEnabled.id:
            try MomentumCycleEnabled.definition.validate(raw); momentumCycleEnabled = try MomentumCycleEnabled.decode(raw)
        case MomentumCyclePeriodSteps.id:
            try MomentumCyclePeriodSteps.definition.validate(raw); momentumCyclePeriodSteps = try MomentumCyclePeriodSteps.decode(raw)
        case MomentumCycleCount.id:
            try MomentumCycleCount.definition.validate(raw); momentumCycleCount = try MomentumCycleCount.decode(raw)
        case MomentumCycleMin.id:
            try MomentumCycleMin.definition.validate(raw); momentumCycleMin = try MomentumCycleMin.decode(raw)
        case MomentumCycleMax.id:
            try MomentumCycleMax.definition.validate(raw); momentumCycleMax = try MomentumCycleMax.decode(raw)
        case MomentumCycleInvert.id:
            try MomentumCycleInvert.definition.validate(raw); momentumCycleInvert = try MomentumCycleInvert.decode(raw)
        case MomentumFollowsLRCycle.id:
            try MomentumFollowsLRCycle.definition.validate(raw); momentumFollowsLRCycle = try MomentumFollowsLRCycle.decode(raw)
        case PeriodicAutosaveIntervalSec.id:
            try PeriodicAutosaveIntervalSec.definition.validate(raw); periodicAutosaveIntervalSec = try PeriodicAutosaveIntervalSec.decode(raw)
        case MaxPeriodicAutosavesKept.id:
            try MaxPeriodicAutosavesKept.definition.validate(raw); maxPeriodicAutosavesKept = try MaxPeriodicAutosavesKept.decode(raw)
        case AutomaticSavePruningEnabled.id:
            try AutomaticSavePruningEnabled.definition.validate(raw); automaticSavePruningEnabled = try AutomaticSavePruningEnabled.decode(raw)
        case SessionSaveIncludeReplayBuffer.id:
            try SessionSaveIncludeReplayBuffer.definition.validate(raw); sessionSaveIncludeReplayBuffer = try SessionSaveIncludeReplayBuffer.decode(raw)
        case TrainingHealthAlarmsEnabled.id:
            try TrainingHealthAlarmsEnabled.definition.validate(raw); trainingHealthAlarmsEnabled = try TrainingHealthAlarmsEnabled.decode(raw)
        case TrainingHealthCheckIntervalSteps.id:
            try TrainingHealthCheckIntervalSteps.definition.validate(raw); trainingHealthCheckIntervalSteps = try TrainingHealthCheckIntervalSteps.decode(raw)
        case TrainingHealthLearningGraceSteps.id:
            try TrainingHealthLearningGraceSteps.definition.validate(raw); trainingHealthLearningGraceSteps = try TrainingHealthLearningGraceSteps.decode(raw)
        case TrainingHealthActionNonFinite.id:
            try TrainingHealthActionNonFinite.definition.validate(raw)
            trainingHealthActionNonFinite = TrainingHealthAction(persistedRawValue: try TrainingHealthActionNonFinite.decode(raw))
        case TrainingHealthActionDeadChannels.id:
            try TrainingHealthActionDeadChannels.definition.validate(raw)
            trainingHealthActionDeadChannels = TrainingHealthAction(persistedRawValue: try TrainingHealthActionDeadChannels.decode(raw))
        case TrainingHealthActionValueFC1ZeroVelocity.id:
            try TrainingHealthActionValueFC1ZeroVelocity.definition.validate(raw)
            trainingHealthActionValueFC1ZeroVelocity = TrainingHealthAction(persistedRawValue: try TrainingHealthActionValueFC1ZeroVelocity.decode(raw))
        case TrainingHealthActionIllegalMass.id:
            try TrainingHealthActionIllegalMass.definition.validate(raw)
            trainingHealthActionIllegalMass = TrainingHealthAction(persistedRawValue: try TrainingHealthActionIllegalMass.decode(raw))
        case TrainingHealthActionGradientCollapse.id:
            try TrainingHealthActionGradientCollapse.definition.validate(raw)
            trainingHealthActionGradientCollapse = TrainingHealthAction(persistedRawValue: try TrainingHealthActionGradientCollapse.decode(raw))
        case TrainingHealthActionLossSpike.id:
            try TrainingHealthActionLossSpike.definition.validate(raw)
            trainingHealthActionLossSpike = TrainingHealthAction(persistedRawValue: try TrainingHealthActionLossSpike.decode(raw))
        case TrainingHealthActionPolicyOffsetDrift.id:
            try TrainingHealthActionPolicyOffsetDrift.definition.validate(raw)
            trainingHealthActionPolicyOffsetDrift = TrainingHealthAction(persistedRawValue: try TrainingHealthActionPolicyOffsetDrift.decode(raw))
        case TrainingHealthActionBatchNormRunningVarianceRunaway.id:
            try TrainingHealthActionBatchNormRunningVarianceRunaway.definition.validate(raw)
            trainingHealthActionBatchNormRunningVarianceRunaway = TrainingHealthAction(persistedRawValue: try TrainingHealthActionBatchNormRunningVarianceRunaway.decode(raw))
        case TrainingHealthActionGradientSpike.id:
            try TrainingHealthActionGradientSpike.definition.validate(raw)
            trainingHealthActionGradientSpike = TrainingHealthAction(persistedRawValue: try TrainingHealthActionGradientSpike.decode(raw))
        case TrainingHealthActionDivergence.id:
            try TrainingHealthActionDivergence.definition.validate(raw)
            trainingHealthActionDivergence = TrainingHealthAction(persistedRawValue: try TrainingHealthActionDivergence.decode(raw))
        case TrainingHealthActionValueSaturation.id:
            try TrainingHealthActionValueSaturation.definition.validate(raw)
            trainingHealthActionValueSaturation = TrainingHealthAction(persistedRawValue: try TrainingHealthActionValueSaturation.decode(raw))
        case TrainingHealthActionValueDrawSaturation.id:
            try TrainingHealthActionValueDrawSaturation.definition.validate(raw)
            trainingHealthActionValueDrawSaturation = TrainingHealthAction(persistedRawValue: try TrainingHealthActionValueDrawSaturation.decode(raw))
        case TrainingHealthActionLegalMassStall.id:
            try TrainingHealthActionLegalMassStall.definition.validate(raw)
            trainingHealthActionLegalMassStall = TrainingHealthAction(persistedRawValue: try TrainingHealthActionLegalMassStall.decode(raw))
        case TrainingHealthActionBatchNormRunningVarianceJump.id:
            try TrainingHealthActionBatchNormRunningVarianceJump.definition.validate(raw)
            trainingHealthActionBatchNormRunningVarianceJump = TrainingHealthAction(persistedRawValue: try TrainingHealthActionBatchNormRunningVarianceJump.decode(raw))
        case TrainingHealthActionEngramMemoryIgnored.id:
            try TrainingHealthActionEngramMemoryIgnored.definition.validate(raw)
            trainingHealthActionEngramMemoryIgnored = TrainingHealthAction(persistedRawValue: try TrainingHealthActionEngramMemoryIgnored.decode(raw))
        case TrainingHealthActionEngramMemoryDominant.id:
            try TrainingHealthActionEngramMemoryDominant.definition.validate(raw)
            trainingHealthActionEngramMemoryDominant = TrainingHealthAction(persistedRawValue: try TrainingHealthActionEngramMemoryDominant.decode(raw))
        case TrainingHealthActionEngramTableRunaway.id:
            try TrainingHealthActionEngramTableRunaway.definition.validate(raw)
            trainingHealthActionEngramTableRunaway = TrainingHealthAction(persistedRawValue: try TrainingHealthActionEngramTableRunaway.decode(raw))
        case TrainingHealthActionEngramGradientDominance.id:
            try TrainingHealthActionEngramGradientDominance.definition.validate(raw)
            trainingHealthActionEngramGradientDominance = TrainingHealthAction(persistedRawValue: try TrainingHealthActionEngramGradientDominance.decode(raw))
        case TrainingHealthActionEngramIndexAnomaly.id:
            try TrainingHealthActionEngramIndexAnomaly.definition.validate(raw)
            trainingHealthActionEngramIndexAnomaly = TrainingHealthAction(persistedRawValue: try TrainingHealthActionEngramIndexAnomaly.decode(raw))
        case RandomSeedModeParameter.id:
            try RandomSeedModeParameter.definition.validate(raw)
            randomSeedMode = RandomSeedMode(persistedRawValue: try RandomSeedModeParameter.decode(raw))
        case RandomSeed.id:
            try RandomSeed.definition.validate(raw); randomSeed = try RandomSeed.decode(raw)
        default:
            throw TrainingConfigError.unknownParameter(id: id)
        }
    }

    // MARK: Persistence (per-key UserDefaults)

    /// Current persisted value for `key`, readable from **any** thread.
    ///
    /// The singleton is `@MainActor`, which makes it unreachable from the
    /// pre-flight CLI paths — and, worse, actively dangerous from any thread
    /// the main actor might need: `runBlocking` (the CLI paths' bridge)
    /// blocks the calling thread on a semaphore while a detached task
    /// runs, so an `await TrainingParameters.shared.…` from inside one can
    /// never complete and deadlocks the process.
    ///
    /// This goes through the same validated `UserDefaults` path `init` uses,
    /// with no actor hop. Note it reads what is *persisted*: a transient
    /// `--parameters` run-override applied under `suppressPersistence` will
    /// not be visible here.
    public nonisolated static func persistedValue<K: TrainingParameterKey>(_ key: K.Type) -> K.Value {
        read(key)
    }

    /// The value `init` and `persistedValue(_:)` use for `key`: the stored
    /// value when it is usable, else the declared default. An unusable stored
    /// value is never silently replaced: it is recorded (see
    /// `invalidStoredSettings`), logged once, and left in `UserDefaults`
    /// untouched until the user resets it.
    private nonisolated static func read<K: TrainingParameterKey>(_ key: K.Type) -> K.Value {
        _ = legacyLRScheduleSettingsConverted
        _ = legacySignedAdvantageComplementCESettingConverted
        switch inspectStored(key, in: .standard) {
        case .absent:
            return K.declaredDefault
        case .valid(let value):
            return value
        case .invalid(let finding):
            recordInvalidStoredValue(finding)
            return K.declaredDefault
        }
    }

    /// The GUI's stored `signed_advantage_complement_ce` (the Bool that
    /// `negative_advantage_policy_loss` replaced), converted once per process
    /// before any setting is read, so a user who had turned the complement
    /// CE off keeps it off.
    private nonisolated static let legacySignedAdvantageComplementCESettingConverted: Void = {
        convertLegacySignedAdvantageComplementCESetting(in: .standard)
    }()

    /// The conversion `legacySignedAdvantageComplementCESettingConverted`
    /// runs, on any defaults (tests use a private suite). Only when the new
    /// key is not stored and the old one is: a stored true/false converts
    /// through `LegacySignedAdvantageComplementCE.form` and is stored under
    /// the new key. A stored entry the previous build could not read ran the
    /// previous build's default (`true`), so it is stored as
    /// `complement_ce` — no longer the declared default (`unlikelihood`,
    /// owner decision 2026-11-30), so storing it keeps the loss that GUI ran.
    /// No old entry: nothing is stored and the declared default applies. The
    /// old entry is left in place, never deleted; once the new key is stored
    /// it alone is read.
    nonisolated static func convertLegacySignedAdvantageComplementCESetting(in defaults: UserDefaults) {
        let oldID = LegacySignedAdvantageComplementCE.id
        guard defaults.object(forKey: NegativeAdvantagePolicyLossParameter.id) == nil,
              let object = defaults.object(forKey: oldID) else { return }
        let parsed: ParameterValue?
        if let number = object as? NSNumber {
            do {
                parsed = try ParameterValue(jsonValue: number, id: oldID)
            } catch {
                parsed = nil
            }
        } else {
            parsed = nil
        }
        guard case .bool(let enabled) = parsed else {
            let form = NegativeAdvantagePolicyLoss.complementCE
            store(.int(form.rawValue), forKey: NegativeAdvantagePolicyLossParameter.id, in: defaults)
            LegacyLRScheduleKeys.logNote("[PARAM] legacy \(oldID) setting holds \(object), not a true/false value, "
                + "so the previous build ran its default (true) -> \(NegativeAdvantagePolicyLossParameter.id)="
                + "\(form.logToken) (the old entry is left in place)")
            return
        }
        let form = LegacySignedAdvantageComplementCE.form(complementCEEnabled: enabled)
        store(.int(form.rawValue), forKey: NegativeAdvantagePolicyLossParameter.id, in: defaults)
        LegacyLRScheduleKeys.logNote("[PARAM] legacy setting converted: \(oldID)=\(enabled) -> "
            + "\(NegativeAdvantagePolicyLossParameter.id)=\(form.logToken) (the old entry is left in place)")
    }

    /// The GUI's stored settings from before LR keyframes, converted once
    /// per process before any setting is read (owner decision Q-6): when
    /// `lr_cycle_keyframes` is not stored but any of the previous schedule's
    /// nine keys is, they are converted exactly (`LegacyLRScheduleKeys`) and
    /// the result stored, so the GUI keeps the schedule it was configured
    /// with instead of resetting to the defaults. The old entries are read
    /// and left in place, never deleted.
    /// Set once the stored settings were checked for the previous
    /// schedule's form (converted, or nothing to convert); not a parameter.
    nonisolated static let legacyLRScheduleCheckDoneKey = "lr_cycle_keyframes_legacy_settings_checked"

    private nonisolated static let legacyLRScheduleSettingsConverted: Void = {
        convertLegacyLRScheduleSettings(in: .standard)
    }()

    /// The conversion `legacyLRScheduleSettingsConverted` runs, on any
    /// defaults (tests use a private suite). Reads kept keys straight from
    /// `defaults` through `inspectStored` (never `read`, which would re-enter
    /// the once-only conversion). A removed key's stored entry is read as
    /// the previous build read it (`previousStoredValue`: an unusable one
    /// stands for its previous default). With none of the nine stored, the
    /// previous build ran their defaults with the stored warmup; that is the
    /// declared keyframe default only at the declared warmup, so another
    /// stored warmup converts the previous defaults too. A conversion that
    /// fails is logged and nothing is written: the GUI then shows the
    /// declared default, as for any unusable stored setting.
    ///
    /// It runs until it has converted or found nothing to convert once, then
    /// never again (`legacyLRScheduleCheckDoneKey`): after that, stored
    /// settings come from this build, and a warmup changed here must not
    /// rewrite the keyframes as if the previous build had run it.
    nonisolated static func convertLegacyLRScheduleSettings(in defaults: UserDefaults) {
        guard !defaults.bool(forKey: legacyLRScheduleCheckDoneKey) else { return }
        guard defaults.object(forKey: LRCycleKeyframes.id) == nil else {
            defaults.set(true, forKey: legacyLRScheduleCheckDoneKey)
            return
        }
        var values: [String: ParameterValue] = [:]
        var replacements: [String] = []
        for id in LegacyLRScheduleKeys.removedIDs {
            guard let object = defaults.object(forKey: id) else { continue }
            do {
                let read = try LegacyLRScheduleKeys.previousStoredValue(id, object: object)
                values[id] = read.value
                if let reason = read.replacedBecause { replacements.append(reason) }
            } catch {
                LegacyLRScheduleKeys.logNote("[PARAM] legacy LR schedule settings not converted: \(error)")
                return
            }
        }
        if values.isEmpty {
            guard case .valid(let warmup) = inspectStored(LRWarmupSteps.self, in: defaults),
                  warmup != LRWarmupSteps.declaredDefault else {
                defaults.set(true, forKey: legacyLRScheduleCheckDoneKey)
                return
            }
            values = LegacyLRScheduleKeys.previousDefaults
            replacements.append("none of the previous schedule's keys is stored, and \(LRWarmupSteps.id) is \(warmup): "
                                + "the previous defaults converted at that warmup")
        }
        func stored<K: TrainingParameterKey>(_ key: K.Type) -> ParameterValue {
            switch inspectStored(key, in: defaults) {
            case .valid(let value): return K.encode(value)
            case .absent, .invalid: return K.definition.defaultValue
            }
        }
        let kept: [String: ParameterValue] = [
            LRCycleEnabled.id: stored(LRCycleEnabled.self), LRCyclePeriodSteps.id: stored(LRCyclePeriodSteps.self),
            LRCycleCount.id: stored(LRCycleCount.self), LRCycleInvert.id: stored(LRCycleInvert.self),
            MomentumCycleEnabled.id: stored(MomentumCycleEnabled.self),
            MomentumCyclePeriodSteps.id: stored(MomentumCyclePeriodSteps.self),
            MomentumCycleCount.id: stored(MomentumCycleCount.self), MomentumCycleMin.id: stored(MomentumCycleMin.self),
            MomentumCycleMax.id: stored(MomentumCycleMax.self), MomentumCycleInvert.id: stored(MomentumCycleInvert.self),
            MomentumFollowsLRCycle.id: stored(MomentumFollowsLRCycle.self), LRWarmupSteps.id: stored(LRWarmupSteps.self),
        ]
        do {
            let converted = try LegacyLRScheduleKeys.converting(values, currentValue: { kept[$0] })
            guard let keyframes = converted.values[LRCycleKeyframes.id] else {
                defaults.set(true, forKey: legacyLRScheduleCheckDoneKey)
                return
            }
            try LRCycleKeyframes.definition.validate(keyframes)
            store(keyframes, forKey: LRCycleKeyframes.id, in: defaults)
            defaults.set(true, forKey: legacyLRScheduleCheckDoneKey)
            for id in [LRCycleEnabled.id, MomentumCycleEnabled.id] {
                if let value = converted.values[id] { store(value, forKey: id, in: defaults) }
            }
            LegacyLRScheduleKeys.logNote("[PARAM] legacy LR schedule settings converted: "
                + (replacements + converted.notes).joined(separator: "; ") + " (the old entries are left in place)")
        } catch {
            LegacyLRScheduleKeys.logNote("[PARAM] legacy LR schedule settings not converted: \(error)")
        }
    }

    /// What `defaults` holds for one parameter.
    enum StoredInspection<Value: Sendable>: Sendable {
        case absent
        case valid(Value)
        case invalid(InvalidStoredSetting)
    }

    /// Classify the stored entry for `key` in `defaults`: absent, usable, or
    /// unusable with the reason. Pure apart from reading `defaults`, so tests
    /// run it against a private suite.
    nonisolated static func inspectStored<K: TrainingParameterKey>(
        _ key: K.Type,
        in defaults: UserDefaults
    ) -> StoredInspection<K.Value> {
        guard let object = defaults.object(forKey: K.id) else { return .absent }
        let definition = K.definition
        let replacement = definition.defaultValue.displayText
        func invalid(_ found: String, _ problem: String) -> StoredInspection<K.Value> {
            .invalid(InvalidStoredSetting(
                id: K.id, name: definition.name, found: found, problem: problem, replacement: replacement
            ))
        }
        // A stored number is classified by its own kind — true/false, whole
        // number or real — through `ParameterValue(jsonValue:id:)`, the same
        // reader a parameters file goes through, never coerced into the
        // key's kind: `NSNumber` bridging would read 7.9 as the whole number
        // 7, `true` as 1, and 1 as `true`, each silently running a setting
        // nobody stored. A whole number for a real-valued key is accepted,
        // as it is in a parameters file.
        func storedKind(_ value: ParameterValue) -> String {
            switch value {
            case .bool: return "a true/false value"
            case .int, .uint64: return "a whole number"
            case .double: return "a real number"
            case .lrKeyframes: return "a keyframe list"
            }
        }
        let raw: ParameterValue
        switch definition.type {
        case .bool, .int, .double:
            let expected: String
            switch definition.type {
            case .bool: expected = "not a true/false value"
            case .int: expected = "not a whole number"
            case .double, .uint64, .lrKeyframes: expected = "not a number"
            }
            guard let number = object as? NSNumber else {
                return invalid("\(object)", "stored as \(type(of: object)), \(expected)")
            }
            let value: ParameterValue
            do {
                value = try ParameterValue(jsonValue: number, id: K.id)
            } catch {
                return invalid("\(object)", "\(error)")
            }
            switch (definition.type, value) {
            case (.bool, .bool), (.int, .int), (.double, .double), (.double, .int):
                raw = value
            default:
                return invalid("\(object)", "stored as \(storedKind(value)), \(expected)")
            }
        case .uint64:
            guard let text = object as? String else {
                return invalid("\(object)", "stored as \(type(of: object)), not a decimal string")
            }
            guard let n = UInt64(strictDecimal: text) else {
                return invalid(text, "not a whole number from 0 to \(UInt64.max) written in digits only")
            }
            raw = .uint64(n)
        case .lrKeyframes:
            // A property-list array of keyframe dictionaries (`store`).
            guard let array = object as? [Any] else {
                return invalid("\(object)", "stored as \(type(of: object)), not a keyframe list")
            }
            do {
                raw = .lrKeyframes(try ParameterValue.keyframes(fromJSONArray: array, id: K.id))
            } catch {
                return invalid("\(object)", "\(error)")
            }
        }
        do {
            try definition.validate(raw)
        } catch {
            return invalid(raw.displayText, "\(error)")
        }
        do {
            return .valid(try K.decode(raw))
        } catch {
            return invalid(raw.displayText, "\(error)")
        }
    }

    /// Unusable stored values found by `read`, keyed by parameter id. Read
    /// can run before the singleton exists (the CLI's `persistedValue`) and
    /// more than once per key, so findings are collected here, deduplicated,
    /// and logged the first time each is seen.
    private nonisolated static let invalidStoredValuesFound = SyncBox<[String: InvalidStoredSetting]>([:])

    private nonisolated static func recordInvalidStoredValue(_ finding: InvalidStoredSetting) {
        let isNew = invalidStoredValuesFound.mutate { found -> Bool in
            guard found[finding.id] == nil else { return false }
            found[finding.id] = finding
            return true
        }
        guard isNew else { return }
        let line = "[PARAM-INVALID] \(finding.id): stored value \(finding.found) cannot be used (\(finding.problem)); "
            + "using \(finding.replacement) until it is reset — the stored value is left as found"
        SessionLogger.shared.log(line)
        FileHandle.standardError.write(Data((line + "\n").utf8))
    }

    /// Reset one unusable stored value (from `invalidStoredSettings`): the
    /// user's explicit choice from the settings list. It repairs the stored
    /// entry only (`repairStoredValue`) and never assigns the live value: by
    /// the time the user clicks, this run may be on a `--parameters` value or
    /// a resumed session's value, and a reset of what is saved must not
    /// replace what is running. A stored entry that has meanwhile been
    /// replaced by a usable value is left alone.
    public func resetInvalidStoredSetting(id: String) throws {
        guard invalidStoredSettings.contains(where: { $0.id == id }) else {
            throw TrainingConfigError.unknownParameter(id: id)
        }
        guard let key = Self.allKeys.first(where: { $0.id == id }) else {
            throw TrainingConfigError.unknownParameter(id: id)
        }
        let repair = Self.repairStoredValue(key, in: .standard)
        invalidStoredSettings.removeAll { $0.id == id }
        Self.invalidStoredValuesFound.modify { $0[id] = nil }
        switch repair {
        case .replacedWithDeclaredDefault(let raw):
            SessionLogger.shared.log(
                "[PARAM-INVALID] \(id): stored value reset to \(raw.displayText) by the user (the current run's value is unchanged)"
            )
        case .alreadyUsable:
            SessionLogger.shared.log(
                "[PARAM-INVALID] \(id): stored value was already replaced by a usable one; nothing reset"
            )
        }
    }

    /// What `repairStoredValue` did with one stored entry.
    enum StoredValueRepair: Equatable, Sendable {
        /// The entry was still unusable; it now holds the declared default.
        case replacedWithDeclaredDefault(ParameterValue)
        /// The entry was not unusable any more (a valid value replaced it
        /// since launch, or it was removed), so it was left as it is.
        case alreadyUsable
    }

    /// Replace `key`'s stored entry in `defaults` with the declared default
    /// if — and only if — it is still unusable (`inspectStored`). Touches
    /// nothing but that one entry: no live value, no other key.
    nonisolated static func repairStoredValue<K: TrainingParameterKey>(
        _ key: K.Type,
        in defaults: UserDefaults
    ) -> StoredValueRepair {
        guard case .invalid = inspectStored(K.self, in: defaults) else { return .alreadyUsable }
        let raw = K.definition.defaultValue
        store(raw, forKey: K.id, in: defaults)
        return .replacedWithDeclaredDefault(raw)
    }

    /// Write `raw` under `id` in the stored form `inspectStored` reads back:
    /// the one place a parameter's `UserDefaults` entry is written.
    nonisolated static func store(_ raw: ParameterValue, forKey id: String, in defaults: UserDefaults) {
        switch raw {
        case .bool(let x): defaults.set(x, forKey: id)
        case .int(let x): defaults.set(x, forKey: id)
        case .double(let x): defaults.set(x, forKey: id)
        // A decimal string, like every other serialization of a UInt64
        // parameter: a property-list integer is signed 64-bit.
        case .uint64(let x): defaults.set(String(x), forKey: id)
        // A property-list array of dictionaries, the same shape as JSON.
        case .lrKeyframes: defaults.set(raw.jsonValue, forKey: id)
        }
    }

    /// When true, the `didSet` persisters skip writing to `UserDefaults`.
    /// Set only around a transient run-override apply (`--parameters` /
    /// "Load Parameters…") so a per-run hyperparameter override does NOT
    /// mutate the user's saved defaults — and, critically, does not leak
    /// across processes (a headless `--train` arm and the GUI share the
    /// same UserDefaults domain; without this, an experiment arm's value
    /// silently became the next launch's default — the 2026-06-12
    /// dropout=0.7 leak). Toggled and read only synchronously on the main
    /// thread inside `applyCliConfigOverrides` (apply → didSet → persist is
    /// one synchronous main-actor sequence), so the unchecked storage is
    /// race-free in practice.
    nonisolated(unsafe) static var suppressPersistence = false

    /// True only for the duration of one `restoreFromSession` assignment of a
    /// value outside the declared range. Set and read synchronously on the
    /// main actor inside that call (assign → didSet → commit is one
    /// synchronous sequence), like `suppressPersistence`.
    nonisolated(unsafe) private static var admittingSessionValueOutsideDeclaredRange = false

    /// The value each key held before a resume held a value for its run only
    /// (`holdForThisRun`, or `restoreFromSession` of an out-of-range value),
    /// by parameter id — what `releaseRunHolds` puts back. The first hold of
    /// a key records it, so a second resume in the same launch cannot
    /// replace the user's value with the first resume's held one. Any other
    /// successful assignment of the key (a user edit, a Load Parameters or
    /// `--parameters` apply, a session's in-range value) removes the entry:
    /// that value is the one the next run should keep. Main actor only,
    /// read and written synchronously like `suppressPersistence`.
    nonisolated(unsafe) private(set) static var runHeldPriorValues: [String: ParameterValue] = [:]

    /// True only while a run-only hold assigns its value, so the
    /// assignment does not clear the entry the hold just recorded.
    nonisolated(unsafe) private static var assigningRunHold = false

    /// Keys whose assignment `commitAssignment` just rejected: the calling
    /// `didSet` puts the previous value back next, and that revert is an
    /// assignment like any other (the `@Observable` setter runs `didSet`
    /// again), so the next commit of such a key is the revert. It restores
    /// the value that was in force — persisted, or held, exactly as before
    /// — so it is neither validated (a resume's held out-of-range value
    /// must come back too) nor journalled (nothing changed). Main actor
    /// only, read and written synchronously like `suppressPersistence`.
    nonisolated(unsafe) private static var revertingRejectedAssignmentIDs: Set<String> = []

    /// Record what key `id` holds now as the value a run-only hold
    /// replaces, unless an earlier hold of the key already recorded it.
    private func recordRunHoldPrior(id: String) {
        guard Self.runHeldPriorValues[id] == nil else { return }
        guard let prior = collectValues()[id] else {
            preconditionFailure("run-only hold of '\(id)', which is not a declared training parameter")
        }
        Self.runHeldPriorValues[id] = prior
    }

    /// Put back every value a run-only hold replaced and forget the holds:
    /// called when a run that is not a continuation starts, so values held
    /// for an earlier resumed run never govern it. The values are applied
    /// without persisting — they may be a `--parameters` override that was
    /// never saved, and a value the user saved was never changed by the
    /// hold. Returns what was restored, by id, for the caller to log.
    @discardableResult
    func releaseRunHolds() throws -> [String: ParameterValue] {
        let priors = Self.runHeldPriorValues
        guard !priors.isEmpty else { return [:] }
        let previous = Self.suppressPersistence
        Self.suppressPersistence = true
        defer { Self.suppressPersistence = previous }
        try apply(priors)
        Self.runHeldPriorValues = [:]
        return priors
    }

    /// Session resume's write: restore a resumed `.dcmsession`'s own saved
    /// value, even when it lies outside the range declared today.
    ///
    /// **The one intentional exception to single-path validation.** Every
    /// other writer is held to the declared range. A resume is different:
    /// resuming means continuing the saved run exactly, and that run trained
    /// under its saved values. A range that was narrower when the session was
    /// saved (or a value the drifted popovers accepted before they enforced
    /// the declarations) must not turn a resume into a run under different
    /// hyperparameters. Substituting the current value — what resume used to
    /// do — was exactly that.
    ///
    /// An in-range value is assigned normally (validated and persisted, as
    /// every resume write always has been). An out-of-range value is logged
    /// as a `[RESUME-PARAM] WARNING`, held in memory for this run, and never
    /// persisted to `UserDefaults`: it is the session's value, not an app
    /// setting, and the next launch's validated load would reject it. Like a
    /// `holdForThisRun` value it is released (`releaseRunHolds`) when a run
    /// that does not continue this one starts. A later in-range edit
    /// replaces and persists normally; a later session save carries the
    /// restored value forward.
    func restoreFromSession<K: TrainingParameterKey>(
        _ key: K.Type,
        _ value: K.Value,
        into keyPath: ReferenceWritableKeyPath<TrainingParameters, K.Value>
    ) {
        if K.isWithinDeclaration(value) {
            self[keyPath: keyPath] = value
            return
        }
        let definition = K.definition
        let rangeText = definition.doubleRange.map { "\($0.min)...\($0.max)" }
            ?? definition.intRange.map { "\($0.min)...\($0.max)" }
            ?? "(\(definition.type))"
        SessionLogger.shared.log(
            "[RESUME-PARAM] WARNING \(K.id): saved value \(value) is outside the current declared range \(rangeText); "
                + "restored anyway (a resume runs on the session's own values), held for this run only and not saved to app settings"
        )
        recordRunHoldPrior(id: K.id)
        Self.admittingSessionValueOutsideDeclaredRange = true
        Self.assigningRunHold = true
        defer {
            Self.admittingSessionValueOutsideDeclaredRange = false
            Self.assigningRunHold = false
        }
        self[keyPath: keyPath] = value
    }

    /// Restore a `Double` parameter whose session copy is stored as `Float`.
    ///
    /// Sessions keep the trainer's hyperparameters as `Float` (what the graph
    /// is fed). Widening one with `Double(_:)` keeps the float's binary value,
    /// so a saved 0.1 comes back as 0.10000000149011612 — which then persists
    /// to `UserDefaults`, shows up in `parameters.json`, and can land a value
    /// typed at a declared bound just outside it. The session value is the
    /// number that was set, so it is widened through
    /// `doubleFromSavedFloat(_:)` instead.
    func restoreFromSession<K: TrainingParameterKey>(
        _ key: K.Type,
        savedFloat: Float,
        into keyPath: ReferenceWritableKeyPath<TrainingParameters, Double>
    ) where K.Value == Double {
        restoreFromSession(K.self, Self.doubleFromSavedFloat(savedFloat), into: keyPath)
    }

    /// Session resume's write for a value that belongs to the resumed run but
    /// not to the user's settings: a parameter's declared pre-feature value,
    /// applied because the session predates the parameter. Validated like
    /// every assignment, but never written to `UserDefaults` — the session
    /// factually trained without the feature, while the user's saved setting
    /// (say, dropout 0.7) still governs the next fresh run: the value the
    /// key held before is recorded, and `releaseRunHolds` puts it back when
    /// a run that does not continue this one starts. A later edit of the
    /// field persists normally and is kept; a later session save carries the
    /// held value forward.
    ///
    /// `assign` must assign key `K` only (for a key the settings expose as
    /// a richer type than its stored value, such as an enum).
    func holdForThisRun<K: TrainingParameterKey>(_ key: K.Type, _ assign: () -> Void) {
        recordRunHoldPrior(id: K.id)
        let previous = Self.suppressPersistence
        Self.suppressPersistence = true
        Self.assigningRunHold = true
        defer {
            Self.suppressPersistence = previous
            Self.assigningRunHold = false
        }
        assign()
    }

    /// `holdForThisRun(_:_:)` for one key path.
    func holdForThisRun<K: TrainingParameterKey>(
        _ key: K.Type,
        _ value: K.Value,
        into keyPath: ReferenceWritableKeyPath<TrainingParameters, K.Value>
    ) {
        holdForThisRun(K.self) { self[keyPath: keyPath] = value }
    }

    /// The `Double` whose shortest decimal text is the same as `saved`'s: the
    /// value that was typed or computed before it was narrowed to `Float`.
    /// `Float.description` is the shortest text that reads back as the same
    /// `Float` (including `nan` / `inf`), and every such text parses as a
    /// `Double`, so a failure here is a toolchain defect, not bad data.
    nonisolated static func doubleFromSavedFloat(_ saved: Float) -> Double {
        guard let value = Double(saved.description) else {
            preconditionFailure("Float.description of \(saved) did not parse as a Double")
        }
        return value
    }

    /// The singleton's setter hook: validate the newly assigned value against
    /// the declared range and, if it passes, persist it to `UserDefaults`
    /// (unless `suppressPersistence`). Returns false for an out-of-range
    /// value, in which case the calling `didSet` restores the previous value.
    ///
    /// This is the backstop behind every other validation site. Writers that
    /// can show an error — the popovers, the `--parameters` loader — check
    /// first with the same `validateAgainstDeclaration`, so a
    /// rejection here means a code path skipped that check; it is logged
    /// loudly rather than trapped, so a stray write can neither crash the app
    /// nor leave the singleton holding a value that disagrees with what is
    /// persisted. (Before this, the rejection was an `assertionFailure` —
    /// a crash in Debug, and in Release the in-memory value silently stayed
    /// out of range while `UserDefaults` kept the old one, so a session ran on
    /// a value the next launch would not see.) Validation runs even when
    /// persistence is suppressed, so a transient CLI override is held to the
    /// same range.
    private nonisolated static func commitAssignment<K: TrainingParameterKey>(_ key: K.Type, value: K.Value,
                                                                            oldValue: K.Value) -> Bool {
        if revertingRejectedAssignmentIDs.remove(K.id) != nil {
            return true
        }
        let raw = K.encode(value)
        do {
            try K.definition.validate(raw)
        } catch {
            if admittingSessionValueOutsideDeclaredRange {
                // `restoreFromSession` is holding a resumed session's own
                // out-of-range value in memory for this run. Never persisted:
                // it is the session's value, not an app setting, and the
                // UserDefaults load would reject it on the next launch anyway.
                notifyRunChangeObserver(K.self, old: K.encode(oldValue), new: raw)
                return true
            }
            let message = "[PARAM-REJECTED] \(error.localizedDescription); assignment reverted to the previous value"
            SessionLogger.shared.log(message)
            FileHandle.standardError.write(Data((message + "\n").utf8))
            revertingRejectedAssignmentIDs.insert(K.id)
            return false
        }
        // An assignment that is not itself a run-only hold is the value the
        // next run keeps, so it ends any hold of the key.
        if !assigningRunHold {
            runHeldPriorValues.removeValue(forKey: K.id)
        }
        // Before the persistence early return, so suppressed assignments
        // (held values released, CLI loads) are seen too.
        notifyRunChangeObserver(K.self, old: K.encode(oldValue), new: raw)
        if suppressPersistence { return true }
        store(raw, forKey: K.id, in: .standard)
        return true
    }

    /// Called with `(id, old, new)` for every committed change of a
    /// setting while a GUI lineage segment is running, so the segment's
    /// record journals live edits (hyperparameter recording plan, gap 4).
    /// Installed and removed by `SessionController` on the main actor.
    nonisolated static let runChangeObserver = SyncBox<(@Sendable (String, ParameterValue, ParameterValue) -> Void)?>(nil)

    /// Tell the run-change observer about a committed assignment — copied
    /// out of its box and called after the box's lock is released, so the
    /// observer (which takes its journal's own lock) never runs under
    /// another lock. Skipped: an unchanged value; a resume's run-only
    /// holds; the seed settings, which no running run reads; and the keys a
    /// run captures at its start, whose edits take effect only at the next
    /// start, where the recapture is journalled instead.
    ///
    /// Neither half of a rejected assignment gets here: `commitAssignment`
    /// returns false for it before calling this, and recognises the
    /// `didSet` revert that follows (`revertingRejectedAssignmentIDs`) and
    /// returns before it too. So the old value is never screened against
    /// today's range — a change away from a resume's held out-of-range value
    /// (`restoreFromSession`), or a hold released back to the user's value,
    /// is a real change and is journalled.
    private nonisolated static func notifyRunChangeObserver<K: TrainingParameterKey>(
        _ key: K.Type, old: ParameterValue, new: ParameterValue
    ) {
        guard old != new, !assigningRunHold else { return }
        guard !LineageRecord.Parameters.excludedParameterIDs.contains(K.id),
              !RunStartParameterCapture.capturedKeyIDs.contains(K.id) else { return }
        guard let observer = runChangeObserver.value else { return }
        observer(K.id, old, new)
    }

    // MARK: Registry

    /// All keys, in declaration order. Used by save/load and by the `--show-default-parameters` CLI flag.
    public nonisolated static let allKeys: [any TrainingParameterKey.Type] = [
        EntropyBonus.self,
        IllegalMassWeight.self,
        PolicyLabelSmoothingEpsilon.self,
        PolicyLabelSmoothingModeParameter.self,
        PolicyLabelSmoothingPerMove.self,
        PolicyLabelSmoothingPerMoveCap.self,
        ValueLabelSmoothingEpsilon.self,
        GradClipMaxNorm.self,
        RelativeGradClipMode.self,
        RelativeGradClipMultiple.self,
        RelativeGradClipWindowSteps.self,
        RelativeGradClipMinHistorySteps.self,
        RelativeGradClipFloor.self,
        WeightDecay.self,
        DropoutRate.self,
        PolicyLossWeight.self,
        ValueLossWeight.self,
        LearningRate.self,
        MomentumCoeff.self,
        SqrtBatchScalingLR.self,
        NegativeAdvantagePolicyLossParameter.self,
        PolicyMoveCreditParameter.self,
        PolicyMoveCreditLambda.self,
        EngramTableLRMultiplier.self,
        EngramTableWeightDecay.self,
        EngramValueProjectionWeightDecay.self,
        EngramKeyProjectionWeightDecay.self,
        EngramTableUpdateParameter.self,
        EngramTableMomentum.self,
        LRWarmupSteps.self,
        DrawPenalty.self,
        SelfPlayStartTau.self,
        SelfPlayTargetTau.self,
        SelfPlayTauDecayPerPly.self,
        SelfPlayDrawKeepFraction.self,
        SelfPlayMaxPliesPerGame.self,
        RecordSelfPlayGames.self,
        DrawWatchPDrawThreshold.self,
        DrawWatchTerminateGames.self,
        DrawWatchStreakLength.self,
        ArenaStartTau.self,
        ArenaTargetTau.self,
        ArenaTauDecayPerPly.self,
        ReplayRatioTarget.self,
        ReplayRatioAutoAdjust.self,
        SelfPlayConcurrency.self,
        TrainingStepDelayMs.self,
        SelfPlayDelayMs.self,
        TrainingBatchSize.self,
        ReplayBufferCapacity.self,
        ReplayBufferMinPositionsBeforeTraining.self,
        MaxPliesFromAnyOneGame.self,
        TargetSampledGameLengthPlies.self,
        MaxDrawPercentPerBatch.self,
        ReplayBufferStratifyByMaterial.self,
        ArenaPromoteThreshold.self,
        ArenaGamesPerTournament.self,
        ArenaAutoIntervalSec.self,
        CandidateProbeIntervalSec.self,
        LegalMassCollapseThreshold.self,
        LegalMassCollapseGraceSeconds.self,
        LegalMassCollapseNoImprovementProbes.self,
        ArenaConcurrency.self,
        ArenaPromotionCriterionParameter.self,
        ArenaSPRTElo0.self,
        ArenaSPRTElo1.self,
        ArenaSPRTAlpha.self,
        ArenaSPRTBeta.self,
        ArenaSPRTMinGames.self,
        ArenaSPRTMaxGames.self,
        BatchStatsInterval.self,
        StepLineIntervalSec.self,
        KLProbeInterval.self,
        LRCycleEnabled.self,
        LRCyclePeriodSteps.self,
        LRCycleCount.self,
        LRCycleKeyframes.self,
        LRCycleInvert.self,
        MomentumCycleEnabled.self,
        MomentumCyclePeriodSteps.self,
        MomentumCycleCount.self,
        MomentumCycleMin.self,
        MomentumCycleMax.self,
        MomentumCycleInvert.self,
        MomentumFollowsLRCycle.self,
        PeriodicAutosaveIntervalSec.self,
        MaxPeriodicAutosavesKept.self,
        AutomaticSavePruningEnabled.self,
        SessionSaveIncludeReplayBuffer.self,
        TrainingHealthAlarmsEnabled.self,
        TrainingHealthCheckIntervalSteps.self,
        TrainingHealthLearningGraceSteps.self,
        TrainingHealthActionNonFinite.self,
        TrainingHealthActionDeadChannels.self,
        TrainingHealthActionValueFC1ZeroVelocity.self,
        TrainingHealthActionIllegalMass.self,
        TrainingHealthActionGradientCollapse.self,
        TrainingHealthActionLossSpike.self,
        TrainingHealthActionPolicyOffsetDrift.self,
        TrainingHealthActionBatchNormRunningVarianceRunaway.self,
        TrainingHealthActionGradientSpike.self,
        TrainingHealthActionDivergence.self,
        TrainingHealthActionValueSaturation.self,
        TrainingHealthActionValueDrawSaturation.self,
        TrainingHealthActionLegalMassStall.self,
        TrainingHealthActionBatchNormRunningVarianceJump.self,
        TrainingHealthActionEngramMemoryIgnored.self,
        TrainingHealthActionEngramMemoryDominant.self,
        TrainingHealthActionEngramTableRunaway.self,
        TrainingHealthActionEngramGradientDominance.self,
        TrainingHealthActionEngramIndexAnomaly.self,
        RandomSeedModeParameter.self,
        RandomSeed.self
    ]

    /// `allKeys` by parameter id, for readers that meet an id in a file and
    /// need its declared type.
    nonisolated static let keysByID: [String: any TrainingParameterKey.Type] =
        Dictionary(uniqueKeysWithValues: allKeys.map { ($0.id, $0) })

    public nonisolated static var allDefinitions: [TrainingParameterDefinition] {
        allKeys.map { $0.definition }
    }

    // MARK: Defaults emit (used by --show-default-parameters and --create-parameters-file)

    /// Emit a flat `{snake_case_key: jsonValue}` JSON object representing definition defaults.
    /// Pretty-printed and sorted-key for stable diffs. Used by `--show-default-parameters`
    /// and `--create-parameters-file`. Synchronous, never touches the singleton.
    public nonisolated static func defaultsJSON() throws -> Data {
        var dict: [String: Any] = [:]
        for key in allKeys {
            let def = key.definition
            dict[def.id] = def.defaultValue.jsonValue
        }
        return try JSONSerialization.data(
            withJSONObject: dict,
            options: [.prettyPrinted, .sortedKeys]
        )
    }

    /// Per-parameter description lines for stderr in `--show-default-parameters`.
    public nonisolated static func defaultsDescriptionLines() -> [String] {
        allDefinitions.map { def in
            let rangeText: String
            switch def.type {
            case .bool:
                rangeText = "Bool"
            case .int:
                if let r = def.intRange {
                    rangeText = "Int, range \(r.min)..\(r.max)"
                } else {
                    rangeText = "Int"
                }
            case .double:
                if let r = def.doubleRange {
                    rangeText = "Double, range \(r.min)..\(r.max)"
                } else {
                    rangeText = "Double"
                }
            case .uint64:
                if let r = def.uint64Range {
                    rangeText = "UInt64 as a decimal string, range \(r.min)..\(r.max)"
                } else {
                    rangeText = "UInt64 as a decimal string"
                }
            case .lrKeyframes:
                rangeText = "array of {step, peak, trough, momentum_at_peak, momentum_at_trough}"
            }
            return "\(def.id): \(def.description) (\(rangeText))"
        }
    }

    /// Categorized markdown for `--create-parameters-file` to write next to `parameters.json`.
    public nonisolated static func defaultsMarkdown() -> String {
        var out = "# DrewsChessMachine training parameters\n\n"
        out += "Generated by `DrewsChessMachine --create-parameters-file`. Edit values in `parameters.json`; this file is reference only.\n\n"

        // Group by category, preserving the order in `allKeys`.
        var seenCategories: [String] = []
        var byCategory: [String: [TrainingParameterDefinition]] = [:]
        for def in allDefinitions {
            if byCategory[def.category] == nil {
                seenCategories.append(def.category)
                byCategory[def.category] = []
            }
            byCategory[def.category]?.append(def)
        }

        for category in seenCategories {
            out += "## \(category)\n\n"
            for def in byCategory[category] ?? [] {
                out += "### \(def.id)\n\n"
                out += "\(def.description)\n\n"
                let typeText: String
                let rangeText: String
                let defaultText: String
                switch def.type {
                case .bool:
                    typeText = "Bool"; rangeText = "—"
                    if case .bool(let x) = def.defaultValue { defaultText = "\(x)" } else { defaultText = "?" }
                case .int:
                    typeText = "Int"
                    rangeText = def.intRange.map { "\($0.min)..\($0.max)" } ?? "—"
                    if case .int(let x) = def.defaultValue { defaultText = "\(x)" } else { defaultText = "?" }
                case .double:
                    typeText = "Double"
                    rangeText = def.doubleRange.map { "\($0.min)..\($0.max)" } ?? "—"
                    if case .double(let x) = def.defaultValue { defaultText = "\(x)" } else { defaultText = "?" }
                case .uint64:
                    typeText = "UInt64 (written as a decimal string)"
                    rangeText = def.uint64Range.map { "\($0.min)..\($0.max)" } ?? "—"
                    if case .uint64(let x) = def.defaultValue { defaultText = "\"\(x)\"" } else { defaultText = "?" }
                case .lrKeyframes:
                    typeText = "Keyframe list (array of {step, peak, trough, momentum_at_peak, momentum_at_trough})"
                    rangeText = "first step 0, steps increasing, ≤ \(LRKeyframeSchedule.maximumKeyframeCount) keyframes; 0 < trough ≤ peak ≤ \(LRKeyframeSchedule.maximumLearningRate); momentum 0…0.99, at peak ≤ at trough"
                    defaultText = def.defaultValue.displayText
                }
                out += "**Type:** \(typeText) · **Range:** \(rangeText) · **Default:** \(defaultText)"
                if def.liveTunable {
                    out += " · **Live-tunable** (mid-session UI changes propagate to the running trainer)"
                }
                out += "\n\n"
            }
        }

        return out
    }

    // MARK: Pretty JSON load / save (current values, not defaults)

    public func save(to url: URL) throws {
        let snap = collectValues()
        var dict: [String: Any] = [:]
        for (id, raw) in snap {
            dict[id] = raw.jsonValue
        }
        let data = try JSONSerialization.data(
            withJSONObject: dict,
            options: [.prettyPrinted, .sortedKeys]
        )
        try data.write(to: url, options: [.atomic])
    }

    /// Apply a settings file `save(to:)` wrote. Read through
    /// `ParameterValue.parametersObject(fromJSON:)`, so every value is the
    /// one that was saved, to the bit.
    public func load(from url: URL) throws {
        try apply(try ParameterValue.parametersObject(fromJSON: try Data(contentsOf: url)))
    }
}


// MARK: - Training health actions on the singleton

extension TrainingParameters {

    /// The stored property holding one training-health rule's action: the
    /// one mapping from a rule to its setting on the singleton (the Health
    /// tab binds through it; `TrainingParametersSnapshot
    /// .trainingHealthAction(for:)` is the snapshot's).
    static func trainingHealthActionKeyPath(
        for rule: TrainingHealthRule
    ) -> ReferenceWritableKeyPath<TrainingParameters, TrainingHealthAction> {
        switch rule {
        case .nonFinite: return \.trainingHealthActionNonFinite
        case .deadChannels: return \.trainingHealthActionDeadChannels
        case .valueFC1ZeroVelocity: return \.trainingHealthActionValueFC1ZeroVelocity
        case .illegalMass: return \.trainingHealthActionIllegalMass
        case .gradientCollapse: return \.trainingHealthActionGradientCollapse
        case .lossSpike: return \.trainingHealthActionLossSpike
        case .policyOffsetDrift: return \.trainingHealthActionPolicyOffsetDrift
        case .batchNormRunningVarianceRunaway: return \.trainingHealthActionBatchNormRunningVarianceRunaway
        case .gradientSpike: return \.trainingHealthActionGradientSpike
        case .divergence: return \.trainingHealthActionDivergence
        case .valueSaturation: return \.trainingHealthActionValueSaturation
        case .valueDrawSaturation: return \.trainingHealthActionValueDrawSaturation
        case .legalMassStall: return \.trainingHealthActionLegalMassStall
        case .batchNormRunningVarianceJump: return \.trainingHealthActionBatchNormRunningVarianceJump
        case .engramMemoryIgnored: return \.trainingHealthActionEngramMemoryIgnored
        case .engramMemoryDominant: return \.trainingHealthActionEngramMemoryDominant
        case .engramTableRunaway: return \.trainingHealthActionEngramTableRunaway
        case .engramGradientDominance: return \.trainingHealthActionEngramGradientDominance
        case .engramIndexAnomaly: return \.trainingHealthActionEngramIndexAnomaly
        }
    }
}
