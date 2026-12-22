import Foundation

/// Every trainer-level training parameter, resolved from one
/// `TrainingParametersSnapshot` into the exact types `ChessTrainer` consumes —
/// the single path by which parameters reach a trainer.
///
/// **Why this exists.** The GUI Play-and-Train session, the offline
/// corpus-replay runner (`CorpusReplayRunner`) and the train-vs-UCI runner
/// (`TrainVsUciRunner`) each used to copy parameters onto their trainer with
/// their own hand-written list of assignments. The lists drifted: the two CLI
/// runners never set `lrMomentumCycle`, so a replay run silently trained at the
/// static learning rate and momentum while its `parameters.json` asked for a
/// cycle with a decay envelope; they also never set `batchStatsInterval` or
/// `klProbeInterval`; and the GUI's fresh-start path skipped the illegal-mass
/// weight, both label-smoothing epsilons and the cycle. Each of those was
/// invisible in the log. Funnelling every consumer through `init(_:)` +
/// `apply(to:)` makes that class of drift impossible: a parameter added here
/// reaches every trainer, and one missing here reaches none, which the
/// parity tests catch.
///
/// **What is deliberately not here.** Run-level knobs that are not trainer
/// state — batch size, replay-buffer capacity, replay ratio, prefill — stay
/// with their consumers. The per-field session-resume path in
/// `SessionController+Training.swift` still writes the trainer field by field,
/// because each field has its own "saved value vs. pre-feature fallback"
/// resolution and its own `[RESUME-PARAM]` audit line; it writes the resolved
/// values back onto `TrainingParameters.shared` as it goes, so a later
/// `apply(to:)` from the singleton reproduces the resumed configuration.
///
/// `Sendable` and `Equatable` so the CLI runners can capture it on the main
/// actor and carry it into their detached training task, and so tests can
/// compare the configuration two trainers were given.
struct TrainerHyperparameters: Sendable, Equatable {
    var learningRate: Float
    var entropyRegularizationCoeff: Float
    var drawPenalty: Float
    var weightDecayC: Float
    var dropoutRate: Float
    var gradClipMaxNorm: Float
    var policyLossWeight: Float
    var valueLossWeight: Float
    var illegalMassPenaltyWeight: Float
    var policyLabelSmoothingEpsilon: Float
    /// Which policy-target smoothing form the trainer builds; `epsilon` is
    /// read only in `.fixedTotal`, the per-move mass and cap only in
    /// `.perMove`. All three travel together through this struct so no path
    /// can configure one without the others.
    var policyLabelSmoothingMode: PolicyLabelSmoothingMode
    var policyLabelSmoothingPerMove: Float
    var policyLabelSmoothingPerMoveCap: Float
    var valueLabelSmoothingEpsilon: Float
    var momentumCoeff: Float
    /// What negative-advantage samples train the policy with (live: fed
    /// to the graph each step).
    var negativeAdvantagePolicyLoss: NegativeAdvantagePolicyLoss
    /// What the policy loss judges a move by, with its λ. Not live: the
    /// `value_change` credits are stored when a game is fed.
    var policyMoveCredit: PolicyMoveCreditSettings
    /// The Engram tables' learning-rate multiplier and whether they decay
    /// (live: fed to the graph each step; inert without Engram tables).
    var engramTableLRMultiplier: Float
    var engramTableWeightDecay: Bool
    /// Whether the Engram value and key projections decay (live: fed to the
    /// graph each step; inert without Engram, the key flag also without a
    /// key projection).
    var engramValueProjectionWeightDecay: Bool
    var engramKeyProjectionWeightDecay: Bool
    /// Which table rows a step updates. Not live (plan S8): it decides the
    /// graph a trainer is built for, so the convenience initializer builds
    /// for it and `apply(to:)` leaves it alone — a running trainer keeps its
    /// built mode until a start rebuilds it
    /// (`ChessTrainer.rebuild(forEngramTableUpdate:)`), and each run start
    /// checks it (`ChessTrainer.requireEngramTableUpdate`).
    var engramTableUpdate: EngramTableUpdate
    /// Whether the tables keep momentum (`engram_table_momentum`). Not live,
    /// like `engramTableUpdate`; the two together are `engramTableOptimizer`.
    var engramTableMomentum: Bool
    var sqrtBatchScalingForLR: Bool
    var lrWarmupSteps: Int
    var batchStatsInterval: Int
    var klProbeInterval: Int
    /// The LR/momentum cycle together with its decay envelope. Both enabled
    /// flags off means the trainer uses the static `learningRate` and
    /// `momentumCoeff` — the switch that turns cycling off everywhere.
    var lrMomentumCycle: LRMomentumCycle
    /// The relative gradient cap's five settings (validated where they
    /// enter a run and again by the trainer each step; see
    /// `RelativeGradientCapSettings`).
    var relativeGradientCap: RelativeGradientCapSettings

    /// Resolve every trainer-level parameter from `parameters`.
    init(_ parameters: TrainingParametersSnapshot) {
        learningRate = Float(parameters.learningRate)
        entropyRegularizationCoeff = Float(parameters.entropyBonus)
        drawPenalty = Float(parameters.drawPenalty)
        weightDecayC = Float(parameters.weightDecay)
        dropoutRate = Float(parameters.dropoutRate)
        gradClipMaxNorm = Float(parameters.gradClipMaxNorm)
        policyLossWeight = Float(parameters.policyLossWeight)
        valueLossWeight = Float(parameters.valueLossWeight)
        illegalMassPenaltyWeight = Float(parameters.illegalMassWeight)
        policyLabelSmoothingEpsilon = Float(parameters.policyLabelSmoothingEpsilon)
        policyLabelSmoothingMode = parameters.policyLabelSmoothingMode
        policyLabelSmoothingPerMove = Float(parameters.policyLabelSmoothingPerMove)
        policyLabelSmoothingPerMoveCap = Float(parameters.policyLabelSmoothingPerMoveCap)
        valueLabelSmoothingEpsilon = Float(parameters.valueLabelSmoothingEpsilon)
        momentumCoeff = Float(parameters.momentumCoeff)
        negativeAdvantagePolicyLoss = parameters.negativeAdvantagePolicyLoss
        policyMoveCredit = PolicyMoveCreditSettings(mode: parameters.policyMoveCredit, lambda: parameters.policyMoveCreditLambda)
        engramTableLRMultiplier = Float(parameters.engramTableLRMultiplier)
        engramTableWeightDecay = parameters.engramTableWeightDecay
        engramValueProjectionWeightDecay = parameters.engramValueProjectionWeightDecay
        engramKeyProjectionWeightDecay = parameters.engramKeyProjectionWeightDecay
        engramTableUpdate = parameters.engramTableUpdate
        engramTableMomentum = parameters.engramTableMomentum
        sqrtBatchScalingForLR = parameters.sqrtBatchScalingLR
        lrWarmupSteps = parameters.lrWarmupSteps
        batchStatsInterval = parameters.batchStatsInterval
        klProbeInterval = parameters.klProbeInterval
        lrMomentumCycle = parameters.lrMomentumCycle
        relativeGradientCap = RelativeGradientCapSettings(parameters)
    }

    /// `TrainerHyperparameters(parameters)`, or the error of a combination
    /// no per-key check can catch — the relative cap's (W > N), the Engram
    /// table treatment's, the move credit's beside a draw penalty — for the
    /// caller to surface: the check every entry point runs before building a
    /// trainer configuration.
    static func validated(_ parameters: TrainingParametersSnapshot) throws -> TrainerHyperparameters {
        let hyperparameters = TrainerHyperparameters(parameters)
        _ = try hyperparameters.relativeGradientCap.validated()
        _ = try hyperparameters.engramTableOptimizer()
        try hyperparameters.policyMoveCredit.requireCompatible(drawPenalty: hyperparameters.drawPenalty)
        return hyperparameters
    }

    /// `validated`, plus what the app's own Play-and-Train (and its demo
    /// trainer) cannot do: self-play computes no policy credits, so only
    /// `PolicyMoveCredit.gameResult` trains there.
    static func validatedForPlayAndTrain(_ parameters: TrainingParametersSnapshot) throws -> TrainerHyperparameters {
        let hyperparameters = try validated(parameters)
        try hyperparameters.policyMoveCredit.requireGameResult(trainingPath: "Play and Train")
        return hyperparameters
    }

    /// The Engram table treatment these settings build, or the refusal of
    /// `touched_rows` with table momentum on (`EngramTableOptimizer`).
    func engramTableOptimizer() throws -> EngramTableOptimizer {
        try EngramTableOptimizer(update: engramTableUpdate, momentum: engramTableMomentum)
    }

    /// Read back the configuration a trainer currently holds. Used by the
    /// parity tests to prove two construction paths produced the same trainer.
    init(currentlyAppliedTo trainer: ChessTrainer) {
        learningRate = trainer.learningRate
        entropyRegularizationCoeff = trainer.entropyRegularizationCoeff
        drawPenalty = trainer.drawPenalty
        weightDecayC = trainer.weightDecayC
        dropoutRate = trainer.dropoutRate
        gradClipMaxNorm = trainer.gradClipMaxNorm
        policyLossWeight = trainer.policyLossWeight
        valueLossWeight = trainer.valueLossWeight
        illegalMassPenaltyWeight = trainer.illegalMassPenaltyWeight
        policyLabelSmoothingEpsilon = trainer.policyLabelSmoothingEpsilon
        policyLabelSmoothingMode = trainer.policyLabelSmoothingMode
        policyLabelSmoothingPerMove = trainer.policyLabelSmoothingPerMove
        policyLabelSmoothingPerMoveCap = trainer.policyLabelSmoothingPerMoveCap
        valueLabelSmoothingEpsilon = trainer.valueLabelSmoothingEpsilon
        momentumCoeff = trainer.momentumCoeff
        negativeAdvantagePolicyLoss = trainer.negativeAdvantagePolicyLoss
        policyMoveCredit = trainer.policyMoveCredit
        engramTableLRMultiplier = trainer.engramTableLRMultiplier
        engramTableWeightDecay = trainer.engramTableWeightDecay
        engramValueProjectionWeightDecay = trainer.engramValueProjectionWeightDecay
        engramKeyProjectionWeightDecay = trainer.engramKeyProjectionWeightDecay
        engramTableUpdate = trainer.engramTableUpdate
        engramTableMomentum = trainer.engramTableMomentum
        sqrtBatchScalingForLR = trainer.sqrtBatchScalingForLR
        lrWarmupSteps = trainer.lrWarmupSteps
        batchStatsInterval = trainer.batchStatsInterval
        klProbeInterval = trainer.klProbeInterval
        lrMomentumCycle = trainer.lrMomentumCycle
        relativeGradientCap = trainer.relativeGradientCap
    }

    /// Write every trainer-level parameter onto `trainer`. Idempotent, and
    /// safe on a running trainer: each property is individually lock-guarded
    /// or graph-variable backed inside `ChessTrainer` and is read by the next
    /// training step. `engramTableUpdate` is the one exception: it is the
    /// graph the trainer was built for, not a value it reads per step, so it
    /// is not written here (see the field's doc).
    func apply(to trainer: ChessTrainer) {
        trainer.learningRate = learningRate
        trainer.entropyRegularizationCoeff = entropyRegularizationCoeff
        trainer.drawPenalty = drawPenalty
        trainer.weightDecayC = weightDecayC
        trainer.dropoutRate = dropoutRate
        trainer.gradClipMaxNorm = gradClipMaxNorm
        trainer.policyLossWeight = policyLossWeight
        trainer.valueLossWeight = valueLossWeight
        trainer.illegalMassPenaltyWeight = illegalMassPenaltyWeight
        trainer.policyLabelSmoothingEpsilon = policyLabelSmoothingEpsilon
        trainer.policyLabelSmoothingMode = policyLabelSmoothingMode
        trainer.policyLabelSmoothingPerMove = policyLabelSmoothingPerMove
        trainer.policyLabelSmoothingPerMoveCap = policyLabelSmoothingPerMoveCap
        trainer.valueLabelSmoothingEpsilon = valueLabelSmoothingEpsilon
        trainer.momentumCoeff = momentumCoeff
        trainer.negativeAdvantagePolicyLoss = negativeAdvantagePolicyLoss
        trainer.policyMoveCredit = policyMoveCredit
        trainer.engramTableLRMultiplier = engramTableLRMultiplier
        trainer.engramTableWeightDecay = engramTableWeightDecay
        trainer.engramValueProjectionWeightDecay = engramValueProjectionWeightDecay
        trainer.engramKeyProjectionWeightDecay = engramKeyProjectionWeightDecay
        trainer.sqrtBatchScalingForLR = sqrtBatchScalingForLR
        trainer.lrWarmupSteps = lrWarmupSteps
        trainer.batchStatsInterval = batchStatsInterval
        trainer.klProbeInterval = klProbeInterval
        trainer.lrMomentumCycle = lrMomentumCycle
        trainer.relativeGradientCap = relativeGradientCap
    }
}

extension ChessTrainer {
    /// Build a trainer configured from `hyperparameters` — the one trainer
    /// constructor the GUI session and the CLI runners share. The designated
    /// initializer takes most parameters as arguments (they size or seed graph
    /// state at build time); `apply(to:)` then sets the full list, including
    /// the ones the initializer does not take (dropout, the cycle, the stats
    /// and KL-probe intervals), so no caller has to remember which is which.
    convenience init(
        dropoutStream: DCMRandom,
        hyperparameters: TrainerHyperparameters,
        arch: NetworkArchitecture,
        initialization: WeightInitialization
    ) throws {
        try self.init(
            dropoutStream: dropoutStream,
            learningRate: hyperparameters.learningRate,
            entropyRegularizationCoeff: hyperparameters.entropyRegularizationCoeff,
            drawPenalty: hyperparameters.drawPenalty,
            weightDecayC: hyperparameters.weightDecayC,
            gradClipMaxNorm: hyperparameters.gradClipMaxNorm,
            relativeGradientCap: hyperparameters.relativeGradientCap,
            policyLossWeight: hyperparameters.policyLossWeight,
            valueLossWeight: hyperparameters.valueLossWeight,
            illegalMassPenaltyWeight: hyperparameters.illegalMassPenaltyWeight,
            policyLabelSmoothingEpsilon: hyperparameters.policyLabelSmoothingEpsilon,
            policyLabelSmoothingMode: hyperparameters.policyLabelSmoothingMode,
            policyLabelSmoothingPerMove: hyperparameters.policyLabelSmoothingPerMove,
            policyLabelSmoothingPerMoveCap: hyperparameters.policyLabelSmoothingPerMoveCap,
            valueLabelSmoothingEpsilon: hyperparameters.valueLabelSmoothingEpsilon,
            momentumCoeff: hyperparameters.momentumCoeff,
            negativeAdvantagePolicyLoss: hyperparameters.negativeAdvantagePolicyLoss,
            policyMoveCredit: hyperparameters.policyMoveCredit,
            sqrtBatchScalingForLR: hyperparameters.sqrtBatchScalingForLR,
            lrWarmupSteps: hyperparameters.lrWarmupSteps,
            arch: arch,
            initialization: initialization,
            engramTableOptimizer: try hyperparameters.engramTableOptimizer()
        )
        hyperparameters.apply(to: self)
    }
}

extension TrainerHyperparameters {
    /// The Engram table treatment fields of the hyperparameter log lines
    /// (`[REPLAY-HPARAMS]`, `[VS-UCI-HPARAMS]`, the GUI's `[STATS]`), so a
    /// run's table learning rate and decay are visible in its log. Logged on
    /// every model: inert without Engram tables, and stating the setting
    /// keeps the lines comparable across runs.
    var engramTableLogFields: String {
        String(format: "engramTableLRx=%g", Double(engramTableLRMultiplier))
            + " engramTableDecay=\(engramTableWeightDecay ? "on" : "off")"
    }

    /// The Engram projections' decay fields of the same hyperparameter log
    /// lines, logged on every model for the same reason.
    var engramProjectionDecayLogFields: String {
        "engramValueProjDecay=\(engramValueProjectionWeightDecay ? "on" : "off")"
            + " engramKeyProjDecay=\(engramKeyProjectionWeightDecay ? "on" : "off")"
    }

    /// The policy-smoothing fields of the hyperparameter log lines; see
    /// `PolicyLabelSmoothingMode.logFields`.
    var policyLabelSmoothingLogFields: String {
        PolicyLabelSmoothingMode.logFields(
            mode: policyLabelSmoothingMode,
            epsilon: policyLabelSmoothingEpsilon,
            perMove: policyLabelSmoothingPerMove,
            perMoveCap: policyLabelSmoothingPerMoveCap
        )
    }
}

extension ChessTrainer {
    /// The LR/momentum cycle evaluated at `completedSteps` (default: the
    /// trainer's own completed-step count), with the same warmup offset the
    /// SGD feed applies. A nil channel in the result means that channel is not
    /// cycling and the static value is in effect.
    func lrMomentumCycleValues(completedSteps: Int? = nil) -> LRMomentumCycle.Values {
        lrMomentumCycle.values(
            completedTrainSteps: completedSteps ?? completedTrainSteps,
            lrWarmupSteps: lrWarmupSteps
        )
    }
}

extension RelativeGradientCapSettings {
    /// The settings a parameter snapshot holds.
    init(_ parameters: TrainingParametersSnapshot) {
        self.init(
            modeRawValue: parameters.relativeGradClipMode,
            multiple: parameters.relativeGradClipMultiple,
            windowSteps: parameters.relativeGradClipWindowSteps,
            minimumHistorySteps: parameters.relativeGradClipMinHistorySteps,
            floor: parameters.relativeGradClipFloor
        )
    }
}
