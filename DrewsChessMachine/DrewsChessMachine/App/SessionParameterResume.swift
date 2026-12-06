import Foundation

/// Applies `TrainingParameterResolution` to the live settings while a session
/// resumes, and logs every decision.
///
/// For each key it writes the resolved value onto `TrainingParameters` with
/// the persistence that value deserves:
/// - a value the checkpoint carried is restored through
///   `restoreFromSession` (saved to app settings, as resume always has;
///   held for the run only if it lies outside today's declared range);
/// - a declared pre-feature value is held for this run only — it describes
///   the old run, not the user's preference;
/// - an operational knob or a not-exact training parameter keeps the live
///   setting untouched.
///
/// Each call emits exactly one `[RESUME-DIFF]` line (saved, applied, current,
/// reason), so a resume can never change a parameter silently. Training
/// parameters with no recorded value are collected in `notExactParameterIDs`
/// for the resume's NOT EXACT summary. The trainer is then configured from
/// the resulting settings through the same `TrainerHyperparameters` path a
/// fresh start uses.
@MainActor
final class SessionParameterResume {
    let parameters: TrainingParameters
    private let log: (String) -> Void
    private(set) var notExactParameterIDs: [String] = []

    init(parameters: TrainingParameters, log: @escaping (String) -> Void) {
        self.parameters = parameters
        self.log = log
    }

    /// Resolve and apply one key held on the settings as its own value type.
    @discardableResult
    func restore<K: TrainingParameterKey>(
        _ key: K.Type,
        saved: K.Value?,
        into keyPath: ReferenceWritableKeyPath<TrainingParameters, K.Value>
    ) -> K.Value {
        restore(
            K.self,
            saved: saved,
            current: parameters[keyPath: keyPath],
            describe: { "\($0)" },
            write: { value, source in
                switch source {
                case .session:
                    parameters.restoreFromSession(K.self, value, into: keyPath)
                case .preFeature:
                    parameters.holdForThisRun(K.self, value, into: keyPath)
                case .currentSetting, .notExact:
                    break
                }
            }
        )
    }

    /// Resolve and apply one `Double` key whose session copy is a `Float`
    /// (the trainer's hyperparameters). The saved float is widened through
    /// its shortest decimal text, so a saved 0.1 is restored as 0.1.
    @discardableResult
    func restore<K: TrainingParameterKey>(
        _ key: K.Type,
        savedFloat: Float?,
        into keyPath: ReferenceWritableKeyPath<TrainingParameters, Double>
    ) -> Double where K.Value == Double {
        restore(K.self, saved: savedFloat.map(TrainingParameters.doubleFromSavedFloat), into: keyPath)
    }

    /// Resolve one key and hand the decision to `write`, for a key the
    /// settings expose as a richer type than its stored value (an enum over
    /// an `Int` raw value). `describe` renders a value for the log line.
    /// `write` is called for every source; it decides how to apply each
    /// (`holdForThisRun` for `.preFeature`, nothing for the live-setting
    /// sources).
    @discardableResult
    func restore<K: TrainingParameterKey>(
        _ key: K.Type,
        saved: K.Value?,
        current: K.Value,
        describe: (K.Value) -> String,
        write: (K.Value, TrainingParameterResolution.Source) -> Void
    ) -> K.Value {
        let resolved = TrainingParameterResolution.resolve(K.self, saved: saved, current: current)
        log(TrainingParameterResolution.diffLine(K.self, resolved, describe: describe))
        if resolved.source == .notExact {
            notExactParameterIDs.append(K.id)
        }
        write(resolved.applied, resolved.source)
        return resolved.applied
    }

    /// A saved value that was unusable and that the user, reviewing the
    /// session at load, chose to replace with the current setting. Nothing is
    /// written; the line records the replacement.
    func logReplacedAtLoad<K: TrainingParameterKey>(
        _ key: K.Type,
        savedDescription: String,
        currentDescription: String,
        why: String
    ) {
        log("[RESUME-DIFF] \(K.id): saved=\(savedDescription) applied=\(currentDescription) current=\(currentDescription) "
            + "(saved value \(why); replaced with the current setting, accepted by the user at load)")
    }

    /// The resume's NOT EXACT summary for parameters the session did not
    /// record, or nothing when every training parameter was resolved.
    func notExactSummary() -> String? {
        guard !notExactParameterIDs.isEmpty else { return nil }
        return "[RESUME] NOT EXACT: parameters absent from the session (current settings used): "
            + notExactParameterIDs.joined(separator: ", ")
    }
}

// MARK: - GUI session resume

extension SessionParameterResume {

    /// Apply a resumed GUI session's training parameters to the live
    /// settings. Every saved training parameter goes through one resolver
    /// (`TrainingParameterResolution`, driven by each key's declared
    /// `absentValue`): a value the session carried is restored; a key the
    /// session predates gets its declared pre-feature value, held for this
    /// run only; an operational knob keeps the live setting; a training
    /// parameter with no recorded value keeps the live setting and is
    /// reported NOT EXACT. Each decision logs one `[RESUME-DIFF]` line.
    /// `acceptedReplacements` names the saved settings the user, reviewing
    /// the session at load, chose to replace with the current ones.
    func applyGuiSession(_ rs: SessionCheckpointState, acceptedReplacements: Set<String>) {
        let p = parameters
        restore(LearningRate.self, savedFloat: rs.learningRate, into: \.learningRate)
        restore(EntropyBonus.self, savedFloat: rs.entropyRegularizationCoeff, into: \.entropyBonus)
        restore(DrawPenalty.self, savedFloat: rs.drawPenalty, into: \.drawPenalty)
        restore(WeightDecay.self, savedFloat: rs.weightDecayCoeff, into: \.weightDecay)
        restore(DropoutRate.self, savedFloat: rs.dropoutRate, into: \.dropoutRate)
        restore(GradClipMaxNorm.self, savedFloat: rs.gradClipMaxNorm, into: \.gradClipMaxNorm)
        restore(PolicyLossWeight.self, savedFloat: rs.policyLossWeight, into: \.policyLossWeight)
        restore(ValueLossWeight.self, savedFloat: rs.valueLossWeight, into: \.valueLossWeight)
        restore(MomentumCoeff.self, savedFloat: rs.momentumCoeff, into: \.momentumCoeff)
        restore(IllegalMassWeight.self, savedFloat: rs.illegalMassPenaltyWeight, into: \.illegalMassWeight)
        restore(PolicyLabelSmoothingEpsilon.self, savedFloat: rs.policyLabelSmoothingEpsilon, into: \.policyLabelSmoothingEpsilon)
        restorePolicyLabelSmoothingSet(from: rs, acceptedReplacements: acceptedReplacements)
        restore(ValueLabelSmoothingEpsilon.self, savedFloat: rs.valueLabelSmoothingEpsilon, into: \.valueLabelSmoothingEpsilon)
        restore(BatchStatsInterval.self, saved: rs.batchStatsInterval, into: \.batchStatsInterval)
        restore(KLProbeInterval.self, saved: rs.klProbeInterval, into: \.klProbeInterval)
        // The relative gradient cap: a session written before it resumes with
        // the mode off (what that run did); k, N, W and the floor are inert
        // while off and keep the current settings.
        restore(RelativeGradClipMode.self, saved: rs.relativeGradClipMode, into: \.relativeGradClipMode)
        restore(RelativeGradClipMultiple.self, saved: rs.relativeGradClipMultiple, into: \.relativeGradClipMultiple)
        // W ≤ N is checked on the pair the resume would leave (a session
        // states both or neither); a pair that breaks it is refused and
        // reported, and the current pair is kept, so a session saved with a
        // bad pair can never stop every later start.
        let resumedWindow = rs.relativeGradClipWindowSteps ?? p.relativeGradClipWindowSteps
        let resumedMinimumHistory = rs.relativeGradClipMinHistorySteps ?? p.relativeGradClipMinHistorySteps
        if resumedMinimumHistory <= resumedWindow {
            restore(RelativeGradClipWindowSteps.self, saved: rs.relativeGradClipWindowSteps, into: \.relativeGradClipWindowSteps)
            restore(RelativeGradClipMinHistorySteps.self, saved: rs.relativeGradClipMinHistorySteps,
                    into: \.relativeGradClipMinHistorySteps)
        } else {
            log("[RESUME-DIFF] \(RelativeGradClipWindowSteps.id) / \(RelativeGradClipMinHistorySteps.id): "
                + "saved pair refused (\(RelativeGradientCapConfigurationError.minimumHistoryAboveWindow(minimumHistorySteps: resumedMinimumHistory, windowSteps: resumedWindow))); "
                + "keeping current N=\(p.relativeGradClipWindowSteps) W=\(p.relativeGradClipMinHistorySteps)")
        }
        restore(RelativeGradClipFloor.self, saved: rs.relativeGradClipFloor, into: \.relativeGradClipFloor)
        restore(StepLineIntervalSec.self, saved: rs.stepLineIntervalSec, into: \.stepLineIntervalSec)
        restore(TrainingHealthAlarmsEnabled.self, saved: rs.trainingHealthAlarmsEnabled, into: \.trainingHealthAlarmsEnabled)
        restore(TrainingHealthCheckIntervalSteps.self, saved: rs.trainingHealthCheckIntervalSteps, into: \.trainingHealthCheckIntervalSteps)
        restore(TrainingHealthLearningGraceSteps.self, saved: rs.trainingHealthLearningGraceSteps, into: \.trainingHealthLearningGraceSteps)
        restoreTrainingHealthActions(from: rs, acceptedReplacements: acceptedReplacements)
        restoreArenaPromotionCriterion(from: rs, acceptedReplacements: acceptedReplacements)
        // The session's own interval is restored even when it lies
        // outside today's declared range (`restoreFromSession` warns).
        // The one value that cannot be restored is a non-positive
        // one: it feeds `PeriodicSaveController(interval:)`, whose
        // precondition is `interval > 0`, and the app has never
        // written one — only a corrupt or hand-edited session can
        // carry it, and the user reviewed it at load and accepted the
        // current interval in its place.
        if let pai = rs.periodicAutosaveIntervalSec, pai <= 0 {
            logReplacedAtLoad(
                PeriodicAutosaveIntervalSec.self,
                savedDescription: "\(pai)",
                currentDescription: "\(p.periodicAutosaveIntervalSec)",
                why: "is unusable (must be > 0)"
            )
        } else {
            restore(PeriodicAutosaveIntervalSec.self, saved: rs.periodicAutosaveIntervalSec, into: \.periodicAutosaveIntervalSec)
        }
        // Zero means unlimited.
        restore(MaxPeriodicAutosavesKept.self, saved: rs.maxPeriodicAutosavesKept, into: \.maxPeriodicAutosavesKept)
        // The setting only; `CheckpointPaths.automaticSavePruningForcedOff`
        // can still hold pruning off whatever is restored here. The
        // effective state is logged once the session is armed.
        restore(AutomaticSavePruningEnabled.self, saved: rs.automaticSavePruningEnabled, into: \.automaticSavePruningEnabled)
        restore(SessionSaveIncludeReplayBuffer.self, saved: rs.sessionSaveIncludeReplayBuffer, into: \.sessionSaveIncludeReplayBuffer)
        // Run-throughput knobs: operational settings the session ran with.
        restore(SelfPlayConcurrency.self, saved: rs.selfPlayWorkerCount, into: \.selfPlayConcurrency)
        restore(TrainingStepDelayMs.self, saved: rs.stepDelayMs, into: \.trainingStepDelayMs)
        restore(SelfPlayDelayMs.self, saved: rs.selfPlayDelayMs, into: \.selfPlayDelayMs)
        restore(ReplayRatioTarget.self, saved: rs.replayRatioTarget, into: \.replayRatioTarget)
        restore(ReplayRatioAutoAdjust.self, saved: rs.replayRatioAutoAdjust, into: \.replayRatioAutoAdjust)
        if let cid = rs.recordingCorpusID {
            log(
                "[RESUME-PARAM] recording_corpus_id: prior run recorded into corpus \(cid) (informational; this run starts a fresh corpus when recording is on)"
            )
        }
        // `recordingCorpusID` above is provenance only; the *intent to
        // record* lives in this boolean, which is read once at self-play
        // start (below). A transient `--parameters record_self_play_games=true`
        // run does not persist to UserDefaults (suppressPersistence), so
        // without restoring it here a resume would silently drop recording
        // back to the singleton's default. Restoring re-enables recording
        // (into a fresh corpus, matching the line above).
        restore(RecordSelfPlayGames.self, saved: rs.recordSelfPlayGames, into: \.recordSelfPlayGames)
        // LR/momentum cycling, key by key, from the session's schedule (a
        // session written before LR keyframes was converted to it when
        // decoded, exactly). A session without one predates cycling: the
        // enabled flags and momentum following resolve to their declared
        // pre-feature values (off) while the inert numbers and the keyframes
        // keep the live settings for the popover. The phase is a pure
        // function of the trainer clock, restored separately, so the
        // schedule continues exactly where it left off.
        let cycle = rs.lrSchedule
        restore(LRCycleEnabled.self, saved: cycle?.lrEnabled, into: \.lrCycleEnabled)
        restore(LRCyclePeriodSteps.self, saved: cycle?.lrPeriodSteps, into: \.lrCyclePeriodSteps)
        restore(LRCycleCount.self, saved: cycle?.lrCount, into: \.lrCycleCount)
        restore(LRCycleInvert.self, saved: cycle?.lrInvert, into: \.lrCycleInvert)
        restore(LRCycleKeyframes.self, saved: cycle?.lrKeyframes, into: \.lrCycleKeyframes)
        restore(MomentumCycleEnabled.self, saved: cycle?.momentumEnabled, into: \.momentumCycleEnabled)
        restore(MomentumCyclePeriodSteps.self, saved: cycle?.momentumPeriodSteps, into: \.momentumCyclePeriodSteps)
        restore(MomentumCycleCount.self, saved: cycle?.momentumCount, into: \.momentumCycleCount)
        restore(MomentumCycleMin.self, saved: cycle?.momentumMin, into: \.momentumCycleMin)
        restore(MomentumCycleMax.self, saved: cycle?.momentumMax, into: \.momentumCycleMax)
        restore(MomentumCycleInvert.self, saved: cycle?.momentumInvert, into: \.momentumCycleInvert)
        restore(MomentumFollowsLRCycle.self, saved: cycle?.momentumFollowsLRCycle, into: \.momentumFollowsLRCycle)
        // Composition-aware replay-buffer sampler constraints. These
        // don't shadow on the trainer — the sampler reads them
        // straight off `TrainingParameters.shared` each
        // `sample(count:)` call (see ReplayBuffer.swift).
        restore(MaxPliesFromAnyOneGame.self, saved: rs.maxPliesFromAnyOneGame, into: \.maxPliesFromAnyOneGame)
        restore(TargetSampledGameLengthPlies.self, saved: rs.targetSampledGameLengthPlies, into: \.targetSampledGameLengthPlies)
        restore(MaxDrawPercentPerBatch.self, saved: rs.maxDrawPercentPerBatch, into: \.maxDrawPercentPerBatch)
        restore(ReplayBufferStratifyByMaterial.self, saved: rs.replayBufferStratifyByMaterial, into: \.replayBufferStratifyByMaterial)
        restore(SelfPlayDrawKeepFraction.self, saved: rs.selfPlayDrawKeepFraction, into: \.selfPlayDrawKeepFraction)
        restore(SelfPlayMaxPliesPerGame.self, saved: rs.maxPliesPerGame, into: \.selfPlayMaxPliesPerGame)
        restore(DrawWatchPDrawThreshold.self, saved: rs.drawWatchPDrawThreshold, into: \.drawWatchPDrawThreshold)
        restore(DrawWatchTerminateGames.self, saved: rs.drawWatchTerminateGames, into: \.drawWatchTerminateGames)
        restore(DrawWatchStreakLength.self, saved: rs.drawWatchStreakLength, into: \.drawWatchStreakLength)
        restore(SqrtBatchScalingLR.self, saved: rs.sqrtBatchScalingForLR, into: \.sqrtBatchScalingLR)
        restoreNegativeAdvantagePolicyLoss(from: rs, acceptedReplacements: acceptedReplacements)
        // Engram table treatment: a session written before these existed
        // trained no Engram tables, so their pre-feature values (multiplier
        // 1, decay off) are what it ran with.
        restore(EngramTableLRMultiplier.self, saved: rs.engramTableLRMultiplier, into: \.engramTableLRMultiplier)
        restore(EngramTableWeightDecay.self, saved: rs.engramTableWeightDecay, into: \.engramTableWeightDecay)
        // A session written before the projection decay settings decayed
        // both projections (pre-feature `true`).
        restore(EngramValueProjectionWeightDecay.self, saved: rs.engramValueProjectionWeightDecay,
                into: \.engramValueProjectionWeightDecay)
        restore(EngramKeyProjectionWeightDecay.self, saved: rs.engramKeyProjectionWeightDecay,
                into: \.engramKeyProjectionWeightDecay)
        restoreEngramTableOptimizer(from: rs, acceptedReplacements: acceptedReplacements)
        restore(LRWarmupSteps.self, saved: rs.lrWarmupSteps, into: \.lrWarmupSteps)
        // Run-management knobs that once lived only in app settings.
        restore(ReplayBufferMinPositionsBeforeTraining.self, saved: rs.replayBufferMinPositionsBeforeTraining, into: \.replayBufferMinPositionsBeforeTraining)
        // An unusable interval (not a positive whole-second count an `Int`
        // holds) was reviewed at load; the user accepted the current one.
        if let interval = rs.arenaAutoIntervalSec, !SessionCheckpointState.isUsableArenaAutoInterval(interval) {
            logReplacedAtLoad(
                ArenaAutoIntervalSec.self,
                savedDescription: "\(interval)",
                currentDescription: "\(parameters.arenaAutoIntervalSec)",
                why: "is unusable (must be > 0 and below 2^63 s)")
        } else {
            restore(ArenaAutoIntervalSec.self, saved: rs.arenaAutoIntervalSec, into: \.arenaAutoIntervalSec)
        }
        restore(ArenaConcurrency.self, saved: rs.arenaConcurrency, into: \.arenaConcurrency)
        restore(CandidateProbeIntervalSec.self, saved: rs.candidateProbeIntervalSec, into: \.candidateProbeIntervalSec)
        restore(LegalMassCollapseThreshold.self, saved: rs.legalMassCollapseThreshold, into: \.legalMassCollapseThreshold)
        restore(LegalMassCollapseGraceSeconds.self, saved: rs.legalMassCollapseGraceSeconds, into: \.legalMassCollapseGraceSeconds)
        restore(LegalMassCollapseNoImprovementProbes.self, saved: rs.legalMassCollapseNoImprovementProbes, into: \.legalMassCollapseNoImprovementProbes)
        // Sampling schedules: always present in a session.
        restore(SelfPlayStartTau.self, savedFloat: rs.selfPlayTau.startTau, into: \.selfPlayStartTau)
        restore(SelfPlayTargetTau.self, savedFloat: rs.selfPlayTau.floorTau, into: \.selfPlayTargetTau)
        restore(SelfPlayTauDecayPerPly.self, savedFloat: rs.selfPlayTau.decayPerPly, into: \.selfPlayTauDecayPerPly)
        restore(ArenaStartTau.self, savedFloat: rs.arenaTau.startTau, into: \.arenaStartTau)
        restore(ArenaTargetTau.self, savedFloat: rs.arenaTau.floorTau, into: \.arenaTargetTau)
        restore(ArenaTauDecayPerPly.self, savedFloat: rs.arenaTau.decayPerPly, into: \.arenaTauDecayPerPly)
        // Saved-but-not-applied trio: persisted for the resume
        // sheet, but the resumed run deliberately reads the LIVE
        // TrainingParameters values for these. Surface the saved
        // value alongside the one actually used so a
        // batch/threshold/games divergence between save and
        // resume is never silent. (Via sqrt-batch LR scaling, a
        // batch-size divergence also shifts the effective
        // learning rate.)
        func logResumeUsesCurrent<T: Equatable>(_ id: String, saved: T, current: T) {
            let marker = saved == current ? "matches" : "DIFFERS from"
            log(
                "[RESUME-PARAM] \(id): saved=\(saved) \(marker) current=\(current) — resume uses current (saved value is informational)"
            )
        }
        logResumeUsesCurrent("batch_size", saved: rs.batchSize, current: p.trainingBatchSize)
        logResumeUsesCurrent("promote_threshold", saved: rs.promoteThreshold, current: p.arenaPromoteThreshold)
        logResumeUsesCurrent("arena_games", saved: rs.arenaGames, current: p.arenaGamesPerTournament)
        // The run-seed settings (`random_seed_mode`, `random_seed`) are
        // left alone. A resume does not use them: it continues the saved
        // run's seed together with its streams (the trainer file's
        // lineage record), or, when it cannot, draws a seed for the run —
        // `startRealTraining` decides which, and the resume's
        // `rng_sampler` / `serials` gaps report a seed not continued.
        if let notExact = notExactSummary() {
            log(notExact)
        }
    }

    // MARK: - Policy label-smoothing set restore

    /// Writes a resumed session's policy label-smoothing mode, per-move δ and
    /// per-move cap back onto `TrainingParameters.shared`.
    ///
    /// The three travel as a set. A session missing all three predates the
    /// per-move form and factually trained with fixed-total smoothing, so the
    /// mode resolves to its declared pre-feature value (held for this run)
    /// and δ and the cap — inert under fixed-total — keep the live settings.
    /// A partial set or an unknown mode only reaches here after the user
    /// reviewed it at load time and accepted the current settings in its
    /// place (`invalidSavedSettings`).
    func restorePolicyLabelSmoothingSet(from rs: SessionCheckpointState, acceptedReplacements: Set<String>) {
        let p = parameters
        if acceptedReplacements.contains(SessionCheckpointState.SavedSettingID.policyLabelSmoothing) {
            logReplacedAtLoad(
                PolicyLabelSmoothingModeParameter.self,
                savedDescription: rs.policyLabelSmoothingMode ?? "absent",
                currentDescription: p.policyLabelSmoothingMode.logToken,
                why: "set (mode, per-move δ, cap) is unusable"
            )
            logReplacedAtLoad(
                PolicyLabelSmoothingPerMove.self,
                savedDescription: rs.policyLabelSmoothingPerMove.map { "\($0)" } ?? "absent",
                currentDescription: "\(p.policyLabelSmoothingPerMove)",
                why: "set (mode, per-move δ, cap) is unusable"
            )
            logReplacedAtLoad(
                PolicyLabelSmoothingPerMoveCap.self,
                savedDescription: rs.policyLabelSmoothingPerMoveCap.map { "\($0)" } ?? "absent",
                currentDescription: "\(p.policyLabelSmoothingPerMoveCap)",
                why: "set (mode, per-move δ, cap) is unusable"
            )
            return
        }
        let savedModeRawValue: Int?
        if let token = rs.policyLabelSmoothingMode {
            guard rs.policyLabelSmoothingPerMove != nil, rs.policyLabelSmoothingPerMoveCap != nil else {
                preconditionFailure("session load reviews a partial policy label-smoothing set before resume")
            }
            guard let savedMode = PolicyLabelSmoothingMode(logToken: token) else {
                preconditionFailure("session load reviews an unknown policy_label_smoothing_mode before resume; got \(token)")
            }
            savedModeRawValue = savedMode.rawValue
        } else {
            guard rs.policyLabelSmoothingPerMove == nil, rs.policyLabelSmoothingPerMoveCap == nil else {
                preconditionFailure("session load reviews a partial policy label-smoothing set before resume")
            }
            savedModeRawValue = nil
        }
        restore(
            PolicyLabelSmoothingModeParameter.self,
            saved: savedModeRawValue,
            current: p.policyLabelSmoothingMode.rawValue,
            describe: { PolicyLabelSmoothingMode(persistedRawValue: $0).logToken },
            write: { rawValue, source in
                let mode = PolicyLabelSmoothingMode(persistedRawValue: rawValue)
                switch source {
                case .session:
                    p.policyLabelSmoothingMode = mode
                case .preFeature:
                    p.holdForThisRun(PolicyLabelSmoothingModeParameter.self) { p.policyLabelSmoothingMode = mode }
                case .currentSetting, .notExact:
                    break
                }
            }
        )
        restore(PolicyLabelSmoothingPerMove.self, savedFloat: rs.policyLabelSmoothingPerMove, into: \.policyLabelSmoothingPerMove)
        restore(PolicyLabelSmoothingPerMoveCap.self, savedFloat: rs.policyLabelSmoothingPerMoveCap, into: \.policyLabelSmoothingPerMoveCap)
    }

    // MARK: - Negative-advantage policy loss restore

    /// Writes a resumed session's negative-advantage policy loss back onto
    /// `TrainingParameters.shared`. The session's token was converted from
    /// the previous Bool at decode when the session predates it
    /// (`convertLegacySignedAdvantageComplementCE`); a session with neither
    /// resolves to the declared pre-feature value (`off`, held for this
    /// run). An unknown token reaches here only after the user reviewed it
    /// at load and accepted the current setting in its place.
    /// `engram_table_update` and `engram_table_momentum`, restored as the
    /// pair a trainer is built for. A session written before them trained
    /// dense with table momentum (their pre-feature values). A saved pair
    /// that cannot be resumed (an unknown mode, or touched rows with table
    /// momentum) is reviewed at load (`invalidSavedSettings`); only a
    /// replacement the user accepted reaches here, and keeps the current
    /// settings.
    func restoreEngramTableOptimizer(from rs: SessionCheckpointState, acceptedReplacements: Set<String>) {
        let p = parameters
        if let problem = rs.engramTableOptimizerProblem {
            guard acceptedReplacements.contains(SessionCheckpointState.SavedSettingID.engramTableOptimizer) else {
                preconditionFailure("session load reviews the Engram table settings before resume; got \(problem)")
            }
            logReplacedAtLoad(
                EngramTableUpdateParameter.self,
                savedDescription: rs.engramTableUpdate.map(String.init) ?? "absent",
                currentDescription: p.engramTableUpdate.logToken,
                why: problem)
            logReplacedAtLoad(
                EngramTableMomentum.self,
                savedDescription: rs.engramTableMomentum.map(String.init) ?? "absent",
                currentDescription: "\(p.engramTableMomentum)",
                why: problem)
            return
        }
        // The pair resolves as a unit (owner rule: a trainer is built for
        // both, and touched rows requires momentum off). Each key resolves as
        // usual — the session's value, or its pre-feature value (dense, on)
        // when absent — and `engramTableOptimizerProblem` has already checked
        // the resolved pair. When the session states both, both are restored
        // as the session's settings. When it states only one (a partial or
        // hand-edited file), the resolved pair is held for this run, neither
        // key written to the settings: writing one would leave the user's
        // other key beside it, and after the run's holds are released that
        // can be a pair no trainer can be built for (touched rows with
        // momentum on), which would refuse the next fresh start.
        let holdPair = rs.engramTableUpdate == nil || rs.engramTableMomentum == nil
        // Written in the order that never holds touched rows with momentum
        // on, even between the two writes: momentum first when the session
        // trains touched rows, the update first otherwise.
        let momentumFirst = rs.engramTableUpdate == EngramTableUpdate.touchedRows.rawValue
        let restoreUpdate = { [self] in
        _ = restore(
            EngramTableUpdateParameter.self,
            saved: rs.engramTableUpdate,
            current: p.engramTableUpdate.rawValue,
            describe: { EngramTableUpdate(persistedRawValue: $0).logToken },
            write: { rawValue, source in
                let mode = EngramTableUpdate(persistedRawValue: rawValue)
                switch source {
                case .session where !holdPair:
                    p.engramTableUpdate = mode
                case .session, .preFeature:
                    p.holdForThisRun(EngramTableUpdateParameter.self) { p.engramTableUpdate = mode }
                case .currentSetting, .notExact:
                    break
                }
            }
        )
        }
        let restoreMomentum = { [self] in
        _ = restore(
            EngramTableMomentum.self,
            saved: rs.engramTableMomentum,
            current: p.engramTableMomentum,
            describe: { "\($0)" },
            write: { momentum, source in
                switch source {
                case .session where !holdPair:
                    p.restoreFromSession(EngramTableMomentum.self, momentum, into: \.engramTableMomentum)
                case .session, .preFeature:
                    p.holdForThisRun(EngramTableMomentum.self, momentum, into: \.engramTableMomentum)
                case .currentSetting, .notExact:
                    break
                }
            }
        )
        }
        if momentumFirst {
            restoreMomentum()
            restoreUpdate()
        } else {
            restoreUpdate()
            restoreMomentum()
        }
    }

    func restoreNegativeAdvantagePolicyLoss(from rs: SessionCheckpointState, acceptedReplacements: Set<String>) {
        let p = parameters
        if acceptedReplacements.contains(SessionCheckpointState.SavedSettingID.negativeAdvantagePolicyLoss) {
            logReplacedAtLoad(
                NegativeAdvantagePolicyLossParameter.self,
                savedDescription: rs.negativeAdvantagePolicyLoss ?? "absent",
                currentDescription: p.negativeAdvantagePolicyLoss.logToken,
                why: "is not a known form"
            )
            return
        }
        let savedRawValue: Int?
        if let token = rs.negativeAdvantagePolicyLoss {
            guard let saved = NegativeAdvantagePolicyLoss(logToken: token) else {
                preconditionFailure("session load reviews an unknown negative_advantage_policy_loss before resume; got \(token)")
            }
            savedRawValue = saved.rawValue
        } else {
            savedRawValue = nil
        }
        restore(
            NegativeAdvantagePolicyLossParameter.self,
            saved: savedRawValue,
            current: p.negativeAdvantagePolicyLoss.rawValue,
            describe: { NegativeAdvantagePolicyLoss(persistedRawValue: $0).logToken },
            write: { rawValue, source in
                let form = NegativeAdvantagePolicyLoss(persistedRawValue: rawValue)
                switch source {
                case .session:
                    p.negativeAdvantagePolicyLoss = form
                case .preFeature:
                    p.holdForThisRun(NegativeAdvantagePolicyLossParameter.self) { p.negativeAdvantagePolicyLoss = form }
                case .currentSetting, .notExact:
                    break
                }
            }
        )
    }

    // MARK: - Arena promotion criterion restore

    /// Writes a resumed session's arena promotion criterion and SPRT
    /// hypotheses back onto `TrainingParameters.shared`.
    ///
    /// The seven values are restored as a **set**, resolved once by
    /// `SessionCheckpointState.savedArenaPromotionSet` — the same resolution
    /// the load-time review (`invalidSavedSettings`) applies — and an
    /// incomplete set is never part-applied. A session that stored
    /// `criterion = sprt` but is missing (say) `elo1` would otherwise resume
    /// running a sequential test against whatever hypotheses happen to be in
    /// `UserDefaults` today — a different experiment under the same
    /// session's name; hypotheses saved without a criterion would install a
    /// test nobody validated, which the next SPRT arena would refuse. Such a
    /// set, an unrecognised criterion token (a forward-versioned or
    /// hand-edited file), or hypotheses that fail validation reach here only
    /// after the user reviewed them at load and accepted the current
    /// settings in their place (`acceptedReplacements`).
    ///
    /// A session with none of the seven predates the criterion: the
    /// criterion resolves to its declared pre-feature value (score
    /// threshold, held for this run) and the SPRT hypotheses — inert under
    /// score threshold — keep the live settings.
    func restoreArenaPromotionCriterion(from rs: SessionCheckpointState, acceptedReplacements: Set<String>) {
        let p = parameters
        if acceptedReplacements.contains(SessionCheckpointState.SavedSettingID.arenaPromotionCriterion) {
            logReplacedAtLoad(
                ArenaPromotionCriterionParameter.self,
                savedDescription: rs.arenaPromotionCriterion.map { "\"\($0)\"" } ?? "absent",
                currentDescription: "\(p.arenaPromotionCriterion.logToken) with today's hypotheses",
                why: "set (criterion and SPRT hypotheses) is unusable"
            )
            return
        }
        let describeCriterion: (Int) -> String = { ArenaPromotionCriterion(persistedRawValue: $0).logToken }
        let writeCriterion: (Int, TrainingParameterResolution.Source) -> Void = { rawValue, source in
            let criterion = ArenaPromotionCriterion(persistedRawValue: rawValue)
            switch source {
            case .session:
                p.arenaPromotionCriterion = criterion
            case .preFeature:
                p.holdForThisRun(ArenaPromotionCriterionParameter.self) { p.arenaPromotionCriterion = criterion }
            case .currentSetting, .notExact:
                break
            }
        }

        switch rs.savedArenaPromotionSet {
        case .absent:
            restore(
                ArenaPromotionCriterionParameter.self,
                saved: nil,
                current: p.arenaPromotionCriterion.rawValue,
                describe: describeCriterion,
                write: writeCriterion
            )
            restore(ArenaSPRTElo0.self, saved: nil, into: \.arenaSPRTElo0)
            restore(ArenaSPRTElo1.self, saved: nil, into: \.arenaSPRTElo1)
            restore(ArenaSPRTAlpha.self, saved: nil, into: \.arenaSPRTAlpha)
            restore(ArenaSPRTBeta.self, saved: nil, into: \.arenaSPRTBeta)
            restore(ArenaSPRTMinGames.self, saved: nil, into: \.arenaSPRTMinGames)
            restore(ArenaSPRTMaxGames.self, saved: nil, into: \.arenaSPRTMaxGames)
        case .valid(let criterion, let sprt):
            restore(
                ArenaPromotionCriterionParameter.self,
                saved: criterion.rawValue,
                current: p.arenaPromotionCriterion.rawValue,
                describe: describeCriterion,
                write: writeCriterion
            )
            restore(ArenaSPRTElo0.self, saved: sprt.elo0, into: \.arenaSPRTElo0)
            restore(ArenaSPRTElo1.self, saved: sprt.elo1, into: \.arenaSPRTElo1)
            restore(ArenaSPRTAlpha.self, saved: sprt.alpha, into: \.arenaSPRTAlpha)
            restore(ArenaSPRTBeta.self, saved: sprt.beta, into: \.arenaSPRTBeta)
            restore(ArenaSPRTMinGames.self, saved: sprt.minGames, into: \.arenaSPRTMinGames)
            restore(ArenaSPRTMaxGames.self, saved: sprt.maxGames, into: \.arenaSPRTMaxGames)
        case .invalid(let problem):
            preconditionFailure("session load reviews an unusable arena promotion set before resume; got: \(problem)")
        }
    }

    /// The training-health action settings, one per rule. Saved as action names; a
    /// name that is not a known action is a load-time finding
    /// (`invalidSavedSettings`), so by the time this runs every saved name
    /// is valid unless the user accepted replacing the set with the current
    /// actions. Operational knobs: a session that predates them keeps the
    /// live settings (`absentValue: .currentSetting`).
    func restoreTrainingHealthActions(from rs: SessionCheckpointState, acceptedReplacements: Set<String>) {
        let replacing = acceptedReplacements.contains(SessionCheckpointState.SavedSettingID.trainingHealthActions)
        for rule in TrainingHealthRule.allCases {
            // One concrete key per rule: the resolver is generic over the key.
            switch rule {
            case .nonFinite:
                restoreTrainingHealthAction(TrainingHealthActionNonFinite.self, rule: rule, from: rs, replacing: replacing)
            case .deadChannels:
                restoreTrainingHealthAction(TrainingHealthActionDeadChannels.self, rule: rule, from: rs, replacing: replacing)
            case .valueFC1ZeroVelocity:
                restoreTrainingHealthAction(TrainingHealthActionValueFC1ZeroVelocity.self, rule: rule, from: rs, replacing: replacing)
            case .illegalMass:
                restoreTrainingHealthAction(TrainingHealthActionIllegalMass.self, rule: rule, from: rs, replacing: replacing)
            case .gradientCollapse:
                restoreTrainingHealthAction(TrainingHealthActionGradientCollapse.self, rule: rule, from: rs, replacing: replacing)
            case .lossSpike:
                restoreTrainingHealthAction(TrainingHealthActionLossSpike.self, rule: rule, from: rs, replacing: replacing)
            case .policyOffsetDrift:
                restoreTrainingHealthAction(TrainingHealthActionPolicyOffsetDrift.self, rule: rule, from: rs, replacing: replacing)
            case .batchNormRunningVarianceRunaway:
                restoreTrainingHealthAction(TrainingHealthActionBatchNormRunningVarianceRunaway.self, rule: rule, from: rs, replacing: replacing)
            case .gradientSpike:
                restoreTrainingHealthAction(TrainingHealthActionGradientSpike.self, rule: rule, from: rs, replacing: replacing)
            case .divergence:
                restoreTrainingHealthAction(TrainingHealthActionDivergence.self, rule: rule, from: rs, replacing: replacing)
            case .valueSaturation:
                restoreTrainingHealthAction(TrainingHealthActionValueSaturation.self, rule: rule, from: rs, replacing: replacing)
            case .valueDrawSaturation:
                restoreTrainingHealthAction(TrainingHealthActionValueDrawSaturation.self, rule: rule, from: rs, replacing: replacing)
            case .legalMassStall:
                restoreTrainingHealthAction(TrainingHealthActionLegalMassStall.self, rule: rule, from: rs, replacing: replacing)
            case .batchNormRunningVarianceJump:
                restoreTrainingHealthAction(
                    TrainingHealthActionBatchNormRunningVarianceJump.self, rule: rule, from: rs, replacing: replacing)
            case .engramMemoryIgnored:
                restoreTrainingHealthAction(TrainingHealthActionEngramMemoryIgnored.self, rule: rule, from: rs, replacing: replacing)
            case .engramMemoryDominant:
                restoreTrainingHealthAction(TrainingHealthActionEngramMemoryDominant.self, rule: rule, from: rs, replacing: replacing)
            case .engramTableRunaway:
                restoreTrainingHealthAction(TrainingHealthActionEngramTableRunaway.self, rule: rule, from: rs, replacing: replacing)
            case .engramGradientDominance:
                restoreTrainingHealthAction(TrainingHealthActionEngramGradientDominance.self, rule: rule, from: rs, replacing: replacing)
            case .engramIndexAnomaly:
                restoreTrainingHealthAction(TrainingHealthActionEngramIndexAnomaly.self, rule: rule, from: rs, replacing: replacing)
            }
        }
    }

    private func restoreTrainingHealthAction<K: TrainingParameterKey>(
        _ key: K.Type,
        rule: TrainingHealthRule,
        from rs: SessionCheckpointState,
        replacing: Bool
    ) where K.Value == Int {
        let p = parameters
        let keyPath = TrainingParameters.trainingHealthActionKeyPath(for: rule)
        let savedName = rs[savedTrainingHealthActionFor: rule]
        if replacing {
            logReplacedAtLoad(
                K.self,
                savedDescription: savedName.map { "\"\($0)\"" } ?? "absent",
                currentDescription: p[keyPath: keyPath].name,
                why: "set (training-health actions) is unusable")
            return
        }
        let savedRaw: Int?
        if let savedName {
            do {
                savedRaw = try TrainingHealthAction(name: savedName).rawValue
            } catch {
                preconditionFailure("session load reviews unusable training-health actions before resume; got: \(error)")
            }
        } else {
            savedRaw = nil
        }
        restore(
            K.self,
            saved: savedRaw,
            current: p[keyPath: keyPath].rawValue,
            describe: { TrainingHealthAction(persistedRawValue: $0).name },
            write: { rawValue, source in
                let action = TrainingHealthAction(persistedRawValue: rawValue)
                switch source {
                case .session:
                    p[keyPath: keyPath] = action
                case .preFeature:
                    p.holdForThisRun(K.self) { p[keyPath: keyPath] = action }
                case .currentSetting, .notExact:
                    break
                }
            })
    }
}
