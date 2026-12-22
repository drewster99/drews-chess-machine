import SwiftUI
import OSLog

/// `SessionController`'s Play-and-Train orchestration — split out of
/// `SessionController.swift` (which had grown past ~6k lines) so the self-play
/// + training + arena-coordination `TaskGroup` (`startRealTraining`, ~2,100
/// lines) and `stopRealTraining` live in their own file. All state these touch
/// is `var` (internal) on `SessionController`, so an extension here has full
/// access without any access-level changes.
extension SessionController {

    // MARK: - Real (self-play) training run (Stage 4o)

    /// Kick off real-data training in parallel mode: self-play, training,
    /// and arena coordination run as three independent tasks inside a
    /// `TaskGroup`, sharing state only through the lock-protected
    /// replay buffer, stats boxes, pause gates, and arena-trigger box.
    /// Self-play plays one game at a time on the champion network and
    /// streams labeled positions into the replay buffer. Training runs
    /// a tight-loop SGD on the trainer network, sampling the buffer
    /// for each batch. The arena coordinator sleeps until triggered
    /// (either by the configurable auto-fire interval or by the Run
    /// Arena button), then runs the configured number of games between
    /// the candidate inference network and a fourth "arena champion"
    /// network — both snapshots taken
    /// under brief per-worker pauses so game play and training never
    /// actually stop, even during a tournament.
    ///
    /// `mode` picks how in-memory state from a prior Stop is handled:
    /// see `TrainingStartMode` for the four cases.
    func startRealTraining(mode: TrainingStartMode = .freshOrFromLoadedSession) {
        SessionLogger.shared.log("[BUTTON] Play and Train")
        // Weights a GPU fault may have damaged are never trained on or saved
        // (GPU fault forensics plan, A5); a start that replaces them clears
        // the taint. A fault recorded after Stop from the stopped run's last
        // seconds taints its trainer first.
        absorbStoppedRunGPUFault()
        if let refusal = gpuFaultStartRefusal(mode: mode) {
            let message = "Play and Train not started: \(refusal)"
            SessionLogger.shared.log("[GPU-FAULT] \(message)")
            checkpoint?.setCheckpointStatus(message, kind: .error)
            return
        }
        // A run that does not continue the stopped one starts from the
        // user's settings: values an earlier resume held for its run only
        // (pre-feature values, out-of-range session values) are put back
        // first. A resume below holds its own again. Continue after Stop is
        // the same run and keeps them.
        if mode != .continueAfterStop {
            do {
                let released = try TrainingParameters.shared.releaseRunHolds()
                if !released.isEmpty {
                    let values = released.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value.displayText)" }
                    SessionLogger.shared.log("[PARAM] values held for the previous resumed run released for this run: "
                        + values.joined(separator: " "))
                }
            } catch {
                let message = "Play and Train not started: could not restore the settings an earlier resumed run held for itself (\(error.localizedDescription))"
                SessionLogger.shared.log("[PARAM] \(message)")
                checkpoint?.setCheckpointStatus(message, kind: .error)
                return
            }
        }
        // The saved auto-computed replay-ratio delay (O-20): read before
        // anything starts, so a stored value of the wrong type refuses the
        // start visibly instead of being coerced or treated as absent.
        var savedAutoDelayMs: Int?
        do {
            savedAutoDelayMs = try savedAutoComputedDelayMs()
        } catch {
            let message = "Play and Train not started: \(error.localizedDescription)"
            SessionLogger.shared.log("[PARAM] \(error.localizedDescription)")
            checkpoint?.setCheckpointStatus(message, kind: .error)
            return
        }
        // Begin a new training segment for cumulative wall-time
        // tracking. Closed via `closeActiveTrainingSegment` on Stop or
        // at save time. Don't try to open one if the previous Stop
        // didn't actually close (defensive — `closeActiveTrainingSegment`
        // is idempotent on nil but we want the log line to be clean).
        if checkpoint?.activeSegmentStart != nil {
            checkpoint?.closeActiveTrainingSegment(reason: "restart-without-stop")
        }
        checkpoint?.beginActiveTrainingSegment()
        precondition(
            UpperContentView.absoluteMaxSelfPlayWorkers >= 1,
            "absoluteMaxSelfPlayWorkers must be >= 1; got \(UpperContentView.absoluteMaxSelfPlayWorkers)"
        )
        guard let trainer = ensureTrainer(), let network else { return }
        let gameWatcher = gameWatcherProvider()
        onResetBoardDisplay()
        trainingAlarm?.clear()
        trainingAlarm?.resetStreaks()

        // `continueMode` controls whether we preserve in-memory state
        // from a prior Stop. When true: reuse replay buffer, stats
        // boxes, session ID, tournament history, chart samples, and
        // trainer weights. The only fresh objects are the transient
        // per-task gates and live schedule boxes (those get cancelled
        // with the task on Stop, so they don't survive).
        let continueMode = (mode == .continueAfterStop)
        if !continueMode {
            onClearTrainingDisplay()
        }

        let box: TrainingLiveStatsBox
        if continueMode, let existing = trainingBox {
            box = existing
        } else {
            let fresh = TrainingLiveStatsBox(rollingWindow: SessionController.rollingLossWindow)
            if let rs = pendingLoadedSession?.state {
                var seeded = TrainingRunStats()
                seeded.steps = rs.trainingSteps
                fresh.seed(seeded)
            }
            trainingBox = fresh
            realRollingPolicyLoss = nil
            realRollingValueLoss = nil
            box = fresh
        }
        // Seed counters from the loaded session if resuming, or
        // start fresh. This covers the stats box (game/move/result
        // counters), training step count, tournament history, and
        // worker count. In `.continueAfterStop` the trainer's
        // hyperparameters and `trainingStats` stay untouched — the
        // user wants to pick up exactly where they left off.
        let resumeState = pendingLoadedSession?.state
        if !continueMode {
            if let rs = resumeState {
                // Every saved training parameter goes through one resolver
                // (`SessionParameterResume.applyGuiSession`). The trainer is
                // then configured from the resulting settings through the
                // same `TrainerHyperparameters` path a fresh start uses. The
                // trainer's completed-step clock is restored later, with its
                // weights and velocity, by `restoreExactly` (after
                // `resetNetwork(initialization:)`, which zeroes it).
                let p = TrainingParameters.shared
                let resume = SessionParameterResume(parameters: p, log: { SessionLogger.shared.log($0) })
                resume.applyGuiSession(rs, acceptedReplacements: pendingLoadedSessionAcceptedReplacements)
            }
            // Fresh start or resume: every trainer-level parameter from the
            // live singleton, through the same path the CLI runners use.
            // `validated` refuses a relative-cap pair with W > N; the start
            // stops and says why instead of configuring the trainer with it.
            do {
                try TrainerHyperparameters.validatedForPlayAndTrain(TrainingParameters.shared.snapshot()).apply(to: trainer)
            } catch {
                trainingError = "Training parameters refused: \(error.localizedDescription)"
                SessionLogger.shared.log("[PARAM] Play-and-Train start refused: \(error.localizedDescription)")
                return
            }
            var initialTrainingStats = TrainingRunStats()
            if let rs = resumeState {
                initialTrainingStats.steps = rs.trainingSteps
            }
            trainingStats = initialTrainingStats
        }
        // The relative gradient cap this run starts with (every start,
        // including a continue after Stop); edits during the run are logged
        // as `[PARAM]` lines by the settings popover.
        SessionLogger.shared.log(RelativeGradientCapLogFormat.configLine(
            trainer.relativeGradientCap, hardMax: trainer.gradClipMaxNorm))
        // Snap the live N into the [1, absoluteMaxSelfPlayWorkers] range,
        // after a resume restored the session's worker count, so the run's
        // worker-count box and board mode start from the count it runs
        // with. The Stepper enforces this for user input but
        // `TrainingParameters.shared.selfPlayConcurrency` is centrally
        // managed so the value could in principle be edited elsewhere.
        let initialWorkerCount = max(1, min(UpperContentView.absoluteMaxSelfPlayWorkers, TrainingParameters.shared.selfPlayConcurrency))
        if initialWorkerCount != TrainingParameters.shared.selfPlayConcurrency {
            TrainingParameters.shared.selfPlayConcurrency = initialWorkerCount
        }
        // The run's master seed. A continue after Stop goes on with the same
        // run, so it keeps the seed and the game serials; anything else starts
        // a run and resolves it here.
        let runSeed: RunRandomSeed
        let gameSerials: GameSerialCounter
        // A resumed session whose record carries the run's streams continues
        // that run: its seed, game serials, arena count, sampler and dropout
        // stream positions (determinism plan P9).
        var resumedRunStreams: LineageRecord.RunStreams? = nil
        if continueMode, let existingSeed = runRandomSeed, let existingSerials = selfPlayGameSerials {
            runSeed = existingSeed
            gameSerials = existingSerials
            runSeedStartKind = .continued
            SessionLogger.shared.log("[RUN-SEED] continuing seed=\(runSeed.masterSeed) (next self-play game serial \(gameSerials.nextSerial), arenas started \(arenasStartedThisRun))")
        } else if let streams = pendingLoadedSession.flatMap(Self.resumableRunStreams(of:)),
                  let nextSerial = streams.nextGameSerial, let arenasStarted = streams.arenasStarted,
                  let inherited = Self.inheritedRunSeed(streams: streams, commandLineSeed: commandLineSeed) {
            runSeed = inherited
            gameSerials = GameSerialCounter(firstSerial: nextSerial)
            runSeedStartKind = .resolvedOrInherited
            runRandomSeed = runSeed
            selfPlayGameSerials = gameSerials
            arenasStartedThisRun = arenasStarted
            resumedRunStreams = streams
            for line in runSeed.parameterNotes { SessionLogger.shared.log(line) }
            SessionLogger.shared.log("[RESUME] rng: run seed, game serials (next \(nextSerial)) and arena count (\(arenasStarted)) continue the saved run")
        } else {
            let p = TrainingParameters.shared
            // A resumed session whose run is not continued (it predates the
            // recorded streams, `--seed` names another seed, or its streams
            // were named under another derivation) runs on a drawn seed, as
            // a session saved before seeding did: the configured seed would
            // replay a different run's first game streams under this run's
            // name. `--seed` still wins inside `resolve`. The resume reports
            // `rng_sampler` / `serials` NOT EXACT.
            let resumingWithoutItsRun = resumeState != nil && !continueMode
            if resumingWithoutItsRun {
                if let commandLineSeed {
                    SessionLogger.shared.log("[RESUME] rng: the saved run's seed is not continued; --seed \(commandLineSeed) seeds this run")
                } else {
                    SessionLogger.shared.log("[RESUME] rng: the saved run's seed is not continued; a seed is drawn for this run")
                }
            }
            runSeed = freshStartRunSeed(resumingWithoutItsRun: resumingWithoutItsRun, settings: p)
            gameSerials = GameSerialCounter(firstSerial: 0)
            runRandomSeed = runSeed
            selfPlayGameSerials = gameSerials
            arenasStartedThisRun = 0
            runSeedStartKind = .resolvedOrInherited
            for line in runSeed.parameterNotes { SessionLogger.shared.log(line) }
        }
        let buffer: ReplayBuffer
        if continueMode, let existing = replayBuffer {
            buffer = existing
        } else {
            // The buffer is keyed off the champion network's input encoding
            // so it derives both the stored single-frame stride and the
            // reconstructed full-stack stride. For a history encoding
            // (full10ply200) it stores one mover-relative frame per ply and
            // reconstructs the stacked network input at sample time; for
            // single-frame encodings stored == reconstructed.
            buffer = ReplayBuffer(
                capacity: TrainingParameters.shared.replayBufferCapacity,
                inputEncoding: network.inputEncoding,
                sampler: runSeed.streams.generator(.sampler))
            if let resumedRunStreams {
                // Restoring the buffer's contents later leaves the sampler
                // alone, so its saved position holds from here.
                buffer.restoreSamplerState(resumedRunStreams.samplerState)
                SessionLogger.shared.log("[RESUME] rng: sampler=restored")
            }
        }
        // The batch size, pre-train fill and capacity this run trains under,
        // from here until the next start — every reader below and every
        // record of the run takes them from this capture, never from the
        // settings, which the popover may change during the run. Taken before
        // the buffer is installed, so a start that fails puts the replaced
        // buffer back with the replaced capture.
        let runCapture = beginRunStartCapture(buffer: buffer)
        replayBuffer = buffer
        // Seed the buffer's per-batch sampling constraints from the
        // current parameters. Subsequent updates come reactively from
        // `ControlSideEffectsProbe.onChange(of: trainingParams.X)` —
        // not from the heartbeat.
        buffer.setSamplingConstraints(ReplayBuffer.SamplingConstraints.fromCurrentParameters())
        // Game-run mode is meaningless with N > 1 self-play workers
        // (the live board hides itself behind a "N concurrent games"
        // overlay) and the Game-run / Candidate-test picker is hidden
        // in that case anyway. Default the mode to Candidate test in
        // multi-worker sessions so the user gets a usable left-side
        // panel out of the gate; single-worker sessions keep the
        // historical Game-run default.
        playAndTrainBoardMode = TrainingParameters.shared.selfPlayConcurrency > 1 ? .candidateTest : .gameRun
        probeNetworkTarget = .candidate
        candidateProbeDirty = false
        lastCandidateProbeTime = .distantPast
        candidateProbeCount = 0
        // The Training and Arena popovers' edit fields are owned by
        // `trainingSettingsPopover` / `arenaSettingsPopover` and re-seed
        // themselves from `trainingParams` each time the popover
        // opens (its `onAppear`), so there's nothing to re-seed here.
        if continueMode {
            // Preserve `checkpoint?.completedTrainingSegments` and
            // `tournamentHistory` as they stood at Stop. The new
            // training segment has already been opened by
            // `beginActiveTrainingSegment` above.
        } else if let rs = resumeState {
            // Hydrate prior training segments so cumulative wall-time
            // and run-count metrics carry across save/load. Missing
            // (older session files) → empty array, which means this
            // becomes the first segment in the session's history.
            checkpoint?.completedTrainingSegments = rs.trainingSegments ?? []
            tournamentHistory = rs.arenaHistory.map { entry in
                // Legacy session files don't store `gamesPlayed` —
                // reconstruct it from the W/L/D totals (same identity
                // the driver uses when building the live record).
                // Legacy files also don't store `promotionKind` — the
                // manual Promote button didn't exist then, so treat
                // any recorded promotion as automatic.
                let gp = entry.gamesPlayed
                ?? (entry.candidateWins + entry.championWins + entry.draws)
                let kind: PromotionKind?
                if entry.promoted {
                    if let raw = entry.promotionKind,
                       let parsed = PromotionKind(rawValue: raw) {
                        kind = parsed
                    } else {
                        kind = .automatic
                    }
                } else {
                    kind = nil
                }
                var rec = TournamentRecord(
                    finishedAtStep: entry.finishedAtStep,
                    finishedAt: entry.finishedAtUnix.map {
                        Date(timeIntervalSince1970: TimeInterval($0))
                    },
                    candidateID: entry.candidateID.map { ModelID(value: $0) },
                    championID: entry.championID.map { ModelID(value: $0) },
                    gamesPlayed: gp,
                    candidateWins: entry.candidateWins,
                    championWins: entry.championWins,
                    draws: entry.draws,
                    score: entry.score,
                    promoted: entry.promoted,
                    promotionKind: kind,
                    promotedID: entry.promotedID.map { ModelID(value: $0) },
                    durationSec: entry.durationSec,
                    candidateWinsAsWhite: entry.candidateWinsAsWhite ?? 0,
                    candidateWinsAsBlack: entry.candidateWinsAsBlack ?? 0,
                    candidateLossesAsWhite: entry.candidateLossesAsWhite ?? 0,
                    candidateLossesAsBlack: entry.candidateLossesAsBlack ?? 0,
                    candidateDrawsAsWhite: entry.candidateDrawsAsWhite ?? 0,
                    candidateDrawsAsBlack: entry.candidateDrawsAsBlack ?? 0
                )
                rec.extendedSummary = entry.extendedSummary
                // Every session file written before SPRT existed ran the
                // score threshold, so a missing token is `.scoreThreshold`
                // rather than "unknown". An unrecognised token is a forward-
                // versioned or hand-edited file: leave the criterion nil so
                // the history row says "unknown" instead of asserting a rule
                // the arena may not have used.
                if let token = entry.promotionCriterion {
                    // Unrecognised token = forward-versioned or hand-edited
                    // file. Leave it nil so the row reads "unknown" rather
                    // than asserting a rule the arena may not have used.
                    rec.promotionCriterion = ArenaPromotionCriterion.allCases
                        .first { $0.logToken == token }
                } else {
                    rec.promotionCriterion = .scoreThreshold
                }
                rec.sprtVerdict = entry.sprt?.verdict()
                rec.sprtGamesFinishedAtDecision = entry.validSPRTGamesFinishedAtDecision(
                    verdict: rec.sprtVerdict, gamesPlayed: gp)
                return rec
            }
        } else {
            // Fresh session (first Start of the launch, or one of
            // the new-session modes from the Start dialog). Clear
            // both the arena history and the training-segment
            // wall-time history — "new session" means fresh
            // counters. Pre-existing first-launch behavior left
            // `checkpoint?.completedTrainingSegments` alone (benign, since it
            // was already empty at first launch), but after a
            // Stop→"New session" pick the old value would bleed
            // through, so normalize to "always fresh" here.
            tournamentHistory = []
            checkpoint?.completedTrainingSegments = []
        }
        tournamentProgress = nil
        let tBox = TournamentLiveBox()
        tournamentBox = tBox
        let pStatsBox: ParallelWorkerStatsBox
        if continueMode, let existing = parallelWorkerStatsBox {
            pStatsBox = existing
            // continueMode preserves the prior box's sessionStart, so
            // the segment baseline must stay where it was — don't
            // reset it here, otherwise the very next Stop/Start cycle
            // would re-zero a still-open segment's rate.
        } else if let rs = resumeState {
            // Resumed session: trainer was seeded with `rs.trainingSteps`
            // (see `liveStatsBox.seed(seeded)` in `runRealTraining`),
            // so the rate numerator must subtract that as the
            // segment-start baseline to express this-segment steps
            // over this-segment wall time.
            checkpoint?.trainingStepsAtSegmentStart = rs.trainingSteps
            pStatsBox = ParallelWorkerStatsBox(
                sessionStart: Date(),
                totalGames: rs.selfPlayGames,
                totalMoves: rs.selfPlayMoves,
                totalGameWallMs: rs.totalGameWallMs ?? 0,
                whiteCheckmates: rs.whiteCheckmates ?? 0,
                blackCheckmates: rs.blackCheckmates ?? 0,
                stalemates: rs.stalemates ?? 0,
                fiftyMoveDraws: rs.fiftyMoveDraws ?? 0,
                threefoldRepetitionDraws: rs.threefoldRepetitionDraws ?? 0,
                insufficientMaterialDraws: rs.insufficientMaterialDraws ?? 0,
                maxPliesDropped: rs.maxPliesDropped,
                trainingSteps: rs.trainingSteps,
                emittedGames: rs.emittedGames,
                emittedPositions: rs.emittedPositions,
                emittedWhiteCheckmates: rs.emittedWhiteCheckmates,
                emittedBlackCheckmates: rs.emittedBlackCheckmates,
                emittedStalemates: rs.emittedStalemates,
                emittedFiftyMoveDraws: rs.emittedFiftyMoveDraws,
                emittedThreefoldRepetitionDraws: rs.emittedThreefoldRepetitionDraws,
                emittedInsufficientMaterialDraws: rs.emittedInsufficientMaterialDraws
            )
            // The run-throughput knobs (workers, the two delays, the
            // replay-ratio target and auto-adjust) were restored with the
            // other parameters (`SessionParameterResume.applyGuiSession`).
            // The replay-ratio controller's last computed delay is
            // controller state, not a parameter.
            if let autoDelay = rs.lastAutoComputedDelayMs {
                SessionLogger.shared.log(
                    "[RESUME-PARAM] last_auto_computed_delay_ms: \(savedAutoDelayMs.map(String.init) ?? "none") -> \(autoDelay) (from session)"
                )
                setSavedAutoComputedDelayMs(autoDelay)
                savedAutoDelayMs = autoDelay
            }
        } else {
            // Fresh session — no resumed steps to subtract.
            checkpoint?.trainingStepsAtSegmentStart = 0
            pStatsBox = ParallelWorkerStatsBox(sessionStart: Date())
        }
        foldLineageFedCounts()
        parallelWorkerStatsBox = pStatsBox
        parallelStats = pStatsBox.snapshot()
        let spDiversityTracker: GameDiversityTracker
        if continueMode, let existing = selfPlayDiversityTracker {
            spDiversityTracker = existing
        } else {
            spDiversityTracker = GameDiversityTracker(windowSize: 200)
            selfPlayDiversityTracker = spDiversityTracker
            chartCoordinator?.setDiversityHistogramBars([])
            // A resumed session continues its rolling observability state:
            // the diversity window and the alarm streaks (C1 #18, #20). The
            // replay-ratio controller's rate windows are wall-clock
            // measurements of this machine and refill within a minute; its
            // step delay starts from `last_auto_computed_delay_ms` (C1 #12).
            if let loaded = pendingLoadedSession {
                if let window = loaded.state.selfPlayDiversityWindow {
                    spDiversityTracker.restore(windowSequences: window)
                    SessionLogger.shared.log("[RESUME] diversity window: \(window.count) games restored")
                } else {
                    SessionLogger.shared.log("[RESUME] diversity window starts empty: the session did not record it")
                }
                if let streaks = loaded.state.trainingAlarmStreaks {
                    trainingAlarm?.restore(streaks: streaks)
                    SessionLogger.shared.log("[RESUME] alarm streaks restored")
                } else {
                    SessionLogger.shared.log("[RESUME] alarm streaks start at zero: the session did not record them")
                }
                SessionLogger.shared.log("[RESUME] replay-ratio controller: rate windows restart (wall-clock measurements); the step delay starts from the saved last_auto_computed_delay_ms")
            }
        }
        // The legal-mass-collapse detector's window and grace anchor follow
        // the same lifetime as the diversity tracker: kept across a
        // stop-and-continue, continued from a resumed session (C1 #20).
        let collapseDetector: LegalMassCollapseDetectorBox
        if continueMode, let existing = legalMassCollapseDetector {
            collapseDetector = existing
        } else {
            collapseDetector = LegalMassCollapseDetectorBox()
            legalMassCollapseDetector = collapseDetector
            if let loaded = pendingLoadedSession {
                if let saved = loaded.state.legalMassCollapseDetector {
                    collapseDetector.restore(saved)
                    SessionLogger.shared.log(
                        "[RESUME] legal-mass collapse detector: \(saved.legalMassWindow.count) probe(s) restored, "
                        + "grace used \(saved.graceElapsedSec.map { String(format: "%.0fs", $0) } ?? "none (no SGD step observed)")")
                } else {
                    SessionLogger.shared.log("[RESUME] legal-mass collapse detector starts fresh: the session did not record it")
                }
            }
        }
        let drawWatch: DrawWatchTracker
        if continueMode, let existing = drawWatchTracker {
            drawWatch = existing
        } else {
            drawWatch = DrawWatchTracker()
            drawWatchTracker = drawWatch
            drawWatchSnapshot = nil
        }
        if !continueMode {
            // Fresh session — wipe every chart-layer field back to a
            // zero state so the new session's chart starts at t=0
            // and doesn't show a visible "step" from the previous
            // session's trailing values.
            chartCoordinator?.reset()
            // Resume path: if a session is being restored AND it was
            // saved with chart-companion files, decode them here on
            // the main actor and seed the chart coordinator. The
            // JSON decode takes ~1-2 s on a 24h session — acceptable
            // as a one-time resume cost, on the same order as the
            // replay-buffer restore that already runs at this point.
            // A decode failure logs a warning and skips the restore;
            // the rest of the session-resume flow continues so a
            // corrupt chart file never blocks the (more important)
            // network/replay-buffer load.
            if let chartURLs = pendingLoadedSession?.chartDataURLs {
                seedChartCoordinatorFromLoadedSession(chartURLs: chartURLs)
            }
            // Probe-monitor histories ride inline in session.json (not a
            // companion file like the charts). Restore from the loaded
            // session when present; otherwise clear so a fresh start or
            // an older session shows empty monitors rather than stale
            // in-memory ticks from a previous session this launch. Both
            // branches log so a desync is visible. Appears alongside the
            // chart data when the user presses Continue Training.
            restoreProbeHistoriesForStart(resumeState: pendingLoadedSession?.state)
        }
        // Single self-play gate. `BatchedSelfPlayDriver` is one driver
        // task that ticks K active games against the champion network
        // (one batched `evaluateBatched` per tick), so the arena
        // coordinator pauses exactly one consumer here.
        let selfPlayGate = WorkerPauseGate()
        // Shared current-N holder. Workers poll this to decide
        // whether to play another game or sit in their idle wait.
        // The Stepper writes through it (and to `@State
        // TrainingParameters.shared.selfPlayConcurrency simultaneously). Exposed via
        // so the UI can disable the buttons when the box is gone
        // (between sessions).
        let countBox = WorkerCountBox(initial: initialWorkerCount)
        workerCountBox = countBox
        // Live schedule box, seeded from the current @AppStorage tau
        // values. Edits in the tau text fields push new schedules into
        // this box; the self-play driver's slots read at the top of
        // each new game, so the next game played uses the edited
        // values.
        let spSchedule = buildSelfPlaySchedule()
        let arSchedule = buildArenaSchedule()
        let scheduleBox = SamplingScheduleBox(
            selfPlay: spSchedule,
            arena: arSchedule
        )
        samplingScheduleBox = scheduleBox
        // The controller's starting delay and its source, logged here and
        // recorded in the segment's lineage when the start is noted (B6).
        let initialDelay = ReplayRatioInitialDelay.resolve(
            autoAdjust: TrainingParameters.shared.replayRatioAutoAdjust, savedAutoDelayMs: savedAutoDelayMs,
            trainingStepDelayMs: TrainingParameters.shared.trainingStepDelayMs)
        SessionLogger.shared.log(initialDelay.logLine)
        replayRatioStart = initialDelay
        let ratioController = ReplayRatioController(
            batchSize: runCapture.trainingBatchSize,
            targetRatio: TrainingParameters.shared.replayRatioTarget,
            autoAdjust: TrainingParameters.shared.replayRatioAutoAdjust,
            initialDelayMs: initialDelay.delayMs,
            maxTrainingStepDelayMs: UpperContentView.stepDelayMaxMs,
            maxSelfPlayDelayMs: UpperContentView.selfPlayDelayMaxMs
        )
        // Seed the controller's manual SP-delay slot from the
        // persisted training parameter so a session that starts in
        // manual mode inherits whatever the user last left in the
        // SP-delay stepper, instead of falling back to 0.
        ratioController.manualSelfPlayDelayMs = TrainingParameters.shared.selfPlayDelayMs
        replayRatioController = ratioController
        let trainingGate = WorkerPauseGate()
        let arenaFlag = ArenaActiveFlag()
        arenaActiveFlag = arenaFlag
        // A resumed session continues its arena clock, so the next automatic
        // arena comes due when it would have in the saved run; any other
        // start begins the clock now.
        let triggerBox: ArenaTriggerBox
        if !continueMode, let resumedClock = pendingLoadedSession?.state.arenaSecondsSinceLastArena {
            triggerBox = ArenaTriggerBox(startTime: Date().addingTimeInterval(-resumedClock))
            SessionLogger.shared.log(String(format: "[RESUME] arena clock=%.0fs since the last arena (restored)", resumedClock))
        } else {
            triggerBox = ArenaTriggerBox(startTime: Date())
        }
        arenaTriggerBox = triggerBox
        let overrideBox = ArenaOverrideBox()
        arenaOverrideBox = overrideBox
        isArenaRunning = false
        realTraining = true
        // Clear any suspension from a prior run so this start begins with
        // arenas and the periodic autosave un-gated.
        trainingSuspension = nil
        // This start passed `gpuFaultStartRefusal`, so it replaced a trainer a
        // GPU fault had tainted. The stopped run's faults are now accounted
        // for (absorbed into the taint above, or about a replaced trainer).
        if gpuFaultTaint?.trainer == true {
            clearTrainerGPUFaultTaint()
        }
        stoppedRunFaultWatch = nil
        // Arm the periodic-save scheduler. Always construct a fresh
        // controller on each start — a previous stop will have nil'd it
        // out, and `.continueAfterStop` intentionally resets the
        // next-save deadline to a full interval from now rather than
        // inheriting whatever time was left on the prior arm, since the
        // whole point of the scheduler is "saved within the last
        // interval" and the session was not being saved while stopped.
        // The interval is the live `periodic_autosave_interval_sec`
        // parameter; mid-session changes are reconciled
        // by the heartbeat via `PeriodicSaveController.updateInterval`.
        let controller = PeriodicSaveController(interval: TrainingParameters.shared.periodicAutosaveIntervalSec)
        controller.arm(now: Date())
        periodicSaveController = controller
        periodicSaveLastPollAt = Date()
        periodicSaveInFlight = false
        // The retention side of the autosave policy: whether this run's
        // periodic and promotion saves will prune older automatic saves.
        logAutomaticSavePruningState()

        // Expose the two gates the checkpoint save path needs and
        // anchor the session ID + wall clock. `checkpoint?.currentSessionID`
        // is either a fresh mint or the loaded session's ID when
        // resuming. `checkpoint?.currentSessionStart` is back-dated on
        // resume by the loaded session's `elapsedTrainingSec`, so
        // successive save-resume-save cycles accumulate elapsed
        // time monotonically. This anchor is only read by the
        // save path (`buildCurrentSessionState`) — the parallel
        // worker stats box keeps its own fresh `sessionStart`
        // anchor for rate-display purposes, so games/hr doesn't
        // get polluted by the back-dated hours.
        activeSelfPlayGate = selfPlayGate
        activeTrainingGate = trainingGate
        let selfPlayPauseDrops = SyncBox<DroppedInFlightGames?>(nil)
        activeSelfPlayPauseDrops = selfPlayPauseDrops
        if continueMode {
            // Preserve `checkpoint?.currentSessionID`, `checkpoint?.currentSessionStart`,
            // `replayRatioTarget`, `replayRatioAutoAdjust`, and any
            // trainer-hyperparameter edits the user made between
            // Stop and Start. Nothing to do here.
        } else if let resumed = pendingLoadedSession {
            checkpoint?.currentSessionID = resumed.state.sessionID
            checkpoint?.currentSessionStart = Date().addingTimeInterval(-resumed.state.elapsedTrainingSec)
        } else {
            checkpoint?.currentSessionID = ModelIDMinter.mint().value
            checkpoint?.currentSessionStart = Date()
        }

        // CLI capture mode: allocate the recorder before the
        // training Task starts so every downstream capture site
        // (stats logger, arena, candidate probe) can append to it.
        // Allocation fires when `--train` is on (headless CLI run,
        // with a potential `training_time_limit` that needs a JSON
        // artifact at expiry) OR when `--output <file>` was
        // supplied (user wants artifact regardless of train mode).
        // The recorder is `final class @unchecked Sendable` so we
        // can capture the reference into each child task without
        // wrestling MainActor isolation at each append. Cleared in
        // the teardown block along with the other per-session state.
        let recorder: CliTrainingRecorder?
        if cliResultsOutput != nil || autoTrainOnLaunch {
            let r = CliTrainingRecorder()
            r.setSessionID(checkpoint?.currentSessionID)
            // Declare the run kind here too, not just on the CLI paths: a
            // discriminator only present on some records cannot be used to tell
            // a self-play record from one written before the key existed.
            r.setRunKind(.selfPlay)
            r.setRunRandomSeed(runSeed)
            r.setSamplingConstraints(.fromCurrentParameters(),
                                     batchSize: runCapture.trainingBatchSize)
            recorder = r
            cliRecorder = r
        } else {
            recorder = nil
        }
        let resultsOutput = cliResultsOutput
        let cliTrainingTimeLimitSec = cliConfig?.trainingTimeLimitSec
        let cliTrainingStepLimit = cliConfig?.trainingStepLimit
        let isAutoTrainRun = autoTrainOnLaunch
        let runStart = Date()
        // The single-winner claim shared by every path that ends a
        // `--train` run (see `AutoTrainTermination`): created here, before
        // the early-stop handler below is registered, so an early stop takes
        // the same claim as the deadline, step-limit and collapse paths.
        let autoTrainTermination: AutoTrainTermination? = recorder.map {
            AutoTrainTermination(recorder: $0, resultsOutput: resultsOutput)
        }

        // Training-health monitoring for this start (a new monitor every
        // start, a continue after Stop included). A `--train` run's health
        // stop takes the same termination claim as its other endings; an
        // interactive run suspends training instead.
        let healthMonitor = beginTrainingHealthRun(
            arch: trainer.arch, recorder: recorder,
            autoTrainStop: isAutoTrainRun
                ? autoTrainTermination.map { TrainingHealthAutoTrainStop(termination: $0, runStart: runStart) }
                : nil)
        // Engram's run start (`[ENGRAM] config`, results.json's `engram`
        // block) is begun after the trainer is built for this start's table
        // optimizer, below, so it reports the optimizer the run trains with.
        // GPU faults from this start on stop training (GPU fault forensics
        // plan, A5). A `--train` run records the monitor's availability now,
        // so a run with no fault still says whether faults were watched for.
        let faultWatch = GPUFaultWatch.startForRun()
        gpuFaultWatch = faultWatch
        crashDumpRunBatchSize = runCapture.trainingBatchSize
        gpuFaultRunRecord.value = GPUFaultRunRecord()
        gpuFaultDumpWritten = false
        gpuFaultAutoTrainStop = isAutoTrainRun
            ? autoTrainTermination.map { TrainingHealthAutoTrainStop(termination: $0, runStart: runStart) }
            : nil
        let runRecord = gpuFaultRunRecord
        recorder?.setGPUFaultReportProvider {
            let record = runRecord.value
            return faultWatch.report(stoppedAtTrainerStep: record.stoppedAtTrainerStep, crashDumps: record.crashDumps)
        }
        let healthResolveConfig: @Sendable () async -> TrainingHealthConfig? = { [weak self] in
            await MainActor.run { self?.resolveTrainingHealthConfig() }
        }
        let healthDeliver = makeTrainingHealthDelivery()

        // Self-play corpus recording. Read once at run start (not
        // live-tunable). When enabled, every kept (post-draw-filter) self-play
        // game is tee'd into a standalone game corpus under Corpora/, referenced
        // by id from session.json. nil when off or on a create failure —
        // recording is best-effort and never blocks training.
        let corpusRecorder: CorpusRecorder?
        if TrainingParameters.shared.recordSelfPlayGames {
            do {
                let rec = try CorpusRecorder.create(
                    name: "Self-play \(checkpoint?.currentSessionID ?? "session")",
                    comment: "Recorded by build \(BuildInfo.buildNumber) (\(BuildInfo.gitHash))"
                )
                corpusRecorder = rec
                activeRecordingCorpusID = rec.corpusID
                recorder?.setRecordingCorpusID(rec.corpusID)
                SessionLogger.shared.log("[CORPUS] recording self-play games → corpus \(rec.corpusID)")
            } catch {
                corpusRecorder = nil
                activeRecordingCorpusID = nil
                SessionLogger.shared.log("[CORPUS] failed to create recording corpus: \(error.localizedDescription)")
            }
        } else {
            corpusRecorder = nil
            activeRecordingCorpusID = nil
        }

        // Register the early-stop flush handler so SIGUSR1 / SIGHUP /
        // applicationShouldTerminate can write `result.json` cleanly
        // before exiting. Cleared in the teardown block. The closure
        // captures the run's `AutoTrainTermination` and runStart so the
        // coordinator doesn't need to know about the session's state
        // shape — it just calls the closure with the termination reason.

        // SIGUSR2 "checkpoint + shutdown" handler — registered for EVERY active
        // session (GUI and CLI), unlike the CLI-only earlyStopHandler below.
        // Cleared in the same teardown block. `[weak self]` so a torn-down
        // controller can't be retained by the long-lived coordinator.
        EarlyStopCoordinator.shared.saveSessionHandler = { [weak self] in
            self?.handleSaveSessionFromSignal()
        }

        if let autoTrainTermination {
            EarlyStopCoordinator.shared.earlyStopHandler = { reason in
                // Another path (deadline, step limit, collapse) already
                // holds the claim and is writing the results; it exits the
                // process itself.
                guard autoTrainTermination.claim() else {
                    SessionLogger.shared.log(
                        "[APP] --train: early-stop on \(reason.rawValue) left to the termination already writing the results"
                    )
                    return
                }
                autoTrainTermination.writeResultsAndExit(
                    reason: reason, trigger: "early-stop on \(reason.rawValue)",
                    elapsed: Date().timeIntervalSince(runStart))
            }
        }

        // The run-start capture's values as plain `let`s, so the detached
        // Task bodies below can read them without a MainActor hop. They do
        // not change during the run (the capture is what the run uses; a
        // settings edit applies at the next start).
        let sessionTrainingBatchSize = runCapture.trainingBatchSize
        let sessionMinBufferBeforeTraining = runCapture.replayBufferMinPositionsBeforeTraining
        // The saved run's streams this run continues (nil when it drew a new
        // seed): the one source for the dropout-stream restore below and for
        // the resume's rng_sampler / serials verdict.
        let continuedRunStreams = resumedRunStreams
        // The training-stats step count this run starts from, which the
        // legal-mass grace gate must see the trainer pass: a resumed
        // session's count (the stats box was seeded with it); 0 for a fresh
        // start, and for a continue after Stop, whose grace anchor carries
        // on.
        let graceStepBaseline: Int
        if !continueMode, let resumeState {
            graceStepBaseline = resumeState.trainingSteps
        } else {
            graceStepBaseline = 0
        }

        realTrainingTask = Task(priority: .high) {
            [trainer, network, buffer, box, tBox, pStatsBox, spDiversityTracker,
             selfPlayGate, trainingGate, arenaFlag, triggerBox, overrideBox, countBox,
             gameWatcher, ratioController, recorder, cliTrainingTimeLimitSec,
             cliTrainingStepLimit, autoTrainTermination,
             isAutoTrainRun,
             sessionTrainingBatchSize, sessionMinBufferBeforeTraining,
             healthMonitor, healthResolveConfig, healthDeliver] in

            // --- Setup: build any missing networks, reset the trainer ---

            // Every inference network below receives champion/trainer weight
            // snapshots, so each must be built to the champion's architecture
            // (the captured `network` is the champion). Sendable, so it crosses
            // into the detached build tasks.
            let champArch = network.network.arch

            // Rebuild if absent OR if a previously-built net is for a different
            // architecture (champion was rebuilt with a new arch this launch) —
            // these persist for the app's life and receive champion/trainer
            // weight snapshots, so a stale-arch net would shape-mismatch.
            let needsCandidateBuild = await MainActor.run { candidateInferenceNetwork == nil || candidateInferenceNetwork?.network.arch != champArch }
            if needsCandidateBuild {
                do {
                    let built = try await Task.detached(priority: .userInitiated) {
                        try ChessMPSNetwork(.overwrittenByLoad, arch: champArch)
                    }.value
                    built.network.commandQueue.label = "startrealTraining candidate Inference"
                    await MainActor.run {
                        candidateInferenceNetwork = built
                    }
                } catch {
                    box.recordError("Candidate network init failed: \(error.localizedDescription)")
                    await MainActor.run {
                        realTraining = false
                        restoreRunStartCaptureAfterFailedStart()
                        realTrainingTask = nil
                    }
                    return
                }
            }

            let needsProbeBuild = await MainActor.run { probeInferenceNetwork == nil || probeInferenceNetwork?.network.arch != champArch }
            if needsProbeBuild {
                do {
                    let built = try await Task.detached(priority: .userInitiated) {
                        try ChessMPSNetwork(.overwrittenByLoad, arch: champArch)
                    }.value
                    built.network.commandQueue.label = "startrealTraining probe Inference"
                    await MainActor.run {
                        probeInferenceNetwork = built
                        probeRunner = ChessRunner(network: built)
                    }
                } catch {
                    box.recordError("Probe network init failed: \(error.localizedDescription)")
                    await MainActor.run {
                        realTraining = false
                        restoreRunStartCaptureAfterFailedStart()
                        realTrainingTask = nil
                    }
                    return
                }
            }

            let needsArenaChampionBuild = await MainActor.run { arenaChampionNetwork == nil || arenaChampionNetwork?.network.arch != champArch }
            if needsArenaChampionBuild {
                do {
                    let built = try await Task.detached(priority: .userInitiated) {
                        try ChessMPSNetwork(.overwrittenByLoad, arch: champArch)
                    }.value
                    built.network.commandQueue.label = "startrealTraining arena champion"
                    await MainActor.run {
                        arenaChampionNetwork = built
                    }
                } catch {
                    box.recordError("Arena champion init failed: \(error.localizedDescription)")
                    await MainActor.run {
                        realTraining = false
                        restoreRunStartCaptureAfterFailedStart()
                        realTrainingTask = nil
                    }
                    return
                }
            }

            // Dedicated Lichess-probe inference network. Built once and
            // cached for the app's life, same as `probeInferenceNetwork`
            // above. Owning a separate `ChessMPSNetwork` here is what
            // keeps `LichessProbeWatcher`'s 200-puzzle ticks from
            // racing against `TacticalProbeWatcher` /
            // `fireCandidateProbeIfNeeded`, which both snapshot into
            // `probeInferenceNetwork`. Cost: one extra network instance
            // (~2.4M params worth of MPSGraph state).
            let needsLichessProbeBuild = await MainActor.run { lichessProbeInferenceNetwork == nil || lichessProbeInferenceNetwork?.network.arch != champArch }
            if needsLichessProbeBuild {
                do {
                    let built = try await Task.detached(priority: .userInitiated) {
                        try ChessMPSNetwork(.overwrittenByLoad, arch: champArch)
                    }.value
                    built.network.commandQueue.label = "startrealTraining lichess probe Inference"
                    await MainActor.run {
                        lichessProbeInferenceNetwork = built
                    }
                } catch {
                    box.recordError("Lichess probe network init failed: \(error.localizedDescription)")
                    await MainActor.run {
                        realTraining = false
                        restoreRunStartCaptureAfterFailedStart()
                        realTrainingTask = nil
                    }
                    return
                }
            }

            // Dedicated Tactical-probe inference network. Mirrors the
            // Lichess block above for the same reason: the 9-probe
            // periodic watcher used to share `probeInferenceNetwork`
            // with `fireCandidateProbeIfNeeded` and could race on
            // weight snapshots. With its own network, neither consumer
            // can overwrite the other mid-cycle. Memory cost is the
            // same ~2.4M-param network instance.
            let needsTacticalProbeBuild = await MainActor.run { tacticalProbeInferenceNetwork == nil || tacticalProbeInferenceNetwork?.network.arch != champArch }
            if needsTacticalProbeBuild {
                do {
                    let built = try await Task.detached(priority: .userInitiated) {
                        try ChessMPSNetwork(.overwrittenByLoad, arch: champArch)
                    }.value
                    built.network.commandQueue.label = "startrealTraining tactical probe Inference"
                    await MainActor.run {
                        tacticalProbeInferenceNetwork = built
                    }
                } catch {
                    box.recordError("Tactical probe network init failed: \(error.localizedDescription)")
                    await MainActor.run {
                        realTraining = false
                        restoreRunStartCaptureAfterFailedStart()
                        realTrainingTask = nil
                    }
                    return
                }
            }

            // Reset the trainer's graph AND initialize its weights,
            // branched by `mode`:
            //
            // - `.freshOrFromLoadedSession`: rebuild graph, then
            //   load trainer weights from the loaded session's
            //   `trainer.dcmmodel` if present, or fork them from
            //   the champion. This is the default first-launch and
            //   disk-resume path.
            // - `.newSessionResetTrainerFromChampion`: rebuild
            //   graph, fork trainer weights from the live champion.
            //   User explicitly asked to throw away accumulated
            //   trainer weights and start fresh from champion.
            // - `.continueAfterStop` and `.newSessionKeepTrainer`:
            //   leave the trainer's graph and weights untouched —
            //   the trainer's MPSGraph stayed alive across Stop,
            //   and preserving its weights is the whole point of
            //   both modes.
            //
            // In the fork-from-champion branch, champion weights
            // loaded from disk at file-load time are already live
            // in `network`, so the batcher (which wraps `network`)
            // picks up the restored weights automatically.
            let resumedTrainerWeights: [[Float]]? = await MainActor.run {
                pendingLoadedSession?.trainerFile.weights
            }
            let resumedTrainerFileSchedule: TrainerScheduleState? = await MainActor.run {
                pendingLoadedSession?.trainerFile.metadata.trainerSchedule
            }
            let resumedTrainerDropoutRNG: DropoutRNGResumeState = await MainActor.run {
                DropoutRNGResumeState(lineage: pendingLoadedSession?.trainerFile.safetensorsProvenance?.lineage)
            }
            // The relative gradient cap's history, from the trainer file;
            // `.notInCheckpoint` for one written before it existed.
            let resumedTrainerGradNormHistory: GradNormHistoryResumeState = await MainActor.run {
                GradNormHistoryResumeState(pendingLoadedSession?.trainerFile.metadata.trainerGradNormHistory)
            }
            let resumedBufferURL: URL? = await MainActor.run {
                pendingLoadedSession?.replayBufferURL
            }
            // `engram_table_update` and `engram_table_momentum` are not live (they decide
            // the training graph):
            // the trainer is built for the setting in force at this start —
            // rebuilt in place, state kept, when it keeps its weights; built
            // for it by the reset when it loads new ones (plan S8).
            // The run-start capture's (validated) pair: the one value every
            // record of this run reports as in force.
            let startTableOptimizer = runCapture.engramTableOptimizer
            do {
                switch mode {
                case .continueAfterStop, .newSessionKeepTrainer:
                    try await trainer.rebuild(forEngramTableOptimizer: startTableOptimizer)
                case .freshOrFromLoadedSession:
                    // Both branches below load the trainer's weights.
                    try await trainer.resetNetwork(initialization: .overwrittenByLoad,
                                                   engramTableOptimizer: startTableOptimizer)
                    if let trainerWeights = resumedTrainerWeights, let rs = resumeState {
                        // Session resume: the exact trainer state, through
                        // the same `restoreExactly` the CLI runners'
                        // `--resume-exact` uses — weights and fp32 masters,
                        // optimizer velocity, and the completed-step clock,
                        // restored after `resetNetwork(initialization:)` zeroed it, so
                        // warmup does not re-run and the cycle phase and
                        // decay envelope continue where they stopped. The
                        // warmup length and cycle are the session's own,
                        // already put on the trainer by the `[RESUME-PARAM]`
                        // block (session.json is the GUI's source for them).
                        let resolved = TrainerScheduleState.forSessionResume(
                            trainerFileSchedule: resumedTrainerFileSchedule,
                            sessionTrainingSteps: rs.trainingSteps,
                            sessionWarmupSteps: trainer.lrWarmupSteps,
                            sessionCycle: trainer.lrMomentumCycle
                        )
                        for line in resolved.logLines {
                            SessionLogger.shared.log("[RESUME-PARAM] \(line)")
                        }
                        let schedule = resolved.schedule
                        // The dropout Philox state comes from the trainer
                        // file's lineage record; a session written before
                        // lineage has none, and the resumed masks start from
                        // this run's own dropout seed.
                        let snapshot = TrainerResumeSnapshot(
                            trainerWeights: trainerWeights, schedule: schedule,
                            dropoutRNG: resumedTrainerDropoutRNG,
                            gradNormHistory: resumedTrainerGradNormHistory
                        )
                        try await Task.detached(priority: .userInitiated) {
                            try await trainer.restoreExactly(from: snapshot, schedule: .snapshots)
                        }.value
                    } else {
                        try await Task.detached(priority: .userInitiated) {
                            // No prior trainer file (fresh session or
                            // pre-existing session without trainer.dcmmodel):
                            // fork from champion and intentionally
                            // start optimizer velocity from zero.
                            let championWeights = try await network.exportWeights()
                            try await trainer.loadBaseWeightsResetVelocity(championWeights)
                        }.value
                        if let rs = resumeState {
                            // A session saved without a trainer file still
                            // resumes on its own step count, as it always has.
                            trainer.completedTrainSteps = rs.trainingSteps
                        }
                    }
                case .newSessionResetTrainerFromChampion:
                    try await trainer.resetNetwork(initialization: .overwrittenByLoad,
                                                   engramTableOptimizer: startTableOptimizer)
                    try await Task.detached(priority: .userInitiated) {
                        // User explicitly asked to discard trainer state
                        // and re-fork from champion. Velocity goes back
                        // to zero, which is the correct semantics for
                        // a fresh fork.
                        let championWeights = try await network.exportWeights()
                        try await trainer.loadBaseWeightsResetVelocity(championWeights)
                    }.value
                }
                // The trainer outlives runs, so a new run (anything but a
                // continue after Stop, which keeps its run and its masks)
                // starts the dropout masks from its own seed's stream.
                if mode != .continueAfterStop {
                    let restoredSavedPhilox: Bool
                    if mode == .freshOrFromLoadedSession, resumedTrainerWeights != nil,
                       case .philox = resumedTrainerDropoutRNG {
                        restoredSavedPhilox = true
                    } else {
                        restoredSavedPhilox = false
                    }
                    if let continuedRunStreams {
                        // The saved Philox state is restored with the trainer
                        // state; the stream continues from its saved position.
                        try await trainer.restoreDropoutStreamState(continuedRunStreams.dropoutStreamState)
                        SessionLogger.shared.log("[RESUME] rng: dropout stream=restored")
                    } else if restoredSavedPhilox {
                        // The masks continue the saved Philox state; reseeding
                        // here would discard it. The stream itself starts from
                        // this run's seed.
                        try await trainer.restoreDropoutStreamState(runSeed.streams.generator(.dropout))
                        SessionLogger.shared.log("[RUN] dropout masks: continue the session's saved state; stream dropout of run seed \(runSeed.masterSeed)")
                    } else {
                        try await trainer.beginDropoutStream(runSeed.streams.generator(.dropout))
                        SessionLogger.shared.log("[RUN] dropout masks: stream dropout of run seed \(runSeed.masterSeed)")
                    }
                }
                try trainer.requireEngramTableOptimizer(startTableOptimizer)
                // Engram: this start's row-usage run, results.json's `engram`
                // block, and each branch's `[ENGRAM] config` line (nothing but
                // `engram.enabled=false` for a model without Engram), now that
                // the trainer is built for this start's table optimizer. The
                // config lines throw only for an architecture `validate()`
                // would refuse; that is logged, and the telemetry runs
                // regardless.
                do {
                    for line in try EngramRunTelemetry.beginRun(trainer: trainer, path: "gui", recorder: recorder) {
                        SessionLogger.shared.log(line)
                    }
                } catch {
                    SessionLogger.shared.log("\(EngramLog.tag) config lines unavailable: \(error.localizedDescription)")
                }
            } catch {
                box.recordError("Reset failed: \(error.localizedDescription)")
                await MainActor.run {
                    realTraining = false
                    restoreRunStartCaptureAfterFailedStart()
                    realTrainingTask = nil
                }
                return
            }

            // Dump every live MTLCommandQueue's (label, address) pair
            // so subsequent Metal-trace captures can be matched back
            // to the network they came from. The address printed here
            // is what Xcode's Metal frame-capture UI shows under
            // "Command Queues" on the trace selection sheet — pick by
            // label, then verify by address. Emitted once per session
            // start; queues persist for the app lifetime so this is
            // accurate for every later capture in the same launch.
            do {
                let candidateQ = await MainActor.run {
                    candidateInferenceNetwork?.network.commandQueue
                }
                let probeQ = await MainActor.run {
                    probeInferenceNetwork?.network.commandQueue
                }
                let arenaChampionQ = await MainActor.run {
                    arenaChampionNetwork?.network.commandQueue
                }
                let championQ = network.network.commandQueue
                let trainerQ = trainer.network.commandQueue
                func desc(_ label: String, _ q: MTLCommandQueue?) -> String {
                    guard let q else { return "\(label)=<not built>" }
                    // Pointer that matches the address Xcode's Metal
                    // frame-capture UI shows in the queue selector.
                    let opaque = Unmanaged.passUnretained(q as AnyObject).toOpaque()
                    let addr = String(format: "0x%016lx", UInt(bitPattern: opaque))
                    return "\(label)=\(q.label ?? "<no-label>") @ \(addr)"
                }
                SessionLogger.shared.log(
                    "[QUEUES] champion: \(desc("champion", championQ)); "
                    + "trainer: \(desc("trainer", trainerQ)); "
                    + "candidate: \(desc("candidate", candidateQ)); "
                    + "probe: \(desc("probe", probeQ)); "
                    + "arenaChampion: \(desc("arenaChampion", arenaChampionQ))"
                )
            }

            // Restore replay buffer before any self-play worker or
            // the training worker starts — training samples from the
            // buffer, and any worker appends after restore resets
            // would either be clobbered or (worse) race with the
            // restore's counter reset. The restore runs on a
            // detached I/O task so ~GB-scale reads don't block the
            // cooperative hop cadence.
            // Whether the session's buffer file is in the run's buffer: the
            // resume's buffer verdict (`guiResumeGaps`).
            var replayBufferRestored = false
            if let bufferURL = resumedBufferURL {
                // The file's lifetime position count must be the one
                // session.json recorded, checked before the restore touches
                // the buffer: a mismatch means a file-pairing error or
                // residual corruption that happened to SHA-match, and the
                // buffer stays empty rather than holding another save's
                // positions.
                let expectedTotalPositionsAdded: Int? = await MainActor.run {
                    pendingLoadedSession?.state.replayBufferTotalPositionsAdded
                }
                do {
                    try await Task.detached(priority: .userInitiated) {
                        [buffer, bufferURL, expectedTotalPositionsAdded] in
                        try buffer.restore(from: bufferURL, expectedTotalPositionsAdded: expectedTotalPositionsAdded)
                    }.value
                    replayBufferRestored = true
                    let snap = buffer.stateSnapshot()
                    SessionLogger.shared.log(
                        "[CHECKPOINT] Restored replay buffer: stored=\(snap.storedCount)/\(snap.capacity) totalAdded=\(snap.totalPositionsAdded) writeIndex=\(snap.writeIndex)"
                    )
                } catch {
                    // Losing the entire replay buffer on resume is a heavy
                    // degradation, so surface it on the user-facing checkpoint
                    // status channel (the canonical load-failure surface) — not
                    // just the trainer's `_error` (first-error-wins, so it can be
                    // swallowed by a prior error) and the log. Training still
                    // continues with an empty buffer rather than aborting the
                    // resume, matching the "never auto-delete on a failed load"
                    // stance: the user can stop and repair the folder manually.
                    let message = "Replay buffer restore failed: \(error.localizedDescription) — continuing with empty buffer"
                    box.recordError(message)
                    await MainActor.run {
                        self.checkpoint?.setCheckpointStatus(message, kind: .error)
                    }
                    SessionLogger.shared.log("[CHECKPOINT] \(message)")
                }
            }

            // The process's behavior fingerprint for this trainer's numerics:
            // every trainer-state save records it, and a resume under another
            // build or OS compares against it (cached per process).
            let fingerprintResult: Result<BehaviorFingerprint.Record, Error>
            do {
                fingerprintResult = .success(try await BehaviorFingerprint.compute(
                    for: .init(arch: trainer.arch)))
            } catch {
                fingerprintResult = .failure(error)
            }
            let bufferRestoredIntoRun = replayBufferRestored
            let lineageStart: Result<LineageTracker, Error> = await MainActor.run {
                SessionLogger.shared.log(trainer.arch.policyTailLogLine)
                // The lineage segment every save of this run takes its
                // record from — begun (or continued) now that the trainer
                // holds its starting state and the stats box exists.
                return beginRunLineage(
                    mode: mode, trainer: trainer, championIdentifier: network.identifier,
                    continuedRunStreams: continuedRunStreams, replayBufferRestored: bufferRestoredIntoRun,
                    fingerprintResult: fingerprintResult)
            }
            let segmentLineage: LineageTracker
            switch lineageStart {
            case .success(let tracker):
                segmentLineage = tracker
                // The run is under way on its seed: a carried build seed has
                // now been used (a start that failed before here keeps it, so
                // its retry runs on the same seed).
                await MainActor.run { noteRunLineageBegan(with: runSeed) }
            case .failure(let error):
                let message = "Lineage tracking could not start: \(error.localizedDescription)"
                box.recordError(message)
                SessionLogger.shared.log("[LINEAGE] \(message)")
                await MainActor.run {
                    self.checkpoint?.setCheckpointStatus(message, kind: .error)
                    realTraining = false
                    realTrainingTask = nil
                }
                return
            }

            // Grab the candidate inference network and arena champion
            // network references on the main actor once — both are
            // now guaranteed non-nil from the setup above. The
            // workers capture them as values for the duration of the
            // 
            let candidateInference = await MainActor.run { candidateInferenceNetwork }
            let arenaChampion = await MainActor.run { arenaChampionNetwork }
            guard let candidateInference, let arenaChampion else {
                box.recordError("Networks missing after setup")
                await MainActor.run {
                    realTraining = false
                    realTrainingTask = nil
                }
                return
            }

            // --- Spawn the worker tasks ---
            //
            // absoluteMaxSelfPlayWorkers self-play tasks, one training
            // worker, one arena coordinator, one session-log
            // ticker. The Stepper picks how many of the self-play
            // tasks are *active* at any moment — the rest sit in
            // their pause gate's wait state until the user raises
            // N enough to include them.

            // Anchor the session wall-clock to *now*, after all the
            // synchronous and MainActor-hop setup above has finished.
            // Rate denominators ("steps/sec", "games/hr", "avg move
            // ms", "Total session time", ...) are computed as `Date()
            // - sessionStart`, so leaving the original `Date()`-at-
            // button-press anchor in place would bake the setup
            // delay into every average for the life of the 
            pStatsBox.markWorkersStarted()

            // Build the self-play driver. Single-task tick driver
            // that advances K concurrent games in lockstep (one ply
            // per GPU batch). See `BatchedSelfPlayDriver`'s class
            // doc for the topology and lifecycle.
            let selfPlayDriver = BatchedSelfPlayDriver(
                network: network,
                buffer: buffer,
                statsBox: pStatsBox,
                diversityTracker: spDiversityTracker,
                countBox: countBox,
                pauseGate: selfPlayGate,
                gameWatcher: gameWatcher,
                scheduleBox: scheduleBox,
                replayRatioController: ratioController,
                drawWatchTracker: drawWatch,
                corpusRecorder: corpusRecorder,
                randomStreams: runSeed.streams,
                gameSerials: gameSerials,
                pauseDrops: selfPlayPauseDrops
            )

            // Pin the probe inference network into a local the child
            // tasks can capture. It's a @State on this view, so
            // reading it requires a MainActor hop that child tasks
            // would otherwise repeat. Built lazily earlier in this
            // function; should be non-nil here but we tolerate nil
            // and skip probes in that case rather than fall back to
            // the pollution-prone trainer-network probe path.
            let probeInferenceForProbes: ChessMPSNetwork? = await MainActor.run {
                probeInferenceNetwork
            }

            await withTaskGroup(of: Void.self) { group in
                // Self-play driver: manages N concurrent
                // `ChessMachine` game loops against the shared
                // batcher. Slot count tracks `countBox.count` live;
                // pause requests on `selfPlayGate` flow through the
                // driver and stop every slot at its next game
                // boundary. Each slot streams positions into the
                // shared replay buffer via its white/black
                // `MPSChessPlayer` pair, records stats through
                // `pStatsBox`, and feeds `spDiversityTracker`.
                //
                // Slot 0 drives the live-display `GameWatcher` when
                // there is exactly one active slot; all slots
                // contribute identically to `pStatsBox` /
                // `spDiversityTracker`.
                let selfPlayTaskCreatedAt = Date()
                group.addTask(priority: .high) {
                    [selfPlayDriver, selfPlayTaskCreatedAt] in
                    let creatingMs = Int(Date().timeIntervalSince(selfPlayTaskCreatedAt) * 1000)
                    SessionLogger.shared.log("[TASK] self-play driver: created→exec=\(creatingMs)ms")
                    await selfPlayDriver.run()
                }

                // Training worker: tight-loop SGD on the trainer,
                // sampling batches from the replay buffer. Fires the
                // candidate probe at the configured cadence
                // (`candidateProbeIntervalSec`) between steps, and
                // nudges the arena trigger box when the configured
                // `arenaAutoIntervalSec` elapses. Pauses at
                // `trainingGate` so the arena coordinator can briefly
                // snapshot trainer weights.
                let trainingTaskCreatedAt = Date()
                group.addTask(priority: .high) {
                    [trainer, buffer, box, pStatsBox, trainingGate, triggerBox, ratioController,
                     sessionTrainingBatchSize, sessionMinBufferBeforeTraining, trainingTaskCreatedAt,
                     healthMonitor, healthResolveConfig, healthDeliver, recorder] in
                    let creatingMs = Int(Date().timeIntervalSince(trainingTaskCreatedAt) * 1000)
                    SessionLogger.shared.log("[TASK] training worker: created→exec=\(creatingMs)ms")
                    // This worker's training-health hooks (record, the
                    // 50-step live evaluation, the value-FC1 read, parking).
                    let healthWorker = GuiTrainingHealthWorker(
                        monitor: healthMonitor, trainer: trainer, batchSize: sessionTrainingBatchSize,
                        recorder: recorder, resolveConfig: healthResolveConfig, deliver: healthDeliver)
                    // Track the previous step's applied delay so the
                    // next `recordTrainingBatchAndGetDelay` can report
                    // it as the current per-batch training-side delay
                    // setting. The controller owns the inter-call
                    // wall-clock measurement directly; the caller
                    // just reports its current configured delay.
                    var lastTrainingDelaySettingMs: Int = 0
                    // The trainer step of the last near-miss dump (at most
                    // one per `CrashDumpWriter.nearMissMinimumSpacingSteps`).
                    var lastNearMissDumpStep: Int? = nil
                    // Self-play-rate heartbeat during buffer prefill. `[STATS]`
                    // only emits once training starts, so a deliberately
                    // training-free run (min-positions set at or above
                    // capacity) would otherwise report no self-play rate. These
                    // track the monotonic self-play position counter so the
                    // reported rate is unaffected by ring-buffer eviction once
                    // the buffer saturates.
                    let prefillHeartbeatStart = Date()
                    var prefillLastLogAt = prefillHeartbeatStart
                    var prefillLastPositions = 0
                    while !Task.isCancelled {
                        // Pause gate check (between steps).
                        if trainingGate.isRequestedToPause {
                            trainingGate.markWaiting()
                            while trainingGate.isRequestedToPause && !Task.isCancelled {
                                // `try?` is intentional: `Task.sleep` only
                                // throws `CancellationError`, and the loop
                                // condition re-checks `Task.isCancelled` on
                                // the very next iteration.
                                try? await Task.sleep(for: .milliseconds(5))
                            }
                            trainingGate.markRunning()
                        }
                        if Task.isCancelled { break }

                        // A training-health stop suspended training: park
                        // instead of returning, so the session saves this
                        // suspension allows (they wait for this worker to
                        // acknowledge their training pause) still complete
                        // (R3). Only Stop (cancellation) ends the parked loop.
                        if healthWorker.parkRequested {
                            SessionLogger.shared.log("[HEALTH] trainer worker parked at trainerStep=\(trainer.completedTrainSteps)")
                            await GuiTrainingHealthWorker.park(at: trainingGate)
                            break
                        }

                        // Wait for the replay buffer to warm up before
                        // starting to train — the first few games
                        // haven't produced enough decorrelated samples
                        // yet. Short sleep + retry keeps the worker
                        // responsive to Stop and to pause requests.
                        if buffer.count < sessionMinBufferBeforeTraining {
                            let now = Date()
                            let sinceLast = now.timeIntervalSince(prefillLastLogAt)
                            if sinceLast >= 10 {
                                let sp = pStatsBox.snapshot()
                                let elapsed = now.timeIntervalSince(prefillHeartbeatStart)
                                let deltaPositions = sp.selfPlayPositions - prefillLastPositions
                                let instPerHour = sinceLast > 0 ? Double(deltaPositions) / sinceLast * 3600.0 : 0
                                let avgPerHour = elapsed > 0 ? Double(sp.selfPlayPositions) / elapsed * 3600.0 : 0
                                SessionLogger.shared.log(String(
                                    format: "[PREFILL] elapsed=%.0fs spGames=%d spMoves=%d buffer=%d/%d pliesPerHr_inst=%.0f pliesPerHr_avg=%.0f",
                                    elapsed, sp.selfPlayGames, sp.selfPlayPositions, buffer.count, buffer.capacity, instPerHour, avgPerHour))
                                prefillLastLogAt = now
                                prefillLastPositions = sp.selfPlayPositions
                            }
                            // `try?` is intentional: only `CancellationError`
                            // can be thrown; the enclosing
                            // `while !Task.isCancelled` exits on the next
                            // iteration.
                            try? await Task.sleep(for: .milliseconds(100))
                            continue
                        }

                        // The enclosing worker already runs at
                        // `.userInitiated` so there's nothing to escape
                        // to — run the SGD step inline and skip the
                        // per-step detached-task + continuation
                        // allocation pair. Sampling happens inside the
                        // trainer on its serial queue so replay-buffer
                        // rows are copied directly into trainer-owned
                        // staging buffers.
                        let timing: TrainStepTiming
                        do {
                            guard let sampledTiming = try await trainer.trainStep(
                                replayBuffer: buffer,
                                batchSize: sessionTrainingBatchSize
                            ) else {
                                // `try?` is intentional: only `CancellationError`
                                // is throwable; the enclosing loop's
                                // `!Task.isCancelled` check exits cleanly.
                                try? await Task.sleep(for: .milliseconds(100))
                                continue
                            }
                            timing = sampledTiming
                        } catch ChessNetworkError.gpuCommandFailed(let stage, _, let detail) {
                            // A failed GPU submission in the step: a GPU
                            // fault, not a numeric divergence. A failed
                            // `GPUSubmission` logged `[GPU-ERR]` and recorded
                            // itself in the ledger.
                            box.recordError("GPU fault in \(stage)")
                            let fault = faultWatch.firstFault
                                ?? faultWatch.ledger.record(.submission(stage: stage, detail: detail ?? "no detail"))
                            await self.handleGPUFault(
                                fault, seenBy: "training step", batchTrainerStep: trainer.completedTrainSteps + 1)
                            return
                        } catch {
                            box.recordError(error.localizedDescription)
                            // A divergence (non-finite loss / GPU command
                            // failure / gradient blow-up) poisons the in-memory
                            // trainer weights. We deliberately do NOT call
                            // `stopRealTraining` here: that cancels the whole
                            // run and — critically — clears the alarm, so the
                            // banner explaining *why* training stopped would
                            // vanish before the user ever saw it. Instead we
                            // SUSPEND: keep the alarm banner up, leave the rest
                            // of the run (heartbeat, self-play, stats) alive,
                            // and set `trainingSuspension` so the
                            // suspended state gates the two things that would
                            // otherwise act on the poisoned net — arenas and the
                            // 4-hour periodic autosave. The trainer worker exits
                            // (it can't keep stepping a NaN net); the user can
                            // inspect the session or reload an earlier
                            // checkpoint, and an explicit Stop fully tears down.
                            if case ChessTrainerError.nonFiniteLoss = error {
                                await self.handleNonFiniteStep(error)
                            } else {
                                await self.suspendTrainingOnDivergence(reason: error.localizedDescription)
                            }
                            return
                        }

                        // A GPU fault anywhere in this process since the
                        // start (macOS's messages arrive up to one poll
                        // late): this step and everything since the fault
                        // are suspect, so training stops here.
                        if let fault = faultWatch.firstFault {
                            await self.handleGPUFault(fault, seenBy: "training worker")
                            return
                        }
                        // A near miss (a pre-clip gradient norm ≥ 1,000× its
                        // reference): dump the batch and state, keep training.
                        if CrashDumpWriter.isNearMiss(preClipNorm: timing.gradGlobalNorm, decision: timing.gradientCap),
                           lastNearMissDumpStep.map({ trainer.completedTrainSteps - $0 >= CrashDumpWriter.nearMissMinimumSpacingSteps }) ?? true {
                            lastNearMissDumpStep = trainer.completedTrainSteps
                            await self.dumpNearMiss(preClipNorm: timing.gradGlobalNorm, decision: timing.gradientCap)
                        }
                        // Every 100 trainer steps, the batch's hash and its
                        // window's chain (GPU fault forensics plan, Part B).
                        let hashedStep = trainer.completedTrainSteps
                        if BatchHashChain.logsLine(atTrainerStep: hashedStep),
                           let batchHash = await trainer.batchHashes.entry(forTrainerStep: hashedStep) {
                            SessionLogger.shared.log(batchHash.logLine)
                        }
                        box.recordStep(timing)
                        pStatsBox.recordTrainingStep()
                        // Every clip (and every would-be clip in log-only
                        // mode) is one `[GRAD-CLIP]` line; the `[STATS]`
                        // cadence would miss them. The LR is the one this step
                        // was fed (the clock before its increment).
                        let clipStep = trainer.completedTrainSteps
                        if let clipLine = RelativeGradientCapLogFormat.eventLine(
                            trainerStep: clipStep, preClipNorm: timing.gradGlobalNorm, decision: timing.gradientCap,
                            learningRate: Double(trainer.effectiveLearningRate(
                                forBatchSize: sessionTrainingBatchSize, completedSteps: clipStep - 1))) {
                            SessionLogger.shared.log(clipLine)
                        }
                        segmentLineage.recordTrainingStep(totalMs: timing.totalMs)
                        // Training health: record the step; every 50 trainer
                        // steps the live evaluation; the value-FC1 read when
                        // due. Awaited inline, so the next SGD step waits for
                        // it (the observer never overlaps a step it judges).
                        await healthWorker.afterStep(timing, trainerStep: trainer.completedTrainSteps)

                        // Candidate-test probe firing check. Method
                        // guards internally on all preconditions
                        // including arena-active, so an unconditional
                        // call here is safe — it no-ops when nothing
                        // is due or when the arena is running.
                        await self.fireCandidateProbeIfNeeded()

                        // Auto-trigger the arena on the configured
                        // cadence. Fires the trigger inbox; the arena
                        // coordinator task picks it up and runs the
                        // tournament. Reads `arenaAutoIntervalSec` live
                        // (the parameter is `liveTunable: true`) so the
                        // status-bar Arena popover's Save edits take
                        // effect on the next poll without restarting
                        // the 
                        //
                        // CRITICAL: The arena clock only begins ticking
                        // once the model has reached stability (buffer
                        // prefill AND LR warmup complete). While either
                        // is in progress, we keep resetting the anchor
                        // to 'now' so the first auto-arena occurs exactly
                        // one interval after the model matures.
                        let liveParams = await TrainingParameters.shared.snapshot()
                        // Reconcile the live-tunable KL probe cadence. Cheap
                        // (an Int write), and it is what makes turning the
                        // probe on or off from the settings popover take
                        // effect on the next step instead of the next session.
                        if trainer.klProbeInterval != liveParams.klProbeInterval {
                            SessionLogger.shared.log(
                                "[PARAM] klProbeInterval: \(trainer.klProbeInterval) -> \(liveParams.klProbeInterval)"
                            )
                            trainer.klProbeInterval = liveParams.klProbeInterval
                        }
                        let liveInterval = liveParams.arenaAutoIntervalSec
                        let isWarmup = trainer.completedTrainSteps < liveParams.lrWarmupSteps
                        if isWarmup {
                            triggerBox.resetLastArenaTime(to: Date())
                        } else if triggerBox.shouldAutoTrigger(interval: liveInterval) {
                            triggerBox.trigger()
                        }

                        // Post-step pause. Symmetric API with the
                        // self-play barrier tick: caller reports its
                        // currently-applied per-batch delay setting,
                        // controller owns the wall-clock and does
                        // the subtraction. The "current setting"
                        // we report is whatever sleep we just
                        // applied on the previous loop pass — that
                        // IS the configured delay during the
                        // controller-owned inter-call period that
                        // ends right now.
                        let stepDelayMs = ratioController.recordTrainingBatchAndGetDelay(
                            currentDelaySettingMs: Double(lastTrainingDelaySettingMs)
                        )
                        lastTrainingDelaySettingMs = stepDelayMs
                        if stepDelayMs > 0 {
                            // `try?` is intentional: cancellation is the
                            // normal exit path; the enclosing
                            // `while !Task.isCancelled` re-checks
                            // cancellation on the next pass.
                            try? await Task.sleep(for: .milliseconds(stepDelayMs))
                        }
                    }
                }

                // Arena coordinator: polls the trigger inbox and runs
                // a tournament whenever one is pending. Blocks its
                // own loop (not the worker tasks) during arena
                // execution. Both the auto-fire and the Run Arena
                // button enter here via `triggerBox.trigger()`.
                let arenaTaskCreatedAt = Date()
                group.addTask(priority: .high) {
                    [arenaTaskCreatedAt] in
                    let creatingMs = Int(Date().timeIntervalSince(arenaTaskCreatedAt) * 1000)
                    SessionLogger.shared.log("[TASK] arena coordinator: created→exec=\(creatingMs)ms")
                    // Event-driven wait — sleeps until a trigger
                    // fires, the box is cancelled, or the Task is
                    // cancelled. The trigger-box's tri-state return
                    // is the single source of truth for what to do
                    // next — no separate `Task.isCancelled` check
                    // needed after the await.
                    arenaLoop: while true {
                        switch await triggerBox.waitForTrigger() {
                        case .cancelled:
                            break arenaLoop
                        case .falseAlarm:
                            continue arenaLoop
                        case .fire:
                            // Gate: a diverged/suspended trainer holds poisoned
                            // (NaN) weights — running an arena would snapshot
                            // them into a candidate and could promote garbage.
                            // Skip the run entirely while suspended (covers both
                            // a still-pending auto-trigger and a manual Run
                            // Arena click). The trigger was already consumed by
                            // `waitForTrigger`, so we just loop back and wait.
                            if let suspension = await MainActor.run(body: { self.trainingSuspension }) {
                                SessionLogger.shared.log("[ARENA] skipped — training suspended (\(suspension.arenaSkipLabel))")
                                continue arenaLoop
                            }
                            await self.runArenaParallel(
                                trainer: trainer,
                                champion: network,
                                candidateInference: candidateInference,
                                arenaChampion: arenaChampion,
                                tBox: tBox,
                                selfPlayGate: selfPlayGate,
                                trainingGate: trainingGate,
                                arenaFlag: arenaFlag,
                                overrideBox: overrideBox
                            )
                            triggerBox.recordArenaCompleted()
                        }
                    }
                }

                // Periodic session-log ticker, on the step-line schedule
                // every path shares (`TrainingStepLineSchedule`): a line at
                // the first observed trainer step, every 50 trainer steps
                // through 1000, at every trainer-step multiple of 1000, and
                // on the first poll whose rolling means carry diagnostics at
                // least `step_line_interval_sec` (read live) after the
                // previous line. It polls every 50 ms, so a fixed line lands
                // on the first poll at or past its step. The trainer step is
                // the trainer's own clock (`completedTrainSteps`), rewound on
                // a promotion (the schedule moves its baseline there; a
                // rewind is not itself a line) — not the stats box's count,
                // which equals it after a fresh start or a session resume
                // but restarts at 0 after "New Session, keep trainer"
                // (`TrainingStepLineSchedule.guiPollLineDue`). The box still
                // gates the first line and supplies what `[STATS]` displays.
                // The time rule needs no new step, so lines keep coming
                // while an arena pauses training.
                //
                // Each line snapshots the thread-safe stats boxes, refreshes
                // `legalMass` via a sampled forward pass, writes the
                // `[STATS]` line, the latest `[BATCH-STATS]` summary when it
                // is not the one logged last, and the live `[LAYER-HEALTH]`
                // readout. Identifiers are pulled through a brief MainActor
                // hop since they live on classes whose var mutation is
                // otherwise main-actor-driven. The legal-entropy chart trace
                // (`realLastLegalMassSnapshot`) and the `[ALARM] policy
                // entropy` log line refresh on line ticks; the heartbeat's
                // streak alarms do not ride `[STATS]`.
                group.addTask(priority: .utility) {
                    [trainer, network, box, pStatsBox, buffer, spDiversityTracker, ratioController, countBox, scheduleBox, recorder, drawWatch,
                     sessionTrainingBatchSize, probeInferenceForProbes, healthMonitor, healthResolveConfig, healthDeliver] in
                    let sessionStart = Date()
                    let legalMassSampleSize = 128

                    // First-observed pwNorm becomes the session baseline
                    // so each [STATS] line can report the absolute value
                    // alongside the drift since session start. Captured
                    // lazily on the first non-nil reading rather than at
                    // task launch — when training has just kicked off
                    // the trainer's rolling weight-norm window may not
                    // be populated yet. Mutated from inside the nested
                    // `logOne` closure; safe because every call site
                    // runs serially on this task.
                    var pwNormBaseline: Double? = nil

                    // Carried across [STATS] emits so each line can
                    // report the delta since the previous tick. nil
                    // until the first sample lands; the very first emit
                    // shows `drss=+0` etc., which is fine — the deltas
                    // are only meaningful from the second tick onward.
                    var prevRssBytes: UInt64 = 0
                    var prevVmTotal: UInt32 = 0
                    var prevVmIoAccel: UInt32 = 0
                    // Each `[STATS]` line's `gNormMax=` / `clips=` cover the
                    // trainer steps since the previous line, starting from
                    // the clock this task started at — never the restored
                    // steps of a resumed run, which an earlier run reported.
                    let runStartTrainerStep = trainer.completedTrainSteps
                    var gradientCapWindow: GradientCapStepLineWindow? = nil
                    var gradientCapRestoreGeneration = trainer.gradNormHistoryRestorePoint.generation

                    /// Writes the line's `[STATS]` / `[DYNAMICS]` / `[DRAW-WATCH]`
                    /// lines and returns the `[DYNAMICS]` sample it reported
                    /// (nil: none), which the line's Engram step line then reads
                    /// its gradient share from — one drain, one step.
                    func logOne(elapsedTarget: TimeInterval, legalMassOverride: ChessTrainer.LegalMassSnapshot?,
                                stepLineIntervalSec: Double) async -> TrainingDynamicsSample? {
                        let trainingSnap = await box.snapshot()
                        let parallelSnap = pStatsBox.snapshot()
                        let bufCount = buffer.count
                        let bufCap = buffer.capacity
                        let bufComp = buffer.compositionSnapshot()
                        let ratioSnap = ratioController.snapshot()
                        let workerN = countBox.count
                        let spSched = scheduleBox.selfPlay
                        let arSched = scheduleBox.arena
                        let (trainerID, championID, lr, entropyCoeff, illegalMassW, drawPen, weightDec, dropRate, gradClip, policyW, valueW, momentum, sqrtLR, warmupSteps, completedSteps, arenaAutoSec, livePromoteThreshold, liveTournamentGames, drawKeepFrac, maxPliesCap, negativeAdvantageLoss, cycle, policySmoothingConfig) = await MainActor.run {
                            (
                                trainer.identifier?.description ?? "?",
                                network.identifier?.description ?? "?",
                                trainer.learningRate,
                                trainer.entropyRegularizationCoeff,
                                trainer.illegalMassPenaltyWeight,
                                trainer.drawPenalty,
                                trainer.weightDecayC,
                                trainer.dropoutRate,
                                trainer.gradClipMaxNorm,
                                trainer.policyLossWeight,
                                trainer.valueLossWeight,
                                trainer.momentumCoeff,
                                trainer.sqrtBatchScalingForLR,
                                trainer.lrWarmupSteps,
                                trainer.completedTrainSteps,
                                TrainingParameters.shared.arenaAutoIntervalSec,
                                TrainingParameters.shared.arenaPromoteThreshold,
                                TrainingParameters.shared.arenaGamesPerTournament,
                                TrainingParameters.shared.selfPlayDrawKeepFraction,
                                TrainingParameters.shared.selfPlayMaxPliesPerGame,
                                trainer.negativeAdvantagePolicyLoss,
                                trainer.lrMomentumCycle,
                                // Read back from the trainer, like every field
                                // above, so the line shows the smoothing the
                                // graph is actually being fed.
                                TrainerHyperparameters(currentlyAppliedTo: trainer)
                            )
                        }
                        // Effective base LR / momentum for THIS step under the
                        // active cycle (nil when that channel isn't cycling →
                        // fall back to the static trainer values below). The LR
                        // here is the pre-warmup/√batch base; the ·warmup / ·√b
                        // markers on `lrStr` convey the remaining multipliers.
                        // The cycle is offset past warmup, same as the SGD feed.
                        let cycleValues = cycle.values(
                            completedTrainSteps: completedSteps,
                            lrWarmupSteps: warmupSteps
                        )
                        let cycledLRBase: Double? = cycleValues.learningRate
                        let cycledMu: Double? = cycleValues.momentum
                        let policyStr: String
                        if let p = trainingSnap.rollingPolicyLoss {
                            policyStr = String(format: "%+.4f", p)
                        } else {
                            policyStr = "--"
                        }
                        let pLossWinStr: String
                        if let p = trainingSnap.rollingPolicyLossWin {
                            pLossWinStr = String(format: "%+.4f", p)
                        } else {
                            pLossWinStr = "--"
                        }
                        let pLossLossStr: String
                        if let p = trainingSnap.rollingPolicyLossLoss {
                            pLossLossStr = String(format: "%+.4f", p)
                        } else {
                            pLossLossStr = "--"
                        }
                        let valueStr: String
                        if let v = trainingSnap.rollingValueLoss {
                            valueStr = String(format: "%+.4f", v)
                        } else {
                            valueStr = "--"
                        }
                        let entropyStr = String(format: "%.4f", trainingSnap.rollingPolicyEntropy ?? 0)
                        let illegalPenaltyStr = String(format: "%.4f", trainingSnap.rollingIllegalMassPenalty ?? 0)
                        let gradNormStr: String
                        if let g = trainingSnap.rollingGradGlobalNorm {
                            gradNormStr = String(format: "%.3f", g)
                        } else {
                            gradNormStr = "--"
                        }
                        let vNormStr: String
                        if let vn = trainingSnap.rollingVelocityNorm {
                            vNormStr = String(format: "%.3f", vn)
                        } else {
                            vNormStr = "--"
                        }
                        let muStr = cycledMu.map { String(format: "%.3f·cyc", $0) } ?? String(format: "%.3f", momentum)
                        let vMeanStr: String
                        if let vm = trainingSnap.rollingValueMean {
                            vMeanStr = String(format: "%+.4f", vm)
                        } else {
                            vMeanStr = "--"
                        }
                        let vAbsStr: String
                        if let va = trainingSnap.rollingValueAbsMean {
                            vAbsStr = String(format: "%.4f", va)
                        } else {
                            vAbsStr = "--"
                        }
                        // W/D/L value-head softmax means (sum ≈ 1). pD→1
                        // is the new "everything is a draw" collapse —
                        // the failure the WDL head was adopted to escape.
                        let pWStr = trainingSnap.rollingValueProbWin.map { String(format: "%.3f", $0) } ?? "--"
                        let pDStr = trainingSnap.rollingValueProbDraw.map { String(format: "%.3f", $0) } ?? "--"
                        let pLStr = trainingSnap.rollingValueProbLoss.map { String(format: "%.3f", $0) } ?? "--"
                        let h = Int(elapsedTarget) / 3600
                        let m = (Int(elapsedTarget) % 3600) / 60
                        let s = Int(elapsedTarget) % 60
                        let elapsedStr = String(format: "%d:%02d:%02d", h, m, s)
                        let spTau = String(format: "%.2f/%.2f/%.3f", spSched.startTau, spSched.floorTau, spSched.decayPerPly)
                        let arTau = String(format: "%.2f/%.2f/%.3f", arSched.startTau, arSched.floorTau, arSched.decayPerPly)
                        let pwNormStr: String
                        if let pwn = trainingSnap.rollingPolicyHeadWeightNorm {
                            if pwNormBaseline == nil {
                                pwNormBaseline = pwn
                            }
                            let delta = pwn - (pwNormBaseline ?? pwn)
                            pwNormStr = String(format: "%.5f(Δ%+.5f)", pwn, delta)
                        } else {
                            pwNormStr = "--"
                        }
                        let divSnap = spDiversityTracker.snapshot()
                        let divStr = divSnap.gamesInWindow > 0
                        ? String(format: "unique=%d/%d(%.0f%%) diverge=%.1f", divSnap.uniqueGames, divSnap.gamesInWindow, divSnap.uniquePercent, divSnap.avgDivergencePly)
                        : "n/a"
                        // Append a `·cyc` marker when the LR cycle is driving the
                        // base LR (the displayed value is then the cycle's
                        // current geometric value, not the static base) — with
                        // the peak/trough it is currently swinging between, so a
                        // decaying envelope's progress is visible — a `·√b`
                        // marker when sqrt-batch scaling is on, and a
                        // `·warmup(i/N)` marker while warmup is still active, so
                        // the reader can tell at a glance what per-step value and
                        // multipliers the optimizer is actually seeing.
                        let lrBaseForStats = cycledLRBase ?? Double(lr)
                        var lrStr = String(format: "%.1e", lrBaseForStats)
                            + (cycledLRBase != nil ? "·cyc" + LRMomentumCycleLogFormat.envelopeBounds(cycleValues) : "")
                            + (sqrtLR ? "·√b" : "")
                        if warmupSteps > 0 && completedSteps < warmupSteps {
                            lrStr += "·warmup(\(completedSteps)/\(warmupSteps))"
                        }
                        let spMsStr: String
                        if let sp = ratioSnap.selfPlayMsPerMove {
                            spMsStr = String(format: "%.2f", sp)
                        } else {
                            spMsStr = "--"
                        }
                        let trMsStr: String
                        if let tr = ratioSnap.trainingMsPerMove {
                            trMsStr = String(format: "%.2f", tr)
                        } else {
                            trMsStr = "--"
                        }
                        // moves/hour companions to prod/cons (which are
                        // pos/sec). Same rolling 60-s window — these are
                        // a pure unit conversion, exposed here so the
                        // [STATS] line and result.json carry the rate in
                        // the unit a human asks for ("how many moves per
                        // hour are we training on?"). `prod` is the
                        // EMITTED rate (post-draw-filter, the rate the
                        // replay-ratio target compares against);
                        // `prodRaw` is the raw GPU rate. At default
                        // `selfPlayDrawKeepFraction = 1.0` they match.
                        let spMovesPerHour = ratioSnap.productionRate * 3600.0
                        let trainMovesPerHour = ratioSnap.consumptionRate * 3600.0
                        let ratioStr = String(format: "target=%.2f cur=%.2f prod=%.1f prodRaw=%.1f cons=%.1f spRate=%.0f/hr trainRate=%.0f/hr auto=%@ delay=%dms spDelay=%dms spMs=%@ trMs=%@ workers=%d drawKeep=%.2f",
                                              ratioSnap.targetRatio, ratioSnap.currentRatio,
                                              ratioSnap.productionRate, ratioSnap.producedRate, ratioSnap.consumptionRate,
                                              spMovesPerHour, trainMovesPerHour,
                                              ratioSnap.autoAdjust ? "on" : "off",
                                              ratioSnap.computedDelayMs, ratioSnap.computedSelfPlayDelayMs,
                                              spMsStr, trMsStr, ratioSnap.workerCount, drawKeepFrac)
                        let outcomeStr = String(format: "wMate=%d bMate=%d stale=%d 50mv=%d 3fold=%d insuf=%d",
                                                parallelSnap.whiteCheckmates, parallelSnap.blackCheckmates,
                                                parallelSnap.stalemates, parallelSnap.fiftyMoveDraws,
                                                parallelSnap.threefoldRepetitionDraws, parallelSnap.insufficientMaterialDraws)
                        let cfgStr = "batch=\(sessionTrainingBatchSize) lr=\(lrStr) promote>=\(String(format: "%.2f", livePromoteThreshold)) arenaGames=\(liveTournamentGames) arenaAutoSec=\(Int(arenaAutoSec)) workers=\(workerN) stepLineSec=\(String(format: "%g", stepLineIntervalSec))"
                        let regStr = String(
                            format: "clip=%.1f decay=%.0e drop=%.2f ent=%.1e illM=%.1e drawPen=%.3f pLossW=%.2f vLossW=%.2f μ=%.2f negAdvLoss=%@",
                            gradClip,
                            weightDec,
                            dropRate,
                            entropyCoeff,
                            illegalMassW,
                            drawPen,
                            policyW,
                            valueW,
                            momentum,
                            negativeAdvantageLoss.logToken
                        ) + " " + policySmoothingConfig.policyLabelSmoothingLogFields
                            + " " + policySmoothingConfig.engramTableLogFields
                            + " " + policySmoothingConfig.engramProjectionDecayLogFields
                        // Average game length: lifetime and rolling-
                        // window (`recentWindow`, currently 1 minute).
                        // `selfPlayPositions` counts every ply played,
                        // so dividing by the number of completed games
                        // gives the mean plies-per-game. Rolling avg
                        // tracks recent behavior; lifetime avg catches
                        // longer-term drift.
                        let lifetimeAvgLen: Double = parallelSnap.selfPlayGames > 0
                        ? Double(parallelSnap.selfPlayPositions) / Double(parallelSnap.selfPlayGames)
                        : 0
                        let rollingAvgLen: Double = parallelSnap.recentGames > 0
                        ? Double(parallelSnap.recentMoves) / Double(parallelSnap.recentGames)
                        : 0
                        let p50Str: String
                        let p95Str: String
                        if let p50 = parallelSnap.gameLenP50 {
                            p50Str = String(p50)
                        } else {
                            p50Str = "--"
                        }
                        if let p95 = parallelSnap.gameLenP95 {
                            p95Str = String(p95)
                        } else {
                            p95Str = "--"
                        }
                        let gameLenStr = String(format: "avgLen=%.1f rollingAvgLen=%.1f p50=\(p50Str) p95=\(p95Str)", lifetimeAvgLen, rollingAvgLen)
                        // New encoding/gradient-health signals.
                        let playedProbStr: String
                        if let pm = trainingSnap.rollingPlayedMoveProb {
                            playedProbStr = String(format: "%.4f", pm)
                        } else {
                            playedProbStr = "--"
                        }
                        // Advantage-sign-conditional played-move
                        // probabilities. Under a working training loop
                        // `posAdv` rises above `1/policySize` and
                        // `negAdv` falls — divergence between the two
                        // is the real action-index/direction-of-
                        // learning signal (the unconditional
                        // `playedMoveProb` is ambiguous under adv-
                        // normalized loss). The `skip=K/N` suffix
                        // reports how many steps in the rolling window
                        // dropped out because their batch had no
                        // positions on that side of A — that's the
                        // effective sample count behind the mean.
                        let condWindowSize = trainingSnap.rollingPlayedMoveCondWindowSize
                        let playedProbPosStr: String
                        if let pm = trainingSnap.rollingPlayedMoveProbPosAdv {
                            playedProbPosStr = String(
                                format: "%.4f(skip=%d/%d)",
                                pm,
                                trainingSnap.rollingPlayedMoveProbPosAdvSkipped,
                                condWindowSize
                            )
                        } else {
                            playedProbPosStr = String(
                                format: "--(skip=%d/%d)",
                                trainingSnap.rollingPlayedMoveProbPosAdvSkipped,
                                condWindowSize
                            )
                        }
                        let playedProbNegStr: String
                        if let pm = trainingSnap.rollingPlayedMoveProbNegAdv {
                            playedProbNegStr = String(
                                format: "%.4f(skip=%d/%d)",
                                pm,
                                trainingSnap.rollingPlayedMoveProbNegAdvSkipped,
                                condWindowSize
                            )
                        } else {
                            playedProbNegStr = String(
                                format: "--(skip=%d/%d)",
                                trainingSnap.rollingPlayedMoveProbNegAdvSkipped,
                                condWindowSize
                            )
                        }
                        let pLogitMaxStr: String
                        if let pm = trainingSnap.rollingPolicyLogitAbsMax {
                            pLogitMaxStr = String(format: "%.3f", pm)
                        } else {
                            pLogitMaxStr = "--"
                        }
                        // Each head's shared logit offset, read before the
                        // loss centers it. Should hold steady.
                        let pLogitMeanStr: String
                        if let mean = trainingSnap.rollingPolicyLogitMean {
                            pLogitMeanStr = String(format: "%+.4f", mean)
                        } else {
                            pLogitMeanStr = "--"
                        }
                        let vLogitMeanStr: String
                        if let mean = trainingSnap.rollingValueLogitMean {
                            vLogitMeanStr = String(format: "%+.4f", mean)
                        } else {
                            vLogitMeanStr = "--"
                        }
                        // Advantage distribution summary. Lots of
                        // fields but they go in one parenthesized
                        // block in the line so grep for
                        // "adv=(" when analyzing.
                        func advFmt(_ d: Double?) -> String {
                            guard let d else { return "--" }
                            return String(format: "%+.4f", d)
                        }
                        func advFracFmt(_ d: Double?) -> String {
                            guard let d else { return "--" }
                            return String(format: "%.2f", d)
                        }
                        let advStr = "mean=\(advFmt(trainingSnap.rollingAdvMean)) std=\(advFmt(trainingSnap.rollingAdvStd)) min=\(advFmt(trainingSnap.rollingAdvMin)) max=\(advFmt(trainingSnap.rollingAdvMax)) frac+=\(advFracFmt(trainingSnap.rollingAdvFracPositive)) fracSmall=\(advFracFmt(trainingSnap.rollingAdvFracSmall)) p05=\(advFmt(trainingSnap.advantageP05)) p50=\(advFmt(trainingSnap.advantageP50)) p95=\(advFmt(trainingSnap.advantageP95))"
                        let legalMassStr: String
                        let top1LegalStr: String
                        let pEntLegalStr: String
                        if let lm = legalMassOverride {
                            legalMassStr = String(format: "%.4f", lm.legalMass)
                            top1LegalStr = String(format: "%.2f", lm.top1LegalFraction)
                            pEntLegalStr = String(format: "%.4f", lm.legalEntropy)
                        } else {
                            legalMassStr = "--"
                            top1LegalStr = "--"
                            pEntLegalStr = "--"
                        }
                        // Surface the most-recent batch unique-position
                        // ratio so it scrolls past the eye in the same
                        // line as pEnt / gNorm. Reads NaN until the
                        // first stats-collection batch lands.
                        let bufUniqStr: String
                        let bufUniqPct = trainer.lastBatchStatsUniquePct
                        if !bufUniqPct.isNaN {
                            bufUniqStr = String(format: "%.4f", bufUniqPct)
                        } else {
                            bufUniqStr = "--"
                        }
                        // Pre-constraint replay-buffer composition (the
                        // post-constraint distribution of an actual sampled
                        // batch is the [BATCH-STATS] line). lenG = game-weighted
                        // mean game length, lenP = position-weighted (= E[L²]/E[L]).
                        let compStr = String(
                            format: "games=%.0f lenG=%.1f lenP=%.1f W=%.3f D=%.3f L=%.3f",
                            bufComp.gameWeightedResidentGameCount,
                            bufComp.meanGameLengthPerGame,
                            bufComp.meanGameLengthPerSampledPosition,
                            bufComp.winFraction, bufComp.drawFraction, bufComp.lossFraction
                        )
                        // Realized sampled-batch composition (rolling mean over
                        // the training-step window) — the post-constraint
                        // counterpart to the pre-constraint buffer `comp=` above,
                        // and the exact pair the game-length / draw-rate chart
                        // tiles plot against the self-play series.
                        let sampBatchLenStr = trainingSnap.rollingSampledBatchGameLength
                            .map { String(format: "%.1f", $0) } ?? "--"
                        let sampBatchDrawStr = trainingSnap.rollingSampledBatchDrawFraction
                            .map { String(format: "%.3f", $0) } ?? "--"
                        let sampBatchStr = "len=\(sampBatchLenStr) D=\(sampBatchDrawStr)"
                        // Per-step timing means over the rolling timing
                        // window. Splits `recentStepMs` into prep/gpu/
                        // read/queueWait/step so a slowdown can be
                        // attributed to one component (CPU prep, GPU
                        // compute, readback marshalling, executor
                        // queue backlog, or unaccounted overhead).
                        let timingStr: String
                        if let stepMs = trainingSnap.recentStepMs {
                            let prep = trainingSnap.recentDataPrepMs ?? 0
                            let gpu = trainingSnap.recentGpuRunMs ?? 0
                            let read = trainingSnap.recentReadbackMs ?? 0
                            let wait = trainingSnap.recentQueueWaitMs ?? 0
                            timingStr = String(
                                format: "step=%.1f gpu=%.1f prep=%.2f read=%.2f wait=%.2f n=%d",
                                stepMs, gpu, prep, read, wait, trainingSnap.recentTimingSamples
                            )
                        } else {
                            timingStr = "n=0"
                        }

                        // Process resident memory + delta since previous
                        // [STATS] tick. The delta lets a reader see
                        // sustained leak rate (e.g. "+8 MB / minute")
                        // at a glance rather than having to diff two
                        // log lines mentally.
                        let rssBytes = DiagSampler.currentResidentBytes()
                        let drss: Int64 = prevRssBytes == 0
                            ? 0
                            : Int64(rssBytes) - Int64(prevRssBytes)
                        prevRssBytes = rssBytes
                        let memStr = String(
                            format: "rss=%.2fGB drss=%+.1fMB",
                            Double(rssBytes) / 1024.0 / 1024.0 / 1024.0,
                            Double(drss) / 1024.0 / 1024.0
                        )

                        // VM region count + IOAccelerator-tagged
                        // subset. Cost ~1-3 ms per call; safe at this
                        // 60 s cadence. Each AGX-mapped GPU buffer
                        // shows up as one IOAccelerator region, so
                        // `vmAccel` growing in step with `trMs` is
                        // direct evidence that the per-`commit` cost
                        // is climbing in the kernel's residency walk.
                        let vm = DiagSampler.currentVMRegionCount()
                        let dvmTotal = prevVmTotal == 0
                            ? 0
                            : Int64(vm.total) - Int64(prevVmTotal)
                        let dvmAccel = prevVmIoAccel == 0
                            ? 0
                            : Int64(vm.ioAccelerator) - Int64(prevVmIoAccel)
                        prevVmTotal = vm.total
                        prevVmIoAccel = vm.ioAccelerator
                        let vmStr = String(
                            format: "total=%u dtotal=%+d ioAccel=%u dioAccel=%+d",
                            vm.total, dvmTotal, vm.ioAccelerator, dvmAccel
                        )

                        // Trainer feed-cache size. Stable at 1 means
                        // the trainer is calling MPSGraph with one
                        // feed shape (so any pipeline accumulation in
                        // MPSGraph is not because we're varying our
                        // inputs).
                        let shapesStr = "feedCache=\(trainer.feedCacheCount)"

                        // KL block. Present only when the probe is enabled AND
                        // has produced at least one sample, so its absence is
                        // unambiguous rather than reading as a zero.
                        let klStr: String = {
                            guard let klMean = trainingSnap.rollingKLMean else { return "" }
                            let sd = trainingSnap.rollingKLStdDev ?? 0
                            let ratio = klMean > 0 ? sd / klMean : 0
                            return String(format: " kl=%.3e klSd=%.3e klSd/kl=%.2f", klMean, sd, ratio)
                        }()
                        // The relative gradient cap over the steps since the
                        // previous line, from the trainer's own history (read
                        // on its queue between steps). A failed read is
                        // reported on the line, never papered over.
                        let gradientCapReading: GradientCapStepLineReading?
                        let gradientCapFields: String
                        // The advantage-power reading covers the same steps
                        // as the gradient-cap reading when the history was
                        // read, else the steps through the clock read above.
                        var advantagePowerThrough = completedSteps
                        do {
                            let history = try await trainer.exportGradNormHistory()
                            let through = history.lastTrainerStep ?? completedSteps
                            advantagePowerThrough = through
                            // A history restore since the previous line (a
                            // promotion's rewind, or the resume's restore)
                            // restarts the window at the restored clock, so
                            // each step is reported exactly once.
                            var window = gradientCapWindow ?? GradientCapStepLineWindow(startTrainerStep: runStartTrainerStep)
                            let restorePoint = trainer.gradNormHistoryRestorePoint
                            if restorePoint.generation != gradientCapRestoreGeneration {
                                window.rewind(toTrainerStep: restorePoint.trainerStep)
                                gradientCapRestoreGeneration = restorePoint.generation
                            }
                            let reading = window.take(history: history, throughTrainerStep: through, fedCap: history.lastFedCap)
                            gradientCapWindow = window
                            gradientCapReading = reading
                            gradientCapFields = reading.logFields
                        } catch {
                            gradientCapReading = nil
                            gradientCapFields = " gCap=unavailable(\(error.localizedDescription))"
                        }
                        let advantagePowerReading = trainer.advantagePowerLog.take(throughTrainerStep: advantagePowerThrough)
                        let line = "[STATS] elapsed=\(elapsedStr) steps=\(trainingSnap.stats.steps) spGames=\(parallelSnap.selfPlayGames) spMoves=\(parallelSnap.selfPlayPositions) spGamesEm=\(parallelSnap.emittedGames) spMovesEm=\(parallelSnap.emittedPositions) \(gameLenStr) buffer=\(bufCount)/\(bufCap) pLoss=\(policyStr) pLossWin=\(pLossWinStr) pLossLoss=\(pLossLossStr) vLoss=\(valueStr) pEnt=\(entropyStr) pIllM=\(illegalPenaltyStr) gNorm=\(gradNormStr)\(gradientCapFields) vNorm=\(vNormStr) μ=\(muStr)\(klStr) pwNorm=\(pwNormStr) pLogitAbsMax=\(pLogitMaxStr) pLogitMean=\(pLogitMeanStr) vLogitMean=\(vLogitMeanStr) playedMoveProb=\(playedProbStr) playedMoveProbPosAdv=\(playedProbPosStr) playedMoveProbNegAdv=\(playedProbNegStr) legalMass=\(legalMassStr) top1Legal=\(top1LegalStr) pEntLegal=\(pEntLegalStr) vMean=\(vMeanStr) vAbs=\(vAbsStr) pW=\(pWStr) pD=\(pDStr) pL=\(pLStr) adv=(\(advStr)) sp.tau=\(spTau) ar.tau=\(arTau) diversity=\(divStr) ratio=(\(ratioStr)) outcomes=(\(outcomeStr)) bufUniq=\(bufUniqStr) comp=(\(compStr)) sampBatch=(\(sampBatchStr)) \(cfgStr) reg=(\(regStr)) timing=(\(timingStr)) mem=(\(memStr)) vm=(\(vmStr)) shapes=(\(shapesStr)) build=\(BuildInfo.buildNumber) trainer=\(trainerID) champion=\(championID)"
                            + advantagePowerReading.logFields
                        SessionLogger.shared.log(line)
                        // Per-layer optimizer dynamics of the newest sampled
                        // step since the previous [STATS] line
                        // (`TrainingDynamics.swift`); the line names that step.
                        let dynamics = trainer.dynamicsLog.takeStepLineSample(
                            lineTrainerStep: trainer.completedTrainSteps, requiringStep: nil)
                        SessionLogger.shared.log(dynamics.line)

                        // [DRAW-WATCH] summary — piggyback on the same
                        // periodic cadence. Rolling 30-min window
                        // (matches the chart tile). "--" for the
                        // precision metric until the first non-cap
                        // flagged game completes inside the window.
                        let drawSnap = drawWatch.snapshot()
                        let dwPctG = drawSnap.fractionOfGamesFlagged.map { String(format: "%.1f%%", $0 * 100) } ?? "--"
                        let dwAcc = drawSnap.flagDrawAccuracy.map { String(format: "%.1f%%", $0 * 100) } ?? "--"
                        SessionLogger.shared.log(
                            "[DRAW-WATCH] summary window=30min N=\(drawSnap.totalGames) flagged=\(drawSnap.flaggedGames) games=\(dwPctG) →draw=\(dwAcc)"
                        )

                        // CLI `--output` capture: one StatsLine per
                        // `[STATS]` log emit. All values come from the
                        // same thread-safe snapshots the log line just
                        // used, so the JSON and the log stay perfectly
                        // consistent. No-op when `recorder == nil`.
                        if let recorder {
                            // The run's lineage as of this tick: the row's
                            // totals, and the record results.json reports
                            // (the last tick's is the run's final lineage).
                            let lineageNow: (totals: LineageTracker.Totals, record: LineageRecord)?
                            do {
                                lineageNow = try await MainActor.run {
                                    try self.lineageForResults()
                                }
                            } catch {
                                SessionLogger.shared.log("[RESULTS] lineage for results.json unavailable at step \(completedSteps): \(error.localizedDescription); this row records no lineage totals")
                                lineageNow = nil
                            }
                            if let lineageNow {
                                recorder.setFinalLineage(lineageNow.record, checkpointSHA256: nil)
                            }
                            var entry = CliTrainingRecorder.StatsLine(
                                elapsedSec: elapsedTarget,
                                steps: trainingSnap.stats.steps,
                                selfPlayGames: parallelSnap.selfPlayGames,
                                positionsTrained: parallelSnap.selfPlayPositions,
                                emittedGames: parallelSnap.emittedGames,
                                emittedPositions: parallelSnap.emittedPositions,
                                selfPlayDrawKeepFraction: drawKeepFrac,
                                selfPlayMaxPliesPerGame: maxPliesCap,
                                maxPliesDropped: parallelSnap.maxPliesDropped,
                                avgLen: lifetimeAvgLen,
                                rollingAvgLen: rollingAvgLen,
                                gameLenP50: parallelSnap.gameLenP50,
                                gameLenP95: parallelSnap.gameLenP95,
                                bufferCount: bufCount,
                                bufferCapacity: bufCap,
                                policyLoss: trainingSnap.rollingPolicyLoss,
                                valueLoss: trainingSnap.rollingValueLoss,
                                policyEntropy: trainingSnap.rollingPolicyEntropy,
                                policyIllegalMassPenalty: trainingSnap.rollingIllegalMassPenalty,
                                gradGlobalNorm: trainingSnap.rollingGradGlobalNorm,
                                policyHeadWeightNorm: trainingSnap.rollingPolicyHeadWeightNorm,
                                policyLogitAbsMax: trainingSnap.rollingPolicyLogitAbsMax,
                                playedMoveProb: trainingSnap.rollingPlayedMoveProb,
                                playedMoveProbPosAdv: trainingSnap.rollingPlayedMoveProbPosAdv,
                                playedMoveProbPosAdvSkipped: trainingSnap.rollingPlayedMoveProbPosAdvSkipped,
                                playedMoveProbNegAdv: trainingSnap.rollingPlayedMoveProbNegAdv,
                                playedMoveProbNegAdvSkipped: trainingSnap.rollingPlayedMoveProbNegAdvSkipped,
                                playedMoveCondWindowSize: trainingSnap.rollingPlayedMoveCondWindowSize,
                                legalMass: legalMassOverride.map { Double($0.legalMass) },
                                top1LegalFraction: legalMassOverride.map { Double($0.top1LegalFraction) },
                                legalEntropy: legalMassOverride.map { Double($0.legalEntropy) },
                                policyLossWin: trainingSnap.rollingPolicyLossWin,
                                policyLossLoss: trainingSnap.rollingPolicyLossLoss,
                                batchStats: trainer.lastBatchStatsSummary.map { s in
                                    var bucketMixDict: [String: Int] = [:]
                                    for (i, def) in ReplayBufferAnalyzer.materialBuckets.enumerated()
                                        where i < s.materialBucketCounts.count {
                                        bucketMixDict[def.label] = s.materialBucketCounts[i]
                                    }
                                    return CliTrainingRecorder.BatchStatsSnapshot(
                                        step: s.step,
                                        batchSize: s.batchSize,
                                        samplingConstraints: CliTrainingRecorder.BatchStatsSnapshot.SamplingConstraintsSnapshot(
                                            applied: s.samplingConstraintsApplied,
                                            maxPerGame: s.samplingConstraints.maxPerGame,
                                            maxDrawPct: s.samplingConstraints.maxDrawPercent,
                                            targetLength: s.samplingConstraints.targetMeanGameLengthPlies,
                                            stratifyByMaterial: s.samplingConstraints.materialBucketWeights != nil
                                        ),
                                        uniqueCount: s.uniqueCount,
                                        uniquePct: s.uniquePct,
                                        dupMax: s.dupMax,
                                        dupDistribution: Dictionary(uniqueKeysWithValues:
                                            s.dupDistribution.map { (String($0.key), $0.value) }
                                        ),
                                        phaseByPlyHistogram: s.phaseByPlyHistogram,
                                        phaseByMaterialHistogram: s.phaseByMaterialHistogram,
                                        gameLengthHistogram: s.gameLengthHistogram,
                                        samplingTauHistogram: s.samplingTauHistogram,
                                        workerIdHistogram: s.workerIdHistogram,
                                        outcomeHistogram: s.outcomeHistogram,
                                        phaseByPlyXOutcomeHistogram: s.phaseByPlyXOutcomeHistogram,
                                        bufferUniquePositions: s.bufferUniquePositions,
                                        bufferStoredCount: s.bufferStoredCount,
                                        bucketMix: bucketMixDict
                                    )
                                },
                                valueMean: trainingSnap.rollingValueMean,
                                valueAbsMean: trainingSnap.rollingValueAbsMean,
                                valueProbWin: trainingSnap.rollingValueProbWin,
                                valueProbDraw: trainingSnap.rollingValueProbDraw,
                                valueProbLoss: trainingSnap.rollingValueProbLoss,
                                advMean: trainingSnap.rollingAdvMean,
                                advStd: trainingSnap.rollingAdvStd,
                                advMin: trainingSnap.rollingAdvMin,
                                advMax: trainingSnap.rollingAdvMax,
                                advFracPositive: trainingSnap.rollingAdvFracPositive,
                                advFracSmall: trainingSnap.rollingAdvFracSmall,
                                advP05: trainingSnap.advantageP05,
                                advP50: trainingSnap.advantageP50,
                                advP95: trainingSnap.advantageP95,
                                spStartTau: Double(spSched.startTau),
                                spFloorTau: Double(spSched.floorTau),
                                spDecayPerPly: Double(spSched.decayPerPly),
                                arStartTau: Double(arSched.startTau),
                                arFloorTau: Double(arSched.floorTau),
                                arDecayPerPly: Double(arSched.decayPerPly),
                                diversityUniqueGames: divSnap.uniqueGames,
                                diversityGamesInWindow: divSnap.gamesInWindow,
                                diversityUniquePercent: divSnap.uniquePercent,
                                diversityAvgDivergencePly: divSnap.avgDivergencePly,
                                ratioTarget: ratioSnap.targetRatio,
                                ratioCurrent: ratioSnap.currentRatio,
                                ratioProductionRate: ratioSnap.productionRate,
                                ratioProducedRate: ratioSnap.producedRate,
                                ratioConsumptionRate: ratioSnap.consumptionRate,
                                selfPlayMovesPerHour: spMovesPerHour,
                                trainingMovesPerHour: trainMovesPerHour,
                                ratioAutoAdjust: ratioSnap.autoAdjust,
                                ratioComputedDelayMs: ratioSnap.computedDelayMs,
                                whiteCheckmates: parallelSnap.whiteCheckmates,
                                blackCheckmates: parallelSnap.blackCheckmates,
                                stalemates: parallelSnap.stalemates,
                                fiftyMoveDraws: parallelSnap.fiftyMoveDraws,
                                threefoldRepetitionDraws: parallelSnap.threefoldRepetitionDraws,
                                insufficientMaterialDraws: parallelSnap.insufficientMaterialDraws,
                                batchSize: sessionTrainingBatchSize,
                                learningRate: Double(lr),
                                promoteThreshold: livePromoteThreshold,
                                arenaGames: liveTournamentGames,
                                workerCount: workerN,
                                gradClipMaxNorm: Double(gradClip),
                                weightDecayC: Double(weightDec),
                                dropoutRate: Double(dropRate),
                                entropyRegularizationCoeff: Double(entropyCoeff),
                                drawPenalty: Double(drawPen),
                                policyLossWeight: Double(policyW),
                                valueLossWeight: Double(valueW),
                                lrEffectiveBase: cycledLRBase ?? Double(lr),
                                momentumEffective: cycledMu ?? Double(momentum),
                                lrCycleActive: cycledLRBase != nil,
                                momentumCycleActive: cycledMu != nil,
                                buildNumber: BuildInfo.buildNumber,
                                trainerID: trainerID,
                                championID: championID,
                                policyLogitMean: trainingSnap.rollingPolicyLogitMean,
                                valueLogitMean: trainingSnap.rollingValueLogitMean,
                                lrCyclePeak: cycleValues.lrPeak,
                                lrCycleTrough: cycleValues.lrTrough,
                                momentumFollowsLRCycle: cycle.momentumFollowsLRCycle,
                                policyLabelSmoothingEpsilon: Double(policySmoothingConfig.policyLabelSmoothingEpsilon),
                                policyLabelSmoothingMode: policySmoothingConfig.policyLabelSmoothingMode.logToken,
                                policyLabelSmoothingPerMove: Double(policySmoothingConfig.policyLabelSmoothingPerMove),
                                policyLabelSmoothingPerMoveCap: Double(policySmoothingConfig.policyLabelSmoothingPerMoveCap),
                                negativeAdvantagePolicyLoss: policySmoothingConfig.negativeAdvantagePolicyLoss.logToken,
                                engramTableLRMultiplier: Double(policySmoothingConfig.engramTableLRMultiplier),
                                engramTableWeightDecay: policySmoothingConfig.engramTableWeightDecay,
                                engramValueProjectionWeightDecay: policySmoothingConfig.engramValueProjectionWeightDecay,
                                engramKeyProjectionWeightDecay: policySmoothingConfig.engramKeyProjectionWeightDecay,
                                cumTrainerStep: lineageNow?.totals.cumTrainerStep,
                                cumTrainStepSec: lineageNow?.totals.cumTrainStepSec,
                                cumGames: lineageNow?.totals.cumGames
                            )
                            if let gradientCapReading {
                                entry.recordGradientCap(gradientCapReading,
                                                        settings: policySmoothingConfig.relativeGradientCap)
                            }
                            entry.recordAdvantagePower(advantagePowerReading)
                            entry.policyTailPrecision = trainer.arch.policyTailPrecision.rawValue
                            recorder.appendStats(entry)
                        }

                        // Policy-entropy alarm: fires whenever the
                        // rolling entropy (computed over the training
                        // stats window, same as logged above) is below
                        // the threshold. Co-located with the [STATS]
                        // emit so the cadence matches — the log
                        // adjacent lines always tell a consistent
                        // story. Skipped if entropy isn't yet
                        // available (training hasn't started).
                        if let entropy = trainingSnap.rollingPolicyEntropy,
                           entropy < TrainingHealthThresholds.policyEntropyAlarm {
                            SessionLogger.shared.log(
                                "[ALARM] policy entropy \(String(format: "%.4f", entropy)) < \(String(format: "%.2f", TrainingHealthThresholds.policyEntropyAlarm)) — policy may be collapsing (steps=\(trainingSnap.stats.steps))"
                            )
                        }
                        return dynamics.sample
                    }

                    // The latest legal-mass probe, refreshed on every line.
                    var lastLegalMass: ChessTrainer.LegalMassSnapshot? = nil
                    var stepLines = TrainingStepLineSchedule()
                    let lineClock = ContinuousClock()
                    let lineClockStart = lineClock.now
                    // The step of the last `[BATCH-STATS]` summary logged
                    // (`BatchStatsLogLine`'s GUI rule: log the latest summary
                    // when its step differs from this one).
                    var lastLoggedBatchStatsStep: Int? = nil
                    // `[DYNAMICS]` samples (`TrainingDynamics.swift`): the
                    // trainer computes the sums on every fixed line step by
                    // itself; this ticker cannot know the step its first line
                    // or a time-based line will fall on, so it asks for one
                    // sample at the session's first step and one
                    // `dynamicsSampleLeadSec` before each time-based line is
                    // allowed (once per interval). The line then reports that
                    // sample, a step or a few before the line, named by its
                    // own trainer step.
                    trainer.requestDynamicsSample()
                    var dynamicsRequestedForInterval = false
                    let dynamicsSampleLeadSec = 10.0

                    while !Task.isCancelled {
                        let trainingSnap = await box.snapshot()
                        let steps = trainingSnap.stats.steps
                        // No line before the session's first training step
                        // (the box starts at 0 on a fresh session and after
                        // "New Session, keep trainer"; a resumed session's
                        // box is seeded with the saved step, so its first
                        // line comes at the first poll). The line itself is
                        // keyed on the trainer's clock.
                        if steps > 0 {
                            let intervalSec = await MainActor.run { TrainingParameters.shared.stepLineIntervalSec }
                            let pollElapsedSec = TrainingStepLineSchedule.seconds(lineClock.now - lineClockStart)
                            if !dynamicsRequestedForInterval,
                               let remaining = stepLines.secondsUntilIntervalLine(elapsedSec: pollElapsedSec, intervalSec: intervalSec),
                               remaining <= dynamicsSampleLeadSec {
                                trainer.requestDynamicsSample()
                                dynamicsRequestedForInterval = true
                            }
                            let due = stepLines.guiPollLineDue(
                                sessionSteps: steps,
                                trainerStep: trainer.completedTrainSteps,
                                elapsedSec: pollElapsedSec,
                                carriesDiagnostics: trainingSnap.rollingPolicyEntropy != nil,
                                intervalSec: intervalSec)
                            if due != nil {
                                // Any line restarts the interval.
                                dynamicsRequestedForInterval = false
                            }
                            if due != nil {
                                if buffer.count >= legalMassSampleSize, let probeNet = probeInferenceForProbes {
                                    do {
                                        lastLegalMass = try await trainer.legalMassSnapshot(
                                            replayBuffer: buffer,
                                            sampleSize: legalMassSampleSize,
                                            inferenceNetwork: probeNet
                                        )
                                        // Mirror to @State so the chart-sample
                                        // heartbeat can render the legal-entropy
                                        // trace at its own cadence.
                                        let snap = lastLegalMass
                                        await MainActor.run {
                                            self.realLastLegalMassSnapshot = snap
                                        }
                                    } catch {
                                        lastLegalMass = nil
                                        SessionLogger.shared.log(
                                            "[STATS-ERR] legalMassSnapshot failed at step \(steps): \(error.localizedDescription)"
                                        )
                                    }
                                }
                                let elapsed = Date().timeIntervalSince(sessionStart)
                                let dynamicsSample = await logOne(elapsedTarget: elapsed, legalMassOverride: lastLegalMass,
                                                                  stepLineIntervalSec: intervalSec)
                                let summary = trainer.lastBatchStatsSummary
                                if let batchStatsLine = BatchStatsLogLine.line(summary: summary,
                                                                               lastLoggedStep: lastLoggedBatchStatsStep) {
                                    SessionLogger.shared.log(batchStatsLine)
                                    lastLoggedBatchStatsStep = summary?.step
                                }
                                for line in await LayerHealthLog.live(trainer: trainer).lines {
                                    SessionLogger.shared.log(line)
                                }
                                // Engram row usage, gate, table norms and
                                // gradient share since the previous line, and
                                // rules 15–19 (Engram models only), under the
                                // health settings in force now.
                                if trainer.arch.engram != nil {
                                    let config = await healthResolveConfig()
                                    let evaluation = await EngramRunTelemetry.stepLine(
                                        trainer: trainer, dynamicsSample: dynamicsSample, health: config.map { (healthMonitor, $0) },
                                        recorder: recorder, log: { SessionLogger.shared.log($0) },
                                        healthLog: GuiTrainingHealthWorker.logSink)
                                    if let evaluation {
                                        recorder?.appendAlarmEvents(evaluation.events)
                                        healthDeliver(healthMonitor)
                                    }
                                }
                            }
                        }
                        // Short poll — a training step at typical throughput
                        // completes in 50-200 ms, so a fixed line lands on
                        // (or within a poll of) its step.
                        do {
                            try await Task.sleep(for: .milliseconds(50))
                        } catch {
                            return
                        }
                    }
                }

                // Headless CLI deadline. Armed whenever the run
                // started with `--train` AND `training_time_limit`
                // is set — the time limit is the primary driver of
                // output generation and exit, regardless of
                // whether `--output <file>` was supplied. When
                // `--output` is present the JSON snapshot is
                // written to that file (checked before the run; see
                // `CliResultsOutput`); when absent
                // the snapshot goes to stdout so the user can
                // redirect or pipe it. Outside of `--train` mode
                // (interactive use) the deadline is ignored — the
                // user is driving the UI and an unexpected
                // termination would be hostile.
                //
                // On wake-up the task takes the run's termination claim
                // and hands off to `AutoTrainTermination`, which writes the
                // snapshot, drains the session log and ends the process
                // (see its doc for why that is `_exit`). The deadline, the
                // step limit, the collapse detector and an early stop all
                // share the claim, so exactly one of them writes and exits.
                if isAutoTrainRun, let autoTrainTermination, let deadlineSec = cliTrainingTimeLimitSec, deadlineSec > 0 {
                    group.addTask(priority: .utility) {
                        do {
                            try await Task.sleep(for: .seconds(deadlineSec))
                        } catch {
                            // Cancelled before the deadline hit —
                            // session ended for another reason.
                            return
                        }
                        if Task.isCancelled { return }
                        guard autoTrainTermination.claim() else { return }
                        autoTrainTermination.writeResultsAndExit(
                            reason: .timerExpired, trigger: "training_time_limit=\(deadlineSec)s reached",
                            elapsed: Date().timeIntervalSince(runStart))
                    }
                }

                // `training_step_limit` watcher — the step-denominated twin
                // of the time-limit task above. Polls the trainer's
                // completed-step counter (SyncBox-backed, safe off-main) at
                // a coarse cadence; on crossing the budget it writes the
                // snapshot and exits with `step_limit_reached`. Both
                // budgets may be armed; whichever claims termination first
                // writes and exits, the other returns without writing (see
                // `AutoTrainTermination.claim`).
                if isAutoTrainRun, let autoTrainTermination, let stepLimit = cliTrainingStepLimit, stepLimit > 0 {
                    group.addTask(priority: .utility) {
                        while !Task.isCancelled {
                            do {
                                try await Task.sleep(for: .seconds(2))
                            } catch {
                                return
                            }
                            let steps = trainer.completedTrainSteps
                            guard steps >= stepLimit else { continue }
                            guard autoTrainTermination.claim() else { return }
                            autoTrainTermination.writeResultsAndExit(
                                reason: .stepLimitReached,
                                trigger: "training_step_limit=\(stepLimit) reached at steps=\(steps)",
                                elapsed: Date().timeIntervalSince(runStart))
                        }
                    }
                }

                // Legal-mass collapse detector. Runs in every session
                // (interactive or --train), probes at 60 s cadence
                // with a 120 s grace period measured from the first
                // observed SGD step (i.e. earliest possible detection
                // is training_start + 120 s), flags the collapse
                // banner once the network has shown
                // `illegalMass > 0.99` for `collapseProbesToAbort`
                // consecutive probes. In interactive mode we stop at
                // the banner — the user sees it and decides what to
                // do. In --train mode we ALSO write the snapshot with
                // `termination_reason = legal_mass_collapse` and exit
                // the process (status 0 — a clean early abort, not a
                // crash; scripting distinguishes via the JSON field
                // rather than exit code per the user's spec).
                // Local "session start" for the collapse detector.
                // The --train timer task uses its own `runStart`;
                // both are set at roughly the same moment in the
                // task-group setup (drift < 1 ms) and the two are
                // only used for "elapsed since session start"
                // display in logs/alarms, so a separate declaration
                // is intentional — it keeps the detector
                // self-contained and doesn't require plumbing the
                // timer task's runStart into this closure.
                let collapseRunStart = Date()
                let collapseTermination: AutoTrainTermination? = isAutoTrainRun ? autoTrainTermination : nil
                // Configuration snapshot taken at task start. All three
                // are user-tunable via parameters JSON / @AppStorage; we
                // capture once so the running detector has stable behavior
                // even if the user edits the values mid-session (changes
                // take effect on the next training run).
                let collapseIllegalMassThreshold = TrainingParameters.shared.legalMassCollapseThreshold
                let collapseGracePeriodSec = TrainingParameters.shared.legalMassCollapseGraceSeconds
                let collapseNoImprovementProbeCount = max(1, TrainingParameters.shared.legalMassCollapseNoImprovementProbes)
                group.addTask(priority: .utility) {
                    [trainer, buffer, box, probeInferenceForProbes, collapseTermination, collapseDetector] in
                    let probeIntervalSec: UInt64 = 60
                    let sampleSize = 128
                    let gracePeriodSec: TimeInterval = collapseGracePeriodSec
                    let illegalMassThreshold: Double = collapseIllegalMassThreshold
                    let noImprovementProbeCount = collapseNoImprovementProbeCount
                    // Sliding window of recent legal-mass readings,
                    // newest at end (held in `collapseDetector`, which a
                    // session save records and a resume continues). Trip
                    // condition: window is full, every reading's
                    // illegalMass is above threshold, AND the newest
                    // legal_mass is no better than the oldest (no upward
                    // improvement across the window). This catches *stuck*
                    // collapse — slow climbs out of near-uniform won't fire
                    // even if absolute legal mass is still below threshold
                    // for a while.
                    var aborted = false
                    // The grace countdown is anchored lazily, the first
                    // time a probe observes at least one completed SGD step.
                    // The replay buffer has to fill enough for training to
                    // begin (minutes in practice), and before that first
                    // step lands, every probe on the fresh random-init
                    // network will naturally see illegalMass ≈ 0.994 —
                    // firing the alarm during that window is a false
                    // positive. Grace is measured from TRAINING start, not
                    // session start; a resumed session carries the grace it
                    // had already used.
                    while !Task.isCancelled && !aborted {
                        do {
                            try await Task.sleep(for: .seconds(probeIntervalSec))
                        } catch {
                            return
                        }
                        if Task.isCancelled { return }
                        // Training-start gate. Until this run has taken an
                        // SGD step of its own (beyond the step count it
                        // started from — a resumed session's count),
                        // reset the anchor and skip: the buffer is still
                        // filling and no learning-progress signal exists.
                        // The first qualifying probe stamps the anchor and
                        // grace is measured from there.
                        let trainingSteps = await box.snapshot().stats.steps
                        guard let trainingElapsed = collapseDetector.graceElapsed(
                            trainingSteps: trainingSteps, stepsAtRunStart: graceStepBaseline, at: Date()) else {
                            continue
                        }
                        if trainingElapsed < gracePeriodSec { continue }
                        // Session-elapsed for snapshot-write / log
                        // consistency with the timer task, which also
                        // reports `totalTrainingSeconds` as
                        // session-elapsed rather than training-elapsed.
                        let elapsed = Date().timeIntervalSince(collapseRunStart)
                        // Skip the probe if the inference network isn't
                        // available — the pollution-prone trainer-network
                        // fallback would silently corrupt BN running stats
                        // and defeat the reason we switched detectors off
                        // the trainer network in the first place.
                        guard let probeNet = probeInferenceForProbes else { continue }

                        let snap: ChessTrainer.LegalMassSnapshot?
                        do {
                            snap = try await trainer.legalMassSnapshot(
                                replayBuffer: buffer,
                                sampleSize: sampleSize,
                                inferenceNetwork: probeNet
                            )
                        } catch {
                            SessionLogger.shared.log(
                                "[STATS-ERR] collapse-detector legalMassSnapshot failed: \(error.localizedDescription)"
                            )
                            continue
                        }
                        guard let snap else { continue }
                        let illegalMass = 1.0 - snap.legalMass
                        let legalMassWindow = collapseDetector.append(
                            legalMass: snap.legalMass, capacity: noImprovementProbeCount)
                        // Window-full tripwire: we need
                        // `noImprovementProbeCount` samples before
                        // declaring "no improvement"; until then we
                        // log the probe and continue.
                        // The condition is shared with the training-health
                        // evaluator's `legal_mass_stall` rule (OD-9).
                        let probeMatches = TrainingHealthDetectorConditions.legalMassStalled(
                            legalMassRun: legalMassWindow, illegalMassThreshold: illegalMassThreshold,
                            evaluations: noImprovementProbeCount)
                        if probeMatches {
                            SessionLogger.shared.log(
                                String(format: "[ALARM] legal-mass collapse window: %d/%d probes illegalMass>%.4f, newest legalMass=%.5f ≤ oldest=%.5f",
                                    legalMassWindow.count, noImprovementProbeCount,
                                    illegalMassThreshold,
                                    legalMassWindow.last ?? 0, legalMassWindow.first ?? 0)
                            )
                            await MainActor.run {
                                // Don't clobber the divergence-suspend banner.
                                // When training has already been suspended for
                                // divergence, the network is frozen/poisoned and
                                // this probe keeps seeing the downstream symptom;
                                // raising here would replace the sticky
                                // "Training Diverged (Suspended)" banner (which
                                // explains *why* training stopped) with a
                                // secondary alarm. Mirrors the heartbeat gate.
                                guard self.trainingSuspension == nil else { return }
                                self.trainingAlarm?.raise(
                                    severity: .critical,
                                    title: "Policy Collapse (legal mass)",
                                    detail: String(format: "illegalMass>%.4f for %d probes with no improvement (legal_mass %.5f→%.5f)",
                                        illegalMassThreshold, legalMassWindow.count,
                                        legalMassWindow.first ?? 0, legalMassWindow.last ?? 0)
                                )
                            }
                        } else {
                            SessionLogger.shared.log(
                                String(format: "[LEGAL-MASS] probe ok: legalMass=%.5f illegalMass=%.4f window=%d/%d",
                                    snap.legalMass, illegalMass,
                                    legalMassWindow.count, noImprovementProbeCount)
                            )
                        }

                        if probeMatches {
                            aborted = true
                            SessionLogger.shared.log(
                                String(format: "[ALARM] legal-mass collapse confirmed: %d probes above %.4f with no improvement (legal_mass %.5f→%.5f) — aborting",
                                    legalMassWindow.count, illegalMassThreshold,
                                    legalMassWindow.first ?? 0, legalMassWindow.last ?? 0)
                            )
                            if let collapseTermination, collapseTermination.claim() {
                                collapseTermination.writeResultsAndExit(
                                    reason: .legalMassCollapse, trigger: "legal-mass collapse abort",
                                    elapsed: elapsed)
                            }
                            // Interactive session: alarm already
                            // raised, loop stays exited so we stop
                            // probing (no value continuing once a
                            // confirmed collapse has been flagged).
                        }
                    }
                }

                // Wait for all four tasks to complete (only happens
                // on cancellation since each loops forever).
                for await _ in group { }
            }

            // Flush + seal the recording corpus (if any) before teardown clears
            // its references. Blocks briefly while the serial queue drains.
            corpusRecorder?.finishAndSeal()

            await MainActor.run {
                trainingAlarm?.clear()
                realTraining = false
                realTrainingTask = nil
                isArenaRunning = false
                arenaActiveFlag = nil
                arenaTriggerBox = nil
                arenaOverrideBox = nil
                foldLineageFedCounts()
                parallelWorkerStatsBox = nil
                parallelStats = nil
                chartCoordinator?.setDiversityHistogramBars([])
                chartCoordinator?.arenaChartEvents = []
                chartCoordinator?.cancelActiveArena()
                workerCountBox = nil
                samplingScheduleBox = nil
                activeSelfPlayGate = nil
                activeTrainingGate = nil
                activeSelfPlayPauseDrops = nil
                checkpoint?.currentSessionID = nil
                checkpoint?.currentSessionStart = nil
                replayRatioController = nil
                replayRatioSnapshot = nil
                effectiveReplayRatioTarget = nil
                lastReplayRatioCompensatorAt = nil
                cliRecorder = nil
                activeRecordingCorpusID = nil
                EarlyStopCoordinator.shared.earlyStopHandler = nil
                EarlyStopCoordinator.shared.saveSessionHandler = nil
            }
        }
    }

    /// Suspend training after a divergence (non-finite loss / GPU failure /
    /// gradient blow-up) WITHOUT tearing the run down.
    ///
    /// Unlike `stopRealTraining`, this keeps the run's other tasks (heartbeat,
    /// self-play, stats ticker, arena coordinator) alive and — deliberately —
    /// does NOT clear the alarm. The trainer worker that called this returns
    /// immediately afterward (a NaN net can't keep stepping), but the session
    /// stays loaded with the banner up so the user can see what happened and
    /// reload an earlier checkpoint. `trainingSuspension` is the gate
    /// that stops the now-poisoned trainer weights from doing further harm:
    /// arenas won't run (no candidate snapshot of the NaN weights) and the
    /// 4-hour periodic autosave won't persist the diverged session.
    ///
    /// Idempotent: a second diverging step (e.g. a brief window before the
    /// worker fully unwinds) re-enters here and no-ops past the guard so the
    /// banner detail isn't churned.
    func suspendTrainingOnDivergence(reason: String) {
        // Idempotent for a divergence. A health suspension in force is
        // replaced: the worker it parked cannot diverge, so a divergence here
        // means the worker was already past its park check.
        if case .divergence? = trainingSuspension { return }
        trainingSuspension = .divergence(reason: reason)
        // Raise the banner explicitly rather than relying on the heartbeat's
        // gNorm/entropy streak detector having already tripped — an instant
        // step-1 NaN can diverge before any streak threshold is met. A distinct
        // title also makes the banner sticky: the divergence/value-head
        // auto-clear paths only clear alarms whose title they own, so a later
        // recovery streak (or a run of nil samples once stepping stops) can't
        // silently wipe this one. The user dismisses it, or an explicit Stop
        // clears it.
        trainingAlarm?.raise(
            severity: .critical,
            title: "Training Diverged (Suspended)",
            detail: "Trainer halted on a non-finite / blown-up step (\(reason)). Arenas and the 4-hour autosave are paused. Reload an earlier checkpoint or Stop."
        )
        // Close the in-progress training segment so cumulative wall-time totals
        // exclude the suspended idle (the trainer is no longer stepping).
        checkpoint?.closeActiveTrainingSegment(reason: "diverge-suspend")
        SessionLogger.shared.log("[DIVERGE] training suspended (banner kept, arenas + 4h autosave gated): \(reason)")
    }

    /// Full teardown of a Play-and-Train run — the user-initiated Stop path.
    /// Cancels the worker task group, clears any alarm banner (including a
    /// divergence-suspend banner), closes the active training segment, and
    /// disarms the periodic-save scheduler so a Stop-then-Start doesn't fire an
    /// immediate save. (A training divergence no longer routes here — it calls
    /// `suspendTrainingOnDivergence` instead, which keeps the banner and the
    /// session alive.)
    func stopRealTraining() {
        finishTrainingHealthRun()
        // No run is left to watch: apart from this run's last seconds, a
        // fault from now on belongs to no training, and the suspect weights
        // are tracked by `gpuFaultTaint`. The system-log monitor pauses until
        // the next start, after one closing poll that may still record a
        // fault from those last seconds; the stopped watch keeps it
        // actionable. (A second Stop with no run keeps the first's.)
        if let watch = gpuFaultWatch {
            stoppedRunFaultWatch = StoppedRunGPUFaultWatch(watch: watch, stoppedAt: Date())
        }
        gpuFaultWatch = nil
        GPUFaultMonitor.shared.pause()
        realTrainingTask?.cancel()
        realTrainingTask = nil
        trainingSuspension = nil
        trainingAlarm?.clear()
        // Close the in-progress training segment so cumulative wall-time
        // totals exclude post-Stop idle. If saving immediately after,
        // buildCurrentSessionState will see the segment already closed
        // and won't double-count.
        checkpoint?.closeActiveTrainingSegment(reason: "stop")
        // Disarm the periodic-save scheduler so a Stop-then-Start
        // doesn't fire an immediate save on Start. The next Start
        // constructs a fresh controller with a fresh 4-hour
        // deadline.
        periodicSaveController?.disarm()
        periodicSaveController = nil
        periodicSaveLastPollAt = nil
        periodicSaveInFlight = false
    }

    /// Restore (or clear) the probe-monitor histories on a non-continue
    /// Play-and-Train start, mirroring the chart-data seed. Pulled out
    /// of `startRealTraining` so its substantial body doesn't add to
    /// that already-large function's type-check cost. When a loaded
    /// session is present its saved snapshots are restored (or the
    /// monitors are cleared if an older session lacks them); a fresh
    /// start with no loaded session clears both. Both paths log under
    /// `[RESUME-PROBE]` so a desync is visible.
    private func restoreProbeHistoriesForStart(
        resumeState: SessionCheckpointState?
    ) {
        guard let resumed = resumeState else {
            lichessProbeHistory.clearAll()
            lichessProbeWideHistory.clearAll()
            tacticalProbeHistory.clearAll()
            SessionLogger.shared.log(
                "[RESUME-PROBE] Fresh session — probe monitors cleared"
            )
            return
        }
        if let snap = resumed.lichessProbeHistory {
            lichessProbeHistory.restore(from: snap)
            let overallCount = lichessProbeHistory.overallSeries.count
            let themeCount = lichessProbeHistory.entries.count
            let rowCount = lichessProbeHistory.latestPerPuzzleResults.count
            SessionLogger.shared.log(
                "[RESUME-PROBE] Restored Lichess probe history: \(overallCount) overall ticks, \(themeCount) themes, \(rowCount) latest puzzle rows"
            )
        } else {
            lichessProbeHistory.clearAll()
            SessionLogger.shared.log(
                "[RESUME-PROBE] No saved Lichess probe history (older session) — starting empty"
            )
        }
        if let snap = resumed.lichessProbeWideHistory {
            lichessProbeWideHistory.restore(from: snap)
            SessionLogger.shared.log(
                "[RESUME-PROBE] Restored WIDE Lichess probe history: \(lichessProbeWideHistory.overallSeries.count) overall ticks"
            )
        } else {
            lichessProbeWideHistory.clearAll()
            SessionLogger.shared.log(
                "[RESUME-PROBE] No saved WIDE Lichess probe history (older session) — starting empty"
            )
        }
        if let snap = resumed.tacticalProbeHistory {
            tacticalProbeHistory.restore(from: snap)
            let seriesCount = tacticalProbeHistory.entries.count
            SessionLogger.shared.log(
                "[RESUME-PROBE] Restored tactical probe history: \(seriesCount) probe series"
            )
        } else {
            tacticalProbeHistory.clearAll()
            SessionLogger.shared.log(
                "[RESUME-PROBE] No saved tactical probe history (older session) — starting empty"
            )
        }
    }
}
