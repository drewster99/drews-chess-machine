import SwiftUI

/// Owns long-lived session networks, lifted out of `UpperContentView` as the
/// first slice (Stage 4a) of the session-lifecycle decomposition.
///
/// **Scope of this slice.** `SessionController` holds the three life-of-app
/// inference networks the arena and the candidate-test probe run against
/// (`candidateInferenceNetwork` / `arenaChampionNetwork` / `probeInferenceNetwork`,
/// plus the probe's `ChessRunner`), and the `performBuild()` static used by the
/// build paths. These are the network pieces that have no entanglement with the
/// rest of `UpperContentView`'s `@State` — they're lazily built on the first
/// Play-and-Train start and never torn down, and the view only reads them or
/// nil-coalesces a lazy build.
///
/// **Deliberately still on the view (for now).** The champion `network` + its
/// `runner`, `networkStatus`, `isBuilding`, and the `buildNetwork(architecture:enteredInitSeed:)` /
/// `ensureChampionBuilt(arch:)` flow stay on `UpperContentView` this slice: the
/// champion-network property is named `network` and referenced ~150 places, and
/// moving it cleanly wants a property rename first so a mechanical `network` →
/// `session.network` rewrite can't collide with `network:` argument labels.
/// That, plus the trainer / arena / parallel-stats buckets and the two giant
/// orchestration methods (`startRealTraining`, `runArenaParallel`), land in
/// follow-up Stage 4 slices. At that point the popover / auto-resume /
/// checkpoint controllers can take `weak var session` to drop their own
/// view-capturing closures.
@MainActor
@Observable
final class SessionController {

    // MARK: - Champion network + build state

    /// The live champion network. `BatchedSelfPlayDriver` evaluates K
    /// active self-play games against this network per tick; Play Game /
    /// Run Forward Pass use it directly; the arena snapshots it into
    /// `arenaChampionNetwork`. `nil` until Build Network (or a load)
    /// populates it.
    var network: ChessMPSNetwork?

    /// `ChessRunner` wrapping `network`. Rebuilt whenever `network` is.
    var runner: ChessRunner?

    /// Human-readable build status / error text shown under the Build button.
    var networkStatus: String = ""

    /// True while a `performBuild()` detached task is in flight.
    var isBuilding: Bool = false

    /// Whether a champion network exists.
    var networkReady: Bool { network != nil }

    // MARK: - Tactical Probe Monitor (always-on)

    /// Shared longitudinal history of tactical-probe results. Populated
    /// by `tacticalProbeWatcher` once per 15 seconds and read by any
    /// open Tactical Probe Monitor window. Lifetime = lifetime of the
    /// session controller; closing all monitor windows doesn't drop
    /// the history, and opening a new window picks up where the
    /// previous window left off.
    let tacticalProbeHistory = TacticalProbeHistory()

    /// Periodic driver behind `tacticalProbeHistory`. Lazily created
    /// the first time `startTacticalProbeWatcher()` runs (typically
    /// from `handleBodyOnAppear` in the main view). Once started,
    /// runs for the life of the session — no-ops cleanly on each
    /// tick when `network` is still nil (waiting for the user to
    /// build / load).
    private var tacticalProbeWatcher: TacticalProbeWatcher?

    /// Per-theme history backing the 200-puzzle Lichess monitor window.
    /// Populated by `lichessProbeWatcher` on its 30-minute cadence and
    /// read by any open Lichess Probe Monitor window. Lifetime = lifetime
    /// of the session controller, same as `tacticalProbeHistory`.
    let lichessProbeHistory = LichessProbeHistory()

    /// Parallel history for the ~4,435-puzzle WIDE Lichess probe set, run
    /// alongside `lichessProbeHistory` by the same watcher off ONE weight
    /// snapshot per tick. Separate instance so the 200-set's chart and
    /// persistence stay untouched. Lifetime = session controller.
    let lichessProbeWideHistory = LichessProbeHistory()

    /// Periodic driver behind `lichessProbeHistory`. Parallel to
    /// `tacticalProbeWatcher` — lazily created on first
    /// `startLichessProbeWatcher()`, runs for the life of the session,
    /// no-ops cleanly when the chosen probe network isn't ready.
    private var lichessProbeWatcher: LichessProbeWatcher?

    /// One-shot task that, ~2 minutes after training first starts
    /// progressing, auto-exports a "start of training" snapshot of both
    /// Lichess probe sets (see `scheduleStartOfTrainingProbeExport`).
    /// Fires once per launch.
    private var startOfTrainingExportTask: Task<Void, Never>?

    /// Paths of THIS launch's start-of-training Lichess exports, set when
    /// `scheduleStartOfTrainingProbeExport` fires. nil until then. The
    /// Lichess Probe Detail window observes these (the session controller
    /// is `@Observable`) to auto-load the "compare vs session start"
    /// snapshot — using the in-memory path means there's no need to scan
    /// the export folder or guess whether a file belongs to this session.
    private(set) var currentSessionStartSet200ExportURL: URL?
    private(set) var currentSessionStartWideExportURL: URL?

    // MARK: - Inference networks (life-of-app caches)

    /// Inference-mode network used as the arena's "candidate side" player. The
    /// trainer's current SGD weights are copied into it at each arena start so
    /// the candidate plays a coherent, stable snapshot. Built lazily on the
    /// first Play-and-Train start and cached for the life of the app.
    var candidateInferenceNetwork: ChessMPSNetwork?

    /// Inference-mode network dedicated to the candidate-test probe — kept
    /// separate from `candidateInferenceNetwork` so the probe doesn't have to
    /// pause for the whole duration of every arena (which produced a visible
    /// discontinuity in the probe trajectory across arena boundaries). Built
    /// lazily, cached for the app's life.
    var probeInferenceNetwork: ChessMPSNetwork?

    /// Inference-mode network owned solely by `LichessProbeWatcher` so its
    /// 200-puzzle battery snapshot+probe cycle cannot race against the other
    /// consumers of `probeInferenceNetwork` (`TacticalProbeWatcher` and
    /// `fireCandidateProbeIfNeeded`). Two concurrent ticks sharing one inference
    /// network can overwrite each other's weight snapshot mid-battery; giving
    /// Lichess its own network sidesteps the race entirely at the cost of one
    /// extra `ChessMPSNetwork` instance. Built lazily next to
    /// `probeInferenceNetwork` on the first Play-and-Train start, cached for
    /// the app's life.
    var lichessProbeInferenceNetwork: ChessMPSNetwork?

    /// Inference-mode network owned solely by `TacticalProbeWatcher`, mirroring
    /// `lichessProbeInferenceNetwork`. Eliminates the race between the
    /// tactical 9-probe periodic watcher and `fireCandidateProbeIfNeeded`,
    /// which both used to snapshot trainer weights into `probeInferenceNetwork`
    /// and could overwrite each other mid-tick. With Tactical on its own
    /// network, `probeInferenceNetwork` is reserved for the candidate-test
    /// gap-point probe and no two consumers share weights anywhere.
    /// Built lazily next to `probeInferenceNetwork` on the first
    /// Play-and-Train start, cached for the app's life.
    var tacticalProbeInferenceNetwork: ChessMPSNetwork?

    /// `ChessRunner` wrapping `probeInferenceNetwork`, used by
    /// `fireCandidateProbeIfNeeded` via the same `performInference` path as the
    /// forward-pass demo.
    var probeRunner: ChessRunner?

    /// Inference-mode network holding a snapshot of the champion's weights for
    /// the arena's "champion side" — copied once at arena start so the live
    /// champion stays free for continuous self-play during the tournament.
    /// Built lazily, cached for the app's life.
    var arenaChampionNetwork: ChessMPSNetwork?

    // MARK: - Parallel-worker stats / diversity (Stage 4b)

    /// Live-progress snapshot from the parallel self-play workers, mirrored
    /// from `parallelWorkerStatsBox` by the UI heartbeat. `nil` outside of a
    /// Play-and-Train session.
    var parallelStats: ParallelWorkerStatsBox.Snapshot?

    /// Resident-set composition of the replay buffer (game-length means,
    /// W/D/L position fractions), mirrored from `replayBuffer.compositionSnapshot()`
    /// by the UI heartbeat. `nil` outside a Play-and-Train session.
    var bufferComposition: ReplayBuffer.CompositionSnapshot?

    /// Most recent `ReplayBuffer.sample(...)` achievement report — the
    /// post-constraint W/D/L counts, distinct game count, max samples
    /// per game, and Σ game length over the emitted batch. Mirrored
    /// from `replayBuffer.lastSamplingResult()` by the heartbeat and
    /// displayed in the "Last sampled batch" column of the Replay
    /// Sampling popover readout. `nil` until the first batch has
    /// landed in the current Play-and-Train session.
    var lastSamplingResult: ReplayBuffer.SamplingResult?

    /// Lock-protected counter box shared across the parallel self-play and
    /// training worker tasks. Workers call `recordSelfPlayGame` /
    /// `recordTrainingStep`; the heartbeat polls `snapshot()` and mirrors into
    /// `parallelStats`. Created on Play-and-Train start, `nil` otherwise.
    var parallelWorkerStatsBox: ParallelWorkerStatsBox?

    /// The lineage segment of the trainer this process is training, if any
    /// (see `SessionController+Lineage`). Not displayed.
    @ObservationIgnored var lineageTracker: LineageTracker?
    /// The batch size, pre-train fill and buffer capacity the current (or
    /// last stopped) Play-and-Train run captured at its start — the values
    /// it trains under, and the single source for them while its state is
    /// described (see `RunStartParameterCapture`). Set by
    /// `beginRunStartCapture(buffer:)` at every start, Continue included;
    /// kept through Stop, since a save between Stop and Continue describes
    /// the steps just trained; cleared only when the trainer is dropped
    /// (`dropTrainerEndingLineageSegment`). Not displayed.
    @ObservationIgnored var runStartCapture: RunStartParameterCapture?
    /// The positions the current (or last stopped) run has trained, counted
    /// at the batch each step trained at (`RunTrainedPositions`). Begun with
    /// the capture at every start, and kept and cleared with it. Not
    /// displayed itself.
    @ObservationIgnored var runTrainedPositions: RunTrainedPositions?
    /// The capture, positions count and replay buffer the latest start
    /// replaced, so a start that fails before its lineage segment begins (or
    /// whose segment cannot begin) puts all three back together for the
    /// segment it leaves in place (`restoreRunStartCaptureAfterFailedStart`).
    @ObservationIgnored var runStartStateReplacedByLatestStart: ReplacedRunStartState?
    /// Fed counts the lineage segment carried across stats boxes.
    @ObservationIgnored var lineageFedCarry = LineageFedCarry()
    /// This process's behavior fingerprint for the running trainer's
    /// numerics (`BehaviorFingerprint`), set at Play-and-Train start and
    /// recorded by every trainer-state save.
    @ObservationIgnored var runBehaviorFingerprint: BehaviorFingerprint.Record?
    /// Where the champion's current weights came from; nil when there is no
    /// champion, or its weights are still awaiting a load. Every assignment
    /// records the origin of the weights the champion now holds, which ends
    /// a replacement `noteChampionWeightsReplaced()` began.
    @ObservationIgnored var championOrigin: ChampionOrigin? {
        didSet {
            // Any other champion (a load, a rebuild, none) was not built
            // under the carried run seed.
            builtChampionRunSeed = nil
            championWeightIdentity.recordOrigin()
            championNameplate = championOrigin.map(ModelNameplate.init(championOrigin:))
        }
    }
    /// The champion's name, preset and file format for the title bar and
    /// About popover (`ModelNameplate`); nil while it has no recorded
    /// origin. Set only by `championOrigin`'s observer, so it always
    /// describes the origin of the weights the champion holds.
    private(set) var championNameplate: ModelNameplate?
    /// How the champion's weights relate to `championOrigin` and its
    /// identifier, for readers that must attribute a champion export (the
    /// analyzers' snapshots): not awaiting an origin before the export and
    /// unchanged after it means no replacement overlapped it. A model ID
    /// alone cannot say that, since every checkpoint of a run shares one.
    /// Main actor only: every replacement begins and ends here.
    @ObservationIgnored private(set) var championWeightIdentity = ChampionWeightIdentityState()
    /// How the latest Play-and-Train start got its run seed — set where the
    /// seed is resolved, read when the segment's start is noted
    /// (`noteSegmentStart`), so a "New Session, keep trainer" start records
    /// its new seed and a Continue records none. Not displayed.
    @ObservationIgnored var runSeedStartKind: RunSeedStartKind?
    /// The replay-ratio controller inputs of the latest start (B6), set
    /// where the controller is built and recorded when the segment's start
    /// is noted, at the trainer's restored clock. Not displayed.
    @ObservationIgnored var replayRatioStart: ReplayRatioInitialDelay.Resolved?

    /// Rolling-window game-diversity tracker for self-play. Fed by every
    /// self-play worker at game end; snapshot polled by the heartbeat for
    /// display and by the stats logger for `[STATS]` lines. `nil` outside a
    /// Play-and-Train session.
    var selfPlayDiversityTracker: GameDiversityTracker?

    /// The legal-mass-collapse detector's probe window and grace anchor,
    /// shared by the detector task and session saves so a resume continues
    /// them. `nil` outside a Play-and-Train session.
    @ObservationIgnored var legalMassCollapseDetector: LegalMassCollapseDetectorBox?

    /// Stealth-mode `pDraw` monitor for self-play games. Fed by the
    /// batched self-play driver inline on every per-ply forward pass;
    /// snapshot polled by the heartbeat for the chart tile. `nil`
    /// outside a Play-and-Train session. See `Training/DrawWatchTracker.swift`
    /// and `DRAW_WATCH_PLAN.md`.
    var drawWatchTracker: DrawWatchTracker?

    /// Latest `DrawWatchSnapshot` mirrored off the tracker by the
    /// heartbeat, for the chart tile and the periodic `[DRAW-WATCH]
    /// summary` log line. Nil between sessions.
    var drawWatchSnapshot: DrawWatchSnapshot?

    // MARK: - Arena coordination boxes (Stage 4b)

    /// Cancellation-aware flag set while an arena tournament is in flight. The
    /// candidate-test probe checks this and skips firing so probe and arena
    /// never contend on the candidate inference network. `nil` between
    /// Play-and-Train sessions.
    var arenaActiveFlag: ArenaActiveFlag?

    /// Trigger inbox the arena coordinator polls — set by the training
    /// worker's auto-interval check and by the Run Arena button. `nil` between
    /// Play-and-Train sessions.
    var arenaTriggerBox: ArenaTriggerBox?

    /// User-override inbox for an in-flight arena. The Abort / Promote buttons
    /// (visible only while an arena is running) write to this box;
    /// `runArenaParallel` polls it to break the game loop early and to branch
    /// on promote-vs-no-promote once the driver returns. `nil` between
    /// Play-and-Train sessions.
    var arenaOverrideBox: ArenaOverrideBox?

    /// `true` while an arena is running — mirror of `arenaActiveFlag` the
    /// heartbeat maintains for UI purposes (disabling Run Arena, suppressing
    /// on-screen probe activity).
    var isArenaRunning: Bool = false

    // MARK: - Trainer + training-run state (Stage 4d)
    //
    // The trainer is built lazily on first use. It owns its own training-mode
    // `ChessNetwork` internally (not shared with `network`), so its weight
    // updates do NOT flow into inference. Only one training mode runs at a
    // time (Train Once / Continuous Training / Play-and-Train), so there's no
    // cross-mode concurrency on the trainer.

    /// The lazily-built trainer. `nil` before the first training start.
    var trainer: ChessTrainer?

    /// Demo "Train Once" in flight.
    var isTrainingOnce: Bool = false

    /// Demo "Continuous Training" (on random data) running.
    var continuousTraining: Bool = false

    /// Handle to the demo continuous-training `Task`. Cancelled on Stop.
    var trainingTask: Task<Void, Never>?

    /// Most recent single training-step timing — mirrored from `trainingBox`
    /// by the heartbeat when the step count advances.
    var lastTrainStep: TrainStepTiming?

    /// Latest training-run stats — mirrored from `trainingBox` by the heartbeat.
    var trainingStats: TrainingRunStats?

    /// Latest training error string, if a step threw. `nil` when healthy.
    var trainingError: String?

    /// Lock-protected live-stats holder shared with the background training
    /// task (continuous or self-play). The worker writes via `recordStep` with
    /// no main-actor hop; the heartbeat polls `snapshot()` and mirrors the
    /// latest values into `trainingStats` / `lastTrainStep` /
    /// `realRollingPolicyLoss` / `realRollingValueLoss` only when the step
    /// count has advanced. `nil` outside a training run.
    var trainingBox: TrainingLiveStatsBox?

    /// `true` while a Play-and-Train (self-play) session is active.
    var realTraining: Bool = false

    /// Why training is suspended, or nil while it runs: a divergence
    /// (non-finite loss / GPU command failure / gradient blow-up) or a
    /// training-health alarm whose action stops the run. The session is
    /// deliberately NOT torn down — the banner or the health list says why,
    /// and the rest of the run (heartbeat, self-play, stats) keeps living.
    /// This is the single gate that keeps the suspended trainer from doing
    /// further harm; each gate reads the case (`TrainingSuspension`'s table:
    /// arenas and Promote Trainee Now are refused for both, the periodic
    /// autosave only for a divergence). Reset on a fresh `startRealTraining`
    /// and on `stopRealTraining`.
    var trainingSuspension: TrainingSuspension?

    /// The training-health monitor of the current Play-and-Train start (a new
    /// one at every start, a continue after Stop included). Every evaluation
    /// hop to the main actor carries the monitor it used; a hop whose monitor
    /// is not this one is from an earlier start and is ignored.
    var trainingHealthMonitor: TrainingHealthMonitor?

    /// The `--train` run's termination claim, for a health stop (nil in an
    /// interactive session, where a stop suspends training instead).
    @ObservationIgnored var trainingHealthAutoTrainStop: TrainingHealthAutoTrainStop?

    /// The current Play-and-Train start's view of the GPU fault ledger (GPU
    /// fault forensics plan, A5): a fault since the start stops training,
    /// voids an arena and refuses a save. Replaced at every start; nil
    /// before the first start of this launch and after Stop.
    @ObservationIgnored var gpuFaultWatch: GPUFaultWatch?

    /// The stopped start's watch, from Stop until the next start commits or
    /// the trainer is dropped. A fault from the run's last seconds is
    /// recorded only after Stop (by the monitor's closing poll, or a barrier
    /// after Stop); `absorbStoppedRunGPUFault` turns it into the trainer's
    /// taint.
    @ObservationIgnored var stoppedRunFaultWatch: StoppedRunGPUFaultWatch?

    /// The `--train` run's termination claim, for a GPU fault (nil in an
    /// interactive session, where a GPU fault suspends training instead).
    /// The same claim every other ending of the run takes.
    @ObservationIgnored var gpuFaultAutoTrainStop: TrainingHealthAutoTrainStop?

    /// The current start's training batch size, `[RUN]` line, and crash dumps
    /// written — what a crash dump and the results' `gpu_faults` need. Set
    /// at every start.
    @ObservationIgnored var crashDumpRunBatchSize = 0
    @ObservationIgnored var crashDumpRunProvenance: String?
    /// Crash dumps written and the trainer step training stopped at for a
    /// GPU fault, read by the results' `gpu_faults` provider at write time
    /// (from whichever thread writes them), hence the lock.
    @ObservationIgnored let gpuFaultRunRecord = SyncBox(GPUFaultRunRecord())
    /// Whether this start already wrote its GPU-fault dump (one per start;
    /// later reports of the same fault add nothing).
    @ObservationIgnored var gpuFaultDumpWritten = false

    /// Which in-memory weights a GPU fault may have damaged
    /// (`GPUFaultTaint`); outlives Stop, cleared as the weights are replaced.
    @ObservationIgnored var gpuFaultTaint: GPUFaultTaint?

    /// Handle to the Play-and-Train driver `Task`. Cancelled on Stop.
    var realTrainingTask: Task<Void, Never>?

    /// The replay buffer self-play workers fill and the trainer samples from.
    /// `nil` outside a Play-and-Train session.
    var replayBuffer: ReplayBuffer?

    /// The current run's master seed, resolved when a run starts
    /// (`RunRandomSeed.resolve`) and kept across a Stop + continue, which goes
    /// on with the same run. Every seeded stream of the run derives from it.
    /// `nil` before the first Play-and-Train start of this launch.
    var runRandomSeed: RunRandomSeed?

    /// The run seed Build Network derived the champion's init seed from,
    /// held for the first Play-and-Train start on that champion, which runs
    /// on it (`freshRunSeed`): otherwise, with `random_seed_mode` = 0, the
    /// build and its first run would each draw a seed, and the run's model
    /// could not be reproduced from the one seed its run records. Set after a
    /// build whose init seed came from a run seed (nil for an entered init
    /// seed); cleared when that start takes it and whenever the champion's
    /// origin changes (a load, another build, a failed build) or a weight
    /// replacement begins (`noteChampionWeightsReplaced`). A start that fails
    /// before its lineage segment begins leaves it in place, so the retry
    /// uses the same seed (`noteRunLineageBegan`).
    @ObservationIgnored var builtChampionRunSeed: RunRandomSeed?

    /// Serials of the current run's self-play games (each names the game's
    /// stream). Lives with `runRandomSeed`: replaced when a run starts, kept
    /// across a Stop + continue so the continued run never replays a game
    /// stream. Not view state.
    @ObservationIgnored var selfPlayGameSerials: GameSerialCounter?

    /// How many arenas the current run has started; the next arena's index
    /// in its game streams (`arena.<index>.game.<g>`). Reset with
    /// `runRandomSeed`. Not view state.
    @ObservationIgnored var arenasStartedThisRun: Int = 0

    /// `--seed` from the command line (GUI `--train`), which overrides the
    /// seed settings for every run this process starts. Set by
    /// `UpperContentView.runAutoTrainLaunchSequence`.
    var commandLineSeed: UInt64?

    /// Rolling-window averages of the most recent self-play training losses,
    /// split into the policy (outcome-weighted CE) and value (categorical
    /// CE over the W/D/L head) components. Mirrored from `trainingBox` by
    /// the heartbeat.
    var realRollingPolicyLoss: Double?
    var realRollingValueLoss: Double?

    /// Live-tunable self-play worker-count box the driver's reconcile loop
    /// reads. `nil` outside a Play-and-Train session.
    var workerCountBox: WorkerCountBox?

    // MARK: - View-facing hooks (Stage 4c)
    //
    // Until the gate / clear-display / trainer-drop logic migrates here too,
    // the build flow reaches the bits that still live on `UpperContentView`
    // through these. Wired in `UpperContentView.handleBodyOnAppear`.

    /// Returns whether some operation that should block a build is in progress
    /// (training, a continuous task, a sweep, a game, a save/load). Mirrors the
    /// view's `isBusy`.
    var isBusyProvider: () -> Bool = { false }

    /// User-facing reason string for the current busy state, shown when
    /// refusing a build. Mirrors the view's `busyReasonMessage()`.
    var busyReasonProvider: () -> String = { "Another operation is in progress." }

    /// Surfaces a "can't do that right now" alert + logs a refused-action
    /// line. Wired to `UpperContentView.refuseMenuAction(_:)`.
    var onRefuseMenuAction: (String) -> Void = { _ in }

    /// Wipes the training/sweep display state. Wired to
    /// `UpperContentView.onClearTrainingDisplay()` — called on Build (and the
    /// auto-build) because rebuilding invalidates the trainer's graph state.
    var onClearTrainingDisplay: () -> Void = { }

    /// Returns the live `GameWatcher` (the on-board game state). Stays `@State`
    /// on `UpperContentView` (SwiftUI reconstruction semantics) — `startRealTraining`
    /// reads it through this to pass into the self-play driver / child tasks.
    var gameWatcherProvider: () -> GameWatcher = { GameWatcher() }

    /// The launch-time `--parameters` config (`nil` outside `--parameters` runs).
    /// Read by `startRealTraining`'s headless path. Set in `handleBodyOnAppear`.
    var cliConfig: CliTrainingConfig?

    /// The launch-time `--output` JSON destination, checked at launch (`nil`
    /// outside `--output` runs). When non-nil, `startRealTraining` allocates
    /// `cliRecorder`. Set in `handleBodyOnAppear`.
    var cliResultsOutput: CliResultsOutput?

    /// The checkpoint controller, so a successful build can reset `lastSavedAt`
    /// (a freshly-built network has never been saved). Weak — the view keeps
    /// sole ownership; safe because both are `@State`-owned by the same
    /// never-deallocated `UpperContentView`.
    weak var checkpoint: CheckpointController?

    /// The chart coordinator (owned by `ContentView`, passed to `UpperContentView`
    /// by `let`). Set in `handleBodyOnAppear`. Strong is fine — `ContentView`
    /// never tears down, so there's no cycle to break; weak would just need an
    /// unwrap at every use. Used by the resume path (`seedChartCoordinatorFromLoadedSession`)
    /// and — once they migrate — by `startRealTraining` / `runArenaParallel` /
    /// `buildCurrentSessionState`.
    var chartCoordinator: ChartCoordinator?

    /// The training-alarm controller (banner + beep + divergence/value-head
    /// detectors). Weak — the view keeps sole ownership; safe because both are
    /// `@State`-owned by the same never-deallocated `UpperContentView`. Set in
    /// `handleBodyOnAppear`. Used by `startRealTraining` (`clear()` /
    /// `resetStreaks()`) and the legal-mass-collapse probe (`raise(...)`) once
    /// those migrate.
    weak var trainingAlarm: TrainingAlarmController?

    // MARK: - Periodic-autosave scheduler state (Stage 4l)

    /// The 4-hour periodic autosave scheduler. Created on Play-and-Train start,
    /// torn down on Stop, `nil` between sessions; polled on the heartbeat.
    var periodicSaveController: PeriodicSaveController?

    /// Last wall-clock the heartbeat polled `periodicSaveController.decide(now:)`
    /// — throttles the poll so a multi-hour deadline isn't re-checked on every
    /// heartbeat.
    var periodicSaveLastPollAt: Date?

    /// `true` while a periodic autosave's write is in flight (guards against
    /// double-firing). Separate from `checkpoint.checkpointSaveInFlight` because
    /// a periodic save runs even while the menu items stay enabled.
    var periodicSaveInFlight: Bool = false

    /// Last auto-computed step delay (auto-controller state, persisted across
    /// sessions so the next session resumes where the auto-adjuster left off).
    /// `UserDefaults`-backed. Not a training parameter — intentionally NOT in
    /// `TrainingParameters`. Not read during `body`, so a plain computed
    /// (non-observable) UserDefaults accessor is fine.
    ///
    /// nil when no auto delay was ever computed (owner decision O-20: no
    /// silent first-launch value — the controller then starts from
    /// `training_step_delay_ms`, `ReplayRatioInitialDelay`). A stored value
    /// of another type is an error, never coerced or treated as absent.
    func savedAutoComputedDelayMs() throws -> Int? {
        try Self.savedAutoComputedDelayMs(in: .standard)
    }

    /// `savedAutoComputedDelayMs()` read from `defaults` — the one reader,
    /// taking its store so a test can use a private suite.
    nonisolated static func savedAutoComputedDelayMs(in defaults: UserDefaults) throws -> Int? {
        guard let stored = defaults.object(forKey: lastAutoComputedDelayMsKey) else { return nil }
        guard let delay = stored as? Int else {
            throw ReplayRatioInitialDelay.StoredDelayError.notAnInteger(storedType: String(describing: type(of: stored)))
        }
        return delay
    }

    func setSavedAutoComputedDelayMs(_ delay: Int) {
        UserDefaults.standard.set(delay, forKey: Self.lastAutoComputedDelayMsKey)
    }

    nonisolated static let lastAutoComputedDelayMsKey = "lastAutoComputedDelayMs"

    // MARK: - Session-runtime boxes + replay-ratio compensator (Stage 4f)

    /// Live `SamplingScheduleBox` for the current Play-and-Train session — the
    /// `onChange` handlers on the tau fields push freshly-built `SamplingSchedule`s
    /// into it so edits take effect at each slot's next game boundary. `nil`
    /// between sessions.
    var samplingScheduleBox: SamplingScheduleBox?

    /// Worker-0 self-play pause gate for the current session. The checkpoint
    /// save path uses it to briefly pause champion exports. `nil` between sessions.
    var activeSelfPlayGate: WorkerPauseGate?
    /// What the running self-play driver's most recent pause dropped
    /// (`BatchedSelfPlayDriver.pauseDrops`); nil outside Play-and-Train.
    @ObservationIgnored var activeSelfPlayPauseDrops: SyncBox<DroppedInFlightGames?>?

    /// Training-worker pause gate for the current session. The checkpoint save
    /// path uses it to briefly pause trainer-weight exports. `nil` between sessions.
    var activeTrainingGate: WorkerPauseGate?

    /// Replay-ratio controller (tracks the 1-minute rolling cons/prod ratio and
    /// auto-adjusts the training step delay). Created at session start, polled
    /// by the heartbeat, cleared at session end.
    var replayRatioController: ReplayRatioController?

    /// Latest `replayRatioController` snapshot, mirrored by the heartbeat for UI.
    var replayRatioSnapshot: ReplayRatioController.RatioSnapshot?

    /// Effective replay-ratio set-point (`T_eff`) — the outer integral
    /// compensator's drifted internal target. `nil` when no session is active so
    /// teardown produces a clean re-seed on the next start. See
    /// `updateReplayRatioCompensator`.
    var effectiveReplayRatioTarget: Double?

    /// Wall-clock of the previous compensator tick — drives the `dt` for the
    /// integral update so the gain is `target-units per second`.
    var lastReplayRatioCompensatorAt: Date?

    /// Outer integral compensator for the replay-ratio controller's per-tick
    /// overhead-subtraction bias. Called every heartbeat tick while a session is
    /// live. Wraps the inner controller without modifying it: each tick, observe
    /// `gap = userTarget − snap.currentRatio`, nudge the controller's INTERNAL
    /// set-point `T_eff` in the same sign (`T_eff += k·gap·dt`), bounded to
    /// `[0.5, 5.0]·userTarget`. The user-facing parameter never moves.
    @MainActor
    func updateReplayRatioCompensator(snap: ReplayRatioController.RatioSnapshot) {
        guard realTraining, let rc = replayRatioController else {
            if effectiveReplayRatioTarget != nil {
                effectiveReplayRatioTarget = nil
                lastReplayRatioCompensatorAt = nil
            }
            return
        }
        let userTarget = TrainingParameters.shared.replayRatioTarget
        guard userTarget > 0 else { return }
        if !snap.autoAdjust {
            if effectiveReplayRatioTarget != nil {
                effectiveReplayRatioTarget = nil
                lastReplayRatioCompensatorAt = nil
            }
            return
        }
        let now = Date()
        guard let prevTeff = effectiveReplayRatioTarget,
              let prevAt = lastReplayRatioCompensatorAt else {
            effectiveReplayRatioTarget = userTarget
            lastReplayRatioCompensatorAt = now
            rc.targetRatio = userTarget
            return
        }
        guard snap.currentRatio > 0 else {
            lastReplayRatioCompensatorAt = now
            return
        }
        let dt = now.timeIntervalSince(prevAt)
        let dtClamped = min(max(dt, 0.0), 1.0)
        let gainPerSecond = 0.05
        let gap = userTarget - snap.currentRatio
        var nextTeff = prevTeff + gainPerSecond * gap * dtClamped
        let lo = 0.5 * userTarget
        let hi = 5.0 * userTarget
        if nextTeff < lo { nextTeff = lo }
        if nextTeff > hi { nextTeff = hi }
        if abs(nextTeff - prevTeff) > 0.001 {
            rc.targetRatio = nextTeff
            effectiveReplayRatioTarget = nextTeff
        }
        lastReplayRatioCompensatorAt = now
    }

    /// How in-memory state from a prior Stop is handled by `startRealTraining`.
    enum TrainingStartMode {
        /// Default path. First launch, or resuming from a
        /// `pendingLoadedSession`. Existing behavior: fresh
        /// replay buffer + counters, trainer weights come from
        /// either the loaded session's `trainer.dcmmodel` or a
        /// fresh fork of champion weights.
        case freshOrFromLoadedSession
        /// User stopped training earlier this launch and wants to
        /// pick up exactly where they left off. Reuse the existing
        /// replay buffer, parallel stats box, training stats box,
        /// session ID, tournament history, chart samples, and
        /// active trainer weights. Open a new training segment.
        case continueAfterStop
        /// User stopped training and wants a fresh session on the
        /// existing trainer's weights. Fresh replay buffer +
        /// counters + session ID, but do NOT overwrite trainer
        /// weights with the champion's.
        case newSessionKeepTrainer
        /// User stopped training and wants a fresh session starting
        /// from the champion — copy champion weights into the
        /// trainer, mint a fresh trainer generation ID, fresh
        /// replay buffer + counters + session ID.
        case newSessionResetTrainerFromChampion
    }

    /// Latest legal-mass snapshot the `[STATS]` logger computed — cached so the
    /// chart-sample heartbeat (faster cadence than the `[STATS]` tick) can render
    /// the legal-masked entropy / legal-mass series. `nil` outside a session.
    var realLastLegalMassSnapshot: ChessTrainer.LegalMassSnapshot?

    /// Whether the app launched with `--train` (headless autotrain). Set in
    /// `handleBodyOnAppear`. `startRealTraining` reads it for the headless path.
    var autoTrainOnLaunch: Bool = false

    // Batch-size sweep (startSweep / stopSweep / runSweep / sweepStatsText / bytesToGB +
    // Subsystem implementations live in extension files:
    //   • batch-size sweep actions       — SessionController+Sweep.swift
    //   • engine diagnostics             — SessionController+Diagnostics.swift
    //   • arena tournament + log-recovery — SessionController+Arena.swift
    //   • candidate-probe + inference     — SessionController+CandidateProbe.swift
    //   • checkpoint save/load/snapshot   — SessionController+Checkpoint.swift
    //   • Play-and-Train orchestration    — SessionController+Training.swift
    //   • manual "Promote Trainee Now"    — SessionController+ManualPromote.swift
    //   • tactical-probe battery          — SessionController+TacticalProbe.swift
    //   • heartbeat tick + refreshers     — SessionController+Heartbeat.swift
    // Stored properties for all of these stay here (extensions can't hold
    // stored properties).

    // MARK: - Heartbeat-related state

    /// Re-syncs the AppKit menu command hub. Wired to `{ syncMenuCommandHubState() }`.
    var onSyncMenuCommandHubState: () -> Void = { }
    /// Mirrors the live game state into the view's `gameSnapshot @State` for the
    /// on-board display. Wired to `{ gameSnapshot = await gameWatcher.asyncSnapshot() }`.
    var onUpdateGameSnapshot: () async -> Void = { }

    /// Mirror of the trainer's warmup-relevant state, refreshed by the heartbeat
    /// (top-bar Training Status chip + LR Warm-up status cell).
    struct TrainerWarmupSnapshot: Equatable {
        var completedSteps: Int
        var warmupSteps: Int
        /// Actual LR the optimizer is being fed this step — cycle value (if
        /// LR cycling is active) composed with √batch scaling and the warmup
        /// ramp. Shown live in the status bar regardless of warmup state.
        var effectiveLR: Float
        /// Actual Polyak momentum being fed this step — cycle value (if
        /// momentum cycling is active) or the static coefficient.
        var effectiveMomentum: Float
        var inWarmup: Bool { warmupSteps > 0 && completedSteps < warmupSteps }
    }
    /// Mirror of the trainer's warmup state, refreshed by the heartbeat. `nil` outside a session.
    var trainerWarmupSnap: TrainerWarmupSnapshot?

    /// Cached memory-stats line shown in the busy row, refreshed at most every
    /// `memoryStatsRefreshSec` by the heartbeat.
    var memoryStatsSnap: MemoryStatsSnapshot?
    /// Wall-clock of the most recent `memoryStatsSnap` refresh (`.distantPast` until first).
    var memoryStatsLastFetch: Date = .distantPast
    /// Previous `ProcessUsageSample` held so the heartbeat can compute %CPU/%GPU from the delta.
    var lastUsageSample: ProcessUsageSample?
    /// Wall-clock of the most recent usage refresh (`.distantPast` until first).
    var usageStatsLastFetch: Date = .distantPast
    /// Last-computed %CPU over the real wall-clock since the previous sample. `nil` until the 2nd sample.
    var cpuPercent: Double?
    /// Last-computed %GPU over the same interval. `nil` until the 2nd sample.
    var gpuPercent: Double?

    // MARK: - Batch-size sweep state

    /// Batch-size-sweep running flag.
    var sweepRunning = false
    /// The sweep driver `Task` (cancel via `stopSweep`).
    var sweepTask: Task<Void, Never>?
    /// Completed sweep rows (throughput table).
    var sweepResults: [SweepRow] = []
    /// Live sweep progress mirrored from `sweepCancelBox` by the heartbeat.
    var sweepProgress: SweepProgress?
    /// Cancel box the sweep worker polls between steps.
    var sweepCancelBox: CancelBox?
    /// Device memory caps snapshot taken at sweep start (for the header).
    var sweepDeviceCaps: MetalDeviceMemoryLimits?

    // The heartbeat (processSnapshotTimerTick / __processSnapshotTimerTick /
    // periodicSaveTick / refreshChartZoomTick / chartZoom{In,Out,EnableAuto} /
    // refresh{Memory,TrainingChart,ProgressRate,Usage}IfNeeded / formatElapsedAxis +
    // its cadence statics) moved to SessionController+Heartbeat.swift.

    /// Re-entrancy guard + throttling clock for the periodic `[TICK]` emit (stored
    /// here because extensions can't hold stored properties — see SessionController+Heartbeat.swift).
    var snapshotTickInFlight = false
    var snapshotTickLastLogAt: Date? = nil

    // MARK: - Checkpoint save / load (Stage 5a)

    /// "Champion was replaced (Load Model) since the last training run" flag — set
    /// by `loadModelFrom`, cleared by `startRealTraining`, read by the view's
    /// post-Stop three-way Start dialog to annotate the "trainer still has its
    /// pre-load weights" note.
    var championLoadedSinceLastTrainingSegment: Bool = false

    /// Tells the auto-resume controller a resume-and-start completed. Wired to
    /// `{ autoResume.markResumeFinished() }` — used by `loadSessionFrom`.
    var onResumeFinished: () -> Void = { }

    /// Returns whether some operation is in progress that should block a load
    /// (training / a continuous task / a sweep / a game / a build / a save/load).
    /// Mirrors the view's `isBuildingOrBusy()`. Wired in `handleBodyOnAppear`.
    var isBuildingOrBusyProvider: () -> Bool = { false }
    /// Clears the view's `inferenceResult @State` (the forward-pass demo result).
    /// Wired to `{ inferenceResult = nil }` — used by the load paths after new
    /// weights land so a stale result doesn't linger on the board.
    var onClearInferenceResult: () -> Void = { }

    // The save/load/snapshot/resume methods (handleSaveChampionAsModel /
    // handleSaveSessionManual / handleSaveSessionPeriodic / saveSessionInternal /
    // loadModelFrom / loadSessionFrom + pick-results / buildCurrentSessionState /
    // seedChartCoordinatorFromLoadedSession + their statics) moved to
    // SessionController+Checkpoint.swift.

    // MARK: - Tournament / arena display state (Stage 4j)

    /// Live tournament progress mirrored from `tournamentBox` by the heartbeat.
    /// Non-nil while an arena is running, `nil` otherwise.
    var tournamentProgress: TournamentProgress?

    /// Lock-protected box the arena driver task writes into after each game
    /// completes; the heartbeat polls it into `tournamentProgress`. `nil`
    /// outside an arena.
    var tournamentBox: TournamentLiveBox?

    /// All completed tournaments this session, appended after each arena
    /// finishes. In-memory only (disk persistence deferred).
    var tournamentHistory: [TournamentRecord] = []

    /// Status-bar "Score" cell display-mode toggle: `false` = percentage
    /// (`"51.2%"`), `true` = Elo-with-CI (`"+28 [+13, +34]"`). Session-local.
    var scoreStatusShowElo: Bool = false

    // MARK: - Pending loaded session (Stage 4j)

    /// A parsed `.dcmsession` loaded from disk but not yet applied. The user
    /// loads a session while Play-and-Train is stopped; the next
    /// `startRealTraining` consumes this and seeds the trainer / counters / IDs
    /// from it, then clears it.
    var pendingLoadedSession: LoadedSession?

    /// Ids (`SessionCheckpointState.SavedSettingID`) of the saved settings in
    /// `pendingLoadedSession` the user agreed to replace with the current
    /// settings, after a load stopped to show them. The resume block applies
    /// those replacements; every other saved value is restored as saved.
    var pendingLoadedSessionAcceptedReplacements: Set<String> = []

    /// A session load stopped because some of its saved settings cannot be
    /// used as found. Presented as a sheet listing each one; the user either
    /// resumes with the offered replacements or does not resume.
    var sessionSettingsReview: SessionSettingsReview?

    // MARK: - Candidate-test probe state + CLI recorder (Stage 4h)

    /// Which board the Play-and-Train view shows: `.gameRun` (the live self-play
    /// game) or `.candidateTest` (the editable forward-pass board the user
    /// watches evolve as the weights update).
    var playAndTrainBoardMode: PlayAndTrainBoardMode = .gameRun

    /// Which network the candidate-test probe runs against: `.candidate` syncs
    /// the trainer's latest weights into the dedicated probe inference network,
    /// `.champion` probes the frozen champion directly (a stable reference for
    /// confirming whether the value head is moving or stuck at init saturation).
    var probeNetworkTarget: ProbeNetworkTarget = .candidate

    /// Set when the user edits the candidate-test board (drag, side-to-move
    /// toggle, Board-picker flip) while Play-and-Train is running. The driver
    /// task checks this at natural gap points and fires a forward-pass probe.
    var candidateProbeDirty: Bool = false

    /// Wall-clock of the last candidate-test probe — combined with
    /// `candidateProbeIntervalSec` to enforce the probe cadence.
    var lastCandidateProbeTime: Date = .distantPast

    /// Number of candidate-test probes that have actually fired this session
    /// — surfaced in the training stats text so the user can confirm probes
    /// are running even when the visible arrows barely change.
    var candidateProbeCount: Int = 0

    /// Live recorder for `--output` runs. Allocated at the start of
    /// `startRealTraining` when `cliResultsOutput` is set, appended to by the
    /// stats/arena/probe paths, `nil` in normal interactive runs.
    var cliRecorder: CliTrainingRecorder?

    /// The id of the corpus the active run is recording self-play games into,
    /// or nil when recording is off. Set in `startRealTraining` and read by
    /// `buildCurrentSessionState` so the session checkpoint references the
    /// corpus by id (the corpus itself lives outside the session folder under
    /// `Corpora/`).
    var activeRecordingCorpusID: String?

    /// Label of the analysis currently running (e.g. "Value Head"), or nil when
    /// none is. Set by `beginAnalysis`/`endAnalysis`; the single-flight guard
    /// that stops concurrent Debug-menu analyses reads it, and it drives the
    /// "Analyzing…" status. `@Observable` (via the class) so UI can reflect it.
    var runningAnalysisLabel: String?

    /// Whether the Play-and-Train view should show the candidate-test forward-
    /// pass board instead of the live game. True when training is active AND
    /// (the persisted mode is `.candidateTest` OR there are >1 self-play
    /// workers — in which case the live-game board is a hidden placeholder and
    /// the picker is unavailable, so the candidate-test board is the only
    /// useful left-side output).
    var isCandidateTestActive: Bool {
        guard realTraining else { return false }
        if TrainingParameters.shared.selfPlayConcurrency > 1 { return true }
        return playAndTrainBoardMode == .candidateTest
    }

    // Candidate-probe execution (fireCandidateProbeIfNeeded / buildCliCandidateTestEvent /
    // performInference) moved to SessionController+CandidateProbe.swift.

    /// Explicit (empty) designated initializer. Every stored property above
    /// carries its own default, so the body has nothing to do — but spelling
    /// the initializer out keeps the type-checker from re-deriving and
    /// re-checking the `@Observable`-synthesized member-by-member init at
    /// every `SessionController()` call site (which, with this many observed
    /// stored properties, was a multi-hundred-millisecond hit at the one such
    /// site, `UpperContentView`'s `@State var session`).
    init() {}

    // MARK: - Tactical Probe Monitor lifecycle

    /// Idempotent. Creates and starts `tacticalProbeWatcher` on first
    /// call; subsequent calls are no-ops. Wired into the view-tree's
    /// `handleBodyOnAppear` so the watcher begins right after the main
    /// view mounts (whether or not a champion network exists yet —
    /// ticks no-op while `network == nil`).
    func startTacticalProbeWatcher() {
        guard tacticalProbeWatcher == nil else { return }
        // Match the Lichess probe's cadence (vs. this watcher's 200-step
        // default) so both forward-metric traces are sampled at the same
        // density. Cheap relative to Lichess: 9 probes, no weight snapshot.
        let w = TacticalProbeWatcher(
            sessionController: self,
            history: tacticalProbeHistory,
            triggerEverySteps: 100
        )
        tacticalProbeWatcher = w
        w.start()
    }

    /// On-demand fire of a single tactical-probe cycle. Wired to the
    /// "Probe now" button in the Tactical Probe Monitor window so the
    /// user can refresh the displayed stats without waiting for the
    /// watcher's next step-trigger boundary (see
    /// `TacticalProbeWatcher.triggerEverySteps`, default 100).
    /// No-op if the watcher hasn't been created yet (e.g. the user
    /// clicks Probe Now during the brief window between app launch
    /// and `startTacticalProbeWatcher()`).
    func triggerTacticalProbeNow() {
        tacticalProbeWatcher?.triggerOnce()
    }

    /// Idempotent. Mirror of `startTacticalProbeWatcher()` for the
    /// 200-puzzle Lichess set. Wired into `handleBodyOnAppear` so the
    /// watcher begins right after the main view mounts.
    func startLichessProbeWatcher() {
        guard lichessProbeWatcher == nil else { return }
        let w = LichessProbeWatcher(
            sessionController: self,
            history: lichessProbeHistory,
            // The WIDE longitudinal set rides the SAME watcher: one weight
            // snapshot per tick, both batteries (200 + 4,435) in ONE
            // batched forward, each recorded to its own history.
            wideProbes: LichessProbeData.wideSet,
            wideHistory: lichessProbeWideHistory,
            // Denser-than-default cadence (vs. the 400-step default) for a
            // closer forward-metric trace. Batched eval keeps the combined
            // ~4,635-position tick cheap enough to run this densely.
            triggerEverySteps: 25
        )
        lichessProbeWatcher = w
        w.start()
        scheduleStartOfTrainingProbeExport()
    }

    /// Schedule the one-shot "start of training" Lichess probe export.
    /// Idempotent per launch — a second call while the task is pending or
    /// after it fired is a no-op. Waits until the trainer's step count
    /// actually advances (training is really running, not just the view
    /// mounting), then ~2 minutes later auto-exports a snapshot of BOTH
    /// probe sets to the canonical export folder. Reuses the "Export
    /// latest…" path but suppresses its window/beep (`announce: false`)
    /// and tags the filenames so the start-of-training snapshots are easy
    /// to pick out from manual exports.
    private func scheduleStartOfTrainingProbeExport() {
        guard startOfTrainingExportTask == nil else { return }
        startOfTrainingExportTask = Task { [weak self] in
            guard let self else { return }
            // Wait for training to actually progress past wherever the
            // step counter is now (handles "view mounted before training
            // started" and session-resume, where the step is nonzero).
            let baseline = self.trainer?.completedTrainSteps ?? 0
            while !Task.isCancelled {
                do {
                    try await Task.sleep(nanoseconds: 2_000_000_000)
                } catch {
                    return
                }
                if Task.isCancelled { return }
                if let step = self.trainer?.completedTrainSteps, step > baseline {
                    break
                }
            }
            if Task.isCancelled { return }
            // Give the watcher ~2 minutes to record a start-of-training
            // tick into both histories, then export once.
            do {
                try await Task.sleep(nanoseconds: 120_000_000_000)
            } catch {
                return
            }
            if Task.isCancelled { return }
            let set200URL = LichessProbeExporter.exportLatest(
                history: self.lichessProbeHistory,
                tag: "training-start-set200",
                announce: false
            )
            let wideURL = LichessProbeExporter.exportLatest(
                history: self.lichessProbeWideHistory,
                tag: "training-start-wide",
                announce: false
            )
            // Record the written paths so the Detail window can auto-load
            // them as the "session start" comparison (observed via @Observable).
            self.currentSessionStartSet200ExportURL = set200URL
            self.currentSessionStartWideExportURL = wideURL
            SessionLogger.shared.log(
                "[TACTICAL-LICHESS] start-of-training auto-export fired"
                + " (set200=\(set200URL?.lastPathComponent ?? "skip")"
                + " wide=\(wideURL?.lastPathComponent ?? "skip"))"
            )
        }
    }

    /// On-demand fire of a single Lichess-probe cycle. Wired to the
    /// "Probe now" button in the Lichess Probe Monitor window so the
    /// user can refresh the displayed stats without waiting for the
    /// watcher's next step-trigger boundary (see
    /// `LichessProbeWatcher.triggerEverySteps`, default 200).
    func triggerLichessProbeNow() {
        lichessProbeWatcher?.triggerOnce()
    }

    // MARK: - Demo training (Train Once / Continuous Training) (Stage 4g)

    /// Returns the board state the candidate-test probe should evaluate. Wired
    /// to `UpperContentView`'s `editableState` (the free-placement forward-pass
    /// board) in `handleBodyOnAppear` — that state stays on the view because
    /// the board-editing UI mutates it directly.
    var editableStateProvider: () -> GameState = { .starting }

    /// Publishes a finished forward-pass result to the on-board display. Wired
    /// to `{ inferenceResult = $0 }` on the view.
    var onInferenceResult: (EvaluationResult) -> Void = { _ in }

    /// Batch size for the demo "Train Once" / "Continuous Training" buttons
    /// (training on random data, not self-play). Distinct from
    /// `TrainingParameters.shared.trainingBatchSize` which the Play-and-Train
    /// loop uses.
    nonisolated static let trainingBatchSize = 4096

    /// Rolling-window size for the live-loss averages in `TrainingLiveStatsBox`.
    nonisolated static let rollingLossWindow = 512

    /// Resets the on-board demo display (forward-pass inference result + the
    /// live game watcher). Wired to `UpperContentView` in `handleBodyOnAppear`
    /// — `gameWatcher` must stay `@State` on the view (SwiftUI reconstruction
    /// semantics), so this controller reaches it through the closure.
    var onResetBoardDisplay: () -> Void = { }

    /// Demo "Train Once": one SGD step on random data, then mirror the result
    /// into `trainingStats` / `lastTrainStep`.
    func trainOnce() {
        SessionLogger.shared.log("[BUTTON] Train Once")
        guard let trainer = ensureTrainer() else { return }
        // Switching modes — clear any stale game/inference output and start a
        // fresh stats run (single-step still uses TrainingRunStats so the
        // formatter has one path to render).
        onResetBoardDisplay()
        onClearTrainingDisplay()
        isTrainingOnce = true

        Task { [trainer] in
            let result = await Self.runOneTrainStep(trainer: trainer)
            await MainActor.run {
                switch result {
                case .success(let timing):
                    var stats = TrainingRunStats()
                    stats.record(timing)
                    trainingStats = stats
                    lastTrainStep = timing
                case .failure(let error):
                    trainingError = error.localizedDescription
                }
                isTrainingOnce = false
            }
        }
    }

    /// Demo "Continuous Training": a tight SGD loop on random data until Stop.
    func startContinuousTraining() {
        SessionLogger.shared.log("[BUTTON] Train Continuous")
        guard let trainer = ensureTrainer() else { return }
        onResetBoardDisplay()
        onClearTrainingDisplay()

        // Seed trainingStats with a fresh zero so the formatter shows "Steps
        // done: 0" immediately; the heartbeat poller replaces it with the real
        // stats as soon as the first step lands.
        let box = TrainingLiveStatsBox(rollingWindow: Self.rollingLossWindow)
        trainingBox = box
        trainingStats = TrainingRunStats()
        continuousTraining = true

        trainingTask = Task { [trainer, box] in
            var shouldStop = false
            while !Task.isCancelled && !shouldStop {
                let result = await Self.runOneTrainStep(trainer: trainer)
                switch result {
                case .success(let timing):
                    box.recordStep(timing)
                case .failure(let error):
                    box.recordError(error.localizedDescription)
                    shouldStop = true
                }
            }
            await MainActor.run { continuousTraining = false }
        }
    }

    /// Cancel the demo continuous-training task.
    func stopContinuousTraining() {
        trainingTask?.cancel()
        trainingTask = nil
    }

    nonisolated private static func runOneTrainStep(trainer: ChessTrainer) async -> Result<TrainStepTiming, Error> {
        do {
            return .success(try await trainer.trainStep(batchSize: trainingBatchSize))
        } catch {
            return .failure(error)
        }
    }

    // MARK: - Trainer build / config + sampling schedules (Stage 4e)

    /// Ensure the trainer exists, (re)applying all live `TrainingParameters`
    /// hyperparameters to it. Returns `nil` (and sets `trainingError`) if the
    /// trainer's MPSGraph build fails on first construction.
    func ensureTrainer() -> ChessTrainer? {
        // One resolution of every trainer-level parameter, shared with the
        // CLI runners (see `TrainerHyperparameters`).
        // `validated` refuses a relative-cap configuration with W > N (which
        // per-key validation of the stored settings cannot catch) and a
        // policy move credit only corpus replay computes, before any trainer
        // is configured, and the start reports it.
        let hyperparameters: TrainerHyperparameters
        do {
            hyperparameters = try TrainerHyperparameters.validatedForPlayAndTrain(TrainingParameters.shared.snapshot())
        } catch {
            trainingError = "Training parameters refused: \(error.localizedDescription)"
            SessionLogger.shared.log("[PARAM] training parameters refused: \(error.localizedDescription)")
            return nil
        }
        if let trainer {
            hyperparameters.apply(to: trainer)
            return trainer
        }
        do {
            // The trainer forks champion weights, so its net must match the
            // champion's architecture.
            let trainerArch = network?.network.arch ?? .current
            // Initialized from a drawn seed. A trainer is built only when
            // none exists — at first use, or after a champion build or
            // rebuild dropped it, which also cleared the replay buffer and
            // with it the keep-trainer start modes — so the next
            // Play-and-Train start resets and loads these weights; the
            // trainer exists from here on, so it holds real weights until
            // then.
            //
            // Every Play-and-Train run replaces this stream with its own
            // seed's `dropout` stream when it starts (`beginDropoutStream`);
            // the system-seeded one only drives steps taken outside a run
            // (the demo trainer, the batch-size sweep), which no run records.
            let t = try ChessTrainer(
                dropoutStream: DCMRandom.seededFromSystem(),
                hyperparameters: hyperparameters,
                arch: trainerArch,
                initialization: .drawnSeed()
            )
            trainer = t
            SessionLogger.shared.logArchitecture(
                event: "built trainer \(t.identifier?.description ?? "?")",
                arch: t.arch
            )
            return t
        } catch {
            trainingError = "Trainer init failed: \(error.localizedDescription)"
            return nil
        }
    }

    /// Build a `SamplingSchedule` for self-play from the live tau parameters.
    /// Dirichlet noise matches the `.selfPlay` preset (AlphaZero noise) — not
    /// exposed in the UI; only the temperature schedule is editable.
    ///
    /// The parameters are passed through as they are: their declared ranges
    /// are the single source of truth for what τ may be, and every writer is
    /// held to them (session resume's out-of-range restore is logged). A
    /// hidden floor here would silently run a different τ than the one
    /// displayed, logged and saved.
    func buildSelfPlaySchedule() -> SamplingSchedule {
        let params = TrainingParameters.shared
        return SamplingSchedule(
            startTau: Float(params.selfPlayStartTau),
            decayPerPly: Float(params.selfPlayTauDecayPerPly),
            floorTau: Float(params.selfPlayTargetTau),
            dirichletNoise: SamplingSchedule.selfPlay.dirichletNoise
        )
    }

    /// Build a `SamplingSchedule` for arena play from the live tau parameters,
    /// passed through as they are (see `buildSelfPlaySchedule`). Arena never
    /// applies Dirichlet noise (pure strength measurement).
    func buildArenaSchedule() -> SamplingSchedule {
        let params = TrainingParameters.shared
        return SamplingSchedule(
            startTau: Float(params.arenaStartTau),
            decayPerPly: Float(params.arenaTauDecayPerPly),
            floorTau: Float(params.arenaTargetTau)
        )
    }

    // MARK: - Build

    /// Build a fresh champion of `architecture` — the Build New Model
    /// screen's Build (its architecture and entered init seed) and the
    /// headless `--train` launch (`NetworkArchitecture.newModelDefault`, no
    /// seed). `enteredInitSeed` nil derives the init seed from the run seed
    /// (`ModelInitSeedChoice`: `--seed` on a `--train` launch, else the
    /// configured `random_seed_mode` / `random_seed`; Engram plan E11). `naming` is
    /// what the model is made under (`ModelNaming`), recorded in its
    /// champion origin and so in every file of its line.
    ///
    /// The refusals come first, before anything else happens: the busy and
    /// network-already-built guards (belt-and-suspenders behind the menu's
    /// disable conditions, for a state change while the Build sheet was
    /// open — say, an auto-resume firing behind it), then validation and
    /// the size check. A refused build draws no seed, logs no
    /// `[BUTTON] Build Network` line and leaves nothing behind. The
    /// architecture and seed are parameters rather than stored state, so no
    /// later build can pick up a refused request's values.
    ///
    /// On success, mints a fresh `ModelID`, wires the new network + runner,
    /// fills `networkStatus`, and clears the last-saved-at marker.
    func buildNetwork(architecture arch: NetworkArchitecture, enteredInitSeed: UInt64?, naming: ModelNaming) {
        if isBusyProvider() {
            onRefuseMenuAction(busyReasonProvider())
            return
        }
        if networkReady {
            onRefuseMenuAction("A network is already built. Load Model or Load Session to replace its weights.")
            return
        }
        // Size guidance for this Mac (`ModelSizeGuidance`), logged for every
        // build. The one size refused is a training state larger than
        // physical memory; the Build New Model screen refuses it first, so
        // this is the backstop for any other caller.
        do {
            try arch.validate()
            let sizeGuidance = ModelSizeGuidance.forThisMac(architecture: arch)
            SessionLogger.shared.log(sizeGuidance.logLine(event: "Build Network"))
            try sizeGuidance.requireTrainingStateFitsInPhysicalMemory()
            // fp32 conv weight-gradient workaround: logged when this model's fp32
            // training graph splits convolutions; refused when it could not.
            if let notice = try ConvolutionWeightGradientWorkaround.plan(for: arch).notice(event: "Build Network") {
                SessionLogger.shared.log(notice)
            }
        } catch {
            onRefuseMenuAction("This architecture can't be built: \(error)")
            return
        }
        // The init seed (Engram plan E11): the entered one, else derived from
        // the run seed the settings (and `--seed` on a `--train` launch)
        // resolve to, as a fresh corpus-replay run's model is. An Engram
        // branch its architecture file left without a hash seed gets one
        // derived from it. Neither changes the seed settings.
        let p = TrainingParameters.shared
        let initSeedChoice = Self.buildInitSeedChoice(entered: enteredInitSeed, mode: p.randomSeedMode,
                                                      configuredSeed: p.randomSeed, commandLineSeed: commandLineSeed,
                                                      drawSeed: RunRandomSeed.systemDrawnSeed)
        let initSeed = initSeedChoice.initSeed
        let builtArch = arch.resolvingEngramHashSeeds(initSeed: initSeed)
        for line in initSeedChoice.parameterNotes { SessionLogger.shared.log(line) }
        SessionLogger.shared.log("[BUTTON] Build Network (\(builtArch.architectureSummary)) \(ModelNaming.logText(.recorded(naming))) \(initSeedChoice.logText)")
        isBuilding = true
        networkStatus = ""
        // Drop the trainer (it owns graph state we're about to invalidate by
        // rebuilding), ending its lineage segment, and wipe all
        // training/sweep display state.
        dropTrainerEndingLineageSegment()
        onClearTrainingDisplay()

        Task {
            let result = await Task.detached(priority: .userInitiated) {
                Self.performBuild(arch: builtArch, initMode: .randomWeights(initSeed: initSeed))
            }.value

            switch result {
            case .success(let net):
                net.identifier = ModelIDMinter.mint()
                network = net
                // Weights initialized here: a run from this champion is fresh,
                // drawn under this init seed.
                // `.randomWeights` is the calibrated inference build.
                championOrigin = .built(initialization: initSeedChoice.calibratedBuildInitRecord(architecture: builtArch),
                                        naming: naming)
                // After the origin, whose observer clears it.
                builtChampionRunSeed = initSeedChoice.runSeed
                clearChampionGPUFaultTaint()
                net.network.commandQueue.label = "champion (self-play)"
                runner = ChessRunner(network: net)
                let idStr = net.identifier?.description ?? "?"
                networkStatus = """
                    Network built in \(String(format: "%.1f", net.buildTimeMs)) ms
                    ID: \(idStr)
                    Init seed: \(initSeed) (\(initSeedChoice.runSeed.map { "from run seed \($0.masterSeed)" } ?? "entered"), \(WeightInitScheme.current))
                    Architecture: \(net.network.arch.architectureSummary)
                    """
                SessionLogger.shared.logArchitecture(
                    event: "built champion \(idStr)",
                    arch: net.network.arch
                )
                SessionLogger.shared.log("[BUILD] champion \(idStr) built in \(String(format: "%.1f", net.buildTimeMs)) ms \(ModelNaming.logText(.recorded(naming))) \(initSeedChoice.logText)")
                checkpoint?.lastSavedAt = nil
                checkpoint?.lastResumedAt = nil
            case .failure(let error):
                network = nil
                runner = nil
                // No champion: no origin, and no build seed to carry.
                championOrigin = nil
                networkStatus = "Build failed: \(error.localizedDescription)"
            }
            isBuilding = false
        }
    }

    /// Build Network's init seed: the entered one, else derived from the run
    /// seed `RunRandomSeed.resolve` gives (whose `drawSeed` runs only in
    /// `random_seed_mode` = 0 without `--seed`). The run seed then rides with
    /// the champion to its first start (`builtChampionRunSeed`, `freshRunSeed`).
    nonisolated static func buildInitSeedChoice(entered: UInt64?, mode: RandomSeedMode, configuredSeed: UInt64,
                                                commandLineSeed: UInt64?, drawSeed: () -> UInt64) -> ModelInitSeedChoice {
        ModelInitSeedChoice.resolve(entered: entered) {
            RunRandomSeed.resolve(mode: mode, configuredSeed: configuredSeed, commandLineSeed: commandLineSeed,
                                  drawSeed: drawSeed)
        }
    }

    /// Ensure a champion exists at `targetArch`. If one is already built at
    /// that arch, returns it; otherwise builds (or rebuilds) one. Load paths
    /// pass the loaded file's architecture so a non-default / historical
    /// model gets a matching graph. Used so the user doesn't have to press
    /// Build first before a load.
    func ensureChampionBuilt(arch targetArch: NetworkArchitecture) async -> Result<ChessMPSNetwork, Error> {
        if let champion = network, champion.network.arch == targetArch {
            return .success(champion)
        }
        // No champion, or the existing one is for a different architecture
        // (resuming / loading a model of another arch) — (re)build to match.
        isBuilding = true
        networkStatus = ""
        dropTrainerEndingLineageSegment()
        onClearTrainingDisplay()
        SessionLogger.shared.log("[BUILD] Auto-build before load (\(targetArch.architectureSummary))")
        // Every caller loads weights into the champion right after, so the
        // build draws nothing and the network refuses use until that load.
        let result = await Task.detached(priority: .userInitiated) {
            Self.performBuild(arch: targetArch, initMode: .overwrittenByLoad)
        }.value
        switch result {
        case .success(let net):
            net.identifier = ModelIDMinter.mint()
            network = net
            // Its weights come from the load that follows, which records
            // their origin.
            championOrigin = nil
            net.network.commandQueue.label = "champion (self-play)"
            runner = ChessRunner(network: net)
            isBuilding = false
            return .success(net)
        case .failure(let error):
            network = nil
            runner = nil
            championOrigin = nil
            networkStatus = "Build failed: \(error.localizedDescription)"
            isBuilding = false
            return .failure(error)
        }
    }

    /// Drop the trainer, which owns graph state a champion rebuild
    /// invalidates. The trainer's lineage segment ends with the trainer: a
    /// later save must not attribute another trainer's (or the champion's)
    /// weights to it. So the segment's tracker and fed counts go too, and
    /// the run's resume verdict, run-start parameter capture and positions
    /// count, which described that segment. The one
    /// place a trainer is dropped, so the two rebuild paths (Build Network
    /// and the auto-build before a load) cannot disagree.
    func dropTrainerEndingLineageSegment() {
        trainer = nil
        // A fault from a stopped run's last seconds was about this trainer.
        stoppedRunFaultWatch = nil
        lineageTracker = nil
        runStartCapture = nil
        runTrainedPositions = nil
        runStartStateReplacedByLatestStart = nil
        lineageFedCarry = LineageFedCarry()
        checkpoint?.runResumeExactness = nil
        // The segment's settings journal ends with it.
        TrainingParameters.runChangeObserver.value = nil
    }

    /// Open a champion weight replacement. Called on the main actor before a
    /// load into the champion starts; recording the new `championOrigin`
    /// ends it.
    func noteChampionWeightsReplaced() {
        // Whatever the load's outcome, the weights may no longer be the ones
        // built under the carried run seed.
        builtChampionRunSeed = nil
        championWeightIdentity.beginReplacement()
    }

    /// The actual network construction. Runs on a detached `.userInitiated`
    /// task at the call sites (MPSGraph build is long synchronous work), so
    /// this is `nonisolated`.
    nonisolated static func performBuild(arch: NetworkArchitecture, initMode: NetworkInitMode) -> Result<ChessMPSNetwork, Error> {
        Result { try ChessMPSNetwork(initMode, arch: arch) }
    }
}
