import AppKit
import SwiftUI

@main
struct DrewsChessMachineApp: App {
    /// AppDelegate adaptor wires SwiftUI's App lifecycle to AppKit's
    /// `NSApplicationDelegate` so we can install signal handlers,
    /// disable sudden termination, and route AppKit termination
    /// requests through the early-stop flush path.
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate

    /// Single shared command hub that bridges the menu bar commands
    /// to `ContentView`'s state and action functions. Owned here at
    /// the `App` level so the `.commands` DSL below and the
    /// `ContentView` in `WindowGroup` see the same instance.
    @State private var commandHub = AppCommandHub()

    /// The Lichess bot (plan §13, §15): app-level so it outlives its window
    /// and can hold quitting while games finish. Its model provider is
    /// attached to the training session by `UpperContentView`.
    @State private var lichessBotProvider: LichessBotSessionModelProvider
    @State private var lichessBot: LichessBotController

    /// View > Show Training Graphs preference. Persisted across launches
    /// via UserDefaults. Independent of `chartCoordinator.isActive`
    /// (which only reflects whether chart data is being collected) so
    /// the user can hide the lower pane during training to reclaim
    /// vertical space without stopping data capture.
    @AppStorage("showTrainingGraphs") private var showTrainingGraphs: Bool = true
    @AppStorage("showPolicyChannelsPanel") private var showPolicyChannelsPanel: Bool = false
    @AppStorage("showEmitWindowStats") private var showEmitWindowStats: Bool = false

    /// View > Collect Chart Data preference. Persisted across launches
    /// via UserDefaults. When `false`, every chart-collection entry
    /// point on `ChartCoordinator` becomes a no-op AND the underlying
    /// ring buffers stay at zero element storage (lazy first-block
    /// allocation in `ChartSampleRing`). Intended for clean perf-
    /// isolation runs where chart bookkeeping must not perturb the
    /// training hot path.
    @AppStorage("chartCollectionEnabled") private var chartCollectionEnabled: Bool = true

    /// True iff the process was launched with `--train` on the
    /// command line. When set, `ContentView` skips the Resume-from-
    /// Autosave sheet on first appearance and instead chains
    /// Build Network → Play-and-Train → switch to Candidate Test
    /// as an automated sequence. Captured once in `init` from
    /// `CommandLine.arguments` so the value is stable for the life
    /// of the launch.
    private let autoTrainOnLaunch: Bool

    /// Parsed payload of `--parameters <file>`. Nil when the flag
    /// wasn't passed, or when the file was missing / malformed
    /// (in which case the load error is surfaced to the session
    /// log and the app continues with UI defaults rather than
    /// silently running with unknown values). Fields inside are
    /// individually optional — a partial file only overrides the
    /// keys it names.
    private let cliConfig: CliTrainingConfig?

    /// Checked destination for `--output <file>`. When set, the runtime
    /// spins up a `CliTrainingRecorder`, wires arena/stats/probe
    /// events into it, and writes a JSON snapshot at
    /// `training_time_limit` expiry before terminating the process.
    /// Nil = no snapshot.
    private let cliResultsOutput: CliResultsOutput?

    /// True iff the process was launched with `--playchess`. A GUI-launch
    /// flag (like `--train`, not a pre-flight exit): the window opens and
    /// `UpperContentView` immediately starts a human-vs-network game
    /// against the model resolved from `playChessModelPath` (the same
    /// resolution `--uci` uses). Mutually exclusive with `--train`.
    private let autoPlayChessOnLaunch: Bool

    /// True iff the process was launched with `--lichess-bot`. A GUI-launch
    /// flag for an unattended (or locked-screen) restart of the bot: the
    /// resume-from-autosave sheet is not shown (its 30 s countdown would
    /// otherwise resume a training session nobody asked for), and the
    /// Lichess Bot window opens and goes online as soon as the main window
    /// attaches — before it is visible. Mutually exclusive with `--train`
    /// and `--playchess`.
    private let autoLichessBotOnLaunch: Bool

    /// Value of `--model <path>` when `--playchess` is present. Nil ⇒ the
    /// most recently saved session's trainer file is used. Resolved via
    /// `UCIModelLoader.resolveModelURL` so it matches `--uci`'s behavior.
    private let playChessModelPath: String?

    /// Value of `--start-model <path>` when `--train` is present: the
    /// saved model loaded as the starting champion instead of a fresh
    /// random init. Nil ⇒ the classic fresh-build auto-train path.
    private let trainStartModelPath: String?

    /// Value of `--seed <n>` when `--train` is present: the master seed of
    /// every run this process starts, overriding `random_seed_mode` and
    /// `random_seed` (see `RunRandomSeed.resolve`). Nil ⇒ the settings decide.
    private let trainCommandLineSeed: UInt64?

    init() {
        let lichessBotProvider = LichessBotSessionModelProvider()
        _lichessBotProvider = State(initialValue: lichessBotProvider)
        _lichessBot = State(initialValue: LichessBotController(modelProvider: lichessBotProvider, services: .live))

        // Parse launch-time CLI flags before any logging so the
        // [APP] banner can record whether auto-train mode is on
        // for this launch. `CommandLine.arguments[0]` is the
        // executable path; we only care about the tail.
        //
        // All flags are positional-free: each known flag is
        // located by name, which lets the user pass them in any
        // order (e.g. `--train --output X --parameters Y` and
        // `--parameters Y --output X --train` are equivalent).
        // After consuming every recognized flag + its value, any
        // unrecognized leftover is a hard error — we print usage
        // and `_exit(2)` rather than silently running with the
        // stray arg ignored, because "it looked like it was
        // accepted" is the exact failure mode that masks typos
        // in scripted runs.
        //
        // Skip strict CLI parsing when running under XCTest:
        // the xctest runner injects its own arguments (e.g.
        // `-XCTest`, test-bundle paths) which the strict parser
        // would reject, tearing down the whole test target.
        // `XCTestHostDetection` is the one definition of "we are
        // in a test run".
        let rawArgs: [String] = XCTestHostDetection.isRunningUnderXCTest
            ? []
            : Array(CommandLine.arguments.dropFirst())

        // Help first: `--help` / `-h` anywhere on the command line prints
        // the usage (or `--derive-model`'s own help) to stdout and exits 0
        // before any other flag is validated or any mode runs, so asking
        // what a command does never starts it.
        CommandLineHelp.handleIfRequested(rawArgs: rawArgs)

        // `--version` (alone): the build's identity on stdout, exit 0. The
        // launcher scripts print it before every launch.
        CommandLineVersion.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: --model-structure / --model-structure-html print or
        // write a model file's, preset's or architecture file's structure
        // (the diagram's sections, every parameter count, Engram detail)
        // and exit; no GUI, no GPU. Before the other pre-flights, so a stray
        // flag of theirs beside it is this command's usage error (exit 2).
        ModelStructureCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: handle the two defaults-emitter flags BEFORE any
        // SwiftUI / AppKit / Metal initialization. They're sub-second
        // exits and never touch the singleton; the only user-visible
        // effect is bytes on stdout (and stderr, for the descriptions
        // variant) followed by `_exit(0)`.
        Self.handleDefaultsFlagsIfPresent(rawArgs: rawArgs)

        // Pre-flight: `--show-lr-schedule` prints the LR schedule a run would
        // be fed (or writes it as CSV) and exits; no GUI, no GPU.
        ShowLRScheduleCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: the Core ML export path's commands (--describe-model,
        // --export-inference-graph, --coreml-parity) read a model file, write
        // or print their result and exit; no GUI.
        InferenceGraphExportCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: --list-sessions prints the saved sessions as the Load
        // Session picker reads them and exits; no GUI, no GPU.
        ListSessionsCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: offline training-health replay (--replay-health-log).
        // Parses saved session logs and runs the real training-health
        // evaluator over them, synchronously on the launching thread; no
        // GUI, no GPU, no writes. Exits.
        Self.handleReplayHealthLogIfPresent(rawArgs: rawArgs)

        // Pre-flight: handle the offline replay-buffer analyzer flag.
        // Same pattern as the defaults-emitter flags — exits the process
        // before any SwiftUI / Metal init. Reads the saved
        // `replay_buffer.bin` directly via `ReplayBuffer.restore` (no
        // network state needed), runs `ReplayBufferAnalyzer.run`, prints
        // JSON to stdout and a human-readable summary to stderr.
        Self.handleAnalyzeReplayBufferIfPresent(rawArgs: rawArgs)

        // Pre-flight: handle UCI mode. When `--uci` is present, hand
        // control to `UCIEngine.runAndExit` and never return — the
        // process behaves as a pure stdin/stdout chess engine for
        // cutechess and friends. Critically, this exits BEFORE the
        // SwiftUI `WindowGroup` is created, so no window appears and
        // the launch-time auto-resume countdown sheet (which would
        // otherwise re-start training automatically) never runs.
        Self.handleUciIfPresent(rawArgs: rawArgs)

        // Pre-flight: headless batch-size sweep (--sweep). Builds a fresh net,
        // runs the same ChessTrainer.runSweep the GUI button uses, prints the
        // throughput table + [SWEEP] logs, and exits — before SwiftUI / Metal
        // GUI init, so no window and no auto-resume sheet.
        Self.handleSweepIfPresent(rawArgs: rawArgs)

        // Pre-flight: headless depth (block-count) sweep (--arch-sweep). Builds a
        // fresh trainer at each requested block count, times build + per-step, and
        // streams JSONL — investigation tool for the deep-tower "hang". Exits
        // before SwiftUI / Metal GUI init.
        Self.handleArchSweepIfPresent(rawArgs: rawArgs)

        // Pre-flight: headless checkpoint probe (--probe-model). Loads saved
        // champions (a weight file, one .dcmsession, or a whole directory of
        // sessions) and runs the Lichess probe batteries against each,
        // emitting JSONL — retro-fills OOD measurements for runs that
        // predate the live probes. Exits before SwiftUI / Metal GUI init.
        Self.handleProbeModelIfPresent(rawArgs: rawArgs)

        // Pre-flight: headless corpus loss evaluation (--eval-corpus). Scores
        // saved models' policy and value heads on a corpus's recorded games
        // (held-out vs training games), one JSON line per model. Read-only;
        // exits before SwiftUI / Metal GUI init.
        EvalCorpusCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: Engram feature-key frequency analysis (--engram-frequency).
        // Counts 3×3-family pattern keys over the positions corpus-replay
        // training samples; CSVs + manifest into a new folder. Read-only on the
        // corpus; exits before SwiftUI / Metal GUI init.
        EngramFrequencyCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: Engram snapshot analyzer (--analyze-engram). Reads
        // Engram model files: table drift, collisions, projection spectra,
        // gate statistics and a memory-off test-set ablation. Read-only;
        // exits before SwiftUI / Metal GUI init.
        EngramAnalyzerCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: network ablation map (--ablation-map). Removes sites and
        // units inside the graph one at a time and runs a puzzle set with each;
        // writes a run folder. Exits before SwiftUI / Metal GUI init.
        AblationMapCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: ablation run index and analysis products
        // (--ablation-index, --ablation-analysis). Read an existing run folder
        // and add to it, never resuming the map. Exits before SwiftUI / Metal
        // GUI init.
        AblationIndexCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: network-insight similarity and interventions
        // (NETWORK_INSIGHT_PLAN phase 4): unit similarity of a map
        // (--ablation-similarity), pairwise and cumulative ablations
        // (--ablation-choose-pairs, --ablation-pairs) and the affine
        // dose-response (--ablation-affine). Exit before SwiftUI / Metal GUI
        // init.
        AblationSimilarityCLI.handleIfRequested(rawArgs: rawArgs)
        AblationPairsCLI.handleIfRequested(rawArgs: rawArgs)
        AblationAffineCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: the file / rank asymmetry diagnostic over an R6 spatial
        // map's records (--ablation-spatial-diagnostic). CPU and disk only.
        // Exits before SwiftUI / Metal GUI init.
        AblationSpatialDiagnosticCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: network-insight activation statistics
        // (NETWORK_INSIGHT_PLAN phase 5): the fixed sample
        // (--activation-sample), streamed statistics (--activation-stats),
        // quiet matches (--activation-stats … --quiet-matches) and the paired
        // two-model pass (--activation-pair-stats). Exit before SwiftUI /
        // Metal GUI init.
        ActivationStatsCLI.handleIfRequested(rawArgs: rawArgs)
        // Re-check a statistics folder's readback agreements at its chunk
        // (--activation-check-agreements; insight completion C2/C3).
        ActivationAgreementCheckCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: network-insight concept probes, logit lens,
        // representation similarity and the negative-advantage audit
        // (NETWORK_INSIGHT_PLAN phase 7: --concept-probes, --logit-lens,
        // --representation-similarity, --negadv-audit). Exit before SwiftUI /
        // Metal GUI init.
        ConceptProbeCLI.handleIfRequested(rawArgs: rawArgs)
        LogitLensCLI.handleIfRequested(rawArgs: rawArgs)
        RepresentationSimilarityCLI.handleIfRequested(rawArgs: rawArgs)
        NegativeAdvantageAuditCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: network-insight activation patching (NETWORK_INSIGHT_PLAN
        // phase 8, A9: --activation-patching). R8's propagation is an
        // --ablation-analysis product. Exits before SwiftUI / Metal GUI init.
        PatchingCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: network-insight saliency and the two heads
        // (NETWORK_INSIGHT_PLAN phase 9: A6 --saliency through F5's
        // input-gradient network, A7 --head-agreement; the value head's
        // reliability is --eval-corpus … --eval-reliability). Exit before
        // SwiftUI / Metal GUI init.
        SaliencyCLI.handleIfRequested(rawArgs: rawArgs)
        HeadAgreementCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: a match between two saved models (--play-match). Exits
        // before SwiftUI / Metal GUI init.
        PlayMatchCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: network-insight checkpoint history (NETWORK_INSIGHT_PLAN
        // phase 3): the frozen checkpoint list and the lineage's puzzle
        // history / failure atlas / dynamics on the LR cycle
        // (--freeze-checkpoint-list, --checkpoint-history), Stockfish losses
        // (--stockfish-loss), checkpoint averages (--average-checkpoints) and
        // Engram geometry (--engram-geometry). Exit before SwiftUI / Metal GUI
        // init.
        CheckpointHistoryCLI.handleIfRequested(rawArgs: rawArgs)
        StockfishLossCLI.handleIfRequested(rawArgs: rawArgs)
        CheckpointAverageCLI.handleIfRequested(rawArgs: rawArgs)
        EngramGeometryCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: headless loss-surface sharpness probe (--sharpness).
        // λmax of the training loss's Hessian at saved trainer checkpoints,
        // through a trainer built in this process; one JSON line per
        // checkpoint. Read-only; exits before SwiftUI / Metal GUI init.
        SharpnessCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: headless training-executable variant benchmark
        // (--train-variant-benchmark). Times each compiled training-step
        // variant (plain / diagnostics / KL stash / both) solo on a throwaway
        // trainer and reports device allocation per compile and first step.
        // Exits before SwiftUI / Metal GUI init.
        TrainVariantBenchmarkCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: the fp64 graph audit (--graph-audit, --graph-audit-selftest).
        // Every op of the network's own MPSGraph, inference or training mode,
        // checked against float64 references; one JSON line per check.
        GraphAuditCLI.handleIfRequested(rawArgs: rawArgs)

        // Pre-flight: headless numerics audit / network analysis (--analyze-numerics, --analyze-network). Checks a
        // checkpoint's (or a folder of checkpoints') weights and activations
        // against fp32 / bf16 / fp16, writing JSON per checkpoint. Exits
        // before SwiftUI / Metal GUI init.
        Self.handleAnalyzeNumericsIfPresent(rawArgs: rawArgs)

        // Pre-flight: headless fresh-net mint (--new-model). Builds an untrained
        // network from --architecture (a built-in preset, a user-saved
        // Presets/*.json by name, or a path to an arch JSON) and writes it to a
        // .safetensors for reuse as a fixed --start-model across runs. Exits
        // before SwiftUI / Metal GUI init.
        Self.handleNewModelIfPresent(rawArgs: rawArgs)

        // Pre-flight: headless model derivation (--derive-model). Copies a
        // model file bit-exact except the tensors the requested operations
        // re-initialize (e.g. --set-se-beta-init zero), with lineage metadata.
        // Pure file transform — no GPU, no window. Exits.
        DeriveModelCLI.handleIfPresent(rawArgs: rawArgs)

        // Pre-flight: headless offline corpus-replay trainer (--replay-corpus).
        // Builds a fresh net + trainer, fills the replay buffer from recorded
        // games (no self-play, no arena, no promotion), runs a step-locked SGD
        // loop to a --training-step-limit / --epochs budget, and exits before
        // SwiftUI / Metal GUI init.
        Self.handleReplayCorpusIfPresent(rawArgs: rawArgs)

        // Pre-flight: headless train-vs-UCI trainer (--train-vs-uci). Plays
        // the live trainer network against a pool of external UCI engines and
        // trains on the resulting games (the live analog of --replay-corpus),
        // then exits before SwiftUI / Metal GUI init.
        Self.handleTrainVsUciIfPresent(rawArgs: rawArgs)

        // Pre-flight: PGN → game-corpus import (--import-pgn). Streams the
        // .pgn(.zst), converts games to the corpus format, and exits.
        Self.handleImportPGNIfPresent(rawArgs: rawArgs)

        // Pre-flight: corpus validation (--validate-corpus). Verifies shard
        // integrity + corpus.json consistency for one or more corpora, optionally
        // repairs stale metadata counts (--fix), prints a report, and exits.
        Self.handleValidateCorpusIfPresent(rawArgs: rawArgs)

        // Known flags.
        let booleanFlags: Set<String> = ["--train", "--playchess", "--lichess-bot", "--overwrite-output"]
        let valueFlags: Set<String> = ["--parameters", "--output", "--training-time-limit", "--training-step-limit", "--start-model", "--model", "--seed"]

        // Indices of rawArgs that were consumed by a known flag.
        // Anything NOT in this set after parsing is unknown and
        // triggers the usage-error path below.
        var consumedIndices = Set<Int>()
        var errors: [String] = []

        // Extract the value that follows a value-flag. Validates
        // that (a) the flag appears only once, (b) a value exists
        // at idx+1, and (c) the value doesn't itself start with
        // `--` (which would indicate the user forgot to supply a
        // value before the next flag). Marks both the flag and
        // its value as consumed on success; on failure marks only
        // the flag so the value token falls through the
        // unknown-argument scan below if it's actually a stray.
        func takeValue(for flag: String) -> String? {
            let indices = rawArgs.indices.filter { rawArgs[$0] == flag }
            guard let idx = indices.first else { return nil }
            consumedIndices.insert(idx)
            if indices.count > 1 {
                errors.append("\(flag) specified \(indices.count) times; only one allowed")
                for extra in indices.dropFirst() { consumedIndices.insert(extra) }
            }
            let valueIdx = idx + 1
            guard valueIdx < rawArgs.count else {
                errors.append("\(flag) requires a value but none was given")
                return nil
            }
            let value = rawArgs[valueIdx]
            if value.hasPrefix("--") {
                errors.append("\(flag) requires a value but got flag '\(value)' instead")
                return nil
            }
            consumedIndices.insert(valueIdx)
            return value
        }

        // `--train` — boolean flag, no value. Also reject if it
        // appears more than once so a scripted invocation with a
        // duplicate flag fails loudly.
        let trainIndices = rawArgs.indices.filter { rawArgs[$0] == "--train" }
        self.autoTrainOnLaunch = !trainIndices.isEmpty
        for idx in trainIndices { consumedIndices.insert(idx) }
        if trainIndices.count > 1 {
            errors.append("--train specified \(trainIndices.count) times; only one allowed")
        }

        // `--playchess` — boolean GUI-launch flag. Opens the window and
        // starts a human-vs-network game immediately (see `--model`).
        // Mutually exclusive with `--train` (one launch mode at a time).
        let playChessIndices = rawArgs.indices.filter { rawArgs[$0] == "--playchess" }
        self.autoPlayChessOnLaunch = !playChessIndices.isEmpty
        for idx in playChessIndices { consumedIndices.insert(idx) }
        if playChessIndices.count > 1 {
            errors.append("--playchess specified \(playChessIndices.count) times; only one allowed")
        }
        if !trainIndices.isEmpty && !playChessIndices.isEmpty {
            errors.append("--train and --playchess are mutually exclusive")
        }

        // `--lichess-bot` — boolean GUI-launch flag: skip the resume sheet,
        // open the Lichess Bot window and go online. One launch mode at a time.
        let lichessBotIndices = rawArgs.indices.filter { rawArgs[$0] == "--lichess-bot" }
        self.autoLichessBotOnLaunch = !lichessBotIndices.isEmpty
        for idx in lichessBotIndices { consumedIndices.insert(idx) }
        if lichessBotIndices.count > 1 {
            errors.append("--lichess-bot specified \(lichessBotIndices.count) times; only one allowed")
        }
        if !lichessBotIndices.isEmpty && (!trainIndices.isEmpty || !playChessIndices.isEmpty) {
            errors.append("--lichess-bot cannot be combined with --train or --playchess")
        }

        // `--crosscheck-movegen` — diagnostic soak: every `MoveGenerator.legalMoves`
        // call also runs the make/unmake and pin-based generators and logs any
        // divergent position. Read in `MoveGenerator` via `CommandLine.arguments`;
        // consumed here so the unknown-argument scan accepts it.
        let crosscheckMovegenIndices = rawArgs.indices.filter { rawArgs[$0] == "--crosscheck-movegen" }
        for idx in crosscheckMovegenIndices { consumedIndices.insert(idx) }

        // `--parameters <path>` — optional hyperparameter override
        // file. Values that the JSON doesn't name fall back to
        // the normal UI defaults. File-not-found and malformed
        // JSON are hard errors — a scripted run with a typo in
        // the path or a mid-edit JSON file is exactly the case
        // where silently running with defaults would be worst.
        var parsedConfig: CliTrainingConfig? = nil
        if let path = takeValue(for: "--parameters") {
            let expanded = (path as NSString).expandingTildeInPath
            let url = URL(fileURLWithPath: expanded)
            do {
                parsedConfig = try CliTrainingConfig.load(from: url)
            } catch {
                errors.append("--parameters: failed to load \(url.path): \(error.localizedDescription)")
            }
        }

        // `--training-time-limit <seconds>` — standalone CLI flag
        // for the single most commonly-scripted knob. When both
        // `--parameters`' `training_time_limit` and this flag are
        // present, the CLI flag wins.
        var trainingTimeLimitCliOverride: Double? = nil
        if let raw = takeValue(for: "--training-time-limit") {
            if let parsed = Double(raw), parsed > 0, parsed.isFinite {
                trainingTimeLimitCliOverride = parsed
            } else {
                errors.append("--training-time-limit value '\(raw)' is not a positive finite number")
            }
        }
        if let override = trainingTimeLimitCliOverride {
            if parsedConfig == nil {
                parsedConfig = CliTrainingConfig(
                    trainingParameters: [:],
                    trainingTimeLimitSec: override,
                    trainingStepLimit: nil
                )
            } else {
                parsedConfig?.trainingTimeLimitSec = override
            }
        }

        // `--training-step-limit <steps>` — stop after the trainer
        // completes this many SGD steps (snapshot + exit, same dance
        // as the time limit; whichever budget fires first wins). CLI
        // flag wins over a `training_step_limit` key in --parameters.
        var trainingStepLimitCliOverride: Int? = nil
        if let raw = takeValue(for: "--training-step-limit") {
            if let parsed = Int(raw), parsed > 0 {
                trainingStepLimitCliOverride = parsed
            } else {
                errors.append("--training-step-limit value '\(raw)' is not a positive integer")
            }
        }
        if let override = trainingStepLimitCliOverride {
            if parsedConfig == nil {
                parsedConfig = CliTrainingConfig(
                    trainingParameters: [:],
                    trainingTimeLimitSec: nil,
                    trainingStepLimit: override
                )
            } else {
                parsedConfig?.trainingStepLimit = override
            }
        }
        self.cliConfig = parsedConfig

        // `--output <path>` — destination for the final JSON
        // snapshot, checked now (`CliResultsOutput.preflight`) so a bad
        // destination fails at launch, not at the end of the run, and an
        // existing file is replaced only with `--overwrite-output`.
        let overwriteOutputIndices = rawArgs.indices.filter { rawArgs[$0] == "--overwrite-output" }
        for idx in overwriteOutputIndices { consumedIndices.insert(idx) }
        if overwriteOutputIndices.count > 1 {
            errors.append("--overwrite-output specified \(overwriteOutputIndices.count) times; only one allowed")
        }
        var parsedResultsOutput: CliResultsOutput? = nil
        if let path = takeValue(for: "--output") {
            do {
                parsedResultsOutput = try CliResultsOutput.preflight(
                    url: URL(fileURLWithPath: (path as NSString).expandingTildeInPath),
                    overwriteAuthorized: !overwriteOutputIndices.isEmpty)
            } catch {
                errors.append(error.localizedDescription)
            }
        } else if !overwriteOutputIndices.isEmpty {
            errors.append("--overwrite-output needs --output")
        }
        self.cliResultsOutput = parsedResultsOutput

        // `--model <path>` — opponent weights for `--playchess`. (Under
        // `--uci` this flag is consumed by the UCI pre-flight above and
        // never reaches here, so any `--model` seen now belongs to a
        // GUI launch — valid only alongside `--playchess`.) Nil ⇒ the
        // most recent saved session's trainer is used.
        let parsedPlayChessModelPath = takeValue(for: "--model")
        self.playChessModelPath = parsedPlayChessModelPath
        if parsedPlayChessModelPath != nil && playChessIndices.isEmpty {
            errors.append("--model is only valid alongside --playchess (UCI passes --model via --uci)")
        }

        // `--start-model <path>` — with --train, load this saved model's
        // weights into the champion instead of random initialization (the
        // trainer then forks from it as usual). The lever for controlled
        // A/B experiments: N headless runs from one identical starting
        // net, with per-arm hyperparameters from --parameters.
        let parsedTrainStartModelPath = takeValue(for: "--start-model")
        self.trainStartModelPath = parsedTrainStartModelPath
        if parsedTrainStartModelPath != nil && trainIndices.isEmpty {
            errors.append("--start-model is only valid alongside --train")
        }

        // `--seed <n>` — with --train, the master seed of the runs this
        // process starts (overrides random_seed_mode / random_seed).
        var parsedTrainCommandLineSeed: UInt64? = nil
        if let raw = takeValue(for: "--seed") {
            do {
                parsedTrainCommandLineSeed = try RunRandomSeed.parseCommandLineSeed(raw)
            } catch {
                errors.append(error.localizedDescription)
            }
            if trainIndices.isEmpty {
                errors.append("--seed is only valid alongside --train, --replay-corpus or --train-vs-uci")
            }
        }
        self.trainCommandLineSeed = parsedTrainCommandLineSeed

        // Unknown-argument scan. Anything that wasn't consumed
        // by a known flag above is rejected — including stray
        // positional args, typos like `--out` instead of
        // `--output`. (`--help` / `-h` never get here:
        // `CommandLineHelp.handleIfRequested` exits on them first.)
        var unknown: [String] = []
        for (i, arg) in rawArgs.enumerated() where !consumedIndices.contains(i) {
            unknown.append("'\(arg)'")
        }
        if !unknown.isEmpty {
            errors.append("unrecognized argument(s): \(unknown.joined(separator: ", "))")
        }
        _ = booleanFlags; _ = valueFlags  // kept for documentation; helper already enforces

        // If anything was wrong, print the error(s) + usage to
        // stderr and terminate. Use `_exit(2)` rather than `exit(2)`
        // so the app bails before SwiftUI / AppKit / SessionLogger
        // have done any setup — the user is clearly not running a
        // valid session here, and a half-initialized window
        // appearing briefly would be confusing.
        if !errors.isEmpty {
            for err in errors {
                let line = "DrewsChessMachine: error: \(err)\n"
                FileHandle.standardError.write(Data(line.utf8))
            }
            FileHandle.standardError.write(Data("\(CommandLineHelp.usageText)\n".utf8))
            Darwin._exit(2)
        }

        // Start the session logger before any view work so every event
        // from this launch — button taps, arena results, periodic
        // stats — lands in a single `dcm_log_yyyymmdd-HHMMSS.txt`
        // file under the app's Library/Logs directory (a test host's
        // go to a temporary folder instead; see `SessionLogger`).
        SessionLogger.shared.start()
        // (Channel display names are now derived per-encoding from
        // `InputEncoding.channelNames` — sized to `planeCount` by construction
        // — so the old "TensorChannelNames must match the default inputPlanes"
        // launch precondition is gone; a count test guards it instead.)
        let dirtyMarker = BuildInfo.gitDirty ? "*" : ""
        let autoTrainMarker = autoTrainOnLaunch ? " autoTrain=on" : ""
        let playChessMarker = autoPlayChessOnLaunch ? " playChess=on" : ""
        let lichessBotMarker = autoLichessBotOnLaunch ? " lichessBot=on" : ""
        SessionLogger.shared.log(
            "[APP] launched build=\(BuildInfo.buildNumber) git=\(BuildInfo.gitHash)\(dirtyMarker) branch=\(BuildInfo.gitBranch) date=\(BuildInfo.buildDate) timestamp=\(BuildInfo.buildTimestamp)\(autoTrainMarker)\(playChessMarker)\(lichessBotMarker)"
        )
        // The head-numerics fix changes outputs for identical weights (tie
        // breaking, W/D/L thresholds), so probe trends step once at the first
        // build carrying it. This line marks every launch of such a build, so
        // the first log that has it is where charts get annotated.
        SessionLogger.shared.log(
            "[NUMERICS] head numerics: fp32 head tails, centered head losses, "
            + "value head recentered on decode of unmarked checkpoints"
        )
        // The launch banner deliberately no longer prints arch fields: at
        // launch nothing is loaded, so the only arch knowable here is the
        // compile-time default — printing it as bare `inputPlanes=`/`arch_hash=`
        // invited mistaking it for the live (runtime-configured) architecture.
        // Log the default explicitly labelled instead; the real arch is logged
        // via `[ARCH]` the moment a model is built, loaded, or resumed.
        SessionLogger.shared.logArchitecture(
            event: "default preset (no model loaded yet)",
            arch: .current
        )
        if let path = SessionLogger.shared.activeLogPath {
            SessionLogger.shared.log("[APP] session log: \(path)")
            print("[APP] session log: \(path)")
        } else {
            print("[APP] session log: (failed to open)")
        }
        if autoTrainOnLaunch {
            SessionLogger.shared.log("[APP] --train flag detected; will build fresh network and start Play-and-Train on first appear")
        }
        if autoLichessBotOnLaunch {
            SessionLogger.shared.log("[APP] --lichess-bot flag detected; no resume sheet; the Lichess Bot opens and goes online when the main window attaches")
        }
        if autoPlayChessOnLaunch {
            let modelDesc = playChessModelPath ?? "latest saved session trainer"
            SessionLogger.shared.log("[APP] --playchess flag detected; will start a human-vs-network game on first appear (opponent: \(modelDesc))")
        }
        // Reflect the chart-collection gate at launch so a perf
        // isolation run is unambiguously identifiable in the session
        // log. Reads UserDefaults directly here (the @AppStorage on
        // `self` isn't usable from `init`).
        let chartsEnabledAtLaunch = UserDefaults.standard.object(forKey: "chartCollectionEnabled") as? Bool ?? true
        if !chartsEnabledAtLaunch {
            SessionLogger.shared.log("[APP] chart data collection: DISABLED (View > Collect Chart Data)")
        }
        if let seed = trainCommandLineSeed {
            SessionLogger.shared.log("[APP] --seed=\(seed) (overrides random_seed_mode and random_seed for every run this process starts)")
        }
        if let override = trainingTimeLimitCliOverride {
            SessionLogger.shared.log("[APP] --training-time-limit=\(override)s (overrides any value in --parameters)")
        }
        if let cfg = cliConfig {
            SessionLogger.shared.log("[APP] --parameters overrides: \(cfg.summaryString())")
        }
        if let output = cliResultsOutput {
            SessionLogger.shared.log("[APP] --output destination: \(output.url.path)\(output.replacing == nil ? "" : " (replacing the existing file: --overwrite-output)")")
        }

        // Sweep away `.tmp` staging debris from a save that was
        // interrupted mid-flight by a prior process kill, kernel
        // panic, or power loss. Launch is not a quiet moment: another
        // instance of the app (or a headless run) may be mid-save into
        // the same folders. What makes the sweep safe is
        // `cleanupOrphans`' own rules — it touches only staging names of
        // the expected type that have gone unmodified for
        // `orphanStagingMinimumAge`, far longer than any save stages, and
        // removes each only if it is still the item it inspected.
        //
        // Not under XCTest: the test bundle is hosted by this app, so
        // every test run would otherwise sweep the user's real Sessions
        // and Models folders. Tests call `cleanupOrphans` on folders of
        // their own.
        if !XCTestHostDetection.isRunningUnderXCTest {
            CheckpointPaths.cleanupOrphans()
            CheckpointPaths.cleanupCrashDumpOrphans()
        }
    }

    var body: some Scene {
        WindowGroup {
            ContentView(
                commandHub: commandHub,
                lichessBot: lichessBot,
                lichessBotProvider: lichessBotProvider,
                autoTrainOnLaunch: autoTrainOnLaunch,
                autoPlayChessOnLaunch: autoPlayChessOnLaunch,
                autoLichessBotOnLaunch: autoLichessBotOnLaunch,
                playChessModelPath: playChessModelPath,
                trainStartModelPath: trainStartModelPath,
                trainCommandLineSeed: trainCommandLineSeed,
                cliConfig: cliConfig,
                cliResultsOutput: cliResultsOutput,
                showTrainingGraphs: showTrainingGraphs,
                chartCollectionEnabled: chartCollectionEnabled,
                showPolicyChannelsPanel: showPolicyChannelsPanel
            )
            .onAppear {
                appDelegate.lichessBotController = lichessBot
            }
        }
        .commands {
            AboutCommands()
            // File menu additions — Save / Load / reveal-in-Finder.
            // Placed after the standard "New" slot so they appear at
            // the top of the File menu alongside the other
            // file-scope operations.
            CommandGroup(after: .newItem) {
                Divider()
                Button("Save Session") { commandHub.saveSession() }
                    .keyboardShortcut("s", modifiers: .command)
                    .disabled(
                        !commandHub.realTraining
                        || commandHub.isArenaRunning
                        || commandHub.checkpointSaveInFlight
                    )
                Button("Save Champion") { commandHub.saveChampion() }
                    .disabled(
                        !commandHub.networkReady
                        || commandHub.checkpointSaveInFlight
                        || commandHub.isArenaRunning
                        || (commandHub.isBusy && !commandHub.realTraining)
                    )
                Divider()
                Button("Load Session…") { commandHub.loadSession() }
                    .disabled(
                        commandHub.realTraining
                        || commandHub.continuousPlay
                        || commandHub.continuousTraining
                        || commandHub.sweepRunning
                        || commandHub.gameIsPlaying
                        || commandHub.isBuilding
                        || commandHub.checkpointSaveInFlight
                    )
                Button("Load Model…") { commandHub.loadModel() }
                    .disabled(
                        commandHub.realTraining
                        || commandHub.continuousPlay
                        || commandHub.continuousTraining
                        || commandHub.sweepRunning
                        || commandHub.gameIsPlaying
                        || commandHub.isBuilding
                        || commandHub.checkpointSaveInFlight
                    )
                Divider()
                Button("Load Parameters…") { commandHub.loadParameters() }
                    .disabled(
                        commandHub.realTraining
                        || commandHub.continuousPlay
                        || commandHub.continuousTraining
                        || commandHub.sweepRunning
                        || commandHub.gameIsPlaying
                        || commandHub.isBuilding
                        || commandHub.checkpointSaveInFlight
                    )
                Button("Save Parameters…") { commandHub.saveParameters() }
                Divider()
                Button("Resume Training from Autosave") {
                    commandHub.resumeFromAutosave()
                }
                .disabled(!commandHub.canResumeFromAutosave)
                Divider()
                Button("Open Data Folder in Finder") { commandHub.revealSaves() }
            }

            // View menu additions — zoom in/out and auto-zoom for
            // the training chart grid. Merges into the system View
            // menu (after the Show Sidebar slot) rather than
            // declaring a new top-level menu.
            CommandGroup(after: .sidebar) {
                Divider()
                Toggle("Show Training Graphs", isOn: $showTrainingGraphs)
                Toggle("Collect Chart Data", isOn: $chartCollectionEnabled)
                Toggle("Show Policy Channels Panel", isOn: $showPolicyChannelsPanel)
                Toggle("Show Emit Window Stats", isOn: $showEmitWindowStats)
                Divider()
                Button("Zoom In Charts") { commandHub.chartZoomIn() }
                    .keyboardShortcut("=", modifiers: .command)
                    .disabled(!commandHub.chartZoomInAvailable)
                Button("Zoom Out Charts") { commandHub.chartZoomOut() }
                    .keyboardShortcut("-", modifiers: .command)
                    .disabled(!commandHub.chartZoomOutAvailable)
                Button("Auto Zoom Charts") { commandHub.chartZoomEnableAuto() }
                    .disabled(!commandHub.chartZoomAutoAvailable)
            }

            // Window menu: the Ablation Browser (an --ablation-map run folder).
            CommandGroup(before: .windowList) {
                Button("Ablation Browser…") { AblationBrowserLauncher.openWindow() }
                Divider()
            }

            // Train menu — the primary training-session lifecycle
            // plus the arena-stage controls. SwiftUI places
            // `CommandMenu` entries before Window; on a standard
            // macOS menu bar we get: File Edit View Train Debug
            // Window Help. "Debug between Window and Help" isn't
            // reachable via `CommandMenu`, so Debug lands adjacent
            // to Train (before Window) as the closest SwiftUI
            // approximation.
            CommandMenu("Train") {
                Button("New Network…") { commandHub.presentBuildNewModel() }
                    .disabled(commandHub.isBusy || commandHub.networkReady)
                Button(commandHub.pendingLoadedSessionExists ? "Continue Training" : "Play and Train") {
                    commandHub.startRealTraining()
                }
                .disabled(
                    commandHub.isBusy
                    || !commandHub.networkReady
                    || commandHub.realTraining
                    || commandHub.continuousPlay
                    || commandHub.continuousTraining
                    || commandHub.sweepRunning
                )
                Divider()
                Button("Stop") { commandHub.stopAnyContinuous() }
                    .keyboardShortcut(.escape, modifiers: [])
                    .disabled(
                        !(commandHub.continuousPlay
                          || commandHub.continuousTraining
                          || commandHub.sweepRunning
                          || commandHub.realTraining)
                    )
                Divider()
                Button("Run Arena") { commandHub.runArena() }
                    .disabled(!commandHub.realTraining || commandHub.isArenaRunning)
                Button("Abort Arena") { commandHub.abortArena() }
                    .disabled(!commandHub.realTraining || !commandHub.isArenaRunning)
                Divider()
                Button("Promote Trainee Now") { commandHub.promoteTrainerNow() }
                    .disabled(!commandHub.realTraining || commandHub.isArenaRunning || commandHub.trainingSuspended)
            }

            // Chess menu — human-vs-network play. The user picks the
            // opponent (champion / trainer / a saved model file) and
            // which side they want in the setup popover that the
            // Play… item opens.
            //
            // Play is intentionally available concurrently with real
            // training, arenas, sweeps, and the debug single-game
            // path: the human game's AI side runs on a snapshotted
            // inference network owned solely by the human game, so it
            // doesn't compete with self-play workers, the arena
            // candidate, or the live champion for graph state. The
            // only gate is "another human game is already running in
            // this window" — multi-window support for two-or-more
            // simultaneous human games comes later.
            CommandMenu("Chess") {
                Button("Play…") { commandHub.openHumanPlaySetup() }
                    .disabled(commandHub.humanGameInFlight)
                Button("Reset Game") { commandHub.resetHumanGame() }
                    .disabled(!commandHub.humanGameCanReset)
                Button("Stop Game") { commandHub.stopHumanGame() }
                    .disabled(!commandHub.humanGameInFlight)
                Divider()
                Button("Lichess Bot…") { commandHub.openLichessBot() }
                    .keyboardShortcut("l", modifiers: [.command, .shift])
            }

            // Performance metrics for the training network: the two
            // always-on probe monitors. "Probe now" / "Open detail" /
            // "Export…" all live inside the monitor windows themselves,
            // so the menu only needs the entry points.
            CommandMenu("Performance") {
                Button("Open Tactical Probe Monitor…") { commandHub.openTacticalProbeMonitor() }
                    .disabled(!commandHub.networkReady)
                Button("Open Lichess Probe Monitor…") { commandHub.openLichessProbeMonitor() }
                    .disabled(!commandHub.networkReady)
                Button("Open Lichess Probe Detail…") { commandHub.openLichessProbeDetail() }
                    .disabled(!commandHub.networkReady)
                Divider()
                Button("Open Training vs Eval Loss…") { commandHub.openCombinedLossWindow() }
                    .disabled(!commandHub.networkReady)
            }

            CommandMenu("Debug") {
                Button("Run Forward Pass") { commandHub.runForwardPass() }
                    .keyboardShortcut(.return, modifiers: [])
                    .disabled(commandHub.isBusy || !commandHub.networkReady)
                Divider()
                Button("Play Game") { commandHub.playSingleGame() }
                    .disabled(commandHub.isBusy || !commandHub.networkReady)
                Button("Play Continuous") { commandHub.startContinuousPlay() }
                    .disabled(
                        commandHub.isBusy
                        || !commandHub.networkReady
                        || commandHub.continuousPlay
                        || commandHub.continuousTraining
                        || commandHub.realTraining
                    )
                Divider()
                Button("Train Once") { commandHub.trainOnce() }
                    .disabled(commandHub.isBusy || !commandHub.networkReady)
                Button("Train Continuous") { commandHub.startContinuousTraining() }
                    .disabled(
                        commandHub.isBusy
                        || !commandHub.networkReady
                        || commandHub.continuousTraining
                        || commandHub.continuousPlay
                        || commandHub.sweepRunning
                        || commandHub.realTraining
                    )
                Divider()
                Button("Sweep Batch Sizes") { commandHub.startSweep() }
                    .disabled(
                        commandHub.isBusy
                        || !commandHub.networkReady
                        || commandHub.sweepRunning
                        || commandHub.continuousPlay
                        || commandHub.continuousTraining
                        || commandHub.realTraining
                    )
                Divider()
                Button("Run Engine Diagnostics") { commandHub.runEngineDiagnostics() }
                    .disabled(commandHub.isBusy)
                Button("Run Policy-Conditioning Probe") { commandHub.runPolicyConditioningDiagnostic() }
                    .disabled(commandHub.isBusy)
                Divider()
                Button("Analyze Replay Buffer…") { commandHub.analyzeReplayBuffer() }
                Button("Analyze Value Head Weights…") { commandHub.analyzeValueHead() }
                Button("Analyze Network Weights (Champion)…") { commandHub.analyzeNetworkWeights() }
                Button("Analyze Network Weights (Trainer)…") { commandHub.analyzeNetworkWeightsTrainer() }
                Button("Run All Analyses…") { commandHub.runAllAnalyses() }
                Divider()
                Button("Open Session Log") {
                    if let path = SessionLogger.shared.activeLogPath {
                        NSWorkspace.shared.open(URL(fileURLWithPath: path))
                    }
                }
                .disabled(SessionLogger.shared.activeLogPath == nil)
                Button("Analyze Log") {
                    LogAnalysisLauncher.openWindow()
                }
                .disabled(SessionLogger.shared.activeLogPath == nil)
            }
        }
    }

    // MARK: - Defaults-emitter pre-flight (--show-default-parameters / --create-parameters-file)

    /// Inspects `rawArgs` for the two defaults-emitter flags.
    /// If either is present, validates the allowed flag combinations,
    /// performs the action, and exits the process. Sub-second; never
    /// touches the singleton (the registry is `nonisolated` and walks
    /// definition defaults directly).
    ///
    /// Allowed combinations:
    /// - `--show-default-parameters` alone (no other flags, including no `--force`)
    /// - `--create-parameters-file` alone (default path is `./parameters.json`)
    /// - `--create-parameters-file --force`
    /// - `--create-parameters-file <path>` (positional path argument)
    /// - `--create-parameters-file <path> --force`
    ///
    /// Anything else with these flags is a usage error → exit 2.
    private static func handleDefaultsFlagsIfPresent(rawArgs: [String]) {
        let showFlag = "--show-default-parameters"
        let createFlag = "--create-parameters-file"
        let forceFlag = "--force"

        let hasShow = rawArgs.contains(showFlag)
        let hasCreate = rawArgs.contains(createFlag)

        if !hasShow && !hasCreate {
            return
        }

        // Mutual exclusion.
        if hasShow && hasCreate {
            FileHandle.standardError.write(Data("error: \(showFlag) and \(createFlag) are mutually exclusive\n".utf8))
            Darwin.exit(3)
        }

        if hasShow {
            // --show-default-parameters: must appear alone.
            let allowed: Set<String> = [showFlag]
            if let bad = rawArgs.first(where: { !allowed.contains($0) }) {
                FileHandle.standardError.write(Data("error: \(showFlag) does not accept '\(bad)' (must appear alone)\n".utf8))
                Darwin.exit(4)
            }
            runShowDefaultParametersAndExit()
        }

        // --create-parameters-file: --force allowed; one positional path allowed.
        // Any OTHER flag-shaped arg (anything starting with `--` that isn't
        // --create-parameters-file or --force) is a hard error.
        let force = rawArgs.contains(forceFlag)
        let allowed: Set<String> = [createFlag, forceFlag]
        if let badFlag = rawArgs.first(where: { $0.hasPrefix("--") && !allowed.contains($0) }) {
            FileHandle.standardError.write(Data("error: \(createFlag) does not accept '\(badFlag)' (only --force is allowed alongside)\n".utf8))
            Darwin.exit(5)
        }
        let positional = rawArgs.filter { !allowed.contains($0) }
        if positional.count > 1 {
            FileHandle.standardError.write(Data("error: \(createFlag) accepts at most one path argument; got \(positional.count)\n".utf8))
            Darwin.exit(6)
        }
        let path = positional.first ?? "./parameters.json"
        runCreateParametersFileAndExit(path: path, force: force)
    }

    // MARK: - UCI mode pre-flight (--uci [--model <path.dcmmodel>])

    /// Inspects `rawArgs` for `--uci`. If present, validates the
    /// allowed companion flag set (`--model <path>` is the only one),
    /// hands control to `UCIEngine.runAndExit`, and never returns.
    ///
    /// `--uci` deliberately runs before the strict-CLI parser below
    /// (which would reject it as unknown) AND before the SwiftUI
    /// `WindowGroup` is created — so the cutechess-launched process
    /// behaves as a pure stdin/stdout engine. No window, no menu bar,
    /// no `AutoResumeController` countdown sheet auto-resuming a
    /// training session under us.
    ///
    /// Model resolution lives in `UCIModelLoader`:
    /// - `--model <path>` loads that `.dcmmodel` file directly.
    /// - no `--model` ⇒ most recently saved session's
    ///   `trainer.dcmmodel` via `LastSessionPointer`.
    private static func handleUciIfPresent(rawArgs: [String]) {
        let uciFlag = "--uci"
        let modelFlag = "--model"
        guard rawArgs.contains(uciFlag) else { return }

        // Any other `--`-prefixed flag besides `--uci` / `--model` is
        // a usage error — a typo in `--mode` would otherwise silently
        // launch the GUI with a confusing model-load failure.
        // `--crosscheck-movegen` is a global diagnostic (read in
        // `MoveGenerator` via `CommandLine.arguments`); permit it so a UCI
        // self-play run can exercise the move-generator cross-check.
        let allowedFlags: Set<String> = [uciFlag, modelFlag, "--crosscheck-movegen"]
        if let badFlag = rawArgs.first(where: {
            $0.hasPrefix("--") && !allowedFlags.contains($0)
        }) {
            FileHandle.standardError.write(Data(
                "error: \(uciFlag) does not accept '\(badFlag)' (only \(modelFlag) <path.dcmmodel> is allowed alongside)\n".utf8
            ))
            Darwin.exit(20)
        }

        // Extract `--model <path>` if present. Exactly zero or one
        // occurrence allowed; if present, the immediately following
        // token is the path.
        var modelPath: String? = nil
        let modelIndices = rawArgs.indices.filter { rawArgs[$0] == modelFlag }
        if modelIndices.count > 1 {
            FileHandle.standardError.write(Data(
                "error: \(modelFlag) specified \(modelIndices.count) times; only one allowed\n".utf8
            ))
            Darwin.exit(21)
        }
        if let idx = modelIndices.first {
            let valueIdx = idx + 1
            guard valueIdx < rawArgs.count, !rawArgs[valueIdx].hasPrefix("--") else {
                FileHandle.standardError.write(Data(
                    "error: \(modelFlag) requires a path value\n".utf8
                ))
                Darwin.exit(22)
            }
            modelPath = rawArgs[valueIdx]
        }

        // Anything in rawArgs that isn't `--uci`, `--model`, or
        // `--model`'s value is a stray positional we don't want to
        // silently accept.
        var consumed = Set<Int>()
        for (i, arg) in rawArgs.enumerated() where arg == uciFlag {
            consumed.insert(i)
        }
        if let idx = modelIndices.first {
            consumed.insert(idx)
            consumed.insert(idx + 1)
        }
        // `--crosscheck-movegen` is a global diagnostic read in `MoveGenerator`
        // via `CommandLine.arguments`; consume it so it isn't flagged as a stray.
        for (i, arg) in rawArgs.enumerated() where arg == "--crosscheck-movegen" {
            consumed.insert(i)
        }
        for (i, arg) in rawArgs.enumerated() where !consumed.contains(i) {
            FileHandle.standardError.write(Data(
                "error: \(uciFlag) does not accept positional argument '\(arg)'\n".utf8
            ))
            Darwin.exit(23)
        }

        UCIEngine.runAndExit(modelPath: modelPath)
    }

    // MARK: - Offline corpus-replay pre-flight (--replay-corpus)

    /// Inspects `rawArgs` for `--replay-corpus <dir>` (repeatable). If present,
    /// snapshots the training parameters on the main actor (applying a
    /// `--parameters` file first if given), builds a `CorpusReplayConfig`, hands
    /// control to `CorpusReplayRunner.runAndExit`, and never returns. Runs
    /// before the strict-CLI parser (which would reject `--replay-corpus` /
    /// `--epochs` as unknown) and before the SwiftUI WindowGroup.
    private static func handleReplayCorpusIfPresent(rawArgs: [String]) {
        guard rawArgs.contains("--replay-corpus") else { return }

        var corpusPaths: [String] = []
        var epochs: Int? = nil
        var stepLimit: Int? = nil
        var parametersPath: String? = nil
        var startModelPath: String? = nil
        var outModelPath: String? = nil
        // `--output` is also parsed by the instance-level CLI init, but this
        // pre-flight handler is static and never reaches that instance, so it
        // has to read the flag itself.
        var outputPath: String? = nil
        var overwriteOutput = false
        var presetName: String? = nil
        var startShard: Int? = nil
        var startGameIndex: Int? = nil
        var resumeExact = false
        var acceptInexact: Set<ResumeGap>? = nil
        var enumerateCheckpoints = false
        var overwriteOutModel = false
        var gpuCaptureStep: Int? = nil
        var gpuCaptureOutPath: String? = nil
        var commandLineSeed: UInt64? = nil

        // Strict validation: a recognized flag with a missing or unparseable
        // value is a HARD error, never a silent default. A mistyped
        // `--start-shard 9x` silently starting from shard 0 would waste a
        // multi-hour pass landing nowhere near the intended resume point.
        // Anything unexpected — an unknown `--flag` OR a stray/misplaced bare
        // token — is a hard error, not a silent skip (this handler exits before
        // the strict-CLI parser that would otherwise catch unknown flags, and
        // `rawArgs` is `CommandLine.arguments.dropFirst()` so argv[0] is already
        // gone and every flag consumes its own value — nothing legitimate lands
        // in `default`). `nextValue` is nil when the next token is absent OR is
        // itself a `--flag`, so "flag with no value" is caught even when another
        // flag immediately follows.
        func requireValue(_ flag: String, _ v: String?) -> String {
            guard let v else {
                FileHandle.standardError.write(Data("error: \(flag) requires a value\n".utf8))
                Darwin.exit(2)
            }
            return v
        }
        func requireInt(_ flag: String, _ v: String?) -> Int {
            let s = requireValue(flag, v)
            guard let n = Int(s) else {
                FileHandle.standardError.write(Data("error: \(flag) expects an integer value, got '\(s)'\n".utf8))
                Darwin.exit(2)
            }
            return n
        }

        var i = 0
        while i < rawArgs.count {
            let arg = rawArgs[i]
            let nextValue: String? = {
                guard i + 1 < rawArgs.count else { return nil }
                let v = rawArgs[i + 1]
                return v.hasPrefix("--") ? nil : v
            }()
            switch arg {
            case "--replay-corpus":
                corpusPaths.append(requireValue(arg, nextValue)); i += 2
            case "--epochs":
                epochs = requireInt(arg, nextValue); i += 2
            case "--training-step-limit":
                stepLimit = requireInt(arg, nextValue); i += 2
            case "--parameters":
                parametersPath = requireValue(arg, nextValue); i += 2
            case "--start-model":
                startModelPath = requireValue(arg, nextValue); i += 2
            case "--out-model":
                outModelPath = requireValue(arg, nextValue); i += 2
            case "--output":
                outputPath = requireValue(arg, nextValue); i += 2
            case "--overwrite-output":
                overwriteOutput = true; i += 1   // boolean flag, no value
            case "--preset":
                presetName = requireValue(arg, nextValue); i += 2
            case "--start-shard":
                startShard = requireInt(arg, nextValue); i += 2
            case "--start-game-index":
                startGameIndex = requireInt(arg, nextValue); i += 2
            case "--resume-exact":
                resumeExact = true; i += 1   // boolean flag, no value
            case "--accept-inexact":
                acceptInexact = parseAcceptInexactOrExit(requireValue(arg, nextValue), current: acceptInexact); i += 2
            case "--enumerate-checkpoints":
                enumerateCheckpoints = true; i += 1   // boolean flag, no value
            case "--overwrite-out-model":
                overwriteOutModel = true; i += 1   // boolean flag, no value
            case "--gpu-capture-step":
                gpuCaptureStep = requireInt(arg, nextValue); i += 2
            case "--gpu-capture-out":
                gpuCaptureOutPath = requireValue(arg, nextValue); i += 2
            case "--seed":
                guard commandLineSeed == nil else {
                    FileHandle.standardError.write(Data("error: --seed specified more than once\n".utf8))
                    Darwin.exit(2)
                }
                commandLineSeed = parseCommandLineSeedOrExit(requireValue(arg, nextValue)); i += 2
            default:
                FileHandle.standardError.write(Data("error: unexpected argument '\(arg)' (with --replay-corpus)\n".utf8))
                Darwin.exit(2)
            }
        }

        guard !corpusPaths.isEmpty else {
            FileHandle.standardError.write(Data("error: --replay-corpus requires at least one corpus directory path\n".utf8))
            Darwin.exit(2)
        }

        // --gpu-capture-step / --gpu-capture-out come as a pair: one training
        // step captured as an Xcode .gputrace document (diagnostics only).
        switch (gpuCaptureStep, gpuCaptureOutPath) {
        case (nil, nil):
            break
        case (.some(let captureStep), .some(let capturePath)):
            guard captureStep >= 1 else {
                FileHandle.standardError.write(Data("error: --gpu-capture-step expects a step number >= 1, got \(captureStep)\n".utf8))
                Darwin.exit(2)
            }
            guard capturePath.hasSuffix(".gputrace") else {
                FileHandle.standardError.write(Data("error: --gpu-capture-out must name a .gputrace document, got '\(capturePath)'\n".utf8))
                Darwin.exit(2)
            }
        default:
            FileHandle.standardError.write(Data("error: --gpu-capture-step and --gpu-capture-out must be given together\n".utf8))
            Darwin.exit(2)
        }

        // --resume-exact preconditions (parse-time, before any GPU work): it
        // reconstructs the buffer from the start-model's saved resume metadata,
        // so it needs a --start-model and can't combine with the approximate
        // cold-refill resume flags.
        if resumeExact {
            if startModelPath == nil {
                FileHandle.standardError.write(Data("error: --resume-exact requires --start-model (a corpus-replay checkpoint carrying exact trainer state and its corpus position)\n".utf8))
                Darwin.exit(2)
            }
            if startShard != nil || startGameIndex != nil {
                FileHandle.standardError.write(Data("error: --resume-exact is mutually exclusive with --start-shard / --start-game-index\n".utf8))
                Darwin.exit(2)
            }
        }
        requireResumeExactForAcceptInexactOrExit(acceptInexact: acceptInexact, resumeExact: resumeExact)

        // Snapshot parameters on the main actor (init() runs on the main
        // thread), applying a --parameters file first. Everything below the
        // snapshot is plain Sendable data, so the off-actor replay task never
        // touches the @MainActor singleton (which would deadlock against the
        // `runBlocking` semaphore held on this thread).
        let params: ReplayParams = MainActor.assumeIsolated {
            if let pp = parametersPath {
                do {
                    let cfg = try CliTrainingConfig.loadAndApplyTransiently(path: pp)
                    // Corpus replay enforces no wall-clock limit (owner
                    // decision O-21): a file that sets one is refused rather
                    // than silently ignored.
                    if let refusal = cfg.corpusReplayRefusal(parametersPath: pp) {
                        SessionLogger.shared.log("[REPLAY] refused: \(refusal.message)")
                        FileHandle.standardError.write(Data("error: \(refusal.message)\n".utf8))
                        Darwin.exit(2)
                    }
                    if stepLimit == nil { stepLimit = cfg.trainingStepLimit }
                } catch {
                    FileHandle.standardError.write(Data("error: --parameters load/apply failed: \(error.localizedDescription)\n".utf8))
                    Darwin.exit(2)
                }
            }
            do {
                return try ReplayParams(TrainingParameters.shared.snapshot())
            } catch {
                FileHandle.standardError.write(Data("error: recording the training parameters failed: \(error.localizedDescription)\n".utf8))
                Darwin.exit(2)
            }
        }
        let runRandomSeed = resolveRunRandomSeed(commandLineSeed: commandLineSeed)

        // Mint the run's saved-model ModelID here on the main thread — the
        // minter is main-actor isolated and the replay loop runs off-actor.
        let runModelID = MainActor.assumeIsolated { ModelIDMinter.mint().value }

        let config = CorpusReplayConfig(
            corpusDirectories: corpusPaths.map { arg in
                guard let dir = resolveCorpusDirectory(arg) else {
                    let triedPath = URL(fileURLWithPath: (arg as NSString).expandingTildeInPath).path
                    let triedID = CorpusPaths.corporaDir.appendingPathComponent(arg).path
                    FileHandle.standardError.write(Data(
                        "error: corpus not found for '\(arg)' — no corpus.json at \(triedPath) or \(triedID)\n".utf8))
                    Darwin.exit(2)
                }
                return dir
            },
            stepLimit: stepLimit,
            epochs: epochs,
            startModelPath: startModelPath,
            presetName: presetName,
            startShard: startShard,
            startGameIndex: startGameIndex,
            resumeExact: resumeExact,
            acceptInexact: acceptInexact ?? [],
            outModelPath: outModelPath,
            overwriteOutModel: overwriteOutModel,
            enumerateCheckpoints: enumerateCheckpoints,
            runModelID: runModelID,
            output: resolveResultsOutputOrExit(path: outputPath, overwriteAuthorized: overwriteOutput),
            gpuCapture: gpuCaptureStep.flatMap { captureStep in
                gpuCaptureOutPath.map { path in
                    CorpusReplayConfig.GPUCapture(
                        step: captureStep,
                        outputURL: URL(fileURLWithPath: (path as NSString).expandingTildeInPath))
                }
            },
            runRandomSeed: runRandomSeed
        )
        CorpusReplayRunner.runAndExit(config: config, params: params)
    }

    // MARK: - Run seed (--seed)

    /// Parse `--accept-inexact <item,item,…>` (determinism plan D-7): the
    /// resume gaps an exact resume may proceed without. Given once; an
    /// unknown item is a usage error naming the valid ones.
    static func parseAcceptInexactOrExit(_ text: String, current: Set<ResumeGap>?) -> Set<ResumeGap> {
        guard current == nil else {
            FileHandle.standardError.write(Data("error: --accept-inexact specified more than once\n".utf8))
            Darwin.exit(2)
        }
        do {
            return try ResumeGap.parseAcceptList(text)
        } catch {
            FileHandle.standardError.write(Data("error: \(error.localizedDescription)\n".utf8))
            Darwin.exit(2)
        }
    }

    /// `--accept-inexact` qualifies `--resume-exact` and means nothing alone.
    static func requireResumeExactForAcceptInexactOrExit(acceptInexact: Set<ResumeGap>?, resumeExact: Bool) {
        if acceptInexact != nil && !resumeExact {
            FileHandle.standardError.write(Data("error: --accept-inexact qualifies --resume-exact and needs it\n".utf8))
            Darwin.exit(2)
        }
    }

    /// Parse `--train-vs-uci --max-plies <n>`: the ply cap every game against
    /// the engines is played to, which the run's session.json records. A cap
    /// below one ply plays no game, so it is refused here rather than raised
    /// to 1 out of sight while the record states the value given.
    static func parseMaxPliesPerGame(_ text: String) throws -> Int {
        guard let plies = Int(text) else {
            throw CLIRunRefusal(message: "--max-plies expects an integer value, got '\(text)'")
        }
        guard plies >= 1 else {
            throw CLIRunRefusal(message: "--max-plies must be at least 1, got \(plies)")
        }
        return plies
    }

    /// `parseMaxPliesPerGame`, or exit with a usage error.
    static func parseMaxPliesPerGameOrExit(_ text: String) -> Int {
        do {
            return try parseMaxPliesPerGame(text)
        } catch {
            FileHandle.standardError.write(Data("error: \(error.localizedDescription)\n".utf8))
            Darwin.exit(2)
        }
    }

    /// Parse a `--seed` value or exit with a usage error.
    static func parseCommandLineSeedOrExit(_ text: String) -> UInt64 {
        do {
            return try RunRandomSeed.parseCommandLineSeed(text)
        } catch {
            FileHandle.standardError.write(Data("error: \(error.localizedDescription)\n".utf8))
            Darwin.exit(2)
        }
    }

    /// Resolve a headless run's master seed from the (already applied)
    /// settings and `--seed`, on the main thread. The runner logs its
    /// `logLines` once its log is open. The one resolution both headless
    /// training runners use.
    static func resolveRunRandomSeed(commandLineSeed: UInt64?) -> RunRandomSeed {
        MainActor.assumeIsolated {
            let snapshot = TrainingParameters.shared.snapshot()
            return RunRandomSeed.resolve(
                mode: snapshot.randomSeedMode,
                configuredSeed: snapshot.randomSeed,
                commandLineSeed: commandLineSeed,
                drawSeed: RunRandomSeed.systemDrawnSeed
            )
        }
    }

    // MARK: - Train-vs-UCI pre-flight (--train-vs-uci)

    /// Headless trainer that plays the live trainer network against external
    /// UCI engines and trains on the games. Repeatable `--train-vs-uci
    /// "cmd=/path/to/stockfish;n=3;go=nodes 1;UCI_Elo=1400"` declares one
    /// opponent kind (cmd = path, n = instance count, go = per-move limit,
    /// everything else = setoption pairs). Saves session folders
    /// (`TrainVsUciSession`: --out-session-dir, --save-replay-buffer) and,
    /// with --enumerate-checkpoints [--checkpoint-stem], step files; takes
    /// --start-model (a model file or a session folder), --resume-exact,
    /// --accept-inexact, --preset, --parameters, --training-step-limit,
    /// --training-time-limit.
    private static func handleTrainVsUciIfPresent(rawArgs: [String]) {
        guard rawArgs.contains("--train-vs-uci") else { return }

        var opponentSpecStrings: [String] = []
        var startModelPath: String? = nil
        var outSessionDir: String? = nil
        var saveReplayBuffer = false
        var checkpointStem: String? = nil
        // See the corpus handler: this static pre-flight must parse `--output`
        // itself.
        var outputPath: String? = nil
        var overwriteOutput = false
        var presetName: String? = nil
        var parametersPath: String? = nil
        var stepLimit: Int? = nil
        var timeLimitSec: Double? = nil
        var enumerateCheckpoints = false
        var resumeExact = false
        var acceptInexact: Set<ResumeGap>? = nil
        var maxPliesPerGame = 400
        var evalSyncEverySteps = 10
        var commandLineSeed: UInt64? = nil

        func requireValue(_ flag: String, _ v: String?) -> String {
            guard let v else {
                FileHandle.standardError.write(Data("error: \(flag) requires a value\n".utf8))
                Darwin.exit(2)
            }
            return v
        }
        func requireInt(_ flag: String, _ v: String?) -> Int {
            let s = requireValue(flag, v)
            guard let n = Int(s) else {
                FileHandle.standardError.write(Data("error: \(flag) expects an integer value, got '\(s)'\n".utf8))
                Darwin.exit(2)
            }
            return n
        }

        var i = 0
        while i < rawArgs.count {
            let arg = rawArgs[i]
            let nextValue: String? = {
                guard i + 1 < rawArgs.count else { return nil }
                let v = rawArgs[i + 1]
                return v.hasPrefix("--") ? nil : v
            }()
            switch arg {
            case "--train-vs-uci":
                opponentSpecStrings.append(requireValue(arg, nextValue)); i += 2
            case "--start-model":
                startModelPath = requireValue(arg, nextValue); i += 2
            case "--out-model", "--overwrite-out-model":
                // Session folders replaced the rolling model file; an old
                // command line is refused rather than reinterpreted.
                let message = "error: \(arg) does not apply to --train-vs-uci: it saves session folders "
                    + "(--out-session-dir, default the app's Sessions folder; --save-replay-buffer to include the buffer). "
                    + "Step checkpoints: --enumerate-checkpoints [--checkpoint-stem <path stem>]\n"
                FileHandle.standardError.write(Data(message.utf8))
                Darwin.exit(2)
            case "--out-session-dir":
                outSessionDir = requireValue(arg, nextValue); i += 2
            case "--save-replay-buffer":
                saveReplayBuffer = true; i += 1   // boolean flag, no value
            case "--checkpoint-stem":
                checkpointStem = requireValue(arg, nextValue); i += 2
            case "--output":
                outputPath = requireValue(arg, nextValue); i += 2
            case "--overwrite-output":
                overwriteOutput = true; i += 1   // boolean flag, no value
            case "--preset":
                presetName = requireValue(arg, nextValue); i += 2
            case "--parameters":
                parametersPath = requireValue(arg, nextValue); i += 2
            case "--training-step-limit":
                stepLimit = requireInt(arg, nextValue); i += 2
            case "--training-time-limit":
                let s = requireValue(arg, nextValue)
                guard let t = Double(s), t > 0 else {
                    FileHandle.standardError.write(Data("error: --training-time-limit expects seconds > 0, got '\(s)'\n".utf8))
                    Darwin.exit(2)
                }
                timeLimitSec = t; i += 2
            case "--max-plies":
                maxPliesPerGame = parseMaxPliesPerGameOrExit(requireValue(arg, nextValue)); i += 2
            case "--eval-sync-steps":
                evalSyncEverySteps = requireInt(arg, nextValue); i += 2
            case "--enumerate-checkpoints":
                enumerateCheckpoints = true; i += 1
            case "--resume-exact":
                resumeExact = true; i += 1   // boolean flag, no value
            case "--accept-inexact":
                acceptInexact = parseAcceptInexactOrExit(requireValue(arg, nextValue), current: acceptInexact); i += 2
            case "--seed":
                guard commandLineSeed == nil else {
                    FileHandle.standardError.write(Data("error: --seed specified more than once\n".utf8))
                    Darwin.exit(2)
                }
                commandLineSeed = parseCommandLineSeedOrExit(requireValue(arg, nextValue)); i += 2
            default:
                FileHandle.standardError.write(Data("error: unexpected argument '\(arg)' (with --train-vs-uci)\n".utf8))
                Darwin.exit(2)
            }
        }

        if resumeExact && startModelPath == nil {
            FileHandle.standardError.write(Data("error: --resume-exact requires --start-model (a session folder or a checkpoint carrying exact trainer state)\n".utf8))
            Darwin.exit(2)
        }
        requireResumeExactForAcceptInexactOrExit(acceptInexact: acceptInexact, resumeExact: resumeExact)
        if checkpointStem != nil && !enumerateCheckpoints {
            FileHandle.standardError.write(Data("error: --checkpoint-stem names step checkpoints; it needs --enumerate-checkpoints\n".utf8))
            Darwin.exit(2)
        }

        // Parse each opponent spec: "cmd=/path;n=3;go=nodes 1;UCI_Elo=1400".
        func parseOpponent(_ s: String) -> TrainVsUciOpponentSpec {
            var command: String? = nil
            var count = 1
            var goLimit = "depth 1"
            var options: [UCIArbiter.Option] = []
            for rawField in s.split(separator: ";") {
                let field = rawField.trimmingCharacters(in: .whitespaces)
                if field.isEmpty { continue }
                guard let eq = field.firstIndex(of: "=") else {
                    FileHandle.standardError.write(Data("error: --train-vs-uci field '\(field)' is not key=value\n".utf8))
                    Darwin.exit(2)
                }
                let key = String(field[..<eq]).trimmingCharacters(in: .whitespaces)
                let value = String(field[field.index(after: eq)...]).trimmingCharacters(in: .whitespaces)
                switch key.lowercased() {
                case "cmd": command = value
                case "n":
                    guard let n = Int(value), n >= 1 else {
                        FileHandle.standardError.write(Data("error: --train-vs-uci n= expects a positive integer, got '\(value)'\n".utf8))
                        Darwin.exit(2)
                    }
                    count = n
                case "go": goLimit = value
                default: options.append(UCIArbiter.Option(name: key, value: value))
                }
            }
            guard let command, !command.isEmpty else {
                FileHandle.standardError.write(Data("error: --train-vs-uci spec '\(s)' is missing required cmd=<path>\n".utf8))
                Darwin.exit(2)
            }
            let kind = URL(fileURLWithPath: (command as NSString).expandingTildeInPath)
                .deletingPathExtension().lastPathComponent
            return TrainVsUciOpponentSpec(command: command, count: count, goLimit: goLimit, options: options, kind: kind)
        }
        var opponents = opponentSpecStrings.map(parseOpponent)
        // Disambiguate duplicate kind labels — two specs may name the same
        // executable (e.g. one stockfish pool at UCI_Elo=1400 and another at
        // 1800). Without this, both pools would merge in the per-kind stats
        // and their instance labels (`stockfish#1`…) would collide. A repeat
        // gets the first `base-N` suffix that isn't already taken — probing
        // past any that collide with another spec's real basename (e.g.
        // `stockfish`, an actual `stockfish-2`, then another `stockfish`
        // becomes `stockfish-3`, not a second `stockfish-2`).
        var usedKinds = Set<String>()
        for i in opponents.indices {
            let base = opponents[i].kind
            var kind = base
            var n = 2
            while usedKinds.contains(kind) { kind = "\(base)-\(n)"; n += 1 }
            usedKinds.insert(kind)
            if kind != base {
                let o = opponents[i]
                opponents[i] = TrainVsUciOpponentSpec(
                    command: o.command, count: o.count, goLimit: o.goLimit,
                    options: o.options, kind: kind)
            }
        }

        // Snapshot training parameters on the main actor (mirrors the
        // --replay-corpus handler), applying a --parameters file first.
        let params: ReplayParams = MainActor.assumeIsolated {
            if let pp = parametersPath {
                do {
                    let cfg = try CliTrainingConfig.loadAndApplyTransiently(path: pp)
                    if stepLimit == nil { stepLimit = cfg.trainingStepLimit }
                    if timeLimitSec == nil { timeLimitSec = cfg.trainingTimeLimitSec }
                } catch {
                    FileHandle.standardError.write(Data("error: --parameters load/apply failed: \(error.localizedDescription)\n".utf8))
                    Darwin.exit(2)
                }
            }
            do {
                return try ReplayParams(TrainingParameters.shared.snapshot())
            } catch {
                FileHandle.standardError.write(Data("error: recording the training parameters failed: \(error.localizedDescription)\n".utf8))
                Darwin.exit(2)
            }
        }
        let runRandomSeed = resolveRunRandomSeed(commandLineSeed: commandLineSeed)

        let runModelID = MainActor.assumeIsolated { ModelIDMinter.mint().value }

        let config = TrainVsUciConfig(
            opponents: opponents,
            stepLimit: stepLimit,
            timeLimitSec: timeLimitSec,
            startModelPath: startModelPath,
            resumeExact: resumeExact,
            acceptInexact: acceptInexact ?? [],
            presetName: presetName,
            sessionDirectory: outSessionDir.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath, isDirectory: true) }
                ?? CheckpointPaths.sessionsDir,
            saveReplayBuffer: saveReplayBuffer,
            enumerateCheckpoints: enumerateCheckpoints,
            checkpointStem: checkpointStem,
            maxPliesPerGame: maxPliesPerGame,
            evalSyncEverySteps: evalSyncEverySteps,
            runModelID: runModelID,
            output: resolveResultsOutputOrExit(path: outputPath, overwriteAuthorized: overwriteOutput),
            runRandomSeed: runRandomSeed
        )
        TrainVsUciRunner.runAndExit(config: config, params: params)
    }

    /// The `--output` destination of a headless run, checked before the run
    /// starts (`CliResultsOutput.preflight`); nil when no `--output` was given.
    /// A refusal, or `--overwrite-output` without `--output`, prints the reason
    /// and exits 2. Used by `--replay-corpus` and `--train-vs-uci`; GUI
    /// `--train` applies the same check through its own error collection.
    static func resolveResultsOutputOrExit(path: String?, overwriteAuthorized: Bool) -> CliResultsOutput? {
        guard let path else {
            if overwriteAuthorized {
                FileHandle.standardError.write(Data("error: --overwrite-output needs --output\n".utf8))
                Darwin.exit(2)
            }
            return nil
        }
        do {
            return try CliResultsOutput.preflight(
                url: URL(fileURLWithPath: (path as NSString).expandingTildeInPath),
                overwriteAuthorized: overwriteAuthorized)
        } catch {
            FileHandle.standardError.write(Data("error: \(error.localizedDescription)\n".utf8))
            Darwin.exit(2)
        }
    }

    // MARK: - Corpus validation pre-flight (--validate-corpus)

    /// Inspects `rawArgs` for `--validate-corpus <dir|id>` (repeatable). If
    /// present, validates each corpus (shard integrity + `corpus.json`
    /// consistency), optionally repairs with `--fix` (recovers unsealed `.open`
    /// shards and recomputes stale metadata counts — see `CorpusValidator`),
    /// prints a report, and exits: 0 if every corpus is valid, 1 if any problem
    /// remains (or a target can't be resolved), 2 on a usage error. `--quick`
    /// skips the shard-body SHA/CRC pass (header/trailer counts only). Runs
    /// before the strict-CLI parser and the SwiftUI WindowGroup.
    ///
    /// `--fix` starts the session log, so each shard recovery's
    /// `[CORPUS-RECOVERY]` line is kept alongside the printed report.
    private static func handleValidateCorpusIfPresent(rawArgs: [String]) {
        guard rawArgs.contains("--validate-corpus") else { return }

        var targets: [String] = []
        var fix = false
        var quick = false

        var i = 0
        while i < rawArgs.count {
            let arg = rawArgs[i]
            let nextValue: String? = {
                guard i + 1 < rawArgs.count else { return nil }
                let v = rawArgs[i + 1]
                return v.hasPrefix("--") ? nil : v
            }()
            switch arg {
            case "--validate-corpus":
                guard let v = nextValue else {
                    FileHandle.standardError.write(Data("error: --validate-corpus requires a corpus directory path or ID\n".utf8))
                    Darwin.exit(2)
                }
                targets.append(v); i += 2
            case "--fix":
                fix = true; i += 1   // boolean flag, no value
            case "--quick":
                quick = true; i += 1  // boolean flag, no value
            default:
                FileHandle.standardError.write(Data("error: unexpected argument '\(arg)' (with --validate-corpus)\n".utf8))
                Darwin.exit(2)
            }
        }

        guard !targets.isEmpty else {
            FileHandle.standardError.write(Data("error: --validate-corpus requires at least one corpus directory path or ID\n".utf8))
            Darwin.exit(2)
        }

        func out(_ s: String) { FileHandle.standardOutput.write(Data((s + "\n").utf8)) }

        if fix {
            SessionLogger.shared.start()
            SessionLogger.shared.log("[CORPUS-RECOVERY] --validate-corpus --fix build=\(BuildInfo.buildNumber) targets=\(targets)")
        }

        var worstExit: Int32 = 0
        for target in targets {
            guard let dir = resolveCorpusDirectory(target) else {
                out("Corpus '\(target)': NOT FOUND (no corpus.json at that path or under Corpora/)")
                worstExit = max(worstExit, 1)
                continue
            }
            let report: CorpusValidationReport
            do {
                report = try CorpusValidator.validate(directory: dir, verifyIntegrity: !quick, fix: fix)
            } catch {
                out("Corpus at \(dir.path): ERROR — \(error.localizedDescription)")
                worstExit = max(worstExit, 1)
                continue
            }
            out(formatCorpusValidationReport(report))
            if !report.isValid { worstExit = max(worstExit, 1) }
        }
        if fix {
            SessionLogger.shared.shutdown()
        }
        Darwin.exit(worstExit)
    }

    /// Render a `CorpusValidationReport` as a human-readable block for the
    /// `--validate-corpus` CLI.
    private static func formatCorpusValidationReport(_ r: CorpusValidationReport) -> String {
        var lines: [String] = []
        lines.append("Corpus \(r.corpusID)")
        lines.append("  path    : \(r.directory.path)")
        lines.append("  shards  : \(r.shardCount)   games: \(r.totalGames)   plies: \(r.totalPlies)   integrity: \(r.integrityVerified ? "verified (SHA+CRC)" : "counts-only")")
        if r.findings.isEmpty {
            lines.append("  result  : OK — no problems")
            return lines.joined(separator: "\n")
        }
        for f in r.findings {
            let tag: String
            if f.fixed {
                tag = "fixed"
            } else {
                switch f.severity {
                case .error:   tag = f.fixable ? "err* " : "error"
                case .warning: tag = f.fixable ? "warn*" : "warn "
                case .info:    tag = "info "
                }
            }
            lines.append("  [\(tag)] \(f.code): \(f.message)")
        }
        let remaining = r.unresolvedProblemCount
        if remaining == 0 {
            let fixedCount = r.findings.filter { $0.fixed }.count
            lines.append("  result  : OK — \(fixedCount) fixed, no problems remain")
        } else {
            let hasFixable = r.findings.contains { $0.fixable && !$0.fixed }
            let hint = hasFixable ? "; rerun with --fix to repair the fixable ones (marked *)" : ""
            lines.append("  result  : \(remaining) problem(s) remain — \(r.errorCount) error, \(r.warningCount) warning\(hint)")
        }
        return lines.joined(separator: "\n")
    }

    /// Resolve a `--replay-corpus` argument to a corpus directory: accepts
    /// either a filesystem path (absolute, or relative to the working
    /// directory) or a bare corpus ID resolved under the shared `Corpora/`
    /// store. Prefers an existing path; returns the directory that contains a
    /// `corpus.json`, or nil if neither location does. `corporaDir` is injected
    /// for testing.
    static func resolveCorpusDirectory(_ arg: String,
                                       corporaDir: URL = CorpusPaths.corporaDir) -> URL? {
        let fm = FileManager.default
        let asPath = URL(fileURLWithPath: (arg as NSString).expandingTildeInPath, isDirectory: true)
        if fm.fileExists(atPath: asPath.appendingPathComponent("corpus.json").path) { return asPath }
        let asID = corporaDir.appendingPathComponent(arg, isDirectory: true)
        if fm.fileExists(atPath: asID.appendingPathComponent("corpus.json").path) { return asID }
        return nil
    }

    // MARK: - PGN import pre-flight (--import-pgn)

    /// Inspects `rawArgs` for `--import-pgn <path>`. If present, parses the
    /// import filters, hands control to `PGNImporter.runImportAndExit`, and
    /// never returns. No GPU / no SwiftUI — pure parse + disk I/O.
    private static func handleImportPGNIfPresent(rawArgs: [String]) {
        guard rawArgs.contains("--import-pgn") else { return }

        var inputPath: String? = nil
        var corpusName: String? = nil
        var minRating: Int? = nil
        var maxGames: Int? = nil
        var minPlies = 1
        var timeControls: [String]? = nil
        var shardSoftLimitMB = 64
        var maxStorageBytes: Int? = nil
        var importThreads: Int? = nil
        var failOnError = true

        var i = 0
        while i < rawArgs.count {
            let arg = rawArgs[i]
            let nextValue: String? = {
                guard i + 1 < rawArgs.count else { return nil }
                let v = rawArgs[i + 1]
                return v.hasPrefix("--") ? nil : v
            }()
            switch arg {
            case "--import-pgn":
                if let v = nextValue { inputPath = v; i += 2 } else { i += 1 }
            case "--corpus-name":
                if let v = nextValue { corpusName = v; i += 2 } else { i += 1 }
            case "--min-rating":
                if let v = nextValue { minRating = Int(v); i += 2 } else { i += 1 }
            case "--max-games":
                if let v = nextValue { maxGames = Int(v); i += 2 } else { i += 1 }
            case "--min-plies":
                if let v = nextValue { minPlies = max(1, Int(v) ?? 1); i += 2 } else { i += 1 }
            case "--shard-soft-limit-mb":
                if let v = nextValue { shardSoftLimitMB = max(1, Int(v) ?? 64); i += 2 } else { i += 1 }
            case "--time-control":
                if let v = nextValue {
                    timeControls = v.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces).lowercased() }
                    i += 2
                } else { i += 1 }
            case "--max-storage":
                guard let v = nextValue, let bytes = parseByteSize(v) else {
                    FileHandle.standardError.write(Data("error: --max-storage requires a valid size (e.g. 2GB, 500MB)\n".utf8))
                    Darwin.exit(2)
                }
                maxStorageBytes = bytes; i += 2
            case "--import-threads":
                guard let v = nextValue, let n = Int(v), n >= 1 else {
                    FileHandle.standardError.write(Data("error: --import-threads requires a positive integer\n".utf8))
                    Darwin.exit(2)
                }
                importThreads = n; i += 2
            case "--lenient":
                failOnError = false; i += 1
            default:
                i += 1
            }
        }

        guard let path = inputPath else {
            FileHandle.standardError.write(Data("error: --import-pgn requires a file path (.pgn or .pgn.zst)\n".utf8))
            Darwin.exit(2)
        }

        let config = PGNImportConfig(
            inputPath: path,
            corpusName: corpusName,
            minRating: minRating,
            maxGames: maxGames,
            minPlies: minPlies,
            timeControlClasses: timeControls,
            shardSoftLimitMB: shardSoftLimitMB,
            maxStorageBytes: maxStorageBytes,
            importThreads: importThreads,
            failOnError: failOnError
        )
        PGNImporter.runImportAndExit(config: config)
    }

    /// Parse a human byte size like `2GB`, `500MB`, `1.5G`, or a bare byte
    /// count (binary units: KiB/MiB/GiB/TiB). Returns nil if unparseable.
    private static func parseByteSize(_ s: String) -> Int? {
        let t = s.trimmingCharacters(in: .whitespaces).uppercased()
        let units: [(String, Double)] = [
            ("TB", 1099511627776), ("GB", 1073741824), ("MB", 1048576), ("KB", 1024),
            ("T", 1099511627776), ("G", 1073741824), ("M", 1048576), ("K", 1024), ("B", 1)
        ]
        for (suffix, mult) in units where t.hasSuffix(suffix) {
            let numPart = t.dropLast(suffix.count).trimmingCharacters(in: .whitespaces)
            guard let value = Double(numPart), value.isFinite, value >= 0 else { return nil }
            let bytes = value * mult
            guard bytes < Double(Int.max) else { return nil }
            return Int(bytes)
        }
        return Int(t)
    }

    // MARK: - Batch-size sweep pre-flight (--sweep)

    /// Inspects `rawArgs` for `--sweep`. If present, validates the optional
    /// companions (`--sweep-sizes <csv>`, `--sweep-seconds <n>`), hands control
    /// to `SweepCLI.runAndExit`, and never returns. Runs before the strict-CLI
    /// parser (which would reject `--sweep` as unknown) and before the SwiftUI
    /// `WindowGroup` — so it's a pure headless measurement, no window, no
    /// auto-resume sheet starting training under us.
    private static func handleSweepIfPresent(rawArgs: [String]) {
        let sweepFlag = "--sweep"
        let sizesFlag = "--sweep-sizes"
        let secondsFlag = "--sweep-seconds"
        guard rawArgs.contains(sweepFlag) else { return }

        // Only the two companion flags are allowed alongside.
        let allowedFlags: Set<String> = [sweepFlag, sizesFlag, secondsFlag]
        if let bad = rawArgs.first(where: { $0.hasPrefix("--") && !allowedFlags.contains($0) }) {
            FileHandle.standardError.write(Data(
                "error: \(sweepFlag) does not accept '\(bad)' (only \(sizesFlag) <csv> and \(secondsFlag) <n> allowed)\n".utf8
            ))
            Darwin.exit(40)
        }

        // --sweep-sizes <comma-separated positive ints>
        var sizes: [Int]? = nil
        if let idx = rawArgs.firstIndex(of: sizesFlag) {
            let valueIdx = idx + 1
            guard valueIdx < rawArgs.count, !rawArgs[valueIdx].hasPrefix("--") else {
                FileHandle.standardError.write(Data(
                    "error: \(sizesFlag) requires a comma-separated list, e.g. 256,512,1024\n".utf8
                ))
                Darwin.exit(41)
            }
            let parsed = rawArgs[valueIdx]
                .split(separator: ",")
                .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
            guard !parsed.isEmpty, parsed.allSatisfy({ $0 > 0 }) else {
                FileHandle.standardError.write(Data(
                    "error: \(sizesFlag) value '\(rawArgs[valueIdx])' is not a list of positive integers\n".utf8
                ))
                Darwin.exit(42)
            }
            sizes = parsed
        }

        // --sweep-seconds <positive double> (default: SessionController's)
        var secondsPerSize = SessionController.sweepSecondsPerSize
        if let idx = rawArgs.firstIndex(of: secondsFlag) {
            let valueIdx = idx + 1
            guard valueIdx < rawArgs.count, let v = Double(rawArgs[valueIdx]), v > 0 else {
                FileHandle.standardError.write(Data(
                    "error: \(secondsFlag) requires a positive number of seconds\n".utf8
                ))
                Darwin.exit(43)
            }
            secondsPerSize = v
        }

        SweepCLI.runAndExit(sizes: sizes, secondsPerSize: secondsPerSize)
    }

    // MARK: - Depth (block-count) sweep pre-flight (--arch-sweep)

    /// Inspects `rawArgs` for `--arch-sweep`. If present, parses the optional
    /// companions (`--arch-sweep-blocks <csv>`, `--arch-sweep-steps <n>`,
    /// `--arch-sweep-batch <n>`, `--arch-sweep-out <path>`,
    /// `--arch-sweep-out-overwrite`) and hands control to
    /// `ArchSweepCLI.runAndExit`, which never returns. Investigation-only.
    private static func handleArchSweepIfPresent(rawArgs: [String]) {
        let flag = "--arch-sweep"
        guard rawArgs.contains(flag) else { return }
        let blocksFlag = "--arch-sweep-blocks"
        let stepsFlag = "--arch-sweep-steps"
        let batchFlag = "--arch-sweep-batch"
        let outFlag = "--arch-sweep-out"
        let replaceOutFlag = ArchSweepCLI.replaceExistingOutFlag

        let allowedFlags: Set<String> = [flag, blocksFlag, stepsFlag, batchFlag, outFlag, replaceOutFlag]
        if let bad = rawArgs.first(where: { $0.hasPrefix("--") && !allowedFlags.contains($0) }) {
            FileHandle.standardError.write(Data(
                "error: \(flag) does not accept '\(bad)'\n".utf8
            ))
            Darwin.exit(50)
        }

        func value(after f: String) -> String? {
            guard let idx = rawArgs.firstIndex(of: f) else { return nil }
            let vi = idx + 1
            guard vi < rawArgs.count, !rawArgs[vi].hasPrefix("--") else {
                FileHandle.standardError.write(Data("error: \(f) requires a value\n".utf8))
                Darwin.exit(51)
            }
            return rawArgs[vi]
        }

        var blocks = [20, 50, 80, 110, 140]
        if let raw = value(after: blocksFlag) {
            let parsed = raw.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
            guard !parsed.isEmpty, parsed.allSatisfy({ $0 > 0 }) else {
                FileHandle.standardError.write(Data("error: \(blocksFlag) '\(raw)' is not a list of positive ints\n".utf8))
                Darwin.exit(52)
            }
            blocks = parsed
        }
        var steps = 6
        if let raw = value(after: stepsFlag) {
            guard let v = Int(raw), v > 0 else {
                FileHandle.standardError.write(Data("error: \(stepsFlag) requires a positive int\n".utf8))
                Darwin.exit(53)
            }
            steps = v
        }
        var batch = 512
        if let raw = value(after: batchFlag) {
            guard let v = Int(raw), v > 0 else {
                FileHandle.standardError.write(Data("error: \(batchFlag) requires a positive int\n".utf8))
                Darwin.exit(54)
            }
            batch = v
        }
        let outPath = value(after: outFlag) ?? "/tmp/arch_bench.jsonl"

        ArchSweepCLI.runAndExit(blocks: blocks, steps: steps, batch: batch, outPath: outPath,
                                replaceExistingOut: rawArgs.contains(replaceOutFlag))
    }

    // MARK: - Checkpoint probe pre-flight (--probe-model)

    /// Inspects `rawArgs` for `--probe-model`. If present, parses the
    /// optional companions (`--probe-set <200|wide|both>` or
    /// `--probe-set-file <set.json>`, `--probe-out <path>`, `--probe-positions-out <path>`,
    /// `--probe-out-overwrite`) and hands control to
    /// `ProbeModelCLI.runAndExit`, which never returns.
    /// Investigation-only — retro-probes saved checkpoints with the
    /// Lichess tactical batteries.
    private static func handleProbeModelIfPresent(rawArgs: [String]) {
        let flag = "--probe-model"
        guard rawArgs.contains(flag) else { return }
        let setFlag = "--probe-set"
        let outFlag = "--probe-out"
        let replaceOutFlag = ProbeModelCLI.replaceExistingOutFlag
        let positionsOutFlag = ProbeModelCLI.positionsOutFlag
        let setFileFlag = ProbeModelCLI.setFileFlag

        let recordsOutFlag = ProbeModelCLI.recordsOutFlag
        let allowedFlags: Set<String> = [flag, setFlag, setFileFlag, outFlag, positionsOutFlag, recordsOutFlag, replaceOutFlag]
        if let bad = rawArgs.first(where: { $0.hasPrefix("--") && !allowedFlags.contains($0) }) {
            FileHandle.standardError.write(Data(
                "error: \(flag) does not accept '\(bad)'\n".utf8
            ))
            Darwin.exit(60)
        }
        // Each flag once: a repeated one (two models given) would silently
        // use the first and succeed.
        if let repeated = allowedFlags.first(where: { flagName in rawArgs.filter { $0 == flagName }.count > 1 }) {
            FileHandle.standardError.write(Data("error: \(repeated) given more than once\n".utf8))
            Darwin.exit(60)
        }

        func value(after f: String) -> String? {
            guard let idx = rawArgs.firstIndex(of: f) else { return nil }
            let vi = idx + 1
            guard vi < rawArgs.count, !rawArgs[vi].hasPrefix("--") else {
                FileHandle.standardError.write(Data("error: \(f) requires a value\n".utf8))
                Darwin.exit(62)
            }
            return rawArgs[vi]
        }

        guard let modelPath = value(after: flag) else {
            FileHandle.standardError.write(Data(
                "error: \(flag) requires a path (weight file, .dcmsession dir, or a directory of sessions)\n".utf8
            ))
            Darwin.exit(63)
        }
        let source: ProbeModelCLI.ProbeBatterySource
        switch (value(after: setFlag), value(after: setFileFlag)) {
        case (.some, .some):
            FileHandle.standardError.write(Data(
                "error: \(setFlag) and \(setFileFlag) cannot be combined; give one\n".utf8
            ))
            Darwin.exit(71)
        case (nil, .some(let setFilePath)):
            source = .setFile(path: setFilePath)
        case (.some(let raw), nil):
            guard let parsed = ProbeModelCLI.ProbeSet(rawValue: raw) else {
                FileHandle.standardError.write(Data(
                    "error: \(setFlag) must be 200, wide, or both; got '\(raw)'\n".utf8
                ))
                Darwin.exit(64)
            }
            source = .bundled(parsed)
        case (nil, nil):
            source = .bundled(.both)
        }
        ProbeModelCLI.runAndExit(modelPath: modelPath, source: source, outPath: value(after: outFlag),
                                 positionsOutPath: value(after: positionsOutFlag),
                                 recordsOutPath: value(after: recordsOutFlag),
                                 replaceExistingOut: rawArgs.contains(replaceOutFlag))
    }

    // MARK: - Numerics audit / network analysis pre-flight (--analyze-numerics, --analyze-network)

    /// Inspects `rawArgs` for `--analyze-numerics` or `--analyze-network`. If present, parses the
    /// optional companions (`--numerics-corpus <shard>`, `--numerics-out
    /// <dir>`, `--numerics-static-only`) and hands control to
    /// `NumericsAuditCLI.runAndExit`, which never returns.
    /// `--replay-health-log <log> [<log> …] [--learning-grace-steps N]
    /// [--lr-warmup-steps N] [--segment-step-as-trainer-step]`: see
    /// `TrainingHealthReplayCLI`. Never returns when the flag is present.
    private static func handleReplayHealthLogIfPresent(rawArgs: [String]) {
        guard rawArgs.contains(TrainingHealthReplayCLI.flag) else { return }
        TrainingHealthReplayCLI.runAndExit(arguments: rawArgs)
    }

    private static func handleAnalyzeNumericsIfPresent(rawArgs: [String]) {
        // `--analyze-network` runs the weight and value-head analyzers before
        // the same audit (`NumericsAuditCLI.Scope`); both take the same options.
        let scope: NumericsAuditCLI.Scope
        switch (rawArgs.contains(NumericsAuditCLI.Scope.network.flag), rawArgs.contains(NumericsAuditCLI.Scope.numericsOnly.flag)) {
        case (true, true):
            FileHandle.standardError.write(Data("error: give one of --analyze-network and --analyze-numerics\n".utf8))
            Darwin.exit(80)
        case (true, false): scope = .network
        case (false, true): scope = .numericsOnly
        case (false, false): return
        }
        let flag = scope.flag
        let corpusFlag = "--numerics-corpus"
        let outFlag = "--numerics-out"
        let staticOnlyFlag = "--numerics-static-only"

        let allowedFlags: Set<String> = [flag, corpusFlag, outFlag, staticOnlyFlag]
        if let bad = rawArgs.first(where: { $0.hasPrefix("--") && !allowedFlags.contains($0) }) {
            FileHandle.standardError.write(Data("error: \(flag) does not accept '\(bad)'\n".utf8))
            Darwin.exit(80)
        }

        func value(after f: String) -> String? {
            guard let idx = rawArgs.firstIndex(of: f) else { return nil }
            let vi = idx + 1
            guard vi < rawArgs.count, !rawArgs[vi].hasPrefix("--") else {
                FileHandle.standardError.write(Data("error: \(f) requires a value\n".utf8))
                Darwin.exit(81)
            }
            return rawArgs[vi]
        }

        guard let path = value(after: flag) else {
            FileHandle.standardError.write(Data("error: \(flag) requires a path (a weight file or a folder)\n".utf8))
            Darwin.exit(82)
        }
        NumericsAuditCLI.runAndExit(
            path: path,
            corpusShardPath: value(after: corpusFlag),
            outDirectory: value(after: outFlag),
            staticOnly: rawArgs.contains(staticOnlyFlag),
            scope: scope
        )
    }

    // MARK: - Fresh-net mint pre-flight (--new-model)

    /// `--new-model --architecture <name|preset.json|path> [--out-model <path>]
    /// [--seed <u64> | --init-seed <u64>]`: build an untrained net and write it
    /// to safetensors, then exit. The init seed derives from the run seed
    /// (`ModelInitSeedChoice`, Engram plan E11 / R7): `--seed`, else the
    /// configured `random_seed_mode` / `random_seed` (mode 0 draws one), each
    /// through `RunRandomSeed.resolve` — the same init seed a fresh
    /// corpus-replay run on that seed gets. `--init-seed` names the init seed
    /// directly (an explicit override); the two together are refused (exit
    /// 79). The same seed and architecture give bit-identical trainable
    /// tensors, and BN running statistics equal to float tolerance, since a
    /// GPU warmup forward calibrates them; the seed, its source and the run
    /// seed are logged and recorded in the file. No training. `--architecture` accepts a built-in preset name, a user-saved
    /// preset (a `Presets/<name>.json` written by the Build-New-Model screen,
    /// with or without the `.json` suffix), or a path to any `NamedArchitecture`
    /// JSON — resolved + validated through `ArchitecturePresetStore`. Mints the
    /// ModelID here (main actor) and hands the GPU build off to
    /// `NewModelCLI.runAndExit`.
    private static func handleNewModelIfPresent(rawArgs: [String]) {
        let flag = "--new-model"
        guard rawArgs.contains(flag) else { return }
        func fail(_ message: String, _ code: Int32) -> Never {
            FileHandle.standardError.write(Data((message + "\n").utf8))
            Darwin.exit(code)
        }
        // Every flag once, every value flag with its value, `--seed` and
        // `--init-seed` never together (`NewModelArguments`).
        let arguments: NewModelArguments
        do {
            arguments = try NewModelArguments.parse(rawArgs)
        } catch {
            fail("error: \(flag): \(error)", error.exitCode)
        }
        let archFlag = NewModelArguments.architectureFlag
        let nameFlag = NewModelArguments.nameFlag

        // --architecture accepts a built-in preset name, a user-saved preset
        // name (with or without a `.json` suffix, from the Presets folder), or
        // a path to a NamedArchitecture JSON. ArchitecturePresetStore resolves
        // (name-in-normal-place first, then path) AND validates — a malformed
        // arch is a clear error, not a silent bad build.
        guard let archValue = arguments.architecture else {
            let builtins = NetworkArchitecture.Preset.allCases.map(\.rawValue).joined(separator: ", ")
            let saved = ArchitecturePresetStore.userPresets().map(\.name)
            let savedStr = saved.isEmpty ? "(none)" : saved.joined(separator: ", ")
            fail("error: \(flag) requires \(archFlag) <preset-name | preset.json | /path/to/arch.json>.\n"
                 + "  built-in presets: \(builtins)\n"
                 + "  saved presets in \(ArchitecturePresetStore.presetsDirURL.path): \(savedStr)", 77)
        }
        let resolved: ArchitecturePresetStore.ResolvedArchitecture
        do {
            resolved = try ArchitecturePresetStore.resolveArchitecture(nameOrPath: archValue)
        } catch {
            fail("error: \(flag) \(archFlag): \(error)", 77)
        }
        // The model's naming (MODEL_NAMING_PLAN.md): `--name` when given, and
        // the preset `--architecture` named, unedited; an architecture file
        // given by path is not a preset.
        let naming: ModelNaming
        do {
            let presetStart = try resolved.presetName.map { try ModelNaming.PresetStart(preset: $0, edited: false) }
            naming = try ModelNaming(name: arguments.name, presetStart: .recorded(presetStart))
        } catch {
            fail("error: \(flag) \(nameFlag): \(error)", 77)
        }

        // The run seed is resolved here, on the main thread, from the saved
        // settings (the one resolver the training paths use).
        let initSeedChoice = arguments.seeds.choice(resolveRunSeed: resolveRunRandomSeed(commandLineSeed:))

        let modelID = MainActor.assumeIsolated { ModelIDMinter.mint().value }
        NewModelCLI.runAndExit(architecture: resolved.named.architecture, name: resolved.sourceName, naming: naming,
                               outPath: arguments.outPath, modelID: modelID,
                               initSeedChoice: initSeedChoice)
    }

    // MARK: - Replay-buffer analyzer pre-flight (--analyze-replay-buffer)

    /// Inspects `rawArgs` for `--analyze-replay-buffer`. If present,
    /// validates that the only other argument is one positional path
    /// (either a session directory containing `replay_buffer.bin`, or
    /// the binary file itself), runs `ReplayBufferAnalyzer`, prints
    /// JSON to stdout + a human-readable summary to stderr, and exits.
    /// Anything else is a usage error → non-zero exit.
    ///
    /// Sub-second on a fresh allocation + restore of a 1 M-position
    /// buffer; never touches the `TrainingParameters` singleton or any
    /// network/Metal state.
    private static func handleAnalyzeReplayBufferIfPresent(rawArgs: [String]) {
        let analyzeFlag = "--analyze-replay-buffer"
        guard rawArgs.contains(analyzeFlag) else { return }

        // Only allowed companion args are positional (non-`--`-prefixed).
        // Any other `--`-prefixed flag is a usage error so a typo doesn't
        // get silently accepted.
        let allowedFlags: Set<String> = [analyzeFlag]
        if let badFlag = rawArgs.first(where: {
            $0.hasPrefix("--") && !allowedFlags.contains($0)
        }) {
            FileHandle.standardError.write(Data(
                "error: \(analyzeFlag) does not accept '\(badFlag)'\n".utf8
            ))
            Darwin.exit(8)
        }
        let positional = rawArgs.filter { !allowedFlags.contains($0) }
        guard positional.count == 1 else {
            FileHandle.standardError.write(Data(
                "error: \(analyzeFlag) requires exactly one positional argument (path to session dir or replay_buffer.bin); got \(positional.count)\n".utf8
            ))
            Darwin.exit(9)
        }
        runAnalyzeReplayBufferAndExit(inputPath: positional[0])
    }

    private static func runAnalyzeReplayBufferAndExit(inputPath: String) -> Never {
        let expanded = (inputPath as NSString).expandingTildeInPath
        let inputURL = URL(fileURLWithPath: expanded)
        let fm = FileManager.default

        // Resolve `inputPath` to the actual `replay_buffer.bin` file. The
        // caller may pass either the session-dir (containing both the
        // session JSON and `replay_buffer.bin`) or the bin file itself —
        // both are accepted so the flag composes naturally with shell
        // tab-completion either way.
        var bufferURL = inputURL
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: inputURL.path, isDirectory: &isDir) else {
            FileHandle.standardError.write(Data(
                "error: '\(inputURL.path)' does not exist\n".utf8
            ))
            Darwin.exit(10)
        }
        if isDir.boolValue {
            bufferURL = SessionCheckpointLayout.replayBufferURL(in: inputURL)
            guard fm.fileExists(atPath: bufferURL.path) else {
                FileHandle.standardError.write(Data(
                    "error: '\(inputURL.path)' is a directory but does not contain replay_buffer.bin\n".utf8
                ))
                Darwin.exit(11)
            }
        }

        // Allocate a ReplayBuffer of exactly the file's capacity so the
        // restore neither truncates nor over-allocates.
        let buffer: ReplayBuffer
        do {
            let cap = try ReplayBuffer.peekCapacity(at: bufferURL)
            let fpb = try ReplayBuffer.peekFloatsPerBoard(at: bufferURL)
            // Restored and analyzed, never sampled.
            let b = ReplayBuffer(capacity: cap, floatsPerBoard: fpb, sampler: DCMRandom.seededFromSystem())
            try b.restore(from: bufferURL)
            buffer = b
        } catch {
            FileHandle.standardError.write(Data(
                "error: failed to load replay buffer at '\(bufferURL.path)': \(error)\n".utf8
            ))
            Darwin.exit(12)
        }

        let modelLabel = "<cli-analysis:\(bufferURL.lastPathComponent)>"
        let result = ReplayBufferAnalyzer.run(buffer: buffer, modelLabel: modelLabel)

        // JSON to stdout, summary to stderr — matches the
        // `--show-default-parameters` convention so the same UNIX-pipe
        // idioms work (`... > out.json` keeps the JSON, the summary
        // still scrolls past on the terminal).
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        do {
            let data = try encoder.encode(result)
            FileHandle.standardOutput.write(data)
            FileHandle.standardOutput.write(Data("\n".utf8))
        } catch {
            FileHandle.standardError.write(Data(
                "error: JSON encode failed: \(error)\n".utf8
            ))
            Darwin.exit(13)
        }

        FileHandle.standardError.write(Data(result.textSummary().utf8))
        Darwin.exit(0)
    }

    private static func runShowDefaultParametersAndExit() -> Never {
        do {
            let json = try TrainingParameters.defaultsJSON()
            FileHandle.standardOutput.write(json)
            FileHandle.standardOutput.write(Data("\n".utf8))
            for line in TrainingParameters.defaultsDescriptionLines() {
                FileHandle.standardError.write(Data("\(line)\n".utf8))
            }
            Darwin.exit(0)
        } catch {
            FileHandle.standardError.write(Data("error: \(error)\n".utf8))
            Darwin.exit(1)
        }
    }

    private static func runCreateParametersFileAndExit(path: String, force: Bool) -> Never {
        do {
            let written = try ParametersFileWriter.writeDefaults(path: path, force: force)
            FileHandle.standardOutput.write(Data("wrote: \(written.json.path)\n".utf8))
            FileHandle.standardOutput.write(Data("wrote: \(written.markdown.path)\n".utf8))
            Darwin.exit(0)
        } catch let error as ParametersFileWriterError {
            FileHandle.standardError.write(Data("error: \(error.localizedDescription)\n".utf8))
            Darwin.exit(7)
        } catch {
            FileHandle.standardError.write(Data("error: \(error)\n".utf8))
            Darwin.exit(1)
        }
    }
}
