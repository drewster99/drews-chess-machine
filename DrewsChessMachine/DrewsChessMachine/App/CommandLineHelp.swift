//
//  CommandLineHelp.swift
//
//  The top-level `--help` / `-h` request and the usage text it prints. The
//  same text is the banner the launch path's argument parser writes to stderr
//  after a usage error, so the help a user asks for and the help a mistake
//  shows can never drift apart.
//

import Foundation

enum CommandLineHelp {

    static let longFlag = "--help"
    static let shortFlag = "-h"

    /// Every spelling that asks for help. Matched as whole arguments only, so a
    /// stray `--helpme` or `-help` stays an unrecognized argument.
    static let flags: Set<String> = [longFlag, shortFlag]

    /// Which help a launch asked for.
    enum Request: Equatable {
        /// The full launch usage (`usageText`).
        case topLevelUsage
        /// `--derive-model`'s own help, generated from the operation catalog
        /// (`DeriveModelCLI.helpText`).
        case deriveModelUsage
    }

    /// The help `rawArgs` (the launch arguments without the executable path)
    /// ask for, or nil when they hold no help flag.
    ///
    /// Help wins over every other argument: a help flag beside a mode flag, or
    /// beside arguments that would otherwise be a usage error, still prints help
    /// and does nothing else, because someone who typed it wants to read what
    /// the command does, not have it run. The one mode with help of its own is
    /// `--derive-model`, whose operation flags come from a catalog the top-level
    /// usage only summarizes.
    static func request(in rawArgs: [String]) -> Request? {
        guard rawArgs.contains(where: { flags.contains($0) }) else { return nil }
        return rawArgs.contains(DeriveModelCLI.flag) ? .deriveModelUsage : .topLevelUsage
    }

    /// When `rawArgs` ask for help, writes it to stdout and exits 0 (never
    /// returns); otherwise returns without doing anything. Called before every
    /// other launch step, so a help request builds nothing, opens no window and
    /// writes no log.
    static func handleIfRequested(rawArgs: [String]) {
        guard let request = request(in: rawArgs) else { return }
        let text: String
        switch request {
        case .topLevelUsage:
            text = usageText
        case .deriveModelUsage:
            text = DeriveModelCLI.helpText
        }
        FileHandle.standardOutput.write(Data("\(text)\n".utf8))
        Darwin.exit(0)
    }

    /// The full launch usage: every mode and option. Printed to stdout for
    /// `--help` / `-h`, and to stderr after the launch parser's usage errors.
    static let usageText: String = """
    Usage: DrewsChessMachine [mode] [options]          (flags may be given in any order)

    Launch modes (pick at most one; default = open the normal training console GUI):
      --train                         Headless: auto-build a fresh network, start Play-and-Train,
                                      switch to the Candidate Test view.
      --playchess                     Open the GUI and immediately start a human-vs-network game.
                                      Opponent weights resolved like --uci (see --model below).
      --lichess-bot                   Open the GUI without the resume-from-autosave sheet, open the
                                      Lichess Bot window and go online (unattended restarts).

    Training options (with --train):
      --parameters <file>             JSON file of hyperparameter overrides (partial files allowed;
                                      only keys matching a known field are applied).
      --output <file>                 Write the JSON snapshot to <file> on training_time_limit expiry.
                                      Without this flag, the snapshot goes to stdout. Checked at launch:
                                      its folder must exist and be writable, and an existing <file>
                                      is refused (also for --replay-corpus and --train-vs-uci).
      --overwrite-output              Replace an existing --output file (only that file: if it is
                                      replaced or another appears during the run, it is left alone
                                      and the results go to <name>-2.<ext>, …, with an alarm).
      --training-time-limit <seconds> Seconds of Play-and-Train before the JSON snapshot is written
                                      and the process exits. Overrides any value in --parameters.
                                      Only honored under --train.
      --training-step-limit <steps>   Stop after the trainer completes this many SGD steps (snapshot
                                      + exit, same as the time limit; first budget to fire wins).
                                      Overrides any training_step_limit in --parameters.
      --start-model <path>            Load this saved model (.safetensors / .dcmmodel) as the starting
                                      champion instead of a fresh random init; the trainer forks from
                                      it. For controlled A/B runs from one identical starting net.
      --seed <n>                      Master seed (a whole number, 0 to 2^64-1, in digits only -- no sign)
                                      for every run this process starts; overrides random_seed_mode and
                                      random_seed. Also accepted by --replay-corpus and --train-vs-uci,
                                      and by --new-model and --derive-model --graft-to, whose fresh model's
                                      init seed derives from it. Every run logs its seed on its [RUN] line,
                                      so an unseeded run can be repeated by passing it here.

    Opponent selection (with --playchess):
      --model <path>                  .safetensors or .dcmmodel weights to play against. Without it,
                                      the most recently saved session's trainer is used.

    Headless engine / tools (each runs without opening a window, then exits):
      --help, -h                      Print this usage to stdout and exit (with --derive-model: its own help).
      --version                       Print this build's number, commit, configuration and build time to
                                      stdout and exit (alone; the run_*.sh launchers print it before launching).
      --uci [--model <path>]          Run as a UCI engine on stdin/stdout (cutechess, etc.). --model
                                      selects weights (default: latest saved session's trainer).
      --sweep [--sweep-sizes <csv>] [--sweep-seconds <n>]
                                      Batch-size throughput sweep; print the table and exit.
      --train-variant-benchmark [--architecture <preset|file> | --start-model <file>] [--batch <n>]
                         [--seconds-per-variant <s>] [--warmup <n>] [--json-out <new file>]
                         [--engram-table-update dense|touched_rows] [--engram-table-momentum on|off]
                                      Step time and device memory of each compiled training-step variant
                                      (plain, diagnostics, kl-stash, diagnostics+kl-stash), one after another
                                      on a throwaway trainer with random data (default: current preset, batch
                                      4096, 5 untimed warm-up steps, 120 s timed per variant). Prints steps/s,
                                      median/p10/p90 total and GPU ms, readback and KL-probe ms, and the
                                      allocation before compile, after compile and after the first step;
                                      one [BENCH] log line per variant. --json-out must not exist.
                                      --engram-table-update / --engram-table-momentum build the trainer for
                                      that Engram table update and table momentum (defaults: dense, on;
                                      touched_rows requires momentum off).
      --analyze-replay-buffer <path>  Analyze a replay_buffer.bin (or a .dcmsession dir); print JSON,
                                      human summary to stderr, and exit.
      --probe-model <path> [--probe-set 200|wide|both | --probe-set-file <set.json>] [--probe-out <file>]
                         [--probe-positions-out <file>] [--probe-records-out <folder>] [--probe-out-overwrite]
                                      Run the Lichess probe batteries against saved checkpoints
                                      (a weight file, one .dcmsession, a directory of sessions, or a
                                      frozen checkpoint list .json from --freeze-checkpoint-list);
                                      one JSON line per checkpoint x set, then exit.
                                      --probe-set-file probes a puzzle set file (the bundled sets' JSON
                                      format, from scripts/curate_lichess_probes.py) instead of the
                                      bundled sets; its lines' set is the file's metadata id. Every
                                      summary carries setID, setTitle and fingerprint_sha256.
                                      --probe-positions-out also writes one JSON line per position
                                      (rank, probability and NLL of the bookmove, top 1-5, entropy, ...).
                                      --probe-records-out writes one per-puzzle record per checkpoint x set
                                      (<model_id>-step<trainer step>.<set>.bin: solved, rank, NLL, value,
                                      logit margin, top 5 moves) and its .json companion (model file
                                      SHA-256, set, build, totals); a complete record of the same file,
                                      set and build is kept and that checkpoint is not probed again.
                                      Output files must not already exist unless --probe-out-overwrite is
                                      given (replaces a regular file only, never a folder or link), and may
                                      never be a probed checkpoint or each other. Exits non-zero if an
                                      output cannot be written, or after the sweep if any checkpoint failed.
      --eval-corpus <corpus id or folder> --eval-model <file|folder> [--eval-model <file|folder> ...]
                         [--eval-games <n>] [--eval-from-end] [--eval-out <file>] [--eval-out-overwrite]
                                      Policy and value loss of saved models on a corpus's recorded games
                                      (read only): the first <n> games in corpus order (default 50000), or
                                      the last <n> with --eval-from-end. One JSON line per model: policy_nll,
                                      top1, top5 (legal-masked softmax), value_ce, value_acc, mean W/D/L,
                                      the same per ply bucket, and skipped games by reason. --eval-out must
                                      not exist unless --eval-out-overwrite is given, and is never a model.
                                      Exits non-zero after the sweep if any model failed.
                         [--eval-affine <unit> <g> <b> ... --eval-affine-means <affine run folder>]
                                      Also score each model with one unit made g·x + b·μ (μ its reference
                                      mean from the --ablation-affine run's means of this exact model
                                      file) through the same affine network; one more line per arm, with
                                      an "affine" object. Every arm scores the plain line's batches.
                         [--eval-reliability]
                                      One position per game (ply uniform over its moves, seeded): every
                                      metric over those positions, plus a "reliability" object: bins per
                                      W/D/L class with expected calibration error, Brier and log scores.
      --engram-frequency <corpus id or folder> --engram-parameters <file> --engram-model <file>
                         --engram-seed <n> --engram-positions <n>[,<n>...] --engram-out <new folder>
                         --engram-sets all|<set>[,<set>...]
                                      Exact occurrence counts of Engram feature keys (sets: patch3x3,
                                      patch3x3_rank, patch3x3_file, patch3x3_square, pawn_window5x5,
                                      pawn_files, rays, king_zone, material, knight_squares) over the
                                      positions corpus-replay training
                                      samples from game 0 with these parameters (file values over the
                                      declared defaults) and seed; the model file fixes the input encoding.
                                      At each checkpoint (positions, ascending) writes per-set count
                                      histogram, coverage, mass, top-1000, non-trivial, outcome and (3x3
                                      sets) lift CSVs, summaries and growth; further passes over the same
                                      batches write, at the last, the move signal, in-sample choice bits
                                      and overlap, then held-out choice bits (fit on even-indexed,
                                      scored on odd-indexed positions) and the matched overlap with the
                                      3x3 patch; with patch3x3_square counted, also its table-width
                                      (low-rank) and hashed-row capacity checks (capacity-*.csv);
                                      manifest.json records the
                                      seed, corpus shards (SHA-256), parameters, model SHA-256 and every
                                      100th batch hash. The output folder must not exist.
      --graph-audit <config.json> --graph-audit-out <new file>
                                      fp64 audit of the network's own MPSGraph: every forward op (inference or
                                      training mode, at the config's batch sizes) recomputed in float64 from
                                      the operands MPSGraph held, and every tensor's gradient from its
                                      consumers'. One JSON line per check; the output file must not exist.
                                      Config: {"cases": [{"label", "model" | "architecture",
                                      "compute_data_type", "policy_tail_precision", "mode", "batch", "seed"}]}
                                      (documentation/plans-active/FP64_GRAPH_AUDIT_PLAN.md).
      --graph-audit-selftest          Check the audit's float64 backward references against finite
                                      differences; prints one line per check, exit 0 when all pass.
      --sharpness --sharpness-model <file> [--sharpness-model <file> ...] --sharpness-corpus <corpus id or folder>
                         [--sharpness-corpus-start-game <n>] [--sharpness-buffer-positions <n>] [--sharpness-batches <k>]
                         [--sharpness-batch-size <n>]
                         [--sharpness-iterations <n>] [--sharpness-tolerance <x>] [--sharpness-epsilon <x>]
                         [--sharpness-seed <n>] [--sharpness-compute fp32|bf16] [--sharpness-groups]
                         [--sharpness-max-footprint-gb <x>] [--sharpness-residual-tolerance <x>]
                         [--sharpness-top-algebraic] [--sharpness-exclude-engram-tables]
                         [--sharpness-out <file>] [--sharpness-out-overwrite]
                                      Top Hessian eigenvalue (lambda_max) of the training loss at trainer-state
                                      checkpoints (read only): gradients from a trainer built in this process
                                      with the file's recorded parameters (clipping off), on <k> fixed batches
                                      (default 4; --sharpness-batch-size overrides the recorded batch size) from a buffer of <n> positions (default 40000) filled from
                                      game <n> on (default 0); power iteration (default 30 iterations, tolerance
                                      1e-3) on central-difference Hessian-vector products, epsilon relative to
                                      ||w|| (default 1e-3), fp32 compute by default. One JSON line per checkpoint
                                      (and per parameter group with --sharpness-groups): lambda_max, the
                                      schedule's LR and momentum at the checkpoint's step and the stability
                                      threshold 2(1+momentum)/LR, gradient norms, determinism, epsilon and
                                      symmetry checks. Converged needs lambda settled AND the eigen-residual
                                      within --sharpness-residual-tolerance (default 0.1); iteration_outcome
                                      says why not (oscillating / creeping / ...), ritz_pair holds the last
                                      two iterates' Rayleigh-Ritz values. --sharpness-top-algebraic adds a
                                      shifted iteration for the top algebraic eigenvalue (top_algebraic).
                                      --sharpness-exclude-engram-tables leaves Engram tables out of every
                                      scope and of epsilon's ||w||. --sharpness-out must not exist unless
                                      --sharpness-out-overwrite is given. Stops (exit 117) when the process
                                      footprint exceeds --sharpness-max-footprint-gb (default 6). Exits non-zero
                                      if any model failed.
      --analyze-numerics <path> [--numerics-corpus <shard>] [--numerics-out <dir>] [--numerics-static-only]
                                      Numerics audit of a weight file or every weight file under a folder:
                                      fp32/bf16/fp16 fitness of weights and activations, head offsets,
                                      ties and cross-entropy; bf16 and fp16 are each built under both
                                      policy tail precisions (fp32_from_pre_bn, mixed_final_projection). JSON per checkpoint (default: the analyses
                                      folder), one summary line each to stdout, then exit.
      --analyze-network <path> [--numerics-corpus <shard>] [--numerics-out <dir>] [--numerics-static-only]
                                      The whole-network weight analyzer and the value-head analyzer (the
                                      Debug menu's Analyze Network Weights / Value Head Weights, on a file:
                                      per-tensor stats and drift from the model's own init, per-channel conv
                                      norms, BN dead channels, SE gates, the value head's fc2), then the
                                      numerics audit above, on one load of each file. A JSON file per
                                      analysis, one line each to stdout, text summaries to stderr.
      --replay-health-log <log> [<log> ...] [--learning-grace-steps <n>] [--lr-warmup-steps <n>]
                         [--segment-step-as-trainer-step]
                                      Run the training-health rules over saved session logs (read only; no
                                      GUI, no GPU) and print the [HEALTH] / [ALARM] health lines they would
                                      have written, then a per-rule summary. Logs given together are one
                                      continuing evaluator. Declared-default settings, every action log.
                                      --segment-step-as-trainer-step: for logs whose step rows carry no
                                      trainerStep=. Exit 0, or 2 on an unreadable or malformed log.
      --derive-model --from <model.safetensors> <operation> <value> [--group <index>]... [--name <name>] --out <new.safetensors>
                                      Write a new model copied bit-exact from --from except the tensors the
                                      operation re-initializes, with a fresh ModelID, parent_model_id and a
                                      derivation_history record; shape-changing requests are refused.
                                      Operations: --set-se-beta-init glorot|zero (scale_and_bias groups),
                                      --set-rezero-alpha-init <float >= 0> (ReZero groups; also sets every
                                      ReZero alpha tensor of those groups to the value),
                                      --set-rezero-alpha-cap <float > 0> (ReZero groups; no tensors);
                                      --group <0-based index>, repeatable, narrows them. Full list, with
                                      what each rewrites: --derive-model --help. A trainer-state file is
                                      accepted only by --set-compute-dtype / --set-policy-tail-precision;
                                      its trainer state and lineage record are carried for --resume-exact.
                                      Graft (changes the layout): --graft-to <preset | arch.json>
                                      [--graft-map <old=new,...>] [--seed <n> | --init-seed <n>]; the init
                                      seed derives from the run seed as for --new-model.
      --new-model --architecture <preset | preset.json | arch.json> [--out-model <path>] [--name <name>]
                  [--seed <n> | --init-seed <n>]
                                      Mint an untrained model and write it as a new .safetensors (never
                                      overwrites); prints its path. The init seed derives from the run seed
                                      as a fresh --replay-corpus run's model's does (childSeed(seed, "init")):
                                      --seed, else random_seed_mode / random_seed (mode 0 draws one).
                                      --init-seed names the init seed directly; not with --seed (exit 79).
                                      The seeds are logged ([NEW-MODEL], [RUN]) and recorded in the file's
                                      lineage. An Engram branch the architecture file leaves without a hash
                                      seed gets one derived from the init seed; a stated seed is kept.
      --analyze-engram <file> [<file> ...] [--positions <n>] [--corpus <id or folder>] [--json-out <new file>]
                                      Engram snapshot analyzer (read only): per branch and head, row-norm
                                      distribution and drift from the initial rows rebuilt from the file's
                                      init seed ("unrecorded" when it has none), the collision picture of a
                                      position sample (bundled test-set positions, or one seeded position
                                      per game from --corpus; --positions caps it, default 20000), value /
                                      key projection singular values and effective rank, gate alpha by
                                      centre-square content and material phase, and the test sets with the
                                      branch's memory off. Several files: a trend table. Refuses non-Engram
                                      files (exit 141).
      --ablation-map <file> --ablation-out <new folder> --ablation-units <u,…> [--ablation-list-units]
          [--ablation-method zero|mean|both] [--ablation-set large|wide|200 | --probe-set-file <set.json>]
          [--ablation-reference-corpus <id or folder>] [--ablation-reference-positions <n>] [--resume]
          [--ablation-allow-intact-difference] [--ablation-record-top-moves] [--ablation-stats]
          [--ablation-chunk-positions <n>] [--ablation-cut-cost-map <channel map> --ablation-cut-cost-method zero|mean]
      --ablation-map <file> --ablation-out <run folder> --resume --ablation-summaries-only
                                      Network ablation map: remove a unit (an input plane, a channel, a
                                      hidden unit, a whole block branch, SE module, feature skip or Engram
                                      branch, an Engram head or feature set) inside the graph, zero or
                                      reference-mean filled, and run the puzzle set; per-puzzle records,
                                      units.jsonl summaries (solves lost/gained, NLL, pElo), resumable.
                                      --ablation-list-units lists the units. Only the selected units'
                                      sites are built, each with its own intact pass; a site whose intact
                                      pass differs from production on >1 in 1000 puzzles is skipped (exit
                                      156 after the rest) unless --ablation-allow-intact-difference.
                                      --resume refuses another model file, set, build, methods or
                                      reference sample, a narrower selection (a wider one is recorded as
                                      the union) and an intact pass that differs from the stored one.
                                      --resume --ablation-summaries-only rebuilds the summaries of the
                                      run's recorded selection and methods from its records (any build;
                                      takes no --ablation-units or --ablation-method). Exit 150 usage,
                                      151 model, 152 output folder, 153 set, 154 reference, 155 pass, 156
                                      intact pass disagrees with production inference or the stored one.
                                      A new run also writes puzzles.json (the ordered puzzle index) and
                                      records the set's source (set.bundled / set.path) in the manifest;
                                      --ablation-list-units also prints, per block, the input paths a
                                      patch of that block's stream would not reach (feature skip, later
                                      Engram branches). Pass records are schema 2: each row carries the
                                      logit margin of the right move(s) over the strongest other legal
                                      move and the margin against the site intact pass's rival;
                                      --ablation-record-top-moves adds each puzzle's top 5 moves (31 B a
                                      row; a resume must give it exactly when the run did).
                                      --ablation-stats (needs --ablation-reference-corpus, zero-only runs
                                      too) writes stats/<site>.json: each mapped site's statistics per
                                      unit over the reference sample through a readback network per site,
                                      each checked against production.
                                      Spatial units (R6): <site>.rank1-8 (mover-relative: rank 1 is the
                                      side to move's back rank), <site>.filea-h, <site>.sqa1-h8 (named as
                                      White sees the mover's board), all channels at once, and on channel
                                      sites <site>.ch<c>.rank<m> / .file<f>; selected by 'spatial' (every
                                      rank, file and square unit), exact names or patterns with * inside a
                                      component (block2.state.sq*, block2.state.ch*.rank*);
                                      <site>.channelcuts names every channel's ranks and files of a site,
                                      <site>.channelcuts<k> those of its k costliest channels (most solves
                                      lost net, ties by lower index) in a finished channel map of the same
                                      model and set (--ablation-cut-cost-map, costed by
                                      --ablation-cut-cost-method; the choice is recorded in the manifest's
                                      channel_cut_selections). At the input
                                      site only per-square planes are cut. A run holds spatial or channel
                                      units, never both (its networks are spatial selects). Summaries
                                      split every pass by side to move. --ablation-chunk-positions
                                      (1-8192, default 8192; production checked at the same chunk; a
                                      resume must use the run's) is for the pilot ladder.
      --ablation-spatial-diagnostic <spatial map run folder> [--ablation-sites <s1,…>] [--json-out <new file>]
                                      Why a site's file cuts cost more than its rank cuts: per rank and
                                      file cut, the net solve change against the sum of its eight square
                                      units, the mover's / opponent's pieces on the cut, the loss rate when
                                      the right move touches the cut or avoids it, by pieces on the cut,
                                      and by side to move; files and ranks pooled. Sites holding all 80
                                      every-channel cuts (or the named ones), every method. CPU only;
                                      holds the run's .lock. Exit 215 usage, 216 folder, 217 model or set,
                                      218 record or site, 219 output.
      --ablation-index <run folder> [--ablation-set large|wide|200 | --probe-set-file <set.json>]
                                      Index an ablation run: puzzles.json and index/solved.bits (every
                                      record's solved column as a packed bitset, keyed by the record's
                                      checksum; a rerun re-reads only changed records). CPU and disk only.
                                      The set defaults to the one the manifest records (runs before it
                                      was recorded need the flag) and must match the run's fingerprint.
                                      Holds the run's .lock. Exit 150 usage, 152 folder, 153 set.
      --ablation-similarity <run folder> [--ablation-method zero|mean|both] [--ablation-puzzle-subset all|selection]
                                      Similarity of an ablation map's units: per-puzzle Δ NLL (value sites:
                                      Δv), Spearman correlation raw and residualized on the first principal
                                      component, a 10,000-random-pair baseline, each site's average-linkage
                                      channel order. Writes similarity/<method>[.selection].bin in the run
                                      folder (selection: A10's selection half). CPU only. Exit 210-214.
      --ablation-choose-pairs <map run folder> --ablation-pairs-out <new pairs.json>
          [--ablation-method zero|mean|both] [--ablation-pairs-seed <n>]
          [--ablation-cost-tolerance <fraction>] [--ablation-cost-matched-nulls <k>]
                                      Choose A10's pairs from the selection-half similarity: correlated,
                                      anticorrelated and unrelated pairs of the costliest units, random null
                                      pairs from the same sites and method, k cost-matched nulls per chosen
                                      pair (default 3; units within the tolerance, default 0.25, of the
                                      chosen units' single-unit cost), cumulative top-8 curves and
                                      random-8 curves from the same sites. CPU only. Exit 220-221.
      --ablation-pairs <pairs.json> --ablation-out <folder> [--ablation-set large|wide|200 | --probe-set-file
          <set.json>] [--ablation-reference-corpus <id>] [--ablation-reference-positions <n>]
          [--ablation-chunk-positions <n>] [--resume]
                                      Run the pairs and curves: one network per site set with its own
                                      intact pass, arms A, B and A+B (curves: k = 1..8), records under
                                      pairs/<site set>/. Writes interactions.jsonl (evaluation half: Δ NLL
                                      and Δ frozen-margin interactions, independence per category, chosen
                                      pairs against both null kinds), curves.jsonl and summary.json. Exit
                                      220-226.
      --ablation-affine <model file> --ablation-affine-settings <settings.json> --ablation-out <folder>
          --ablation-reference-corpus <id> [--ablation-reference-positions <n>]
          [--ablation-set large|wide|200 | --probe-set-file <set.json>] [--ablation-chunk-positions <n>] [--resume]
                                      Dose-response: each listed unit made g·x + b·μ for each listed
                                      setting ({"units": [...], "settings": [{"g": .., "b": ..}]}; b is the
                                      multiple of the unit's reference mean μ), on one affine network per
                                      site with its own intact pass; records under affine/<site>/ and
                                      summary.jsonl. Exit 230-235. --ablation-chunk-positions (both runs;
                                      1-8192, default 8192) sets positions per GPU submission (pilot ladder).
      --freeze-checkpoint-list <probes.jsonl> --checkpoint-list-out <new file>
                                      Freeze a lineage's checkpoint list: every model file a probe log names,
                                      described from its header (model ID, trainer step) with its SHA-256,
                                      sorted by trainer step (two files at one step are refused).
      --checkpoint-history --checkpoint-list <checkpoints.json> --probe-records <folder>
          --probe-set-file <set.json> --parameters <parameters.json> --history-out <new folder>
          [--history-logs <log1,log2,...>]
                                      Puzzle learning and forgetting over the listed checkpoints' probe
                                      records: classes (durable, flapping, late, forgotten, never), flip
                                      rates per 10,000 steps, flips on the LR cycle, a rank raster for the
                                      Ablation Browser's Checkpoints tab, the failure atlas (k-medoids on
                                      board labels and the move played instead, rating-matched controls,
                                      split-half ARI) and, with logs, step-line / [DYNAMICS] /
                                      [LAYER-HEALTH] values folded on the LR cycle. CPU only. Exit 170
                                      usage, 171 list or records, 172 output, 173 set, 174 parameters/logs.
      --stockfish-loss --checkpoint-list <checkpoints.json> --loss-steps <s1,...> --stockfish <engine>
          --stockfish-cache <folder> --loss-out <new folder> [--stockfish-depth 14] [--stockfish-engines 4]
          (--probe-records <folder> --probe-set-file <set.json> | --loss-corpus <id> [--loss-positions 2000])
                                      Stockfish centipawn loss of the network's move against the right move
                                      (puzzles, from the probe records' top 1) or against the game's move
                                      and Stockfish's best (held-out corpus positions, a forward pass per
                                      checkpoint), by phase, theme and rating. Threads 1, Hash 64, MultiPV
                                      1, at most 4 engines; evaluations cached by FEN, move, depth, binary
                                      SHA-256, id name and options. Exit 180-184.
      --average-checkpoints --checkpoint-list <checkpoints.json> --average-steps <s1,...>
          (--calibration-corpus <id> [--calibration-positions 16384] | --average-checkpoints-bn average)
          [--average-checkpoints-bn recalibrate|average] --average-out <new file>
                                      Average the listed checkpoints' weights (Float64 sums), recalibrate
                                      every batch norm's running statistics on the corpus sample (true
                                      mean and variance, layer by layer), and write a model file with its
                                      own lineage and test-set results. --average-checkpoints-bn average
                                      skips calibration: running means and variances are the arithmetic
                                      mean of the sources' (calibration flags refused); the derivation
                                      records batch_norm_statistics. Exit 190-194.
      --engram-geometry --geometry-spec <spec.json> --probe-set-file <set.json> --geometry-out <new file>
                                      Where Engram memory makes genuine new solves (memory on solves, off
                                      and R-mxrv do not) vs restored ones, by board geometry: Mantel-
                                      Haenszel odds ratios over the paired records' steps, BY q. Exit 200-203.
      --ablation-analysis <run folder> --ablation-product replay|means|stats|puzzle-stats|propagation --ablation-sites <s1,…>
          [--ablation-set large|wide|200 | --probe-set-file <set.json>] [--ablation-allow-readback-difference <s1,…>]
          [--propagation-puzzles 1024] [--ablation-chunk-positions <n>]
                                      Add a product to an existing run in analysis/<product>/ (any build;
                                      never resumes the map). replay: each site's intact pass and three
                                      stored zero passes re-run on this build and compared with the
                                      stored rows (>1 in 1000 puzzles changing solved refuses the site,
                                      exit 157). means: after the replay check, each site's reference
                                      means regenerated from the run's recorded recipe, written as site
                                      means and compared with the legacy arrays. stats: after the replay
                                      check, each site's statistics per unit (mean, std, mean |x|,
                                      fraction > 0, max, min, per square; weight norms, BN γ / β) over
                                      the regenerated reference sample through a readback network per site,
                                      each checked against production (exit 158 when one disagrees), written
                                      to analysis/stats/<site>.sha256-<its own SHA-256>.json; a site named in
                                      --ablation-allow-readback-difference is kept although its network
                                      differs (recorded as allowed). puzzle-stats: the same statistics over
                                      the run's own puzzle set (each puzzle encoded as the map encodes it),
                                      in analysis/puzzle-stats/. propagation (R8): after the replay
                                      check, for every recorded pass of each site, the mean |Δ| and mean
                                      Δ² of every downstream site's units against the same network's
                                      intact activations, on a category-stratified sample of the run's
                                      puzzles (one network per site, checked against production; mean
                                      passes read the run's readable means; units scaled by the stats
                                      product's σ, which every downstream site needs), written to
                                      analysis/propagation/<site>.b<build>.<digest>.prop; a site named in
                                      --ablation-allow-readback-difference may differ from production on up
                                      to 1.31 % of the sample (recorded). Exit 150 usage,
                                      151 model, 152 folder, 153 set, 154 reference, 155 pass, 157 refused,
                                      158 a stats or propagation network disagrees with production.
      --activation-sample <corpus id or folder> --activation-count <n> --activation-seed <n>
          --activation-out <new file>
                                      Draw the fixed statistics sample: one position per game in an order
                                      shuffled under the seed, deduplicated by position, stored as game
                                      ID, FEN, start and moves (each model encodes it itself), folds train
                                      60 / validation 20 / test 20 by a hash of the game ID.
      --activation-stats <model> --activation-sample-file <file> --activation-out <new folder>
          [--ablation-set large|wide|200 | --probe-set-file <set.json>] [--activation-chunk-positions <n>]
                                      Streamed activation statistics over the sample through a readback
                                      network per site (no mask), each of which must first agree with
                                      production on the puzzle set (default large) under the intact rule.
                                      Per fold: each site's moments per unit and square, a Gram matrix
                                      over (position, square) rows and one over position rows (site
                                      features, squared norms, board labels: ridge and CKA terms); each
                                      unit's top 32 activations. manifest.json + stats.bin (Float64) +
                                      heaps.json. Chunk 1-8192, default 512.
                                      --activation-allow-readback-difference <s1,…> (all three commands)
                                      keeps the named sites although their network differs from production
                                      (recorded as allowed), on at most 1.31 % of the puzzles.
      --activation-stats <model> --activation-sample-file <file> --quiet-matches <site>
          --activation-stats-folder <statistics folder> [--ablation-run <map folder>]
                                      Quiet matches: for each channel's top boards, the nearest board below
                                      the channel's exact median at that square (3×3 neighbourhood match,
                                      another game). Written beside the statistics, or into the map's
                                      analysis/stats/ (same model; the site's replay accepted on this
                                      build).
      --activation-stats <model> --activation-sample-file <file> --activation-raw-dump <count>
          --activation-out <new folder>
                                      Raw dump: the residual-stream sites (stem, every block state, tower)
                                      of the sample's first <count> positions (1-10000), each read by its
                                      own readback network checked against production, stored in the
                                      site's own dtype (<site>.bin, row × channel × square) with a
                                      manifest.json (model and sample SHA-256, dtypes, shapes, checks).
      --activation-pair-stats <model A> --activation-pair-with <model B> --activation-sample-file <file>
          --activation-sites <a1,…>:<b1,…> --activation-out <new folder>
                                      Paired pass: both models' listed sites over the same sample chunks,
                                      each in its own encoding, into Gram matrices across the two models
                                      (cross-model CKA and channel matching). Exit 240 usage, 241 input,
                                      242 output, 243 set, 244 pass, 245 readback disagrees, 246 replay
                                      missing.
      --activation-check-agreements <statistics folder> --activation-check-out <new file>
          [--ablation-set large|wide|200 | --probe-set-file <set.json>] [--activation-check-branch-copy]
                                      Re-measure a statistics folder's readback agreements against
                                      production at the folder's own chunk (no statistic recomputed) and
                                      write a report beside the stored ones. --activation-check-branch-copy
                                      also measures every block<i>.branch with the other reading (the
                                      tensor itself vs a materialized copy that leaves production's fusion
                                      alone) and compares the two readings' values. Exit 195 usage, 196
                                      folder/model/set, 197 output, 198 pass.
      --concept-probes <model> --activation-sample-file <file> --activation-stats-folder <F3 folder>
          --concept-seed <n> --concept-out <new folder>
                                      A3 concept probes: per site, ridge probes of the board labels (square
                                      labels from the vector at the square, position labels from board
                                      means), fitted on the statistics' train fold, λ on validation, scored
                                      on test (R², MAE; AUROC, average precision, prevalence for binary
                                      labels), beside a control task (labels permuted within fold, square
                                      and piece state) and its selectivity. Each fold's Gram matrix must
                                      replay the statistics'. Exit 145 usage, 146 input, 147 output, 148
                                      pass, 149 replay check failed.
      --logit-lens <model> --lens-out <new folder> [--activation-stats-folder <F3 or paired folder>]
          [--ablation-set large|wide|200 | --probe-set-file <set.json>] [--lens-chunk-positions <n>]
                                      A4 logit lens on puzzles: per block, a network whose heads read that
                                      block's state (raw lens; the tuned lens maps it to the last block's
                                      state by a ridge fit on the statistics), scored like production:
                                      per-puzzle ranks by depth, per theme the first block whose median
                                      rank is 1. Exit 165 usage, 166 input, 167 output, 168 pass, 169 the
                                      last block's raw lens differs from production.
      --activation-patching <model> --patching-out <new folder> [--ablation-set large|wide|200 |
          --probe-set-file <set.json>] [--patching-puzzles 4096] [--patching-max-pairs 2048]
          [--ablation-chunk-positions <n>] [--patching-pilot]
                                      A9 minimal edits and activation patching: pairs of a solved puzzle
                                      and a legal one-piece removal that flips the decision; per block,
                                      the edited position run with the original's activations injected
                                      on the whole board, each square and the removed square's receptive
                                      field (and an unrelated donor on the same squares), scored as the
                                      fraction of the logit margin restored; self-patch and full-patch
                                      controls. --patching-pilot: block 2's injection network on the whole
                                      set at the chunk given (intact and self-patch checks). Exit 120
                                      usage, 121 input, 122 output, 123 pass, 124 control failed.
      --saliency <model> --saliency-out <new folder> [--ablation-set large|wide|200 |
          --probe-set-file <set.json>] [--saliency-puzzles 1000] [--saliency-select missed|solved]
          [--ablation-chunk-positions <n>] [--saliency-pilot]
                                      A6 board saliency on missed (default) or solved puzzles with a
                                      rival: per square, the frozen
                                      solution-rival margin lost by a legal piece removal, by zeroing the
                                      square's per-square planes, and gradient × input through an fp32
                                      input-gradient network (whole-board planes apart); the same maps
                                      from random weights (sanity check), a finite-difference check on
                                      the halfmove-clock plane, per theme maps aligned on the solution's
                                      from-square. --saliency-pilot: the gradient network over the whole
                                      set at the chunk given. Exit 160 usage, 161 input, 162 output, 163
                                      pass, 164 a check failed.
      --play-match <model A> --match-against <model B> --match-openings-corpus <id or folder>
          --match-out <new file.json> [--match-games 1000] [--match-opening-plies 8]
          [--match-concurrency 200]
                                      A plays B in this process, both networks batched: every opening
                                      twice with the colors swapped, first-choice moves. The openings
                                      are the first plies of the corpus's first games that reach different
                                      positions, so equal arguments give equal openings. Reports A's score
                                      and Elo with a 95% range taken over the opening pairs, results by
                                      color, and every game's moves. Exit 236 usage, 237 input, 238
                                      output, 239 match failed or voided by a GPU fault.
      --head-agreement <model> --head-agreement-out <new folder> [--ablation-set large|wide|200 |
          --probe-set-file <set.json>] [--ablation-chunk-positions <n>]
                                      A7 policy and value heads: policy calibration (top-1 probability
                                      against agreement with the accepted moves) over every puzzle; for
                                      each miss, the children after the right and the played move valued
                                      for the mover (terminal children by the rule, counted apart), by
                                      move type, category and theme. Exit 100 usage, 101 input, 102
                                      output, 103 pass.
      --representation-similarity <statistics folder> --similarity-out <new file>
                                      A8 from F3 statistics (CPU only): debiased linear CKA between every
                                      two sites (one model) or every A and B site (a paired pass), and for
                                      a paired pass each shared site's diagonal correlation and channel
                                      matching (Hungarian on train-fold r, accepted at test-fold r ≥ 0.5).
                                      Exit 250 usage, 251 input, 252 output.
      --negadv-audit <trainer-state model> --negadv-corpus <id or folder> --negadv-seed <n>
          --negadv-out <new folder> [--negadv-batches 4] [--negadv-buffer-positions 400000]
          [--negadv-corpus-start-game 0] [--negadv-later <model,…>]
          [--stockfish <engine> --stockfish-cache <folder> [--stockfish-depth 14] [--stockfish-engines 4]]
                                      B6 negative-advantage audit on an offline trainer snapshot: batches
                                      drawn with the run's sampler settings, the trainer's own advantage,
                                      the unlikelihood branch's gradient share at the logits, pushed-down
                                      moves by type and phase, whether later checkpoints play them and
                                      whether they are sound (Stockfish loss ≤ 50 cp). The snapshot file
                                      and the trainer's state must be unchanged after. Exit 104 usage, 105
                                      input, 106 output, 107 pass, 108 snapshot changed, 109 engine.
      --describe-model <file> [<file> ...]
                                      Print each model file as this build reads it, one JSON line per
                                      file (header only): the resolved architecture (format-version rules
                                      and legacy resolutions applied), expanded blocks, weight plan,
                                      parameter count, lineage record, step reading, test-set results; or
                                      the reason a load would refuse it. Exit 1 when any is refused.
      --model-structure <model file | preset | architecture JSON>
                                      Print the network's structure as text: the source's facts (a model
                                      file's ID, format, step, lineage and test-set summary, read like
                                      --describe-model), then every section the architecture diagram
                                      draws — input, stem, block groups (split where an Engram branch
                                      joins), projections, heads, Engram branches with their feature sets,
                                      tables, hash bit fields, projections and gate — each with its
                                      parameter count, and the total. Exit 1 when the source is refused.
      --model-structure-html <model file | preset | architecture JSON> --out <file.html> [--overwrite]
                                      Write the same description as one self-contained HTML page (one
                                      inline stylesheet and SVG; no script, no other file) with the
                                      architecture diagram the GUI draws, light and dark. Never replaces
                                      anything at --out unless --overwrite (a regular file only). Exit 1
                                      when the source is refused, 3 when the page was not written.
      --list-sessions [--sessions-dir <folder>] [--tail <n> | --all] [--json]
                                      List the saved sessions, oldest first (default: the last 20), as the
                                      Load Session picker reads them, with each trainer file's lineage
                                      record and whether the replay buffer is in the folder; then exit.
                                      Exit 1 when a listed session can't be read (it is listed with why).
      --export-inference-graph <file> --out <new folder>
                                      Write the model's inference forward pass as recorded from the graph
                                      builders (graph.json), its weights in graph layout (weights.bin) and
                                      its description (model.json) into a new folder, for
                                      scripts/dcm_coreml_export.py; then exit.
      --coreml-parity <file> --coreml <model.mlpackage> [--compute-units cpu|cpu-gpu|cpu-ne|all] [--tolerance <x>]
                                      Compare a Core ML export with the model's MPSGraph network on the
                                      bundled test-set positions (max/mean |diff| of policy logits, value,
                                      W/D/L; legal top-move agreement) and print JSON. --tolerance: exit 3
                                      when a difference exceeds it or an output is non-finite.
      --coreml-benchmark <config.json> [--json-out <new file>]
                                      Time Core ML exports against the MPSGraph network on the same weights
                                      and test-set positions: each config arm (mpsgraph, or coreml with
                                      compute units) at each batch size and in-flight count, warm-up untimed,
                                      rotated rounds; latency percentiles and positions/hour. Core ML arms
                                      must pass parity first. Refuses a Debug build unless the config sets
                                      allow_debug_build. Config: documentation/plans-completed/COREML_BENCHMARK_PLAN.md.
      --show-default-parameters       Print every default training parameter as JSON and exit.
      --show-lr-schedule [--parameters <file>] [--from <step>] [--to <step>] [--buckets <n>] [--csv <path>]
                                      Print the LR and momentum a run would be fed, per step bucket (peak,
                                      trough, LR min/max/last, momentum min/max), from the declared defaults
                                      overridden by <file>, and exit. --csv writes a new file instead.
      --create-parameters-file [<path>] [--force]
                                      Write parameters.json + parameters.md and exit. <path> is a folder
                                      (existing, or ending in /) to write both into, or the .json file
                                      (the .md goes beside it); default ./parameters.json. --force replaces
                                      existing files, never a folder.

    Offline corpus replay & PGN import (each runs headless, then exits):
      --replay-corpus <dir|id>        Train on a fixed recorded game corpus — a path, or a bare corpus
                                      ID resolved under Corpora/ (repeatable, to mix corpora):
                                      no self-play, no arena, no promotion. Fills the replay buffer from
                                      the games and runs a step-locked SGD loop (K = batch / replay-ratio
                                      positions per step). Pair with --training-step-limit <n> OR
                                      --epochs <n> (default: 1 pass) and --parameters <file> to pin the
                                      hyperparameters. Pass --start-model <file> to continue training from a
                                      saved model (its embedded architecture is used). Ctrl-C stops cleanly
                                      and saves; press again to force-quit. The trainer model is saved at
                                      trainer-step multiples of 1000 (a resume at trainer step 513 first
                                      saves at 1000) and on exit/abort to a single rolling file (overwritten):
                                      --out-model <path>, else next to --start-model, else the app Models dir
                                      named after the corpus (<corpusID>-replay-latest.safetensors).
                                      Replay only reads the corpus: unsealed .open shards are skipped (and
                                      listed in a warning), never recovered or modified -- recover them
                                      with --validate-corpus <dir> --fix.
                                      Training-health alarms evaluate every 50 trainer steps (each step is
                                      recorded; [HEALTH] / [ALARM] health lines; training_health_*
                                      parameters). Exit status: 0 done, 2 refused
                                      at launch, 33 failed, 35 stopped by a training-health alarm whose
                                      training_health_action_<rule> stops the run (after the final save,
                                      tagged health-stop). The same statuses apply to --train-vs-uci.
      --out-model <path>              Destination for the rolling trainer-model file (overwritten by this
                                      run's saves); a .safetensors extension is appended if you don't supply
                                      one (corpus replay only). Checked before training: never the
                                      --start-model itself, never anything but a regular file, never a name
                                      shaped like an enumerated checkpoint (<stem>-replay-step<N>,
                                      -vsuci-step<N>, -step<N>), and an existing file only when it holds the
                                      --start-model's model ID at the start model's own step (the rolling file
                                      of the state being continued). Any other existing file -- e.g. from an
                                      earlier run of the same command, which saved under its own model ID, or
                                      an earlier checkpoint of the same line -- refuses the run. Its name,
                                      and with --enumerate-checkpoints every step file's name, must leave
                                      room for the save's staging copy (a too-long name refuses the run).
                                      A save that fails for another reason is a warning once; the same
                                      save failing again at its next attempt stops the run.
      --overwrite-out-model           Use an --out-model the check above would refuse, replacing the file
                                      there (still never the --start-model, never a non-regular file).
      --enumerate-checkpoints         Also keep a copy of every save as <stem>-replay-step<T>.safetensors
                                      (<stem>-step<T> when the stem has no -replay-latest marker; see
                                      --train-vs-uci below for its step files), T the trainer step at the
                                      save -- the file's training_step. Every segment of a run names its
                                      files this way, so an exact resume continues the series under the same
                                      stem (a resume from ...-step36000 writes ...-step37000). Files named
                                      <stem>-replay-seg<k>-step<N> by resumed segments before format v11
                                      keep their names. Never overwrites: the run refuses to start when its
                                      stem already has a step file above its start trainer step that it
                                      could reach (up to its start plus --training-step-limit, or any step
                                      without one) -- give that run its own --out-model stem.
      --epochs <n>                    Replay budget: number of full passes over the corpus (default 1 when
                                      no --training-step-limit is given), counted from the start of the
                                      run's lineage: a --resume-exact of a checkpoint saved in pass k
                                      (epoch k, 0-based) needs --epochs above k or a step limit, and is
                                      refused otherwise.
      --resume-exact                  (with --start-model) Continue the start model's run exactly instead of
                                      starting a new branch from its weights: fp32 master weights, optimizer
                                      velocity, the step clock and the warmup and LR/momentum cycle it
                                      trained under, its random streams, and its corpus position. The
                                      replay buffer is rebuilt by refeeding the games just before that
                                      position, and training continues from it. Needs a corpus-replay
                                      checkpoint written with exact trainer state, of this same corpus with
                                      unchanged shards (a changed corpus is always refused). Logs one
                                      [RESUME] EXACT or [RESUME] NOT EXACT: <items> line, and refuses to start
                                      when anything is missing unless --accept-inexact names every item.
      --accept-inexact <item,item,...>
                                      (with --resume-exact; also with --train-vs-uci) Resume although the
                                      named items cannot be continued: each starts fresh, and the segment
                                      is recorded as not exact. Items:
                                        \(ResumeGap.allCases.map(\.token).joined(separator: ", "))
      --gpu-capture-step <n> --gpu-capture-out <file.gputrace>
                                      (with --replay-corpus) Capture training step n as an Xcode GPU trace
                                      document for per-kernel profiling, then keep training. Needs the
                                      environment variable MTL_CAPTURE_ENABLED=1. The trace stores every
                                      GPU buffer the step touches: one batch-4096 step of a 512-channel-
                                      policy model passed 220 GB before filling the disk. Use a small
                                      model and batch size, and check free space first. Checked at launch:
                                      n within --training-step-limit, the trace's folder writable, nothing
                                      at the trace path. If the capture cannot start at step n, the run
                                      stops there, saves, and fails; a run that ends before step n warns.
      --import-pgn <path>             Convert a .pgn / .pgn.zst (e.g. a Lichess monthly dump) into a
                                      corpus, then exit. .zst needs the `zstd` CLI on PATH; standard-start
                                      games only. Filters: --min-rating <elo> (both sides),
                                      --max-games <n>, --min-plies <n>,
                                      --time-control <bullet,blitz,rapid,classical>, --corpus-name <name>,
                                      --shard-soft-limit-mb <mb> (default 64),
                                      --max-storage <size> (e.g. 2GB; stops near that corpus body size),
                                      --import-threads <n> (default cores-2),
                                      --lenient (count parse failures instead of hard-failing on the first).
      --validate-corpus <dir|id>      Validate a corpus (repeatable): checks every sealed shard's integrity
                                      (front magic, corpus-ID stamp, trailer, whole-shard SHA-256, per-record
                                      CRC) and that corpus.json is consistent with the shards (per-source
                                      game/ply counts, sequence numbers, recording state), then prints a
                                      report and the true game/ply totals. Unsealed .open shards (a crashed
                                      recording/import, or one still running) are reported, untouched. Exit 0
                                      if valid, 1 if any problem remains. Add --fix to repair: recover each
                                      .open shard (truncate it to its last complete game and seal it, or
                                      remove it when it holds none; each is logged) and recompute stale
                                      per-source gamesAdded/pliesAdded from the shard trailers, rewriting
                                      corpus.json. Sealed shards are never modified. A shard a running
                                      recording or import still holds (its lock is held) is left untouched
                                      and reported, and corpus.json is then not rewritten; rerun --fix
                                      after that writer finishes. Add --quick to skip the
                                      SHA/CRC body pass (header/trailer counts only — fast, no integrity check).

    Training against UCI engines (headless, then exits):
      --train-vs-uci "cmd=<engine>;n=<instances>;go=<limit>;<UCI option>=<value>;…"   (repeatable)
                                      Play the live trainer against external UCI engines and train on the
                                      games (see documentation/UCI.md). Takes --parameters,
                                      --training-step-limit, --training-time-limit, --preset, --seed, --output.
      --start-model <model file | .dcmsession folder>
                                      Start from a model file or a session folder's trainer; with
                                      --resume-exact, continue its exact trainer state and random streams
                                      (and its replay buffer when the session saved one; otherwise
                                      --accept-inexact buffer is needed).
      --out-session-dir <folder>      Where session folders are saved (default: the app's Sessions folder).
                                      Every save is a new .dcmsession folder, written and verified like the
                                      GUI's: on the periodic_autosave_interval_sec cadence and at the end
                                      (…-vsuci-periodic / -vsuci-final / -vsuci-abort / -vsuci-health-stop,
                                      the last when a training-health alarm stopped the run). The GUI does not
                                      load them; resume one with --start-model <folder> --resume-exact.
      --save-replay-buffer            Include replay_buffer.bin in every session save (several GB), so an
                                      exact resume restores the buffer instead of refilling it.
      --enumerate-checkpoints [--checkpoint-stem <path stem>]
                                      Also write the trainer file at trainer-step multiples of 1000 and at
                                      the end as <stem>-vsuci-step<T>.safetensors, T the trainer step (default
                                      stem: the --start-model
                                      file's own, next to it, else the run's model ID in Models/). Never
                                      overwrites; refuses a stem that already has step files it could reach.
      (--out-model and --overwrite-out-model do not apply to --train-vs-uci and are refused.)

    Self-play recording: set the `record_self_play_games` parameter (e.g. in a --parameters file) to
    record every kept self-play game into a corpus under Corpora/ during a --train run.

    Examples:
      # Cross-architecture A/B on identical games (build is fresh each run; average over N runs):
      DrewsChessMachine --replay-corpus <CorpusDir> --parameters frozen.json --training-step-limit 50000 --output archA.json

      # Same-architecture hyperparameter A/B from one identical starting net:
      DrewsChessMachine --train --start-model champ.safetensors --parameters lrA.json --training-step-limit 50000 --output lrA.json

      # Import a Lichess dump (rated blitz/rapid, 1800+, first 1M games):
      DrewsChessMachine --import-pgn lichess_2026-05.pgn.zst --min-rating 1800 --time-control blitz,rapid --max-games 1000000 --corpus-name lichess-2026-05

      # Replay a corpus for 3 full passes:
      DrewsChessMachine --replay-corpus <CorpusDir> --epochs 3 --parameters frozen.json

      # Paired copy of a fresh net with a zero-initialized SE beta path (every scale_and_bias group):
      DrewsChessMachine --derive-model --from fresh.safetensors --set-se-beta-init zero --out fresh-beta0.safetensors

      # Paired copy of a fresh net with zero-initialized ReZero (alpha tensors exactly 0) and cap 1.0:
      DrewsChessMachine --derive-model --from fresh.safetensors --set-rezero-alpha-init 0 --set-rezero-alpha-cap 1 --out fresh-rz0.safetensors
    """
}
