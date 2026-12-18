# Changelog

All notable changes to Drew's Chess Machine are recorded here, newest first.
Each entry is timestamped with the date and time the change was committed
(CDT, −05:00, matching the recorded git author time). Entries corresponding
to a specific commit are tagged with the short hash; design/plan entries
that precede implementation are tagged `(DESIGN)`; entries recording the
empirical outcome of a training run (no source change) are tagged `(FINDING)`.

---

## 2026-12-18 01:30 — Numerics audit: per-element gradients for small tensors

- `GradientFormatReport.elementGradients`: for every tensor of at most 1024 elements (BN / LayerNorm γ and β, biases, ReZero α), each build's batch-mean gradient element by element (fp32 and every reduced build; a non-finite element is `null`), so a BAD relative error can be read channel by channel against fp32. Larger tensors keep the summary statistics only. Analyzer only; nothing in training or inference changes. Owner request 2026-12-18.

## 2026-12-17 11:34 — Numerics audit: every intermediate activation, and training-loss gradients per build `d8bcee19` `14818b61` `f07354c6`

- Activation taps on every intermediate site (BatchNorm outputs, block activations, SE internals, residual branch before and after ReZero, skip projections, gated sums, compress feature skip, policy final projection, value FC1 pre-activation and scalar, Engram rows / gate logit / after-stem output): 99 taps on R-mxrv file-every-block (56 before). Taps are record-only: an audit network's forward graph equals production's (`AnalysisTapCoverageTests`); two taps of one name refuse the build.
- Backward pass, analyzer only: for fp32 and bf16 / fp16 under both policy tails the audit builds its own trainer and reads the training graph's own loss gradients on the positions with a played move and a result (batch 4096; nothing assigned, dropout off, declared-default parameters), reporting per trainable max |g|, headroom, underflow, zeroed / flush-to-zero fractions and relative error vs fp32 (`gradients` findings).
- Frozen as `DCM-3201-14818b61`. On file-every-block 321,000: bf16 under the model's own tail `fp32_from_pre_bn` has 7 BAD and 10 degraded gradient tensors (median relative error 0.026; the worst are the stem BN β and the residual LayerNorm β/γ, small cancelling sums), fp16 71 BAD; total loss within 2.1e-4 of fp32 in bf16. Run time 145 s, peak footprint 16.9 GB.
- Plan and decisions: `documentation/plans-active/NUMERICS_AUDIT_FULL_COVERAGE_PLAN.md`.

## 2026-12-06 14:20 — Model structure view: one layout for the diagram, `--model-structure` text and HTML; GUI Engram editor `f3bf1c10` `39ed8546` `60aaa252` `580dfe64`

- `ArchitectureDescription` → `ArchitectureLayout` is the one source of every structure view's text, counts and geometry; the Build New Model / About diagram (SwiftUI), `--model-structure` (text) and `--model-structure-html --out <file.html> [--overwrite]` (one self-contained page: inline stylesheet and SVG, no script or URL, light and dark) all render it. Engram branches are drawn beside the trunk, joined at their insertion point; a group a branch joins inside is split with exact per-part counts (`checkedGroupBlocksParameterCount`). Projection markers now follow the final-block feature skip.
- Build New Model edits Engram branches: branches, feature sets, heads, insertion, hash seed (derived or stated), inits, gate, storage, checked by `validate()`.
- Plan and decisions: `documentation/plans-active/MODEL_STRUCTURE_VIEW_PLAN.md`.

## 2026-11-06 00:25 — Lichess bot: keep-going fill picks another bot after a daily-limit refusal `f06839fb`

- A pick refused because that bot is at Lichess's bot-vs-bot daily limit no longer counts toward a keep-going fill's 5-misses give-up; the refused bot is passed over until its limit ends, so the fill picks again (00:08–00:09 on 2026-11-06, four such refusals in a row ended a 20-game fill at 3 games). A refusal whose end time is already past still counts as a miss. Plain challenge-count fills still end there with Lichess's reason.

## 2026-11-06 00:05 — Lichess bot: Fill Open Slots ends on drain; pending-player status fixes `374300b5`

- Grid (`7413f078`): a finished game keeps its live spot 1 min (was 5 s) and its result color 10 min (was 10 s); finished-game retention defaults to 60 min (was 10; a saved value still wins).
- A fill ends at once when the bot stops being online (drain, offline) instead of sleeping through a long hourly-cap or peak-window wait; waits sleep in 2 s slices.
- A player Lichess's `users/status` reply leaves out (closed account) is no longer re-read every poll; the row says "no Lichess status".

## 2026-11-05 23:40 — Lichess bot: pending challenge rows link to the opponent and show whether they are playing `d2a544a6`

- The player's name in each Overview pending-challenge row opens their breakdown window.
- While any challenge is pending, `GET /api/users/status` is read every 15 s (at once for a newly challenged player); each row shows "playing a game", "online, not playing" or "offline", with the read time on hover (`LichessBotPendingOpponentStatuses`). A failed read shows "status unknown" and is retried after the interval; no alarm.

## 2026-11-05 22:06 — Lichess bot: Fill Open Slots can keep going until N games start `d7c756de`

- Sheet toggle "Keep going until the games start": the count is games started (accepted challenges), 1–100, independent of the slots open now.
- Declined, canceled or refused challenges are replaced; the fill waits for a free slot, for its pending challenges' answers, and (time limits in force) for the hourly cap or the off-peak peak window. A pass that finds no bot or fails is retried after the 20 s spacing; 5 in a row end the fill. A hold (429, breaker, DCM's own daily limit), a stop or Cancel ends it.
- Progress comes from the one send path and the one challenge-outcome path (`LichessBotFillOpenSlotsProgress`); the Overview and the end line show games started, challenges sent, pending and not accepted, plus what it waits for.

## 2026-11-05 19:18 — Lichess bot: Fill Open Slots asks how many, can override time limits, shows progress `a9aae79f`

- Fill Open Slots… opens a sheet: the slots open now, an editable count of challenges to send (1 up to the open slots, default all), and "Override time limits" for this fill only.
- Override lifts matchmaking's hourly cap and off-peak schedule (`LichessBotMatchmakingSendLimits.spacingOnly`); the 20 s spacing between sends, Lichess's limits, 429 holds and circuit breakers still apply.
- The Overview shows the fill while it runs (spinner, sent N of M, next send, Cancel Fill) and how it ended; start and end are logged as `[LICHESS-BOT] Fill Open Slots …` session-log lines. Cancel stops between sends; a send under way completes.

## 2026-10-27 01:59 — Lichess bot: circuit breakers stop new games and never abandon a game in progress `067298ca`

- Owner decisions 2026-10-26: no automatic action abandons a game in progress. A 429 or a breaker trip only stops new games; games in progress finish. Before, a second 429 within an hour, or one game that stopped moving, tore the bot down and abandoned every live game.
- 429 cooldown: the longest wait Lichess named (`Retry-After` or the body's `ratelimit.seconds`), at least 60 s, plus a 10 s margin.
- Breakers (Settings ▸ Connection, each with threshold, window and resume): rate limit 2 in 60 min → no new games for 2 h; lost on time 3 of the last 30 → finish games, then stop until going online; move posts with no answer 5 in 10 min → 30 min; event-stream reconnects 10 in 10 min → 30 min. The Overview shows active holds.
- Settings: the saved rate-limit breaker window carries over; five never-read breaker keys are dropped. Plan: `documentation/plans-active/LICHESS_BOT_CIRCUIT_BREAKERS_PLAN.md`.

## 2026-10-26 21:17 — Lichess bot: request session replaced after unanswered requests; unanswered challenge responses retried `26095e2a`

- Prompted by 2026-10-26 08:23–08:26: every non-stream request timed out for three minutes while the event stream stayed up, and two accepted challenges were reported failed once and never answered.
- Two consecutive requests that get no answer (a connection-failure `URLError`) replace the request `URLSession`, at most once per 30 s; any HTTP response clears the count. A replaced session is invalidated only after its last request finishes. Logged `[LICHESS-BOT] request connections reset …`.
- An accept or decline that got no answer is retried after 2 s and 5 s while the challenge is still open; a cancel, decline echo, `gameStart` or the end of the run stops it; draining or a 429 hold turns an accept retry into a `later` decline. A challenge re-sent on the stream while its answer is in progress is not decided again.
- Plan and review notes: `documentation/plans-active/LICHESS_BOT_REQUEST_FAILURE_RECOVERY_PLAN.md`. The deployed bot (build 2620) gets it at its next frozen-build swap.

## 2026-10-25 12:57 — Lichess bot: bots' challenges accepted under the ordinary rules while DCM is at Lichess's limit `8aaf500e`

- Owner decision: Lichess's recorded daily bot-game limit stops only DCM's own outgoing bot challenges. A received challenge goes through the ordinary accept/decline rules; when Lichess refuses the acceptance (429, DCM's limit), DCM declines it `later`. Prompted by bots' challenges declined on DCM's record of the limit without ever asking Lichess.
- The policy's own-limit rule and its two tests are replaced by one session-manager test: a bot's and a human's challenge are both accepted, and only the one Lichess refused is declined.

## 2026-10-23 09:48 — Corpus replay step line: pW / pD / pL at three decimals `5dec3a7f`

- `[REPLAY]` step lines print pW, pD and pL to three decimals (was two), as the GUI's `[STATS]` line does. Running trainers show it after their next restart on a new build.

## 2026-10-23 09:27 — Running-variance alarm shows the levels behind the ratio `6fc1f9db`

- `bn_running_variance_runaway`'s detail adds the largest channel, its running variance and the site median (`site=blocks.1.bn1 channel=13 var=85.39 median=0.04331`), so a line shows whether the channel grew or the median shrank. Offline replays keep `site=` alone.
- (FINDING) R-elitefresh's 1,970× at `blocks.1.bn1` is a shrinking median, not a growing channel: channel 13 at 76.4 → 85.4 from trainer step 80,000 to 198,000 while the median fell 0.255 → 0.043 (`blocks.2.bn1` likewise: largest 16–20, median 0.100 → 0.013).

## 2026-10-23 06:57 — E-0028 review fixes `89ca9b6b`

- From a three-way review of the past day (own pass, Codex, a fresh Claude). The benchmark's arm-order rotation continues across cells (it restarted every cell, leaving arms' average places 2.0–5.0 in run 2); `first_call_ms` is cold only for MPSGraph arms; the non-contiguous-input error names arm and stream; `dcm_coreml_benchmark.py` refuses to reuse a copy or package whose `.source.json` provenance doesn't match; `summarize.py` bolds the winner by the measured rate.
- (FINDING corrections) Core ML is faster at batches 1–8 on every model and at 32–64 on all but 10 × 256 (0.84×, 0.55×), not "below batch 64" everywhere; mini ANE load 0.2 s; overlap +35–52% at batch 100, +20–26% at 250. ROADMAP carries run 2's findings and labels run 1's.

## 2026-10-23 06:57 — Lichess bot: Lichess's daily bot-game limit is advisory; chat move numbers `145e0d04`

- Owner decision: DCM never stops bot games on its own count, only after Lichess refuses (until Lichess's time). The lila replay (`LichessBotBotGameWindow`), per-sender allowances, prospective-game counting and the two reserve settings are removed (old saves still load, the keys reported ignored). DCM's count is bot games started today (`LichessBotAccountGameCounts.botGamesToday`), shown on the Challenge sheet. Prompted by 118 bot games on 2026-10-22 while the replay had estimated 41/100 at Lichess's refusal: lila restarts reset Lichess's in-memory count, which DCM won't track.
- Chat events: `{move}` and the passed-move rule use the number of the move just played (half the plies was one low after White's moves); the passed-move rule fires on the crossing step even when plies were skipped.

## 2026-10-22 23:43 — Lichess bot event-message labels `b6e4bc16`

- Rule titles say whose event fires them (ours, theirs, either side); each rule shows a one-line "fires when" matching the evaluator. The "We capture their queen" defaults no longer say "in my favor" (a trade fires it too). `OVERLAP.md` notes the second trainer sharing the GPU.

## 2026-10-22 23:11 — E-0028 overlap analysis and issue #23 `bdcfcab9` (FINDING)

- `experiments/20261022-coreml-benchmark/OVERLAP.md` (tables from `overlap.py`): four overlapping MPSGraph streams beat one by +35% to +52% at batch 100 and +20% to +26% at 250 in isolation, but at equal positions in flight the gain is 0.85–1.06× at about 250 and 1.05–1.25× at about 1,000. The owner's 250-game zlra self-play run ran at 11.9M positions/hour (75.7 ms tick) against the same model's 6.67 ms forward pass (131.5M/hour), so the forward pass is not self-play's bottleneck.
- GitHub issue #23: measure a self-play tick's phases first, then choose between pipelined game groups, more streams, or no change.

## 2026-10-22 15:36 — Core ML benchmark run 2: fp16 vs fp16 and self-play batch sizes `dc97683c`

- `scripts/dcm_coreml_benchmark.py` also derives a float16 copy and runs `mps-float16`, `coreml-fp16-gpu` and `coreml-float16-mirror-gpu` (the exact fp16-vs-fp16 pair); it drops `coreml-fp16-all` and `coreml-fp32-cpu`, and writes absolute paths into the config. `--coreml-benchmark`'s text table sizes its label column to the longest arm label.
- (FINDING) E-0028 run 2 replaces run 1's conclusion. fp16 vs fp16 on the GPU, Core ML is 0.96–1.23× MPSGraph; MPSGraph's edge is bf16 (1.05–1.27× its own fp16 from batch 64). At the batches self-play and the arena use (100–250), the best Core ML arm is 0.86–1.02× MPSGraph bf16 on the 8M nets (a tie within run-to-run variation) and 0.35–0.47× on 10 × 256, which Core ML runs on the CPU. Core ML is faster below batch 64.

## 2026-10-22 02:58 — Core ML vs MPSGraph inference benchmark `1e4969f1`

- `--coreml-benchmark <config.json> [--json-out <new file>]` times Core ML exports against `evaluateBatched` on the same weights and test-set positions: one clock, boards-in to outputs-out on both sides, parity before timing, untimed warm-up, rotated rounds, in-flight 1 and N, Core ML's planned device per op (`MLComputePlan`); Debug builds refused. `scripts/dcm_coreml_benchmark.py` prepares the float32 copy, exports and config per model.
- (FINDING) E-0028 (`experiments/20261022-coreml-benchmark/`): MPSGraph bf16 is fastest from batch 128 up on every real-size model (Core ML at most 0.79× at batch 256); at equal fp32 math Core ML on the GPU is 0.86–0.99×; the Neural Engine wins only at batch 1 (0.42–0.54 ms vs 1.38–2.40 ms); `cpu-gpu` put a 12.9M net on the CPU; four overlapping MPSGraph streams gain +36–52% at batch 64.

## 2026-10-21 20:40 — Promotion rewinds the session step counter at the trainer's instant `bb6c50bd`

- A promotion rewound the session's step counter to a snapshot taken before the arena's training pause while the trainer rewound to its clock under the pause, so `session.json`'s `trainingSteps` and `trainingPositionsSeen` trailed the trainer clock by about one step per promotion. Now both come from the same paused instant. Training and lineage records were unaffected.
- `--list-sessions` shows the record's lifetime games fed; `session.json`'s game counters start over at each promotion by design.

## 2026-10-21 19:40 — `--list-sessions` replaces sessions_summary.py; session-folder reading fixes `51a9ee2e`

- `--list-sessions [--sessions-dir <folder>] [--tail N | --all] [--json]` lists saves oldest first from the Load Session picker's reading, with each trainer file's lineage record and a buffer check (`MISSING` / `UNLISTED`). `scripts/sessions_summary.py` removed.
- Shared reading fixed: hyphenated triggers read whole, renamed folders state no trigger and group by their recorded session ID, stored manifests are versioned and relabeled for the folder's current name, promotions count from a complete arena history, the picker shows a folder-listing failure.
- On the 84 real sessions: none unreadable; 2 declare a replay buffer whose file is gone (`…-sjIy-promote-keep`, `…-MNTv-sigusr2`).

## 2026-10-21 02:41 — dcm_lineage.py reads the app; header-only --describe-model; Core ML export fixes `3333b8b5` `86ab8e36` `f4d31e31`

- `SafetensorsModelIO.inspect` holds every header rule of a load; `decode` calls it before its data work. `--describe-model` reads headers only and prints one JSON line per file (lineage, step reading, test-set results, creator): 5,468 model and session files in about 11 s. Files are told apart by their first bytes, so a legacy `.dcmmodel` is described (all 21 on disk).
- `scripts/dcm_lineage.py` no longer re-implements lineage, step or test-set rules: it reads the app's description, batched and cached. On every model and session file its reading is identical to the old Python one; Python rule tests were mapped to Swift and removed, and the script tests run on real files (`documentation/dashboards/tests/app_files.py`).
- Behavior change: a pre-v7 file carrying a `dcm_lineage` key reads as unrecorded, as the app reads it, so `reconstruct_pre_lineage_params.py` matches it to its log.
- `--export-inference-graph` / `--coreml-parity` read the file once and give a session's `champion.safetensors` its trainer file's policy tail, as the session load does. A damaged value-head marker is refused only by a decode that recenters.
- Core ML export: `weights.bin` holds bf16-rounded values for a bf16 model; mirror types every op explicitly. Re-measured on `zlra-elitecyc`: 99.5% same top move on the Neural Engine (mirror and fp16), 99.7% fp32.
- The two hand-made seed files the loader has refused since `217aa4d0` (`20260701-uni16-9x9stem-seed`, `20260702-9blk16se-9x9stem-seed`) were removed from `Models/` (owner decision).
- Full Swift suite 3,811 passed, 0 failed; Python dashboards tests 209 passed.

## 2026-10-20 22:13 — dcm_arch.py reads the app; architecture rules only in Swift `2595c60b`

- `scripts/dcm_arch.py` is a file-based wrapper over `--describe-model` (`describe`, `architecture`, `site_activations`, `require_relu`, `require_architecture_of`, `rezero_blocks`); no Python code resolves an architecture. About 30 consumer scripts pass the model file's path.
- Checked on all 5,308 model files: the old Python resolver and the app agree on 5,306; the app refuses the other 2 (hand-made seed files with a tensor shape mismatch).
- Dict-based Python resolver tests removed after mapping each rule to Swift; uncovered rules gained Swift tests. The scripts' guards are tested on real files the app writes (`test_dcm_arch.py`).

## 2026-10-20 19:45 — Challenge-log reconstruction reads paused matchmaking sends; two stale test expectations `86b96f32` `11143488`

- "matchmaking send to <name> paused: …" (DCM at its own daily bot-game limit) is now a failure companion like "failed:" / "stopped:", so the refused attempt before it is attributed to matchmaking instead of the operator. Found by the real-data reconstruction test on the 2026-10-15 log.
- Test expectations updated for `--set-compute-dtype` (`8d11fdc8`) and the chat-event settings fields (`553144e3`).

## 2026-10-20 17:50 — Core ML export from the recorded inference graph `746ff51f`

- Every forward-pass op in `ChessNetwork`'s builders goes through `ForwardGraphOps`; with an `InferenceGraphRecorder` attached it is also recorded as an `InferenceGraph` (ops in build order, MPSGraph data types, weights by plan name). Production builds attach none; recorded and unrecorded networks compute bit-identical outputs.
- New headless commands: `--describe-model` (resolved architecture JSON), `--export-inference-graph` (`graph.json`, `weights.bin`, `model.json`), `--coreml-parity` (Core ML vs MPSGraph on the 4,635 test-set positions).
- `scripts/dcm_coreml_export.py` translates the recording op for op to Core ML (precision `mirror` / `fp16` / `fp32`); it holds no architecture knowledge.
- Measured: fp32 export of an fp32 model, max policy-logit diff 1.0e-3, 100% same top move; bf16 `zlra-elitecyc` mirror on the Neural Engine 98.8%, fp16 everywhere on the Neural Engine 94.3%. `documentation/coreml-export.md`.

## 2026-10-10 04:24 — GPU fault forensics: review fixes; replay supervisor (not adopted) `0a7fbbd4`

- `GPUFaultMonitor` counts only faults from 60 s before a start on and never reads a long pause, so a GUI Stop → Start no longer stops the new run on a fault from between runs; a closing poll after Stop, and a stopped run's last-seconds fault taints its trainer.
- Crash dumps bound the trainer-state reads (60 s, concurrently) so a stuck trainer queue can't block a halt or a `--train` exit.
- `[MEM]` shows `footprint=n/a` on a failed read instead of 0 GB.
- `scripts/replay_supervisor.py` (resume a corpus-replay run after a GPU-fault exit; moves suspect checkpoints aside, never deletes) is reviewed and committed but not wired to any run: `documentation/plans-active/REPLAY_SUPERVISOR_REVIEW_2026-10-10.md`.

## 2026-10-10 02:52 — GPU fault forensics: checked GPU work, fault monitor, batch hashes, crash dumps `b1e7ef35`

- Why: three GPU resets on 2026-10-09 (19:36, 21:37, 22:59, each early in an R-fixedlr arena) discarded command buffers in every training process and reached no session log; the garbage fed a NaN gradient (B-siluall halted) and 10M-norm gradients (clipped) into training.
- Every GPU submission goes through `GPUSubmission` (first and last command buffer, completion handler); failures log `[GPU-ERR]`, slow buffers `[GPU-SLOW]`. `GPUFaultMonitor` adds macOS's own fault messages for the process (`[GPU-SYSLOG]`), since MPSGraph splits work across buffers the app can't reach.
- A GPU fault stops training: corpus replay / train-vs-UCI exit 36 with no save after it and `gpu_fault` / `gpu_faults` in `results.json`; the GUI suspends and taints the suspect weights (continue, saves and promotions refused until replaced); GUI `--train` ends with `gpu_fault`; self-play abandons games; arenas are voided. A barrier runs before every save and promotion, and a NaN halt checks it first.
- `[MEM]` (memory, swap, pressure, thermal); `[BATCH-HASH]` every 100 steps with `scripts/compare_batch_hashes.py`; crash dumps in `CrashDumps/` with `scripts/dcm_crash_dump.py`.
- Plan, call audit, independent plan review and code review: `documentation/plans-active/GPU_FAULT_FORENSICS_*`, `GPU_CALL_AUDIT_2026-10-09.md`.

## 2026-10-09 17:38 — Lichess bot: profile link and copy button `53854b71`

- The bot window's controls card shows the bot's Lichess profile address (`lichess.org/@/<account>`) beside the games-in-progress count: clicking it opens the page in the browser, and the button beside it copies the full link (a checkmark confirms for 1.5 s; `[BUTTON] Copy Lichess profile link` in the log). The account is the token's checked account, else the one the settings expect, as on the Account card.
- One address builder, `LichessBotLinks.userAddress`, serves both opening and copying.
- `LICHESS_BOT_PLAN.md` records the profile link and the challenge link (`https://lichess.org/?user=DrewsChessMachine#friend`).

## 2026-10-09 08:49 — Model file picker: a row with one row below it isn't expandable `0529eccf` `87b761f4` `f1e9e38e`

- In the Lichess bot's model file / lineage picker, a row with exactly one row below it has no disclosure; that row is listed right below it at the same level, marked `↳ <model_id>`, and stays selectable (`ModelLineageTree.flatteningSoleChildren`). At every depth, so a chain of single segments reads as a flat run. It replaced 0529eccf's first version, which repeated the one row's file on the parent row.
- The segment tag (file count, step range, "latest on branch") has its own line; beside the file's columns it had been squeezed into a narrow wrapped column that pushed the architecture off the row.
- The tree keeps its shape for search, selection and the "trained below" counts; search filters whole families first, so searching a seed's only segment still shows the seed above it. The listed rows are state, rebuilt only when the tree loads or the search changes. A selected row the search has since hidden can no longer be chosen.

## 2026-10-08 17:32 — Model pickers show how a model was trained `1ac60db4` `8dbc7661`

- `ModelTrainingHistory`: every method a model's weights went through (self-play, corpus replay, UCI play), oldest first, consecutive repeats collapsed (`corpus replay → self-play`). From the lineage record (ancestor runs' segments, earlier segments, its own; a schema-2 record by the path that wrote it) or, without a record, the `creator` (`replay`, `train-vs-uci`; GUI writers say nothing). Unknown or untrained shows nothing.
- Lichess Record card: the Model menu and the Models pane's checkpoint label name the method. Each game generation records it (`trained=` on the generation log line); games recorded before read it from the played file's header while that file still holds the same `model_id`. Game records are never rewritten; index schema 5 (one rebuild).
- Lichess bot model file picker: a training method column. Load Session picker: champion and trainer methods in the run details, the newest save's trainer method in each run's header.
- Plan and owner decisions: `documentation/plans-active/MODEL_TRAINING_METHOD_PLAN.md`.

## 2026-10-08 15:36 — Lichess bot Record card: Model filter, panes that grow, tooltips `991be86a` `468e2a9b` `9c5552c9` `8b5b8e32` `fe259fd9` `35472e62` `1e612b8a`

- A Model filter beside Period and Games applies to every pane and the period table. A game counts for its majority model (`LichessBotModelAttribution`, shared with the Models pane); a game with no recorded model counts only under All models. The menu lists the models that played in the selected period and Games filter, with those games' counts; the selection is remembered, and the record-stats log line names it.
- Panes grow the card instead of scrolling inside it (the Opponent strength chart's axis title and table had been hidden), and a tall pane no longer overlaps the recent games (`LichessBotAtLeastHeightLayout`; regression test `LichessBotRecordCardHeightTests`).
- Tooltips on every self-assessment column header and cell, the held-game rows, the blown/saved lists and the settled-ply lines; Move choice pane header tooltips (Decisions, Top move, Mean p(chosen), Randomish — every move below 1.5× uniform, a forced move never counts).

## 2026-10-07 21:59 — Review fixes: test-set results and the probe path `861f51ff`

- A NaN/Inf forward pass is a failed test-set evaluation (and an error in `--probe-model` and the probe watcher), never plausible numbers from the uniform fallback.
- Identical base weights are evaluated once per process (`ModelTestSetMemo`: session champion = trainer base, train-vs-UCI final save, an unchanged GUI champion); a corpus check run had evaluated the step-2000 weights twice.
- Every encoding check runs before slow work (`SafetensorsModelIO.prepare`; a session save checks both files before writing the replay buffer); a wrong-sized tensor is now refused by name instead of trapping or being truncated.
- One async→sync bridge (`runBlocking`) replaces 8 copies; the probe fold runs off the cooperative pool; one battery encoder.
- Session picker rows show the last probe tick's pElo again beside the saved results. Verified: a 2,000-step corpus run's checkpoints record exactly what `--probe-model` reports on them (every field, every theme).

## 2026-10-07 20:46 — Every model file carries its weights' puzzle test-set results `c06a790b` `23a1b027` `baad50e3` `6a31f4a6`

- New `__metadata__` key `dcm_test_set_results` (JSON, schema 1) on every model file DCM writes: GUI session saves (champion and trainer, each its own weights), File ▸ Save Champion, corpus replay, train-vs-UCI, `--new-model`, `--derive-model`, graft. Per set (`lichess-200`, `lichess-wide`, with title, description, puzzle-list fingerprint): pElo or a bound, NLL, positions, top-1 / top-5 counts, average probability and rank of the right move, per-theme correct / total.
- Evaluated before encoding, so the results are in the file's only write; a failed evaluation is recorded (`status: failed`) and never fails the save. Each evaluation logs `[CHECKPOINT] test sets …` with its time (roughly 0.5–1.5 s of GPU per file). A session save now writes the replay buffer before the model files.
- The bundled puzzle sets carry id, title and description; theme names live in `ProbeCategory.title` (the probe views now name the wide-only themes).
- The Lichess bot model picker and the session picker show the largest set's pElo / NLL / top-1 / top-5; `manifest.json` carries both files' summaries; the session picker's row column is now the trainer file's results instead of the last probe tick's pElo.
- `scripts/dcm_lineage.py`: `test_set_results(metadata)`. Existing files are not backfilled.

## 2026-10-07 18:12 — Model naming (lineage schema 4); title bar shows file format, not v3/v4/v5 `4eb5c117`

- A model keeps the name it was made under (New Network Name field, `--new-model --name`, `--derive-model --name`) and the preset its topology started from, with an `edited` flag, in lineage schema 4's `model_naming`. It rides with the model through saves, resumes, branches and promotions; a derive keeps the source's (edited when it changes the architecture); a graft records the target preset. Older records read it as unrecorded.
- The `v3/v4/v5` family label is gone from the title bar, About popover, summaries, logs, session.json and the analysis export (schema v6). The title bar reads `<name> · preset <p> (edited) · format v<N> · <topology>`, where the format is the file the champion's weights were loaded from (or this build's for weights made in this process).
- `scripts/dcm_lineage.py` reads schema 4 (`model_naming`). Plan: `documentation/plans-active/MODEL_NAMING_PLAN.md`.

## 2026-10-07 17:26 — Lichess bot: a move refused after the game ended is not an anomaly; Record card recent games visible again; Account card at the top `7dd5a2f8`

- A 400 on a move POST is classified by the first game state after it: game over at the refused ply journals `moveRefusedAfterGameEnded` (game 9jXSDaFa: a threefold drawn while DCM's reply was in flight). The game window drops that refusal's anomaly and notes the race; the filed record lists it as a timeline event, not a rejected move. New journal case: earlier builds can't decode a journal holding it.
- The live grid tile shows the game's anomaly count.
- Record card: since `88cb3a55` its content frame reported only the dragged height inside the scroll view, so the stacked recent games were drawn under the next card. `LichessBotAtLeastHeightLayout` makes the dragged height a minimum.
- Overview: the Account card sits under the controls, full width.

## 2026-10-07 17:05 — Lichess bot Record: whole-percent scores `19d6bfa5`

- Score columns show whole percentages (`LichessBotStatsFormat.score`); a score short of perfect or zero is held at 99% / 1%.

## 2026-10-07 15:45 — Policy tail precision is an architecture field (format v12) `5d192c0a`

- `NetworkArchitecture.policyTailPrecision` (`fp32_from_pre_bn` / `mixed_final_projection`, `does_not_apply` exactly on fp32) is chosen in Build New Model and set with `--derive-model --set-policy-tail-precision`; architecture format v12 requires it. A pre-v12 file resolves to the tail it records (flat key, else lineage; refused when they disagree), else `mixed_final_projection`; fp32 always resolves to `does_not_apply`. A session's unrecorded champion takes its trainer file's tail.
- The process-wide `--policy-tail-precision` flag is removed (now an unknown argument). Inference (probes, UCI, the bot, arenas) runs each file's own tail, so re-probes of `fp32_from_pre_bn` files differ from probes run without the flag after `de0f22be`.
- 517 unrecorded model files from the fp32-tail era now record their tail: `scripts/policy_tail_audit.py` resolved each from its writing build and session log (no conflicts), and `scripts/policy_tail_header_edit.py` added only the flat key to each header (format version, every other header byte and the weights unchanged; original headers backed up; `scripts/policy_tail_header_undo.py` restores byte for byte). 17 untrained files with no recorded build left alone. Report and manifest in `documentation/plans-active/`.
- Numerics audit builds each reduced dtype under both tails.

## 2026-10-07 14:29 — Training health rule 14: BN running-variance jump `1a69f8a6`

- `bn_running_variance_jump`: a BN channel at ≥ 10× its site median that rose ≥ 10× over its own low in the previous 1,000 trainer steps (critical at ≥ 100×), or the ≥ 10× channel count doubling (+5). Reads in a process's first 100 trained steps build the baseline only; default action log. On the evidence checkpoints it fires critical on B-silu at 20,000 (~19,800 at live-read spacing), before the 20,599 burst; the existing 1000× level rule is unchanged.
- `[LAYER-HEALTH]` gains `rvOver10xMedian=` and an `rv≥10x` table column.

## 2026-10-07 13:28 — Race fixes: trainer network reads, Promote Trainee Now, Lichess champion snapshot `c5675fd2`

- `ChessTrainer.network` is held in a lock: a reset replaces it on the trainer's queue while human play, probes, the bot and promotion read it from other threads.
- Promote Trainee Now copies the trainer's weights through the trainer's queue, never through a network reference taken at the click.
- The Lichess bot's champion snapshot refuses while a champion replacement is open or overlapped the export, as the analyses do.
- Removed the unused `LichessBotRecordSummary.botGames(rows:since:)`.

## 2026-10-07 12:14 — Review fixes: Lichess bot-game limit, analyses, SPRT drain count, KL window `b98d1813`

- **Correction to `88cb3a55`:** Lichess' bot-vs-bot limit is not a fixed 24 h window. lila keeps one `RateLimit` entry per account (Caffeine expire-after-write, a day after the last game it counted): below 100 a game adds one without moving the clear time; at 100 nothing is counted until the clear time passes, and a count past its clear time can no longer limit the account. `LichessBotBotGameWindow` replays exactly that; the old model kept matchmaking paused up to a day longer than Lichess does.
- The reserves count bot games that may still start (DCM's pending challenges to bots, sends in flight, accepted games not listed yet, live games whose opponent is unknown); the challenge queue waits rather than skipping entries while the records load or such games are outstanding. Resume texts say which case applies.
- One game-start merge (`LichessBotGameStart`) feeds the bot-game count, the account grid (Today / Last 24 h now include games in progress; Today uses the Record card's calendar) and matchmaking's contact memory.
- Record card resize handle drags from the shown edge; window title leads with "Lichess Bot"; the pick log names the pool drawn from; previous-period help and calendar errors name their own unit; one seed-only rule for the model picker's sort and colour.
- Analyses: the trainer's weights, step, fp32 masters and velocity are one cut (one trainer-queue turn), read while training runs; both networks' identity is checked across the export (a champion replacement window, closed when its origin is recorded); Run All captures both networks before the replay step and builds the trainer entropy probe from that capture.
- Init reference: one plain seeded build per (architecture, seed), shared per request; exactness from the builder's own random-tensor roles; BN running statistics get no init figures; the audit's head-bias init mean is read from the reference. Export metadata v5.
- Analysis JSON is written off the main actor and the cooperative pool, through `FileSafety.publishNewFileWithNumericSuffix`: an earlier file of the same label and second is never replaced (`.atomic` used to).
- Arena SPRT records the finished count at the verdict, so the log splits the games past the start-order sample into finished-before and drained-after (older sessions: "split not recorded"). Corrects `82e1b785`'s docs: the overshoot is K − 1 in-flight games plus every game that finished ahead of the sample, not at most K − 1.
- KL rolling windows span trainer steps, not probes (512 probes covered ~51,200 steps at the default interval).

## 2026-10-07 11:23 — Analyses describe the weights they analyzed `86825cbc`

- One weights snapshot per network (`AnalyzedNetworkSnapshot`), shared by the weight analysis, the value-head analysis and the numerics audit of one request; the trainer's is paired with its step (`exportWeightsWithCompletedSteps`), the champion's step is what its origin states. Before, each analyzer exported separately while SGD ran and the files' steps came from two counters read at the button press.
- Every init figure comes from `AnalysisInitReference`: the architecture built by `ChessMPSNetwork(.randomWeights)` itself, under the model's recorded init seed when known (exact drift), else under two other seeds (deterministic tensors exact). Replaces the analyzers' hard-coded He / `[0, ln 6, 0]` / γ = 1 / bias = 0 rules.
- Weight-analysis section totals over trainables, running statistics apart; value-head `currentSoftmax` → `biasOnlySoftmax`; numerics audit reads trainer velocity when training is stopped and notes when bf16/fp32 fitness is zero by construction.
- Export metadata v4: `analyzedWeights` replaces the top-level champion `architecture` and the hard-coded `architectureNotes`.

## 2026-10-07 11:22 — Arena SPRT fed in game-start order `82e1b785`

- The test was fed games as they finished; short threefold draws finish first, so it decided on the shortest games (arenas #2, #4, #5 rejected on W/D/L 0/181/1, 0/124/1, 0/55/1; #4's full tally was W239/D223/L62, +122 Elo). `ArenaSPRTStartOrderFeed` releases results to the test only as an unbroken start-order prefix.

## 2026-10-07 11:22 — Policy KL charts filled `386cc701`

- KL probe values were appended only on diagnostics steps, which the probe's schedule (trainer steps 1, 101, …) never hits after step 1; they are now recorded on every probe step, so `[STATS] kl=` and the Policy KL charts show them.

## 2026-10-07 11:22 — Lichess bot: fixed bot-game window, reserves, decline memory, Record card `88cb3a55`

- Lichess' bot-vs-bot limit is a fixed 24 h window cleared all at once (lila `BotLimit`); `LichessBotBotGameWindow` models it and matchmaking's pause names the resume time. Reserves for incoming challenges and the challenge queue.
- Matchmaking remembers declines from the challenge log: noBot 30 days, casual/rated 30 days, clock reasons 14 days (settings); prefers bots not contacted in 24 h.
- Record card: Yesterday / Last week / Last month / Last year; the cross-speed rating sum removed (per-speed Δ in Time controls); stable column widths across filters; the pane always visible. Window title, alarms first, today / 24 h game counts.

## 2026-10-07 10:31 — Model picker: seed rows, legacy session champions `b4ffd99b`

- Seed rows show the trained segments and session champions below them; `champion.dcmmodel` sessions are listed; unreadable rows name their session.

## 2026-10-07 — Relative gradient-norm cap (P1–P4; default `log_only`)

Plan: `documentation/plans-active/RELATIVE_GRADIENT_CAP_PLAN.md` (P5, the flip to `clip`, waits on validation runs V-1 and V-3).

- Each real-data SGD step can be clipped at `min(grad_clip_max_norm, max(floor, k × median of the last N pre-clip norms))` once the window holds W entries (`GradientCapPolicy`, `Training/RelativeGradientCap.swift`). The cap is fed through the existing `gradClipMaxNorm` placeholder; the graph is unchanged, and a step at or below the fed cap is bit-identical whatever cap was fed (`GradientCapGraphTests`).
- Five parameters (Optimizer category, live-tunable): `relative_grad_clip_mode` (0 off, 1 log only — the default — 2 clip; absent from a checkpoint → off), `relative_grad_clip_multiple` (k, 3), `relative_grad_clip_window_steps` (N, 1,000), `relative_grad_clip_min_history_steps` (W, 100), `relative_grad_clip_floor` (0.5). W > N is refused at CLI start (exit 2), at GUI trainer setup and in the settings popover.
- `ChessTrainer` keeps every real-data step's pre-clip norm and fed cap (`GradientNormHistory`), decided, fed, recorded and clock-incremented in one block on its queue. A clock moved without the history stops the next step before it trains. The history is saved in every trainer-state file (`trainer_grad_norm_history`), restored by every exact resume, and rewound with the clock by a GUI promotion. A trainer file without it reads as before; resuming one in mode `clip` is the new `grad_norm_history` resume gap (`--accept-inexact grad_norm_history`).
- The cap's median and the `gradient_spike` rule's reference are one function (`TrainingHealthReference.make(_:windowStart:policy:)`, `TrailingReferencePolicy`).
- Logs: one `[GRAD-CLIP]` line per clipped step (and per would-be clip in log-only mode), `[GRAD-CLIP] config …` at each run start, `relClip=` on `[REPLAY-HPARAMS]` / `[VS-UCI-HPARAMS]`, and `gNormMax=` / `clips=` / `gCap=` on `[REPLAY]`, `[VS-UCI]` and `[STATS]`. `results.json` rows carry `grad_norm_max`, `grad_clip_events`, `grad_clip_cap` and the five settings.
- Test edits: `TrainingHealthTestSupport` and `TrainingLiveStatsGatingTests` pass the new `TrainStepTiming.gradientCap` (OD-10); `TrainingParametersTests.test_registry_size` counts 107 parameters.

## 2026-10-07 — Integration: step-line cadence (format v11), hyperparameter recording P4–P6 (lineage schema 3), training-health alarms P2–P5, Lichess record statistics, follow-lineage and challenge log on main

- Merged in order: main (follow-lineage P0–P6, challenge log P1–P7 and the decline-key fix), hyperparameter recording P4–P6, training-health alarms P2–P5, Lichess record statistics P1–P8 + D1. Format v11 (`training_step` = trainer step) and lineage schema 3 are independent fields; both Swift and the Python mirrors (`scripts/dcm_arch.py` v11, `scripts/dcm_lineage.py` schema 2…3 with `step_reading`) read both.
- `LichessBotIndex.schemaVersion` is 4: 3 is the challenge log's `origin`, 4 the record statistics' `facts`; both row fields are optional, and the tests name the version only through the symbol.
- The training-health action parameters added by the alarms branch (`training_health_action_divergence`, `_value_saturation`, `_value_draw_saturation`, `_legal_mass_stall`) use the hyperparameter branch's `commitAssignment(_:value:oldValue:)`.
- Follow-lineage P6 note applied: the generation's `trainingStep` doc states the v11 reading, and the record's segment step is labelled `segment step` / `segment_step=` wherever the followed lineage shows it.
- `bn_liveness.py --selftest`: its v11 fixture record is a full schema-3 record (it failed on the hyperparameter branch since P4).
- The `[weak self]` warning in `LichessBotController` (old line 1446) went with the challenge-outcome save closure that challenge log P6 removed; no warning remains there.
- Verified at the integration head: full Swift suite 3161 tests, 0 failures, 1 skipped (`LegacyDcmmodelLoadTests.testRealLegacyDcmmodelsResolveBuildAndLoad`, environment-gated); `documentation/dashboards/tests` 206 OK; `bn_liveness.py --selftest` ok.

## 2026-10-07 — Lichess bot record statistics on the Overview (P1–P8, L1–L6, D1)

Plan: `documentation/plans-active/LICHESS_BOT_RECORD_STATS_PLAN.md`.

- `LichessBot/Stats/`: per-game facts reduced from each record into the games index (`LichessBotGameFacts`, index schema 4: checkpoints, expected-score buckets, held runs, decisive ply, per-generation move counts, move choice, clock, opening, health counts); the six periods and when they next change; the Elo maximum-likelihood performance rating and 50% offset with a data-derived bisection bracket; Wilson score intervals (draws as half points); the endings classification; one snapshot of every statistic for every filter (all / rated / casual) and period, computed in linear time.
- `LichessBotRecordStatisticsPipeline`: computes the snapshot on its own queue from each new index, drops late outcomes, recomputes when a period boundary passes and at once on system clock and time-zone changes, logs `[LICHESS-BOT] record stats (index): …`, and remembers the panel's pane, period and filter. The index logs every rebuild, load and update with its duration and reason.
- Record card: six-period table, footnote, and panes (time controls with rating sparklines, models with a progression chart, self-assessment, endings, opponent strength, move choice, clock, game length, openings, opponents, bot health, origins); side by side with the recent games on a wide card, stacked otherwise; default height 560.
- `scripts/lichess_bot_record_stats.py`: an independent recomputation from the records (read-only); it matches the app's numbers on the 222 real records exactly.
- New tests: `LichessBotEloMathTests`, `LichessBotStatsPeriodsTests`, `LichessBotGameEndingTests`, `LichessBotGameFactsTests`, `LichessBotRecordStatisticsTests`, `LichessBotStatsFormatTests`, `LichessBotIndexFactsTests`, `LichessBotRecordStatisticsPipelineTests`, `LichessBotRecordStatisticsScaleTests`, `LichessBotRecordStatisticsConcentratedScaleTests`, `LichessBotRecordCardRenderTests`, `LichessBotTimeControlStatsTests`, `LichessBotModelsPaneValuesTests`, `LichessBotSelfAssessmentFormatTests`, `LichessBotLaterStatisticsTests`, `LichessBotRecordStatisticsReviewFixTests`.

## 2026-10-07 — Lichess bot challenge log P7: documentation

- `LICHESS_BOT_CHALLENGE_LOG_PLAN.md`: status (P1–P7 implemented) and implementation notes §12–§18; `LICHESS_BOT_PLAN.md` §10.1 layout gains `Challenges/`; the ROADMAP line is marked done (nothing removed).
- Left to the owner (needs the running app or lichess.org): the plan's §6.5–§6.7 live, read-only-proof and crash checks, and §6.9's load time.

## 2026-10-06 — Lichess bot challenge log P5: origins and the challenge log in the UI

- Every game shows how it began: an Origin column with a filter and per-category counts in All Games, a glyph in the Recent games list and on tiles, the label in the Live picker, and an Origin row in the game detail. Glyphs and wording live in `LichessBotGameOriginStyle` / `LichessBotChallengeLogStyle`.
- A Challenge Log window (from the outcomes card) lists every challenge, live and rebuilt, with filters (date, direction, state, sender, rebuilt rows, opponent search), its load and rebuild status, and a Rebuild button.
- New tests: `LichessBotChallengeLogRowTests`, `LichessBotGameOriginStyleTests`, `LichessBotChallengeLogViewRenderTests`, `LichessBotGameOriginViewRenderTests`. Notes in `LICHESS_BOT_CHALLENGE_LOG_PLAN.md` §17.

## 2026-10-06 — Lichess bot challenge log P6: the outcome log is a fold of the challenge log

- `LichessBotChallengeOutcomeLog.fold`: the Overview's credit and outcome counts come from the challenge log's last day (plus rows rebuilt from the protocol log for the time before the live log began), refolded on every change. `challenge-outcomes.json` is no longer read or written; an existing file stays on disk as it was, and `LichessBotChallengeOutcomeLog.load` still reads it.
- The protocol log keeps its "challenge outcome: …" lines with the rolling credit counts.
- New tests: `LichessBotChallengeOutcomeFoldTests`, `LichessBotOutcomeLogFromChallengeLogTests`. Notes in `LICHESS_BOT_CHALLENGE_LOG_PLAN.md` §16.

## 2026-10-06 — Lichess bot challenge log P4: back-fill from the protocol log

- Algorithm v1 rebuilds past challenges from `Protocol/events-*.jsonl` into `Challenges/reconstructed-from-protocol.json` (derived, regenerable, written only when its bytes change). On this Mac it reproduces the plan's numbers exactly: 206 games = incoming 12, matchmaking 132, operator (inferred) 62, unknown 0; today's files give 222 = 12 / 148 / 62 / 0.
- The controller rebuilds it once after the challenge log loads (not on the go-online path) and on demand; `LichessBotGameOriginDisplay` resolves what each game shows (record, live log, rebuilt challenge, the record's gap, unknown with a reason) into `originsByGameID`; disagreements are logged once per game.
- The challenge log reader reports when the live log begins (the rebuild's cutoff).
- New tests: `LichessBotChallengeReconstructionTests`, `LichessBotChallengeReconstructionRealDataTests` (read-only), `LichessBotGameOriginDisplayTests`, `LichessBotChallengeHistoryControllerTests`. Notes in `LICHESS_BOT_CHALLENGE_LOG_PLAN.md` §15.

## 2026-10-06 — Lichess bot challenge log P3: how each game started

- `LichessBotGameOrigin` (incoming, DCM's challenge with its sender, sender not recorded, tournament, undetermined with its gap) and `LichessBotGameOriginResolver`: decided at session start from the challenge ledger and the `gameStart`, later when the challenge's facts arrive (the POST race), or written as undetermined at session end. Once per game per run.
- The journal gains `.gameOrigin`; the record builder, the resumed journal and the live view keep the first determined origin. `LichessBotGameRecord`, `LichessBotGameSummary` and `LichessBotLiveGame` gain an optional `origin`; `LichessBotIndex.schemaVersion` 2 → 3 (the cache rebuilds once); new PGNs carry `DCMOrigin`. `gameStart.source` is an open value from lila's `Source` list.
- New tests: `LichessBotGameOriginResolverTests`, `LichessBotGameOriginJournalTests`. Notes in `LICHESS_BOT_CHALLENGE_LOG_PLAN.md` §14.

## 2026-10-06 — Lichess bot challenge log P2: every challenge fact recorded

- New `LichessBotChallengeLogRecorder` (owned by the controller): the ledger, its one funnel, loading (go-online and the bot window, once), held echoes of our own challenges (written only when unmatched, attributed to a single unanswered send), game starts, and replays that write nothing.
- The controller records `outgoingCreated` / `outgoingNotCreated` (offline, refused, no answer) with who sent it, every withdrawal and Lichess's answer, incoming challenges and DCM's decisions, stream declines and cancels, and game starts. `ChallengeOrigin` gains `.casualResendOffer`, `.challengeQueue` and a matchmaking `trigger` (automatic pass or Fill Open Slots).
- Manager events: `.challengeArrived` carries the challenge; new `.challengeAnsweredOnStream` and `.gameStartReceived`.
- New tests: `LichessBotUnmatchedEchoTests`, `LichessBotChallengeLogControllerTests`. Notes in `LICHESS_BOT_CHALLENGE_LOG_PLAN.md` §13.

## 2026-10-06 — Lichess bot: decline reasons from the event stream are recognized

- Bug: the event stream's `declineReasonKey` is the reason's name lowercased (`nobot`, `timecontrol`, `toofast`, `tooslow`), while `LichessBotDeclineReason`'s raw values are the decline POST's camelCase (`noBot`, `timeControl`, …). `LichessBotDeclineReasonRecord(reasonKey:)` matched by raw value, so those declines were recorded as `.unrecognized`: the Challenge Outcomes card showed them as extra "other" rows while their own rows read 0. The protocol logs to date hold 39 `nobot`, 19 `timecontrol` and 4 `toofast` declines of DCM's own challenges (plus 1 `timecontrol`, 1 `toofast` and 1 `tooslow` event for incoming challenges DCM declined); `challenge-outcomes.json` held 21 `nobot`, 6 `timecontrol` and 2 `toofast` as unrecognized. The matchmaking cool-down (recorded for every decline whatever its reason) and the casual resend (`casual` is the same in both spellings) were not affected.
- `LichessBotDeclineReason(lichessKey:)`: the one mapping from a key Lichess sends, case-insensitive (one dictionary derived from `allCases`). The record and the controller's two `casual` checks use it; the decline POST still sends the camelCase raw value.
- `LichessBotDeclineReasonRecord` decodes a stored `.unrecognized` key that names a reason as `.known`; the stored shape is unchanged and nothing is rewritten.
- New tests: `LichessBotDeclineReasonKeyTests`.

## 2026-10-06 23:00 — Lichess bot: follow a model lineage on disk, and build the model before going online

Plan: `documentation/plans-active/LICHESS_BOT_FOLLOW_LINEAGE_PLAN.md` (implementation notes in §12).

- **Ready before play (P-ready, `a7803ac0`; review fixes `52fde131`).** Going online builds the first model generation for every source before the event stream opens; a failed build leaves the bot offline with the error, and Go Offline cancels going online at its next step. While online a generation always exists: the "model not ready" decline and the "no model" paths are gone, a source change builds in the poll loop while the old generation keeps playing, and a failed switch alarms and backs off. Review fixes: a late cancel keeps the leftover-games report; a settings change clears the shown failure; `refreshIfDue` joins an in-flight build instead of reporting success; going-online steps are one enum; test seams go through `LichessBotControllerServices`.
- **Latent bugs (P0, `4cc8b84b`).** The model-file loader hashes the bytes it decoded (it hashed a second read, which a rolling save could replace); editing the refresh interval, the mid-game toggle or an unused file path no longer rebuilds the generation.
- **Persistence (P1, `ae658dc7`).** Model-file entries carry `content_sha256` and lineage facts from the `dcm_lineage` record; `ModelFolderHeaderCache` re-reads only new or changed headers; `ModelLineageTip` picks the newest file of a run from an anchor segment on (forks, conflicts, redos, never backward); `FileSafety.resolvedItem(at:)`.
- **Settings (P2, `f03e5c5d`).** `followedLineage`, `lineageCheckIntervalSeconds` (60 s, minimum the 15 s poll, `LichessBotLimits.modelRefreshPollSeconds`). Settings-store fix: a saved optional struct (default nil) no longer makes the whole saved settings unreadable.
- **Follow lineage (P3, `488bb178`; P4, `94d3e277`; P5, `7a64663e`).** New model source: checked on its own cadence, the newest file of the lineage is loaded and verified against what the check selected; no file, a fork, conflicting weights or an unreadable folder keep the last good generation playing with an alarm; a file that fails to load is not retried until it changes. Generations record the file's lineage position (also for a fixed file). Mid-game refresh covers the followed lineage. Settings rows, the lineage picker's follow mode, and the Overview status with Check Now.
- Not run: the plan's live checks against a running replay and the ready-before-play live checks (§6 checks 1–12).

## 2026-10-06 — Hyperparameter recording P4–P6: lineage schema 3, its documentation, the pre-lineage report

Plan: `documentation/plans-active/HPARAM_RECORDING_PLAN.md` (P4–P6; decisions under "Implementation notes ▸ P4").

- **Lineage schema 3.** A record with training behind it states its segment's `configuration` (path kind, policy-tail precision, enforced budget, every settings edit during a GUI segment with the trainer step it applies from, every change of the data-generating champion, train-vs-UCI game generation with each opponent's executable hash and handshake `id` lines, self-play Dirichlet noise, value-head recentering of the start weights, the fed LR / momentum at the save, the replay-ratio controller's starts and state, the training-health summary), `run_seeds` (every seed it trained under, from its trainer step) and `ancestry` (each earlier run reached by branch or derive, with its totals at departure). Build gains `git_diff_sha256`, `xcode_build`, `sdk_build`, `configuration`; a corpus position names every corpus fed and where the segment's feed began. Schema-2 records (every file written before this) still load, read with all of it unrecorded, and are converted before any write.
- **One schedule readout.** The trainer's feeds, its LR / momentum readouts and the record's `schedule_at_save` all come from `LRMomentumCycleReadout` (pinned bit for bit to the previous trainer readouts).
- **Fixed: corpus replay ignored a parameters file's `training_time_limit`**; it now refuses the file (`[REPLAY] refused:`, exit 2). **Fixed: the replay-ratio controller's saved starting delay read 50 ms when nothing was saved**; it now starts from `training_step_delay_ms` and records which it used, and a stored non-integer stops the start with an error.
- The `[RUN]` line gains `policy_tail=` and `git_diff=`.
- `scripts/dcm_lineage.py` reads schemas 2 and 3 and adds `corpus_ids` and `weights_totals` (the totals behind the weights, adding runs left by a branch); `ckpt_inventory.py` reads both corpus shapes.
- **P5:** CLAUDE.md "File lineage" documents schema 3, what schema 2 lacks, the schema-2 `git_dirty` meaning, the train-vs-UCI `session.json` τ note and which snapshot keys each path reads.
- **P6:** `scripts/reconstruct_pre_lineage_params.py`, a read-only report pairing each pre-lineage model file with the session log that trained it and that log's hyperparameter lines.
- Tests: `LineageSchema3Tests`, `LineageSchemaTwoFixtureTests` (two real schema-2 records, SHA-256 pinned), `LRMomentumCycleReadoutPinTests`, `RunBudgetAndSavedDelayTests`, `HealthAlarmsLineageTests`, `ParameterChangeJournalTests`, `UCIArbiterTests.testHandshakeReturnsTheEngineIdentity`; Python `test_lineage_schema3.py`, `test_reconstruct_pre_lineage_params.py`.

## 2026-10-06 — Training-health alarms on every training path (`d985a566`, `a6c8ccd5`)

Plan: `documentation/plans-active/TRAINING_HEALTH_ALARMS_PLAN.md` (P2–P4; P1, the pure evaluator, landed earlier). Reference: `documentation/training-health-alarms.md`.

- **Every training path now checks itself**: GUI Play-and-Train / `--train`, `--replay-corpus` and `--train-vs-uci` run one shared evaluator over every SGD step, a live layer-health read every 50 trainer steps, every save's checkpoint pass, and a value-FC1 velocity read at most 1,000 trainer steps apart (`ChessTrainer.readTrainableVelocity(named:)`, one variable, no operation). Nine rules: `non_finite`, `dead_channels`, `value_fc1_zero_velocity`, `illegal_mass`, `gradient_collapse`, `loss_spike`, `policy_offset_drift`, `bn_running_variance_runaway`, `gradient_spike`. New log lines `[HEALTH] …` and `[ALARM] health <kind> rule=…`.
- **12 new parameters** (Health category, Health tab in the training settings popover): `training_health_alarms_enabled`, `training_health_check_interval_steps`, `training_health_learning_grace_steps`, `training_health_action_<rule>` × 9 (0 log — the default — / 1 stop on critical / 2 stop on any). Saved in sessions (actions by name) and restored on resume; recorded in `results.json` as `alarm_config`.
- **Stops**: a CLI run stops before its next step, saves with reason `health-stop` (`vsuci-health-stop` session folder), records `termination_reason: "training_health_alarm"` and **exits 35**. The GUI suspends training (`trainingSuspension = .healthAlarm`; the worker parks and still acknowledges pauses, so saves complete; arenas and Promote Trainee Now refused; the periodic autosave still runs); GUI `--train` ends through `AutoTrainTermination`.
- **P5 (OD-9): the GUI banner detectors' and legal-mass probe's conditions are rules 10–13** — `divergence`, `value_saturation`, `value_draw_saturation`, `legal_mass_stall` — so the command-line paths judge them too. One set of condition functions (`TrainingHealthDetectorConditions`) and thresholds (`TrainingHealthThresholds`) serves the banner (unchanged behavior, its own streaks) and the evaluator (window medians). Four more action parameters (16 `training_health_*` in all); `alarm_config` gains `legal_mass_stall_threshold` / `legal_mass_stall_evaluations` (the probe's own parameters), and the `[HEALTH] config` line `legalMassStall=<threshold>x<count>`. On the evidence logs the new rules raise nothing.
- **Promote Trainee Now is now also refused during a divergence suspension** (it was not gated before): `trainingSuspension` (`.divergence` / `.healthAlarm`) replaces `trainingSuspendedByDivergence`.
- **GUI**: an alarm list under the banner (always mounted, hidden when empty), one beep loop for the banner and critical health alarms (warnings never beep), its own Silence.
- **`results.json`**: `alarms` (every event in log order, always present) and `alarm_config`.
- **`--replay-health-log <log>…`**: the real evaluator over saved logs, read only. On the full evidence logs it reproduces every incident in the plan (B-silu: `gradient_spike` 20,600, `illegal_mass` critical 20,700, `dead_channels` warning); arms A, R7 and R8 raise nothing.
- Tests: `TrainingHealthParameterTests`, `CliTrainingRecorderAlarmTests`, `ValueFC1VelocityReadTests`, `TrainingHealthReplayCLITests`, `CorpusReplayHealthStopTests`, `TrainingAlarmControllerHealthTests`, `PromoteTrainerNowSuspensionTests`, `TrainingHealthGuiDeliveryTests`, `TrainingHealthSegmentSummaryMergeTests`; `test_registry_size` 86 → 98 (owner-approved, OD-6 / OD-20).

## 2026-10-06 — Step lines, saves and checkpoint names on the trainer step; `training_step` is the trainer step (format v11)

Plan: `documentation/plans-active/STATS_LINE_RESUME_CADENCE_FIX_PLAN.md`.

- **Fixed: after an exact resume, every `[REPLAY]` / `[VS-UCI]` step line (and `results.json` row) lacked the diagnostics** (`pEnt=--`, null `policy_entropy`). Lines were keyed on the segment's own step while the trainer computes diagnostics on its cumulative step. All step lines — `[STATS]`, `[REPLAY]`, `[VS-UCI]` — now follow one schedule keyed on the trainer step (`TrainingStepLineSchedule`): the segment's first step, every 50 trainer steps through 1000, every trainer-step multiple of 1000, and the first diagnostics step `step_line_interval_sec` after the previous line (new parameter, default 180 s, Sessions tab, live in the app). The trainer forces its diagnostics and batch statistics on every fixed line step, so every line after the first carries them for any `batch_stats_interval` (no change at the default 10). The GUI's per-step-for-500 bootstrap and 60 s cadence are gone (steady state is now 180 s by default).
- **`[BATCH-STATS]` rides the step line** instead of being written on every batch-stats step (it was ~99% of a replay log's bytes); the summary is still computed on every batch-stats step.
- **CLI saves at trainer-step multiples of 1000**, and **enumerated checkpoints are named by the trainer step** (`<stem>-replay-step<T>`, `-vsuci-step<T>`): an exact resume continues its run's series under the same stem; no new `-seg<k>` names are written (old ones stay as they are and are still refused as a rolling `--out-model`). A segment that trained no step writes no enumerated copy (a fresh corpus-replay run that trains nothing no longer writes `-step0`).
- **Architecture format v11: a model file's `training_step` is the trainer step** (on a trainer-state file equal to `trainer_completed_steps`, refused on write and read otherwise); the segment step is the lineage record's `segment_local_step`, mirrored flat as `lineage_segment_local_step`. Older files are not rewritten: they are read by their writer (`creator`) through `ModelFileStepReading` / `dcm_lineage.step_reading` and flagged once per load (`[ARCH] legacy file …: training_step N is the writing segment's step …`). **Builds before this change cannot read files written after it** (models, sessions, presets, `architecture.json`), including the frozen probe build — use a v11 `PROBE_BIN` for new files. `--derive-model` states the source's step reading as its `training_step`.
- Tooling: `probe_loop.sh` gains `PROBE_ABOVE_STEP` (`PROBE_SEGMENT` is legacy-only); probe records gain `trainer_step`, `segment_step`, `step_basis`; `replay.py`, `vsuci.py`, `ckpt_inventory.py`, `bn_liveness.py` and `table_common.py` read both eras; `scripts/dcm_arch.py` understands format 11.
- Tests: `TrainingStepLineScheduleTests`, `TrainerStepCheckpointNamingTests`, `TrainingStepBasisTests`, two runner tests in `ResumeEquivalenceTests`, Python cases; owner-approved edits TE-1–TE-4 (incl. two deletions in `SegmentIndexedCheckpointNamingTests`) and TE-6–TE-10, TE-P1, TE-P2.

## 2026-10-06 — Hyperparameter recording P1–P3: review fixes

Plan: `documentation/plans-active/HPARAM_RECORDING_PLAN.md` ("Implementation notes ▸ Review fixes").

- **Every in-run reader of batch size, pre-train fill and capacity takes the run's capture** while a run is active (`SessionController+RunStartReadings.swift`): the Training panel's batch size, the status chip's prefill test, the buffer line (the run's buffer, never the capacity setting), moves/sec, the Run All Analyses export, and session.json's `replayBufferMinPositionsBeforeTraining`. With no run active the displays show the setting labelled "(setting)", and the analysis export writes `training.batchSizeSetting` instead of `training.batchSize` (export schema v3). The settings popover's "this run keeps N" line appears only while a run is active (a Continue captures the edit), and names keys by their parameter id, like the capture line.
- **Positions trained are counted at the batch each step trained at** (`TrainedPositionsCount`): session.json `trainingPositionsSeen` (GUI and train-vs-UCI), the status bar, the progress-rate chart and the Lichess probe history / export no longer multiply the whole step count by today's batch. Steps before a start are taken from what records them (a Continue's own count, the resumed session.json, a train-vs-UCI session covering the start clock); where nothing records them the value is unrecorded — `trainingPositionsSeen` is now optional and omitted, the resume sheet shows "unrecorded", the probe exports null. Older session files are read as written.
- **Parameters files read back exactly.** `--parameters`, the settings load and the CLI `[RESUME-DIFF]` comparison read parameter JSON through one reader, `ParameterValue.parametersObject(fromJSON:)`: kinds from `JSONSerialization`, every `Double` from `JSONDecoder`. A defaults file no longer reads `weight_decay` 0.0003 as 0.0002999999999999999. `training_step_limit` with a fraction, and true/false for either budget key, are refused instead of truncated or read as 1.
- **`gitDiffSHA256` is the SHA-256 of the built `DrewsChessMachine/` tree's git id**, staged in a temporary index from HEAD with line-ending and file-mode settings pinned: independent of diff options (`diff.context`, `diff.interHunkContext`, `diff.orderFile`, `core.quotePath`, …) and of what the real index holds (a staged and an untracked new file are one identity). It equals the scope's tree hash once the code is committed.
- `[RESUME-DIFF]` reads a key the parent predates through its `absentValue`: at its pre-feature value it is no difference; otherwise `parent=absent(pre-feature …)`; operational settings and training keys with no known value are reported as such (gap or not is still O-4).
- A failed start puts back the capture, positions count and replay buffer together. The heartbeat no longer stops the training chart and divergence alarm when it finds no capture: it surfaces the error and skips only the progress-rate sample. The effective-LR readouts are published only while a run is active. `--max-plies` below 1 is refused at parse; the driver no longer raises it silently.
- Tests: `RunStartReadingsTests`, `ParametersFileRoundTripTests`, `ResumeDiffAbsentValueTests`, `ReplayResumeDiffLogTests`, `MaxPliesArgumentTests`, `TrainVsUciTrainedPositionsTests`, new cases in `test_build_info_script.py`; edits to existing tests listed in the plan notes.

## 2026-10-06 — Lichess bot challenge log P1: entry schema, writer, reader, ledger

- `Data/LichessBotChallengeLog.swift`: `LichessBotChallengeLogEntry` (`schemaVersion` 1, time, build, event) and its 12 event cases with their supporting types; the writer `LichessBotChallengeLog` (`F_FULLFSYNC` per append, the folder of a new day file too, timed syncs, torn tails recorded as `unterminatedLineCut`); the reader (newer-build lines skipped and counted, a corrupt day file left out with file and line, an unterminated tail dropped).
- `Stats/LichessBotChallengeLedger.swift`: the pure, order-independent fold into one row per challenge or not-created attempt, with the plan's precedence, sender rule, typed notes and anomalies, and load status. Adds `canceledOnLichessDirectionNotRecorded` for a cancel whose direction no fact records.
- `LichessBotJSONLines.forEachCompleteLine`: the one line splitter, shared by `decode` and the challenge-log reader. Nothing calls the writer yet (P2).
- New tests: `LichessBotChallengeLogSchemaTests`, `LichessBotChallengeLogWriterTests`, `LichessBotChallengeLedgerTests`.

## 2026-10-06 — Lichess bot challenge log P1: one locked append path for journals and the protocol log

- `FileSafety.openForAppending` / `openExistingRegularFileForAppending` (`O_RDWR | O_APPEND | O_NOFOLLOW | O_NONBLOCK`, type checked on the descriptor, exact "created" flag) and `waitForExclusiveLock` (`flock`).
- `LichessBotJSONLines.append(to:synchronization:systemCalls:composing:)`: open, `flock(LOCK_EX)`, tail check and cut on the same descriptor, write, `Synchronization` (`.none` / `.fsync` / `.fullSync`, the last also flushing the folder of a new file), close. The journal (`fsync` where it synchronized before) and the protocol log (`.none`) use it.
- Behavior changes: a symbolic link, folder or FIFO at a journal or protocol-log path is refused and reported, never written through (none exist in the real data); two instances' protocol-log appends take turns; the tail is checked on every append, so a fragment another instance's crash left is cut and recorded instead of corrupting the next line. Existing files are appended in place, byte for byte.
- `LichessBotDataDirectory`: `Challenges/` (created at startup), `challengeLogURL(for:)`, `reconstructedChallengesURL`, and one UTC day stamp shared with `protocolLogURL(for:)`.
- `LICHESS_BOT_CHALLENGE_LOG_PLAN.md`: owner decisions recorded (all but OD-11, which stays open), implementation notes in §12. New tests: `FileSafetyAppendTests`, `LichessBotJSONLinesSynchronizationTests`, `LichessBotAppendPathCompatibilityTests`, `LichessBotDataDirectoryChallengePathsTests`.

## 2026-10-06 — Hyperparameter recording P3: GUI records the values in force

Plan: `documentation/plans-active/HPARAM_RECORDING_PLAN.md` (gap 3).

- **A GUI save records the batch size, pre-train fill and buffer capacity the run trains under**, not a later edit of the settings. `RunStartParameterCapture` is taken at every Play-and-Train start (Continue included; capacity from the run's buffer) by `SessionController.beginRunStartCapture(buffer:)`, logged `[PARAM] run-start capture: …`, kept through Stop, cleared when the trainer is dropped, and put back when a start fails before its lineage segment begins. It is the single source for: the lineage record's parameter snapshot (`inForce(over:)`), `session.json` `batchSize` / `trainingPositionsSeen`, the status-bar and chart effective-LR readouts, the progress rate, the arena record and log, the `[STATS]`/chart sample's batch, the replay-ratio controller and the results recorder at start. A missing capture where a run is described is an error (`noSegment`), never a fallback to the settings; the arena stops rather than record a value the run does not use.
- The stats/chart sample now reports the promote threshold and arena game count the arena reads (live), not run-start copies.
- Settings popover: an edit of one of the three keys while a run holds a capture logs `[PARAM] <key>: old -> new (applies at the next Play-and-Train start; this run keeps N)`, and the fields carry an "applies at the next Play-and-Train start" caption.
- The effective-LR warmup readout is published only while a run's capture exists (a sweep's trainer steps at no run's batch size).
- Tests: `RunStartParameterCaptureTests`; owner-approved setup edits (O-14 and 2026-10-06) to `GuiSaveHarness`, `GuiLineageLifecycleTests`, `ExactResumeCompletionTests`, `SessionSaveReplayBufferTests`.

## 2026-10-06 — Hyperparameter recording P2: a CLI resume records what it trains

Plan: `documentation/plans-active/HPARAM_RECORDING_PLAN.md` (gaps 5-CLI and 13; B1's `session.json` fix).

- **An exact resume's records now carry the schedule the trainer runs.** `--resume-exact` (corpus replay and train-vs-UCI) already trained under the checkpoint's warmup and LR/momentum cycle, but every lineage record of the resumed segment (and its `[RUN]` `params_sha`) carried the configured schedule from `--parameters`. `ReplayParams` is now immutable and derived from one snapshot; `ReplayParams.adoptingSchedule(_:)` rebuilds it from `TrainingParametersSnapshot.adoptingSchedule(_:)` (the 21 schedule keys written from the checkpoint's `TrainerScheduleState`, never validated or clamped), so the trainer, the record and the file's flat `trainer_*` keys come from one value.
- **`[RESUME-DIFF] <id>: parent=… this_run=…`** on a CLI `--resume-exact`, one line per training parameter that differs from the parent's recorded snapshot (after schedule adoption, so an adopted schedule is never reported). Parent values are read by declared type, not range: a value outside today's range is reported `(parent value out of today's range)`, a key this build no longer declares `(parent only …)`, one the parent predates `(this run only …)`, seed settings as informational. A parent snapshot that cannot be read refuses the resume. Whether a difference should also be a resume gap is still owner decision O-4; today it is only logged.
- **Train-vs-UCI `session.json` `maxPliesPerGame`** is the run's `--max-plies` (default 400), not the self-play ply cap this path never reads.
- Tests: `ReplayResumeRecordedParametersTests`, `TrainVsUciSessionStateTests`; owner-approved edits (O-3) to `ResumeEquivalenceTests`, `CorpusReplayRefusalTests` (batch 16 → 64) and `FinalTrainerSaveFailureTests`, which now build their parameters with `declaredDefaults(overriding:)` instead of mutating fields, and to `TrainVsUciSessionTests` (the new `maxPliesPerGame:` argument at its two `sessionState` calls).

## 2026-10-06 — Hyperparameter recording P1: build identity

Plan: `documentation/plans-active/HPARAM_RECORDING_PLAN.md` (gap 6 flag, B8 constants).

- **`BuildInfo.gitDirty` now means "the compiled project differs from HEAD".** `generate-build-info.sh` tests only `DrewsChessMachine/` (project, scheme, test plan, sources, local packages), excludes the two files it writes itself (`build_counter.txt`, `App/BuildInfo.swift`), and counts staged, unstaged and untracked non-ignored files there. Before, it tested the whole repository after bumping the tracked counter, so every build said dirty (all lineage records on disk say `git_dirty: true`). Lineage records written by builds from this commit on carry the corrected flag; earlier records' flag is always true (risk R6).
- **`BuildInfo.gitDiffSHA256`**: SHA-256 of `git diff --binary HEAD` over that scope plus each untracked file framed as `<path length>\n<path>\n<content length>\n<content>` in byte-sorted path order; `nil` exactly when clean. Not yet recorded in lineage (P4).
- **`BuildInfo.xcodeBuild` / `sdkBuild` / `configuration`** from `XCODE_PRODUCT_BUILD_VERSION`, `SDK_PRODUCT_BUILD_VERSION`, `CONFIGURATION` (verified present in the Run Script phase); an empty or missing value fails the build. A git failure in the dirty test also fails the build instead of guessing.
- New `scripts/safetensors_tensor_compare.py` (bit-exact or relative-tolerance tensor comparison, the plan's "no change to training math" check).
- Tests: `test_build_info_script.py`, `test_safetensors_tensor_compare.py`, `BuildInfoConsistencyTests`.

## 2026-10-06 — Per-site activations: independent review fixes

- Build New Model: the group "Activation" picker and the "Use for every activation" menu list one shared `BuildNewModelView.activationChoices` (`ActivationFunction.functions`), pinned again by `testEveryActivationChoiceListIsTheFunctionsList`, so neither can come to offer `does_not_apply` unnoticed.
- A pre-v9 block-groups file with neither the site keys nor `activation_function`: the error now also names a site key stated as JSON `null`, as `scripts/dcm_arch.py` does (it named none when only null keys were unresolved).
- Python: `test_format_versions_match_the_swift_constants` compares every format-version constant `dcm_arch` / `dcm_lineage` copies with `ArchitectureFormat.swift`, parsing both sides.
- Docs: `RUNTIME_ARCHITECTURE_CONFIG_PLAN.md` §20 says what `fwd3.py` / `fwd4.py` and their callers do on a v9/v10 file; the ROADMAP entry lists every implementing commit; `HEAD_ACTIVATIONS_PLAN.md` ID-18 and its X2 row.

## 2026-10-06 — /stupid fixes: per-site activations review

- Build New Model: one `Availability` decides each site picker's state and help; each architecture-level picker is built from its site and binds through `BuildNewModelModel.activationKeyPath(at:)`; the choice-list aliases are gone (`ActivationFunction.functions` everywhere).
- `SEStyle.hasFC1` also gates the graph's SE block and `LayerHealth`'s SE FC1 rows; `absentReason` traps for the always-present value sites; group-level messages name the JSON path; the `featureSkipFusion` site case is `featureSkip`; a uniform-tower file must state `activation_function`.
- Python: format versions parsed as Swift parses them; missing keys and empty `block_groups` are `ArchitectureError`s; `fwd16` takes `md=` with a pairing guard; `read_header`; `bn_liveness.py` reports activation-aware parked / mostly-off counts per activation and reuses `dcm_arch` / `dcm_lineage`. E-0018 and the LR-schedule README: C-leaky dead counts corrected (four were one 50-step row off) and C's values at 300–500 filled in.
- Tests: edits listed in `HEAD_ACTIVATIONS_PLAN.md` X2; one GPU test replaced by a Metal-free decode test (ID-16).

## 2026-10-06 — Per-site activations: final-recheck fixes

- Build New Model: validation messages name a site by its picker label with the JSON key in parentheses; the site picker no longer uses multiple trailing closures; one source for "this group has an SE FC1" (`SEStyle.hasFC1`).
- `scripts/dcm_arch.py`: `norm_arch` refuses what the app's decoder refuses (unknown format versions, the OD-13 rule both ways at v10+, the retired top-level `activation_function`, unknown group tokens, a missing `se_style`), treats a JSON null site key as absent, and no longer changes its caller's dicts.
- Stale comments and docs corrected; `HEAD_ACTIVATIONS_PLAN.md` records decisions ID-9 to ID-12.

## 2026-10-05 22:45 CDT — Per-site activations: SE-less `se_activation` is `does_not_apply` (format v10), presets re-saved (`47e3b976`, `784ef37b`)

- **OD-13** (`47e3b976`): a block group's `se_activation` is `does_not_apply` exactly when the group has no SE block. Switching SE off sets it; switching it on asks for a function (Build New Model shows "choose…" and disables Build/Save). Format **v10**: a v9-or-older file's SE-less value (which had to equal the group's activation and was never applied) resolves to `does_not_apply`, logged; v9 files written by the first per-site build (the B-leaky run's checkpoints) therefore still load. `--set-activation` no longer changes `se_activation`.
- **P4 completion:** the ten user presets re-saved at v10 after a verified backup (`Backups/Presets-pre-v9-20261005/`); validation V3–V8 passed (old vs new probes identical per position; an old-build trainer file resumes exactly with a matching behavior fingerprint; layer health identical; the leaky-head derive, mint and refusals behave as planned). ROADMAP entry completed. Full suite after P4: 2,391 passed, 0 failed, 1 skipped (env-gated).

## 2026-10-05 21:25 CDT — Per-site activations, architecture format v9 (`4e70c615`, `fa0ab1e8`, `5abff2d5`)

Plan: `documentation/plans-active/HEAD_ACTIVATIONS_PLAN.md` (owner decisions OD-1 … OD-14).

- **Six site fields replace the top-level `activation_function`** (`4e70c615`): `stem_activation`, `tower_end_activation`, `feature_skip_activation`, `policy_head_activation`, `value_head_conv_activation`, `value_head_fc1_hidden_activation`. A site the topology lacks holds `does_not_apply` (a new `ActivationFunction` case, never an identity activation), and only such a site may hold it; both directions are checked on every decode, in `validate()` and by every setter. Format v9: an older file resolves each existing site to its own `activation_function` and each absent one to `does_not_apply` (one `[ARCH] legacy file …` line per load), so every existing model builds the identical forward pass; a v9 file must state all six and must not state `activation_function`. **Files written by this build cannot be read by an older build**, and the renamed key (`activation_function` → the six fields) is not migrated.
- **Graph, layer health, summary** (`4e70c615`): each site builds its own field's function; `[LAYER-HEALTH]` tags each site with its own field; the summary keeps ` . act X` when every existing site has one activation and otherwise lists the sites.
- **`--derive-model`**: `--set-activation` sets every existing site and every group (`4e70c615`); `--set-stem-activation`, `--set-tower-end-activation`, `--set-feature-skip-activation`, `--set-policy-head-activation`, `--set-value-head-conv-activation`, `--set-value-head-fc1-hidden-activation` set one site each (`fa0ab1e8`). All refuse `does_not_apply`; the site setters refuse a site the topology lacks.
- **Build New Model**: one picker per site, disabled where the site does not exist; a site that appears must be chosen before Build or Save (`4e70c615`); a "Use for every activation" menu and per-site diagram lines (`5abff2d5`).
- **Python**: `scripts/dcm_arch.py` resolves the sites (`site_activations`, `require_relu`); the reusable forward-pass readers check them, and three frozen scripts that would have modelled ReLU silently now refuse a non-ReLU file (`4e70c615`). The other frozen scripts are listed in `RUNTIME_ARCHITECTURE_CONFIG_PLAN.md` §20.
- Tests: `ArchitectureActivationSiteTests`, `ArchitectureActivationSiteGraphTests`, `BuildNewModelSiteActivationRenderTests`, `test_dcm_arch_site_activations.py`; the owner-approved edits to existing tests (OD-6, OD-12). Full suite after each phase passed (2,388 passed, 1 env-gated skip after P3).

## 2026-10-03 16:05 CDT — Fixes from the review's manual checks (`fecee76b`, `5eabb5c2`, `5bea0f5e`)

- **A session save's counts describe its cut** (`5eabb5c2`). `session.json`'s `trainingSteps`, `selfPlayGames` and emitted counts, and the trainer file's `training_step`, are read from the live stats boxes with self-play and training paused (`publishRunCountersAtCut`), not from the heartbeat's last copy taken before the pause. The arena's post-promotion save builds its state the same way, after the history append and before training resumes; Promote Trainee Now's history step is read at its own pause. Seen in a GUI save: 20 steps / 2,340 games in `session.json` against the trainer's 22 and the record's 2,362. Tests: `SessionSaveConsistentCutTests.testASessionSavesCountsDescribeItsCut`, `testPromoteTraineeNowRecordsItsStepAtItsPause` (both failed before the fix).
- **`--help` / `-h`** (`fecee76b`) print the full usage to stdout and exit 0 before any other launch step, instead of failing as an unrecognized argument with exit 2. `--derive-model --help` (and now `-h`) still prints that mode's help. The usage text lives in `CommandLineHelp.usageText`, shared with the usage-error banner. Tests: `CommandLineHelpTests`.
- **Tests no longer leave `<TestClass>-<UUID>.plist` files in `~/Library/Preferences`** (`5bea0f5e`). `removePersistentDomain(forName:)` leaves an empty plist that `cfprefsd` writes back even after it is deleted, and `LastSessionPointerTests` never cleaned up at all (3,199 files had accumulated). Every private defaults suite now comes from `makeTemporaryDefaultsSuite()`, a plist in a temp folder removed at teardown. `InvalidStoredSettingsTests` and `RunSeedParameterTests` now fail instead of skipping when a suite cannot be made. Pinned by `TemporaryDefaultsSuiteTests`. Existing leftover files are not removed automatically.

## 2026-10-03 14:07 CDT — Review fixes from the 72-hour code review (`b9eac4fd`, `47cbdc50`, `47f1303e`, `f273b890`, `748afe20`, `fbf2a4f1`)

Every HIGH and MEDIUM item of `documentation/plans-active/REVIEW_2026-10-03_FIXES_PLAN.md`, plus the cheap LOW items in the same code, in six merged units. Each bug's regression test was seen failing before its fix (or, where only a compile failure was possible, the commit says so).

- **Build New Model and settings (U3, `748afe20`).**
  - Build New Model no longer traps on a negative, `Int.max` or huge block count, or on overflowing channels or kernels. The shape check is computed per group with checked arithmetic and never expands the tower.
  - Model size is guidance, not limits (owner decision): `ModelSizeGuidance` scales to installed memory (64 GB reference: 15M recommended, 20M at batch 4096, `20M × √(4096 / batch)` down to batch 512, then "likely too large"). Its one refusal is a training state larger than physical memory. Shown in the readout and logged as `[ARCH] size guidance (<event>)` by `--new-model`, `--derive-model` and GUI builds.
  - The auto-resume countdown starts only when its sheet is visible, and the prompt waits for the invalid-settings sheet.
  - The invalid-settings sheet's Reset rewrites only the stored value, never the live one.
  - `self_play_delay_ms` / `training_step_delay_ms` are declared 0…3000 and `arena_concurrency` 1…1024; the app caps are derived from the declarations and the loader and resume clamps are gone.
  - Popover Save keeps untouched live values (a resumed out-of-range value no longer blocks Save; 90 s no longer becomes 120 s); a typed ratio or delay is applied or flagged, never dropped or clamped.
  - Build Network takes its architecture and seed as parameters, and its refusals come first.
- **Session lineage and saves (U4, `fbf2a4f1`).**
  - `--derive-model` refuses tensor rewrites on any evidence of training (step, lineage `cum_trainer_step`, a parent's stated step, a graft's source step). Copies of pre-lineage files leave `cum_trainer_step` unrecorded.
  - Safetensors decode refuses a missing or empty `model_id` and a malformed `training_step`; no placeholder model IDs anywhere; Promote Trainee Now refuses instead of minting an ID.
  - Champion files carry their own weights' lineage, not the trainer's.
  - Promotions bank fed counts with the stats reset, so Promote Trainee Now on a resumed run no longer breaks every later save.
  - GUI and promotion saves take one consistent cut (self-play held through the record and the buffer write); an arena waits for an in-flight save.
  - GUI resume leaves the seed settings alone (a seed it cannot continue is drawn for the run and logged), releases run-only parameter holds at the next new run, restores the throughput settings through the resolver (the parameter block is now `SessionParameterResume.applyGuiSession`), reports `rng_sampler` / `serials` / `buffer` from what it restored, and checks the buffer's `totalPositionsAdded` before restoring it.
  - Legal-mass grace no longer elapses during the post-resume buffer refill; dropping the trainer ends its lineage segment on both rebuild paths; a failed lineage start keeps the pending session.
- **Replay, train-vs-UCI, corpus, parsing (U5, `f273b890`).**
  - Corpus replay `--resume-exact` refuses an epoch budget the run has already used (it trained 0 steps and saved a position behind its parent's), validates the saved position strictly (a legacy file at `next_game_index == total` is refused), fails a refeed that runs out of games, and checks the rebuilt buffer's fill against the saved one. These four refusals exit 33.
  - Launch refusals in replay and train-vs-UCI throw `CLIRunRefusal` (exit still 2) and drain the log; legacy `replay_*` resume keys are parsed strictly.
  - Train-vs-UCI follows a symbolic link to a start model and accepts dotted `--checkpoint-stem`s; `RunStreams` counters are range-checked.
  - Seed text is digits only everywhere (`UInt64(strictDecimal:)`): `--seed +5` / `-0` are errors.
  - A stored setting of the wrong numeric kind (7.9, `true`, `1`) is reported instead of coerced; the saved arena promotion set is resolved once, and SPRT hypotheses saved without a criterion are a finding.
  - A failed corpus shard write stops the recording source (`complete: false`, `stoppedReason`); the validator's count repair replaces only the `corpus.json` it read; one shard-trailer codec.
- **Network, trainer, misc (U6, `47f1303e`).**
  - Weight loads check GPU completion status before marking a network loaded; a trainer built for loaded weights refuses layer-health, master and velocity reads until its load (a bf16 save could write zero masters).
  - New `device` resume gap: a different Mac is NOT EXACT unless the behavior fingerprint matches. A guard test pins the fingerprint as stable under concurrent GPU load.
  - The entropy-by-bucket probe picks positions in age order, not ring order (its values at a step differ once from earlier logs).
  - `--train` terminations share one exit helper (`AutoTrainTermination`) that drains the session log before `_exit`, and an early stop shares the termination claim.
  - Test runs no longer sweep the real `Sessions/` / `Models/` folders for orphaned staging; `BinaryByteCount` rounds before choosing the unit (Build New Model's size readout uses it); `--help` documents `--resume-exact` / `--accept-inexact` for corpus replay; seed and sampler doc fixes; `writeJSON(to:)` moved to the test target.
- **Lichess bot (U2, `47cbdc50`).** A game session that ends without seeing its game finish is filed at once; the launch leftover report no longer raises a false `[ALARM]` for finished-but-unfiled games (chip: "N to file"), alarms an unreadable journal with its reason, and is dropped if going online began meanwhile; going online loads player notes and challenge outcomes without the bot window (each loads once per launch); bot limits recorded before the notes loaded are merged and saved; quitting while offline waits for the bot's shutdown when the bot was used.
- **Python tools (U1, `b9eac4fd`).**
  - The dashboard tick no longer freezes on one failing checkpoint: `probe_backfill` saves every row it filled, then raises `BackfillIncomplete` naming what it could not probe or file (was `ProbeFailure`, after losing the pass's rows); unreadable lineage files are reported; `tick.py` always renders and exits 1.
  - One bounded safetensors header reader (`dcm_arch.read_metadata`); lineage records must carry `run.not_exact_items`; `dcm_lineage.derive_runs` reads GUI sessions (several model IDs per segment, `model_ids`).
  - Experiment tables show a non-finite dashboard-CSV probe as non-finite, not a gap.
  - `init_reproducibility.sh` uses pipefail; `probe_loop.sh` refuses a wrong `TRAINER_PID` (exit 3) and never records a probe that exited non-zero.
  - `selfplay_probe_append.py` refuses a torn last line, the legacy 3-column header (11 of the 14 `selfplay_probe` CSVs have it) or an incomplete row.
- **Merge notes.** U3's unclamped `arena_concurrency` restore and U5's promotion-set resolver were carried into U4's `applyGuiSession`. `BuildNetworkRefusalTests` (U3) observed trainer drops through `onDropTrainer`, which U4 removed; it now plants fed counts that dropping the trainer resets and checks them unchanged (same expectation).
- **Docs.** CLAUDE.md: log tags (`[ARCH] size guidance`, `[REPLAY]/[VS-UCI] refused:`, `device` gap), the resume block's new home, run-hold release, declaration-derived caps, seed digits only, GUI resume seed behavior, corpus replay resume refusals and the reworded determinism claim, champion-file lineage, consistent-cut and `AutoTrainTermination` invariants, the `seLowVel` p90 reference, size guidance.

## 2026-10-03 10:56 CDT — Removing a block group no longer crashes Build New Model (`c9f5b17c`)

- **Fix.** Removing any block group in Build New Model trapped the app in `BuildNewModelModel.position(of:)`. SwiftUI draws a removed group's row once more after its draft has left the model, and the init-options row (P7, `67f5ef09`) looked up its position on every draw through the lookup that treats a missing draft as a defect. The row now reads `positionInTower(of:)`, which is nil for a removed draft, and draws nothing then; move, duplicate and remove keep the strict lookup, since they come from buttons on rows that are on screen.
- **Test.** `BuildNewModelGroupRemovalRenderTests` hosts the real screen in a window (through a new `BuildNewModelView(model:onBuild:onCancel:)` init), removes the first, middle or last of three groups and lets it redraw. It traps with the app's fatal error before the fix and passes after.
- **Validation runs (FINDING).** `ReplayBuffer.sample()` in a Release build is faster with the seeded, age-ordered draws than with the system generator (median 4.00 → 2.78 ms per 4096 batch at the trainer defaults); Build New Model's Neutral init screens checked in light and dark. Details in the determinism plan's seventh pass.
- **`parameters.json`** at the repository root regenerated from the current defaults (it predated seven parameters).

## 2026-10-03 01:55 CDT — Segment-indexed step-file names; legal-mass-collapse detector persisted (`fc8eb2fa`, `132d9e70`)

- **Step files carry the segment index** (`fc8eb2fa`, determinism plan C1 #26). An exact resume of a recorded run writes `<stem>-replay-seg<k>-step<N>` (`-vsuci-seg<k>-step<N>`, or `<stem>-seg<k>-step<N>` for a stem without a tag marker), `k` its lineage segment index, so a resumed segment can keep its `--out-model` stem. Segment 0, a fresh run, a branch and a resume of an unrecorded file write no marker, so every existing name is unchanged. `LineageTracker.segmentIndex(exactResumeOf:)` is the one rule, shared by the lineage record and `EnumeratedCheckpointNaming`; `TrainerOutputFileGuard` refuses only reachable step files at the run's own segment index.
- **`experiments/probe_loop.sh` `PROBE_SEGMENT`** selects a resumed segment's `-replay-seg<k>-step<N>` files (default 0, the old names). Probe loops already running keep their behavior. The tracker finds a lineage-recorded segment's files by `segment_id` in their headers; the `enum_stem` / `discover-stems` globs remain for runs before lineage.
- **The legal-mass-collapse detector survives a save** (`132d9e70`, C1 #20). Its probe window and grace progress move from closure state in the training task to `LegalMassCollapseDetectorBox`, held by `SessionController` like the diversity tracker. Session saves record `legal_mass_collapse_detector` `{legal_mass_window, grace_elapsed_sec}`; a resume restores it and logs `[RESUME] legal-mass collapse detector: …` (or that it starts fresh when the session did not record it). Grace is carried as time used and re-anchored at the first observed SGD step, so buffer refill spends none. Older sessions decode without the field.
- Tests: `SegmentIndexedCheckpointNamingTests` (5), `LegalMassCollapseDetectorStateTests` (4); existing call sites pass `segmentIndex: 0`.

## 2026-10-03 CDT — Last-save rule shared by both CLI runners; sessions_summary.py fixed (`e6254573`, `4a04d17b`)

- **A failed final or abort save fails corpus replay** (`e6254573`), as it already did train-vs-UCI: the last save is the run's only record of its end state and has no next attempt. Both runners call `TrainerSaveFailureStreak.requireLastSaveSucceeded` (throws `LastSaveFailedError`); train-vs-UCI's own error case is gone. No `results.json` is written. Tests: `FinalTrainerSaveFailureTests` (the real replay loop writing into a read-only folder; both cases exited cleanly before), `TrainerSaveFailureStreakTests`.
- **`scripts/sessions_summary.py` reads `session.json`** (`4a04d17b`); it had read a `metadata.json` no session folder holds, so every row was `?` / `NO_METADATA`. It shows trigger (from the folder name, checked against the session ID), trainer → champion, steps, training hours, games, arenas / promotions, base-2 size, the replay buffer checked against the folder (`MISSING` / `UNLISTED`), and from format v2 the lineage record, validated by `dcm_lineage.validated_record` (factored out of `lineage_of`). Unreadable folders are listed with the reason (exit 1). Tests: `test_sessions_summary.py` (10).

## 2026-10-03 CDT — Train-vs-UCI saves session folders (`943f69e4`, `7a8dce34`, `841afe91`)

- **Session folders replace the rolling file.** `--train-vs-uci` saves `.dcmsession` folders through the GUI's `CheckpointManager.saveSession`, each a new folder tagged `vsuci-periodic` (`periodic_autosave_interval_sec`), `vsuci-final` or `vsuci-abort`, in `--out-session-dir` (default `Sessions/`). `trainer.safetensors` is the complete trainer state; `champion.safetensors` is the play network synced from the trainer; `session.json` carries lineage `path_kind` `vsuci`. The `[VS-UCI] session saves: …` launch line states folder, cadence and buffer choice.
- **`--save-replay-buffer`** includes `replay_buffer.bin` (D-8; omitted by default). An exact resume from such a session restores the buffer; any other exact resume needs `--accept-inexact buffer`.
- **`--start-model`** takes a model file or a session folder. **`--out-model` / `--overwrite-out-model` are refused** with `--train-vs-uci`; a rolling file from an earlier build is still accepted as a model file.
- **Step files unchanged:** `--enumerate-checkpoints` writes `<stem>-vsuci-step<N>`; new `--checkpoint-stem` names the stem.
- The GUI refuses to load a train-vs-UCI session; the tags keep them out of the retention pool; the CLI never moves `LastSessionPointer`.
- Disk full inside a session save is recognized (it was missed when wrapped in `CheckpointManagerError` / `ReplayBuffer.PersistenceError`). A failed final or abort session save fails the run.
- **Fix: `session.json` dropped the LR cycle's decay envelope on decode** (`943f69e4`), so `saveSession`'s round-trip check failed every save made under a decaying envelope — the parameter defaults since the envelope landed. Decode now re-attaches the saved envelope.
- Tools: `dcm_lineage.model_paths` / `display_name` read session folders; `vsuci.py --derive-registry` takes several folders (e.g. `Models/` and `Sessions/`); `selfplay.py` uses the shared scan. Docs: `UCI.md` "Output: session folders", `CLAUDE.md`, ROADMAP note, autotrain skill.
- Tests: `TrainVsUciSessionTests` (8), `SessionCycleEnvelopeRoundTripTests` (2), dashboard `SessionFolderTests` (3).

## 2026-10-03 CDT — Behavior fingerprint recipe 3; resume harness independent of saved settings

- **Recipe 3.** The fingerprint's sampler draws add the per-game cap, the draw cap and the length tilt — at the parameters' values as of this recipe and with every cap binding — which recipe 2 never ran. Corpus replay and train-vs-UCI now sample under those constraints, so a file fingerprinted under recipe 2 resumes with a `build` gap instead of counting as exact.
- **`TrainingParametersSnapshot.declaredDefaults(overriding:)`.** A snapshot of every parameter at its declared default plus validated overrides, independent of saved settings.
- **`ResumeEquivalenceTests`** builds its run parameters from it (declared defaults plus each test's sampling values), no longer from the machine's saved settings. Every assertion is unchanged.
- Tests: `BehaviorFingerprintTests` — a recipe-2 fingerprint is a gap; a per-game-cap, draw-cap or length-target change alters the sampler draws; the recipe pin moves to 3. `SamplingConstraintsBuilderTests` — the declared-defaults snapshot ignores live settings and refuses bad overrides.

## 2026-10-03 CDT — Init-neutral options, architecture format v8 (`67f5ef09`, `0ad20466`)

- **Six new architecture fields** (determinism plan P7; B2, B2.1; D-4). Each one starts a part of the network as a no-op:
  - Per block group:
    - `se_gamma_bias_init`: the SE gate bias. Standard 0; neutral `ln 9`, a gate of 0.9.
    - `branch_output_init`: `standard` | `zero_last_bn_gamma`. Zero γ on the BN after the last conv; post-activation groups only.
    - `skip_projection_init`: `he` | `identity_like`. Only on groups with a width-transition projection.
  - On the heads:
    - `policy_head_final_init` and `value_head_final_init`: `he` | `zero`. A zero policy final gives a uniform policy at step 0; a zero value final gives the head's prior.
    - `value_head_draw_prior`: standard 0.75, the `[0, ln 6, 0]` bias every model had before this field; W/D/L heads only.
- **Format v8 requires these fields.** An older file resolves each one to its standard value and logs it once as `[ARCH] legacy …`; so does a file in the pre-block-groups uniform-tower form, whatever version its carrier states. A v8 file that lacks one fails to load. `validate()` refuses an option on a layer that does not exist.
- **Existing models build bit-identically.** At the standard values every summary is byte-identical to before. A summary line and the diagram show only the options that are not standard.
- **Build New Model.**
  - Each option has a field, shown where its layer exists.
  - A field that differs from the standard init gets an accent tint and a ◆ glyph, plus a tooltip giving its step-0 effect.
  - **Neutral init** and **Standard init** buttons apply the two sets. Both call `NetworkArchitecture.withNeutralInit` / `withStandardInit`, the only definition of either set. Neutral leaves the draw prior alone; Standard resets it.
  - The diagram marks non-standard options the same way.
- **`--derive-model` operations.** `--set-neutral-init all`, plus one `--set-<option>` per option.
  - Each rewrites only its option's tensors, with the graph builder's own values.
  - A move back to `he` re-draws the weights from the tensor's `init/<name>` stream.
  - `--init-seed` now applies to every operation that draws weights (`InitSeedableDeriveOperation`).
- **Graft onto a non-standard target.** A graft onto a target with an identity-like projection or a zeroed head final no longer refuses with "no recorded draw". `per_tensor_init` records those tensors as `identity_like` / `zero`.
- Tests: `InitNeutralOptionsTests` (21). Two test literals changed and need owner approval:
  - `LineageRecordTests` pins the current format version (7 → 8);
  - `SEBetaInitTests.testOperationCatalogDrivesTheCLI` pins the derive flag list (seven flags added).

## 2026-10-03 CDT — Corpus replay and train-vs-UCI sample under the sampling constraints

- **Every training path samples the same way.** Corpus replay and train-vs-UCI now set the replay buffer's batch-composition constraints — `max_plies_from_any_one_game`, `max_draw_percent_per_batch`, `target_sampled_game_length_plies`, `replay_buffer_stratify_by_material` — from their parameter snapshot at run start. Before this, only the GUI applied them; both CLI paths drew every batch uniformly, while their lineage records listed the parameters as if they had applied.
- **One rule.** `ReplayBuffer.SamplingConstraints.fromParameters` builds the constraints for all three paths: the GUI through `fromCurrentParameters()`, the CLI paths through `SamplingConstraints(_ snapshot:)` (carried on `ReplayParams.samplingConstraints`).
- **Visible.** `[REPLAY-HPARAMS]` / `[VS-UCI-HPARAMS]` end with `sampling=(maxPerGame= maxDrawPct= targetLen= stratify= applied=)`; `results.json` gains a top-level `sampling_constraints` object (all three paths, as set at run start); the `[BATCH-STATS]` lines of the CLI paths now show the constraints in force instead of the uniform sampler's.
- **The fed batches change.** The declared defaults are not the uniform sampler (a per-game cap of 10 and a length target of 999), so replay and train-vs-UCI runs on this build draw different batches from earlier builds even at default settings. Runs on either side are not exactly comparable; see `experiments/README.md`.
- **Exact resume.** Constraint-dependent sampling resumes exactly: `ResumeEquivalenceTests` now covers the declared defaults, every constraint binding at once, and material stratification.
- Tests: `SamplingConstraintsBuilderTests` (5); `ResumeEquivalenceTests.testReplaySamplesUnderTheRunsPerGameCap` (failed before this change: replay ignored the cap) and `testAResumeUnderSamplingConstraintsEndsWhereTheUninterruptedRunEnds`.

## 2026-10-03 CDT — The init seed lives only in the lineage record

- A model's init seed and scheme are recorded only as `dcm_lineage.rng.init_seed` /
  `init_scheme`. The flat `init_seed` / `init_scheme` safetensors keys `--new-model`
  wrote alongside the record are gone, from every writer and reader;
  `ModelCheckpointMetadata` no longer carries an init record, and a malformed seed is
  reported as a malformed lineage record. No model or session file on the training Mac
  carried the flat keys, so nothing reads them.
- The legacy `.dcmmodel` writer refuses a file that carries a lineage record, since that
  layout would drop it (and the init seed in it).
- `scripts/resume_equivalence_compare.py` also compares `rng.init_seed` / `init_scheme`.
- Tests: `InitSeedRecordingTests` now asserts the seed through the lineage record.

## 2026-10-03 CDT — Resume-equivalence harness (`334de627`, `acf16048`)

- `ResumeEquivalenceTests` (the exact-resume correctness gate, determinism plan C6/P12) runs the real corpus-replay loop in-process over a synthetic corpus: N+M steps straight through versus N steps, a save and `--resume-exact` for M more. The final files match bit for bit — every tensor, the sampler and dropout stream positions, the dropout Philox state, the feed position and the cumulative totals — and the resumed segment records an exact resume. Also: a resume early in the second epoch (the refeed crosses the wrap), probes on versus off, and a branch from the same save as a negative control. Ungated, about half a minute.
- `CorpusReplayRunner.runReplay` and `ReplayAbortFlag` are internal so the test can run the loop without a process exit.
- `scripts/resume_equivalence.sh` + `resume_equivalence_compare.py`: the same comparison through the shipped binary on a real corpus (`--dry-run` prints the commands). Trains on the GPU; run it when nothing else is training.
- Noted: corpus replay never applies the replay buffer's sampling constraints (draw cap, material stratification, length tilt); they are GUI-only.

## 2026-10-03 CDT — `--derive-model --graft-to`: graft a model onto another architecture (`dd756a25`)

- **Graft.** `--derive-model --from <model> --graft-to <preset | arch.json> [--graft-map …] [--init-seed …] --out <file>` makes a model of the target architecture: target tensors whose name and shape match a source tensor are copied bit-exact; the rest get a fresh mint's values under the init seed (new BN layers keep identity running statistics, not recalibrated); unmatched source tensors are dropped and listed. The only layout-changing derive; not combined with the in-place operations.
- **`--graft-map`** renames source tensors (exact names, or prefixes ending in `.` to move a block) or drops one (`old=`). A same-named tensor of another shape is refused unless dropped explicitly.
- **Trained sources are allowed.** The output claims no `training_step` (the source's is recorded as `source_training_step`) and lists every initialized tensor.
- **Derivation record.** Graft records add `copied_tensors`, `dropped_tensors`, `init_seed`, `init_rule_version` and `per_tensor_init`; other operations' records omit them, so existing histories are unchanged. The graph builder now records each drawn tensor's distribution (`ChessNetwork.randomTensorRoles`).
- Tests: `GraftDeriveTests` (10).

## 2026-10-02 CDT — Behavior fingerprint trains the checkpoint's own architecture (`662c1506`)

- **Fingerprint recipe 2.** The training part builds the checkpoint's own architecture (block groups, SE, ReZero, activations, heads, encoding, compute type) from a fixed init seed and hashes one dropout SGD step's losses, weights and velocity. Before, it used a fixed tiny network, so a change in a block type that network lacked went undetected.
  - Recipe-1 fingerprints never match recipe 2.
  - Cost on the default preset (8.45M parameters): about 2.3–2.5 s, once per process per architecture.

## 2026-10-02 CDT — A rebuild is a resume gap only when it changes what the run computes (`d0189244`, `10a7fe54`)

- **Behavior fingerprint.** Every trainer-state save records `rng.behavior_fingerprint` (recipe 1): the SHA-256 of a fixed micro-computation covering board encoding, seeded replay-buffer draws (uniform, stratified, length-tilted), Dirichlet-noised move sampling, MPSGraph's dropout Philox derivation, and one dropout SGD step of a fixed tiny network with the checkpoint's numerics, hashed bit for bit. A resume under another build or OS recomputes it (about 0.45 s, once per process):
  - a match logs `[RESUME] build changed (old → new), behavior fingerprint matches` and is not a gap;
  - a different fingerprint, a checkpoint without one, or another recipe is the `build` / `os` gap as before.
- Removed `PolicyTailPrecisionResume.exactResumeDecision` / `guiNotExactLine` and their four tests; the `policy_tail` gap replaced them.

## 2026-10-02 CDT — Session saves leave the replay buffer out unless asked; resumes carry more of the run (`3998b39b`, `4514ea6a`, `ea84fe9d`, `cdf1d7ee`, `cbe72cf8`, `af9df2cd`, `6192246b`)

- **Replay buffer only when asked (D-8, GUI).** New parameter `session_save_include_replay_buffer` (default off; Sessions tab "Include replay buffer", with the full buffer's size) governs the periodic, post-promotion, Promote Trainee Now and SIGUSR2 saves. File ▸ Save Session opens a sheet whose "Include replay buffer" checkbox starts from it. Every `[CHECKPOINT] Saved session` line ends `buffer=included replay=a/b` or `buffer=omitted`. A resume without a buffer refills from new games and reports `NOT EXACT: buffer`.
- **One resume verdict.** The `[RESUME]` line, the `--resume-exact` refusal and the `[RUN]` line's "not exact" list all come from the same decision and list the gaps the same way.
- **The init seed is in the lineage record.** `rng.init_seed` / `init_scheme` are set on a run that drew its starting weights (`--new-model`, a GUI-built champion, a fresh corpus-replay or train-vs-UCI model) and carried across its exact resumes. The dashboards' lineage reader accepts schema 2.
- **Train-vs-UCI resume keeps each opponent's colour alternation** (`rng.streams.opponent_game_indices`).
- **Dropped in-flight games are logged** at every self-play pause and on each session save.
- **A not-exact GUI resume shows in the status bar** (`resumed not exact: <gaps>`).
- **Session saves carry the self-play diversity window and the alarm streak counters**, and a resume continues them.
- Tests: `GuiResumeGapsTests`, `SessionSaveReplayBufferTests`, `SelfPlayPauseDropTests`, `RunObservabilityResumeTests`, and additions to `ExactResumeCompletionTests`. `test_registry_size` 84 → 85.

## 2026-10-02 CDT — A resume continues the run's random streams and says exactly what it did not restore (`dc74df3b`, `d962a239`, `dc2a0a40`, `9b2f575f`)

- **One verdict per resume** (determinism plan P9). Every resume logs `[RESUME] EXACT` or `[RESUME] NOT EXACT: <tokens>`. The tokens are `rng_sampler`, `dropout_state`, `feed_carry`, `buffer`, `serials`, `clocks`, `params`, `lineage`, `build`, `os` and `policy_tail`, and the new segment records them as its `not_exact_items`.
- **`--resume-exact` now refuses an inexact resume** (corpus replay and train-vs-UCI) unless `--accept-inexact <comma list>` names every gap.
  - Train-vs-UCI never saves its buffer, so it always needs `buffer`.
  - Any rebuild between save and resume needs `build`.
  - A GUI resume reports the verdict and never refuses.
- **The run's seed and streams survive a resume.** The lineage record (schema 2; schema-1 records are refused) saves:
  - the master seed and stream derivation;
  - the replay buffer's sampler state;
  - the trainer's dropout-stream position;
  - the next self-play game serial and the arena count.

  A resume continues them: `[RUN] seed=… mode=resumed(<origin>)`. A `--seed` naming a different seed is refused.
- **GUI resume no longer reseeds the dropout generator** over the restored Philox state.
- **GUI resume restores the arena clock.** `session.json` records `arena_seconds_since_last_arena`, so the next automatic arena comes due when it would have in the saved run. A `-promote` save records 0, because its arena has just finished.
- **Corpus replay resume:**
  - It resumes the feed phase exactly. `fed.corpus` records `feed_ahead_positions` and `feed_per_step`.
  - It verifies the corpus: `fed.corpus.shard_sha256` holds each shard's sealed SHA-256, and a mismatch always refuses.
  - The buffer refill window may now span the previous epoch.
- **Replay buffer:** stratified draws pick the k-th oldest resident of the chosen material bucket. Before, the pick depended on swap-remove array order, so a refilled buffer drew differently from the uninterrupted one.
- **Tests:** `ReplayBufferResumeEquivalenceTests`, `ExactResumeCompletionTests`. Existing lineage and resume tests were updated for the new record fields.

## 2026-10-02 CDT — One `[RUN]` provenance line per run; lineage in results.json; derivation history survives training (`e438d326`)

- **`[RUN]` line** (determinism plan D4). Every run path — GUI Play-and-Train / `--train` (at every start), `--replay-corpus`, `--train-vs-uci`, `--derive-model`, `--uci` — logs one `[RUN]` line at start through one formatter (`RunProvenanceLine`): path, lineage run ID and segment, how the segment began and from which file (`sha=` first 12 hex), build/git/dirty, device/VM/OS, the run seed, the parameter snapshot hash, the starting `cum_step` / `cum_games` / `cum_train_sec` (`unrecorded` where unknown) and the redacted argv. It replaces the seed-only `[RUN] seed=…` line, whose fields it carries; the seed's `[PARAM]` notes still precede it, and a continue after Stop's `continuing seed=…` line is now tagged `[RUN-SEED]`.
- **`results.json` lineage** (D5). CLI runs record the lineage of their last save (`lineage`: the record minus `segments` and `derivation_history`, plus `checkpoint_sha256` of the saved file); GUI `--train` records the run's record at its last stats tick, without a file hash. Every stats row gains `cum_trainer_step`, `cum_train_step_sec` and `cum_games` (left out where unrecorded).
- **`derivation_history` carried forward** (B4). It is now a field of the lineage record, carried verbatim by every training save of a derived line (and by Save Champion of a loaded model); only `--derive-model` appends. The flat `derivation_history` metadata key is written as its mirror (only when non-empty, as before), so a derived model keeps its history through training. A file written before lineage still states its history with the flat key.
- Tests: new `LineageProvenanceTests` (derive → train → save → resume → derive keeps one growing history; the flat key of a pre-lineage file; a record missing `derivation_history` refused; the `[RUN]` line's fields, including unrecorded and absent values and the `--uci` form; `results.json` lineage and per-row totals). Edited call sites (new required arguments, assertions unchanged): `LineageRecordTests`, `LineageTestSupport`, `CliTrainingRecorderTests`, `CliTrainingRecorderUnmeasuredStatsTests`.

## 2026-10-02 CDT — Seeded per-tensor weight initialization (determinism plan P5)

- **Every random weight is a function of `(init seed, tensor name)`.** `WeightInitScheme` (`dcm-init-1`) draws each conv / FC weight from its own stream, `init/<safetensors name>` under the model's init seed, through `DCMRandom.nextStandardNormalPair` — Box–Muller on a fixed grid with our own `log` / `cos` (`DCMNormalMath`, plain IEEE `+ − × ÷ √` only) instead of vForce / libm, so a seed gives bit-identical weights on every chip and OS. Values are drawn row-major in the on-disk layout and scaled in fp32 (He / Glorot from the tensor's own fans); bf16 storage holds their rounding. Two architectures that share a tensor (same name and shape) get the same values for it; adding a block changes nothing that already existed.
- **The graph builder initializes by plan name and is checked against the plan** (`TensorInitializer`): every name must be in `weightTensorPlan()` with the same shape, none twice, and every conv / FC weight must be covered.
- **Networks that receive loaded weights draw nothing** (`WeightInitialization.overwrittenByLoad`, `ChessMPSNetwork(.overwrittenByLoad)`): model and session loads, inference mirrors, arena / probe networks, UCI, the checkpoint verifier, the BN-calibration sibling, and trainers about to load. Such a network refuses to evaluate, export, compute statistics or train until `loadWeights` has run (`ChessNetworkError.weightsNotLoaded`), so a missing load is an error instead of silently random weights.
- **Fresh mints are reproducible and record their seed.** `--new-model --init-seed <u64>` (or a drawn seed) mints the same tensors on every machine; the seed and scheme are logged and written as `init_seed` / `init_scheme` safetensors metadata. Build New Model has an optional **Init seed** field (empty = drawn, shown in the status and the `[BUTTON]` log line). The BN-calibration warmup game is walked from the mint's `init.bn_calibration` stream. Fresh corpus-replay and train-vs-UCI runs (no start model) log their drawn seed.
- **`--derive-model --set-se-beta-init glorot`** re-draws β with the same per-tensor stream under `--init-seed` (or a drawn seed), recorded in `derivation_history`.
- `scripts/init_reproducibility.sh` mints a fixed set of seeds × presets and prints tensor-data hashes for comparing machines.
- **Fresh corpus-replay and train-vs-UCI models take their init seed from the run seed** (`childSeed(master, "init")`), so `--seed` reproduces their weights as well as their BN calibration; logged `init_seed=… init_scheme=… (from run seed …)`.
- **Every constructor says how its weights start:** `initialization` has no default on `ChessNetwork`, `ChessTrainer` or the hyperparameters convenience init.
- **The seed is not in `dcm_lineage` yet:** the record's `rng` block has no init-seed slot, so a `--new-model` file carries it as flat `init_seed` / `init_scheme` keys beside its lineage.
- Tests: `DCMNormalMathTests` (exhaustive over every grid input), `InitSchemeGoldenTests` (goldens from an independent Python implementation), `WeightInitializationTests`, `InitSeedRecordingTests`.

## 2026-10-02 CDT — Every training draw comes from a stream of the run's seed (`86ddc626`, `9f97426a`, `26f4d112`)

- **A run has one master seed.** New parameters `random_seed_mode` (0 = draw a seed at run start, the default; 1 = use `random_seed`) and `random_seed` (a `UInt64`, written to JSON as a decimal string so large seeds survive), on the settings popover's Sessions tab ("Run seed", with this run's seed, Copy and Use). `--seed <n>` overrides both for GUI `--train`, `--replay-corpus` and `--train-vs-uci`. Every run logs `[RUN] seed=… mode=… derivation=v1` and records the seed in `results.json`, so any run — including an unseeded one — can be repeated.
- **Every training-relevant draw is seeded from it** (determinism plan P3): replay-buffer sampling (every path), each self-play, arena and train-vs-UCI game's moves, Dirichlet noise and draw-keep decision (one stream per game, so a game's moves do not depend on how many run beside it), dropout masks, the BN-calibration walk of a fresh network, and the entropy-by-bucket probe's subsample. Interactive play, UCI and the Lichess bot stay system-seeded, explicitly.
- **Session resume does not restore the seed yet** — it draws a new one and says so; the seed will be saved with the game serials it seeds (plan P6/P9). A Stop + continue keeps the run's seed.
- **Parameters files:** one JSON value parser for `parameters.json`, `--parameters` and stored settings; it no longer risks reading a JSON 0/1 as a Bool, or wrapping an unsigned number above `Int.max`.
- Tests: `RunSeedParameterTests`, `SeededStreamDeterminismTests`, `LegalMoveOrderPinTests` (legal-move order pinned for 20 positions — seeded sampling depends on it), `DropoutRunStreamTests`, macro `test_uint64Parameter_withRange`; existing test call sites now pass explicit seeds; `test_registry_size` 82 → 84.

## 2026-10-02 CDT — File lineage: every model file says where its weights came from (architecture format v7)

- **`dcm_lineage`** (determinism plan Part D, phase P6). Every model file written by corpus replay, train-vs-UCI, a GUI session save, Save Champion, `--new-model` or `--derive-model` carries one `LineageRecord` as JSON under `__metadata__["dcm_lineage"]`, with flat mirrors (`lineage_run_id`, `lineage_segment_index`, `cum_trainer_step`, `cum_games_fed`, `cum_train_step_sec`, `git_dirty`) derived from it. `session.json` (format version 2) embeds the same record.
- **Totals are continuous across sessions.** An exact resume continues its parent's run (`lineage_run_id` inherited, `segment_index` +1) and its totals: trainer steps (equal to `trainer_completed_steps` on a trainer-state file — the writer refuses otherwise), games and positions fed, measured trainer-step time and segment wall time. A branch or derive starts a new run and records its parent by `model_id` and `content_sha256`. The newest file summarizes every earlier segment of its run, so the dashboards no longer need hand-entered `cumstep_base` / `elapsed_base_sec`.
- **Nothing is invented.** A total no predecessor recorded is written as JSON `null` (resuming a file written before v7 starts a new run marked `continues_unrecorded_history`, with `lineage` among its `not_exact_items`); a GUI session saved before lineage contributes only its elapsed time, since its game counters restart at every promotion. Files before v7 load as before, their lineage reported unrecorded.
- **Format.** `ArchitectureFormat.currentVersion` 6 → 7 (no new architecture field): a v7 safetensors file without `dcm_lineage` is a load error. Corpus replay writes its corpus position into the record (`fed.corpus`) instead of the `replay_*` / `built_by_*` keys; `--resume-exact` reads the record, and the `replay_*` keys of a file before v7.
- **The dropout Philox state is saved and restored** (`rng.dropout_philox_state`, the P4 state reaching disk). Every trainer-state save records the state captured with the trainer snapshot (corpus replay, train-vs-UCI, GUI session saves, the post-promotion save); `--resume-exact` and GUI session resume restore it, so the resumed masks continue the saved run's sequence, and `dropout_state` is a not-exact item only when the parent file holds no state (written before v7). A promotion now rewinds the trainer's dropout state together with its weights, velocity and clock to the arena-start snapshot, so the live trainer and the `-promote` save agree.
- **Also recorded:** the full training-parameter snapshot (and its SHA-256), build, argv (secret option values redacted), device (model, chip, VM flag, OS, GPU), seed mode (`unseeded` until the seeded streams land), and the resume's not-exact items (provisional until the plan's `ResumeGap`).
- Tests: `LineageRecordTests` (record round trip and strictness, file carriage and mirrors, v7-without-lineage refusal, older-format load, a three-segment exact-resume chain whose totals equal the uninterrupted sums plus a branch, legacy-parent and legacy-session resumes, corpus resume point from the record and from legacy keys, derived models, session.json v2). Existing tests that write model files or current-version sessions now pass a lineage record (`LineageTestSupport`).

## 2026-10-02 CDT — Replay buffer: process-independent hashes, age-ordered draws (`efcf3a75`, `e6a3221e`)

- **Board hashes are the same in every process** (determinism plan O16, a bug fix). `ReplayBuffer.hashBoard` used Swift's `Hasher`, keyed randomly per process, and the per-slot hashes are saved with the buffer and restored as they are — so after a resume a position already in the buffer and the same position inserted again counted under two keys (duplicate counts, `uniquePositionCount`, `[BATCH-STATS]` duplicate figures). The hash is now SplitMix64 folded over the board's little-endian 8-byte words from a fixed key, pinned by goldens from an independent implementation. Observability only: the hashes never fed a draw or a loss.
- **Buffer file format v8** (layout unchanged). A v7 `replay_buffer.bin` still loads; every restored slot's hash is recomputed from its stored board and the load logs `[RESUME] recomputed N position hashes (legacy buffer, format v7)`.
- **Uniform minibatch draws pick a logical, age-ordered index** (plan O7b) and map it to a ring slot, so which positions a sequence of draws selects depends on the buffer's contents in age order, not on the ring's write pointer. Distribution unchanged.
- **The length-tilt β is solved in a fixed order.** It summed the length histogram in `Dictionary` order, which Swift randomizes per process, so β — which decides the tilted draw's acceptances — could differ in its last bits between two runs of the same corpus replay. Now ascending length order.
- Tests: `ReplayBufferStableBoardHashTests` (committed first; 11 failures on the old code), `ReplayBufferSamplingOrderTests`.

## 2026-10-02 CDT — Config D removed

- The experimental `--bf16-cast-in-forward` mode ("config D": fp32-stored weight and BN variables cast to bf16 in the forward pass, optimizer on the fp32 path with no master/working pair) is gone — decision D-10 in `documentation/plans-active/DETERMINISM_RESUME_LINEAGE_PLAN.md`, issue #9. Passing the flag is now an unknown-argument error. Removed: the flag parsing, the GUI trainer wiring, `TrainerHyperparameters`/`ChessTrainer` parameters, and in `ChessNetwork` `bf16CastInForward`, `bf16CastActive`, `weightStorageDataType` and `castWeightForForward`. Every variable is created in the compute dtype; batch norm widens its parameters only where it normalizes in a different dtype (the policy pre-block in the fp32 head tail), exactly as before.
- The standard path is unchanged bit for bit: new `StandardPathForwardPinTests` pins forward-pass output fingerprints (bf16 mixed and fp32 head tails, fp32) recorded from the build before the removal.
- Tests: the config-D case in `HeadNumericsTailTests` (now `testHeadOutputsAreFP32UnderTrainingMode`) and the config-D sweeps in `MacOS27NaNIsolationTests` were removed, as the decision approved; the production-config sweep there lost its now-meaningless config-D switch.

## 2026-10-02 CDT — Headless runs check their outputs before training

- **`--output` never silently replaces an earlier run's results.** GUI `--train`, `--replay-corpus` and `--train-vs-uci` check the destination at launch (`CliResultsOutput.preflight`): the folder must exist and be writable, a folder or link at the path is refused, and an existing file is refused unless the new `--overwrite-output` flag is passed — and then only that very file is replaced. If something appears at, or replaces, the destination during the run, it is left untouched and the results go to `<name>-2.<ext>` (…) with an `[ALARM]`. `CliTrainingRecorder.writeJSON(to:)` is now a regular-file-only replace through `FileSafety`.
- **Output names must fit a staged save.** `FileSafety.requireStageableDestination`: the rolling `--out-model` name and, with `--enumerate-checkpoints`, the longest step-file name the run could write must leave room for the staging copy's name. Before, a long name passed every check and then every save failed with `ENAMETOOLONG`, as a warning, for the whole run.
- **Repeated save failures halt.** In corpus replay and train-vs-UCI, a non-disk-full save failure is still a warning the first time, but the same kind of save (rolling file, or enumerated copies) failing again at its next attempt stops the run (`TrainerSaveFailureStreak`).
- **GPU capture.** `--gpu-capture-step` / `--gpu-capture-out` are validated at launch (step within `--training-step-limit`, writable folder, nothing at the trace path). A capture that cannot start at its step no longer skips the final save: the run stops before that step, saves (`capture-failed`), then fails. A run that ends before the capture step warns.
- **Damaged headers.** A negative `training_step` in the `--out-model` or `--start-model` header is refused (it could overflow the step arithmetic and trap).
- **Resume pointer.** An unreadable resume pointer (`LastSessionPointer.stored(in:)` throws) aborts the automatic-save sweep with `[PRUNE-ERR]` instead of pruning with the resume target unprotected. (Pruning is forced off in this build; this protects it once lifted.)
- Tests: `ReplayRunnerPreflightTests`, `PruneUnreadableResumePointerTests`, `CliResultsOutputTests`.

## 2026-10-02 CDT — UCI engine: the GUI decides draws

- When DCM is the engine (`--uci`), a `position … moves` list is replayed without DCM's own draw rules, so a game continued past an unclaimed threefold or fifty-move point is followed in full. Before, the list stopped at that point and the next `go` answered for that earlier position, where its move could be illegal in the real game.
- A `position` that cannot be applied (bad token or FEN, illegal move, a move after mate) is rejected whole: `info string position rejected: …` at once, and `bestmove 0000` with an `info string` for every `go` until the next valid `position` or `ucinewgame`. `--train-vs-uci`, where DCM runs the game, keeps its own draw rules. Docs: `documentation/UCI.md`. Tests: `UCIPositionTests`.

## 2026-10-02 CDT — Corpus replay no longer drops games played past an unclaimed draw

- `CorpusReplayFeeder` replayed each recorded game through DCM's own draw adjudication. A game the players continued past an unclaimed threefold repetition (legal on Lichess) made the next move throw, and the whole game was discarded with no log line or count. Measured on the corpora: 0.045% of `w3aA5b` games (0.070% of plies) and 0.32% of elite games (0.34% of plies), all at a threefold, about 72–87% of them draws.
- The feeder now replays with `.serverAuthoritative` adjudication: the recorded game is the authority on how it ends, and its recorded result remains the only source of value targets. A game is still rejected for an illegal move or any move after checkmate or stalemate — now reported per game as `[REPLAY-ERR] epoch=E game=G rejected at ply N: <error>`, never dropped silently.
- `feed` returns a typed `CorpusReplayFeedOutcome`; one `CorpusReplayFeedTally` counts every consumed game at all three feed sites. `rejected=` / `skipped=` follow `games=` on the pre-fill, step and done lines (`games=` still counts every consumed game, so the `games_fed` axis keeps its meaning).
- The fed stream differs from earlier builds (see `experiments/README.md`). Plane 19 ("occurred twice before") now fires — rarely — in corpus-replay samples; docs updated (`BoardEncoder`, CLAUDE.md, issue #10).
- Tests: new `CorpusReplayFeederTests` (a game past an unclaimed threefold is fed whole with exactly one plane-19 position and the recorded result's signs; a game with no draw condition feeds byte-identical positions to an adjudicating replay; post-mate and illegal games are rejected; outcome and tally).

## 2026-10-02 CDT — File safety: probe outputs, empty logs, corpus shard locks (`b608969`, `78abe35d`, `6bee483a`)

- `--probe-model` (`b608969`): `--probe-out` / `--probe-positions-out` may never name a probed checkpoint or each other, even with `--probe-out-overwrite`. Before, `--probe-model x --probe-out x --probe-out-overwrite` emptied the checkpoint before reading it. Both outputs are checked before either is created; a refusal removes only an output this run created. A failed or unencodable `--probe-out` write ends the run (exit 68). A checkpoint whose results hold NaN or infinity is reported as a failed checkpoint instead of aborting the process (`JSONSerialization` raises an uncatchable exception on them). A sweep with failed checkpoints exits 69 after finishing. `--arch-sweep-out` write failures end the sweep (exit 56).
- `FileSafety.mayNameTheSameFile` is now the one same-file check, replacing the copies in `ParametersFileWriter` and the replay out-model guard. The guard now also refuses a case variant of `--start-model`.
- Session logs (`78abe35d`): the `dcm_log_*.txt` file is created by the first line written, so a CLI run that never logs (a `--probe-model` of a current-format checkpoint) no longer leaves an empty log.
- Corpora (`6bee483a`): every shard writer holds an exclusive `O_EXLOCK` lock on its `.open` shard until it seals or closes it. `--validate-corpus --fix` skips a locked shard (`open-shard-in-use`) and leaves `corpus.json` alone while a writer is active. Before, `--fix` truncated and sealed a live writer's shard, or deleted a header-only live shard right after a rotation, losing every later game. `GameCorpus.open` refuses a corpus with a live writer. Writers from earlier builds take no lock and are not protected: do not run `--fix` on a corpus an older build is recording into.

## 2026-09-30 CDT — SE zero-β init option, architecture format v4, `--derive-model` (#7) (`8926221`)

- New per-block-group `se_beta_init` (`glorot` | `zero`, `BlockGroup.seBetaInit`). With `zero`, the β half of a `scale_and_bias` SE FC2 (weight columns C..2C−1 and bias C..2C−1) is built as exact zeros, so at step 0 the block's SE computes `sigmoid(γ)·x`. The γ half keeps Glorot, and β still gets gradient. `validate()` rejects non-`glorot` values on other SE styles. It appears in the Build New Model per-group editor (shown only for scale+bias), in the summary and diagram (`SE+/4 β0`, and only for zero-β groups, so existing summaries are byte-identical), and in presets. `NetworkWeightAnalyzer`'s expected init L2 accounts for it.
- Format v4 (`Network/ArchitectureFormat.swift`):
  - Safetensors write `dcm_format_version` "4". Presets / `--architecture` files and `architecture.json` gain a top-level `format_version`.
  - Files before v4, or with no marker, resolve a missing `se_beta_init` to `glorot`. This is logged once per load (`[ARCH] legacy file (format v3) <file>: block_groups[i].se_beta_init := glorot`).
  - A v4+ file missing the field is a hard error naming the field, the group and the file. Future versions are rejected.
  - Encoding always writes the field. Legacy files decode to values identical to today's presets (same summary, parameter count and legacy archHash).
  - Loaders (`CheckpointManager` model and session loads, `ModelFileCatalog`, `SessionManifest`, `ArchitecturePresetStore`, `ArchitectureConfig`) pass the file name through for errors and logs.
  - The research `archnorm.py` accepts the field (`norm_arch_md` applies the version gate).
- New `--derive-model --from <model> --set-se-beta-init zero|glorot [--group i]... --out <new.safetensors>` (`Persistence/ModelDerivation.swift`, `App/DeriveModelCLI.swift`):
  - It is an extensible operation catalog (`ModelDerivation.operationKinds`), with `--derive-model --help` generated from it.
  - It copies every tensor bit-exact except the declared β ranges, and verifies that. It refuses shape-changing requests, no-op requests and trainer-state sources.
  - It writes a new ModelID, `parent_model_id`, `notes` and a chained `derivation_history` (operations, rewritten tensors, source SHA-256).
  - Docs: `documentation/deriving-models.md`. Plan: RUNTIME_ARCHITECTURE_CONFIG_PLAN.md §17.
- Tests: new `SEBetaInitTests` covers:
  - zero-β init, mixed groups, and step-0 equivalence to `sigmoid(γ)·x` via an attenuate-only twin
  - that one train step makes β nonzero
  - the v3/unversioned/v4-missing/v4 round-trip/future-version gates for safetensors, presets and `architecture.json`
  - that the identity of existing presets is unchanged
  - derivation bit-exactness, lineage and chained history, and the refusals

## 2026-09-29 CDT — Exact resume in all three runners, τ minimum 0.01, resumed sessions keep their own values (`d15f706`)

- Resume now continues training exactly as if it had never stopped, through one shared path: `ChessTrainer.exportResumeSnapshot()` / `restoreExactly(from:)` (`Training/TrainerResumeState.swift`). It restores the fp32 master weights, the optimizer velocity, the completed-step clock, the warmup length and the LR/momentum cycle with its decay envelope. Warmup does not re-run.
- Bug fixed, corpus replay: `--resume-exact` restarted the trainer clock at 0, so the cycle phase and decay restarted (`phaseOrigin=segment-step-0`). It zeroed velocity and ran a 50-step "momentum-refill" warmup. Checkpoints saved the bf16 working copy, with no velocity. Checkpoints now carry the full trainer state, and `--resume-exact` restores it. The checkpoint's warmup and cycle win over `--parameters`; each difference is logged as `[REPLAY-RESUME] WARNING`. A checkpoint without that state is refused with a message naming what it lacks. `--start-model` without `--resume-exact` is a new branch: fresh clock and zero velocity, stated in the log.
- Bug fixed, train-vs-UCI: had no resume at all. New `--resume-exact` does the same as corpus replay. The replay buffer is not persisted, so it refills from new games.
- Bug fixed, GUI: a session saved after "New Session, keep trainer" recorded the stats box's step count, not the trainer's clock, so resuming rewound the cycle and could re-run warmup. Promotion had the same problem when rewinding the trainer: it used the box count read before the training pause. The trainer file now carries the trainer's own clock, and promotion rewinds to the clock captured under the pause. Trainer files from older sessions have no clock key; they resume on the session step count, as every resume did before.
- Format: trainer-state safetensors (GUI trainer file, CLI rolling and enumerated checkpoints) add `__metadata__` keys `trainer_completed_steps`, `trainer_lr_warmup_steps`, `trainer_lr_momentum_cycle` and `trainer_lr_momentum_cycle_envelope`, plus `opt.*.velocity` tensors. The keys are written only with velocity and rejected without it. `training_step` stays segment-local for the replay tracker. CLI checkpoint files roughly double in size. Every model consumer (Load Model, human play, lichess bot, UCI, probes, feeder nets) loads `networkWeights`, so trainer-state files still load as models.
- Logging: `[REPLAY-CYCLE]` / `[VS-UCI-CYCLE]` now end with `origin=trainerStep N cycleStep M cycleLR=… cycleMom=… (fresh trainer | new branch from X | exact resume of X)`. The periodic `[REPLAY]` / `[VS-UCI]` lines and the save lines append `trainerStep=`.
- τ: the declared minimum of self-play start/target τ and arena start/target τ is 0.01 (was 0.05). The human-play AI τ minimum is 0.01, and its slider step is 0.01. The hidden floors are removed: `max(0.01, …)` / `max(0.0, …)` in the schedule builders, `max(0.05, …)` in `MPSChessPlayer`'s τ override, and `max(0.01, …)` on the replay-ratio target in corpus replay. The self-play τ steppers use the declared range instead of literals.
- Session resume restores the session's own saved values even when they are outside today's declared range, through `TrainingParameters.restoreFromSession`. This is the one intentional exception to single-path validation. Such a value is logged as a `[RESUME-PARAM] WARNING`, held for the run, and never written to app settings. Before, resume either kept the current value (τ, warmup, run knobs) or had the setter silently revert it. A non-positive periodic-autosave interval is the one value still refused, with an ERROR line, because it would crash the autosave controller.
- Tests: new `ExactResumeTests`. `TrainerHyperparametersTests`: the τ rejection cases move from 0.02 (now legal) to 0.005, and the acceptance case moves from 0.05 to the new 0.01 floor.

## 2026-09-29 CDT — One trainer-configuration path and one parameter validator for GUI, corpus replay and train-vs-UCI (`cbc1894`)

- New `TrainerHyperparameters` (resolved from a `TrainingParametersSnapshot`, applied with `apply(to:)`, plus `ChessTrainer(hyperparameters:arch:)`) is the only way parameters reach a trainer. The GUI session (`ensureTrainer`, fresh start, settings popover save), `CorpusReplayRunner` and `TrainVsUciRunner` all use it. `ReplayParams` now carries it instead of a hand-copied subset.
- Bug fixed: corpus replay and train-vs-UCI never set `lrMomentumCycle`, so they trained at the static LR/momentum and ignored `lr_cycle_*`, `momentum_cycle_*`, `momentum_follow*` and the decay envelope. They also never set `batch_stats_interval` or `kl_probe_interval` (KL probes now run in the CLI runners when the parameter asks). The GUI fresh-start path skipped illegal-mass weight, both label-smoothing epsilons and the cycle (they were already set by `ensureTrainer`, so no runtime change there).
- Logging: `[REPLAY-CYCLE]` / `[VS-UCI-CYCLE]` print the resolved schedule once (`lr=off` / `mom=off` = static); `[REPLAY-HPARAMS]` / `[VS-UCI-HPARAMS]` add `batchStats=` / `klProbe=`; the periodic `[REPLAY]` / `[VS-UCI]` lines append `mom=` and, when cycling, `lrCyc[pk=…,tr=…]` (`lr=` already includes the cycle). CLI `results.json` now records the cycle-evaluated `lr_effective_base` / `momentum_effective` and the cycle flags/bounds instead of static values.
- Validation: every writer checks the declared `@TrainingParameter` range through `validateAgainstDeclaration` / `parsedInDeclaredRange`. The training and arena popovers restated ranges as literals that had drifted (self-play τ start/floor accepted ≥0.01, arena τ start/floor accepted (0, 10], against a declared 0.05…5.0; batch size, buffer capacity, prefill and replay-ratio limits also differed); they now use the declarations. The singleton setters reject and revert an out-of-range assignment with a `[PARAM-REJECTED]` log line instead of an `assertionFailure` (Release previously kept the bad value in memory while `UserDefaults` kept the old one). Session resume checks saved τ values and the other range-checked run knobs against the declarations. `TrainingParameters.apply` validates the whole map before assigning anything.
- `TrainingConfigError` is `LocalizedError`, so CLI `--parameters` failures print e.g. "Value 0.02 is out of range for parameter 'self_play_target_tau'" instead of "(DrewsChessMachine.TrainingConfigError error 2.)". Both headless runners share `CliTrainingConfig.loadAndApplyTransiently(path:)`.
- Tests: `TrainerHyperparametersTests`.

## 2026-09-29 CDT — Build New Model: saved presets keep their name as the picker label (`545dbc4`)

- "Save as Preset" wrote the effective display label, which is "Custom" whenever the label field is empty and the fields match no preset, so every such saved preset appeared as "Custom" in the picker. With no explicit label, the preset name is now saved as the label.

## 2026-09-29 CDT — Status chip: spinner spins in place; label no longer truncates (`9abba29`)

- `ChipActivitySpinner` started a `repeatForever` implicit animation from `onAppear`, which also captured the chip's settling layout position, so the arc endlessly slid up into the chip instead of rotating. The angle is now computed from the clock inside a `TimelineView(.animation)`, with no animation transaction.
- `SessionStatusChipView` is `.fixedSize()` with a one-line label, so the status bar can no longer compress "Training" to "Traini…".

## 2026-09-29 CDT — Lichess bot: challenge credit costing corrected (`93265a0`)

- Lichess charges nothing when the challenged player follows DCM (lila `fetchFollows(dest, me)`), not when DCM follows them, so the profile's `following` flag measured the wrong direction. No API reports whether another player follows the token's account, so the extra `GET /api/user/{name}` before a human challenge is gone (one less housekeeping-priority request that could hold a challenge back) and the costs are the worst case, logged as such: bot 1, human 5. `LichessBotChallengeOpponentKind.human` no longer carries a follow flag; existing `challenge-outcomes.json` records still decode.
- Lichess charges credits when a POST passes its per-user challenge limit, before the bot-vs-bot daily limit and the player's challenge preferences are checked, so a bot-daily-limit refusal or another 400 now costs the opponent's credits (worst case; a few 400s are raised before the charge). A 429 and non-400 statuses cost nothing.
- A game starting now resolves a challenge already recorded as `canceled` to `accepted`: DCM infers some cancellations (a cancel answered 400/404, a withdrawal on going offline) and a started game is proof otherwise. Every other outcome is still first-answer-wins.
- The credits line reads `N/200 24 h` (the window is rolling, not the calendar day), and its help text states the worst-case costing.
- Tests: charged refusals, accepted superseding an inferred cancel, decoding an old record with a follow flag; the credit-cost and rolling-window tests follow the corrected costs.

## 2026-09-29 CDT — Lichess bot: outgoing-challenge outcome tracking and challenge credits (`1c26491`)

- Every outgoing challenge attempt is recorded with one outcome: `accepted`, `declined(reason)` (Lichess's keys: generic, later, tooFast, tooSlow, timeControl, rated, casual, standard, variant, noBot, onlyBot; an unknown or missing key is kept as reported), `canceled` (withdrawn, timed out, expired or withdrawn on going offline), `offline` (nothing posted), or `refused` (the POST was refused, so no challenge exists and no credits were spent: 429, 400 bot-vs-bot daily limit, other 400, other HTTP status; Lichess's text is kept). Only the first answer counts for a challenge.
- Challenge credits: bot 1, human DCM doesn't follow 5, followed human 0 (from an authorized profile fetch's `following`; if that is missing or the fetch fails, the non-followed cost is counted and an anomaly is logged). Counted over a rolling 24 h against 200 and a rolling minute against 25.
- The records persist to `LichessBot/challenge-outcomes.json` (same way as `player-notes.json`), loaded at window open and pruned to the last 24 h. Each change writes a `challenge outcome:` line to the protocol log with the credit counts.
- Overview: a line under matchmaking's status (`credits N/200 today  N/25 min  accepted  declined  refused  acceptance %`), and an "Outgoing challenges, last 24 h" card below Record with an aligned monospaced table by outcome, decline reason and refusal kind, and the latest refusal's text.
- Tests: new `LichessBotChallengeOutcomeTests` (classifying POST failures, decline keys, credit costs, first-answer resolution, rolling day/minute windows and their edges with a fixed clock, pruning, file round trip).

## 2026-09-29 CDT — Recheck cleanup; Lichess bot tests use explicit settings (`11241ce`)

- Tests: a new `LichessBotTestSettings.swift` gives each Lichess bot settings section a `testBaseline()` with explicit values (blitz/rapid only, three to thirty minute clocks, two concurrent games with none reserved, champion model source with no file, matchmaking off and casual). Every test that relied on the shipped defaults now builds from these, since `c5542b8` made the defaults the owner's own configuration (all speeds, a file model source, matchmaking on). Tests that pin the shipped defaults themselves still use `LichessBotSettings()`.
- Challenge-queue controller tests set the reserved-human slots, decline cool-down, matchmaking `rated` and `enabled` explicitly where they depend on them; the rating-window test again asserts the explicit absolute lower bound.
- Fixed the session-file doc comments for `resolvedLRMomentumCycle` / `resolvedLRMomentumCycleEnvelope` (the envelope one had been inserted inside the other's comment), dropped a hard-coded count from a resume comment, and corrected `LRMomentumCycle.disabled`'s doc, which claimed to mirror parameter defaults it no longer matches.

## 2026-09-29 CDT — Training: decaying LR cycle envelope; momentum can follow the LR cycle (`0a4792d`)

**Defaults changed; no parameters renamed.** Existing saved values in UserDefaults are kept, so the new defaults only apply where nothing was saved.

- **Decaying envelope.** The LR cycle's peak (`lr_cycle_max`, now the peak's start value) and trough (`lr_cycle_min`, the trough's start value) each decay geometrically to `lr_cycle_peak_end` / `lr_cycle_trough_end` over `lr_cycle_decay_horizon_steps` cycle steps (counted after warmup), then hold there while cycling continues. The LR within a cycle interpolates geometrically between that step's peak and trough. A horizon of 0 is the previous behavior exactly.
- **Momentum follows the LR cycle** (`momentum_follows_lr_cycle`, with momentum cycling on): momentum uses the LR cycle's period and phase, inverted (lowest at the LR peak), with its low/high bounds moving linearly from `momentum_follow_start_low/high` to `momentum_follow_end_low/high` over the same horizon. Off = the separate momentum cycle, unchanged. Needs an active LR cycle; otherwise the static coefficient applies.
- **Defaults:** peak 1e-1 → 1e-4, trough 1e-3 → 1e-6, horizon 1,000,000, period 20,000, LR invert on (start at the peak), follow on, momentum low 0.85 → 0.90, high 0.95 → 0.95.
- One pure function (`LRMomentumCycle.values(forCycleStep:)`) computes LR, momentum and the current peak/trough; the SGD feed, readouts and logs all read it.
- Persistence: the envelope is a separate Optional `lrMomentumCycleEnvelope` in the session file, so older sessions still decode; resuming one logs `(defaulted)` and runs with no decay and no following.
- Visible in `[STATS]` (`lr=…·cyc[pk=…,tr=…]`), `[PARAM]`/`[RESUME-PARAM] lr_momentum_cycle` (plus `lr_momentum_cycle_envelope`), `results.json` (`lr_cycle_peak`, `lr_cycle_trough`, `lr_cycle_decay_horizon_steps`, `momentum_follows_lr_cycle`), and the Cycling tab of the training settings popover (validated).
- Tests: new `LRCycleDecayEnvelopeTests`. `TrainingParametersTests.test_registry_size` updated 70 → 78 for the eight new parameters.

## 2026-09-29 CDT — Lichess bot: challenge alert tones; defaults are now the owner's settings (`c5542b8`)

**The bot's settings format changed (a new Alerts section): after updating, click Reset to Defaults in the bot's Settings once** (no migration, by decision, as before).

- **Alert tones** (Settings ▸ Alerts): one system sound for challenges from bots and one for challenges from humans, each None or any sound in `/System/Library/Sounds` (listed from the folder), with a ▶ preview. Default None for both.
  - Plays for every incoming challenge event as it arrives, whether it is then accepted or declined. Never for our own outgoing challenge echoed back on the event stream.
  - The manager reports each arrival (`challengeArrived`); the controller asks the pure `LichessBotChallengeAlert.soundName` and plays on the main actor. Settings are read live.
  - Test: `LichessBotChallengeAlertTests`.
- **Defaults = the owner's current settings.** Every default in the challenge, play, chat, model, connection, display and matchmaking settings now equals the owner's saved configuration, so Reset to Defaults reproduces it (matchmaking on and rated, model from a file, all speeds except correspondence, and so on).
  - Tests updated where they compare directly against defaults: `LichessBotPolicyTests.testDefaultPostureMatchesThePlan` (allowed speeds), `LichessBotMatchmakingTests.testMatchmakingIsOffByDefaultWithThePlansDefaults` (enabled, time controls, rated, absolute minimum, hourly cap, cool-down) and `testTheAbsoluteBoundsApplyWithoutAnEstablishedRating` (absolute minimum).

## 2026-09-29 00:07 CDT — CLI results.json: record unmeasured diagnostics as nil (`b8a3b38`)

- **Bug (since `91ca615`):** corpus replay and train-vs-UCI runs with `--output` failed to write `results.json` ("the data isn't in the correct format").
  - The cause: the trainer computes its diagnostic values (entropy, played-move probability, value mean and |mean|, W/D/L) only on stats steps and leaves them NaN otherwise, and the runners passed those NaNs into the file. JSON can't encode NaN.
  - The fix: both runners now pass nil ("not measured") on non-stats steps, as they already did for the head mean logits. The illegal-mass term and gradient norm are measured every step and are unchanged.
  - Test: `CliTrainingRecorderUnmeasuredStatsTests`.

## 2026-09-29 00:05 CDT — Lichess bot: challenge queue, matchmaking, finished-game hold (plan §7.3) (`baa32bd`)

Implements `documentation/plans-active/LICHESS_BOT_PLAN.md` §7.3. **The bot's settings gained a Matchmaking section: after updating, click Reset to Defaults in the bot's Settings once** (no migration, by decision, as before).

- **Challenge queue** (`LichessBotChallengeQueue`, owned by `LichessBotController`):
  - The Challenge sheet's Online Bots, Favorites, Online Players, Leaderboard and History tables allow several players to be selected (⌘/⇧-click); "Send N Challenges" queues them with one clock, color and rated setting. One selected player is still sent at once.
  - The queue sends one entry at a time, through `sendChallenge`, whenever a slot is free. A player at the per-opponent limit, offline, or at their bot limit is skipped and stays listed with the reason. Another Lichess refusal drops the entry. A 429, a closed gate or leaving Online stops the queue with the entry kept in its place; it resumes when sending is allowed again.
  - A player already queued, or with a challenge pending, isn't added again.
  - Go Offline and quitting clear the queue; draining only stops it.
  - The Overview lists the queue (opponent, clock, rated or casual, and why it waits or was skipped), with per-entry Cancel and Clear Queue.
- **Matchmaking** (`LichessBotMatchmaking`, `LichessBotMatchmakingRateLimiter`; Settings ▸ Matchmaking, off by default):
  - Fill mode (every free slot, or only when idle), time controls (default 3+2, 5+3), rated, a rating window relative to DCM's established rating at the speed (default −300…+300) with absolute bounds otherwise (default 1000…2200), prefer favorites, a per-hour cap (default 20) and a decline cool-down (default 6 h).
  - Runs only while Online, with no 429 hold, the gate open, and the queue empty. Never uses the slots reserved for humans. Stops at DCM's own bot-games budget.
  - Picks uniformly among online bots that fit every rule: rating window at the chosen speed, not provisional, not blocked, not already playing, challenged or queued, not at its bot limit, not in its decline cool-down, and under the per-opponent daily limit. With "prefer favorites", fitting favorites go first.
  - One send at a time, with a minimum spacing and the per-hour cap. While on, the online-bots list is refreshed on its own cadence at housekeeping priority.
  - Every decline records the bot's cool-down in `player-notes.json` (a new optional key, so existing notes files still load), pruned when expired.
  - **Fill Open Slots** on the Overview runs one pass on demand, even with matchmaking off. The Overview shows matchmaking's state and its challenges this hour.
  - Every pick, skip summary and send goes to the protocol log (`challenge`); each send also writes a `[LICHESS-BOT]` session-log line.
- **Slot accounting:** one count, `committedGameSlots`, for every send decision. An accepted challenge's game now holds its slot while its session is being set up (`LichessBotSessionManager.acceptedAwaitingStartIDs` includes starting sessions), so an automatic send can't take it in that gap.
- **Finished-game hold in the Live tab:** with "First in progress" chosen, the single-game view stays on a game that has just ended for a few seconds (`LichessBotController.finishedGameHold`) before moving to the next live game, instead of jumping the instant it ends. The operator's own pick cancels the hold; the finished game isn't pruned while it is held. The grid is unchanged.
- **Test seam:** `LichessBotControllerServices` supplies the controller's transport and stored token (`live` in the app), so tests run a whole runtime against a scripted Lichess.
- **Tests (new, not yet run):** `LichessBotChallengeQueueTests` (order, duplicates, skip reasons, one at a time, stop on 429 and resume, failure classification), `LichessBotMatchmakingTests` (one test per candidate rule, rating window, uniform and favorites-first picks, reserved human slots, fill modes, per-hour cap and spacing, pass conditions, settings defaults and validation, cool-down persistence), `LichessBotChallengeQueueControllerTests` (N selected with k free slots sends k and queues the rest; a game ending sends the next entry; a decline sends the next and records the cool-down; Go Offline clears the queue and withdraws pending challenges; Fill Open Slots leaves the human slot free; the single view holds a finished game, then moves on).

## 2026-09-28 21:57 CDT — Lichess bot: resend as casual, ruled-out speed warning, deterministic tests (`563fb21`)

- **Resend as Casual.** When a rated challenge is declined with Lichess's `casual` reason ("please send me a casual challenge instead"), the Overview's outcome line offers a button that sends the same challenge again, unrated.
  - Outgoing-challenge outcomes now carry Lichess's decline key (`reasonKey`) alongside its text, and each pending challenge keeps its request.
- **Settings warning for speeds the clock bounds rule out.** A checked speed that no clock inside the clock and increment bounds can have gets an orange warning. For example, with "Clock at least 180 s", every ultraBullet and bullet clock is excluded. Correspondence is always listed when checked, since it has no clock.
  - Lichess's speed-from-clock rule now lives in one place, `LichessBotSpeed.forClock`, and the Challenge sheet uses it.
  - Test: `LichessBotSpeedBoundsTests`.
- **Deterministic tests (approved).** Fixed real-time sleeps in the session, manager, stream-reader and Phase 5 tests are replaced with sentinel lines, manual time, or waiting on ordering. `ChessNetworkValueDistributionTests` builds its networks through the async GCD-bridged factory.
- **Two held-move tests were racing, not the bot.** After the release, they waited for the posted plies to equal exactly `[0, 2]`. The fake server's script answers at once, so the list can already have moved on to ply 4. They now wait for it to start with `[0, 2]`.
- The two decline-outcome assertions now include the reason key.

## 2026-09-28 21:55 CDT — Head numerics fix: fp32 head tails, value-head recentering, centered head losses (head numerics plan Phases 1–2) (`da15920`)

Implements Phases 1 and 2 of `documentation/plans-active/HEAD_NUMERICS_PLAN.md`: stops the bf16 shared-logit offset from rounding away the heads' real differences, removes the offset existing checkpoints carry, and stops it growing.

- **fp32 head tails** (`ChessNetwork.policyHead` / `valueHead`, `widenToHeadTail`):
  - Policy: from the `policy_pre_bn` normalize onward for `intermediate_conv` and `fc_bottleneck`; the final conv alone for `simple_conv`.
  - Value: `fc2` + bias → logits → softmax → scalar, with the `[1, 0, −1]` constant in fp32.
  - Weights keep their stored dtype and are widened in-graph; config D's fp32 variables feed the tail directly (no forward cast).
  - Every head output (`policyOutput`, `valueLogits`, `valueProbs`, `valueOutput`) is fp32 on every build; `policyOutputReadback` / `valueOutputFP32` are gone. All readbacks are raw fp32, and `readFloatsFP32(into:)` now traps on a non-fp32 or wrongly sized tensor. `computeBatchStats` reads each BN's stats by its own dtype.
- **Value-head recentering at decode** (`Persistence/ValueHeadRecentering.swift`):
  - `SafetensorsModelIO.decode` and the legacy `ModelCheckpointFile.decode`, only when `__metadata__` lacks `value_head_centered`, only for `.wdlSoftmax`: each hidden row of `value_wdl_fc2` weights loses its class mean, the bias loses its mean, and a trainer file's matching velocities are recentered too. Softmax is unchanged.
  - Every save writes the marker (safetensors, and the test-only legacy writer), so new files round-trip bit-exactly and post-save verification is unaffected.
  - Loaders log what was removed under `[NUMERICS]`; the Lichess bot's generation info records `valueHeadRecenteredOnLoad` for file sources. A `[NUMERICS]` line after the launch banner marks builds carrying the fix, for chart annotation.
- **Training** (`ChessTrainer.buildTrainingOps`, `Training/HeadLossGraph.swift`):
  - The whole loss path runs in fp32: targets, masks, z / vBaseline / legalMask feeds, advantage (the value baseline stays fp32 through to it), every loss and diagnostic reduction, and every scalar feed (both ε included). All trainer scalars are read back as fp32.
  - Policy and value targets are renormalized to sum to exactly 1. A single-legal-move position gets zero complement weight instead of a target summing to ε.
  - The policy logits are mean-centered over all 4864 cells once, before masking; the W/D/L logits are centered over 3 (the scalar-tanh head is not). The shared direction now gets exactly zero gradient.
  - `pLogitAbsMax` still reads the raw logits. New per-head pre-centering mean logit: `pLogitMean` / `vLogitMean` on `[STATS]`, `[STATS] arena-start`, `[REPLAY]`, `[VS-UCI]`, and `policy_logit_mean` / `value_logit_mean` in `results.json`.
- **Tests (new, not yet run):** `ValueHeadRecenteringTests` (recentering math, softmax unchanged, velocity, marker written and honored, bit-exact round trips, loader path), `HeadLossGraphTests` (targets sum to 1, the |legal| = 1 complement, zero shared-direction gradient under centering), `HeadNumericsTailTests` (fp32 head outputs for every dtype / policy style / config D, fp32 value readback, zero shared-direction bias gradients in the real training graph, scalar-tanh not centered).
- **Expected to move** (identical weights, changed numerics; owner approval needed to update): `ChessNetworkValueDistributionTests`, `PolicyHeadCorrectnessTests`, `FP16ComputePathTests`, `DropoutGraphWiringTests.testValueBaselineIsDropoutFree`, `RepPlaneProbeTests`, `MomentumOptimizerTests`, `CheckpointManagerSafetensorsTests`, `BlockGroupArchitectureTests`, `LegacyDcmmodelLoadTests` (historical files are now recentered on load), and the Σpolicy checksum in `MacOS27NaNIsolationTests`.
- **Behavior changes, not bugs:** top-move tie breaking (tactical-probe pElo, `top1Legal`, τ≈0 play, the bot's move order), and W/D/L threshold decisions (self-play draw-watch, the bot's resign/draw rules). Probe trends will show a one-time step.

## 2026-09-28 20:13 CDT — Numerics audit: head numerics plan Phase 0 (`2194f1d`)

The before/after gauge for `documentation/plans-active/HEAD_NUMERICS_PLAN.md`. It measures how well a network's numbers fit fp32, bf16 and fp16, before any fix lands.

- **Static checks** (`Network/NumericsAudit.swift`), weights only:
  - **Per tensor, for each format:**
    - overflow headroom
    - the fraction of values below the normal range, and the fraction that round to zero
    - rounding error against the tensor's spread. For normalization scales, variances and the ReZero scalar this is reported but doesn't set a verdict.
  - **Head shared offset:** each head's final layer (value `fc2`; policy `policy_conv` / `policy_fc`) is measured as its mean-row norm over the per-output residual, relative to what random init gives, plus the drift of its bias mean from init.
  - **BatchNorm running stats:** the largest |mean| / std per layer, and variances below each format's normal range.
  - **ReZero:** whether tanh(α/C) rounds to exactly 1 in each format. It's reported, not flagged.
  - **fp32 masters against the working weights:** trainer only, and only while training is stopped.
- **Dynamic checks** (`NumericsAudit+Dynamic.swift`). The same weights are built as fp32, bf16 and fp16 audit networks and run over a fixed position set, with fp32 as the reference.
  - **Positions:**
    - the start position
    - a seeded corpus-shard sample, when one is given
    - every ply of the Lichess bot's filed games, capped; unreadable games are skipped and listed
  - **Value head:** ties, cross-entropy against game results, mean |Δ(p_win − p_loss)|, argmax changes, the shared-logit distribution, and the start-position W/D/L.
  - **Policy head:** KL over legal moves, top-1 changes, top-2 ties, and the legal-logit level and spread.
  - **Every analysis tap:** range, headroom to each format's maximum, per-channel |mean| / std for normalization inputs, and error against fp32.
- **Analysis taps:** `ChessNetwork(analysisTaps:)` exposes each normalization input, block output, the tower output, the heads' last hidden activations and the head outputs, each read back as fp32. Off by default, and with taps off no graph nodes are added, so production graphs are unchanged.
- **Verdicts:** fine, degraded or BAD per check, from named thresholds (`NumericsAudit.Threshold`) that start from the bf16 head-offset survey. Findings are listed worst first.
- **Where it runs:**
  - **Debug ▸ Analyze Network Weights (Champion / Trainer):** runs the audit after the weight analysis, writes `numerics_audit_*.json` under the analyses folder, and logs a `[NUMERICS]` block.
  - **Run All Analyses:** runs it for the champion and the trainer.
  - **CLI:** `--analyze-numerics <file | folder> [--numerics-corpus <shard>] [--numerics-out <dir>] [--numerics-static-only]` covers every weight file under a folder. It identifies each by metadata, writes a JSON per checkpoint, and prints one summary line each to stdout.
- **Fix:** `ValueHeadAnalyzer` looked for `value_fc2_*`, but the variables are `value_wdl_fc2_*`, so its W/D/L fc2 details were always empty.
- **Tests (new, not yet run):** `NumericsAuditStaticTests` covers:
  - format limits and rounding
  - tensor fitness on synthetic tensors
  - exact shared-offset measurements in both layouts
  - BatchNorm mean-to-spread
  - ReZero saturation
  - master divergence
  - the start-only position set
  - that taps exist only when asked for and leave the weight layout unchanged

## 2026-09-28 17:48 CDT — Lichess bot: audit fixes, challenge-sheet features (`99b341b`)

A full audit of the day's Lichess bot work, with every fix reviewed twice before landing and the whole diff rechecked after. **Not yet run: the test suite.** Every new test file below was written but has not been compiled or run. `ChessTrainer` and `ChessNetwork` changed, so the full suite is due. The one existing test changed, with approval, is `LichessBotViewRenderTests`, updated to the current view initializers; it had not compiled since the live-testing commit.

- **Challenge sheet:**
  - The sheet is resizable.
  - The three player-list tabs share one table.
  - Every tab shows the same player cell: star, online dot, title, name, and "playing" or "offline". Statuses come from one shared, time-limited store (`playerStatuses`), refreshed only for the visible tab.
  - Bullet and UltraBullet clocks are added (¼+0, 1+0, 1+1, 2+1), along with a Bullet column.
  - The leaderboard is sortable, and its rating column names the speed.
  - The profile line wraps.
  - A per-opponent daily warning is shown.
  - A slow username lookup can no longer replace a newer choice.
- **Overview and live view:**
  - The Record card's height can be dragged and is remembered.
  - "Today" rolls over at midnight.
  - Tile clocks sit on their own line and never wrap.
- **Play (game session):**
  - A failed victory claim falls back to a draw claim only when Lichess refuses it, never on a network error.
  - An unplayable game is marked handled only after its abort or resignation succeeds.
  - A released held move is checked against the position (FEN) before every POST.
  - No takeback is accepted while a released move is waiting in the request gate.
  - A failed optional action (takeback, draw, resign) no longer tears down the stream.
  - Chat-command replies are sent from their own queue, so they never delay a move.
  - The resign and draw streaks count one reading per ply.
  - A held move doesn't count as "awaiting our move" for request priority.
  - A mid-game refresh uses only an already-built live-trainer generation, never a build while our clock runs.
  - A client-side fault is no longer counted as Lichess rejecting a move.
- **Challenges and the manager:**
  - The per-opponent limit counts games, games starting, accepted challenges, and our pending and in-flight challenges, whichever side challenged, through manager-side reservations. A challenge to someone already at the limit is refused.
  - Acceptance is re-checked after the model build, and so is the concurrent-game limit if the held slot lapsed.
  - Go Offline drains first, then withdraws our pending challenges.
  - A game resumed after going offline no longer shows as finished, and its pacing is kept.
  - Late events can't recreate dismissed games.
  - Repeated alarms collapse into one row with a count, capped. A failing model refresh backs off.
  - The account id applies only on Return or Apply.
- **API:**
  - Reopening the request gate resumes a 429 cooldown that is still running.
  - A late 429 can't reopen a closed gate.
  - A failed cooldown timer closes the gate and stops the bot visibly.
  - Deferrable requests have a shorter idle timeout.
  - The transport's line buffer is bounded.
  - A 429 is recorded with its status and body.
  - A stream-reader watchdog race is fixed.
  - The breaker window must be longer than the cooldown (a saved value of one minute now fails validation).
- **Data:**
  - A crash-torn last line is cut before the next append. Appends use `O_APPEND`, which also stops two DCM instances overwriting each other's protocol-log lines.
  - Filing survives an index failure, and undecodable records are reported, not fatal.
  - A held move echoed before its POST keeps its decision in the record.
  - The export extends a journal that stopped early.
  - Journals have their own queue, so an index rebuild can't stall play, and the instance lock is taken and released on that queue.
  - Header bookkeeping is decided inside the queue.
  - Fragment names can't collide.
  - Unfixable filings are quarantined with one alarm.
  - PGN dates and protocol-log days are UTC; `SetUp`/`FEN` tags are written for non-standard starts.
  - The index staleness check uses a signature over its files.
  - Quit waits for queued writes before terminating.
  - The index schema changed, so the first load logs one "rebuilding" line.
- **Trainer attribution:**
  - A trainer snapshot for the bot pairs its weights with its SGD step count on the trainer's queue (`exportWeightsWithCompletedSteps`).
  - It is refused while a promotion, reset or load has replaced the weights but not yet stamped the new ModelID (`ChessTrainer.weightIdentityState`).
- **Engine and persistence:**
  - `drawCondition` is nil when the side to move has no legal move, so a mate on the fifty-move boundary no longer also reports a draw.
  - `ModelLineageTree` uses `ModelID.lineageRoot`.
  - Model lineages sort by their newest file.
  - Stale comments are fixed, along with numbers in comments and multiple trailing closures.
- **New tests (not yet compiled or run):**
  - `LichessBotAPIHardeningTests`
  - `LichessBotGameSessionFaultTests`
  - `LichessBotGroupBFixTests`
  - `LichessBotDataLayerHardeningTests`
  - `ChessGameEngineDrawConditionPrecedenceTests`
  - `ModelFileCatalogActivityOrderTests`
  - `SANFormatterExactNotationTests`
  - `LichessBotHistoryTests`

### Online status in the Username tab

- **Username tab shows online status.** Lichess's autocomplete returns only names and ids (checked live), and our past-opponent list has none either. The tab now fetches `GET /api/users/status` (up to 100 at once, housekeeping priority) for the listed players.
- Rows show a green dot when online, "playing" in orange when mid-game, and "offline" with a dimmed name. Players are fetched once per sheet.
- **Challenges only go to online players.**
  - Lichess marks an unwatched challenge "offline" after 20 s but keeps it acceptable for 3 hours (lila `ChallengeApi.sweep` / `ChallengeRepo.offline`). A challenge to someone offline could therefore be accepted after a crash left DCM offline.
  - `sendChallenge` checks `GET /api/users/status` first and refuses offline players with a clear message.
- **History tab** in the Challenge sheet: everyone DCM has played (humans and bots, from its own records), with star, online status (fetched for the most recent players), kind, games, DCM's W–D–L and last played; sortable. Test: `LichessBotHistoryTests`.
- **Autocomplete returns at most 12 names** (lila's cap, prefix match, shortest first; verified live).

## 2026-09-28 16:40 CDT — Lichess bot: challenge-sheet filtering and player columns (`16baa91`)

- **Bug: a minimum rating alone could empty the list.** The min/max fields used value-formatted text fields, which update only on commit and can keep a stale value when cleared. They are now plain text parsed on every keystroke: empty means no bound, and non-numbers are outlined in red. Regression test: `LichessBotRatingBoundTests`.
- **Rating filter toggle.** The range applies only when the "<speed> rating" toggle is on. The toggle, min, max and "Hide provisional" are remembered across sheets and launches (`@AppStorage`, a viewing preference).
- **Player columns:**
  - **Best**: the highest-rated speed the player has actually played, e.g. a bullet-only player shows "bullet 2899" instead of looking unrated.
  - **Games**: counts rated games at every speed. It used to count blitz + rapid only, which disagreed with the profile's total.
  - **vs DCM**: DCM's W–D–L from its own records, via a per-opponent tally rebuilt when the games index loads; no requests. The game view's and sheet's head-to-head read the same tally, so there is one source.
- **Online Players tab:** one-line header, "Player" column title.
- **Profile summary** under the table wraps to two lines instead of truncating.

## 2026-09-28 16:10 CDT — Lichess bot: live-testing fixes and features (`f01a6d2`)

Changes from the first live games on Lichess. **The challenge settings changed shape: after updating, click Reset to Defaults in the bot's Settings once** (no migration, by decision).

- **Own challenge echo:** Lichess echoes our outgoing challenges on the event stream without the documented `direction` field, so DCM tried to accept its own challenge (a harmless 404). It is now recognized by the challenger being our account.
- **Bot-game limit:** the per-pairing "bot-pair daily stop" is removed (setting, policy rule, send-time check, and its test, with approval). Lichess's actual limit is a bot's *total* bot-vs-bot games per rolling day, not per pairing, and Lichess refuses beyond it with its own message, which DCM shows.
- **Unanswered challenges:** an outgoing challenge nobody answers is withdrawn automatically, after 3 minutes by default (`outgoingChallengeTimeoutSeconds`, 0 = never). One attempt per challenge; a failure raises one alarm and leaves Cancel to the operator.
- **Online bots:** a sortable table (Bot, Blitz, Rapid, Games) of up to 512 bots (the API's maximum), with "?" marking provisional ratings.
- **Model picker:** "Latest by lineage" lists every `model_id` in the models folder. Each row is the lineage's highest-step file; expanding it lists only its earlier files, so no file appears twice (`ModelFileCatalog`). It reads only safetensors headers and identifies files by metadata, never filename. A file whose header or metadata can't be read (not safetensors, no `model_id`, or an unparseable `training_step`, `created_at_unix` or architecture) is never dropped silently. It appears in an orange "N model files could not be read" group at the top of the list, with its reason, and is logged as `[MODELS] unreadable model file …`.
- **Colors:** player lines, tiles and clocks show White/Black discs.
- **Results:** the game header names the winner, their color, how the game ended, and whether DCM won. The tile says "DCM won", "DCM lost" or "Draw". Both use the game record's scoring rule, so a draw on time with insufficient material reads as a draw everywhere.
- **Record card** on the Overview: today, this week and all time. It shows games, W–D–L, score, vs bots, vs humans, as White and as Black, from the games index. W–D–L counts are padded to the widest count in the table, with light dashes between them.
- **Account card:** a grid of Rating, Rated (from Lichess) and Unrated games per speed. Lichess reports unrated games only as an account-wide total, so the Unrated column counts DCM's own game records.
- **Research:** `documentation/research/bf16-head-offset/` holds a read-only survey of the value and policy heads across every model line, with scripts and per-model results. bf16 lines grow a softmax-invisible shared offset in value fc2 (and, on five lines, in the policy logits) that bf16 then quantizes into ties. No fix yet.
- **Fixes from an independent review of this work:**
  - **A held move could be posted twice.** A same-ply state arriving between the release and the POST could start a second decision and POST, which the foreign-move check reads as another client, so DCM would stop moving. The held ply now stays reserved until `post` marks it posted, and `playMove` re-checks that it is still our move right before posting.
  - **A takeback during a hold could post a stale move.** The held move records the position it was decided in and is dropped if the position changes before release.
  - **Going offline reset the reconciler's retry state.** Now only games awaiting their first attempt are brought forward.
  - **Filing now waits for the first post-game chat fetch to finish**, success or failure, instead of a fixed timer that a delayed fetch could miss.
  - **Slot counting:**
    - A game whose session is still being set up holds its slot.
    - A challenge POST in flight counts against the limit.
    - Each game is counted once.
  - **Duplicate chat after a relaunch:** fetched chat is deduplicated against the journal's chat in records.
  - **Stale hold state:** a held move's state is cleared when its session ends.
  - **Smaller fixes:** autocomplete terms use an ASCII-only encoding set; an empty sysctl value is reported as such; numbers removed from comments; stale docs fixed.
  - The limit regression test now pins the exact rule.
- **Live grid:**
  - Games in progress come first (in start order), then finished games (newest first).
  - A finished tile is grayed as a whole: gray background, board, clocks and bar desaturated and dimmed, with the result label kept at full strength. Live tiles get a green outline.
  - Clicking a tile opens the game in its own window instead of switching to Single view, and the grid keeps no "selected" outline.
- **Favorite stars everywhere a player is named** (except chat and the transcript), via one shared `LichessBotFavoriteStar`: every Challenge-sheet tab, the recent games list and the all-games window, the game view's opponent line, grid tiles, the opponent card, and pending challenges. Players without an account (Lichess AI) get none.
- **Recent games** scrolls within the Record card (the latest 200). "More…" opens a sortable window of every filed game with links to lichess.org.
- **Challenge sheet: classical clocks** 30+0 and 30+20.
- **Challenge sheet: Online Players tab.**
  - The 50 highest-rated online humans from Lichess's undocumented `GET /player/online` (JSON on request).
  - Fetched at most every 2 minutes (its cache) at housekeeping priority. A failure says the undocumented route may have changed.
  - Shares the bot table: stars, search, rating range.
- **Challenge sheet: Leaderboard tab.**
  - Lichess's top 100 for the selected time control's speed (`GET /api/player/top/100/{speed}`: stable ratings, a rated game in that speed within 7 days), with rank, rating and recent change.
  - Online dots and an "Online only" filter, on by default.
  - Cached for 5 minutes; Refresh forces a new fetch.
- **Record card: recent games.** The eight newest filed games sit beside the record grid, each with a colored W/D/L chip, DCM's color, the opponent and their kind and rating, speed/rated, and when.
- **Bug: the concurrent-game limit didn't hold** (live: 8–9 games at once).
  - Challenges DCM sent were never checked against `maxConcurrentGames`, and incoming challenges didn't count DCM's pending outgoing ones.
  - Now sending is refused once games in progress, accepted games and pending challenges reach the limit. Incoming challenges count pending outgoing ones too, so the limit can't be exceeded by any mix.
  - Regression test: `testPendingOutgoingChallengesCountTowardTheLimit`.
- **Live tab remembers Single/Grid and the game choice** across launches (UserDefaults, via the controller). An accepted challenge no longer switches the selected game on its own.
- **Username tab.**
  - With nothing typed, it lists DCM's past opponents from its records, most recent first.
  - Typing 3+ characters shows Lichess's username matches (`GET /api/player/autocomplete`, debounced, housekeeping priority), with online dots.
  - Clicking a row selects that player and loads their ratings, shown as "Selected: …".
  - An unknown username now reads "No Lichess player is named “a”" instead of an excerpt of Lichess's HTML 404 page.
- **Post-game chat.**
  - Lichess closes the game stream right after the final state (verified in lila's `GameStateStream`), so an opponent's post-game "gg" never arrived.
  - DCM now fetches the player-room chat (`GET /api/bot/game/{id}/chat`) at +60 s and +5 min after a game, at housekeeping priority, and adds only unseen lines (by author and text). They are journaled as `chatFetched`, so records include them.
  - Filing waits for the first fetch (about 65 s), except when going offline or quitting, when games are filed right away.
  - Tests: `LichessBotPostGameChatTests`.
- **Settings apply to games in progress.** A game session used one settings copy for its whole stream (so for the whole game): resign/draw thresholds, temperature, think delay and chat didn't change mid-game. It now reads settings fresh for every stream line. The event stream's stall timeout is also refreshed per line.
- **Several pending challenges.** Challenges no longer wait for each other; games from them run in parallel. Sending is refused only when games in progress, accepted games and pending challenges would exceed `maxConcurrentGames`. Each pending challenge has its own Cancel and its own unanswered-timeout. Test: `LichessBotMultipleChallengesTests`.
- **Model picker as a lineage tree (plan §9.1).**
  - Each root seed opens into its training segments, following `parent_model_id` in the files. Each segment row selects its latest file and shows its step range, file count and creator; earlier files sit under it.
  - Branch tips show the full chain (e.g. Qeu8 → GLu5 → Lnji → PVZp → Ejp0), and untrained seeds are labeled and sorted last.
  - Self-play session champions sit under their base ModelID. Conflicting parents show as an error row.
  - Search matches any ID in the family.
  - Probe pElo isn't shown: the app can't read the dashboards' data.
- **Opponent card (plan §14.3b).**
  - Shows title, verified and patron marks, account age and last seen; ratings per speed (rating, ±, recent change, games, rank); totals and vs-humans results; play time; Lichess's crosstable against DCM plus our own records; OTB ratings; and the bio.
  - Appears as an "Opponent" panel in the game view and as a compact line in the Challenge sheet.
  - Fetched once per app session in the background at housekeeping priority, when a challenge is sent or accepted, a bot is selected, or the panel opens. A failure shows Retry.
- **Bug: the goodbye never showed.**
  - The goodbye (sent after a game ends) was missing from the Chat tab and the record. Lichess echoes our messages on the game stream, but the session stops reading it when the game finishes.
  - Every message DCM sends (greeting, goodbye, command reply, operator) is now a `chatSent` event from its successful POST. It is journaled as a new `chatSent` journal event, shown at once, and matched to Lichess's echo in either order so it is listed once.
  - Records merge unechoed sends into `chat`.
  - Tests: `LichessBotSentChatTests`.
- **Bug: `+` in chat arrived as a space.** Form bodies were built with `URLComponents.percentEncodedQuery`, which leaves `+` literal, and a form decoder reads that as a space. `!cpu`'s "6 super + 12 performance" would have arrived mangled. Bodies are now strictly percent-encoded (`LichessBotAPIClient.formBody`, tested).
- **False threefold anomaly fixed.** Lichess sends a game-ending move with status `started`, then the result about 1 ms later. The local-draw-rule disagreement is now reported only if the *next* state is still live. Regression test: `testThreefoldEndedInTheNextStateIsNotAnAnomaly`.
- **Chat panel (plan §14.3c):**
  - Transcript and chat bubbles take up to 75% of the panel width; chat shows ours on the right, with the origin.
  - **Operator chat input:** room picker, a UTF-16 counter against 140, and a link warning. Messages are sent as "operator chat" and recorded as `chatSent(origin: operator)`.
  - **Per-game move delay (0–30 s) or Hold with Play move,** after DCM's first move only. The held move posts from its own task so the stream keeps being read, and is auto-played at 30 s plus twice the last move's round trip on DCM's clock.
- **Challenge sheet (plan §7.2):**
  - **Tabs:** Online Bots · Favorites · Username.
  - **Filters:** search over name, real name and bio, a min/max rating for the selected time control's speed, and "hide provisional".
  - **Favorites:** a star column on the left; favorites sort first.
  - **Favorites tab:** lists offline favorites too, with online status from one `GET /api/users/status` call.
  - **Detail line:** real name, account age, the bio's first line, and DCM's record.
  - **Daily limits:** a bot's bot-game daily limit is learned from Lichess's refusal text, which carries the exact "please wait until" time, and shown as "limit until …".
  - **Header:** "updated N min ago" and DCM's own bot games in the last 24 h against the limit of 100.
  - **Refresh:** automatic after 5 minutes while the sheet is open.
  - **Storage:** favorites and limit times persist in `LichessBot/player-notes.json`, outside Settings.
- **Account refresh:** the Overview's Account card refetches `/api/account` after every filed game, at housekeeping priority. A failure is logged and the old values stay. Plan §14.3b also designs an opponent card (profile, ratings, counts, Lichess crosstable), fetched in the background once per opponent per session.
- **Chat commands (plan §12.5a):** `!help`, `!name`, `!about`, `!motor`, `!cpu`, `!gpu` and `!ram`.
  - They are answered in the room they were asked in. A command matches as a case-insensitive prefix, so repeats like `!name2` still work.
  - Our own lines and the `lichess` system user are ignored.
  - Replies are read-only facts: model ID and step, build, a short about text, and this Mac's CPU/GPU/memory (`HardwareInfo`, read once from sysctl and the IORegistry). Nothing reveals the value head's evaluation or the policy.
  - Per-game budget: one reply per 3 s, at most 20 per game, and none when our clock is under 30 s. Skips and failures are journaled.
  - Chat length checks now count UTF-16 units, which is how Lichess counts, instead of `Character`s.
  - The default greeting ends "Type !help for commands." (existing saved settings keep their text until reset).
- **Material:** each player line in the game view shows that side's material in standard points (pawn 1, knight 3, bishop 3, rook 5, queen 9) for the position on the board, including browsed plies, plus a green "+N" lead for the side ahead (`MaterialCount`, with tests).
- **Challenge sheet:** the out-of-settings warning reads "“rated” is outside the acceptance settings" (or "“rated” and “bullet” are …").
- **Docs:** `documentation/research/lichess-bot/chat-commands.md` covers bot chat commands and Lichess's chat rules, verified in lila, lichess-bot and BotLi source. The Lichess bot plan gains §9.1, choosing a model file by lineage (a seed → branch → segment tree from file metadata, with no dependence on `cumstep_base`), plus new live findings. The ROADMAP gains "Lineage provenance in every checkpoint".
- **Draw reason:** Lichess reports every agreed or rule draw as status `draw`. The header now names the rule DCM's engine saw in the final position ("Draw by threefold repetition", "…by the fifty-move rule", "…by insufficient material"), or "by agreement" when no rule applied.
- **Transcript notes:** anomalies and notes keep all their text in the one-line title, so they couldn't be expanded. Clicking now unwraps the title too.
- **Transcript:** it was blank after switching back from the Chat tab (hiding collapsed its scroll view). Hidden panels now keep their size, and the transcript re-scrolls to the newest entry when shown while following.
- **Labels:** "N plies" on tiles; the browse banner reads "Live · N plies played" or "Viewing after ply N · M played".

## 2026-09-28 11:06 CDT — Lichess bot: recheck fixes (`e66fc02`)

A second independent review of the Phase 5 commit found these; each has a regression test in `LichessBotReviewFixTests` where it can be unit-tested.

- **A Lichess 5xx on a move** counted as a "rejection". Three 503s during a Lichess outage would have taken the whole bot to Error and abandoned every game. A 5xx is now retried as a transient failure, and only real disagreements count toward giving up on a game.
- **Foreign-move false positive:** after a resync in a game resumed after a relaunch, DCM's own pre-relaunch moves were flagged as another client's. Only plies the session has never seen are checked now.
- **Stale events:** events still queued from a torn-down runtime could change state. One queued `oneGameStarted`, for example, left the bot stuck in Draining with no runtime. Each runtime now has a generation, and its consumer and poll loop stop acting once it changes.
- **Missing sheet:** quitting or going offline with the bot window closed opened the window without the "Finishing games" sheet (`.onChange` now uses `initial: true`).
- **Unanswered quit:** a quit that arrived while records were being filed could go unanswered.
- **Abandoned games at quit:** accepted-but-not-started games now count as games in play, so a drain or quit no longer abandons them.
- **Sleep option:** "Prevent system sleep" off had no effect (`.userInitiated` already disables idle sleep); it now uses `.userInitiatedAllowingIdleSystemSleep`.
- **Daily counts:** the seed now counts only leftover journals created today.
- **Post-429 hold:** it is now its own manager flag. Its end can no longer re-enable accepting after a drain or "one game", and it survives going offline and back.
- **Settings reset:** resetting settings now updates the running bot's copy and the gate's breaker window.

## 2026-09-28 10:15 CDT — Lichess bot Phase 5: controller, window, live views, browse-only stepping (`5538a59`)

The Lichess bot is now usable from the app. The plan is `documentation/plans-active/LICHESS_BOT_PLAN.md` §7.1, §13 and §14.

- **Controller** (`LichessBotController`, app-level).
  - Lifecycle: Offline → Connecting → Online, then Draining or Error.
  - Go Online checks the token (Keychain), the account's BOT status, and the instance lock.
  - **Play one game** takes one game, then goes offline once it is filed.
  - **Challenge…** sends to an online bot or any username, and shows the pending challenge with Cancel. Answers are matched even when they arrive before the POST returns.
  - Resign all.
  - **Quit drains by default:** with games in progress, the app shows the "Finishing games" sheet with live status and quits by itself when they end. The sheet also has Abort (resign all), Quit now (behind a confirmation) and Cancel.
  - The sleep assertion is held while online. Game streams resync on wake. Daily limits are seeded from today's records.
- **Window** (Chess ▸ Lichess Bot…, ⇧⌘L).
  - **Overview:** state and controls, account, model generation, request gate, alarms.
  - **Live Games:**
    - A large view of the first-started game in progress: board, clocks, W/D/L, and DCM's reasoning per move.
    - The move list, plus the game's **protocol transcript** in both directions (Lichess's NDJSON lines on one side, DCM's requests on the other), with a Follow toggle.
    - A **grid** of all games, keeping finished ones for a configurable time.
    - **Pop-out** windows per game.
  - **Settings:** every option, applied as edited and rejected whole when invalid. It includes the token panel (checked with Lichess, stored only in the Keychain) and the twice-confirmed, irreversible BOT upgrade.
- **Status chip** in the main title bar, with an on/off context menu.
- **Browse-only stepping** (`GameBrowseCursor`, `BrowsableMoveListView`, `GameBrowseControlsView`): view any earlier position without changing the game, with a "Viewing ply N · live at M" banner.
  - The **human game window** uses it too: clicking a move now shows that position on the board, and Revert to here acts on the browsed position. The live board keeps running underneath, so move pacing is untouched.
- **Request records:** `LichessBotAPIClient` records every request (method, path, form fields, status, latency, protocol). They go to the protocol log, and into the game's journal for game requests. The token is never recorded. Each game-stream keep-alive is journaled; event-stream keep-alives are logged as per-minute gap statistics.
- **`WLDBar`** moved out of the arena history view into `Views/Common` and is now shared by both.
- **Pre-ship review fixes:**
  - Resyncs back off, and give up after repeated attempts.
  - A move rejected repeatedly at one ply stops moving in that game.
  - A move on our side that this client didn't send stops moving and takes the bot to Error (§6.1 B).
  - A failed position sync resets the tracker.
  - Stream opens wait at most 15 s for headers; other requests time out at 10 s idle and 30 s total.
  - One long-lived request gate keeps 429 cooldowns and breaker history across going offline. A 429 holds new games for `postRateLimitDrainMinutes`, then resumes; a breaker trip or token rejection goes to Error.
  - Accepted-but-not-started games count against capacity.
  - A late journal write can't recreate a filed journal, and a fragment can't overwrite a record.
  - `fullId` is redacted (E26), and so is token-bearing error text.
  - Record file stems use UTC (E50).
  - Each fix has a regression test (`LichessBotReviewFixTests`).
- **Test fixes:**
  - The W/D/L-vs-scalar tolerance in `ChessNetworkValueDistributionTests` now allows for bfloat16 rounding. It was flaky: it failed on one run at 0.0017 against a bound of 0.001.
  - A request-record journal test now uses a whole-second timestamp.

## 2026-09-28 08:31 CDT — Lichess bot: Keychain entitlement, Phase 5 scope decisions (`d013409`)

- **Keychain Sharing entitlement.** The app target now signs with `DrewsChessMachine.entitlements`, whose only entry is `keychain-access-groups = $(AppIdentifierPrefix)com.drewben.DrewsChessMachine`. The data-protection keychain the token store uses requires it. Automatic signing now embeds a provisioning profile. Verified on the signed product, which carries the group `P8MA38JTXY.com.drewben.DrewsChessMachine`.
- **`LichessBotTokenStoreTests`.** These run against the real Keychain, so they also check that the entitlement is in place: save, read, replace, delete, and that the item's accessibility is after-first-unlock (E36). Each test uses its own account name and deletes its item afterwards.
- **Plan decisions, recorded in `LICHESS_BOT_PLAN.md`:**
  - Quit drains by default, with a "Finishing games" sheet: live per-game status, automatic quit when the last game ends, and Abort (resign all), Quit now and Cancel.
  - "Play one game" and a manual **Challenge…** sheet move into Phase 5: online bots or a typed username, ratings and head-to-head record, and Cancel. The token therefore needs `challenge:write` as well as `bot:play`. Automatic matchmaking stays in Phase 8.
  - The live single-game view defaults to the first-started game.
  - A grid view keeps finished games for a configurable time, and any game can pop out into its own window.
  - **Browse-only stepping** in every game view, including the human game view: the board shows an earlier position without changing the game.
  - Full per-game protocol transcripts in both directions, logged to the journal and the protocol log.
  - Head-to-head records per opponent.
  - The UI uses the system font, like the rest of the app.

## 2026-09-28 04:07 CDT — Lichess bot Phase 4: data layer (`268ffd0`)

Lichess bot plan §6.1 A, §10 and §12.1; the code is in `LichessBot/Data/`. Nothing in the app calls it yet. All tests use temporary directories.

- **Game journal.** `LichessBotJournalWriter` is a game observer. It appends each game's raw stream lines plus DCM's decisions, POSTs, rejections, actions, anomalies and finish to `InProgress/<gameId>.journal.jsonl`.
  - Appends happen on a serial file-queue executor, never on the cooperative pool.
  - The file is synchronized after every posted move and at the finish.
  - Each launch that writes to a game's journal first appends a header with the build and whether it resumed an existing file.
  - When reading, only an unterminated final line (a crash mid-append) is dropped, and its byte count is recorded. A corrupt complete line is an error, not a skip.
- **Records.** `LichessBotRecordBuilder` is pure: it replays the journal's raw lines to rebuild the move list, SAN, clocks, takeback retractions (E30) and offer events. It attaches DCM's decisions to our moves by ply and marks any our-side move this client never posted, which is the other-client signal (§6.1 B).
  - The export wins for status, winner, rating changes and opening, and every disagreement is listed in the record. One example: a resignation that never reached the game stream (E22).
  - An aborted game with no export is finalized from the journal alone.
- **Finalize.** `LichessBotRecordStore` writes the `.json` record and the `.pgn` atomically into `Games/YYYY/MM/`, moves the journal beside them, and updates the index. The files are the state, and a crash at any point is recovered by finalizing again.
- **Reconciler** (actor). Fetches exports one at a time, spaced apart.
  - A lagging still-live export (E23) is retried for a bounded window; after that the game is marked unreconciled and retried slowly.
  - Games still being played are left to their session.
  - Every leftover `InProgress/` journal is recovered at launch.
- **`index.json`.** A derived cache of per-game summaries. It is rebuilt when missing, unreadable, or stale by record count or newest modification time, and incremental updates are tested equal to a full rebuild.
- **PGN.** Lichess-style tags plus `DCM*` tags naming builds, models and sources. Movetext carries `[%clk]` comments and, on our moves, the value head's W/D/L and sampling details. It is wrapped to 80 columns and round-trips through `PGNImporter`'s tokenizer.
- **Protocol log.** `Protocol/events-YYYYMMDD.jsonl`, one file per day, with kinds for filtering. Every message and field is redacted of tokens, and write failures are reported rather than dropped.
- **Instance lock.** An exclusive `flock` on `bot.lock`, held while online. The kernel releases it if the process dies, and a second holder is refused with the first holder's pid, build and host.
- **Settings store.** One validated JSON blob in `UserDefaults`. Saved settings that are unreadable or invalid are an error state, never silently replaced by defaults.

## 2026-09-28 03:21 CDT — Lichess bot Phase 3: play layer (`f61da5d`)

Lichess bot plan §7, §9, §12.4 and §20; the code is in `LichessBot/Play/` and `LichessBotSettings.swift`. Nothing in the app calls it yet. The tests play complete games against an in-process fake Lichess, and the manager tests run a real random-weight network.

- **`LichessBotGameSession` (actor, one per game).** Plays one game from its first `gameFull` to a finished status.
  - The position is rebuilt from the server's move list (`LichessBotPositionTracker`, `.serverAuthoritative` engine). A list that fails to replay leads to a resync, never a move.
  - It posts at most once per ply. The ply is marked as posted before the POST goes out.
  - A 429 re-posts the same decision after the cooldown, but only if it is still our move.
  - A 400 reopens the stream for a fresh `gameFull` instead of resending.
  - A takeback that removes a ply we moved at lets us move at that ply again (E30).
  - A game DCM can't play (variant, from-position, no clock) is aborted while that is allowed, and resigned otherwise (E20).
  - An opponent-gone claim claims victory, then a draw if victory is refused.
  - Draw offers ride on the move and are accepted only by policy (E31).
  - A `gameFinish` on the event stream forces a resync, because a resignation may send no final state (E22).
  - A local draw rule on a game the server keeps live is logged, and the local condition is recorded at game end (E10).
- **`LichessBotSessionManager` (actor).** Holds the event stream, answers challenges, and starts one session per game.
  - A `gameStart` replayed on reconnect is ignored for a game that already has a session.
  - Takeover detection counts only streams that the server closed right after opening.
  - Reconnect backoff resets after 5 min of healthy streaming.
  - Turn status feeds the gate's housekeeping deferral and low-clock urgency. Both are now visible in the gate snapshot.
- **`LichessBotModelSlots` (actor).** Model generations for the four sources: champion (re-snapshotted on promotion), trainer snapshot, live trainer on a cadence, and file.
  - Concurrent callers share one in-flight build, so a network is never built twice for one snapshot.
  - A generation is built before a challenge is accepted, so the first move never waits on a build (E15).
- **Pure policies:**
  - challenge policy: every §7 rule, with the most specific decline reason, and ignore-when-over-budget
  - play policy: resign, offer draw and accept draw from W/D/L streaks; takebacks
  - chat templates, validated against the length limit using long plausible values
- **`LichessBotMoveChooser`.** One forward pass for policy plus W/D/L, then legal masking, temperature sampling and the top-k record.
- **`LichessBotSettings`.** Conservative defaults: casual only, blitz and rapid, and every eval-driven action off. Validation rejects invalid settings as a whole.

## 2026-09-28 02:52 CDT — Lichess bot Phase 2: API client and request gate (`fcdbb67`)

Lichess bot plan §5, §6 and §12.2. This is the networking layer, `LichessBot/API/`. Nothing calls it yet; it is covered by unit tests against scripted transports and a virtual clock.

- **`LichessBotRequestGate` (actor).** Every Lichess request passes through this one gate, account-wide. Only one request is in flight at a time, and waiting requests are served in priority order: move, game-critical, challenge response, stream open, chat, housekeeping.
  - While any game awaits our move, housekeeping is deferred.
  - When a clock is low, only urgent traffic is admitted.
  - After a 429, every request waits out the cooldown: `max(60 s, Retry-After)`. Retry-After is parsed in both its delta-seconds and HTTP-date forms. Nothing is retried automatically.
  - A second 429 within the breaker window closes the gate.
  - The gate's snapshot exposes its phase, queue and eligibility inputs for the status UI.
- **`LichessBotAPIClient`.** Covers every Bot API call the plan uses:
  - token test, account, and the (guarded) BOT upgrade
  - challenge accept and decline, with a reason
  - move, with `offeringDraw`
  - draw and takeback responses
  - resign, abort, claim-victory, claim-draw, chat
  - game export
  - the event and game streams

  401/403 map to `unauthorized`. Other failures carry Lichess's `error` field or a truncated body excerpt.
- **Transport.** Streams and ordinary requests use two separate ephemeral `URLSession`s, so long-lived streams can never starve move POSTs of connections. The negotiated protocol is recorded per request.
- **NDJSON and stall watchdog.** `LichessBotNDJSONSplitter` handles lines split across chunks, CRLF, keep-alives, and oversize lines (discarded with a count). `LichessBotStreamReader` adds a silence watchdog that ends a dead stream so the caller reconnects, and it reports a line truncated at end-of-stream.
- **Models.** Decoding is tolerant: an unknown enum value is kept as its raw string, and an unknown line type becomes `.unknown` rather than an error. Spec example payloads are pinned as test fixtures.
- **`LichessBotBackoff`** uses equal jitter; the plan now records why.
- **`LichessBotTokenStore`.** The token lives only in the data-protection Keychain, accessible after first unlock. It needs a Keychain Sharing entitlement, which is deferred to Phase 5.

## 2026-09-28 02:49 CDT — Lichess bot Phase 1: engine prerequisites (`4ebcbfb`)

Lichess bot plan §8 (`documentation/plans-active/LICHESS_BOT_PLAN.md`). These are changes to shared engine code that the bot needs. Self-play, the arena, human play and `--uci` behave exactly as before.

- **`ChessGameEngine` adjudication mode.** `.automatic` (the default, unchanged) ends games on the 50-move rule, threefold and insufficient material. `.serverAuthoritative` ends a game locally only on checkmate or stalemate, so a difference between DCM's and Lichess's draw rules can never make DCM stop moving in a game the server still considers live (E8). `drawCondition` reports which draw rule currently applies, whichever mode is in use.
- **State-aware UCI parsing.** `ChessMove.parseUCI(_:legal:state:)` accepts Lichess's king-to-rook castling tokens (`e1h1`, `e1a1`, `e8h8`, `e8a8`) as an alias for castling (E1). It accepts one only when:
  - a king stands on the e-file source square
  - a rook of the same color stands on the target square
  - the castling move is legal

  The original parser is unchanged, so `--uci` keeps its strict behavior.
- **Single-pass W/D/L readback.** `evaluateWithValueDistribution(board:consume:)` returns the policy and the full win/draw/loss distribution from one forward pass, without a second pass for the distribution. `evaluate` shares the same core. The helper `valueDistribution(fromProbs:style:)` is also used by `evaluateValueDistribution`.
- **`SANFormatter`.** Converts moves to SAN for the journal and PGN output. It covers castling, disambiguation (file, then rank, then both), captures, en passant, promotions, check and mate. Tests round-trip more than 5000 moves through `PGNImporter`'s SAN resolver.
- **`InferenceNetworkFactory`.** Network construction moves off the cooperative pool, with and without loaded weights. `PlayController` now uses it instead of its own private copy.
- **Test-target compile fix.** `ChartDataRoundTripTests` and `ChartDecimatorTests` had not compiled since `0c170e3` added fields to `TrainingChartSample`. They now pass `nil` for the new fields. No production defaults were added.

## 2026-09-28 01:14 CDT — Lichess bot plan, autosave-retention plan, research (DESIGN)

- **`documentation/plans-active/LICHESS_BOT_PLAN.md`:** plan for DCM to play on lichess.org as the BOT account `DrewsChessMachine`. It is a native Swift client inside the app: no Python bridge, no UCI subprocess. The plan covers:
  - a rate-limit design that treats Lichess's 429 as a hard constraint
  - streams with heartbeat watchdogs and reconnect
  - protection against a second instance, both a local lock and detection of another machine
  - a model-source picker modeled on human play, with generation-pinned snapshots
  - per-game journals reconciled against Lichess's export, plus a protocol event log
  - statistics, including value-head calibration on real games
  - Keychain token storage (data-protection keychain, after first unlock) with a guarded in-app BOT upgrade
  - a 55-item review of where DCM's self-play assumptions and Lichess's behavior disagree

  Draw behavior was read directly from Lichess's server source rather than assumed. For BOT players, lila auto-claims threefold (`Drawer.autoThreefold`), and scalachess auto-ends games at 50 moves, fivefold and insufficient material. The bot `claim-draw` endpoint is only for an opponent who has left.
- **`documentation/research/lichess-bot/`:** the research behind the plan: API mechanics, account constraints, primary-source spec checks, operator pain points, alternatives, and other platforms.
- **`documentation/plans-active/AUTOSAVE_RETENTION_PLAN.md`:** weights-only saves, plus retention that also covers promotion saves and adds time-based pruning. It is not scheduled.
- **ROADMAP:** entries for the Lichess bot plan and for preventing system sleep during training. The autosave-retention entry points to its plan.

## 2026-08-12 CDT — v5's checkpoints merged into normal storage; per-segment checkpoint discovery (`11241ce`)

`v5-continue-bundle/` was a shipping container built to move training to another machine, never a storage location. Its checkpoints now live where every other run's do, and the tracker can find them.

- **615 checkpoints copied into `Models/`** on the master-record machine under the project's per-segment convention: `20260702-v5cont`, `20260713-v5cont-resume`, `20260728-v5cont-resume2`, `20260802-v5cont-resume3`, `20260804-v5cont-resume4` (268/231/68/46/2). 650 sources → 615 targets: the entry point was skipped (already present, byte-identical as `…-wd2.5e4-m93-replay-latest`) and 34 collapsed as duplicate content. **Every target was assigned from its safetensors `model_id`, never its filename** — four distinct files have been named `v5-cont-replay-step1000.safetensors`. Verified independently after writing: 0 missing, 0 SHA-256 mismatches, 0 header/prefix disagreements.
- **One deliberate marker:** `20260802-v5cont-resume3-replay-step49374-DO-NOT-RESUME.safetensors`. Its metadata claims a completed epoch when only 6,360,368 of ~20,935,171 games were fed, so `--resume-exact` would resume from a position never reached. The suffix also makes its step unparseable, so discovery skips it rather than charting an off-lineage point.
- **`enum_specs()` — per-segment enumerated-checkpoint discovery.** Enumerated files are named from the out-model stem and every resumed segment gets its own stem, but `registry.json` names only the LATEST one, so a single glob was blind to every earlier segment. Segments may now declare `enum_stem`; resolution falls back to the old single glob when none does, so runs that do not opt in are bit-for-bit unaffected (verified across all 13 corpus-replay runs — only v5 changes). **Five other runs are still under-finding for want of that key** (nt8y 4 segments, mini2b 3, qeu8 3, ykkk 2, coxw 1); the mechanism now exists for them.
- **Latent crash fixed:** `enum_glob()` raised on any run with an explicit `"out_model": null` (v5, t97x) because `.get(k, "")` returns the stored `None`. Never fired — `probe_backfill` is not CLI-wired — but it would have the moment it was called.
- `_backfill_one` takes an explicit `segment`, so the enumerated scan no longer relies on `seg_for` guessing from cum (which mis-attributes any mark on a segment boundary).
- **`documentation/dashboards/data/v5-source/`** (new, ~1 MB) — the 761 probe JSONs, the 650-entry SHA-256 checkpoint manifest, and the run parameters. Retained because each probe holds more than the four fields the tracker keeps (top-1/top-5 accuracy, `avgProb`, `avgRank`, a 13-category tactical breakdown), none of it recoverable from the CSV, and most of those checkpoints can no longer be re-probed.

**No data was recovered by any of this.** All 147 rows still lacking weight-derived internals correspond to checkpoints overwritten before archiving, none of which survive anywhere. The merge was about location and retirement. `v5.csv` is unchanged: 856 rows, cum 1,000–859,769, 792.7 h, 5.291 epochs.

## 2026-08-11 CDT — v5 lineage consolidated into one series; run tracking gains a compute axis (`11241ce`)

The v5 training record was split across two systems that shared no step axis: `data/v5.csv` held only the first three segments (a Pacific-TZ VM on the M5 host, cum 1,000–99,901), while five continuation segments existed solely as probe JSONL in `~/Downloads/v5-continue-bundle/monitor/`. Both are now **one 856-row series** spanning **8 segments / 2 machines, cum step 1,000 → 859,769, 110.95M corpus games (≈5.30 epochs)**. No training was started or stopped; nothing was deleted.

- **Three x-axes, kept distinct** (architectural decision, recorded in CLAUDE.md): **step** (`cum_step`), **time** (`elapsed_train_sec`, plus a new raw `wall_sec`), and **compute** (new `games_fed`, cumulative corpus games measured from the runner's `games=`). Time is **never normalized across devices** — v5's by-time curve genuinely breaks 2.59× at cum 100,320 (M5 1.327 s/step → M4 Pro ~3.43 s/step) and that break is hardware, left visible. With batch 4096 / replayRatio 0.48 constant on both machines, a "normalized seconds" axis would reduce to `steps × reference_ms`, adding nothing while destroying the record of real cost.
- **`_schema.py`** — `FIELDS` gains `wall_sec` + `games_fed` (appended, so existing CSVs keep parsing).
- **`replay.py`** — new `LogIndex` parses each session log **once** into step-keyed metrics/games/timestamps, replacing a per-lookup full-file rescan (importing 761 probes against 6.4 GB of logs would have re-read ~1 TB; the whole import now runs in ~12 s). `_clamped_timeline` additionally returns the **uncapped** walk so `wall_sec − elapsed_train_sec` exposes exactly what the sleep clamp discarded — measured at 0.00 h on four of five segments and **20.54 h (5.7%)** on run 2's 15-day span. New `import-probes` subcommand folds external probe JSONL into a run's CSV, joining log metrics at the same step; it **refuses any probe whose `modelID` ≠ its segment's registry `model_id`** (a monitor that trusted filenames once re-probed nine month-old files and published a fabricated curve). New `_games_at` carries the same staleness guard as `_metrics_at`, and the `[REPLAY] done:` summary is indexed so each segment's final row gets its exact games total rather than a reading up to 50 steps stale.
- **`registry.json`** — `runs.v5` extended from 3 to 8 segments, each with `device`, `model_id`, `games_base`, and pinned `elapsed_base_sec` / `wall_base_sec`. Seg 3's base is **100,320** (`60,901 + 39,419`, the entry checkpoint's own `training_step`), not v5.csv's last row; seg 7's is **857,769** because run 5 resumed from run 4 at step 46,000, not run 4's end.
- **`master.py`** — third axis wired through: "by compute" toggle, `Mgames` table column, tooltip formatting. Verified the other 28 runs' step/time/metric series are byte-identical afterward, and v5's original 95 rows unchanged as a prefix.
- **`ckpt_inventory.py`** (new) — identifies checkpoints by safetensors `__metadata__` rather than filename, because segment-local step numbering means names repeat and get overwritten (**four distinct files have been named `v5-cont-replay-step1000.safetensors`**). Manifest of all **650** surviving checkpoints (616 distinct by content) with SHA-256.
- **`documentation/v5-lineage.md`** (new) — the consolidated record: segment chain with verified modelID links, every offset derivation, axis semantics, records (**pElo 1770.46 @ cum 638,826**, NLL 1.8445 @ cum 636,826 — both **+100,320** from the retired monitor's figures), the checkpoint inventory, and run 4's shard-permission truncation with why run 5 forked at step 46,000.
- **Corrects `archive/MANIFEST.md` §3**, which claimed `preserved-best/` held the only surviving weights: run 1's 268 enumerated checkpoints survive complete in `run1/`, and 231 of run 2's at the bundle root.
- **Boundary fix in `SegTime`** — `seg_for()` returns the last segment whose base ≤ cum, which mis-resolves any mark sitting exactly on a boundary: every segment's final step *equals* the next segment's `cumstep_base`, and seg 7's base additionally falls **inside** seg 6's span (run 5 forked from run 4 at step 46,000). All four boundary rows were taking `wallclock_iso` from the *following* run's log — off by 21 s, 46 s, 8 h 07 m and 9 h 56 m. `elapsed_and_clock` / `wall_at` now accept an explicit `segment`, which `import_probes` and `recompute_elapsed` pass; `seg_for` documents the hazard. (`elapsed`/`wall` were unaffected only because the pins are defined to coincide at exactly those points.) Verified by re-importing all five segments: exactly 4 fields changed, all `wallclock_iso`, and cum 857,769 now reads `2026-08-04T12:22:19` — matching that checkpoint's own header timestamp.
- **Guards against destructive re-runs** — `migrate v5` rebuilt the CSV from the markdown doc and would have **deleted all 761 imported rows**, and separately blanked the 80 measured `elapsed_train_sec` values for segments 0–2 (whose logs died with the deleted VM, so SegTime resolves them to ""). It now rebuilds only doc-sourced segments, carries later segments through untouched, and never replaces a real reading with a blank. `recompute` would likewise have moved `elapsed_train_sec` while leaving `wall_sec` stale, making their difference a meaningless "clamp measurement"; both now move together. Both verified in a `DCM_DASH_ROOT` sandbox.
- **Corpus manifests restored** — `master.py` derives the `epochs` column and the corpus summary table from `~/Library/Application Support/DrewsChessMachine/Corpora/<id>/corpus.json`, which this Mac never had (it only ever read the bundle's shards via `--replay-corpus`, which registers nothing). Regenerating the dashboard here therefore blanked `epochs` for all 14 corpus-backed runs and emptied the corpus table — silently, since `_load_corpora` skips a corpus whose directory is gone. The three manifests were copied across; every run's `epochs` is restored byte-identical (qeu8 9.6804, qeu8e 10.3591, mini2b 1.5765), and v5 now reads **5.291 epochs** for the full lineage — independently corroborated by the new compute axis at 110,949,479/20,935,171 = **5.300**. Worth noting the fragility: run config is versioned in `registry.json` but corpus config is per-machine, so the same repo renders differently on different machines with no warning.
- **Known limitation, not introduced here:** `replay.py` cannot run under `python3 -I` — it does `from _schema import FIELDS`, and `-I` (implying `-P` and `-E`) strips the script's own directory from `sys.path` and ignores `PYTHONPATH`. Use plain `python3 replay.py`; `master.py` is unaffected.
- **Data safety** — run 4 and run 5 session logs gzipped into the bundle's `archive/logs/` (integrity + line counts verified, originals kept); `~/Library/Logs/DrewsChessMachine/` is excluded from Time Machine, so those gz copies were the missing coverage. 335 root checkpoints hardlinked into `run2/`…`run5/` by verified `model_id` (collision-free names, zero extra bytes). Full verified backup at `~/v5-consolidation-backup-20260811/` (checksum pass: zero differing files).

## 2026-06-28 CDT — Corpus-replay resume (Phase 1): `--start-shard` / `--start-game-index` + self-describing checkpoints (`11241ce`)

`--replay-corpus` can now RESUME the corpus stream near where a prior run stopped, and its checkpoints record where they were so a future run can continue. (Phase 2 — exact buffer reconstruction + momentum-refill warm-up — is deferred. Corpus-replay only; self-play resume is unchanged, still via `.dcmsession`.)

- **`--start-shard N`** — begin at 0-based shard sequence N (the `NNNNN` in `shard-NNNNN.dcmgames`); skips shards `0…N-1` on the first pass, full coverage after the epoch wrap.
- **`--start-game-index N`** — begin at a 0-based global within-epoch game index; resolved to `(shard, within-shard offset)` via per-shard game counts. Mutually exclusive with `--start-shard`.
- **`GameCorpusShardIO.readSealedCounts`** — cheap trailer-only `(gameCount, plyCount)` read (64 B, no full-shard decode) for the per-shard count index.
- **`nextGameWithinEpoch`** cursor tracks the resume point; logged on every autosave/final save (`… nextGame=N shard=S epoch=E …`) and written into the safetensors `__metadata__` as `replay_corpus_id`/`_path`/`_next_game_index`/`_epoch`/`_populated_plies`/`_capacity` + `built_by_build`/`_git`, via a new optional **write-only** `SafetensorsModelIO.encode(resumeMetadata:)` (additive — existing save/load byte-unchanged, reserved keys protected, decode ignores unknowns).
- **Strict arg validation** — every recognized `--replay-corpus` flag hard-errors on a missing or unparseable value; unknown flags and stray tokens error too (no silent defaults — a typo'd `--start-shard 9x` can't silently start from shard 0). Resume bounds + mutual-exclusion are checked BEFORE the network build, so a bad arg fails in milliseconds rather than after an MPSGraph build.

Correctness (independently reviewed + runtime-validated): the epoch-completion wrap resets the cursor *before* the limit-return (no out-of-range `nextGame=totalGames`/`shard=count` metadata on a finished pass); the cursor re-anchors from the cumulative counts on every shard load, so an unreadable-shard skip can't desync the saved resume index. Files: `CLI/CorpusReplayRunner.swift`, `Persistence/GameCorpusShard.swift`, `App/DrewsChessMachineApp.swift`, `Persistence/SafetensorsModelIO.swift`.

## 2026-06-28 CDT — Architecture v5: per-block output LayerNorm (`v5_5block_7x7_lnout`) (`11241ce`)

New optional per-block **output normalization** (`BlockGroup.outputNorm: BlockOutputNorm?`, cases `none` | `layer_norm`), orthogonal to the skip-merge mode: when set, the block returns `LayerNorm(merge)` — a channel-wise LayerNorm over C at each board square (ConvNeXt convention, per-channel learnable γ/β, **no running stats**), applied after the skip merge/projection. `ChessNetwork.layerNorm` recomputes mean/variance per-forward over axis [1], so it is byte-identical at train and inference — that is the point: it re-centers the clean-add residual stream every block, killing the v4 highway mean-drift **without** reintroducing BatchNorm's train/eval running-stat gap (`v5` = `v4` + this LayerNorm).

New preset `v5_5block_7x7_lnout` = the `v4_5block_7x7` recipe (authored by *mutating* it, so it tracks future v4 changes) + LayerNorm on every block; adds 2·C params/block (γ/β): 8,445,748 → **8,447,028**. `architectureVersionLabel` returns 5 when any group carries an output norm (post-dates the pre/post v3/v4 split, so it wins). `weightTensorPlan` appends `res_ln.weight`/`res_ln.bias` LAST in the block, mirroring the builder's append order (the index-aligned save/load contract); `groupSummary` gains `, out:layer_norm` only when present, so v3/v4 summaries — and their golden-string tests — stay byte-identical. Build-New-Model gets an output-norm picker + an `ArchitectureDiagramView` line. New tests pin the plan/param count, tensor order, version label, and a GPU build+forward. Empirically the v5 run cleared the 5–9k inference-collapse zone every v4 variant died in and reached new probe-pElo highs (≥1415).

Files: `Network/NetworkArchitecture.swift`, `Network/ChessNetwork.swift`, `Persistence/ArchitecturePresetStore.swift`, `App/UpperContentView/{BuildNewModelView,BuildNewModelModel,ArchitectureDiagramView}.swift`, `DrewsChessMachineTests/BlockGroupArchitectureTests.swift`.

## 2026-06-28 CDT — ReZero α soft-bound: `C·tanh(α/C)`, `C = α₀ = 1/√N` (`11241ce`)

The per-block ReZero scalar `α` (`*_res_scale`) is now **soft-bounded in the forward** through `C·tanh(α/C)` before it scales the residual branch, with asymptotic ceiling `C = rezeroTanhCeilingMultiple · α₀` (multiplier **1.0** → `C = α₀ = 1/√N`). `ChessNetwork.residualBlock` builds `C·tanh(α/C)` (`*_res_scale_tanh`).

Motivation (FINDING): `α` is trainable, **un-decayed**, and was used raw with no transform — the one parameter with a one-way ratchet and no restoring force. On a from-scratch `--replay-corpus` run it ran away from its `1/√N` init to **~30+** over ~4–8k steps, drowning the identity skip, compounding the residual stream to ~10⁶ (bn1 running-mean) and collapsing inference (probe pElo 895→~450, nll past `ln 4864`). bf16 was tested and **ruled out** — full-fp32 compute on the broken weights stayed broken, so the damage is in the function; the train-vs-inference split is a running-stat-vs-batch-stat mismatch. Two earlier fixes failed and shaped the final form: a **hard clamp** `[0, C]` at `C = 4.5·α₀ ≈ 2.0` had a dead zone past C (stored α drifted 2.0→2.27 while pinned) and C≈2.0 was already in the degraded regime (tower broke, then a slow noisy recovery to a mediocre ~650); a **`C = 1.0` tanh** trained beautifully (pElo 1015 @4k, best of any run) then broke ~5800 — the raw α ratchets regardless of the bound, so the *effective* α saturates AT C on every block, and `C = 1.0` gives `Σα² ≈ 4.5` (4.5× the variance-preserving target). Hence `C = 1/√N`: with all N blocks saturated at C, `Σα² = N·C² = 1`. tanh (vs hard clamp) keeps the gradient alive everywhere so α settles in the interior rather than pinning. Current v5 run (step 36k): raw α 0.53–0.99 (ratcheting as expected), effective α 0.37–0.44 — all below the 0.4472 ceiling, none pinned — Σαeff² 0.84 (bounded, variance-safe). Does **not** recover an already-runaway checkpoint (its convs adapted to the large α — retrain required). Full write-up + the failed-run tables in `documentation/rezero-alpha-clamp.md`.

## 2026-06-28 CDT — Tooling: `--new-model` fresh-net mint + probe `policy_logit_abs_max` (`11241ce`)

`--new-model --preset <name> [--out-model <path>]` (`NewModelCLI`): headless pre-flight that builds an untrained net from a preset and writes it to `.safetensors`, then exits — a fixed, reusable `--start-model` for byte-identical A/B run starts. Mints the ModelID on the main actor, runs the GPU build off-actor (forward-only — coexists with a running trainer), refuses to overwrite, and verifies exported-tensor count == plan. Dispatched **before** the `--replay-corpus` handler (both read `--preset`).

`ProbeModelCLI` now emits **`policy_logit_abs_max`** (mean over the battery of the per-position max |raw policy logit|, matching the trainer's `pLogitAbsMax` diagnostic) and **`policy_logit_abs_max_peak`** (worst single position) — a probe-side read on logit blow-up. `SessionController.runBatch` returns the per-position array (`logitAbsMaxPerPos`); error/empty paths return `[]` and the emitter slices defensively.

Files: `App/NewModelCLI.swift` (new), `App/DrewsChessMachineApp.swift`, `App/ProbeModelCLI.swift`, `App/SessionController+TacticalProbe.swift`.

## 2026-06-23 CDT — Charts: sampled-batch overlays + single-flight analyses (`52104f5`, `68f66d7`)

Two trainer-side series now overlay the self-play tiles (`52104f5`): the position-weighted **mean game length** and **realized draw rate** of the minibatches the trainer samples from the replay buffer, drawn in blue over the existing orange self-play series so "what self-play produces" reads against "what the trainer consumes." The realized batch composition is read off `ReplayBuffer.lastSamplingResult()` in `trainStep` phase 1 (valid every step — the uniform fast path tallies it too), threaded through `TrainStepTiming` into two new 512-step rolling windows in `TrainingLiveStatsBox` (NaN-guarded for the random-data sweep path), and carried through `TrainingChartSample`/`TrainingBucket` to two new tiles (`GameLengthChart`, `DrawRateChart`, replacing the prior single-series `MiniLineChart`s). Also on the `[STATS]` line as `sampBatch=(len=.. D=..)`. The two series are deliberately not level-comparable — self-play is per-game over a 60 s window, the batch series per-position over a 512-step window, so the batch lines sit higher and diverge further when the draw-cap / length-tilt sampling constraints are active, which is the signal.

The Debug-menu **analyses are now single-flight** (`68f66d7`): `beginAnalysis`/`endAnalysis` on `SessionController` gate on an observable `runningAnalysisLabel`, so a second press while one is running gets a non-blocking "already running" alert and bails, while the first pushes an "Analyzing <label>…" status row. Each entry takes the guard after its precondition and clears it from the detached task's `defer`, so it ends on every exit path. (`dd879b4` was incidental build-counter/pbxproj normalization — no functional change.)

## 2026-06-20 CDT — Self-play game corpus: recording, offline replay, PGN import (`f0c0012`, `0ad27b3`, `c4243b5`, `461c95c`, `049e94f`, `5a93c54`)

The corpus record/replay feature designed in ROADMAP.md ships across six commits (logic-reviewed under a no-build constraint at commit time). An architecture-independent **game corpus** stores move lists, not encoded tensors (~2 bytes/ply vs ~7.7 KB/pos for encoded basic30 — 80M plies/h is ~160 MB/h, not ~600 GB/h), so the same corpus trains any network shape and external PGN imports later.

- **Format + store (`f0c0012`).** `GameRecord` = start position + 2-byte packed moves + W/D/L outcome (+ optional termination reason); the `PackedMove` codec uses an explicit-switch promotion map so the on-disk format can't drift if `PieceType` is reordered. Shard files: fixed 256-byte front header, CRC-32-framed records, a 64-byte SHA-256 trailer appended at seal (pure-append; seal facts live in the trailer, not backfilled). Per-record CRC for open-log recovery, whole-shard SHA for sealed integrity. `GameCorpus` is a standalone `Corpora/` store (never embedded in a session folder) with one provenance-only `corpus.json` (append-only `sources[]`), soft-byte-target shard rotation cut at whole-game boundaries, and crash recovery on open.
- **Recording (`0ad27b3`).** Gated by a new default-off `recordSelfPlayGames` `@TrainingParameter` (registry 59→60), `CorpusRecorder` tees every kept (post-draw-filter) self-play game off `BatchedSelfPlayDriver.handleGameEnds` to the single-writer corpus via a private serial queue — best-effort, never blocking the hot path or propagating an append failure into training.
- **Offline replay (`c4243b5`).** `--replay-corpus` (repeatable) + `--epochs` run a dedicated headless train-only mode (no self-play, arena, or promotion). `CorpusReplayFeeder` replays games through the exact `ActiveGame` staging + reverse-ply flush path self-play uses, so a replayed position is byte-identical to the original; `CorpusReplayRunner` step-locks the SGD loop, feeding `K = batchSize / replayRatioTarget` positions per step. Params are snapshotted on the main actor into a Sendable struct so the off-actor GPU work never touches the `@MainActor` singleton. (`--start-model` for replay is not yet wired — a fresh net is used; the cross-arch A/B use case works today.)
- **Provenance (`461c95c`).** Additive Optional `recordingCorpusID` on `SessionCheckpointState` + a `[RESUME-PARAM] recording_corpus_id` line; `results.json` carries `recording_corpus_id`. A resumed run starts a fresh corpus rather than appending (the non-latest fork/warn flow stays a ROADMAP follow-up).
- **PGN import (`049e94f`).** `--import-pgn` streams a `.pgn`/`.pgn.zst` (via `zstd -dc`), matches each SAN token against the engine's legal moves, and replays through `ChessGameEngine` into a corpus. Standard-start games only; filters `--min-rating` / `--max-games` / `--min-plies` / `--time-control`.
- **Usage (`5a93c54`).** The `--help` banner gains an offline-replay / PGN section with worked examples for the four common scenarios (cross-arch A/B, same-init hyperparameter A/B, Lichess import, multi-epoch replay).

Same day: two self-play chart tiles — game length + draw rate from the rolling `ParallelWorkerStatsBox` snapshot (`fd8cee5`) — and a batch of code-review fixes (`3016060`): the `value_label_smoothing_epsilon` pre-feature resume resolver, a status-checked split working-weight-sync GPU pass, `ModelCheckpointFile.encode` refusing to write a `.dcmmodel` the decoder can't resolve, a stable `InputEncoding` header tag on the replay buffer (reusing the former zero pad — no version bump), one-time preset-folder scan caching in Build-New-Model, and the wide-set OVERALL summary fold cached per snapshot.

## 2026-06-19 CDT — Network: feature-skip (long concat skip) architecture axis (`449f625`)

Optional, defaulted-off `FeatureSkip` on `NetworkArchitecture`: a single long concat skip carrying the stem output to the policy and/or value heads and/or the final block. Two fusion modes — `concat_direct` (each routed consumer reads `concat([tower_out, source])`, widening its own first conv in place; no new tensors) and `compress_conv_bn_relu` (one shared 1×1-conv→BN→act compresses the concat back to tower width, head-only). Off configs build **byte-identical**: same `weightTensorPlan`, `parameterCount`, and golden summaries, and all existing saved models load unchanged. Adds the `v4_5block_7x7_fusion` preset, Build-screen controls + diagram marker, and dual-contract tests (`parameterCount == plan element sum`) for both modes and the final-block destination. Also forces `ARCHS=arm64` for all configs (the x86_64 archive build hit an Intel-only `Float16.bitPattern` in `writeScalarFeed`; this app is Apple-Silicon-only) and caps the About popover in one `ScrollView` so the architecture diagram no longer clips.

## 2026-06-18 CDT — Testing: full suite in the default test plan (`dbf6ee5`)

Adds `DrewsChessMachine.xctestplan` with no selected/skipped tests so the test target runs **everything**, wired into the scheme + project, and drops the stale single-test scheme selection. Records in `macos27-beta1-mpsgraph-findings.md` that the full suite is green on macOS 26.5.1 (808 passed, 0 failed, 1 env-gated skip) while the `MacOS27NaNIsolation` / `FP16ComputePath` tripwires fail by design on macOS 27 beta 1.

## 2026-06-17 CDT — fp16 entropy-path NaN fixes + 7-day code-review pass (`98f1a4d`, `0d3cfa8`, `169d2ce`, `3d94a05`, `aac15f7`)

Follow-ups to the fp16 entry below. Two **universal fp16 underflow NaNs** in the policy-entropy path fixed (`98f1a4d`, not macOS-27-specific): the illegal-move masked-logit bias `-1e9` overflows fp16 (max finite 65504) to `-inf`, giving `0·(-inf)=NaN` at every legal cell — use a dtype-representable `-3e4` under fp16, `-1e9` byte-identical for bf16/fp32; and the entropy `eps=1e-7` is an fp16 denormal that flushes to zero (`log(0)=-inf`) — compute the entropy log-path in fp32. With both fixed the fp16 forward, entropy, and total loss are finite; a separate fp16 **backward** gradient overflow remains (deferred for re-baselining on a pre-macOS-27 device). The **7-day code-review pass** (`0d3cfa8`) hardens the fp16/block-groups/dropout/picker window: the legal-mass alarm no longer clobbers the divergence-suspend banner; `dropoutRate` surfaced in `results.json`; `pushDropoutRateToGraph`'s `graph.run` serialized under `weightAccessLock`; the SE `maxTensorElementCount` ceiling raised to `2·c·c`; the block-group editor keyed on stable UUIDs; an atomic single-winner claim shared across the termination paths; plus new `DropoutGraphWiringTests` (scaffolding present in training, absent in inference) and `FP16Bf16NarrowEquivalenceTests`. Concurrency/cleanup: `pushDropoutRateToGraph` reads its MPS scaffolding through `self.network` to clear nine Swift 6 capture diagnostics (`169d2ce`), `SessionPickerModel`'s scan closure captures `self` weakly (`3d94a05`), and a dead `dtype` binding in `feedsForBatch` is removed (`aac15f7`).

## 2026-06-17 CDT — fp16 (float16) compute precision: inference-ready, training NaNs (`b25f37e`)

`ComputeDataType` gains a `.float16` case alongside `.float32` / `.bFloat16`, selectable per model in Build-New-Model (it's a `ComputeDataType.allCases` picker, so it surfaced with no UI change) and embedded in the safetensors metadata. The plumbing was already ~80 % present — `.float16` branches existed in `makeWeightData` / `decodeWeightData` / the array-form `readFloats` / `bytesPerWeightElement` / `weightRelativeEpsilon` — so this wires the four remaining touchpoints: the `mpsDataType(for:)` mapping (ternary → exhaustive switch), the `readFloats(into:)` hot-path readback (vImage `Planar16FtoPlanarF`, previously a `fatalError`), and the trainer's `writeRealValuedFeed` / `writeScalarFeed` host-side narrows (vImage bulk / native `Float16` scalar). The in-graph casts and the fp32-master mixed-precision optimizer path are dtype-generic (keyed on `dtype != .float32`), so fp16 inherits them unchanged; config-D `bf16CastInForward` correctly stays bf16-only. A full audit confirmed no hardcoded `.bFloat16` cast targets leak into the fp16 path.

**(FINDING) fp16 is inference-only on this stack.** A real fp16 forward pass is finite and well-formed, and an fp16 model round-trips bit-exact through the safetensors save (incl. the forward-verify gate) / load path — both tested and passing. But a real fp16 `trainStep` diverges to a **NaN gradient on the very first step at every batch** (worse than bf16, whose batch-1 cell is finite): the forward CE components come back finite while the aggregate loss and gradient norm are NaN, so the overflow is in the fp16 backward and/or an auxiliary loss term (entropy / illegal-mass), not the fp32-accumulated CE reductions. fp16's exponent range is far narrower than bf16/fp32; viable fp16 training would need loss scaling and/or fp32 computation of the loss + aux terms. This and every other MPSGraph issue on the Xcode 27 b1 / macOS 27 beta stack are now collected in `documentation/macos27-beta1-mpsgraph-findings.md`.

**Tests.** `FP16ConversionTests` (vImage-vs-native narrow agreement across ties/overflow/subnormals, `makeWeightData`↔`decodeWeightData` roundtrip, both `readFloats` overloads, `mpsDataType` exhaustiveness, metadata, JSON persistence) all pass. `FP16ComputePathTests` forward-smoke + safetensors-roundtrip pass; the two `trainStep` cells **fail by design** as documented tripwire markers (pinned out of the default scheme run, like the `MacOS27NaNIsolationTests` cells) — they flip green if fp16 training is ever made viable.

## 2026-06-13 CDT — Code-review fixes: empty-block_groups crash, NaN-multiplier trap, dropout-resume regime, picker edge cases (`54e3ca3`)

High-effort review of the 4-day block-groups/dropout/picker window turned up several bugs, now fixed with regression tests (729 tests green). Correctness: (1) `NetworkArchitecture.init(from:)` now **rejects an empty `block_groups` array with a thrown `DecodingError`** instead of decoding an arch whose stem/head accessors `preconditionFailure` — those accessors are read by `SessionManifest.extract` (on the picker's background queue) and the `SafetensorsModelIO` load path **before** `validate()`, so a malformed `session.json`/`.safetensors` previously crashed the app (picker scan, `--probe-model`, `--start-model`) instead of surfacing a catchable error. (2) `validate()` rejects a non-finite dropout multiplier via a new `mustBeFiniteNonNegative(Float)` error case; the old code built the error with `Int(multiplier)`, which **traps on exactly the NaN/∞ values it meant to reject**. (3) `dropout_rate` resume gained a pre-feature fallback (`resolvedDropoutRate`, = 0 when `saved == nil`) matching momentum/illegal-mass/etc., so resuming a pre-dropout session no longer injects the live rate into a run that never used it. Session-picker display fixes (all in `SessionManifest`): partial draw-counter block reports nil (not a misleadingly-low total); empty `arenaHistory` no longer masks the probe's arena count; `pElo` walks back to the last **finite** tick; promotion-count fallback tolerates a non-`[[String:Any]]` arena-history shape. `maxTensorElementCount` now bounds the `fc_bottleneck` policy FC so a valid such model isn't rejected on load.

The review also confirmed (refuted as non-bugs): the `post-promotion` log label vs the single-token `promote` on-disk trigger (folder-name parse is correct); the deliberate GPU `status == .error` check (`834d72c`); and that legacy `.dcmmodel` archHash collisions for mixed towers are unreachable (mixed towers persist only as safetensors with the full embedded config).

## 2026-06-12 CDT — Block groups: heterogeneous towers with per-group widths + architecture diagram (`73a1bdd`, `120f46b`)

The tower is now an ordered list of **block groups** — each a count plus a complete block recipe (channels, both conv kernels, SE style/ratio, ReZero + α-init, activation function + style, skip merge, per-group dropout multiplier) — replacing the ten uniform block fields on `NetworkArchitecture`. The engine consumes only the flattened `expandedBlocks`; groups are authoring/persistence structure. Width transitions (WRN staircase) insert a bias-free **1×1 skip projection** consuming the shared pre-activation (He v2) on pre-act blocks, appended LAST in the block's tensor order — mirrored exactly by `weightTensorPlan`, so uniform towers keep today's layout bit-for-bit (the five presets' historical parameter counts and tensor counts reproduce with those tests unmodified). Encode writes only `block_groups`; legacy uniform keys decode forever into a single group, so every existing file loads unchanged. `architectureSummary` now renders EVERY attribute of every group explicitly (no silent defaults; golden-string tests pin the form). Dropout gains one mask-shape tensor per distinct width and a per-group multiplier composed with the live rate variable (multiplier 1 adds zero ops). Analyzer fan-ins/shapes/drift references derive from each block's own spec. Phase B: the Build-New-Model screen gets a per-group editor (move/duplicate/remove/add, per-group α mismatch flag vs 1/√(total blocks)) beside a live **ArchitectureDiagramView** — width-proportional cells, full per-group recipes, orange projection markers, per-segment parameter counts summed from the weight plan — shared by the draft pane and the About popover's live-network view. New GPU tests build + evaluate a mixed 64→128 tower and construct the trainer's full gradient graph through the projection. Design history (incl. stride added-and-dropped same day, two-level groups simplified to one level) recorded in `ARCHITECTURE_EXPANSION_PLAN.md`.

## 2026-06-12 CDT — Rich Load Session picker: manifest-at-save, legacy index cache, lineage grouping (`9939563`)

File > Load Session now opens a custom picker (SESSION_PICKER_PLAN.md) instead of the bare `.fileImporter` — the importer stays reachable via **Browse…** for sessions outside the default directory. Saves are grouped by run lineage (the ModelID tag parsed from the folder name), newest run first; each row shows date, trigger badge (fixed semantic colors: manual=blue, periodic=gray, promote=green, sigusr2=orange), steps, arenas/promotions, wide pElo, build, and disk size; the detail pane carries the four manifest categories (architecture, run/progress/lineage, performance, hyperparameters-at-save) plus Reveal in Finder. Load funnels into the same `session.loadSessionFrom(url:)` path as the importer. Data source: `CheckpointManager` writes a small `manifest.json` into every new `.dcmsession`, derived from the **exact** `session.json` bytes just written (single extraction code path; non-fatal on failure since the manifest is regenerable). Legacy sessions get indexed once from their ~16 MB `session.json` on a background queue, cached **outside** the immutable session folders (`…/DrewsChessMachine/SessionIndex/`, validated by size+mtime), and delivered to the sheet incrementally. Unreadable sessions render as visible error rows, never silently dropped. New tests: `SessionManifestTests` (UTC folder-name parsing, legacy + runtime-config architecture extraction, promotion-count fallback, manifest round-trip, unreadable-row identity) and `SessionPickerModelTests` (group/within-run ordering, unreadable retention, scan-directory URL derivation).

## 2026-06-12 CDT — (FINDING) Dropout A/B v2 from the trained 5K7Z champion: still no distinguishable effect at 600 steps

The four-arm repeat (0.00A / 0.00B replicate / 0.30 / 0.70, 600 steps each from the step-~498k 5K7Z champion via `--start-model`) landed the same null result as the random-init v1, now with a calibrated noise floor: full-trajectory wide-probe NLL deltas vs the control mean were −0.0005 (rate 0.30) and −0.0053 (rate 0.70), while the 0.00A/0.00B control pair itself split ±0.0028 with per-tick spread ~0.013–0.02; mean pElo 886–892 across all four arms. Masks were demonstrably active (mechanical training-side signatures differ by arm) and rate 0.70 remained completely stable on a trained net. Conclusion: the dropout machinery is validated end to end, but any regularization *benefit* is a long-horizon (tens-of-thousands-of-steps) question that a 600-step probe cannot answer.

## 2026-06-12 CDT — (DESIGN) Block-groups plan revised: two-level groups, per-block strides, explicit summaries (`f57fd62`)

`ARCHITECTURE_EXPANSION_PLAN.md` Feature 2 restructured: `BlockSpec` (full per-block recipe including both conv kernels **and strides**) → `BlockGroupEntry` (spec × count) → `BlockGroup` (name + entries + repeatCount) → tower, with the engine consuming only the flattened `expandedBlocks` list — groups are authoring/persistence structure only, and the skip-projection rule becomes purely per-block (any width change or stride product > 1). The first-block-only stride restriction is removed in favor of per-block (H, W) bookkeeping (ceil-division, floored at 1×1) + FC-policy-head validation. Summaries and the architecture diagram render every attribute of every entry explicitly (no silent defaults), with golden-string tests pinning the new form and a one-time old→new mapping note for ARCH_EXPERIMENTS.md. Uniform-tower bit-exact identity (existing checkpoints pass their embedded forward-pass verification under the new builders) is now a named validation item.

## 2026-06-12 CDT — Channel dropout (live-tunable) + headless A/B harness (`eacced3`, `600c016`)

Every training-mode residual block now carries a **channel (spatial) dropout** node at the WRN slot (between the conv2-side activation and conv2): one `[N, C, 1, 1]` Philox draw per block per step, keep-mask `u >= rate`, inverted `1/(1−rate)` scaling. Inference graphs contain no dropout scaffolding at all, so champion/arena/probe paths are untouched and the bit-exact save verification doubles as proof. The rate lives in a graph **variable** (no new feed requirements anywhere) and is a new live-tunable `DropoutRate` training parameter (drop probability, PyTorch/Keras convention — the description documents the retention-vs-drop trap): popover row under Decay, out-of-band graph assign onto the live trainer, `drop=` in the `[STATS]` reg group, optional `.dcmsession` field with three-way `[RESUME-PARAM]` hydration. Rate 0 is an exact identity at unmeasurable cost (step timing indistinguishable from the pre-dropout build). One field crash en route: deriving the mask shape via `shapeOf(stem output)` attached a gradient-less consumer to the trainable path and MPSGraph's autodiff hard-asserted at trainer build — the shape now derives from the input placeholder, and `DropoutGraphSemanticsTests` (rate-0 identity, slab masking + exact scaling, expectation preservation, gradient-equals-scaled-mask) locks the construction. Granularity decision record with rejected alternatives (unit/pinhole, DropBlock, stochastic depth) and references through 2023 lives in `ARCHITECTURE_EXPANSION_PLAN.md`.

The headless A/B harness: `--start-model <path>` loads a saved model as the starting champion under `--train` (trainer forks from it — N runs from one identical starting net), and `--training-step-limit <steps>` stops a run at an exact step budget (snapshot + exit, `termination_reason: step_limit_reached`). Both validated the same day across seven headless runs.

## 2026-06-12 CDT — (FINDING) Dropout A/B: masks verified active; ≈ zero effect at 600 steps from random init

Three 600-step arms (rates 0 / 0.30 / 0.70) from one random-init champion via `--start-model`, fully autonomous (SIGUSR2 checkpoint of the live session, arms, pointer restore, auto-resume). Plumbing verified end-to-end (per-arm `[PARAM]` graph application, `drop=` telemetry, byte-identical starting weights confirmed by matching first probe ticks); **rate 0.70 trains completely stably** (gNorm ~1.47, no entropy collapse) with ~38 of 128 channels surviving per draw. Across full trajectories with a noise-floor comparison, **no arm is distinguishable from control**: an infant net has no channel structure for dropout to destroy. A four-arm repeat from the *trained* 5K7Z champion (with a 0.00 replicate to calibrate run-to-run noise) was launched the same day. Reminder this finding bakes in: with continuous fresh self-play data there is little overfitting for classic always-on dropout to fight (see Liu et al. 2023, "Dropout Reduces Underfitting", for the modern scheduling reframe — reproducible by hand with the live-tunable rate).

## 2026-06-12 CDT — Wide pElo status cell, visible chip spinner, chart step labels (`6e4e233`, `ec43a27`)

New "Wide pElo" status-bar cell (latest wide-set battery puzzle-Elo, click opens the Lichess Probe Detail window); the session-status chip's spinner replaced with a custom arc (`ChipActivitySpinner`) because macOS's `ProgressView` spinner ignores `.tint` and was invisible on the tinted chip; the Training settings chip pinned to intrinsic width (no more "Traini…"). Chart headers in Training-vs-Eval and the probe-detail OVERALL charts now lead with the hovered/live sample's trainer step.

## 2026-06-11 CDT — Session resume: pre-feature fallbacks for absent parameter fields (`38272c2`)

A session file lacking a feature-introducing parameter field provably predates that feature, so the saved run trained without it. Resume now reproduces that pre-feature regime via testable `resolved*` statics on `SessionCheckpointState` (momentum, illegal-mass penalty, label smoothing, signed-advantage complement CE, max-plies, LR/momentum cycle) instead of inheriting the live default — which had silently switched a run's regime (the KbHZ resume loss jump when complement CE applied to a run that never used it). Each `[RESUME-PARAM]` log line records the three-way decision (from-session / defaulted / pre-feature-preserved).

## 2026-06-10 CDT — Fix two probe/training concurrency bugs: staging clobber + exportWeights/SGD race (`2e58830`)

Bug 1: the legal-mass probe sampled into the trainer's shared staging buffers, so during a trainStep cross-queue await the probe could overwrite the live batch that Phase 3 then trained against a stale `vBaseline` — it now samples into per-call scratch buffers. Bug 2: probe weight exports (candidate / legal-mass / tactical probes, analyses) ran `exportWeights()` reading the trainer's variables concurrently with SGD writes — now serialized. Both are training-hot-path correctness fixes.

## 2026-06-10 CDT — Build-New-Model: ReZero α-init mismatch warning + one-click fix (`c3eb430`)

The ReZero α-init field is seeded from the loaded preset and doesn't track block count, so a deep net built off a shallow preset silently keeps the shallow α. The Build screen now flags a drift from the depth-appropriate `1/√blocks` (`recommendedRezeroAlphaInit` / `rezeroAlphaInitMismatch`) with an orange icon + a "Use 1/√N = x.xxx" button — non-destructive, never auto-overwrites a deliberately-set value. (Later generalized to per-group in the block-groups feature.)

## 2026-06-09 CDT — Deep towers build & train without crashing (large graph-build stack) + GPU command-buffer error checking

Building a very deep network (~100+ residual blocks) and starting training crashed the process with an uncatchable `EXC_BAD_ACCESS (SIGBUS)` at a stack guard page. The crash was inside MPSGraph's reverse-mode autodiff: `gradientForPrimaryTensor` → `Autodiff::recursePartialGrad` recurses **depth-first over the op DAG, one native stack frame per op, inline on the calling thread**. The trainer builds that graph on a serial `DispatchQueue` whose worker thread carries the platform-default ~512 KB stack, and a deep tower overflows it — empirically a 100-block tower already overflowed; a 150-block tower recursed ~1,419 frames deep. Depth is the trigger, not width or parameter count (a 5-block 20 M-param net builds fine; a 150-block 3 M-param net did not).

**Build the gradient graph (and compile it) on a dedicated 64 MB-stack thread.** New `withLargeBuildStack(_:)` (`Utils/LargeStackBuild.swift`) runs a closure synchronously on a `Thread` with a 64 MB stack (~128× the dispatch-worker default) and rethrows its result; the caller blocks on a semaphore, so the serial discipline of whatever queue invoked it is preserved (nothing else runs on the trainer/network during the build) and the cross-thread hand-off needs no lock. The autodiff runs inline on the calling thread (confirmed from the crash stack), so hosting it on the big-stack thread is sufficient. Wrapped: the trainer gradient build (`buildTrainingOps`, at both init and `internalResetNetwork`), the trainer's executable `compile`, and the two inference compiles (`inferenceExecutable`, `valueBaselineExecutable`) — `compile` traverses the same DAG, so a deep champion could overflow on the self-play path too. A depth-estimate backstop (`ChessTrainerError.towerTooDeepToBuild`) raises a catchable error for towers beyond ~75 % of the 64 MB budget (~6,000 blocks) instead of letting them SIGBUS.

**GPU command-buffer errors are now surfaced, not swallowed.** After `commit()` + `waitUntilCompleted()` the trainer never checked `mtlCommandBuffer.status`/`.error`. `waitUntilCompleted` returns whether the GPU work succeeded or not, so a failed command buffer (out-of-memory, timeout, kernel fault — the likely failure mode for an oversized net) was silently swallowed and the result tensors read back as garbage, surfacing only later (if at all) as a non-finite-loss trip with the wrong root cause. The training step now throws `ChessTrainerError.gpuCommandFailed` on a non-`completed` status. The value-baseline forward (`computeValueBaselineGPU`) is committed without a host wait (it overlaps the trainer step), so its buffer is retained and its by-then-settled status is checked on the next call, throwing `ChessNetworkError.gpuCommandFailed`. `executable.run`/`graph.run` sites are MPS-internal (no command buffer exposed) and surface errors their own way.

**Known remaining wall (inherent, not fixed here):** the *first* training step's `encode` lazily compiles a Metal pipeline state (`MPSKey_Compile` → `MTLCompiler` → AGX) for every distinct op in the graph, serialized through the Metal compiler queue. At ~150 blocks that first encode takes minutes before step 1 completes; once the pipeline states are cached, subsequent steps encode instantly. This is an MPSGraph/Metal property, separate from the build crash, and applies to both training and inference compiles.

---

## 2026-06-09 CDT — `--arch-sweep` headless depth-benchmark CLI (`a0fd962`)

Investigation tool: builds a trainer at each requested block count and streams per-step timing JSONL. Resolved the deep-tower "hang" — steady-state training scales ~linearly (~3 ms/block, GPU at all depths), and the apparent hang is the one-time first-step Metal pipeline-state compilation, which scales ~quadratically with depth (6.9 s at 20 blocks → ~8 min at 140). Companion to the same-day deep-tower build fix.

## 2026-06-07 CDT — `full10Ply10Reps210` input encoding (`ec20c18`)

New `InputEncoding` case: 210 planes = `full10ply200`'s 200 stacked frames + the 10 `basic30` temporal-repetition planes appended at 200–209 (current position only). The reps are not stored in the replay buffer (same 20-plane frames as `full10ply200`); the inference path fills 200–209 from `GameState.recentRepetitionMask` and training recomputes them. `full10ply200` / `basic30` / `basic20` unchanged.

## 2026-06-06 CDT — `full10ply200` input encoding: 10-ply stacked history threaded through hot paths + UI (`1439f57`)

New `InputEncoding.full10ply200`: 200 planes = 10 stacked 20-plane `basic20` frames (current + 9 prior plies), each from the ply-N mover's perspective. The engine's `recentStates` window is supplied to every gameplay encode — self-play (`BatchedSelfPlayDriver`), arena (`TickTournamentDriver`), and inference (a new `recentHistory` param on the player path) — with absent (pre-game) frames left zero.

## 2026-06-06 CDT — Replay history reconstruction: store one frame per ply, reconstruct on read (`8e7ed83`)

`full10ply200` now stores each ply once as its mover-relative 20-plane frame (1,280 floats) instead of the full 200-plane stack (12,800) — a ~10× replay-RAM cut — and the trainer reconstructs the 200-plane input at sample time (decoupled stored stride vs reconstructed stride). `basic20`/`basic30` stored data + reconstructed output are byte-identical. (REPLAY_HISTORY_RECONSTRUCTION_PLAN.md.)

## 2026-06-06 CDT — Cyclical LR + inverse-coupled momentum scheduling (`95e0d54`)

`TRAINING_DYNAMICS_PLAN.md` §3: a repeating, global-step-keyed cycle for optimizer LR (geometric interpolation between endpoints) and Polyak momentum (linear, inverse-coupled) as a plateau-breaking super-convergence lever (Leslie Smith 1cycle family, adapted to open-ended self-play). `LRMomentumCycle` (pure Sendable/Codable + unit tests) drives 12 new `lr_cycle_*` / `momentum_cycle_*` training parameters; the cycle phase is a pure function of the persisted global step so resume is seamless; new Cycling tab in the training-settings popover.

## 2026-06-05 CDT — Model storage is safetensors-native + runtime-configurable architecture (foundation)

Branch `safetensors-storage`. Two linked changes, sequenced storage-format-first.

**Storage: custom `.dcmmodel` → safetensors.** New model/session weight files are written in the HuggingFace **safetensors** format (`.safetensors`), directly loadable by Python (`safetensors`) with no exporter step. A from-scratch, dependency-free Swift reader/writer (`SafetensorsFile`) matches the canonical spec (u64-LE header length + JSON header + contiguous F32 data); integrity is `__metadata__["content_sha256"]` over the data region (replacing the legacy trailing SHA). `SafetensorsModelIO` bridges the in-memory `ModelCheckpointFile`, embedding the full architecture (JSON), modelID, and provenance in `__metadata__`. The legacy `.dcmmodel` reader is retained (selected by `DCMMODEL` magic) so existing current-arch models/sessions still load; `saveModel`/`saveSession` write safetensors; `verifyModelFile`'s bit-exact forward-pass save gate is unchanged. Trainer files carry optimizer velocity as `opt.<trainable>.velocity`. (`bd056c0`–`ca91deb`)

**PyTorch-drop-in layout.** On disk the tensors form a real torch `state_dict`: FC weights transposed to `[out,in]`, biases 1-D `[N]`, conv `OIHW`, BN params `[C]`; the inverse transform on load restores the engine's native order (round-trip bit-exact). Materially-different modules carry flag tokens — `se_scalebias` (scale-and-bias SE, FC2→2C), `rezero_alpha` (learned residual scalar), `value.wdl_fc2` (3-logit WDL head) — so a torch consumer can't mistake them for stock parts. (`16cf999`)

**Runtime-configurable architecture.** Network shape (channels, block count, conv kernel, SE shape + reduction, value-head dims, compute dtype) is now a `NetworkArchitecture` value type instead of `ChessNetwork` `static let`s; `ChessNetwork(arch:)` builds any topology (verified: a 64-channel net builds + forward-passes). Fixed-by-engine fields (30 planes, 8×8, 76 policy channels, 3 WDL classes) are validated, not editable. Build any architecture without a rebuild via `architecture.json`. The static constants remain as the *default* arch for external callers, pinned to `NetworkArchitecture.current` by a guard test. (`b4619d9`, `d9bdd26`, `552930c`)

**Decoder hardening + review fixes.** The safetensors decoder (which sees external/hand-edited files) no longer traps on a `>Int.max` header length or an overflowing shape product — both throw cleanly, with regression tests for every typed error case + scalar/empty tensors. `validate()` rejects a zero SE reduction ratio unconditionally. The analysis export now describes the actual champion arch, not the build defaults. Plus three Lichess probe-compare fixes (nearest-set-size routing, dead-pin cleanup, accurate auto-compare help). (`524d59f`, `d593c2b`, `b585198`)

**Round-trip coverage.** Bit-exact tests for: model and session save/restore in safetensors; cross-format conversion both directions (legacy `.dcmmodel` ↔ safetensors); session-level legacy→safetensors migration incl. trainer velocity; plus a verified Python load of a Swift-written file. Suite 611/611.

**Status / remaining.** Storage + build-any-architecture are done and tested. Not yet wired: the trainer/candidate/arena nets still build the default arch (a non-default champion can be built but not yet *trained* — fails gracefully at fork); per-model compute precision; loading historical v3/v4 (old-arch) models (needs an `archHash→config` fallback + v3 builder + consuming the embedded config on load); CLI `--uci` build-from-embedded-config and `--playchess`. See `RUNTIME_ARCHITECTURE_CONFIG_PLAN.md`.

> **Update (2026-06-13):** most of the above "not yet wired" items have since shipped; this `Status / remaining` snapshot is kept only as the 2026-06-05 record. **Non-default-architecture *training* is done** — heterogeneous block-groups towers train end to end (the eBNC run trains a `stem 128 → 3×[3×3@128] → 3×[5×5@256]` net; see the 2026-06-12 block-groups entry and ARCH_EXPERIMENTS Experiment 7), so the "built but not trained / fails at fork" limitation no longer holds. **`--uci` and `--playchess` both ship** (`--uci` since 2026-05-29 `28cf394`; `--playchess` per `26c14e9`), loading weights through the embedded-config safetensors path. **Per-model compute precision is wired** too — `NetworkArchitecture.computeDataType` is honored by the graph builders (`mpsDataType(for:)`) and selectable in Build-New-Model. For the authoritative current phase list — including any remaining legacy-`.dcmmodel` v3/v4 old-arch load work — see `RUNTIME_ARCHITECTURE_CONFIG_PLAN.md`.

---

## 2026-06-04 CDT — Parallel 4,435-puzzle WIDE Lichess probe set (one batched eval) + probe timing

A second, much larger Lichess probe battery now runs **alongside** the existing 200-puzzle set as a fixed long-term yardstick: ~4,435 puzzles spanning rating 400–3200 (flat per-100 density 550–2800, mate-weighted), bundled as `lichess_probes_wide.json`. The 200-set is completely untouched — same data, same chart, same persistence — the wide set is purely additive. Feature commit `9818b66`; probe-timing follow-up in the same dated batch.

**One snapshot, one batched forward, split two ways.** Both batteries are driven by the single `LichessProbeWatcher` tick: the 200 + wide probes are concatenated (~4,635 positions) and evaluated in a SINGLE `evaluateBatched(count:)` off one weight snapshot, then the result rows are split back to per-set histories (`lichessProbeHistory` / new `lichessProbeWideHistory`). This replaces the prior per-probe serial loop with `TacticalProbeRunner.runBatch`; the combined board tensor is pre-encoded once and reused every tick (boards are static — only weights change), and the fixed batch size means the network's per-batch-size graph/buffers compile+allocate once and are reused (no per-tick reallocation). Numerically equivalent to the old serial path (inference-mode BN makes each position independent), so the 200-set's trajectory stays continuous.

**Start-of-training auto-export.** ~2 minutes after the trainer's step count starts advancing, both sets auto-export a snapshot to `…/Performance/LichessProbes/` tagged `training-start-set200` / `training-start-wide`, with the success window suppressed (`announce: false`) so nothing pops while unattended. `LichessProbeExporter.exportLatest` gained `tag:` and `announce:` (the manual "Export latest…" button is unchanged via defaults). These files are valid comparison snapshots, loadable later via "Compare…".

**Persistence + UI.** New Optional `lichessProbeWideHistory` on `SessionCheckpointState` (back-compatible — older `.dcmsession` files decode it nil and start the wide monitor empty), saved via `withProbeHistories` and restored alongside the 200-set under `[RESUME-PROBE]`. A second OVERALL trend chart for the wide set shows beneath the 200-set chart in the Lichess Probe Detail window.

**5 new `ProbeCategory` cases** (`lichessMateIn2`, `lichessDiscoveredAttack`, `lichessDeflection`, `lichessSacrifice`, `lichessPromotion`) so `themeToCategory` maps all 13 wide-set themes and the loader never hits its unknown-theme `preconditionFailure`; aggregation, the OVERALL fold, and the charts are all category-agnostic (keyed dynamically), so nothing else needed per-category code.

**Probe-cost telemetry.** Each tick now logs `[TACTICAL-LICHESS] timing n=<count> encodeMs=… snapshotMs=… gpuMs=… postMs=… recordMs=… totalMs=…`: encode (one-time board encode, ≈0 after the first tick), snapshot (trainer weight export+load, candidate target only), gpu (the batched forward + readback copy), post (CPU softmax + legal-mask + verdict fold over all positions), record (aggregate + history append + per-set summary log), and the whole-tick total. `runBatch` returns the gpu/post split; the watcher measures the rest.

Verified live (build 1642): the wide set ticks every 25 steps at ~15% argmax / pElo ~817 across all 13 themes, both auto-exports landed, the 200-set restored its 5,286-tick history intact, and training continued without throughput regression.

---

## 2026-06-01 CDT — Probe-monitor history persists across runs + step-indexed OVERALL charts

The Lichess (200-puzzle) and tactical probe monitors now **save and restore with the session**, like everything else; previously both histories were in-memory only and reset on every launch. And the Lichess Probe Detail window's two OVERALL charts (NLL, puzzle-Elo) now plot against **trainer step** instead of elapsed wall-clock seconds, matching the rest of the app's telemetry.

**Step-indexed x-axis.** `LichessProbeHistory.OverallTickSample` gained a per-tick `trainingStep`; the OVERALL trend chart's new pure helper `xPositions(for:)` plots against the step when every sample carries a non-nil, non-decreasing step (axis label "trainer step"), and falls back to tick index ("tick #") otherwise (e.g. a manual "Probe now" before training started). The old seconds axis made an 8-hour / 30k-step session read as "~500 across" — a rolling 120-tick window measured in seconds.

**Persistence (both monitors, full detail).** Two new Optional fields on `SessionCheckpointState` (`lichessProbeHistory`, `tacticalProbeHistory`), packed in `buildCurrentSessionState` via a new `withProbeHistories(...)` builder and restored in `startRealTraining` alongside the chart-data seed (so they reappear on Continue Training), both branches logged with a `[RESUME-PROBE]` tag. `ProbeResult` stays non-Codable; persistence stores a scalar mirror (`ProbeResultCodable`) plus the probe **name**, and reconstructs the full `ProbeResult` — including `probe.state` (the board) — by looking the name up in the immutable fixture sets (`TacticalProbeData.standardSet` / `LichessProbeData.largeSet`) on resume. So no `GameState` is serialized, `session.json` stays small, and the board popover still works post-resume. Top moves round-trip as UCI via the new `ChessMove.uci` (now the single source of truth, also used by `LichessProbeExporter`) ↔ `LichessProbeData.parseUCI`.

**Non-finite puzzle-Elo fix.** `OverallTickSample.puzzleElo` is `±infinity` (all puzzles wrong / all right) or `NaN` (no rated puzzles) by design — and the session's default `JSONEncoder` throws on non-finite Doubles, which would have aborted every save during early training (when `-inf` is the norm). It now encodes non-finite values as a string sentinel and round-trips them back exactly via a custom `Codable` on `OverallTickSample`.

Back-compat: the new session fields are Optional — older `.dcmsession` files decode them as nil and the loader starts the monitors empty (logged). A probe name that no longer resolves (e.g. a future re-curation of `lichess_probes_200.json`) is skipped on reconstruct, never crashes. New `ProbeHistoryPersistenceTests` cover the codable round-trips, the live `makeSnapshot`/`restore` path, and the x-axis helper.

---

## 2026-05-31 CDT — Canonical bf16 trainer = fp32 master weights (mixed precision)

The bf16 trainer path is now standard mixed precision: forward/backward still compute in bf16 (the speed), but the optimizer keeps an **fp32 master** of every persistent tensor and accumulates into it, re-deriving the bf16 working copy as `cast(master)` each step. This fixes the bf16 weight-ULP freeze — updates below ~0.8% of a weight's magnitude no longer round away — without giving up the bf16 matmul speed. No toggle / no enum: it's gated purely on `ChessNetwork.dataType != .float32` (under `.float32` the working weights *are* the master, so it collapses to the prior plain path).

**fp32 now (canonical bf16 path):** master weights (all trainables) + master BN running stats + the velocity buffer; the full optimizer update (grad cast→fp32, clip scale, momentum, decoupled weight decay, master accumulate) and the BN running-stat EMA (`0.99·m + 0.01·batch`); and the four optimizer-update scalars `lr` / `weightDecayC` / `μ` / `gradClipMaxNorm` (fp32 placeholders fed the raw `Float`, so e.g. `lr=1e-3` is exact rather than the bf16-narrowed `0.0009766`). The fp32 masters are **persisted** in the trainer session and restored on resume. **Stays bf16:** the working weights/BN-stats the forward graph multiplies, all activations, and gradients as first computed (cast→fp32 only at the optimizer boundary).

Contained to `ChessTrainer` (BN running stats handled trainer-side via the already-exposed `bnBatchMean/VarTensors`), plus one `syncMastersFromWorking()` call on the promotion path in `SessionController+Arena`. New fp32 IO helpers `ChessNetwork.readFloatsFP32` / `writeFloatsFP32`. **No checkpoint format/version bump:** masters are parallel to the existing `base` (`trainables + bnRunningStatsVariables`, same count) and the trainer payload is already fp32-on-disk, so `exportTrainerWeights` emits masters in place of `base` and `loadTrainerWeights` restores them and rounds them into the working weights; an old bf16-native trainer session still loads (its values seed the master, with no precision lost that the bf16-native run ever had). Full design: `HYBRID_FP32_MASTER_WEIGHTS_PLAN.md`.

**Status:** compile-verified (0 errors); **not yet runtime-tested** — landed while a training run held the machine (no app/test runs during training). Pending runtime validation: the "money test" (weights move at a tiny LR where pure bf16 froze), the `MomentumOptimizerTests` round-trip/velocity assertions under the master path, and a step-time/RSS comparison vs bf16-native.

## 2026-05-31 CDT — Value head widened: 16-channel conv + `1024→128→3` FC

Part of the same architecture-v4 fresh start (rides the existing v4 `archHash` — no separate version bump; v4 already refuses every pre-existing `.dcmmodel`/`.dcmsession`, and the value-head dims aren't in `archHash`'s scalar mix anyway). Addresses a structural bottleneck in the value head's spatial path.

**The change.** The value head's `1×1 conv` compressed the 128-channel trunk to a **single** channel before flattening, forcing the entire spatial value representation through one 8×8 scoring map and starving the downstream FC stack (the 1-channel BN was also a near-no-op). It now compresses to **16** channels — 16 independent learned scoring maps over the board — so the flatten widens `64 → 1024` and the FC stack goes `64→64→3` → `1024→128→3`. 16/128 is a deliberate middle ground between the old bottleneck and lc0's 32-channel value head, sized to stay a modest fraction of the net (value-head params ≈ 4.5K → 134K). Only *capacity* changed: the W/D/L head, the `[0, ln 6, 0]` bias init, and the derived scalar `p_win − p_loss` are untouched, as are the output shapes (`valueLogits`/`valueProbs` `[B,3]`, derived scalar `[B,1]`) — so every inference readback and the trainer's categorical-CE value loss are unchanged.

**Single source of truth.** New `ChessNetwork.valueHeadConvChannels = 16` / `valueHeadHiddenUnits = 128`; the `valueHead` builder, `parameterCount`, `NetworkWeightAnalyzer` (fanIn + convShape), `ValueHeadAnalyzer` (fanIn + FC2-column walk), and the init-std test all derive their dims from these two constants. The conv's input width now reads `Self.channels` instead of a hardcoded 128. The widened `value_bn` (now 16-channel) is now included in `NetworkWeightAnalyzer`'s dead-channel summary — the dynamic `gammaValues.count > 1` guard adapts automatically, and the stale "`value_bn` is 1-channel / excluded" comments were corrected. No optimizer/weight-transfer/BN-warmup change: those paths are generic over the live variable arrays, so the wider tensors flow through with no hardcoded counts.

---

## 2026-05-31 CDT — Default learning rate 5e-4 → 1e-3 (bf16 ULP floor)

Raised the default learning rate to `1e-3` and aligned the previously-divergent fallbacks to the same value. Motivation is the bf16 weight path (this branch): bf16 weight storage has a relative ULP of ~2⁻⁷ ≈ 0.8% of a weight's magnitude, so a single-step update smaller than that rounds away to a bit-identical weight. Learning rates in the `5e-5`–`5e-4` range produce largely sub-ULP — i.e. no-op — updates for normal gradient magnitudes, so `1e-3` is the sounder floor (still live-tunable up to 1.0; the running session already uses 0.01). This matches the `5e-4 → 1e-3` change already noted in `chess-engine-design.md` (sqrt-batch-scaling rationale for the 4× batch growth).

Four spots, previously a mix of `5e-4` / `5e-5`, now all `1e-3` (single source of truth): the `LearningRate` TrainingParameter default (the operative default a fresh install / `--show-default-parameters` reports), `ChessTrainer.init(learningRate:)` (test/fallback default), `SessionController.trainerLearningRateDefault` (resume fallback), and the LR text-field parse fallback in `TrainingSettingsPopover`. The `LearningRate` parameter description now notes the bf16 ULP floor. The proper long-term fix for bf16 trainability — an fp32 master copy of weights so sub-ULP updates accumulate instead of vanishing — is deferred (the branch is deliberately bf16-native).

---

## 2026-05-31 CDT — Architecture v4: pre-activation (ResNet v2) tower, scale-and-bias SE, ReZero

A from-scratch rebuild of the residual tower's internals. This is a fresh-start architecture — `ChessNetwork.architectureVersion` (new constant) is now mixed into `archHash`, so every pre-existing `.dcmmodel`/`.dcmsession` cleanly refuses to load (tensor shapes/counts also change: SE FC2 widens, a per-block scalar and a tower-end BN are added). No migration. Trainer-session resume across the boundary is intentionally impossible (the optimizer's velocity buffers are parallel to `trainableVariables`, whose count changed).

**1. Pre-activation residual blocks (ResNet v2).** Each block changed from post-activation `conv→BN→ReLU→conv→BN→[SE]→add→ReLU` to pre-activation `BN→ReLU→conv→BN→ReLU→conv→[SE]`, with a **clean identity skip** — `out = input + α·F(input)`, no activation on the sum. In v1 the skip passed through a ReLU every block, so the "identity" path was gated at each of the (now 12) blocks; v2 leaves the skip a bare add, creating an uninterrupted additive highway with un-gated gradient flow to depth.

**2. ReZero branch scalar replaces zero-γ.** Each block gets a trainable scalar α (`*_res_scale`, init `1/√numBlocks`) multiplying the residual branch before the add. This takes over depth-variance control from the old zero-γ `bn2` init (now removed — all BN init γ=1, and the `zeroInitGamma` flag on `ChessNetwork.batchNorm` is gone). Unlike zero-γ (branch dead at init, woken only by gradient), α≈0.29 lets every block contribute signal *and* gradient from step 1 while still holding the tower's accumulated variance ~O(1).

**3. Scale-and-bias SE.** The SE excite FC2 widened `32→128` to `32→256`, its output split into a `gammas` (scale) half and a `betas` (bias) half: `SE_out = sigmoid(gammas)·z + betas`. Sigmoid gates only the scale half (attention stays bounded in (0,1)); the bias half is added linearly, letting the globally-pooled signal also *inject* a per-channel offset rather than only attenuate. FC2 is now **Glorot**-init (it feeds the sigmoid — new `ChessNetwork.glorotInitDataFCInOut`); FC1 stays He (it feeds ReLU).

**4. Stem and tower-end boundaries.** The stem dropped its ReLU (now `conv→BN`): in a pre-activation tower the first nonlinearity belongs to block0's `BN→ReLU`, and the stem BN still bounds `x_0`, the skip highway's starting value. Because each block now ends in a bare conv-add, the tower output is an un-normalized linear accumulation, so a closing `tower_final_bn → ReLU` was added before the heads (the canonical v2 "post-activation at the very end").

Supporting/bookkeeping: `ChessNetwork.parameterCount` updated (wider SE FC2, +1 α/block, +`tower_final_bn`). `NetworkWeightAnalyzer` updated — Glorot init-L2 reference for `*_se_fc2_weights` (new `glorotInitL2`/`expectedInitL2`), `*_res_scale` drift-from-init reference = `1/√numBlocks` (replacing the removed `*_bn2_gamma`=0 case), a `tower_final` section, and the baseline-gate analysis now reads only the gammas half of the 256-wide FC2 bias. Stale comments in `PolicyHeadCorrectnessTests` (Test 3 init-legalmass, Test 7 gradient-connectivity) rewritten to reflect ReZero + the BN warmup; no assertions or test logic changed. Gradient/optimizer/weight-transfer/BN-warmup paths are all generic over the live variable arrays, so the new tensors flow through with no hardcoded counts. (Note: this lands on top of the earlier same-cycle `numBlocks` 16 → 12 reduction.)

---

## 2026-05-29 CDT — UCI mode for cutechess / external opponents (`28cf394`)

`DrewsChessMachine --uci` launches as a stdin/stdout UCI engine instead of the GUI; `--model <path>` selects a weight file, else the latest session's trainer loads via `LastSessionPointer`. Pre-flight runs before SwiftUI is created, so no window appears and the auto-resume countdown never fires.

## 2026-05-29 15:26 CDT — 16-block tower: depth doubling + zero-γ identity init + policy-head BN

Three architectural changes, taken together to make a deeper network train cleanly from scratch. This is a fresh-start architecture — `archHash` mixes `numBlocks`, so every pre-existing `.dcmmodel`/`.dcmsession` cleanly refuses to load; no migration.

**1. Residual tower doubled 8 → 16 blocks.** `ChessNetwork.numBlocks` 8 → 16. Parameters ~2,483,667 → ~4,934,867 (the tower is ~98% of the net, so the count nearly doubles; the policy-head change below accounts for the rest). At the default batch 4096, training-activation RAM roughly doubles (~5 GB → ~10 GB, unified memory) and per-step train time / per-move self-play latency each ~2×. Found and fixed a latent bug while doing this: the tower build loop and two loops in `NetworkWeightAnalyzer` hardcoded `0..<8` even though `numBlocks` existed — all now keyed off `ChessNetwork.numBlocks`, so the analyzer reports all 16 blocks instead of silently truncating to 8.

**2. Zero-γ identity init on each block's `bn2`.** Standard deep-ResNet "zero-γ" init: the last BN in every residual block initializes gamma to 0 (via a new `zeroInitGamma` flag on `ChessNetwork.batchNorm`) instead of 1, so each block starts as identity (`ReLU(input + 0)`) and the tower output equals the stem output regardless of depth. The conv weights underneath stay random He-init — they contribute nothing to the forward pass until gamma trains off zero.

*Why it was needed.* This is a **single-stage** tower (constant 128ch / 8×8, no downsampling stages), so unlike a multi-stage ImageNet ResNet there are no stage boundaries to re-normalize the residual skip-sum — variance accumulates monotonically across blocks. At 8 blocks the one-shot BN warmup masked it; at 16 it did not. Measured on a fresh 16-block `.randomWeights` net: inference-mode `legalMass/uniform` meanRatio collapsed to **0.112** (healthy 0.5–1.5), and the warmup-calibrated per-layer `running_var` climbed monotonically 0.8 → 3.9 across the tower. Training-mode meanRatio stayed healthy (0.73), confirming it was an inference/warmup-calibration surface of a depth-driven root cause, not a trainer defect — but a 0.112 init policy is the no-signal-self-play failure mode that can stall bootstrapping. Zero-γ kills the accumulation at the source (depth-independent init) and gives cleaner gradient flow from step 0. (One consequence: the residual-branch weights' gradient scales with γ, so while γ ramps up from zero their first updates fall below fp32 ULP and don't visibly move — additive params like betas/biases get order-1 gradients and do move, but the multiplicative weights don't budge yet. That's a property of the init, not a wiring bug. The `testEveryTrainableVariableUpdatesAfterOneStep` connectivity gate — renamed `testEveryTrainableVariableReceivesGradient` — now primes every `bn2` γ to 1.0 before its one-step probe, so full-magnitude gradient flows through every branch; a genuinely disconnected variable still receives exactly zero gradient and is caught.)

**3. Policy head gains a `conv → BN → ReLU` stage.** The policy head was a bare 1×1 conv on the raw tower output (no normalization), while the value head already had `conv → BN → ReLU`. That asymmetry is exactly why the value path stayed finite but the policy path went degenerate under accumulated tower variance. Inserted an intermediate 1×1 conv (128→128, no bias) → BN → ReLU before the final 1×1 conv (128→76), mirroring the value head and lc0's convolutional policy head; the final conv still emits raw logits (no BN/activation after — logits need free scale for the softmax). With change #2 this is belt-and-suspenders, but it brings the two heads into structural parity. Policy-head params 9,804 → 26,700.

Supporting/bookkeeping: added `ChessNetwork.parameterCount` (derived from the arch constants) and pointed the About popover's architecture + parameter lines at it instead of stale hardcoded text; `NetworkWeightAnalyzer.deterministicInit` now references 0.0 for `*_bn2_gamma` (drift-from-init correctness) and `fanIn` learned `policy_pre_conv_weights`. Save/restore, weight copies (promotion / trainer fork / arena & probe snapshots), and trainer optimizer (velocity) state were verified to scale automatically off the dynamic `trainableVariables` / `bnRunningStatsVariables` lists with count validation at load — no hardcoded tensor counts.

Also resolved test breakage on the way (all pre-existing on `main`, unrelated to the architecture except where noted): `TrainingParametersTests.test_registry_size` 43 → 46 (params added since the counter was last bumped); two `FENParserTests` malformed-input cases that were committed with wrong expectations (`wrongFieldCount` 5 → 4; a rank-overflow FEN that actually trips `rankFileSumMismatch` rather than `unknownPieceCharacter`); `RepPlaneProbeTests` now `XCTSkip` when no architecture-compatible champion exists on disk (they load a real champion, which the `archHash` change correctly rejects); and `testKAwareStratumSizingHandlesScarceDecisiveBuffer` was rewritten for the true-ceiling sampler (the old scenario asserted pre-true-ceiling fill-to-target behavior) to exercise the genuine degradation path — a decisive-scarce buffer whose decisive deficit reflows into draws.

---

## 2026-05-26 09:20 CDT — `maxDrawPercentPerBatch` becomes a true ceiling (was fill-to-target)

`ReplayBuffer.sample(...)`'s draw-stratum computation changed from a fill-to-target to a true ceiling. Old code (`ReplayBuffer.swift` ~line 1018):

```swift
let requestedDrawCount = Int((Double(pct) / 100.0 * Double(sampleCount)).rounded())
```

— always asked for exactly `pct%` of the batch as draws, regardless of the buffer's natural composition. When the buffer naturally had **fewer** draws than the cap (e.g. 30%-draws buffer with `cap=50`), the sampler **padded** the batch up to 50% draws by oversampling from the draw pool. And `pct=100` did not give "natural composition" — it set `requestedDrawCount = sampleCount` (all draws) unless every *other* constraint was also at its no-op value (`isNoOp` fast path required `maxPerGame >= sampleCount && targetMeanGameLengthPlies <= 0` simultaneously). There was no parameter value that produced "let the batch follow the buffer's natural draw share under the K cap." Confirmed broken via [BATCH-STATS] showing batch `D=50.0%` on a buffer with `D=58.9%` — the cap was binding correctly *in that direction*, but the symmetric case (buffer below cap → batch inflated to cap) was undetected.

New code computes the natural draw count under uniform-with-K-cap sampling and takes the min:

```swift
let reachableTotal = drawReachable + decisiveReachable
let naturalDrawCount = reachableTotal > 0
    ? Int((Double(drawReachable) / Double(reachableTotal) * Double(sampleCount)).rounded())
    : 0
let capAllowedDrawCount = Int((Double(pct) / 100.0 * Double(sampleCount)).rounded())
let requestedDrawCount = pct >= 100
    ? naturalDrawCount                              // pct=100 → no cap
    : min(capAllowedDrawCount, naturalDrawCount)    // true ceiling
```

Three cases now: natural < cap → take natural (cap doesn't bind); natural > cap → take cap (cap downsamples draws); `pct=100` → take natural regardless of other constraints. The slack-absorb path when the decisive pool is short (cap-exceeded fallback so the batch still fills) is unchanged — and `wasDegraded` still fires there because the resulting batch genuinely deviated from intent.

The `SamplingConstraints.maxDrawPercent` doc comment was rewritten to describe true-ceiling semantics. The existing `testSamplingResultReportsDrawStratumUndershoot` test (which expected the buffer to be padded up to the cap and flagged as "degraded undershoot") was the canary for the bug — replaced with `testDrawCapDoesNotBoostAboveNaturalRate` asserting that high cap on a low-draw buffer produces the natural rate, NOT padding, AND is *not* flagged degraded. Added `testDrawCapMatchesNaturalRateBelowCap` to pin the symmetric below-cap case directly.

**Why now.** The value-head pD was observed stuck at 0.498 across three monitoring ticks despite the resident buffer drifting from D=0.10 → D=0.61 over the session. Investigation showed every training batch was exactly 50.0% draws (per `[BATCH-STATS] outcome_pct`), because the cap-at-50 was being interpreted as fill-to-50. The value head was perfectly converged to its training data — the bug was that the training data composition was decoupled from the buffer. With the fix in place, batches will track the buffer's natural composition unless the cap is genuinely binding, which is what the parameter name and doc always promised.

Build green. Test suite not executed (DCM session is active — per project convention tests are deferred until the active session ends); test logic updated in `ReplayBufferSamplingConstraintsTests` to match the new semantics — the existing K-cap, draw-cap-binding-when-natural-exceeds, length-tilt, and slack-absorb-overshoot cases were not affected by the diff and should continue to work, and the two new tests above pin the previously-broken below-cap symmetry that's the whole point of this change.

---

## 2026-05-24 18:30 CDT — Complementary CE on the negative-advantage policy branch

`ChessTrainer.buildTrainingOps` now drives the policy gradient by a **signed-advantage split** with a complementary cross-entropy on the negative branch:

```
weightedCE = max(0,  advNorm) · CE(smoothedTarget,    p)
           + max(0, −advNorm) · CE(complementTarget,  p) · complementEnable
```

The new `complementTarget` mirrors the existing smoothed target with `(1 − ε)` of the mass on **the other legal moves** (`uniform_over_other_legals = (legalMask − oneHot) / max(1, |legal| − 1)`) and the same `ε · uniform_over_legal` smoothing share. Both terms are non-negative by construction so the total policy loss is bounded below by zero on **both** signs of advantage; equilibria are reachable on both sides — positive branch attracts `p(played) → 1 − ε + ε/|legal|`, negative branch attracts `p(played) → ε/|legal|`. Same raw-logits softmax base on both branches, so the `illegalMassPenalty` pressure stays in effect for both.

New live-tunable parameter `signed_advantage_complement_ce: Bool` (default `true`, Optimizer category) controls the runtime `complementEnable` scalar. Set false to revert to the legacy `max(0, advNorm) · positiveCE` clamp-on regime (only wins/positive-advantage samples teach), bit-exact. Persisted alongside the other optimizer parameters in `.dcmsession`; a `[RESUME-PARAM] signed_advantage_complement_ce: …` line is logged on both the "from session" and the "saved=nil (defaulted)" branches. `[STATS]` `reg=(…)` now reports `complCE=on/off`.

The earlier (commented-out) `max(0, advNorm)` clamp at the old line 2177 is gone, along with the 24-line stale comment block that described it as the canonical structural fix. The "structural piece 2" intro comment and the `policyLabelSmoothingEpsilon` docstring were rewritten to describe the signed-split formulation as the current bounded-below mechanism.

Motivation: the May 24 tactical probe ([TACTICAL] log) showed the 2B-trained champion *actively suppressing* free captures and pawn promotions on out-of-distribution positions — a fresh-init network ranks `Bxc6` at #2 and at least promotes the pawn (just to a rook), while the 2B-trained network ranks `Bxc6` at 11/13 and prefers a king sidestep over promoting at all. The "wins teach, losses contribute zero" regime amplifies whatever directions the win subset happens to favor (long maneuvering ending in eventual blunder) without any counter-pressure from "missing tactical wins is also bad." Complement-CE lets the (currently 11%/side) decisive losses contribute a real, bounded-below policy gradient.

---

## 2026-05-22 11:51 CDT — Arena surface window enlarged + axis labels reoriented along their axes (48511e8)

The 3D arena-surface sheet (`ArenaSurfaceView`) is enlarged 50% — frame `820×620 → 1230×930` ideal, `640×480 → 960×720` minimum. Its three `SCNText` axis labels were all built upright in the same plane, so "Ply →" and "Arena →" ran parallel along world X. The two ground-axis labels are now laid flat on the XZ plane, each running along its own axis: **Ply** is pitched −90° about X (glyphs along world +X); **Arena** is pitched flat, then nested in a holder yawed +90° about Y so its glyphs run along world Z. Because the holder yaw lands the glyphs on −Z, the Arena string leads with "←" so its arrow still points oldest→newest (+Z). The metric label stays upright above the Y axis. Verified visually after a rebuild — both ground labels read upright from the default 3/4 camera; nearest-to-viewer is the most recent arena.

---

## 2026-05-21 20:30 CDT — Learning rate 5e-4 → 1e-3 on the KbHZ run (FINDING)

`learning_rate` doubled from `5.0e-04` to `1.0e-03`, live-tuned on the still-running **`20260514-1-KbHZ`** lineage (build 1339, trainer `…-15`, champion `…-14`, step ≈ 435k). A manual session checkpoint was saved immediately before the change so the pre-bump state is recoverable. No source change.

**Why.** Training has plateaued: `gNorm` pinned at ~1.16 (clip 30 — 25× of headroom), `pEnt` frozen at ~1.71, `pLoss` flat at ~0.57, arena candidates hovering near parity (`#543` score 0.5088, elo +6, kept) with only infrequent promotions. `gNorm` is small because the gradients themselves are small — a flat loss landscape — and `gNorm` does not depend on LR, so this is a modest, low-risk attempt to traverse the flat region ~2× faster, not a claim the LR was "too low." Effective LR equals the base value here: batch 4096 is the `sqrt(batch/4096)` scaling pivot (×1.0) and the 500-step warmup is long finished. 1e-3 is still conservative for decoupled-SGD-with-momentum (μ = 0.65) on the 2.4M-parameter ResNet.

**What to watch (~500–1000 steps).** Healthy = `pEnt` unfreezes and drifts, `pLoss` starts moving, arena scores vary. Collapse = `pEnt` nosedives, `pIllM` climbs off ~0.013, `legalMass` falls off ~0.994 — revert to the saved checkpoint if so.

---

## 2026-05-21 18:39 CDT — draw_penalty: corrected backwards documentation, tightened range (1fe15da, 9314106)

The `draw_penalty` parameter description was backwards — it told the user to push the value *negative* to discourage drawing. The rewrite in `ChessTrainer` is gated on `drawPenalty > 0` (a drawn game's outcome `z` is rewritten `0 → −drawPenalty`), so negative values are a no-op and *positive* values are the contempt direction. The description was corrected, and the parameter range, the popover stepper bounds, and the popover-model validation were all tightened from `[−1, 1]` to `[0, 1]` so the dead negative half is no longer reachable (`1fe15da`).

A follow-up pass corrected four stale `ChessTrainer` comments that predated the WDL value head, the `max(0, advantage)` negative-branch drop, and the fresh-per-step baseline: the `drawPenalty` docstring (it is a *threshold on which salvaged draws reach the policy gradient* — it does not punish draws, and a constant value does not "wash out"), the `vBaseline` comment (the baseline is a fresh forward pass each step, not a stored ReplayBuffer column), the value-CE note, and a stale `[−1, 1]` range reference (`9314106`).

---

## 2026-05-21 18:25 CDT — Mid-run replay/loss parameter tweaks on the KbHZ run (FINDING)

Three live-tunable parameters adjusted via the Training Settings popover during the still-running **`20260514-1-KbHZ`** lineage — the same run as the 2026-05-16 gold-standard entry below, now at build 1339, trainer `…-14`, champion `…-13`, step ≈ 433k. No source change. Context: the buffer remains heavily drawn — latest `[STATS]` `pD ≈ 0.75`, emitted W/D/L ≈ 11 / 79 / 11 %, `comp` draw share 0.77, mean game length ≈ 118 plies (hard cap 160).

| time (CDT) | parameter (`id`) | change | effect |
| --- | --- | --- | --- |
| 18:16:04 | `max_draw_percent_per_batch` | 80 → **70** | Lowers the ceiling on drawn-game positions per training batch; freed slots go to decisive games, raising decisive-game weight in each minibatch. |
| 18:16:04 | `target_sampled_game_length_plies` | 175 → **999** | Both the old and new values sit above the buffer's natural mean length (~118 plies, hard cap 160), so the length-tilt long-game down-weighting was already inactive; 999 is an unambiguous "tilt off" sentinel. |
| 18:21:32 | `draw_penalty` | 0.000 → **+0.050** | Outcome value assigned to drawn games in the outcome-weighted policy loss: drawn-game positions now carry a small **positive** policy-gradient weight instead of zero. The parameter doc frames *negative* values as the draw-discouraging direction. |

---

## 2026-05-16 — **GOLD STANDARD** training run — KbHZ lineage, ~47 h stable training, 30-plane v3 net (FINDING)

This is the **current gold-standard reference run**: build-1093 (origin) through build-1178, trainer lineage `20260514-1-KbHZ-…` (champion currently `…-3`, trainer `…-4`), session `20260514-2-Ko63`. Started fresh on **2026-05-14 02:01:56 CDT** (origin log `dcm_log_20260514-020048.txt`, `[BUTTON] Play and Train` at 02:01:56 minted `20260514-1-KbHZ`), still running as of **2026-05-16 14:18** (latest `[STATS]` in `dcm_log_20260516-003734.txt`). Wall-clock since origin ≈ 60 h; **cumulative active training ≈ 47 h** (`elapsedTrainingSec=169181.55` in the 2026-05-16 16:27:30 periodic save, the gap from wall clock = closed/paused segments across the 19 segments in this run). By far the longest stable run to date — no policy-collapse alarm, no value-head collapse, no `gNorm` excursion, no manual abort. **Anchored as a line in the sand before the upcoming refactor**, so if a re-run from these parameters misbehaves we have the exact starting state recorded.

**Run health at snapshot (latest `[STATS]` 14:18, step 162987).** `pLoss=+0.7733` (outcome-weighted policy CE, well into the expected post-stability range), `pEnt=2.16` nats (masked policy entropy holding well below the `log(4864)≈8.49` uniform-init ceiling and above the 5.0 alarm), `pIllM=0.0366` (illegal-move probability mass — sub-percent, the post-56bc90a "should fall to ≪0.1" criterion is met), `legalMass=0.9670` / `top1Legal=0.99`, `gNorm=1.18` (well under the 30.0 clip), `vLoss=+0.6529` (CE, healthy mid-band of `[0, ln 3≈1.099]`), `vAbs=0.0932` with `pW=0.128 / pD=0.745 / pL=0.127` — value head is **alive**: `pD` has come off its `0.75` bias-init prior, draw collapse is not happening. `diversity=200/200 unique, diverge=1.6`. Replay buffer full at `1500000/1500000`, `bufUniq=0.98`. Self-play production 24M positions/hr at 4000 workers; consumer 15M/hr at batch 4096 — `ratio=(target=1.00 cur=0.61 auto=off delay=39ms)`, deliberately below 1.0 in this segment since the user pinned auto-adjust **off** during the bulk worker rampup. 178 arenas run, none promoted in the most recent segment (the candidate has been hovering at score ≈ 0.45–0.48 vs champion `…-3`; promotions earlier in the run drove `KbHZ → -1 → -2 → -3`).

---

### Snapshot — full current parameter set (sources: last `[RESUME-PARAM]` block + applied PARAM events + latest periodic save `session.json` at 2026-05-16 16:27:30)

| key | value |
| --- | --- |
| **Training math** | |
| `learning_rate` | `5.0e-04` (`·√b` scaling on, `warmup=500`) |
| `sqrt_batch_scaling_lr` | `true` |
| `lr_warmup_steps` | `500` |
| `momentum_coeff` | `0.65` |
| `weight_decay` | `1.0e-04` |
| `grad_clip_max_norm` | `30.0` |
| `entropy_bonus` | `2.5e-03` |
| `illegal_mass_weight` | `1.0` |
| `draw_penalty` | `0.0` |
| `policy_loss_weight` | `1.0` |
| `value_loss_weight` | `1.0` |
| `policy_label_smoothing_epsilon` | `0.10` |
| `value_label_smoothing_epsilon` | `0.013` |
| **Batching** | |
| `training_batch_size` | `4096` |
| `batch_stats_interval` | `10` |
| `training_step_delay_ms` | `0` (auto-adjust pinned off; user-controlled in this segment) |
| **Replay buffer** | |
| `replay_buffer_capacity` | `1500000` |
| `replay_buffer_min_positions_before_training` | `500000` |
| `replay_ratio_target` | `1.00` |
| `replay_ratio_auto_adjust` | `false` (manually pinned off ~46 h in) |
| `max_plies_from_any_one_game` | `10` |
| `target_sampled_game_length_plies` | `124` |
| `max_draw_percent_per_batch` | `75` |
| **Self-play** | |
| `self_play_workers` | `4000` (UI cap recently raised 1024 → 8192 — see commit `c9963dd`) |
| `self_play_delay_ms` | `0` |
| `self_play_draw_keep_fraction` | `1.00` |
| `max_plies_per_game` | `150` |
| `self_play_start_tau` | `1.00` |
| `self_play_target_tau` | `0.50` |
| `self_play_tau_decay_per_ply` | `0.007` |
| **Arena** | |
| `arena_auto_interval_sec` | `900` |
| `arena_concurrency` | `400` |
| `arena_games_per_tournament` | `400` |
| `arena_promote_threshold` | `0.53` |
| `arena_start_tau` | `0.60` |
| `arena_target_tau` | `0.20` |
| `arena_tau_decay_per_ply` | `0.020` |
| **Watchdogs** | |
| `candidate_probe_interval_sec` | `15.0` |
| `legal_mass_collapse_threshold` | `0.99` |
| `legal_mass_collapse_grace_seconds` | `600` |
| `legal_mass_collapse_no_improvement_probes` | `8` |

Architecture: v3 30-plane input, 4864-output policy, 8-block-resnet with SE attention + fully-conv policy head + 3-logit W/D/L value head. `arch_hash=0x13ba0b55`. Build at snapshot = **1178** (`git=79a6dba` dirty, branch `tmp/possibly-crap`). Run origin built on **1093** (`git=460ee0b`).

---

### Per-event parameter-change history during the run

Time = absolute CDT. Elapsed = wall-clock since the 02:01:56 origin (≈ 1.3× the cumulative active-training time). Step = nearest preceding `[STATS]` step number; `?` = pre-`[STATS]` interval at a segment boundary. No-op (`x -> x`) re-applications on segment restart are dropped; events where `old` is the post-resume default re-snap from a saved checkpoint (e.g. `maxPliesFromAnyOneGame: 2 -> N` repeating at segment starts) are kept as-is — they represent the singleton being re-pushed back to its desired user value after each resume.

| date | time | elapsed | step | parameter | change |
| --- | --- | --- | --- | --- | --- |
| 2026-05-14 | 02:18:42 |  0h16m |   1392 | `selfPlayWorkers` | 16 → 14 |
| 2026-05-14 | 02:19:37 |  0h17m |   1479 | `selfPlayWorkers` | 14 → 10 |
| 2026-05-14 | 02:20:19 |  0h18m |   1561 | `selfPlayWorkers` | 10 → 32 |
| 2026-05-14 | 02:21:15 |  0h19m |   1649 | `selfPlayWorkers` | 32 → 8 |
| 2026-05-14 | 02:21:52 |  0h19m |   1649 | `selfPlayWorkers` | 8 → 16 |
| 2026-05-14 | 02:22:44 |  0h20m |   1728 | `selfPlayWorkers` | 16 → 13 |
| 2026-05-14 | 10:09:33 |  8h07m |  38145 | `replayBufferCapacity` | 800000 → **1500000** |
| 2026-05-14 | 10:09:33 |  8h07m |  38145 | `replayBufferMinPositionsBeforeTraining` | 400000 → **500000** |
| 2026-05-14 | 10:13:59 |  8h12m |  38369 | `maxPliesFromAnyOneGame` | 2 → 4 |
| 2026-05-14 | 10:14:48 |  8h12m |  38451 | `maxPliesFromAnyOneGame` | 4 → 6 |
| 2026-05-14 | 10:14:48 |  8h12m |  38451 | `targetSampledGameLengthPlies` | 144 → 154 |
| 2026-05-14 | 10:32:39 |  8h30m |  38204 | `maxPliesFromAnyOneGame` | 2 → 4 |
| 2026-05-14 | 10:35:31 |  8h33m |  38451 | `targetSampledGameLengthPlies` | 144 → 174 |
| 2026-05-14 | 11:58:20 |  9h56m |  38693 | `maxPliesFromAnyOneGame` | 2 → 5 |
| 2026-05-14 | 11:58:20 |  9h56m |  38693 | `targetSampledGameLengthPlies` | 144 → 164 |
| 2026-05-14 | 12:34:34 | 10h32m |  38522 | `selfPlayDrawKeepFraction` | 1.00 → 0.65 |
| 2026-05-14 | 12:34:49 | 10h32m |  38522 | `maxDrawPercentPerBatch` | 65 → 100 |
| 2026-05-14 | 12:41:44 | 10h39m |  38968 | `selfPlayWorkers` | 13 → 24 |
| 2026-05-14 | 13:55:11 | 11h53m |    —   | `selfPlayWorkers` | 24 → 13 |
| 2026-05-14 | 17:32:35 | 15h30m |  38242 | `selfPlayWorkers` | 13 → 32 |
| 2026-05-14 | 17:32:35 | 15h30m |  38242 | `maxPliesFromAnyOneGame` | 2 → 4 |
| 2026-05-14 | 17:32:35 | 15h30m |  38242 | `targetSampledGameLengthPlies` | 144 → 204 |
| 2026-05-14 | 18:37:06 | 16h35m |    —   | `selfPlayWorkers` | 32 → 13 |
| 2026-05-14 | 18:38:06 | 16h36m |  38204 | `maxPliesFromAnyOneGame` | 2 → 5 |
| 2026-05-14 | 18:38:06 | 16h36m |  38204 | `targetSampledGameLengthPlies` | 144 → 164 |
| 2026-05-14 | 18:38:06 | 16h36m |  38204 | `maxDrawPercentPerBatch` | 65 → 75 |
| 2026-05-14 | 18:38:22 | 16h36m |  38224 | `selfPlayWorkers` | 13 → 32 |
| 2026-05-14 | 18:38:22 | 16h36m |  38224 | `selfPlayDrawKeepFraction` | 0.65 → 0.75 |
| 2026-05-14 | 20:50:34 | 18h48m |  40934 | `maxPliesFromAnyOneGame` | 5 → **10** |
| 2026-05-14 | 20:50:34 | 18h48m |  40934 | `targetSampledGameLengthPlies` | 164 → 84 |
| 2026-05-14 | 20:50:34 | 18h48m |  40934 | `selfPlayDrawKeepFraction` | 0.75 → 0.40 |
| 2026-05-15 | 08:41:59 | 30h40m |  61340 | `learningRate` | 1.5e-04 → **2.5e-04** |
| 2026-05-15 | 17:05:32 | 39h03m |  84300 | `learningRate` | 2.5e-04 → **5.0e-04** |
| 2026-05-15 | 22:39:37 | 44h37m | 107705 | `entropyBonus` | 1.0e-02 → 1.0e-03 |
| 2026-05-15 | 23:26:00 | 45h24m | 109169 | `maxPliesPerGame` | 1000 → 200 |
| 2026-05-15 | 23:51:23 | 45h49m | 109752 | `selfPlayDrawKeepFraction` | 0.40 → **1.00** |
| 2026-05-15 | 23:51:23 | 45h49m | 109752 | `maxPliesPerGame` | 200 → **150** |
| 2026-05-16 | 00:09:17 | 46h07m | 110691 | `entropyBonus` | 1.0e-03 → **2.5e-03** |
| 2026-05-16 | 00:09:17 | 46h07m | 110691 | `valueLabelSmoothingEpsilon` | 0.025 → **0.013** |
| 2026-05-16 | 00:11:34 | 46h09m | 110794 | `targetSampledGameLengthPlies` | 84 → 114 |
| 2026-05-16 | 00:14:25 | 46h12m | 110945 | `maxDrawPercentPerBatch` | 75 → 70 |
| 2026-05-16 | 00:15:15 | 46h13m | 110994 | `selfPlayWorkers` | 32 → 64 |
| 2026-05-16 | 00:28:19 | 46h26m | 111184 | `entropyBonus` | 2.5e-03 → 1.0e-03 |
| 2026-05-16 | 00:28:19 | 46h26m | 111184 | `selfPlayWorkers` | 64 → 256 |
| 2026-05-16 | 00:30:08 | 46h28m | 111322 | `selfPlayWorkers` | 256 → 1024 |
| 2026-05-16 | 00:31:38 | 46h29m | 111423 | `replayRatioAutoAdjust` | true → false |
| 2026-05-16 | 00:33:22 | 46h31m | 111586 | `replayRatioAutoAdjust` | false → true |
| 2026-05-16 | 00:33:57 | 46h32m | 111586 | `replayRatioAutoAdjust` | true → **false** |
| 2026-05-16 | 00:37:55 | 46h35m | 111130 | `replayRatioAutoAdjust` | true → false *(post-resume re-apply)* |
| 2026-05-16 | 00:38:20 | 46h36m | 111130 | `selfPlayWorkers` | 64 → 4096 |
| 2026-05-16 | 00:42:20 | 46h40m | 111406 | `selfPlayWorkers` | 4096 → 8192 |
| 2026-05-16 | 00:44:26 | 46h42m | 111536 | `selfPlayWorkers` | 8192 → **4000** |
| 2026-05-16 | 00:57:48 | 46h55m | 112433 | `targetSampledGameLengthPlies` | 114 → **124** |
| 2026-05-16 | 00:57:48 | 46h55m | 112433 | `maxDrawPercentPerBatch` | 70 → **75** |

**Bold** = the value still in force at snapshot. After ~47 h there have been **no `[PARAM]` events from 00:57:48 to 14:18 on May 16** — the run has been ridden on the steady-state config for the last ~13 h of segment #19 without touching a knob.

### What this run says (so we know what to preserve)

- **Workers `64 → 4000`** at step ≈ 111k was the qualitative jump: post-resume the user opened up the worker count by ~60× (commit `c9963dd` raised the UI cap from 1024 to 8192) without destabilising training, because `replay_ratio_auto_adjust` was simultaneously pinned **off** and `step_delay_ms` was held at user-controlled values. The replay-ratio controller is stable in principle but isn't designed to handle a 60× producer step in one move.
- **LR `1.5e-04 → 5.0e-04`** over the first 39 h was the slow ramp, two manual bumps. At 5.0e-04·√b the trainer never needed clipping (`gNorm≈1.2` vs `clip=30.0` cap).
- **`entropy_bonus` settled to `2.5e-03`** after a brief excursion at `1.0e-03` — too low choked exploration; the current value sits at the boundary where the masked alarm at `5.0` nats is muted while diversity stays at 200/200.
- **`value_label_smoothing_epsilon: 0.025 → 0.013`** at 46 h: with the WDL value head the `0.025` smoothing was too aggressive (pushed `pD` back toward init), `0.013` lets the head actually express conviction.
- **`maxPliesPerGame: 1000 → 200 → 150`**: 1000 was the old cap from before the temporal-repetition planes shipped; the 150 cap matches the `maxDrawPercentPerBatch=75` regime and the average game length is now ≈ 135 plies, so the cap rarely binds but cuts the tail.
- **`selfPlayDrawKeepFraction`**: spent the first ~10 h at 1.00, was throttled down for the draw-glut investigation (0.65, 0.75, 0.40), and went **back to 1.00** at 45 h — the per-batch draw cap (`maxDrawPercentPerBatch=75`) is the lever now, not the keep fraction.

### If a re-run from this snapshot misbehaves

Start point is `~/Library/Application Support/DrewsChessMachine/Sessions/20260516-162733-20260514-2-Ko63-periodic.dcmsession/` (4-h periodic autosave, build-1178). The earlier post-promotion save `20260516-082631-…-promote.dcmsession` is the cleaner reset point if a periodic-save artifact is suspected. The full per-event provenance above is the diff to play forward from `parameters.json` defaults if the binary checkpoint can't be loaded for any reason — re-applying these in order from a fresh `[BUTTON] Build Network` should reach the snapshot state, modulo replay-buffer content (which the binary checkpoint preserves and a from-scratch run does not).

---

## 2026-05-14 — 10 binary temporal-repetition-history planes (input expansion 20 → 30)

Adds 10 new input planes (20–29) carrying the *temporal pattern* of recent position recurrences — plane `20 + i` is all-1 iff the position `i + 1` plies ago is a strict chess-rules duplicate (FIDE Article 9.2 `PositionKey` equality: board + STM + castling + EP) of the current position. Index 0 = 1 ply ago, index 9 = 10 plies ago. Zero-padded when fewer than 10 plies of post-irreversible-move history exist. Cleared on any halfmove-clock reset, matching the existing `positionCounts` semantics.

**Why.** Threefold repetition is currently the dominant draw cause (~36% of all terminations in the build-1082 run). The existing planes 18–19 carry only the *count* of how many times this position has occurred (saturated at 2); they cannot express *when* those recurrences happened. The new planes let the network distinguish a 2-ply shuffle (bits 1 and 3 set after two visits) from a longer maneuvering cycle, which is the structural shape of the draw mode dominating the buffer. Cost is negligible (~+0.5% network compute, +2.6 GB replay-buffer storage on 1M positions) so this is the cheapest high-leverage experiment available; if it doesn't move threefold-draw share, the data itself points the next attack at conversion/endgame technique rather than repetition signal.

**Files / what.**
- **`Encoding/BoardEncoder.swift`** — `GameState` gains a `recentRepetitionMask: UInt16` field (default 0) carrying the packed 10-bit signal; `withRecentRepetitionMask(_:)` is the engine-side setter that mirrors the existing `withRepetitionCount(_:)`. `BoardEncoder.encode` reads `state.recentRepetitionMask` and fills planes 20–29 via the existing skip-if-zero broadcast pattern. Existing call sites (tests, UI editable position, `MPSChessPlayer`'s per-ply encode, the Forward Pass demo, `CheckpointManager`'s verification probe) need no source changes — synthetic `GameState`s construct with the default mask=0 and produce zero new planes, which is the correct "no recent repetitions" encoding for non-game-tracked states.
- **`Chess/ChessGameEngine.swift`** — new `recentPositionKeys: [PositionKey]` window, max length 10, most-recent first. Maintained inside `applyMoveAndAdvance` next to the existing `positionCounts` table: the pre-apply state's `PositionKey` is prepended after each move and the window is truncated to 10; on irreversible moves (halfmove clock = 0) the window is cleared along with `positionCounts`. The mask is computed by `PositionKey`-comparing each window entry against the new state's key and is layered onto the state via `withRecentRepetitionMask`. Exposes `static let recentPositionKeyWindow = 10` so tests can read the same constant the implementation uses.
- **`Network/ChessNetwork.swift`** — `inputPlanes = 20` → `30`. Stem weight shape becomes `[128, 30, 3, 3]` automatically; `arch_hash` (computed from input/output shape signature) shifts so old `.dcmsession` / `.dcmmodel` files fail to load with a shape mismatch — no migration code (per project policy on breaking architecture changes).
- **`Training/ReplayBuffer.swift`** — per-position storage grows from 5.1 KB to 7.7 KB (no code change, the `floatsPerBoard` constant references `ChessNetwork.inputPlanes`); 1M-position buffer goes from 4.9 GB → 7.5 GB. Comment updated to reflect the v3 architecture.
- **`documentation/chess-engine-design.md`** — plane table extended from 18 to 30. The doc was already stale at 18 (out of date since the 20-plane `repetitionCount` planes shipped); this brings the headline count and the table into sync with reality, including planes 18–19 it had been missing.
- **`CLAUDE.md`** — input description in the "Board encoding and policy space" section updated from 20-plane to 30-plane.
- **Tests** — new `DrewsChessMachineTests/RepetitionPlaneTests.swift` (10 tests): all planes zero at game start; bit-3 / plane-23 set after a single Nf3 Nc6 Ng1 Nb8 knight cycle (current position == position 4 plies ago); bits 3 and 7 set after the cycle is run twice; zero-padding when history is shorter than 10 plies; mask cleared on a pawn move (halfmove clock reset); window rebuilds correctly after the clear; `PositionKey` distinguishes opposite-STM-but-identical-pieces; `withRecentRepetitionMask` round-trips and other fields preserve; encoded planes mirror the set bits exactly; arch sanity (`tensorLength == inputPlanes × 64`, `recentPositionKeyWindow == 10`). Two existing tests had hard-coded `1280` literals that snapshot the v2 plane count (`BoardEncoderTests.testTensorLength` and `PolicyHeadCorrectnessTests.testEncoderTensorLengthMatchesNetworkInputShape`); both updated in lockstep to `1920` with explicit user approval, comments adjusted to reflect v3.

**Not changed.** No backwards compatibility shim — existing `.dcmsession` and `.dcmmodel` files cannot load into the v3 build (loud shape-mismatch error at load time, as the loader's validator already does). No width/depth/head-structure changes. No sampling-parameter or loss-formulation changes. The architecture change requires a fresh training run.

---

## 2026-05-12 — Composition-aware replay-buffer batch sampler (3 per-batch constraints + composition readout)

`ReplayBuffer.sample(count:…)` previously did `count` independent uniform draws over the resident ring — blind to which game a position came from, the game's length, or its outcome. On a draw-saturated buffer (~85% of resident positions from drawn games; ~370-ply shuffle marathons) that means the trainer's minibatch is mostly `z = 0` positions from long aimless games, so the W/D/L value head's target carries almost no position information, the policy-gradient baseline is ≈0 everywhere, and `advantage = z − vBaseline ≈ z` degenerates. This adds per-training-batch composition control plus an O(1) pre-constraint composition readout — the most direct lever on that degeneracy that doesn't require the champion to improve first (it changes what the *trainer* sees; it does **not** change the buffer's underlying draw rate, which is champion-strength × sampling-temperature and is not affected by `draw_penalty` either).

**Files / what.**
- **`Training/TrainingParameters.swift`** — three new `@TrainingParameter` keys in the `Replay Buffer` category, all `liveTunable`: `max_plies_from_any_one_game` (Int, default `10`, range `1...400` — the cap is **on by default**; with typical batch sizes (e.g. 4096) it is always active in this range), `target_sampled_game_length_plies` (Int, default `0` ⇒ off), `max_draw_percent_per_batch` (Int, default `100` ⇒ off). Registry 36 → 39 (`TrainingParametersTests.test_registry_size` and the file's header comment updated; `CLAUDE.md` "36 tunable parameters" → 39). Persisted values that fall outside the new range (the previous default `65536` from the parameter's earlier `max_samples_per_game_per_batch` name) fail validation on read and fall back to the new default — so an existing user's per-game cap silently turns ON to `10` at next launch. The earlier short-lived `max_samples_per_game_per_batch` key shipped before the rename; treat it as never released.
- **`Training/ReplayBuffer.swift`** —
  - *Composition aggregates* maintained incrementally under the buffer lock (in `append`'s insertion/eviction passes, alongside `hashStats`, and rebuilt in `restore`): per-class resident-position counts (`winPositions`/`drawPositions`/`lossPositions`), `sumGameLengthOverResidentPositions`, a `[UInt32:Int]` resident-game refcount (`distinctResidentGames = .count`), and a `[UInt16:Int]` resident length histogram. Exposed via `compositionSnapshot() -> CompositionSnapshot` (game-weighted and position-weighted mean game length, W/D/L fractions; the position-weighted mean is `E[L²]/E[L]`, the gap between the two is the length dispersion). Observability-only — not persisted; rebuilt on `restore` (no on-disk format bump, stays v7). Known wart documented: across a *resumed* session the per-worker game index resets, so an old resident game can collide with a new one and be merged for counting/capping — harmless.
  - *`SamplingConstraints`* struct (`maxPerGame` / `maxDrawPercent` / `targetMeanGameLengthPlies`, `.unconstrained` ⇒ the legacy sampler, `@MainActor fromCurrentParameters()`), stored on the buffer (`samplingConstraints`, set via `setSamplingConstraints(_:)`). Owned here rather than passed per call so the off-main trainer never reads `TrainingParameters.shared`; the `ChessTrainer.sample(...)` call sites are unchanged.
  - *`sample(...)` rewrite*: a `isNoOp(forBatchSize:)` fast path that is **bit-for-bit the legacy uniform-with-replacement sampler** at default settings; otherwise stratified-rejection on outcome for an exact `maxDrawPercent` ceiling (the draw stratum's freed slots go to decisive positions; if either stratum is short of supply the split clamps and the cap simply under-shoots), an exponential `exp(−β·max(0, L−T))` down-weight for the soft `targetMeanGameLengthPlies` (β solved per call by bisection on the resident length histogram — `solveLengthTiltBeta`; β = 0 when the untilted mean is already ≤ T), and a per-batch `[UInt32:Int]` tally for the exact `maxPerGame` cap. Hard/soft priority: the draw cap and per-game cap are hard, the length target yields first; a bounded attempt budget falls back to a uniform fill rather than hang or return a short batch.
- **`App/SessionController.swift`** — new `bufferComposition: ReplayBuffer.CompositionSnapshot?` mirrored property.
- **`App/SessionController+Heartbeat.swift`** — each tick: `replayBuffer?.setSamplingConstraints(.fromCurrentParameters())` (idempotent, one lock op) + dirty-checked mirror of `compositionSnapshot()` into `bufferComposition`.
- **`App/SessionController+Training.swift`** — seed the constraints once at Play-and-Train start (no ≤5 s unconstrained window); add `comp=(games=… lenG=… lenP=… W=… D=… L=…)` to the `[STATS]` line (pre-constraint composition, distinct from the post-constraint `[BATCH-STATS]` line).
- **`App/UpperContentView/UpperContentView.swift`** — a `Composition: len/game=… len/pos=… W/D/L=…%/…%/…%` line under the existing `Buffer:` line in the training stats column.
- **`App/UpperContentView/TrainingSettingsPopover.swift` + `…Model.swift`** — a new "Replay sampling" section at the bottom of the Replay tab: three control rows (text + stepper, the standard `PopoverRow` pattern) — "Max plies from any 1 game" (hint `plies from 1 game`), "Target avg game plies" (hint `plies`), "Max draws % per batch" (hint `% per batch`, switches to `off — no draw cap` at 100). Wired into the model's `…Text`/`…Error` fields, the Replay-tab error aggregation, `reload`/`resetErrors`/`save` (with `[PARAM] …` log lines). Below the controls, a one-fact-per-line composition readout — games stored, per-game and per-sampled-position mean game length, W/D/L %, and the within-decisive +z/−z balance (orange when outside `[45, 55]` — a sign-assignment / colour-imbalance smell).
- **`parameters.json`** regenerated.
- **Tests** — new `DrewsChessMachineTests/ReplayBufferSamplingConstraintsTests.swift`: no-op constraints produce a valid uniform batch and `compositionSnapshot` matches a known append sequence; `maxDrawPercent` is an exact ceiling and freed slots are decisive; `maxPerGame` is never exceeded in a batch; `targetMeanGameLengthPlies` pulls the sampled mean down toward the target, is monotone in the target, is a no-op at 0 / above the natural mean, and never undershoots the shortest resident game; composition aggregates survive a `write`→`restore` round-trip; under-fill returns `false` and an empty stratum clamps gracefully.

**Why.** The buffer's draw glut has no clean lever (a stronger champion needs promotions; the temperature schedule is the only direct knob; a ply cap just turns long games into truncated draws) — but the *trainer* doesn't have to be fed the buffer's raw composition. Capping draws and de-weighting shuffle marathons per batch gives the value head a target with real position content and de-degenerates the advantage signal without waiting on a champion improvement. The two newer levers (draw cap, length target) ship neutral so the user opts in; the per-game cap ships **on at 10** because at a 4096-batch any cap ≥ 4096 is structurally a no-op, and ≤ 400 ensures the batch always spans ≥ 10 distinct games — the actual reason the cap exists.

**Not changed.** Self-play / the replay buffer's contents (champion-driven). The replay-ratio controller (it counts positions consumed/produced — composition doesn't change the count). The probe sampler in `ChessTrainer` (kept at the no-op path — it's a diagnostic forward, not a training step). No achieved-vs-requested reporting beyond the existing `[BATCH-STATS]` line for v1.

---

## 2026-05-12 — WDL chart tiles: value-head row on the training grid + `vMean` plumbed; `pLoss`/`vLoss` axis split

The W/D/L switch left `vLoss` on a shared Y-axis with `pLoss` (now unsharable — `vLoss` is categorical-CE-scale `~[0, ln 3 ≈ 1.10]`, `pLoss` is outcome-weighted CE that is unbounded and routinely negative) and left `pW/pD/pL`/`vAbs`/`vMean` either un-charted or not even persisted. This adds a fourth, value-head row to `TrainingChartGridView` and finishes the persistence/decimation plumbing the `pD→1` alarm entry below flagged as a follow-up.

**Files / what.**
- **`Training/TrainingChartSample.swift`** — new Optional `rollingValueMean` (the signed batch mean of `v = p_win − p_loss`; `~0` on a colour-balanced minibatch, a persistent offset = side bias in the value head). Additive-Optional, no `formatVersion` bump (same as `rollingValueProbWin/Draw/Loss` got in `e81c2b1`). `App/SessionController+Heartbeat.swift` populates it from `trainingSnap?.rollingValueMean` (the value already on `[STATS]` as `vMean=`).
- **`Charts/ChartDecimation.swift`** — `TrainingBucket` + its builder gain min/max envelopes for `valueMean`, `valueAbsMean`, `valueProbWin`, `valueProbDraw`, `valueProbLoss` (only `valueLoss` was bucketed before — the others were on `TrainingChartSample` but had no path to a chart).
- **`Views/Charts/TrainingChartGridView/PolicyValueLossChart.swift` → `PolicyLossChart.swift`** (renamed) — the row-2 tile drops the `vLoss` series and is now single-series `pLoss` (orange, with a `0` reference line), title `pLoss (outcome-weighted CE)`. `vLoss` moves to its own tile on the new row.
- **`Views/Charts/TrainingChartGridView/WDLProbabilityChart.swift`** (new) — three-series tile `pW` (green) / `pD` (gray) / `pL` (red), Y-domain `0…1`, with a dashed `0.75` reference line (the `[0, ln 6, 0]` draw-bias init — a `pD` trace sitting persistently above it is the regress-toward-collapse signal). Header reads `W .. / D .. / L ..`.
- **`Views/Charts/TrainingChartGridView.swift`** — grid goes 5×3 → 5×4. New row 4 (value head): `WDLProbabilityChart`, then three `MiniLineChart`s — `vLoss (W/D/L categorical CE)` (cyan), `vMean (p_win − p_loss)` (teal, gray `0` reference line), `vAbs |p_win − p_loss|` (mint). 5th cell intentionally empty. Row diagram comment updated; row-2 call site renamed to `PolicyLossChart`.
- **Tests** — `ChartDataRoundTripTests` / `ChartDecimatorTests` fixtures gain `rollingValueMean`; `assertBitEqual` in the round-trip test also picks up the previously-missing `rollingValueAbsMean` / `rollingValueProbWin/Draw/Loss` comparisons (oversight from `e81c2b1`). No new behavioural tests — these are View-layer tiles plus pure-additive struct fields the decimator already exercises.

**Why.** Post-WDL, the value head's behaviour is read off `pW/pD/pL` directly (and `pD → 1` is the collapse signature the alarm now catches) — but the only place those numbers appeared was the 15-minute `[STATS]` line and the post-mortem dump. `vAbs` had a doc comment claiming it was "charted on the same tile as `rollingValueLoss`" that was never true (no bucket field). Charting the value-head row makes the failure mode visible as it develops rather than after the fact, and splitting `pLoss`/`vLoss` stops the CE-scale `vLoss` decay from being crushed against `pLoss`'s swing.

**Not changed.** `value_loss_weight` stays at `1.0` (the prior entry floated lowering it for the first WDL run; the live build-1040 run is being kept as the WDL baseline — the data so far shows the head learning, not collapsing, so the case for attenuating the value signal is weak). `CliTrainingRecorder` JSON still carries only the scalar value output, not the W/D/L breakdown.

---

## 2026-05-12 — WDL follow-ups: dead-column removal, ε session-persistence + UI, `pD→1` collapse alarm, W/D/L at inference

Closes the "deferred follow-ups" the value-head entry below listed, plus two new bits of instrumentation.

**Files / what.**
- **`Training/ReplayBuffer.swift`** (commit `b48793c`) — dropped the dead per-slot `vBaselines` (Float32) column (on-disk format `v6 → v7`): the W/D/L rewrite made the play-time-frozen baseline obsolete (the trainer recomputes the policy-gradient baseline from a fresh forward pass every step), so nothing was left to persist. `append`/`sample` lose the `vBaselines:` param; `MPSChessPlayer` stops passing it; the trainer keeps its `replayBatchVBaselines` staging buffer (now filled entirely from the fresh forward). Older replay-buffer files are rejected on load.
- **`value_label_smoothing_epsilon` into the session lifecycle + UI** (commit `5ecfeab`) — `SessionCheckpointState` gains an Optional `valueLabelSmoothingEpsilon` (old session files decode to nil → fall through to the user's current `TrainingParameters` value, like its policy-side sibling); `buildCurrentSessionState` writes it and the resume path restores it onto both the trainer and `TrainingParameters.shared` with a `[RESUME-PARAM]` log line; the Optimizer tab of `TrainingSettingsPopover` gains a "Value label smoothing:" row (range `[0, 0.5]`, step `0.05`) with the model's text/error/seed/reset/validate-write-back plumbing.
- **`pD → 1` value-head-collapse alarm** (`TrainingAlarmController`) — a third streak-based detector alongside divergence and value-head saturation, keyed off `rollingValueProbDraw` (warning at `pD ≥ 0.92`, critical at `0.97`, 3/2/10 streaks). This is the exact failure the W/D/L head was adopted to escape (and the one the old scalar head fell into) — `pD → 1`, `vAbs → 0`, value signal silent — and nothing alarmed on it before (the build-893 collapse was caught by eyeballing `[STATS]`). The fresh-init head sits at `pD = 0.75`; healthy training pulls it down, so a sustained `pD` above the fresh level is the regress-toward-collapse signal. `pW/pD/pL` are now also carried on `TrainingChartSample` (so the alarm can read `pD`, and a future W/D/L chart tile is a pure-additive View). Tests: 7 new in `TrainingAlarmControllerTests` covering raise/recovery/ownership-scoped-auto-clear/nil-reset and independence from the saturation detector; `ChartDataRoundTripTests` / `ChartDecimatorTests` fixtures updated for the new fields.
- **W/D/L at inference for diagnostics** (`ChessNetwork.evaluateValueDistribution(board:)` → `ChessMPSNetwork` → `ChessRunner` passthroughs) — a forward-only pass returning `(p_win, p_draw, p_loss)` for one position. The universal inference closures still carry only the derived scalar `p_win − p_loss` (which can't be inverted back to the distribution); this is the way to *see* the W/D/L on a position. The candidate-test probe / Run Forward Pass panel now shows a `W/D/L: X% win / Y% draw / Z% loss` line under the `Output:` line (a second forward pass, fine at probe cadence). For the testing phase: eyeball it on a clearly-won endgame / a dead-drawn KvK / a sharp middlegame to see whether the head is calibrated.

**Still deferred (small):** the `CliTrainingRecorder.CandidateTest.ValueHead` JSON still carries only `output` (not the W/D/L breakdown); `value_loss_weight = 1.0` may want lowering for the first WDL run (CE-scale, not MSE-scale — live-tunable). *(The `pW/pD/pL` chart tile + the rest of the value-head chart row landed in the entry above.)*

---

## 2026-05-12 — Value head: scalar `tanh` → 3-way W/D/L softmax + categorical cross-entropy (`4c00983` … `29b8597`)

**Files.** `Network/ChessNetwork.swift` (`valueHead` now `FC(64→3)` raw W/D/L logits in `[win, draw, loss]` slot order, `value_fc2_bias` init `[0, ln 6, 0]`, **no tanh**; returns `(scalar, logits, probs)` where `scalar = Σ_c softmax(logits)_c·[+1,0,−1]_c = p_win − p_loss`, shape `[batch,1]` — same as the old tanh scalar, so every inference readback is byte-identical; new `let valueLogits` / `let valueProbs` exposed for the trainer; new `static let valueHeadClasses = 3`). `Training/ChessTrainer.swift` (`buildTrainingOps`: value loss MSE-on-tanh-scalar → categorical CE over `network.valueLogits` vs an in-graph one-hot `oneHot(clamp(int(1 − z), 0, 2), depth: 3)` — `idx = 1 − z` maps z=+1→0, z=0→1, z=−1→2 — optionally label-smoothed by a new `value_label_smoothing_epsilon` scalar placeholder (`target = (1−ε)·oneHot + ε·(1/3)`), via `softMaxCrossEntropy(reuctionType: .none)` then mean; the advantage/REINFORCE path is **unchanged** — `advantage = z − vBaseline`, the `vBaseline` placeholder still fed the fresh trainer-forward's scalar each step; 3 new diagnostic tensors `valueProbWin/Draw/Loss` (batch means of the softmax columns, via `sliceTensor`); `valueMean`/`valueAbsMean` kept, now mean / mean-abs of `p_win − p_loss`; the `value_label_smoothing_epsilon` placeholder is wired through the same plumbing pattern as `policy_label_smoothing_epsilon` — return tuple, both inits, NDArray + TensorData, `buildFeeds` write, `feedsForBatch` dict; `TrainStepTiming`: drop `vBaselineDelta`, add `valueProbWin/Draw/Loss`; `TrainingLiveStatsBox`: drop `_vBaselineDeltaWindow`/`rollingVBaselineDelta`, add `_valueProbWin/Draw/LossWindow`/`rollingValueProbWin/Draw/Loss`; readback gains 3 slots; `trainStepFromReplay` drops the stale-vBaseline copy + `meanAbsDelta` diagnostic). `App/SessionController+Training.swift` (`[STATS]` line: `vBaseDelta=` → `pW=/pD=/pL=`; CliTrainingRecorder feed updated). `CLI/CliTrainingRecorder.swift` (`v_baseline_delta` → `value_prob_win/draw/loss`). `App/UpperContentView/TrainingAlarmController.swift` (value-head "saturation" alarm de-tanhed: thresholds 0.97/0.999 kept but reframed as "calling nearly every position a clean win/loss"; the real WDL collapse — `pD → 1` — shows up directly on `[STATS]` as `pD=`). `Training/TrainingParameters.swift` (new `@TrainingParameter ValueLabelSmoothingEpsilon` — id `value_label_smoothing_epsilon`, default `0.0`, range `[0, 0.5]`, category `Optimizer`, `liveTunable`; registry 35→36). `App/SessionController.swift` (start path passes / live-sets `valueLabelSmoothingEpsilon`). `Persistence/ModelCheckpointFile.swift` (`currentArchHash` mixes `ChessNetwork.valueHeadClasses` so `.dcmmodel` / `.dcmsession` files saved against the scalar head are cleanly rejected — the value-head variable shapes changed). `parameters.json`. Tests: new `DrewsChessMachineTests/ValueHeadWDLTests.swift` (7 standalone-MPSGraph tests pinning the value-CE math, the slot mapping incl. fractional draw penalty, label smoothing, the derived scalar = `p_win − p_loss` and its `[−1,1]` range, the `[0, ln6, 0]` bias-init draw-heavy-prior / zero-scalar invariant, and that MPSGraph's float→int cast truncates); `CliTrainingRecorderTests` fixture + minor stale-comment cleanup in `TrainingAlarmControllerTests` / `TrainingParametersTests`. Docs: `documentation/chess-engine-design.md` (value-head section update callout), `wdl-value-head.md` (design), `wdl-implementation-log.md` (work log). 356/356 tests green.

**Why.** On the build-893 fresh-from-random run (the 2026-05-11 15:30 FINDING above), the scalar `tanh` value head trained vs `z ∈ {−1, 0, +1}` with MSE *collapsed to ≈0* on the ~64–85%-draw self-play buffer — `vAbs` fell from ~0.30 (init) to ~0.017 and bottomed, `vMean ≈ 0`, `vLoss` flat — i.e. it learned "everything is a draw" and stopped producing useful gradient. The arena candidate plateaued at ≈parity-minus-a-bit for ~7+ hours (76 arenas, 0 promotions): all the (glacial) policy improvement was pure outcome-weighted imitation with the AlphaZero value amplifier missing. A 3-way win/draw/loss classifier keeps a usable gradient because the draw class is just one of three competing logits — the categorical-CE target stays informative on draws (`p_draw → 1`) without crowding out confident win/loss on the ~36% decisive games. The scalar head can't do both. See `wdl-value-head.md` for the full math and rationale; `sampling-parameters.md` §"draw_penalty" remains the anti-draw / contempt lever (deliberately not a new knob).

**Scope notes / deferred follow-ups.** The inference path stays scalar (`p_win − p_loss`) — move selection is policy-only and the only inference-time value consumers (dashboard, candidate probe, the trainer's fresh-baseline forward) want the scalar; the 3-wide logits/probs live only in the training graph + metrics. The `ReplayBuffer`'s play-time `vBaseline` storage and the `vBaselines:` params on `append`/`sample` are **kept but now dead** (their only consumer was the removed `vBaselineDelta` diagnostic; the trainer's `vBaseline` placeholder is fed entirely from the fresh trainer-forward) — a clean follow-up removal that would ripple into `MPSChessPlayer` self-play. `value_label_smoothing_epsilon` is **not yet persisted in the `.dcmsession` saved-config block** (default 0 = no-op; it still persists via `TrainingParameters`' UserDefaults). The value-loss is now CE-scale (~[0, ln 3 ≈ 1.1] at convergence, transiently larger), not the old MSE scale (~0.1–0.4) — a `vLoss` curve compared across the switch is not apples-to-apples, and `value_loss_weight = 1.0` may want lowering for the first WDL run (live-tunable, no rebuild). Old `.dcmmodel` / `.dcmsession` files no longer load (arch-hash mismatch — expected).

**What to watch in the first WDL run.** A fresh net starts at `pW ≈ pL ≈ 0.125`, `pD ≈ 0.75`, `vMean ≈ 0`, `vAbs ≈ 0` (the `[0, ln6, 0]` bias). Healthy training pulls `pD` *down* from 0.75 and lets `pW`/`pL` differentiate per position (`vAbs` rising off the floor) — that's the value head finally doing something. The collapse signature to watch is `pD → 1.0` (equivalently `vAbs → 0` and staying there): if it happens, the WDL head has rediscovered "everything is a draw" in the new representation; a small positive `draw_penalty` and/or `value_label_smoothing_epsilon` are the levers. `vLoss` should settle below ~`ln 3` once the head is calibrated. The advantage / policy-side diagnostics (`pIllM`, `pEnt`, `gNorm`, `playedMoveProbPosAdv − …NegAdv`, etc.) are unchanged by this and should behave as in the 2026-05-11 FINDING.

---

## 2026-05-11 — Replace arena-only "Promote Trainee" with a standalone "Promote Trainee Now" (no arena)

**Files:** `App/DrewsChessMachineApp.swift` (Engine menu: drop `Promote Trainee`, add `Promote Trainee Now`, enabled when `realTraining && !isArenaRunning`). `App/AppCommandHub.swift` (`promoteCandidate` → `promoteTrainerNow`). `App/UpperContentView/UpperContentView.swift` (drop the `arenaOverrideBox?.promote()` wiring; add `promoteTrainerNowFromMenu()` with belt-and-suspenders guards + a `.confirmationDialog` that says the weights are not arena-validated). `Arena/ArenaOverrideBox.swift` (now abort-only — `OSAllocatedUnfairLock<Bool>`, `abort()` / `isActive` / `consume() -> Bool`; the `Decision` enum and `promote()` are gone). `App/SessionController+Arena.swift` (the post-tournament branch is now `let aborted = overrideBox.consume()` → `shouldPromote = !aborted && playedGames >= totalGames && score >= threshold`; arena promotions are always `promotionKind == .automatic`). `Arena/PromotionKind.swift` (doc updated — `.manual` now means "user invoked Promote Trainee Now", `gamesPlayed == 0`). `Persistence/SessionSaveTrigger.swift` (new `.manualPromote` case — disk tag `promote`, UI suffix ` (post-promotion)`). `App/SessionController+Checkpoint.swift` (`saveSessionInternal` is now `internal` so the manual-promote path can reuse it). `App/SessionController+ManualPromote.swift` (new — `promoteTrainerNow()`). `ROADMAP.md`.

**Why.** `Engine ▸ Promote Trainee` was an *in-flight-arena override only* — disabled unless an arena was running, it forced promotion of the arena candidate ignoring the score, and it didn't act until the in-flight arena games drained (the tournament driver only checks the override flag between games, and never cancels running games), so it routinely looked like "nothing happened". The semantics were confusing and rarely what's wanted: if an arena is running you can just let it finish (it promotes on its own if the candidate wins) or Abort it; if you want the *current trainer* in as champion right now, that's the new action.

**New behavior.** `Engine ▸ Promote Trainee Now` (enabled while Play-and-Train is running and no arena is in flight) raises a confirmation dialog noting the weights are un-arena-validated; on confirm, `SessionController.promoteTrainerNow()` pauses self-play + training (bounded waits), copies the live trainer weights into the champion on a detached GPU task (errors surfaced, never swallowed), re-stamps IDs (champion inherits the trainer's ID; trainer rolls forward to a fresh forked generation — same rule as arena promotion), resumes both gates, appends a synthetic `TournamentRecord` (`gamesPlayed == 0`, `promotionKind == .manual`) + a chart marker, resets game-play stats, logs `[STATS] post-promote(manual-no-arena) …`, and — gated on `autosaveSessionsOnPromote` — writes a `-promote.dcmsession` via the shared `saveSessionInternal`. Deliberately does **not** touch trainer optimizer velocity, `completedTrainSteps`, `trainingBox`, or alarms: unlike the arena path (which rewinds the champion to an arena-start snapshot and so must restore the matching velocity/step count), this promotion takes the trainer's *current* state verbatim, so the trainer's accumulators are already correct for the weight surface both networks now share — training continues seamlessly.

**Tests.** No existing test referenced the removed `ArenaOverrideBox.Decision.promote` / `commandHub.promoteCandidate`; `PromotionKind` is still exercised by `ArenaLogFormatterTests` / `TournamentRecordTests` and stays valid.

---

## 2026-05-11 15:30 CDT — FINDING: build 893 (`5b2005a`) fresh-from-random run — legal mask solved, no divergence, candidate at ≈parity, value head silent — line in the sand before refactor (FINDING)

**Run:** `~/Library/Logs/DrewsChessMachine/dcm_log_20260511-020022.txt`, build 893, git `5b2005a` (the load-bearing fix exercised by this run is `56bc90a` "Policy CE back over raw logits"; `5b2005a` is its immediate successor and the head the run launched on). Launched 2026-05-11 02:00:22 CDT — **fresh build** (`[BUTTON] Build Network` → `[BUTTON] Play and Train`, no resume), lineage `trainer=20260511-5-ASg9-1 / champion=20260511-5-ASg9`. Run ongoing as of this entry; numbers below are the state at ≈13h09m / step ≈23,400 / 49 auto-arenas / 0 promotions. **No source change in this entry — this is the milestone record before the in-progress refactor.**

**Parameter state for the run** (`[STATS] reg=` block + config line): `batch=4096`, `lr=1.0e-4` (flat — `sqrt_batch_scaling_lr=false`), `momentum μ=0.90`, `weight_decay=1e-4`, `grad_clip_max_norm=30`, `policy_loss_weight=1.0`, `value_loss_weight=1.0`, `entropy_bonus=1.5e-2` (a brief mid-run excursion to 5e-3 → 1.0e-2 around hour 11, reverted to 1.5e-2 — a non-event), `illegal_mass_weight=1.0`, `draw_penalty=0.0`, `policy_label_smoothing_epsilon=0.1`, `lr_warmup_steps=500`, `arena_auto_interval_sec=900`, `arena_games=400`, `promote≥0.55`, `replay_buffer_min_positions_before_training=345678`, 16 self-play workers.

**Where it got:**
- `pIllM 0.9922 → ~0.16`; `legalMass 0.005 → ~0.85` (training batch), legal-mass probe on fresh positions ~0.86–0.88. **The `56bc90a` "what to watch" prediction held** — `pIllM` fell from ~0.99 toward ≪0.1 — except it *plateaued* around 0.16 (the `illegal_mass_weight=1.0` / `entropy_bonus=1.5e-2` equilibrium), short of the ≪0.1 target. Cosmetically short of zero; functionally fine (`top1Legal` ~0.90–0.95).
- **No divergence.** `gNorm` bounded ~1.3 the entire run (clip=30 never triggered — ~23× headroom); `pLogitAbsMax` ~13.9 (plateaued); `pwNorm` Δ ≈ +0.05 from init (~12.44, essentially flat). The `19d8ab6` / `4ef1a26` / `419c07f` / label-smoothing / `56bc90a` guardrail stack holds. **First run that is neither diverging (build 875) nor stalled (builds 879/888).**
- **Arena: candidate reached ≈parity with the frozen-random champion.** Score crept ~0.40 (arenas #2–#15, hours 2–5) → ~0.44 (#16–#41, hours 7–12) → ~0.47 (#42–#49, hour 13), with arena #45 touching `0.5062` (elo +4, CI [−15,+24]) — the high-water mark. Above parity as White throughout the late run (`cand_white` ~0.50–0.53), ~0.45–0.48 as Black — a persistent ~0.05–0.08 White edge, larger than chess's intrinsic White advantage. No promotion in 49 arenas (threshold 0.55). Improvement rate at hour 13 ≈ +0.03 arena-points/hr.
- **Value head silent — the central limitation.** `vAbs` collapsed from ~0.30 (init) to ~0.021 and bottomed; `vMean ≈ 0`; `vLoss ≈ 0.14` flat. On a ~64%-draw random-self-play buffer the scalar `tanh` value head learns "everything ≈ a draw" and provides essentially no gradient — so **all the (glacial) policy improvement above is pure outcome-weighted imitation; the value amplifier the AlphaZero loop relies on is missing.** Motivates a WDL (win/draw/loss softmax) value head + a small contempt / `draw_penalty` for the next iteration: a WDL head's categorical-CE target stays informative on draws (`p_draw≈1`) without crowding out confident win/loss on the ~36% decisive games; the scalar head can't.
- `pLossLoss = +0.0000` the entire run — expected: the `max(0, advantageNormalized)` gate (2026-05-10 17:00 entry) zeros the policy-CE contribution of negative-advantage positions, so the loss-conditional CE term is structurally zero. Not a bug; documented there. The right-direction signal that *did* appear: `playedMoveProbPosAdv − playedMoveProbNegAdv` widened from ~0 to ~0.027 over the run (the policy slowly learning to prefer moves from good-outcome positions).
- **Slow-erosion side effects (neither fatal, both ongoing):** (1) the outer replay-ratio compensator's target drifted `1.0 → ~2.3` over 13h (same shape as build 879's drift to 4.34, ~10× slower), driven by the 15-min/400-game arena cadence (each arena pauses both self-play and training; the compensator over-corrects on the dip) — self-play throughput fell ~39% from the ~9.4 M pos/hr post-warmup peak. (2) `[TICK-SLOW]` grew from ~50 ms at session start to ~5.5 s steady (build 879's heartbeat-stall curve at ~half-rate), with ~9 s spikes during the 4-hourly checkpoint writes (1M-position `.dcmsession` save takes >10 s); the `__processSnapshotTimerTick` structural fix (drop the per-stage `withCheckedContinuation` / `DispatchQueue.global` dispatches) is still pending. (3) the `.dcmsession` filename modelID (`20260511-6-EUai`) does not match the active champion modelID (`20260511-5-ASg9`) — cosmetic naming wrinkle, functionally harmless (the loader reads networks from inside the file, not the name).

**Conclusion / next-iteration targets.** Build 893 + these params is the high-water mark: stable, legal-mask solved, candidate at ≈parity, but no promotion yet and the value head is dead — the from-scratch bootstrap is just barely working, policy-side only, at ~+0.03 arena/hr. Targets for the next iteration: **(a) WDL value head + small contempt** — the real fix for the silent-value-head bottleneck; **(b) lower and/or annealed entropy bonus** — the fixed `1.5e-2` actively fights policy concentration (`pEnt` climbed `1.06 → 1.85` over the run; the ~50-min `1.0e-2` excursion visibly slowed that), **and a higher base LR** — `gNorm` at ~1.3 vs `clip=30` is ~23× headroom for faster learning; **(c)** the **`__processSnapshotTimerTick` heartbeat fix** and a **wider `arena_auto_interval_sec`** (relieves the compensator drift and gives the candidate more training between arenas); **(d)** optionally a higher `illegal_mass_weight` to finish the legal-mask phase in ~2h instead of ~4h (cosmetic — 1.0 was fine).

---

## 2026-05-11 — Policy CE back over raw logits (revert `acc5340`'s CE masking): fixes illegal-mass saturation at ~0.997

**Files:** `Training/ChessTrainer.swift` (`buildTrainingOps`: the fused `softMaxCrossEntropy` now receives `network.policyOutput` instead of `maskedLogits`; the `--- Policy loss ---` comment block gains a third structural-piece paragraph documenting the masked-CE backfire; the "No per-position CE clamp" block and the masked-entropy NOTE updated to spell out that the CE needs raw logits while the entropy bonus needs masked ones, and that the raw-logit CE's illegal-cell gradient is `softmax_raw(illegal) ∈ [0,1]` — bounded, so no new divergence vector; `maskedLogits` is still built and still feeds the entropy bonus, move selection, and the legal-cell diagnostics — only the CE input changed). `DrewsChessMachineTests/PolicyLossIllegalMassGradientTests.swift` (new — builds a faithful fragment of the policy loss and asserts the sign/magnitude of ∂loss/∂(illegal logit): raw-logit CE puts a strong positive gradient there (→ driven down) and a strong negative gradient on the played cell (→ driven up); masked-logit CE leaves ~no gradient on illegal cells, ~two orders of magnitude weaker — the documented pre-fix counter-case). `CHECK_NEXT.md` (resolution section).

**Symptom.** `[STATS]` across the last several sessions/resumes: `pIllM=0.9967` (99.67% of the unmasked policy softmax on illegal moves), `legalMass≈0.003`, `pLossWin≈+9.1` (worse than uniform over the 4864-cell head), all flat. The probe showed one move-type-shaped illegal cell (e.g. "f4-e6") as the top policy output with 70%+ across unrelated positions. A freshly built net legitimately starts ~99.4% illegal (softmax uniform over 4864 cells, ~30 legal) and is supposed to learn that down toward ≈0; it didn't — it parked at the init value.

**Root cause.** `totalLoss = w_v·valueLoss + w_p·policyLoss − entropyCoeff·policyEntropy + illegalMassWeight·illegalMassPenalty`. Three of the four terms gave ~zero gradient on illegal logits: `policyLoss` (CE) was over `maskedLogits = policyOutput − 1e9·illegalMask` (commit `acc5340`, "Adds legal move masking during training runs … prevents mass from accumulating on illegal moves, I hope" — it did the opposite), so `∂CE/∂(illegal logit) ≈ softmax_masked − target ≈ 0 − 0 = 0`; the entropy bonus is over the masked softmax (correct — the *unmasked* entropy bonus rewards spreading mass onto illegal cells, which is what `19d8ab6` fixed and must stay); the softmax-mass `illegalMassPenalty` (weight 1.0) has `∂/∂logit ∝ p`, which → 0 once illegal mass ≈ 1 — it saturates at exactly the pathology it exists to fix; decoupled weight decay pulls all logits toward 0, not toward legal cells. So nothing pushed illegal logits down. The fully-conv policy head (1×1 conv 128→76, per-channel bias shared across all 64 squares) compounds the visible "one cell everywhere" because a single inflated channel bias raises that move type on every square — but the head shape isn't the cause; the missing training signal is.

This is **distinct** from the divergence analysed in `CHECK_NEXT.md` (logit blowup → `pLoss = −64,868`), which the `19d8ab6` / `4ef1a26` / `419c07f` fixes cured — `pLogitAbsMax=6.9`, `gNorm=1.1`, `pLoss=+0.43` are all healthy in the affected runs. This is the *opposite* failure: bounded everything, but stuck at near-uniform illegal mass.

**Fix.** Feed `network.policyOutput` to the CE (revert `acc5340`'s change to the CE input only). The smoothed target `(1−ε)·oneHot(played) + ε·uniform(legal)` is zero on every illegal cell, so the CE can never *reward* illegal mass — masked or not — but now `∂CE/∂(illegal logit) = softmax_raw(illegal) − 0 = softmax_raw(illegal) ∈ [0, 1]`: a bounded gradient that always pushes illegal logits down and vanishes only once illegal mass is genuinely ≈ 0 (the correct fixed point). The CE *value* can be transiently large (up to ≈ log(policySize) ≈ 8.5 while raw mass is mostly on illegal cells), but a large CE value is not a large update — the per-logit gradient `softmax_raw − target` is hard-bounded in [−1, 1] regardless of concentration — so no graph-level clamp is needed and stability is unaffected (if anything improved, since the illegal-logit gradient actively drains the mass that would inflate `pLogitAbsMax`).

**`illegal_mass_weight` left at 1.0** — it's now largely redundant (the unmasked CE's legal-only target already drives illegal mass to zero), but it's harmless (stable attractor at 100% legal mass, gradient always points down on illegal logits, and it gets *relatively stronger* as illegal mass falls: `∂/∂logit ∝ softmax·(1 − illegalMass)`). It's a live `TrainingParameter`, so lowering or zeroing it later is a config change with no rebuild. Not retuned here so the CE-unmask experiment isn't confounded.

**What to watch in the next training run.** With a freshly built net: `pIllM` should fall from ~0.994 toward ≪0.1 over the first few thousand steps (today: flat at 0.9967); `legalMass` should rise from ~0.003 toward ~1. `pLossWin` starts ~9 and should *decrease* (not stick). `playedMoveProb` should rise from ~0.25 toward the ε=0.1 equilibrium ~0.90. `pLogitAbsMax` and `gNorm` should stay bounded (sanity check vs. the `CHECK_NEXT.md` divergence — this change shouldn't reintroduce it). The "f4-e6 everywhere" probe behaviour should disappear once illegal mass drains. Optionally: resuming the current collapsed `.dcmsession` post-fix should claw `pIllM` back from 0.997 (the gradient on the inflated illegal logits is now ~`softmax_raw(illegal)`, currently large) — a fresh run is the clean validation either way.

---

## 2026-05-10 17:00 CDT — Anti-collapse: drop negative-advantage branch of policy gradient, add label smoothing to policy CE target (DESIGN)

**Files:** `Training/ChessTrainer.swift` (`buildTrainingOps`: new `labelSmoothingEpsilonTensor` scalar placeholder declared next to its consumer; in-graph construction of the smoothed CE target via `legalMask / reductionSum(legalMask, axis=1)` for `uniform_over_legal`, then `(1−ε)·oneHot + ε·uniformOverLegal` for `smoothedTarget`; `softMaxCrossEntropy` now receives `smoothedTarget` instead of the raw `oneHot`; new `advantagePositive = graph.maximum(advantageNormalized, 0)` gate inserted before the `weightedCE` multiplication; updated comment blocks on the dropped CE clamp and the new advantage gate documenting the failure modes that motivated each change; tuple signature and return statement gain `labelSmoothingEpsilon`. New `var policyLabelSmoothingEpsilon: Float` on `ChessTrainer` with constructor parameter (default 0.1); matching `labelSmoothingEpsilonPlaceholder` / `labelSmoothingEpsilonNDArray` / `labelSmoothingEpsilonTensorData` fields plus init- and reset-time wiring; `buildFeeds` writes the current scalar each step via `writeBytes`; `feedsForBatch` maps the placeholder into the cached feeds dict.), `Training/TrainingParameters.swift` (new `@TrainingParameter PolicyLabelSmoothingEpsilon` enum, default 0.1, range 0.0…0.9, category Optimizer, liveTunable; matching stored property `policyLabelSmoothingEpsilon: Double` with `didSet` persistence; init read; collectValues entry; applyOne case; allKeys entry), `App/UpperContentView/UpperContentView.swift` (trainer constructor call site forwards `policyLabelSmoothingEpsilon: Float(trainingParams.policyLabelSmoothingEpsilon)`; trainer-reuse path also writes `trainer.policyLabelSmoothingEpsilon = …` so resumed-session trainers pick up live edits), `parameters.json` (alphabetically-inserted `policy_label_smoothing_epsilon : 0.1`), `DrewsChessMachineTests/TrainingParametersTests.swift` (registry size 34 → 35).

Two structural changes to the policy loss in response to the divergence-mechanism analysis in `CHECK_NEXT.md`. Both target the property of the prior loss that made it diverge instead of converge: the policy CE `−adv · log p(played)` had **no lower bound** when `adv < 0`, because `log p(played) → −∞` as the trainer pushes `p(played) → 0`, and the optimizer is happy to keep doing so. The gradient on the played-move logit at that limit is the non-vanishing constant `−adv ≈ |adv|`, so there's no equilibrium for negative-advantage positions; the trainer just runs forever. Combined with momentum integrating consistent gradient direction and `gradClipMaxNorm`'s clip preserving direction (not direction × magnitude), this produced the runaway documented in `dcm_log_20260509-155952.txt` — `pLoss = −64,868`, `gNorm = 34,160`, `pLogitAbsMax = 45,710` at the 23-hour mark of a clean no-arena run.

**Change 1: `max(0, advantageNormalized)` before the CE multiplication.** Only positive-advantage positions contribute to the policy gradient. Negative-advantage positions are gated to zero on the policy side; they still flow to the value head via the unchanged `(z − network.valueOutput)²` term, so the value head continues to learn from losing-side outcomes. This change converts the policy loss into the same shape as supervised cross-entropy on the positive-advantage subset of positions: bounded below by zero, gradient `(target − p)` vanishes as the policy approaches the target. It's equivalent to reward-weighted regression on positive-reward samples, a known stable reformulation of REINFORCE that's used in offline RL precisely because it doesn't have the unbounded-loss property of signed-advantage policy gradient.

**Change 2: label smoothing on the CE target.** Replaces the one-hot played-move target with `(1−ε)·oneHot(played) + ε·uniform(legal)`, where `uniform(legal)` puts equal mass on every legal cell and zero on illegal cells. At ε=0 this is bit-exact the legacy one-hot behavior. At ε=0.1 (the new default) the loss equilibrium becomes `p(played) ≈ 1 − ε + ε/|legal|` per position — a *reachable* fixed point at finite logits, around `log(0.9033 / 0.00333) ≈ 5.6` between the played-move logit and the average other-legal logit. With the prior one-hot target the equilibrium was `p(played) = 1`, which requires `logit(played) = +∞`; that unreachable attractor is the structural reason `pLogitAbsMax` climbed to 45,710. The smoothed target also gives the loss a **self-correcting** property: if `p(played) > 1 − ε`, the gradient on the played-move logit flips sign and pulls it back. Per-position concentration is hard-capped at `1 − ε`, so the delta-policy degenerate mode is structurally impossible.

**Why both, not just one.** Either change alone is incomplete. Change 1 alone leaves the equilibrium at `p(played) = 1` (one-hot target) — still unreachable, still drives unbounded logits, just on positive-advantage positions only; the slope is gentler but the divergence is the same. Change 2 alone leaves the negative-advantage branch unbounded — `−adv · CE(smoothed, p)` still has no lower bound when `adv < 0` and `p` moves arbitrarily far from `target`. Both together turn the policy loss into a structurally bounded, supervised-CE-shaped objective: per-position loss bounded by `H(smoothedTarget) ≈ 0.64 nats` (at ε=0.1, 30 legal moves), gradient `advNorm · (p − target)` clamped at zero for negative `advNorm` and bounded at `1 − ε` magnitude for positive `advNorm`. `pLogitAbsMax` should stabilize around 5–10 in steady state; `pwNorm` should stay near init (≈12), not grow to the 68 the runaway reached.

**Configuration.** `PolicyLabelSmoothingEpsilon` is `liveTunable: true`, default 0.1, range [0.0, 0.9]. Setting ε=0 reverts the label-smoothing portion to the legacy one-hot target (the `max(0, advNorm)` gate stays in effect); useful for A/B comparisons against the old behavior. Range upper bound is 0.9 not 1.0 to keep the played-move target at least slightly above the uniform-over-legal mass. Persisted to UserDefaults via the macro-generated `didSet`; `parameters.json` exports it; new `TrainingSettingsPopover` UI not yet wired (parameter is editable via the JSON file or by direct UserDefaults manipulation until that lands). Session-file persistence (`SessionCheckpointFile.policyLabelSmoothingEpsilon`) not yet wired either — across-launch consistency comes from UserDefaults, not from the per-session pin.

**What this doesn't fix.** Stops the numerical divergence and the delta-policy degenerate-mode collapse, with high confidence. Does **not** by itself guarantee arena scores improve over time. The closed-loop self-confirmation issue (trainer reinforces moves it already plays confidently, regardless of whether those moves are actually good) is separate from the collapse mechanism and would need different interventions — champion-as-teacher KL distillation, multi-sample exploration, or temperature-anneal curricula — to address. Those are deferred to follow-on changes; this PR's contract is "stop the run-destruction failure mode," not "produce a strong chess engine."

**What to watch in the next training run.** `pLogitAbsMax` should stay in 5–10 over the run (was reaching 45,710); `pwNorm` should stay near 12.5 (was reaching 68); `gNorm` should stay below `gradClipMaxNorm=30` for most steps; `pEnt` should stay above ≈0.64 (the smoothed-target entropy floor); `pLossLoss` should be near zero (since negative-advantage positions contribute nothing). `pLoss` should be small positive in the early run and may drift toward zero as the policy approaches the smoothed target; it should not go strongly negative. Arena scores are an independent question and may stay flat — if they do, that's the signal-quality / closed-loop issue, not a regression of this change.

---

## 2026-05-10 15:30 CDT — Finding: post-19d8ab6 trainer divergence is internal, not promotion-driven (no-arena 23-hour run confirms) (DESIGN)

**Artifact:** `CHECK_NEXT.md` (full investigation, hypotheses, candidate fixes). **Session logs:** `~/Library/Logs/DrewsChessMachine/dcm_log_20260509-135538.txt` (with-promotion baseline, build 873) and `dcm_log_20260509-155952.txt` (no-promotion validation, build 875, ~23h). **No source files changed in this entry beyond the small `arenaAutoSec=` field added to the [STATS] `cfgStr` in `App/UpperContentView/UpperContentView.swift` (build 875) so the per-session auto-arena interval is now visible in the log.**

A pair of sessions on the `19d8ab6` head reproduced and isolated a previously-untracked trainer-side runaway. The first session (`dcm_log_20260509-135538.txt`, build 873, 6 arenas, one promotion at step 2492 with score 0.5117) ended at step 3864 with `pLoss=-179`, `gNorm=344`, `pLogitAbsMax=326`, `pLossWin/pLossLoss` asymmetry of 4:1 (+281 vs -1158). Initial hypothesis: promotion triggers it. Dashboard view of `gNorm` and `‖v‖` (momentum velocity L2) charts contradicted that — the hockey-stick inflection on both is **left** of the promote playhead. The hypothesis was revised to: the runaway is internal to the trainer, driven by (a) the per-position cross-entropy clamp dropped in `19d8ab6` ("gNorm clip handles it"), (b) sign-preserving RMS advantage with no mean-centering (`901898f`), and (c) momentum integration. The mechanism is a positive-feedback loop: policy concentrates → `−log p(played)` heavy-tails → RMS advantage preserves sign on tail terms → CE loss explodes → raw `gNorm` overtakes `gradClipMaxNorm=30` by an order of magnitude → clip preserves direction so every clipped step pushes the same way → momentum accumulates the consistent direction → bigger logits → loop closes. Promotion's role, per the original hypothesis, was a 2-3× amplifier via champion-swap and buffer-distribution shift, plus pre-existing momentum carried through the arena pause.

The validation run (`dcm_log_20260509-155952.txt`, build 875, **0 promotions**, 23 hours) diverged anyway. Trainer ID stayed `20260509-12-o1mU-1` and champion stayed `20260509-12-o1mU` for the entire run. First `[ALARM] policy may be collapsing` fired at step 2675 (1h11m, `gNorm=40`, `pEnt=0.94`). `[ALARM] Critical Training Divergence` fired ~step 2860 (`gNorm=130`). By step 3304 (1h28m): `gNorm=462`, `pLogitAbsMax=473`. Final state at step 34013: `pLoss=-64,868`, `gNorm=34,160`, `pLogitAbsMax=45,710`, `pwNorm=68.09` (5.5× expansion from initial 12.44), `pEnt=0.13`, `top1Legal=0.76`. The system ran for 23 hours without crashing despite numerically extreme weights — MPSGraph handled the magnitudes gracefully, but the model is destroyed.

The "promotion as amplifier" caveat in the hypothesis was wrong. The no-arena run diverged **faster and harder** than the with-promotion run, not slower. Working theory: arena pauses (~38s each) were inadvertent cooldowns and the post-promotion buffer refresh introduced enough new-distribution positions to dilute over-fitting. The failure mode also differs: previous run had `pEnt≈1.4` floor even at high `gNorm` (policy still spread); no-arena run had `pEnt` fully collapse to 0.13 with `top1Legal=0.76` (degenerate delta policy). Both pathological; no-promotion mode is structurally simpler — the trainer over-fits a static-distribution buffer and concentrates on one cell per state. So promotion was, paradoxically, mildly stabilizing — not because of anything it does deliberately, but because the periodic distribution churn slowed the over-fitting attractor.

Tangentially observed during the validation run: someone retuned `policyEntropyAlarmThreshold` from 5.0 → 1.0 (which fixes the masked-entropy unreachability noted in `CHECK_NEXT.md` — the prior 5.0 threshold was set against unmasked entropy with ceiling `log(4864)≈8.49`, but the bonus has been on masked logits since `19d8ab6` with ceiling ~`log(35)≈3.55`, so 5.0 was unreachable). Two new alarms `[ALARM] Training Divergence Warning` (`gNorm` trigger ~50) and `[ALARM] Critical Training Divergence` (`gNorm` trigger ~130) appeared — these are exactly the gNorm-tripwire alarms `CHECK_NEXT.md` recommended.

The implementation candidates remain those in `CHECK_NEXT.md`: (1) soft cap on `pLogitAbsMax` via a magnitude penalty on the policy-head pre-softmax output (cheap, doesn't fight any other loss term, doesn't zero recovery gradients), or (2) per-position CE-gradient clamp (bounds the loop without zeroing the surprising-played-move gradients the `19d8ab6` commit was trying to preserve). Either should bound the positive-feedback loop. Implementation has not yet started — the user wants the finding documented before choosing the intervention.

Side change in build 875: the `[STATS]` line's `cfgStr` now includes `arenaAutoSec=<N>` (the live value of `TrainingParameters.shared.arenaAutoIntervalSec`) immediately after `arenaGames=<M>`. The value is read inside the existing `await MainActor.run { … }` tuple in `App/UpperContentView/UpperContentView.swift` alongside the other live trainer scalars. Motivation: there's no other log line that echoes the auto-arena interval, so verifying "no auto-arena will fire" before a long experimental run required opening the popover; now it's visible in every `[STATS]` emit.

---

## 2026-05-05 22:00 CDT — Tabbed Training Settings popover (Optimizer / Self Play / Replay), live-propagating replay-ratio control, main-screen control sweep, save-verify v2 fix, two pLoss chart hover bugs, latent arena-tau live-push bug (DESIGN)

**Files:** `App/UpperContentView/TrainingSettingsPopover.swift` (full rewrite — single-section view replaced with a tabbed view: segmented Picker at top + per-tab subviews `OptimizerTab` / `SelfPlayTab` / `ReplayTab`; each row uses a shared `PopoverRow<Stepper: View>` private struct; new `liveIntBinding` / `liveDoubleBinding` / `liveDelayRow` helpers on `ReplayTab` for the live-propagating fields; `.onDisappear { onCancel() }` so outside-click also routes through the cancel-revert path), `App/UpperContentView/UpperContentView.swift` (new `@State` for `trainingBatchSizeEditText`, `selfPlayWorkersEditText`, `replayRatioTargetEditText`, `replaySelfPlayDelayEditText`, `replayTrainingStepDelayEditText`, `replayRatioAutoAdjustEditValue` + matching error flags + cancel-revert stash variables `originalReplayRatioTarget` / `originalReplaySelfPlayDelayMs` / `originalReplayTrainingStepDelayMs` / `originalReplayRatioAutoAdjust`; new methods `trainingPopoverCancel`, `trainingPopoverApplyLiveReplayRatioTarget`, `trainingPopoverApplyLiveSelfPlayDelay`, `trainingPopoverApplyLiveTrainingStepDelay`, `trainingPopoverApplyLiveReplayRatioAutoAdjust`; extended `trainingPopoverSeedFromParams` to seed all new fields and capture stash; extended `trainingPopoverSave` to validate + write the new non-live fields and emit commit-time `[PARAM]` log lines for the live fields; deleted orphaned helpers `trainingStepDelayBinding`, `selfPlayStepDelayBinding`, `applySpTauEdit`, `applyArTauEdit`; deleted main-screen Step-Delay/SP-Delay/Replay-Ratio-target/SP-tau/Buffer-Cap/Prefill HStacks; left a read-only Replay-Ratio status row on the main screen per user request; `samplingScheduleBox?.setSelfPlay(...)` push added at the end of `trainingPopoverSave`'s self-play tau changes), `App/UpperContentView/ArenaSettingsPopover.swift` (no source change), `App/UpperContentView/UpperContentView.swift` (`arenaPopoverSave` now also calls `samplingScheduleBox?.setArena(buildArenaSchedule())` to push tau changes into the live schedule — pre-existing latent bug surfaced while cleaning up the orphaned `applyArTauEdit`), `Persistence/CheckpointManager.swift` (`verifyModelFile` gains a `forwardPassPrefixCount: Int? = nil` parameter; the trainer-file save site passes `championWeights.count` so the forward-pass round-trip step loads only the base prefix into the inference scratch network; the bit-compare step still covers the full 220-tensor v2 payload so velocity tensor disk integrity is verified unchanged), `Views/Charts/TrainingChartGridView/PolicyValueLossChart.swift` and `PolicyLossSplitChart.swift` (header readouts now route through `TrainingChartGridView.hoverReadoutTraining` per series; was previously reading `buckets.last?.X?.max` only so the crosshair RuleMark moved but the displayed value stayed stuck at the latest sample; added per-series `PointMark` highlights at the hover position to match the single-series `MiniLineChart` pattern), `Training/TrainingStepDelayBox.swift` (DELETED — orphan after the popover refactor; the training worker reads delay from `replayRatioController.recordTrainingBatchAndGetDelay(...)`).

The bulk of this entry is one cohesive UI consolidation: every editable training-side parameter that was scattered across inline rows on `UpperContentView` now lives in a tabbed popover anchored to the existing top-bar Training chip. Three tabs:

- **Optimizer**: existing fields (LR + warmup + momentum + √-batch, entropy + clip + decay + K, draw penalty) plus new **Training batch size** field with stepper.
- **Self Play**: Concurrency stepper + self-play temperature schedule (start / decay / floor) with live "reached at ply N" hint mirroring the Arena tau panel.
- **Replay**: Buffer Capacity (live "≈ X GB" hint computed from `ReplayBuffer.bytesPerPosition`), Pre-train Fill (live "(N %)" hint), and a **Replay-ratio control** section with: editable Target ratio, live current/target ratio badge color-coded by distance from target (green within ±10%, orange to ±30%, red beyond), Self-play delay, Train step delay, and the Enable-automatic-control checkbox. When the auto checkbox is checked, the two delay fields collapse to read-only "<N> ms (auto)" readouts that refresh via the parent's heartbeat with `replayRatioSnapshot.computedDelayMs` and `computedSelfPlayDelayMs`; when unchecked, both fields swap back to editable TextField + Stepper.

Four fields propagate live to `trainingParams` on every keystroke / stepper press / checkbox toggle while the popover is open: `replayRatioTarget`, `selfPlayDelayMs`, `trainingStepDelayMs`, `replayRatioAutoAdjust`. The user can watch the live ratio badge respond as they edit. On Cancel (or outside-click via `.onDisappear`), the parent reverts those four fields to the values it stashed when the popover opened — no warning prompt, by design. On Save, the stash becomes the new pre-edit baseline so the subsequent `.onDisappear`-triggered `onCancel()` is idempotent. Single commit-time `[PARAM]` log line per field (no per-keystroke noise) mirroring the existing `[PARAM]` pattern.

The remaining popover fields (training batch size, self-play workers, self-play tau, buffer capacity, pre-train fill) follow the standard transactional Save model: changes only commit when the user clicks Save; Cancel discards.

**Save-verify v2 fix.** A user save attempt surfaced `Save failed: Post-save forward-pass verification raised: Weight load mismatch: expected 128 tensors, got 220`. Root cause: the trainer `.dcmmodel` is v2 layout (trainables + bn + velocity = 92 + 36 + 92 = 220 tensors at this architecture), but `verifyModelFile` was loading the full payload into a throwaway *inference-mode* scratch network whose `loadWeights` only accepts the base prefix (trainables + bn = 128). The forward-pass round-trip step now slices both the original and the readback to `forwardPassPrefixCount` tensors before loading; the bit-compare step at the top of `verifyModelFile` still iterates all 220 tensors so velocity tensor on-disk integrity is still verified. The pre-existing v2 momentum work made this latent — every session with momentum velocity persisted would have hit this on save, but the symptom was new this session for the user.

**Hover-readout bug fix on two charts.** `PolicyValueLossChart` and `PolicyLossSplitChart` were the only two charts in the grid still computing their headers from `buckets.last?.X?.max` without consulting `hoveredSec`. The crosshair RuleMark moved correctly but the header value stayed stuck at the latest sample. Both now use `TrainingChartGridView.hoverReadoutTraining` per series (matching `MiniLineChart`, `LegalMassChart`, `EntropyChart`, etc.) and render `PointMark` highlights at the hover position. Audited every other chart in the grid; all were already hover-aware.

**Latent arena-tau live-push bug fix.** The orphaned `applyArTauEdit` was the only writer to `samplingScheduleBox?.setArena(buildArenaSchedule())`. With it deleted, `arenaPopoverSave` would write to `trainingParams.arenaStartTau` / `arenaTargetTau` / `arenaTauDecayPerPly` but the live `samplingScheduleBox` would keep its session-start snapshot — so arena-tau changes via the popover wouldn't take effect until the next Play-and-Train start. Fix: `arenaPopoverSave` now also calls `setArena` after the tau writes, symmetric with the new `setSelfPlay` push at the end of `trainingPopoverSave`. Both pushes are no-ops outside an active session (the box is nil).

**Main-screen cleanup.** Removed every editable parameter input from `UpperContentView` body that has a home in either the Training Settings or Arena Settings popover: Step Delay text+stepper, SP Delay text+stepper, Replay-Ratio target stepper + Auto toggle, SP-tau three-field row, Buffer-Cap + Prefill text fields. Kept on main screen as **read-only display**: the "Replay Ratio: 0.90 target: 1.10 (auto)" status row — current vs target with red tinting when off-target, plus an "(auto)" hint when auto-control is on.

**Dead-code removal.** `TrainingStepDelayBox.swift` was a SyncBox-backed Int that the orphaned `trainingStepDelayBinding` mirrored on every step. The training worker has long read its delay from `replayRatioController.recordTrainingBatchAndGetDelay(currentDelaySettingMs:)` instead, so the box was reachable but unread. File deleted; `@State`, init, and cleanup removed from `UpperContentView`. The `stepDelayLadder` / `snappedNextDelayRung` static helpers stay — they're still used by other code paths (auto-computed delay snapping in the controller-readback path).

Compatibility: no schema change; no on-disk format change. The popover refactor is purely UI, with the same parameters and same `[PARAM]` log line shape per save commit. Old session files load unchanged. The `verifyModelFile` extension is additive — the new parameter defaults to nil for the existing champion-file call site.

---

## 2026-05-05 17:30 CDT — Decoupled weight decay (AdamW-style), velocity snapshot at arena, momentum session save/load, vNorm/μ on STATS, gNorm clip line, CPU+GPU combined chart, pwNorm chart (DESIGN)

**Files:** `Training/ChessTrainer.swift` (optimizer SGD update rewritten — combinedUpdate → split velocity vs decay step; new `velocityGlobalNormTensor` and `velocityNorm` field on `TrainStepTiming`; new `_velocityNormWindow` rolling window + `rollingVelocityNorm` Snapshot field; new public `exportVelocitySnapshot()` / `loadVelocitySnapshot(_:)` API; updated docstrings on `momentumCoeff` and momentum graph placeholder), `Training/TrainingParameters.swift` (`MomentumCoeff` description rewritten — drops obsolete "amplifies effective step size by ~10×" decay-coupling language), `Persistence/SessionCheckpointFile.swift` (new Optional `momentumCoeff: Float?` on `SessionCheckpointState`), `App/UpperContentView/UpperContentView.swift` (save site populates `momentumCoeff`; resume block adds `[RESUME-PARAM] momentum_coeff` log on both branches; arena-start captures `trainerSnapshotVelocity` alongside `trainerSnapshotWeights`; promotion path replaces `resetVelocitiesToZero()` with `loadVelocitySnapshot(trainerSnapshotVelocity)`; `[STATS]` line gains `vNorm=` and `μ=` next to `gNorm=`; off-main `trainer.momentumCoeff` race fixed by reading the already-captured `momentum` local from the existing `MainActor.run` block; heartbeat sampler at line 2192 plumbs `rollingPolicyHeadWeightNorm` into the chart pipeline), `Charts/ChartDecimation.swift` (new `policyHeadWeightNorm: ChartBucketRange?` on `TrainingBucket` + matching `NumericAccumulator` and absorb/finalize wiring), `Training/TrainingChartSample.swift` (new `rollingPolicyHeadWeightNorm: Double?`), `Views/Charts/TrainingChartGridView.swift` (CPU MiniLineChart slot replaced with new `CpuGpuChart`; standalone GPU MiniLineChart slot replaced with `pwNorm` MiniLineChart; gNorm tile gains a dashed clip-threshold reference line driven by `gradClipMaxNorm`), `Views/Charts/TrainingChartGridView/CpuGpuChart.swift` (new — dual-line CPU+GPU chart on a single tile with combined header readout), `Views/Charts/TrainingChartGridView/MiniLineChart.swift` (new optional `referenceLine: Double?` + `referenceLineLabel: String?` + `referenceLineColor: Color` parameters; rendered as a dashed `RuleMark(y:)` with optional inline annotation), `App/LowerContentView.swift` (new `gradClipMaxNorm: Double` forwarded through to the grid), `App/ContentView.swift` (passes `TrainingParameters.shared.gradClipMaxNorm` to `LowerContentView`), `DrewsChessMachineTests/MomentumOptimizerTests.swift` (three new tests: `testMomentumCoeffRoundTripsThroughSessionState`, `testDecoupledDecayMatchesCoupledAtZeroMomentum`, `testVelocitySnapshotRoundTrip`), `DrewsChessMachineTests/ChartDecimatorTests.swift` (fixture updated for the new `rollingPolicyHeadWeightNorm` field).

Five interlocking changes that tighten the optimizer, close session-reproducibility gaps, expose more of the per-step health signals, and shore up the chart grid:

- **Decoupled weight decay** (Loshchilov & Hutter 2017, the AdamW form) replaces the historical PyTorch-default coupled-L2 form. Old: `v_new = μ·v_old + (clipped_grad + decayC·θ)`, `θ_new = θ − lr·v_new` — decay folded into velocity, so its strength got the same `1/(1−μ)` amplification the gradient term gets. New: `v_new = μ·v_old + clipped_grad`, `θ_new = θ − lr·v_new − lr·decayC·θ` (decay term skipped for biases / BN affine via `network.trainableShouldDecay`). At μ=0 this reduces bit-exact to the prior coupled form, so existing μ=0 trajectories are preserved. At μ>0, decay is now independent of momentum — raising μ no longer silently amplifies decay. Motivation: every modern training library (timm, lc0, HuggingFace, AdamW) uses decoupled decay; the old coupled form's μ-decay coupling was a footgun on a project that exposes μ as a tunable parameter. Bit-exact verification is captured in `testDecoupledDecayMatchesCoupledAtZeroMomentum`.

- **`momentumCoeff` is saved with sessions.** The schema previously persisted every other tunable trainer scalar (LR, weight decay, grad clip, policy scale K, draw penalty, entropy coeff, lr warmup steps, sqrt-batch-scaling) but silently dropped `momentumCoeff` — meaning a save with μ=0.7 would silently resume at whatever the user's slider currently held. New `Optional<Float>` field on `SessionCheckpointState` with the same Optional-and-fallback pattern as the rest of the schema; `[RESUME-PARAM] momentum_coeff: <before> -> <after>` log on the from-session branch and `[RESUME-PARAM] momentum_coeff: saved=nil applied=<X> (defaulted)` on the legacy-fallback branch. The `[PARAM] momentumCoeff: <old> -> <new>` log on user-driven slider changes was already in place. Velocity buffers themselves were already correctly persisted in `trainer.dcmmodel` v2 layout; this completes the picture.

- **Velocity snapshot at arena start, restore on promotion.** The old behavior zeroed the trainer's velocity buffer after promotion on the reasoning that the just-overwritten weights had nothing to do with the accumulated velocity's direction. That threw away the velocity that *built* the validated candidate — which is precisely the right velocity for the new weight surface. New behavior: at arena start, alongside the candidate-weights snapshot, also snapshot the trainer's velocity into `trainerSnapshotVelocity: [[Float]]`; on promotion, after copying candidate weights into both champion and trainer, restore the snapshotted velocity via the new `loadVelocitySnapshot(_:)` API. `resetVelocitiesToZero()` is retained as an explicit-discard escape hatch (still used by tests). Round-trip verified by `testVelocitySnapshotRoundTrip`.

- **`μ` and `||v||` (post-update velocity L2 norm) added to the `[STATS]` line, plus a `||v||` chart and a `pwNorm` chart.** New `velocity_global_norm` MPSGraph scalar tensor, accumulated as the sum of per-velocity squared sums alongside the existing `gradGlobalNorm` accumulation in `buildTrainingOps`. Reported as `vNorm=` next to `gNorm=`, with `μ=` immediately following. Provides a direct "is velocity over-accumulating?" signal — under independent gradients the steady-state velocity-norm is roughly `||g||·√(1/(1−μ²))`, so a vNorm-to-gNorm ratio rising above ~3 signals correlated-direction velocity buildup. Chart-grid changes: the standalone CPU MiniLineChart and standalone GPU MiniLineChart are consolidated into a single `CpuGpuChart` (CPU blue, GPU indigo, combined header `CPU N% / GPU M%`) — the visual relationship between the two is more diagnostic than either curve alone (e.g. GPU dropping while CPU stays pinned points to a CPU-side bottleneck). The freed slot now hosts a `pwNorm` MiniLineChart driven by `policyHeadWeightNorm`, so the policy-head 1×1 conv weight L2 norm — the empirical leading indicator of policy-head saturation — is plotted alongside `gNorm` and `||v||`.

- **gNorm chart now shows the gradient-clip threshold.** New optional `referenceLine`/`referenceLineLabel`/`referenceLineColor` parameters on `MiniLineChart` render a dashed horizontal `RuleMark` with an inline annotation. The gNorm tile sets `referenceLine: gradClipMaxNorm, referenceLineLabel: "clip <N>"`. Threaded through `ContentView → LowerContentView → TrainingChartGridView` using the same forwarding pattern as `replayRatioTarget` and `promoteThreshold`. Reads update on the next chart re-render after the user changes `gradClipMaxNorm` via the popover. Motivates because: with the gNorm trace consistently sitting in [23, 50] against `gradClipMaxNorm = 10`, the clip is permanently active and every weight's gradient is being scaled by `10/gNorm` — a fact that wasn't visible on the chart before this change.

Side concerns: an off-main read of `trainer.momentumCoeff` from the [STATS] emit loop was caught during recheck and replaced with the existing main-actor-captured `momentum` local from the same `MainActor.run` block that captures every other live trainer scalar (matches the codebase's existing "snapshot all trainer scalars on main, then format off-main" pattern). One docstring on `momentumCoeff` and the inline comment on the momentum-coeff graph placeholder were updated to drop "weight decay scales with μ" language now that decoupled decay holds them independent. Three new tests cover (1) μ session round-trip via `SessionCheckpointState.encode()` / `decode()`, (2) decoupled-decay produces finite loss + non-zero velocity at μ=0, (3) `loadVelocitySnapshot` touches only velocity (base weights and BN running stats remain at the post-evolution state, not the pre-snapshot state).

Backward compatibility: legacy `.dcmsession` files without `momentumCoeff` decode unchanged (Optional field falls through to the user's current slider value); legacy `trainer.dcmmodel` v1 files (no velocity payload) continue to load via the existing v1-acceptance branch in `loadTrainerWeights`. v2 trainer.dcmmodel files written under the *old* coupled-decay formula and loaded under the new decoupled-decay formula carry baked-in decay terms in the saved velocity that will gradually wash out as μ-weighted decay over the next ~`ln(0.01)/ln(μ)` steps; this is a transient, not a correctness break, and only matters if a user had a session saved with high μ under the old code (the default was μ=0 so most users have zero-velocity saves).

---

## 2026-05-01 12:00 CDT — Centralized `TrainingParameters` system + `--show-default-parameters` / `--create-parameters-file` CLI flags (DESIGN)

**Files:** `DrewsChessMachine/DrewsChessMachine/TrainingParameters.swift` (full rewrite from a 780-line sketch), `DrewsChessMachine/DrewsChessMachine/CliTrainingConfig.swift` (slimmed from ~200 lines to ~95), `DrewsChessMachine/DrewsChessMachine/ContentView.swift` (29 `@AppStorage` + 8 `@State` removed, ~340 reference rewrites, `currentParametersConfig()` deleted, `applyCliConfigOverrides` rewritten to dispatch through the singleton), `DrewsChessMachine/DrewsChessMachine/DrewsChessMachineApp.swift` (new pre-flight CLI flag handling), `DrewsChessMachine/Packages/TrainingParametersMacro/` (new local SwiftPM package with the `@TrainingParameter` Swift macro), `DrewsChessMachine/DrewsChessMachineTests/TrainingParametersTests.swift` (new), `DrewsChessMachine/DrewsChessMachineTests/CliTrainingConfigTests.swift` (rewritten for the new schema), `.claude/skills/autotrain/SKILL.md` (step 3 seed path now invokes the new flag, embedded defaults JSON block deleted).

Replaces the prior sprawl of training parameters across `@AppStorage`, `@State`, `static let *Default` constants on `ChessTrainer` / `SamplingSchedule`, and inline literals — all 29 training parameters now live in a single `@MainActor @Observable` singleton `TrainingParameters.shared`. Per-key declarations use the new `@TrainingParameter` macro for ~6 lines per parameter (vs. ~25-line boilerplate without macro). SwiftUI binds via `@Bindable var trainingParams = TrainingParameters.shared` in `ContentView` (sync, native, no `await`); off-main / structured-concurrency consumers take a snapshot (`let p = await TrainingParameters.shared.snapshot(); p.entropyBonus`) — `Sendable`, lock-free, immutable. Persistence happens automatically on every property `didSet` via `UserDefaults`, replacing `@AppStorage`'s implicit storage; per-key validation runs through `definition.validate(_:)` on every typed setter. New CLI flags `--show-default-parameters` and `--create-parameters-file [path]` (with `--force`) emit canonical defaults to stdout/disk for autotrain seeding without launching the GUI; the autotrain SKILL's embedded "Default parameters" JSON block is removed in favor of the flag (which had drifted from the actual GUI defaults across 11 of 29 parameters). Live-tuning policy: `liveTunable: Bool` on each `TrainingParameterDefinition` distinguishes parameters that propagate to the running trainer mid-session (e.g. `selfPlayWorkers` via the Stepper) from snapshot-only ones that take effect at the next session boundary.

---

## 2026-04-21 00:00 CDT — BN warmup at fresh-network init + raise `gradClipMaxNormDefault` 5 → 30 (DESIGN)

**Files:** `ChessMPSNetwork.swift`, `ChessNetwork.swift`, `ChessTrainer.swift`, `ContentView.swift`, `DrewsChessMachineTests/PolicyHeadCorrectnessTests.swift` (new).

Motivated by an ML-team correctness review of the policy and value heads. The investigation produced 19 new XCTest cases (244 → 245 total) covering the encoding bijection on 1000+ random-walk states, NCHW reshape vs `oneHot` end-to-end, batched-vs-single evaluate equivalence, He-init weight std, BN training-mode formula, every trainable getting gradients in one step, BN running stats EMA-updating during training, and seed-averaged inference-mode legalMass behavior at init. None of those tests surfaced a math/encoding bug — but the legalMass test caught a real **inference-mode bootstrap pathology** in the fresh-champion path: `ChessNetwork(bnMode: .inference)` initializes `running_mean=0, running_var=1`, which makes `graph.normalize` reduce to near-identity. For an 8-block residual+SE tower with He-init weights, identity BN lets activation variance compound through the skip path until one randomly-chosen 1×1 policy-conv channel captures 50–95% of the softmax mass. Self-play with that champion then degenerates to ~uniform legal-move sampling (legal-only masking gathers near-equal logits because the dominant channel's cells rarely overlap with legal cells), the replay buffer fills with no-signal data, the trainer can't learn from no-signal data, the candidate never beats the champion, no arena promotion fires, and the champion stays in the broken state forever. The session.json from the most recent run shows 5 arena attempts at scores `[0.51, 0.525, 0.515, 0.52, 0.5075]`, all kept — exactly the loop closing on itself.

The fix has two parts:

- **`ChessMPSNetwork.init(.randomWeights)` now runs a one-shot BN warmup pass.** Builds a sibling `ChessNetwork(bnMode: .training)` with the same trainable weights, runs one batched forward on a 64-ply random self-play (continuous walk from `.starting`, restart on terminal), reads each BN layer's `batch_mean` / `batch_var` out as graph target tensors, and writes them into the inference network's `running_mean` / `running_var` via the existing `weightLoadPlaceholders` / `weightLoadAssignOps` machinery. Synchronous wrapper (semaphore-bridged Task.detached at `.userInitiated` priority) so the network is fully calibrated by the time `init` returns. Cost: one extra graph build + one batched forward + one assign-only graph run, ~10s of ms; happens exactly once per fresh random-init network. Per-layer mean of `running_var` after warmup lands in `[0.12, 0.59, 0.61, 0.72, 0.63, 0.93, … 1.96, 0.62, 1.76]` (alternating bn1/bn2 across the 8-block tower + value head) — matches the order of magnitude of running stats found in saved trainer.dcmmodel files. Test gate `testRandomWeightsInitPopulatesBNRunningStats` asserts running stats actually drift from defaults; `testInferenceNetworkPolicyAtInitHasReasonableLegalMass` asserts mean legalMass-vs-uniform ratio across 4 networks × 32 random-walk positions sits ≥ 0.3 (pre-warmup it sat 0.05–0.20; post-warmup 0.5–1.5).
- The two-mode plumbing (training-mode batch-stat surfacing) lives in `ChessNetwork`: new `bnBatchMeanTensors` / `bnBatchVarTensors` arrays populated during graph build (training mode only); new `computeBatchStats(boards:count:)` and `loadBNRunningStats(means:vars:)` async methods built on existing primitives. `bnRunningStatsVariables` ordering (mean-then-var per layer in build order) maps 1:1 to `bnBatchMeanTensors[i]` / `bnBatchVarTensors[i]`.
- Architectural choice: warmup baked into `.randomWeights` (always), not a separate `.randomWeightsCalibrated` mode. Five of six fresh-network construction sites (`candidateInferenceNetwork`, `arenaChampionNetwork`, `CheckpointManager` verification scratch, etc.) immediately call `loadWeights(...)` after construction, which overwrites the warmup-calibrated stats with the loaded ones — they pay a few ms of waste, but the alternative (multiple init modes one of which is silently broken until `loadWeights` is called) is the kind of footgun this engine has spent debugging effort on before. `performBuild()` (the only site that doesn't immediately load) gets the calibration for free. Trainer-mode networks (`ChessTrainer.init`, `ChessTrainer.resetNetwork`) construct `ChessNetwork(bnMode: .training)` directly and don't go through `ChessMPSNetwork.init` — they don't need warmup because training-mode BN computes batch stats fresh on every forward pass anyway.

**`gradClipMaxNormDefault`** `5.0` → `30.0`. The pre-fix logs show typical `gNorm = 83` against the old `clip = 5` — the global-L2 clip was throwing away ~94% of every step's gradient signal, which is why `pwNorm` stayed pinned at the He-init value of 12.225 across thousands of training steps. With the BN-fix unblocking real signal flowing into the trainer, the appropriate clip threshold is closer to "occasionally-clip-pathological-spikes" than "always-clip-everything-aggressively." `clip = 30` lets typical gradients pass through at full strength while still bounding the worst case. Live-tunable via the existing `gradClipMaxNorm` AppStorage stepper (`ContentView.swift:2158-2159`); in-flight sessions keep their stored value. New sessions pick up `30.0`.

No replay-buffer format changes. No graph topology changes (only inert addition of `batchMeans`/`batchVars` tensor lists in training mode). No `.dcmmodel` schema changes — saved files load unchanged.

Empirical answer the team will want on return: launch with a fresh build, run Play-and-Train, watch `legalMass` trend in `[STATS]`. Pre-fix it sat at uniform (~`n_legal/policySize`). With the BN warmup *and* the looser clip, the trainer should actually move policy weights and `legalMass` should climb above uniform within the first couple of hours. Arena scores should start exceeding 0.5 and eventually cross the 0.55 promote threshold — the loop the previous configuration could never close.

---

## 2026-04-20 23:05 CDT — Reduce `entropyRegularizationCoeffDefault`: `1e-1` → `1e-3` (DESIGN)

**Files:** `ContentView.swift`.

Motivated by an ML review of `ChessTrainer.buildTrainingOps`. Total loss at `ChessTrainer.swift:1749-1762` is `valueLoss + K·policyLoss − c·H(softMax(network.policyOutput))`, where `H` is Shannon entropy over the full 4864-cell softmax and `c = entropyRegularizationCoeff`. The minus sign makes the term an entropy *bonus* — gradient descent rewards the policy for being more uniform across all 4864 cells, including the ~4830 that are illegal in any given position. At `c = 1e-1` the bonus's contribution to total loss at init is ~`0.1 · log(4864) ≈ 0.85` nats, and the per-step gradient pullback on illegal-cell mass is on the same order of magnitude as the CE push on any single cell. The two forces are in a tug-of-war that slows the rise of `legalMassSnapshot.legalMass`.

Ship only the uncontested piece of the review: reduce the default coefficient by 2 orders of magnitude.

- **`entropyRegularizationCoeffDefault`** `1e-1` → `1e-3`.
- Scale analysis: `K · policyLoss` at init ≈ `5 · log(4864) ≈ 42.5` (`policyScaleKDefault = 5`). Per-cell CE gradient magnitude ≈ `K · softmax_j ≈ 1e-3`. Per-cell entropy-bonus gradient at early training ≈ `c · 2e-6`, summed across 4834 illegal cells ≈ `c · 1e-2`. At `c = 1e-3` the summed pullback is `~1e-5` — present as a gentle anti-collapse nudge, ~1 % of the CE force. Does its design job without competing.
- Not `1e-4`: summed pullback `~1e-6` is indistinguishable from zero regularization — "turned off but not admitting it."
- Not `0`: preserves the anti-collapse intent the term was introduced for.
- Live-tunable via UI stepper (`ContentView.swift:2136-2137` AppStorage, edit path at `2982-2993`); in-flight sessions keep their stored value. New sessions pick up `1e-3`. Loaded `.dcmsession` files restore whatever coefficient they recorded (`ContentView.swift:6761-6766`, `SessionCheckpointFile.swift:124`); only sessions with the field absent fall through to the default. The saved-value AppStorage key will be updated separately by the user.

No graph changes. No placeholder additions. No replay-buffer format changes. No diagnostic rewrites. Deferred for the in-house ML team on return: the reviewer's other flags (full-4864 CE vs legal-only inference, noise-distorted replay target, full-softmax diagnostics) were contested in a second-party review and remain open questions. The appendix of `/Users/andrew/.claude/plans/we-were-given-these-vivid-axolotl.md` preserves the alternative design (legal-mask placeholder in the training graph) in case the team wants to revisit.

Empirical answer the team will want on return: run Play-and-Train for a few hours and compare `legalMassSnapshot.legalMass` trajectory vs a prior `c = 1e-1` log. If `legalMass` climbs materially faster, the entropy bonus was the bottleneck. `pEnt` will sit lower at `1e-3` (less bonus → softmax naturally sharpens) — a baseline shift in the logs, not a problem. The `policyEntropyAlarmThreshold = 5.0` against the full-4864 softmax is unchanged.

---

## 2026-04-20 (latest) — Save confirmation UI, periodic autosave, launch-time auto-resume

**Files:** `ContentView.swift`, `AppCommandHub.swift`, `DrewsChessMachineApp.swift`, `PeriodicSaveController.swift` (new), `LastSessionPointer.swift` (new), `DrewsChessMachineTests/PeriodicSaveControllerTests.swift` (new), `DrewsChessMachineTests/LastSessionPointerTests.swift` (new), `DrewsChessMachineTests/CheckpointManagerRoundTripTests.swift` (new), `ROADMAP.md`. Committed as `642df6f` (bundled with the arena/chart-zoom/status-bar batch) plus a follow-up for stale-pointer cleanup.

Motivated by the "Saving session (manual)…" status line silently disappearing without a clear success acknowledgement. The fix grew into three coupled features: a visually distinct three-kind status line (progress/success/error), a 4-hour periodic autosave during Play-and-Train, and an app-launch auto-resume prompt so the most recent autosave isn't just "written and forgotten".

### Save-status UI

- **`CheckpointStatusKind` enum** (`.progress, .success, .error`) replaces the earlier `isError: Bool` flag. Drives both the leading icon (green `checkmark.circle.fill` for success, red `exclamationmark.triangle.fill` for error, none for progress) and the text color (`.green` / `.red` / `.secondary`). All callsites updated to the new `setCheckpointStatus(_:kind:)` signature.
- **Auto-clear lifetimes** diverged by kind: 6 s for progress, 20 s for success, 12 s for error. Success lingers long enough that a user glancing up after a save sees the confirmation instead of the line silently vanishing.
- **Status-line row** extracted into `checkpointStatusLine(message:)` helper returning a plain `some View` (no `@ViewBuilder` optional branching) — the SwiftUI type-checker was already at budget in the containing body and an inline `switch`-in-HStack tipped it over. `autoResumeSheetContentView()` uses the same pattern (returns `AnyView`) to keep the body compiling.

### Save-trigger differentiation

- **`SessionSaveTrigger` enum** (`.manual, .periodic`) replaces the earlier free-form `trigger: String` passed into `saveSessionInternal`. Maps to both the on-disk filename tag (`manual` / `periodic`) and a UI-side suffix (`""` / `" (periodic)"`). The promotion-autosave path stays inline in the arena coordinator (it re-uses weights already snapshotted under the arena's pause) and uses its own `"(post-promotion)"` wording.
- **Unified log line format**: every session save now emits `[CHECKPOINT] Saved session (<trigger>): <filename> build=N git=H replay=X/Y` on success. Three trigger tags are live: `manual`, `post-promotion`, `periodic`. Failures emit `[CHECKPOINT] Saved session (<trigger>) failed: <reason>`.
- **Promotion autosave routed through the status bar**: was previously silent except for the log line. Now posts `Saving session (post-promotion)…` → `Saved <filename> (post-promotion)`. Still detached from the arena task so a mid-save session cancel cannot deadlock against worker exits.

### `PeriodicSaveController`

New pure-logic scheduler (`PeriodicSaveController.swift`). Main-actor-isolated `final class`; holds no `Task` / `Timer` and makes no date decisions internally — the caller polls `decide(now:)` at whatever cadence is convenient, and every state transition is driven by an explicit method call. Built this way so the full behavior is unit-testable against an injected wall-clock.

Behavior:
- `arm(now:)` when Play-and-Train starts; sets `nextFireAt = now + interval`. `disarm()` on Stop clears the deadline and any pending fire.
- `noteSuccessfulSave(at:)` on every successful session save (manual, post-promotion, periodic) slides `nextFireAt` forward by one interval and clears `pendingFire`. Manual saves reset the clock — a user save within the last hour pushes the next periodic save out by a full 4 hours.
- `noteArenaBegan()` / `noteArenaEnded()` bracket each arena tournament. A deadline crossing with `arenaRunning == true` becomes a `pendingFire` flag rather than a `.fire` decision; `decide(now:)` after `noteArenaEnded()` then either dispatches the held fire (arena ran to completion with no promotion) or swallows it (a post-promotion successful save already covered the window).
- Failed saves don't call `noteSuccessfulSave`; the deadline stays in the past and the next `decide(now:)` re-fires until the save eventually succeeds, so a flaky save doesn't silently skip an interval.

Wired in `ContentView`:
- `periodicSaveController: PeriodicSaveController?` @State, constructed with `periodicSaveIntervalSec = 4 * 60 * 60` on `startRealTraining`, torn down on `stopRealTraining`.
- `periodicSaveTick()` runs from the existing 60 Hz heartbeat, throttled to ~1 Hz via `periodicSaveLastPollAt`. On `.fire` calls `handleSaveSessionPeriodic()` which shares the gate-dance with `handleSaveSessionManual` via `saveSessionInternal(trigger: .periodic)`.
- `periodicSaveInFlight: Bool` @State prevents a second fire while the write task is running, since the 1 Hz tick would otherwise issue multiple `.fire` decisions during the few hundred ms the actual save takes.

### `LastSessionPointer` + launch auto-resume

New `LastSessionPointer.swift`. Codable struct `(sessionID, directoryPath, savedAtUnix, trigger)` persisted in `UserDefaults` under `DrewsChessMachine.LastSessionPointer.v1`. Written on every successful session save (via `recordLastSessionPointer(directoryURL:sessionID:trigger:)`). Only one pointer is tracked — latest save wins.

Launch-time sheet:
- `maybePresentAutoResumeSheet()` fires from the view's first `.onAppear`. No-op on first launch (no pointer) or when the pointer names a deleted folder.
- SwiftUI `.sheet` with a 30-second live countdown in the Resume button label (`Resume Training (30)` → `Resume Training (1)`). Clicking Resume — or the countdown expiring — chains through `loadSessionFrom(url:, startAfterLoad: true)`, which builds the network if needed, loads weights, and immediately calls `startRealTraining()`.
- Clicking Not Now dismisses the sheet and cancels the countdown task; the `Resume Training from Autosave` File-menu item stays available for the rest of the launch via the `canResumeFromAutosave` guard.
- Load errors surface via `setCheckpointStatus(.error)` and the session log. **No files are deleted on failure** — the user is expected to handle a corrupt session deliberately.
- **Stale-pointer cleanup**: if the recorded directory is missing on disk, both the launch check and the menu-action path call `LastSessionPointer.clear()` and log `[RESUME] … clearing stale pointer` so the dead pointer doesn't re-prompt on the next launch.

### File menu

- New `Resume Training from Autosave` entry between `Load Model…` and `Open Data Folder in Finder`. Disabled when `realTraining`, `autoResumeInFlight`, `autoResumeSheetShowing`, or the pointer's target folder is absent. Wired through `AppCommandHub.resumeFromAutosave` + `canResumeFromAutosave` flag.
- `autoResumeStateVersion` composite `Int` (packs `autoResumeInFlight` and `autoResumeSheetShowing`) lets a single `.onChange` handler drive the menu-sync — keeping the body's `.onChange` chain short enough for SwiftUI's type-checker.

### Tests

- `PeriodicSaveControllerTests.swift` — 16 tests. Arm/disarm, deadline reset on manual/periodic/promotion save, arena-deferred pending fire, post-promotion swallow, multiple sequential rollovers, disarmed-safety.
- `LastSessionPointerTests.swift` — 9 tests. Encode/decode round-trip, overwrite semantics, clear, corrupt-data-returns-nil-without-crash (and doesn't wipe the key), `directoryExists` true/false/regular-file cases.
- `CheckpointManagerRoundTripTests.swift` — 7 tests. File-format round-trip at the read layer (bypasses MPSGraph verification so no `~/Library/Application Support` pollution): stage synthetic state + two model files into a tmp directory via `SessionCheckpointLayout`, call `CheckpointManager.loadSession(at:)`, compare bit-exact. Missing-file errors for each of the three required files. Replay-buffer-flag-present-but-file-absent produces a `nil` URL (graceful).

### Log tags added

- `[CHECKPOINT] Saved session (<trigger>): …`
- `[CHECKPOINT] Saved session (<trigger>) failed: …`
- `[CHECKPOINT] Autosaved session (post-promotion): …` (status-bar-routed equivalent, same level of detail)
- `[CHECKPOINT] resume-pointer set → <filename> (<trigger>)`
- `[CHECKPOINT] Periodic save tick — firing (interval=<N>s)`
- `[CHECKPOINT] Periodic save skipped — another save is in flight`
- `[CHECKPOINT] Auto-resume: starting Play-and-Train on loaded session`
- `[RESUME] Presenting auto-resume sheet for <sessionID> (<trigger>, saved Ns ago)`
- `[RESUME] Last-session pointer names missing folder … — clearing stale pointer`
- `[RESUME] Menu resume target missing on disk … — clearing stale pointer`
- `[RESUME] User dismissed auto-resume sheet`
- `[RESUME] Starting auto-resume of <sessionID> from <filename>`

### ROADMAP

Added "Autosave retention pruning" as a deferred item in `Future improvements`. With 6 periodic saves/day plus one per promotion, each carrying a multi-GB replay buffer, the "never overwrite" invariant will eventually need a retention policy; deferred until users report the problem so the invariant stays in force for now.

---

## 2026-04-20 (later still) — Session durability hardening (ReplayBuffer v4, fsync pipeline)

**Files:** `ReplayBuffer.swift`, `CheckpointManager.swift`, `DrewsChessMachineApp.swift`, `ContentView.swift`, `DrewsChessMachineTests/ReplayBufferTests.swift`, `replay_buffer_file_format.md`, `dcmmodel_file_format.md` (new), `ROADMAP.md`, `TODO_NEXT.md`.

Closes `TODO_NEXT.md` #3. Session saves now guarantee bit-identical restore-or-fail-with-precise-error. Full detail in `ROADMAP.md` → Completed.

- **ReplayBuffer format v3 → v4**: SHA-256 trailer (32 bytes), strict file-size equality check, upper-bound caps on header counters, `handle.synchronize()` before close. v1/v2/v3 files reject cleanly with `unsupportedVersion`. No migration path.
- **`CheckpointManager`**: new `fullSyncPath(_:)` helper using `fcntl(F_FULLFSYNC)` (fallback: `fsync`). Applied to each staged file, the tmp directory, and the parent `Sessions/` / `Models/` directories. `saveSession` now re-loads the replay buffer into a scratch `ReplayBuffer` post-write and compares counters against the `StateSnapshot` returned by `write(to:)` (captured atomically under the write lock — avoids a race where concurrent self-play appends advance the live ring between write and verify).
- **`ReplayBuffer.write(to:)` now returns `@discardableResult StateSnapshot`** — the snapshot that was actually serialized. Existing callers (tests, etc.) compile unchanged.
- **Load-time cross-check**: `verifyReplayBufferMatchesSession(buffer:state:)` compares `totalPositionsAdded` between restored buffer and `session.json`. Surfaced in `ContentView` session-resume path.
- **Launch-time orphan sweep**: `CheckpointPaths.cleanupOrphans()` removes `Sessions/*.tmp/` and `Models/*.dcmmodel.tmp` left behind by crashed-mid-save runs. Invoked from `DrewsChessMachineApp.init`. Logs `[CLEANUP]` / `[CLEANUP-ERR]`.
- **New `CheckpointManagerError` cases**: `fsyncFailed(URL, Error)`, `replayVerificationFailed(String)`, `sessionReplayMismatch(detail: String)`.
- **New `ReplayBuffer.PersistenceError` cases**: `hashMismatch`, `sizeMismatch(expected: Int64, got: Int64)`, `upperBoundExceeded(field: String, value: Int64, max: Int64)`.

### Parameter reference

New private statics on `ReplayBuffer`:
- `fileVersion: UInt32 = 4` (was 3)
- `trailerSize: Int = 32`
- `maxReasonableCapacity: Int64 = 10_000_000`
- `maxReasonableStoredCount: Int64 = 10_000_000`
- `maxReasonableFloatsPerBoard: Int64 = 8_192`

No existing hyperparameter (LR, batch size, clip, tau, draw penalty, entropy reg, policy scale K, etc.) was changed.

### Tests

5 new XCTests in `ReplayBufferTests.swift` covering v3 rejection, SHA-tamper rejection, size-mismatch on truncation and trailing garbage, upper-bound cap rejection on `capacity = Int64.max`. Full suite: 55/55 green.

### Docs

New `dcmmodel_file_format.md` (full byte spec, FNV-1a detail) and `replay_buffer_file_format.md` (v3 historical + v4 current) created. `ROADMAP.md` Completed section has the full writeup.

---

## 2026-04-20 (later) — Advantage standardization, live hyperparameters, stats expansion, session format

**Files:** `ChessTrainer.swift`, `ChessNetwork.swift`, `BatchedSelfPlayDriver.swift`, `MPSChessPlayer.swift`, `ContentView.swift`, `SessionCheckpointFile.swift`.

Follow-up to the ML review of the 80 %-draw training plateau. The review highlighted three root causes: (1) uncentered advantages biasing the policy gradient into the trunk in one direction, (2) gradient clip sitting 160× below the natural gNorm so the effective LR was driven by clip, not by `lr`, and (3) no visibility into the logit-scale / played-move-probability / advantage-distribution signals that would diagnose policy collapse early.

### Per-batch advantage standardization

Before this change the policy gradient used raw `A = z − vBaseline`. With a value head stuck at a global bias (e.g. `E[v] ≈ 0.45` under the current draw-heavy regime), raw advantages were systematically asymmetric — wins ≈ +0.55, draws ≈ −0.75 after `drawPenalty`, losses ≈ −1.45 — pushing the shared trunk in a biased direction regardless of position content.

`weightedCE = advantage_normalized * negLogProb`, where `advantage_normalized = (A − E[A]) / √(Var[A] + 1e-6)`. `E[A]` and `Var[A]` are computed over the current batch; ε = 1e-6 floors the denominator.

Correctness: MPSGraph has no `stopGradient`, but this is a non-issue because `advantage` is a pure function of the two placeholders `z` and `vBaseline`. The gradient of the total loss w.r.t. trainable variables flows through `negLogProb` only, with `advantage_normalized` acting as a batch-constant coefficient. The standardization adjusts the forward REINFORCE weight and never touches the autograd path.

Raw-advantage diagnostics (`advantageMean/Std/Min/Max/FracPos/FracSmall/Raw`) are unchanged — they still measure the unnormalized distribution so the baseline's fit is visible in the log.

### Policy scale K lowered from 50 to 5

`policyWeight × policyLoss` was amplifying the policy-gradient by 50×, which is what drove gNorm to ~800 and pinned the clip scale at `5/800 ≈ 0.6 %`. Combined with the normalized advantages (which already have unit scale), K = 5 is enough to keep both heads comparable without fighting the clip.

### Live-editable hyperparameters (LR already existed)

The following now flow through the training graph as per-step scalar placeholders (`graph.placeholder(shape: [1], …)`), fed every step via `MPSNDArray.writeBytes` into a pre-allocated feed:

- `weightDecayC` (default 1e-4)
- `gradClipMaxNorm` (default 5.0)
- `policyScaleK` (default 5.0)

UI: editable text fields on the Entropy Reg row (`clip` / `decay` / `K`). Persisted via `@AppStorage`. Trainer init takes the current values; edits take effect at the next SGD step without graph rebuild.

Sampling schedule (self-play + arena `startTau` / `floorTau` / `decayPerPly`) is also now live-editable via a new `SamplingScheduleBox` threaded through `BatchedSelfPlayDriver`. Driver reads the schedule at each game boundary and assigns `player.schedule` on the (reused) `MPSChessPlayer`. `MPSChessPlayer.schedule` changed from `let` to `var`; writes are guaranteed to happen between games by the slot loop structure, so no data race with mid-game `sampleMove` reads. Arena snapshots the schedule at tournament start for stability.

### New training-health diagnostics

All read via graph `targetTensors` (GPU-computed, zero extra round-trips beyond the readback) and surfaced on both the `[STATS]` log line and the in-app Training panel:

- **`policyHeadWeightNorm`** — L2 norm of the policy head's final 1×1 conv weights. Direct measure of the tensor whose growth drives logit-scale runaway. Requires exposing `ChessNetwork.policyHeadFinalWeights` (wrapped with `graph.read()` before the reshape to avoid an MPSGraph lowering edge case with variable-fed reshapes).
- **`policyLogitAbsMax`** — batch mean of `max_i |logits[i]|`. Pre-saturation early warning; grows before entropy collapses.
- **`playedMoveProb`** — batch mean of `softmax[movePlayed]`. Action-index sanity check: under a working loop it rises from `~1/policySize` toward 1.0 over training; a flat plateau despite pLoss moving = action-index mismatch.
- **`advantageMean` / `advantageStd` / `advantageMin` / `advantageMax` / `advantageFracPositive` / `advantageFracSmall`** — scalar reductions over the raw advantage tensor, plus p05/p50/p95 percentiles over a rolling ring of raw batch-concatenated advantages maintained in `TrainingLiveStatsBox`.
- **`legalMass` / `top1Legal`** — batch mean of softmax mass on legal moves, and fraction of positions where the full-policy argmax is a legal move. Computed via a separate forward-only probe (`ChessTrainer.legalMassSnapshot`) on `sampleSize` replay-buffer positions, refreshed every ~25 steps during the bootstrap STATS window and every 60 s thereafter.

The `[STATS]` emitter was restructured into a bootstrap phase (one line per new step until step ≥ `bootstrapStatsStepCount`) + steady-state phase (one line every 60 s).

### Session checkpoint format

Added `policyScaleK: Float?` to `SessionCheckpointState`. Optional for back-compat with session files written before the field became editable.

### Cleanup

Removed dead `policySoftmaxTensor` field (stored but never referenced as a target tensor or by the separate `legalMassSnapshot` path, which runs its own inference-graph pass).

### What this does NOT fix

The `Unsupported MPS operation mps.placeholder` runtime assertion observed during training is **not yet resolved**. The scalar placeholders for `weightDecay`/`clip`/`K` use the exact same construction pattern as the already-working `lr` and `entropyCoeff` placeholders; the `graph.read(...)` addition for the policy-weight-norm path is defensive but speculative. Root cause still under investigation.

---

## 2026-04-20 (later) — Fresh-baseline forward pass + tau=2.0 bump

**Files:** `ChessTrainer.swift`, `MPSChessPlayer.swift`, `ContentView.swift`.
New tests: `MPSGraphGradientSemanticsTests.swift`.

Two correctness/exploration fixes after deeper analysis of why the
trainer wasn't winning arenas. Both are runtime hyperparameter / data-
flow changes; no architecture or schema impact.

### Fresh-baseline forward pass (resolves ML Review #4)

The `vBaseline` values stored in the replay buffer at play time come
from the champion's value head — and since no promotion has happened,
the champion is still the random-init network. So every advantage
`(z - vBaseline)` was being computed against essentially-noise
baselines that varied by random seed. With our particular run's seed
landing vBaseline at ~-0.48, draws (z=-0.1) got advantage = +0.38 —
small POSITIVE, meaning the policy gradient was REINFORCING shuffle
moves. Combined with 84% drawn games in self-play, the trainer was
~2.7× more strongly pushed toward shuffles than toward winning moves,
locking in a "draw plateau" failure mode.

Fix: trainer now does a forward-only pass on its CURRENT network for
every training batch, before the actual training step runs. The fresh
v(s) values overwrite the staging `vBaselines` before they feed the
training graph. The `vBaseline` placeholder boundary already provides
stop-gradient semantics; only the source of values changed.

Required because empirical tests (`MPSGraphGradientSemanticsTests`)
confirmed:
- MPSGraph has NO `stop_gradient` op — only one autodiff method,
  `gradients(of:with:name:)`.
- The `with` parameter selects which gradients to RETURN; it does not
  prune backward-pass paths (verified with two distilled scenarios).

So the fresh-baseline-via-placeholder-feed pattern is the only
correct way to get the trainer's current v(s) into the policy
advantage. Cost: ~33% extra forward FLOPs per training step. Worth
it — eliminates seed-dependent training trajectories and removes the
shuffle-reinforcement bias.

`TrainStepTiming` gained `vBaselineDelta: Float?` (mean abs delta
between fresh and stale baseline values — divergence diagnostic) and
`freshBaselineMs: Double?`. `totalMs` now includes the fresh-baseline
phase so the replay-ratio controller throttles correctly.
`TrainingLiveStatsBox` gained a rolling `vBaselineDelta` window.
`[STATS]` line gained `vBaseDelta=0.XXXX`.

### Sampling tau bumped to 2.0 (both schedules)

Both `SamplingSchedule.selfPlay.startTau` and `.arena.startTau`
raised from 1.0 / 0.7 → **2.0**. Decay rates and floors unchanged:
- self-play: 2.0 → 0.4, decay 0.03/ply, floor at ply 54
- arena: 2.0 → 0.2, decay 0.04/ply, floor at ply 45

Tau=2.0 halves the legal-move logits before softmax, flattening the
early-game distribution. With the bootstrap-phase policy concentrated
on a small set of cells (entropy ~6.5 vs uniform 8.49), this pulls
mass back toward broader move selection. Goals: more decisive games
in self-play (currently ~16%), shorter average game length (currently
~342 plies), more candidate-vs-champion divergence in arenas.

### Misc UI cleanup

Removed duplicate `Draw pen:` row from the Training column display —
already shown in the editable hyperparameter section above.

---

## 2026-04-20 — Post-v2 polish: UI, diagnostics, segments, parameter logging, tests

**Files:** `ContentView.swift`, `ChessRunner.swift`, `ChessBoardView.swift`,
`ChessMove.swift`, `PolicyEncoding.swift`, `SessionCheckpointFile.swift`,
`ModelCheckpointFile.swift`, `TrainingChartGridView.swift`,
`AppCommandHub.swift`, `DrewsChessMachineApp.swift`,
`TensorCarouselView.swift`, `ReplayBuffer.swift`. New tests:
`PolicyEncodingTests.swift`, `BoardEncoderTests.swift`,
`RepetitionTrackingTests.swift`, `ReplayBufferTests.swift`. ROADMAP entry
for adaptive learn-rate schedule.

Follow-up pass after the v2 architecture refresh shipped — covers
runtime polish surfaced by the user's first training sessions, plus
the deferred test target and engine diagnostics work.

### UI / display

- **Cumulative status bar** at top of window: `Active training time`
  (HH:MM:SS), `Training steps`, `Positions trained` (compact format
  like `52.6M`), `Runs` (segment count). Computed across all completed
  Play-and-Train segments + the in-flight one. Hidden until the
  session has had any training. Includes a `Run Arena Now` button
  (right-aligned) when an arena isn't already running.
- **Training-segment tracking**: new `SessionCheckpointState.TrainingSegment`
  struct captures one Play-and-Train run's start/end times, training-
  step + position-counter snapshots, and the build/git context active
  at the time. Segments accumulate across save/load so cumulative
  wall-time excludes idle gaps. Save closes the in-flight segment AND
  reopens a fresh one if training continues — without the reopen,
  post-save training time would silently disappear from totals.
- **Title-bar contrast**: build-banner text bumped from
  `.caption + .tertiary` → `.callout + .secondary` (bigger AND
  higher-contrast); right-side ID + status text bumped from `.caption`
  → `.callout` (just bigger). Both legibility complaints from the
  user.
- **Alarm banner**: title now `Color.black` (was washing out as white
  on yellow); detail text now medium-weight + dark red `(0.55, 0, 0)`
  for legibility against the yellow background; "Silenced" label also
  black. New `Dismiss` button alongside `Silence` — Dismiss clears
  the banner AND resets the divergence streak counters so the alarm
  only re-raises on a fresh deterioration from a healthy baseline.
- **Training column** display: `vMean` and `vAbs` rows added under
  `Loss value:` (read from the trainer's rolling-window snapshot,
  same source as the `[STATS]` log line). Removed duplicate `Ent reg`,
  `Grad clip`, and `Weight dec` rows (those values are already shown
  in the editable hyperparameter section above).
- **Hourly rate** added next to per-second rates in the gen/trn rate
  display: `1m gen rate: 3500 pos/s   (12,600,000/hr)`. Comma grouping
  via `Int.formatted()`.
- **Chart label** "Non-negligible policy count" → "Above-uniform policy
  count". Underlying metric unchanged; the new label avoids the
  misleading implication that the X / 4864 ratio is a "fraction of
  useful cells" (most of the 4864 cells are physically-impossible
  moves anywhere, so they always sit below the 1/4864 baseline).

### Diagnostic & logging

- **Engine Diagnostics** menu item (Debug → Run Engine Diagnostics):
  one-shot battery of probes — PolicyEncoding round-trips, no-shared-
  index check, ChessGameEngine 3-fold detection, BoardEncoder shape,
  network forward-pass shape if a network exists. Output goes to
  the session log with `[DIAG]` prefix; designed to complete in well
  under a second for immediate pass/fail feedback.
- **Build banner** at session start now includes
  `arch_hash=0xXXXXXXXX inputPlanes=20 policySize=4864` so log
  forensics can immediately tell which architecture variant produced
  a given session.
- **Parameter-change logging**: every UI commit on Learn Rate, Entropy
  Reg, Draw Penalty, Self-Play Workers, Step Delay (manual), Replay
  Ratio Target, and Replay Ratio Auto-Adjust writes a `[PARAM] name:
  old -> new` line to the session log. No-op edits are suppressed.
- **Alarm banner activity** always logged: every raise (new or
  changed-severity) writes `[ALARM] <title>: <detail>`; clear writes
  `[ALARM] cleared: <title>`; silence and dismiss similarly.
- **Save errors** auto-log: every `setCheckpointStatus(isError: true)`
  call also writes `[CHECKPOINT-ERR] <message>` to the session log so
  the on-screen 12-second-auto-clear message is permanently
  recoverable from the log.
- **Policy entropy alarm threshold**: 7.0 → 7.2 → 5.0 (multiple steps
  as we calibrated against the v2 architecture's actual init entropy).
  The new policy head has no BN before its 1×1 conv, so init logits
  have larger σ than v1 — entropy starts ~6.5 instead of ~8.3. The
  5.0 threshold leaves ~1.5 nat margin below init for healthy
  training while still flagging genuine collapse.

### Candidate Test view

- Removed the misleading `(v+1)/2 → "X% win / Y% loss"` line. Without
  WDL output, that mapping was dishonest about what the scalar value
  meant. Now shows just the raw value scalar.
- Replaced the misleading `NonNegligible: X / 4864` metric with two
  legality-aware metrics: `Above uniform: X / N legal (threshold =
  1/N)` and `Legal mass sum: Y%`. Both compute over the legal-move
  subset for the current position.
- **Top-K display now shows raw policy cells, not legal-only.** My
  earlier refactor of `extractTopMoves` to iterate legal moves only
  lost the diagnostic for "is the network learning what's a valid
  move?" Restored: top-4 raw cells with `(illegal)` flag on cells
  that decode to illegal moves in this position. Board ghost arrows
  show the same set (illegal-but-on-board candidates draw normally;
  off-board cells skipped). Required:
  - New `PolicyEncoding.geometricDecode(channel:row:col:currentPlayer:)`
    method that returns a `ChessMove?` based on geometry only (off-
    board → nil), no legality filter.
  - `PolicyEncoding.decode(...)` refactored to call `geometricDecode`
    and add the legal-moves filter on top.
  - `MoveVisualization` gained `isLegal: Bool` field (defaults to
    true for legacy callers).
  - `ChessMove` now conforms to `Hashable` (synthesized) — used to
    build a fast `Set` for legality lookup in `extractTopMoves`.

### Tests (new XCTest target — DrewsChessMachineTests)

- **`PolicyEncodingTests`**: round-trips for starting position, after-
  1.e4, all 6 promotion files × 4 piece variants, knight-corner
  positions, castling positions. Bijection check across many
  positions (no two legal moves share an index). Off-board guard
  rejection. Out-of-range channel/row/col rejection. Castling
  encoded as queen-style E direction distance 2 (channel 15).
  Symmetric pawn pushes (white e2-e4 ↔ black e7-e5) hit the same
  channel.
- **`BoardEncoderTests`**: tensor length matches `inputPlanes × 64`.
  Starting position has correct piece counts per plane (8 pawns, 2
  knights, etc.). All four castling planes all-1 at start. EP plane
  exactly one cell after 1.e4. Halfmove plane saturates at /99 and
  doesn't overflow above 99. Repetition planes 18/19 follow always-
  fill semantics with proper saturation at count=2. Black-to-move
  perspective flip puts black king at encoder row 7.
- **`RepetitionTrackingTests`**: starting position has rep count 0.
  First move resets to 0 (novel position). Knight-shuffle
  Nf3/Nc6/Ng1/Nb8 × 2 produces correct count escalation (0, 1, 2)
  and triggers `drawByThreefoldRepetition`. Pawn move clears the
  history table.
- **`ReplayBufferTests`**: empty buffer round-trips. Single position
  round-trips (board floats, move index, outcome, vBaseline all
  exact). Synthetic v2 file (with the older 1152-float board stride)
  rejected with `unsupportedVersion(2)`. Bad magic and truncated
  header also reject cleanly.
- All 38 tests pass via `mcp__drews-xcode-mcp__run_project_tests`.

### Misc

- ROADMAP entry added for adaptive learn-rate schedule, with five
  candidate trigger families (step decay, plateau detection,
  promotion-driven, cosine annealing, replay-ratio aware) and notes
  on how each interacts with our pre-MCTS bootstrap regime.
- Stale `1152` doc references in `ReplayBuffer.swift` cleaned up
  (now describes only the current v3 format).

---

## 2026-04-19 (DESIGN+IMPL) — Architecture v2: 76-channel policy head, SE blocks, 20-plane input

**Files:** `ChessNetwork.swift`, `BoardEncoder.swift`, `PolicyEncoding.swift` (new),
`ChessGameEngine.swift`, `ChessTrainer.swift`, `MPSChessPlayer.swift`,
`BatchedMoveEvaluationSource.swift`, `ChessRunner.swift`,
`GameDiversityTracker.swift`, `TrainingChartGridView.swift`,
`ContentView.swift`, `ChessMove.swift`, `ReplayBuffer.swift`,
`ModelCheckpointFile.swift`, `TensorCarouselView.swift`, `MoveEvaluationSource.swift`,
`ChessMPSNetwork.swift`. Plan: `dcm_architecture_v2.md`.

Bundled architectural refresh — three independent improvements landed
together to amortize one forced retrain. **All existing checkpoints
become incompatible** (arch hash bumps automatically; ReplayBuffer v2
files reject as `unsupportedVersion`). User explicitly accepted the
clean break.

- **Policy head: FC bottleneck → fully convolutional 1×1 conv 128→76.**
  Old head was `1×1 conv 128→2 → BN → ReLU → flatten → FC 128→4096`,
  collapsing all spatial structure through a 128-float bottleneck.
  New head is a single 1×1 conv emitting `[B, 76, 8, 8]` reshaped to
  `[B, 4864]` logits. 76 = 56 queen-style + 8 knight + 9 underpromotion
  + 3 queen-promotion (AlphaZero-shape with dedicated queen-promotion
  channels for symmetry). Move ↔ logit-index bijection lives in
  `PolicyEncoding.swift`. Translation equivariance preserved end-to-
  end. Underpromotion gets dedicated channels (fixes the prior
  policy-collision bug where Q/R/B/N for the same (from, to) all hit
  one logit). ~50× fewer head parameters (~9.8K vs ~528K).

- **SE blocks added to every residual block.** Squeeze-and-Excitation
  module sits between BN2 and the skip-add: global avg pool → FC 128→32
  + ReLU → FC 32→128 + sigmoid → channel-wise scale. Provides per-
  position dynamic channel reweighting. Matches modern lc0 design;
  reduction ratio 4. ~67K added params.

- **Input planes 18 → 20: threefold-repetition signals.** Plane 18 is
  1.0 if current position has occurred ≥1 time before this game; plane
  19 is 1.0 if ≥2× before. Computed via the existing
  `ChessGameEngine.positionCounts` table (no new Zobrist machinery —
  the existing `PositionKey`-based tracking already exists for
  threefold-detection). Saturated at 2 (only the rule-relevant
  thresholds matter). `GameState` gains a `repetitionCount` field with
  default 0 and a `withRepetitionCount(_:)` helper; the engine layers
  the count onto each new state after `applyMove`.

Side effects rolled in:
- `ChessMove.policyIndex` deleted (forces every callsite to use
  `PolicyEncoding.policyIndex(_:currentPlayer:)` which knows about the
  encoder-frame perspective flip).
- `ReplayBuffer` format bump to v3; v1/v2 cleanly rejected.
- `ModelCheckpointFile.maxTensorElementCount` made computed (auto-
  tracks arch changes instead of needing a manual bump).
- `MPSChessPlayer.networkPolicyIndex` removed (replaced by
  `PolicyEncoding.policyIndex` everywhere).
- `ChessRunner.extractTopMoves` rewritten to iterate legal moves
  through `PolicyEncoding.decode` instead of decoding the flat policy
  vector geometrically.
- `policyEntropyAlarmThreshold` 7.0 → 7.2 (preserves the same ~1.3-nat
  margin below the new uniform-init entropy `log(4864) ≈ 8.49`).
- `TensorCarouselView` plane labels extended for the two new planes.
- `TrainingChartGridView` non-negligible-count Y-axis derived from
  `policySize` instead of hardcoded 4096.
- BatchedMoveEvaluationSource's hardcoded `policySize = 4096` /
  `boardFloats = 18*8*8` constants now derived from
  `ChessNetwork.policySize` / `BoardEncoder.tensorLength`.

Total network parameter count: ~2.92M → ~2.4M (-17.7%). Forward FLOPs
essentially unchanged (+0.15%). Replay buffer storage per slot grows
~11% (board floats: 1152 → 1280).

---

## 2026-04-18 23:30 CDT — Bootstrap hyperparameter retune: arena tau, draw penalty, LR

**Files:** `MPSChessPlayer.swift`, `ChessTrainer.swift`, `ContentView.swift`,
`sampling-parameters.md`.

Three defaults changed together as a retuning pass for the current
REINFORCE bootstrap phase:

- **Arena startTau: 1.0 → 0.7** (`SamplingSchedule.arena`). With
  `decayPerPly=0.04` and `floorTau=0.2` held constant, the floor is
  now reached at ply 13 instead of ply 20. Arena opening play now
  sits closer to each network's actual preferences; enough opening
  diversity still comes from color-alternating pairings plus the
  residual 0.7 tau to keep the 200-game tournament from collapsing
  into a handful of deterministic lines. Self-play schedule
  (`startTau=1.0`, decay 0.03, floor 0.4) is unchanged — its higher
  tau remains the right setting for replay-buffer coverage.
  `sampling-parameters.md` updated (table row + rationale bullet).

- **Draw penalty default: 0.0 → 0.1** (`drawPenaltyDefault` in
  `ContentView.swift`, matching init default in `ChessTrainer`).
  The 2026-04-18 22:46 commit introduced the knob with a no-op
  default; this commit turns it on by default so fresh sessions
  and new installs start with the REINFORCE draw-stasis break-out
  already active. Existing sessions that persisted a value via
  `@AppStorage("drawPenalty")` keep their previous setting.

- **Trainer learning rate default: 1e-4 → 5e-5**
  (`trainerLearningRateDefault` + `ChessTrainer.init` default).
  Halving the LR as a conservative default alongside the draw
  penalty — the penalty introduces a new gradient signal on
  ~80 %+ of positions (since draws dominate the replay buffer),
  and a gentler step size reduces the risk of the policy
  overshooting into a degenerate low-entropy attractor before
  the value head catches up and cancels most of the signal.

No graph rebuilds required — all three values are live-tunable
through the existing UI fields; the defaults just seed new
sessions and reset the baseline for anyone without a persisted
override.

---

## 2026-04-18 22:46 CDT — Configurable draw penalty for REINFORCE bootstrap

**Files:** `ChessTrainer.swift`, `ContentView.swift`,
`SessionCheckpointFile.swift`.

Adds a single tunable, `drawPenalty` (Float, default 0.0), that
rewrites drawn-game `z` values from `0.0` to `-drawPenalty` before
they reach the graph. Motivation: during the current bootstrap
phase, 82 %+ of self-play games end in threefold-repetition draws,
each contributing `z=0` to the REINFORCE policy loss — i.e. no
gradient. With the penalty set to a small positive value (e.g.
`0.1`), drawn positions contribute a mild negative signal so the
policy has a reason to avoid shuffling sequences. The value is
entered as a positive magnitude; the code negates it internally.

Mechanically: CPU-side transform in `ChessTrainer.trainStep`
between `replayBuffer.sample()` and `buildFeeds()`. Mutates the
private `replayBatchZs` staging buffer in place; the next sample
call fully overwrites it. The graph path is unchanged —
`advantage = z − v.detach()` just sees rewritten z values. Since
v(s) eventually learns to predict `-drawPenalty` for draw-prone
positions, the signal is self-limiting: strong while v is
uninformed, fading as v converges.

Applies uniformly to all four draw types (stalemate, 50-move,
threefold, insufficient material — all of which set `z = 0.0`
exactly in `MPSChessPlayer.onGameEnded`). Per-draw-type
distinction would require per-position draw-reason tracking in
the replay buffer; deferred.

**UI and plumbing:**
- `@AppStorage("drawPenalty")` persists across launches.
- New `Draw Penalty` `TextField` underneath `Entropy Reg` in the
  training controls, formatted `%.3f`, rejects negatives, hint
  "(draws → z = −penalty; 0 disables)". Live-tunable: the trainer
  reads the property on every batch, no graph rebuild needed.
- `ensureTrainer()` and the Play-and-Train start path propagate
  the value to the trainer.
- Session-checkpoint audit field `drawPenalty: Float?` added to
  `SessionCheckpointState`, Optional for back-compat. Resumes
  restore the value from the session file if present.
- `[STATS]` log line gained a `drawPen=X.XXX` token alongside
  `clip=... decay=... ent=...`, and the live stats panel shows
  `Draw pen: X.XXX` next to the other reg hyperparameters.

Default 0.0 means existing training is unaffected until the user
sets a value.

---

## 2026-04-18 22:13 CDT — Design doc: honest provenance of K=50 and lever analysis `(DESIGN)`

**File:** `chess-engine-design.md`

Revision note appended under the existing item 6 of the
"Stability Enhancements" section. Three changes, no code touched:

1. **K=50 provenance corrected.** The original item 6 framed
   K=50 as "working as intended," which overstated the principle
   behind the specific value. K=50 was empirically chosen during
   stability tuning after the 2026-04-15 collapse and the
   2026-04-16 stasis, and kept because it produced no
   catastrophic instability — not because 50 (vs 10, 20, 100) was
   derived from any policy-vs-value ratio argument. The doc now
   says so.

2. **Lever analysis under chronic clipping.** After extended
   training on build 156, `gNorm` sits at ~28–29 against
   `clip=5`, giving a ~0.17 clip scale on every step. The doc
   now records which levers move what in this regime:
   - K sets the policy-vs-value *ratio* (preserved post-clip)
     but not per-step magnitude.
   - `LR · clip_value` sets per-step magnitude when clipping is
     active. K does not enter this product.
   - Raising K pushes gNorm up without moving weights further.
   - Lowering K reduces gNorm; once gNorm falls below
     `clip_value` the effective step becomes `LR · raw_gNorm`,
     which is smaller than `LR · clip`.
   - LR scales effective step uniformly while staying bounded
     by `LR · clip_value` per step. Safer than raising clip.

3. **Revisit criterion rewritten.** The original
   "revisit after MCTS visit-count targets" condition was
   vacuous given MCTS is now an explicit non-goal (per
   `CLAUDE.md`). New criterion: if the system can be unfrozen
   (raise LR) without triggering the 2026-04-15 failure mode,
   re-examine whether K still needs the full 50× amplification.

No implementation in this commit — the operational step that
follows (raising `learningRate` from `1e-4` toward `3e-4`
through the live-fed UI field) is a runtime tuning change, not
a source change.

---

## 2026-04-18 21:32 CDT — Give the claude subprocess a usable PATH (`7b551d7`)

**File:** `LogAnalysisWindow.swift`

macOS apps launched via LaunchServices inherit an almost-empty
`PATH` (typically `/usr/bin:/bin`). The Node-based `claude` CLI
spawns `node`, `git`, and other helpers via `PATH` lookup, which
silently fails under that minimal env and makes `-p` return a
non-zero exit before producing any output.

The subprocess now starts from the inherited environment (so
`HOME` and shell-specific vars stay intact) and prepends the
common install dirs where `claude` and its deps live —
`~/.local/bin`, Homebrew paths, `/usr/local/bin`, and the
standard system dirs.

---

## 2026-04-18 21:24 CDT — Fix three correctness issues in the Log Analysis window (`2bf0c0d`)

**File:** `LogAnalysisWindow.swift`

All three surfaced during post-commit recheck of the 21:09 Analyze
Log feature.

1. **`NSInvalidArgumentException` on cancel-before-launch.** The
   view model published `activeProcess = claudeProc` to the main
   actor BEFORE calling `claudeProc.run()`, so a window close
   during the ~microsecond window between publish-hop and launch
   would call `terminate()` on an un-launched `Process` — which
   raises. Publish now lands after both `run()` calls succeed.
2. **Hung subprocess when claude fails to launch.** If
   `catProc.run()` succeeded but `claudeProc.run()` threw, nothing
   cleaned up cat — it would write into a pipe with no reader,
   fill the 64 KB buffer, then block forever on its next write,
   and the surrounding `Task` would never return. The
   claude-failure catch now terminates cat and waits for it before
   surfacing the error.
3. **`try?` on `AttributedString(markdown:)`** (violates the
   project-wide rule against `try?` without explicit
   justification). Now uses `do`/`catch` with a plain-text
   fallback so parser rejections render the raw string rather
   than dropping it.

Also dropped a now-unreachable outer `do`/`catch` in `runAnalysis`
that the compiler warned about after the inner cleanup paths
started handling every throw site themselves.

---

## 2026-04-18 21:09 CDT — Debug > Analyze Log: pipe session log through claude CLI (`005bf7b`)

**Files:** `LogAnalysisWindow.swift` (new), `DrewsChessMachineApp.swift`.

New menu item opens a split window: raw session log in a
monospaced top pane, `claude -p` response as markdown-rendered
text in the bottom pane. Launcher checks `~/.local/bin/claude`
exists and is executable first, then reads the current
`SessionLogger` file, then runs

```
/bin/cat <log> | ~/.local/bin/claude -p "Analyze this log. ..."
```

on a GCD background queue so the main actor and Swift's
cooperative executor stay free during the multi-second claude
invocation. Window close terminates the live subprocess so
closing mid-analysis doesn't leak a long-running claude process.

`LogAnalysisWindow.swift` contains a minimal block-level markdown
renderer (headings, bullet/numbered lists, fenced code blocks,
inline bold/italic/code/links via `AttributedString`) — rich
enough for typical `claude -p` output without pulling in a
third-party package.

---

## 2026-04-18 20:58 CDT — Debug > Open Session Log menu item (`5c85160`)

**File:** `DrewsChessMachineApp.swift`

Opens the active `SessionLogger` file in the default text editor
via `NSWorkspace`. Disabled when the logger hasn't started
(pre-launch) or `start()` failed to open a file. Faster than
navigating to `~/Library/Logs/DrewsChessMachine` when debugging a
running session.

---

## 2026-04-18 20:55 CDT — Fix chart x-axis mismatch on resumed sessions (`57467d5`)

**File:** `ContentView.swift`

On session resume the training chart tiles rendered blank because
their samples landed thousands of seconds past the visible window.
`refreshTrainingChartIfNeeded` anchored `elapsedSec` at
`currentSessionStart` — intentionally back-dated by the loaded
session's `elapsedTrainingSec` so persisted session state keeps
accumulating elapsed time across save/resume cycles. But
`refreshProgressRateIfNeeded` uses `parallelStats.sessionStart`,
which is a fresh `Date()` at Play-and-Train start, so its samples
start at `elapsedSec = 0`.

The two chart groups share one `scrollX` binding driven by the
progress-rate coordinate space. With the training-chart samples
offset ~hours forward of the progress-rate samples, every training
tile had its data parked outside the visible window.

**Fix:** use `parallelStats.sessionStart` (same anchor the
progress rate already uses) for `refreshTrainingChartIfNeeded`
and the two arena-activity elapsed-time calculations.
`currentSessionStart` stays back-dated — only
`buildCurrentSessionState` reads it now, which is exactly the
persistence path that needs the cumulative wall clock.

---

## 2026-04-18 19:56 CDT — Capture timestamps at call site, not inside `queue.async` closure (`3c05b10`)

**File:** `ContentView.swift`

Recheck of the `NSLock` → `DispatchQueue` conversion caught four
spots where `Date()` / `CFAbsoluteTimeGetCurrent()` was evaluated
inside the async closure instead of at the moment the caller
invoked the method. When the serial queue has any backlog the
timestamp skews forward, which matters most for
`ParallelWorkerStatsBox.recordCompletedGame` — that `Date()` feeds
the rolling-window rate stats the UI displays, so "when did this
game end" has to be the actual game-end instant, not when the
stats queue got around to the write.

Affected methods:
- `ParallelWorkerStatsBox.markWorkersStarted`
- `ParallelWorkerStatsBox.recordCompletedGame`
- `GameWatcher.markPlaying` / `ChessMachine` delegate methods
  (threaded through `setPlayingOnQueue(_:now:)`)
- `ArenaTriggerBox.recordArenaCompleted`

---

## 2026-04-18 19:51 CDT — Replace every NSLock with a private serial DispatchQueue (`d2e3d31`)

**Files:** `SessionLogger.swift`, `ReplayBuffer.swift`,
`ReplayRatioController.swift`, `GameDiversityTracker.swift`,
`ChessTrainer.swift`, `ContentView.swift`.

Converts all 15 lock-protected state holders in the app to serial
`DispatchQueue`-backed synchronization. Writers dispatch
asynchronously where safe (workers never wait on UI pollers and
vice versa); readers use `queue.sync` so the FIFO ordering of the
serial queue still gives callers a consistent atomic view.
`ReplayBuffer.append` / `sample` / `write` / `restore` stay
`queue.sync` because the caller owns input or output pointers
that must be fully processed before return.
`WorkerPauseGate.markWaiting` / `markRunning` / `resume` stay
`queue.sync` because the coordinator's spin-wait depends on the
ack being visible the instant the worker returns.

Classes converted: `SessionLogger` (log is now fire-and-forget,
no more disk-fsync blocking on hot training paths),
`ReplayRatioController`, `GameDiversityTracker`, `ReplayBuffer`,
`TrainingLiveStatsBox`, `CancelBox`, `GameWatcher`,
`TournamentLiveBox`, `WorkerPauseGate`, `WorkerCountBox`,
`TrainingStepDelayBox`, `ArenaTriggerBox`, `ArenaOverrideBox`,
`ArenaActiveFlag`, `ParallelWorkerStatsBox`.

Former `*_locked` helpers were renamed to `*OnQueue` to reflect
the new precondition (must already be executing on the owning
queue).

---

## 2026-04-18 18:10 CDT — Move action buttons into File / Train / Debug menu bar menus (`0958401`)

**Files:** `AppCommandHub.swift` (new), `DrewsChessMachineApp.swift`,
`ContentView.swift`, `TrainingChartGridView.swift`.

Introduces `AppCommandHub` (an `@Observable @MainActor` class
owned by `DrewsChessMachineApp`) as a bridge between the top-level
`.commands { ... }` menu DSL and `ContentView`'s state + action
functions. `ContentView` wires each action closure into the hub
on `.onAppear` and keeps a small set of mirrored state flags in
sync via `.onChange` handlers so menu items can `.disabled(...)`
correctly.

**Menu layout** (order: File Edit View Train Debug Window Help —
SwiftUI places `CommandMenu` entries before Window, so Debug lands
adjacent to Train rather than between Window and Help):

- **File** (via `CommandGroup` after `.newItem`): Save Session,
  Save Champion, Load Session…, Load Model…, Open Data Folder in
  Finder (formerly "Reveal Saves" inline).
- **Train:** Build Network, Play and Train / Continue Training,
  Stop (⎋), Run Arena, Abort Arena, Promote Trainee.
- **Debug:** Run Forward Pass (↩), Play Game, Play Continuous,
  Train Once, Train Continuous, Sweep Batch Sizes.

The two inline button rows in `ContentView` collapse to a single
status row carrying the `ProgressView` + busy label + checkpoint
status message. The row is kept as a stable parent so the
`.fileImporter` modifiers (driven by the menu Load items) still
have a view to attach to. Silence (alarm banner) and the
board-overlay chevrons stay inline as requested.

**Chart grid renames and formatting:**
- Loss total → "Loss (pLoss + vLoss)"
- Loss policy → "pLoss (policy loss)"
- Loss value → "vLoss (value loss)"
- Grad norm → "gNorm (gradient L2 norm)"
- Progress rate → "Progress rate (self play + train)"
- Diversity histogram → "Longest move prefix"
- Non-negligible policy count header adds `(P%)` after `N / 4096`
  to mirror the policy-entropy tile.
- App memory → "App memory (RAM)"; GPU RAM → "GPU memory (RAM)".
  Both memory tiles switch to a new `memoryChart` helper that
  formats the header as `used GB / total GB (pct%)` against
  `ProcessInfo.physicalMemory`. The unified-memory total is
  plumbed through from `ContentView.memoryStatsSnap.gpuTotalBytes`
  as new `appMemoryTotalGB` / `gpuMemoryTotalGB` view params.

---

## 2026-04-18 17:39 CDT — Entropy regularization: build differentiable entropy in trainer (`0d70a51`)

**Files:** `ChessTrainer.swift`, `ContentView.swift`, `ModelID.swift`,
`SessionCheckpointFile.swift`, `TrainingChartGridView.swift`,
`DrewsChessMachine.xcscheme`.

The entropy-regularization feature feeds `policyEntropy` into
`totalLoss` as `-coeff * H(p)`. The diagnostic path it reused was
built from a manual max-subtracted log-softmax, which MPSGraph
cannot autodiff: `reductionMaximum` has no registered gradient,
and `graph.gradients(of: totalLoss, ...)` hit

```
MPSGraphOperation.mm:217: 'Op gradient not implemented...'
```

on every Play-and-Train start.

**Fix:** rebuild the entropy path inside
`ChessTrainer.buildTrainingOps` from `graph.softMax(with:axis:)`
(fused, has autograd) plus `log(softmax + 1e-10)`. Mathematically
equivalent to the old diagnostic up to an ~1e-7 epsilon bias;
numerically stable because `softMax` handles the max-subtraction
internally; fully differentiable end-to-end.

Surrounding feature wiring for the entropy coefficient (field on
`ChessTrainer`, placeholder + ND-array feed, UI text field in
`ContentView`, `@AppStorage` persistence, `SessionCheckpointFile`
round-trip, `[STATS]` log line) lands in the same commit since
the fix only makes sense alongside it.

Also in this commit:
- `ModelIDMinter.mintTrainerGeneration(from:)` for forking a
  lineage root into generation-suffixed trainer IDs.
- Rolling grad-norm mini-chart in `TrainingChartGridView`.
- `TrainingLiveStatsBox.resetRollingWindows()` so post-promotion
  charts start from the new regime.
- Scheme: drop `enableGPUValidationMode` from the Run action.

---

## 2026-04-18 15:58 CDT — Move MPSGraph work off cooperative executor (`1f67d5e`)

**Files:** `BatchedMoveEvaluationSource.swift`,
`CheckpointManager.swift`, `ChessMPSNetwork.swift`,
`ChessNetwork.swift`, `ChessRunner.swift`, `ChessTrainer.swift`,
`ContentView.swift`, `MoveEvaluationSource.swift`,
`ReplayBuffer.swift`.

Swift's cooperative executor requires every task to make progress;
a long synchronous `MPSGraph.run` call parked on a concurrency
thread starves every other task sharing that thread. Every
GPU-dispatch path is now wrapped in `withCheckedContinuation` +
a dedicated `DispatchQueue` so the concurrency thread returns
immediately and the MPSGraph call runs on a queue worker, with
`continuation.resume` bouncing the async caller back onto the
cooperative executor once the graph finishes.

Touches every GPU-adjacent call site: batched and direct move
evaluation, training step, checkpoint save/load, and replay-buffer
persistence. `ReplayBuffer` loses a large chunk of its
lock-centric plumbing because the restore path no longer needs to
coordinate with a concurrent task blocking on GPU work.

---

## 2026-04-17 23:21 CDT — Diversity histogram chart

**Files:** `GameDiversityTracker.swift`, `TrainingChartGridView.swift`,
`ContentView.swift`.

Adds a 6-bucket histogram of divergence plies across the 200-game
rolling window to surface "are we producing near-identical games?"
as a direct visual in the chart grid. The existing
`avgDivergencePly` metric buries the signal in a mean (stuck near 2.0
in steady state even when some games share long opening lines because
it averages 200 frozen per-game values); the histogram exposes the
tail directly.

**Buckets** (`GameDiversityTracker.histogramBounds`):
`[0-2]`, `[3-5]`, `[6-10]`, `[11-20]`, `[21-40]`, `[41+]`. First four
are the healthy-diversity range; last two are the collapse warning
zone. Bucket colors ramp green → mint → yellow → orange → red →
dark-red for visual severity.

**How it surfaces:**
- `GameDiversityTracker.Snapshot.divergenceHistogram: [Int]` (6
  entries, sums to `gamesInWindow`). Computed inside the single
  existing O(stored) pass in `snapshot()` — one extra bucket-assign
  per game, no extra lock acquisitions.
- `TrainingChartGridView` gains a `diversityHistogram:
  [DiversityHistogramBar]` input and a new `diversityHistogramChart`
  tile placed next to "Loss value" in row 3 of the grid.
- `ContentView.currentDiversityHistogramBars: @State` mirrored from
  the tracker on the UI heartbeat. Diff-checked before pushing into
  state so stable readings don't invalidate the chart every tick.

**Interpretation at steady-state diverse self-play:**
Most games sit in `[0-2]` (they branch within the opening); a handful
in `[3-5]`. If `[11-20]` or beyond start filling in, the policy is
locking onto deeper shared lines. If `[41+]` has non-zero count, deep
middlegame/endgame play is being replayed — the user's "thousands of
near-identical games" scenario.

---

## 2026-04-17 23:00 CDT — Policy-entropy alarm + avg-game-length in [STATS]

**File:** `ContentView.swift`

- **Policy-entropy alarm.** New constant
  `policyEntropyAlarmThreshold: Double = 7.0` (nats). The periodic
  `[STATS]` ticker, immediately after emitting its line, checks
  `trainingSnap.rollingPolicyEntropy` and emits
  `[ALARM] policy entropy X.XXXX < 7.00 — policy may be collapsing
  (steps=N)` whenever the rolling mean is below threshold. Random
  init sits at `log(4096) ≈ 8.318`; the `7.0` floor corresponds to
  roughly `exp(7.0) ≈ 1100` effective equiprobable moves, which
  leaves plenty of room for healthy sharpening while catching true
  collapse. Fires on every ticker wake-up below threshold (so the
  `[ALARM]` cadence matches the ramp-up + 15-min stats interval
  rather than spamming on every training step).
- **Average game length in `[STATS]`.**
  `avgLen=<lifetime> rollingAvgLen=<10-min window>` added to every
  periodic `[STATS]` line. Data already existed in
  `ParallelWorkerStatsBox` — `selfPlayPositions / selfPlayGames` for
  lifetime and `recentMoves / recentGames` for the rolling window —
  we just weren't surfacing the derived ratio.

Neither change affects any training behavior; both are pure
observability. Already-audited items that the user asked about but
were already shipped:

- Gradual temperature decay: `8ca529b` (21:24 CDT). Linear-decay
  `SamplingSchedule` replacing the two-phase schedule.
- L2 regularization: `458c321` (22:02 CDT),
  `ChessTrainer.weightDecayC = 1e-4` (decoupled, applied to every
  trainable variable).
- Duplicate / near-duplicate game detection: `8ca529b` (21:24 CDT).
  `GameDiversityTracker` tracks full move-sequence FNV-1a hashes +
  per-game divergence ply (longest shared prefix with any stored
  game) over a rolling 200-game window. Surfaced in `[STATS]` as
  `diversity=unique=X/Y(pct%) diverge=Z.Z` and in each `[ARENA]`
  result's trailing `div` line.

---

## 2026-04-17 22:46 CDT — Advantage baseline: store v at play time, feed as placeholder

**Files:** `ReplayBuffer.swift`, `ChessTrainer.swift`, `MPSChessPlayer.swift`

Completes plan item #3 from the 17:23 CDT design entry. MPSGraph has
no `stopGradient` / `detach` op (confirmed by the 22:35 CDT
`[EXP-DETACH]` experiment — `variableFromTensor` + `read` does *not*
block autodiff), so we get detach semantics by feeding the baseline
through a placeholder. Since every feed is a leaf in the gradient
graph, the policy loss can't walk backward from `(z − vBaseline)`
into the value head.

**How it works:**
- `MPSChessPlayer` captures the scalar `v` returned by the same
  `network.evaluate(board:)` call that already runs to pick each move
  (zero extra forward passes). Stored per-ply in `gameValueScalars`
  and bulk-flushed into the replay buffer at game end alongside the
  boards, policy indices, and outcome.
- `ReplayBuffer` gains a fourth ring-storage array
  `vBaselineStorage: [capacity]` of `Float`. `append(...)` takes a
  `vBaselines:` pointer; `sample(count:)` returns them via the new
  `TrainingBatch.vBaselines` field.
- `ChessTrainer.buildTrainingOps` adds a new `vBaseline` placeholder
  of shape `[-1, 1]` and builds `advantage = z − vBaseline`; the
  policy loss is now `mean(advantage · negLogProb)`. Everything else
  (value loss, K=50 scaling, weight decay, gradient clipping) stays
  intact.
- `BatchFeeds` cache grows to include the vBaseline ND array + tensor
  data wrapper. `buildFeeds(...)` writes the new column on every
  step. `trainStep(batchSize:)` random-data path feeds all-zero
  vBaselines, which degrades the advantage formulation back to
  `z · negLogProb` — keeps the sweep's numerical results comparable
  to prior runs.

**Replay-buffer file format:** `DCMRPBUF` header bumped from v1 → v2
with the addition of a fourth column after outcomes. Reader accepts
both versions: v1 files (saved before this commit) are restored with
`vBaseline = 0` for every slot, which degrades gracefully to
`z · negLogProb` until those positions age out of the ring and are
replaced by fresh v2 self-play data. New writes always produce v2.

**Trade-offs (documented earlier in-conversation):**
- Baseline staleness — the stored `v` is from the self-play inference
  network (= champion, or a secondary mirrored from champion) at the
  time the position was played, not the trainer's current `v`. Any
  state-dependent baseline gives unbiased gradients, so this produces
  a weaker variance reduction than an "ideal" current-step baseline
  but can't make the update worse.
- Effective gradient magnitude drops because `|z − v|` < `|z|` once
  the value head starts tracking outcomes. May need to revisit K=50
  or LR if `gNorm` collapses post-baseline. Watch `gNorm` in `[STATS]`.
- Warm-up dead zone: at the start of training, `v ≈ 0`, so
  `(z − v) ≈ z` — the baseline does nothing until the value head has
  learned something. Expected.

**Observed effect:** TBD — next Play-and-Train session will populate
v2 replay buffer and the advantage formulation will take effect once
the value head starts producing meaningful predictions.

---

## 2026-04-17 22:35 CDT — Gradient-stop experiment: `variableFromTensor` does NOT detach

Added a one-shot launch-time experiment in `ExperimentStopGradient.swift`
to answer the question "does `MPSGraph.variableFromTensor(_:name:)` +
`read(_:name:)` act as a gradient stop?" Test graph:
`w = variable(3.0)`, `x = 2*w`, `L_direct = x*x`,
`xVar = variableFromTensor(x)`, `xRead = read(xVar)`,
`L_via_var = xRead*xRead`.

Expected if detach works: `grad_via_var[w] = 0`.
Observed: `grad_via_var[w] = 24.0` — identical to `grad_direct[w]`.
Forward values agree (36.0 on both paths), so the computation ran
correctly; MPSGraph autodiff simply walks transparently through the
variable resource. Full log lines:

```
[EXP-DETACH] L_direct   = 36.0 (expected 36.0)
[EXP-DETACH] L_via_var  = 36.0 (expected 36.0 — forward should match)
[EXP-DETACH] grad_direct[w]  = 24.0 (expected 24.0)
[EXP-DETACH] grad_via_var[w] = 24.0 (0 ⇒ DETACH works; 24 ⇒ does NOT detach)
```

**Decision:** Advantage baseline (plan item #3) will be implemented
via the **store-v-at-play-time** replay-buffer schema change rather
than a two-run training step or a `variableFromTensor` detach. The
self-play inference already computes `v(position)` to pick moves; we
capture it into a new per-position field in `ReplayBuffer`, feed it as
`vBaseline` alongside `z` at train time, and use
`(z − vBaseline) * −log p(a*)` as the policy loss. Zero runtime cost,
mild baseline staleness, `DCMRPBUF` file format bumps v1 → v2.

Experiment file removed after the verdict was recorded. Next entry
will be the advantage-baseline implementation itself.

---

## 2026-04-17 22:02 CDT — Gradient clipping, weight decay, batch 4096 + lr 1e-3

**File:** `DrewsChessMachine/DrewsChessMachine/ChessTrainer.swift`,
`DrewsChessMachine/DrewsChessMachine/ContentView.swift`

Implements items #1, #2, #4, and #5 from the 17:23 CDT plan. Item #3
(advantage baseline) is **deferred at this commit** — MPSGraph as of
macOS 15 exposes no `stopGradient` / `detach` op in its public
headers, so implementing `(z − v.detached()) * −log p(a*)` cleanly
would require either a second autodiff pass to compute and subtract
the unwanted gradient contribution, or a two-run training step that
feeds v back as a placeholder (≈2× forward cost). Noted inline at
the policy-loss build site; will revisit once we pick an approach.

> **Status update — resolved 2026-04-17 22:46 CDT (`d745cfe`).** The
> deferral was lifted within the same evening. The 22:35 CDT
> `[EXP-DETACH]` experiment (`181f600`) confirmed `variableFromTensor`
> + `read` does *not* block autodiff, so the chosen approach is to
> capture `v(position)` during self-play inference (zero extra
> forward passes), persist it in the replay buffer, and feed it as
> an external `vBaseline` placeholder at train time — every
> placeholder is a leaf, which gives detach semantics for free. See
> the 22:46 CDT entry above for the full implementation.

**Implemented:**
- **Gradient clipping** (`ChessTrainer.gradClipMaxNorm = 5.0`). After
  autodiff, the global L2 norm of the flattened gradient vector across
  every trainable variable is computed inside the graph. Every
  per-variable gradient is then multiplied by
  `clipScale = maxNorm / max(globalNorm, maxNorm)`. Norms at or below
  5.0 are no-ops; spikes are capped to L2 = 5.0 exactly. The pre-clip
  global norm is added to `TrainStepTiming` and the
  `TrainingLiveStatsBox` rolling window as `gradGlobalNorm`, surfaced
  in `[STATS]` lines as `gNorm=…` so we can see whether clip events
  are occurring.
- **Weight decay** (`ChessTrainer.weightDecayC = 1e-4`). Decoupled
  (AdamW-style) L2 applied to every trainable variable including
  biases and BN params. The SGD update is
  `v_new = v − lr · (clipped_grad + c · v)`.
- **Batch size 1024 → 4096 + learning rate default 0.1 → 1e-3.**
  The replay-buffer sampler's pre-training guard already requires at
  least 200 k positions (20 % of 1 M capacity), which is ≫ 4096, so
  the ratio of fill-before-train stays the same. `@AppStorage`
  persists any user-overridden LR across launches — only the default
  moves.

**Log surface additions:**
- `[STATS]` periodic lines gain `gNorm=<rolling mean>` and
  `reg=(clip=5.0 decay=1e-4)`.
- `[STATS] arena-start` lines gain `gNorm=<rolling mean>`.

**Observed effect:** TBD — next Play-and-Train session will log the
rolling gNorm values plus the loss trajectory. If gNorm never
approaches 5.0, clipping is dormant (safe). If it occasionally hits
the ceiling during early training, the circuit breaker is doing its
job. Steady >5.0 would mean lr is too high for the current loss
landscape.

---

## 2026-04-17 21:47 CDT — Per-build counter, replay buffer persistence, richer log output (`165f1cf`)

**Files:** `DrewsChessMachine.xcodeproj/project.pbxproj`,
`generate-build-info.sh`, `BuildInfo.swift`,
`DrewsChessMachineApp.swift`, `ReplayBuffer.swift`,
`SessionCheckpointFile.swift`, `CheckpointManager.swift`,
`ContentView.swift`, `build_counter.txt` (new).

**Build counter:**
- New `PBXShellScriptBuildPhase` "Generate BuildInfo.swift" inserted
  before Sources in the target's build phases, `alwaysOutOfDate = 1`
  so it runs on every build (including incremental). Calls
  `generate-build-info.sh` via `${PROJECT_DIR}`.
- `generate-build-info.sh` increments `build_counter.txt` (seeded
  from `git rev-list --count HEAD + 1` on first run), emits
  `BuildInfo.swift` with `buildNumber`, `buildDate`, `buildTimestamp`,
  `gitHash`, `gitBranch`, `gitDirty`, and a `summary` string
  (e.g. `build 76 (d745cfe*) 2026-04-17` — `*` indicates dirty tree).
- `ENABLE_USER_SCRIPT_SANDBOXING = NO` on both Debug and Release so
  the script can read `.git/` from `${PROJECT_DIR}/..`.
- Title bar uses `BuildInfo.summary`.

**Replay buffer persistence:**
- New `write(to:)` / `restore(from:)` methods on `ReplayBuffer` with
  binary format `DCMRPBUF` v1. Header: 8-byte magic, `UInt32` version,
  pad, then `Int64` fields for `floatsPerBoard`, `capacity`,
  `storedCount`, `writeIndex`, `totalPositionsAdded`. Payload is
  oldest-first (size scales with `storedCount`, not `capacity`) and
  handles capacity changes across save/restore by keeping the newest
  `min(stored, capacity)` entries. Chunked I/O at 32 MB bounds peak
  memory on 1 M-position rings. *(v2 schema added later at 22:46 CDT;
  see that entry.)*
- New `stateSnapshot()` returns storedCount/capacity/writeIndex/
  totalPositionsAdded under the lock for consistent saving.
- New `bytesPerPosition` constant so the UI can compute buffer RAM.

**Session checkpoint additions:**
- `SessionCheckpointLayout.replayBufferFilename = "replay_buffer.bin"`
  in the `.dcmsession` directory.
- `SessionCheckpointState` gains optional fields for build metadata
  (`buildNumber`, `buildGitHash`, `buildGitBranch`, `buildDate`,
  `buildTimestamp`, `buildGitDirty`) plus replay-buffer summary
  (`hasReplayBuffer`, `replayBufferStoredCount`,
  `replayBufferCapacity`, `replayBufferTotalPositionsAdded`). All
  Optional for back-compat with pre-v1 session.json files.
- `LoadedSession` gains `replayBufferURL: URL?`, populated when the
  state flags `hasReplayBuffer == true` AND the file exists.
- `CheckpointManager.saveSession(...)` accepts an optional
  `ReplayBuffer`; writes it into the staging dir before atomic
  rename if the state says to. `loadSession(...)` populates
  `replayBufferURL` when appropriate.
- `ContentView.buildCurrentSessionState` populates build metadata +
  replay-buffer metadata. Manual save and post-promote autosave both
  pass the live `replayBuffer` through.
- `startRealTraining` resume path restores the buffer on a detached
  task *before* any worker starts, then logs
  `[CHECKPOINT] Restored replay buffer: stored=N/cap totalAdded=M
  writeIndex=K`.

**Log surface additions:**
- `[APP] launched build=… git=…[*] branch=… date=… timestamp=…`
- `[APP] session log: <path>` now also emitted to the log itself.
- Periodic `[STATS]` gains
  `ratio=(target/cur/prod/cons/auto/delay)`,
  `outcomes=(wMate/bMate/stale/50mv/3fold/insuf)`,
  `batch=`, `lr=`, `promote>=`, `arenaGames=`, `workers=`,
  `build=`, `trainer=`, `champion=`.
- `[ARENA]` params line gains `workers` and `build`.
- `[CHECKPOINT] Saved session` / `Autosaved session` include
  `build=… git=… replay=N/cap`.
- `[CHECKPOINT] Loaded session` includes saved-session `savedBuild=`
  and `replay=N/cap` (or `replay=none`).

Verified working on second build: `build_counter.txt` increments,
title bar updates, new log columns present.

---

## 2026-04-17 17:23 CDT — Planned stability + learning-speed upgrade (DESIGN, not yet implemented)

Reasoning captured in `chess-engine-design.md` → "Stability Enhancements and Learning-Rate Upgrades". Summary grid:

| # | Change | Value | Helps with | Phase |
|---|--------|-------|------------|-------|
| 1 | Gradient clipping (global L2 norm) | `max_norm = 5.0` | Caps per-step parameter change. Prevents 2026-04-15-style single-step blowup. Silent on healthy batches. | Safety |
| 2 | Weight decay (L2 on all params) | `c = 1e-4` | Persistent pressure against slow weight growth. Generalization. Prevents the conditions that prime runaway logits. AlphaZero / ResNet standard. | Safety |
| 3 | Advantage baseline (`z − v.detached()`) | replace raw z in policy loss | 5–20× reduction in policy-gradient variance. Moves in obvious wins/losses get near-zero gradient; surprise outcomes get strong gradient. Biggest single learning-speed lever. | Speed |
| 4 | Batch size | `1024 → 4096` | 2× additional gradient-variance reduction at zero throughput cost (self-play is the bottleneck). Supports higher lr. Peak RAM 8.7 GB → 17.4 GB, within 37 GB budget. | Speed |
| 5 | Learning rate | `5e-4 → 1e-3` | Square-root scaling with 4× batch growth; conservative vs Lc0's linear rule which would say 2e-3. | Speed |
| 6 | K (policy-loss coefficient) | keep `50` | Already proven to produce signal post-fix `1ec8a13`; clipping removes need for K-warmup. | — |
| — | Logit L2 regularization | **skipped** | Redundant with weight decay; weight decay has more side benefits. | — |
| — | Advantage clamp | **skipped** | `v ∈ [−1, +1]` via tanh, so advantage is already bounded in [−2, +2]. Clamping would suppress most informative surprise cases. | — |
| — | Buffer pre-fill | **keep 20%** | Only affects time-to-first-step, not steady state. | — |
| — | K warmup | **skipped** | Gradient clipping handles the same "initial gradient too big" problem. | — |

**Implementation order:** #1 → #2 → #3 → (#4 + #5 together). Each its own commit and CHANGELOG entry with observed effect.

---

## 2026-04-17 21:24 CDT — Linear-decay sampling schedule + game diversity tracker (`8ca529b`)

| Area | Before | After |
|---|---|---|
| `SamplingSchedule` shape | two-phase (`openingPlies`, `openingTau`, `mainTau`) | linear decay (`startTau`, `decayPerPly`, `floorTau`) |
| Self-play tau | `1.0` first 25 plies/player → `0.25` | `1.0 → 0.4`, linear at `0.03/ply` |
| Arena tau | `1.0` first 15 plies/player → `0.10` | `1.0 → 0.2`, linear at `0.04/ply` |
| `SessionCheckpointFile.TauConfigCodable` | two-phase fields | new schedule shape |
| `GameDiversityTracker` | — | rolling-window tracker of move-sequence hashes + divergence plies; shared across self-play workers, one per tournament |
| `CHANGELOG.md`, `chess-engine-design.md`, `sampling-parameters.md` | — | updated to describe new schedule + diversity design; CHANGELOG seeded |

The abrupt cliff between exploratory and sharp tau in the two-phase schedule made it hard to disentangle exploration-vs-exploitation effects from the step-function itself; a linear ramp gives a continuous exploration→sharpening trajectory, and the tracker lets us actually *measure* game diversity instead of inferring it from draw rate.

---

## 2026-04-17 14:13 CDT — Lowercase second word in chart labels (`0f812d2`)

Sentence-case instead of title-case in the chart grid headers.

---

## 2026-04-17 14:06 CDT — Reorganize chart grid layout, fix memory units, fix non-neg chart (`9114ec4`)

| Area | Change |
|---|---|
| Grid column order | Col 1 Loss Total / Policy / Value · Col 2 Policy Entropy / Non-Negligible Policy Count · Col 3 Progress Rate / Replay Ratio · Col 4 CPU % / GPU % · Col 5 App Memory (GB) / GPU RAM (GB) |
| Memory display | was "K MB" → **GB** |
| Non-Negligible Policy Count | fixed Y-axis `0…4096` via `.chartYScale(domain: 0...4096)` so the scale is always meaningful |

---

## 2026-04-17 13:43 CDT — Entropy shows 3 digits + percentage, GPU% from training step time (`8e2a5d7`)

| Chart | Before | After |
|---|---|---|
| Policy Entropy header | `8.30` | `8.301 (99.8%)` — 3 decimals plus `%` of max entropy `log(4096)` |
| GPU % | `task_gpu_utilisation` (returns 0 on Apple Silicon) | Δ cumulative training GPU ms per 1-second sample — fraction of wall time GPU was running training |
| Loss Policy / Loss Value labels | "CE weighted" / "MSE" | removed (CE-weighted value wasn't actually the displayed number; MSE was jargon) |
| Chart grid | — | now 5×2 = 10 charts: Progress Rate · Entropy · Loss Total/Policy/Value · Replay Ratio · Non-Neg Count · CPU% · GPU% · App Memory · GPU RAM |

---

## 2026-04-17 13:34 CDT — Chart labels: descriptive units, GPU RAM replaces GPU %, aligned non-neg threshold (`8900a3c`)

| Chart | Label / Unit |
|---|---|
| Progress Rate | "moves/hour" |
| Policy Entropy | "0=focused 8.3=uniform" |
| Loss Total / Policy / Value | "policy+value" / "CE weighted" / "MSE" |
| Replay Ratio | "train/move" |
| Non-Neg Count | whole number, "/ 4096" |
| GPU chart | **replaces broken GPU %** with GPU RAM (`MTLDevice.currentAllocatedSize`) — `task_gpu_utilisation` returns 0 on Apple Silicon |
| CPU chart | "%" |
| App / GPU Memory | "MB" |
| Forward-pass Non-Negligible count | threshold aligned to training diagnostic: `1/4096` (was `>1e-10`, misleadingly showing 4096/4096) |

---

## 2026-04-17 13:28 CDT — Auto-incrementing build number from git commit count (`48b6ab2`)

`generate-build-info.sh` writes `BuildInfo.swift` with `git rev-list --count HEAD`, current date, and short git hash. `ContentView` title bar reads from `BuildInfo` instead of `Bundle`. Optionally wired as an Xcode Run Script phase before Compile Sources.

---

## 2026-04-17 13:20 CDT — Fix CPU % to match Activity Monitor (`809c39c`)

| | Before | After |
|---|---|---|
| CPU sampling API | `proc_pid_rusage` `ri_user_time` | `task_info` `TASK_THREAD_TIMES_INFO` (user + system across all threads via `time_value_t`) |
| Observed | ~14% vs Activity Monitor ~560% on macOS 26 | matches Activity Monitor |

---

## 2026-04-17 13:16 CDT — Chart grid: visual separation, latest values, CPU/GPU/memory charts (`0003164`)

| Area | Change |
|---|---|
| Chart styling | card-style backgrounds, 1 px separator grid via background-color gap |
| Chart headers | now show latest value with units (e.g. "Policy Entropy 8.30 nats", "CPU 12.3%") |
| New charts | CPU %, GPU %, App Memory (MB) |
| Layout | 5 cols × 2 rows, chart height 75 pt |
| Data sources | existing `@State cpuPercent`, `gpuPercent`, `memoryStatsSnap` (heartbeat-polled) |

---

## 2026-04-17 13:09 CDT — Fix policy-loss scaling: drop `(w+1)` normalizer, set K=50 (`1ec8a13`)

**File:** `DrewsChessMachine/DrewsChessMachine/ChessTrainer.swift`

| | Before | After |
|---|---|---|
| Total loss | `(1000·pLoss + vLoss) / 1001` | `50·pLoss + vLoss` |
| Effective policy coef | ≈ 1 (division cancelled the 1000× boost) | **50** |
| Effective value coef | ≈ 1/1001 | **1** |
| Recommended LR pairing | — | drop `lr` from `1e-2` to `5e-4` so the shared trunk doesn't diverge under the stronger combined gradient |

The prior `(1000·pLoss + vLoss)/1001` divided both terms, so the effective coefficients were policy ≈ 0.999 and value ≈ 0.001 — the *opposite* of the intended boost. The policy head saw no amplification (entropy stuck near max `log(4096)` for 10k+ steps in multi-hour runs); the value head still learned because `(z−v)²` gradients are naturally large even at 1/1000 weight.

**Observed effect (1 h post-change, lr=5e-4, batch=1024):**
- `vLoss` dropping much faster than prior runs: 0.83 → 0.11 in 1 h (prior run's floor was ~0.29 after 19 h).
- `pEnt` shows first measurable directional movement: 8.3046 → 8.3034 → 8.3024 → 8.2986 → 8.2973 over 45 min.
- Arena #1 score 0.507, arena #2 score 0.495 — candidate now tracking near parity; monitoring for regression.

---

## 2026-04-17 13:08 CDT — Fix empty charts: call training chart sampler from progress rate 1 Hz tick (`9e7c3c3`)

The 1 Hz tick was only feeding the progress-rate chart. All other grid charts looked empty until the sampler was also invoked from that tick.

---

## 2026-04-17 13:05 CDT — Remove network status text block from main screen (`6c6dd96`)

Architecture/parameters info now only lives in the (i) popover.

---

## 2026-04-17 13:01 CDT — UI redesign: chart grid, compact title, deduplicated displays (`3d9fe76`)

| Area | Change |
|---|---|
| Title bar | replaces always-visible description with compact title + (i) info popover (architecture / parameters on demand) |
| Chart grid | 7-chart grid below main content during Play and Train: progress rate, entropy, loss total/policy/value, replay ratio, non-negligible count |
| Scroll | charts share synchronized horizontal scroll via existing `progressRateScrollBinding` |
| Dedup | removed duplicate learn-rate and ratio displays from training stats text; removed probes display |
| Window | min raised to 1400×780 for chart grid; padding reduced to 16 pt |
| **New diagnostic — Non-Negligible Policy Count** | GPU-side count of softmax entries above `1/4096` (uniform prob), averaged across batch; added to `TrainStepTiming`, `TrainingLiveStatsBox` rolling window; diagnostic only, no gradient impact; starts ~2048 with random init, drops as policy concentrates |
| New file | `TrainingChartGridView.swift` — `TrainingChartSample` struct sampled at 1 Hz from heartbeat, reusable mini-chart components, 4-column `LazyVGrid` |

---

## 2026-04-16 17:34 CDT — Document session restore coverage table in ROADMAP (`d2e6b43`)

Added the 14-field save/restore coverage matrix to ROADMAP so future audits can verify nothing is silently discarded again.

---

## 2026-04-16 17:08 CDT — Full session restore: counters, arena history, worker count, delays (`361c452`)

Audit found **10 of 14 session state fields were saved but silently discarded on resume**. Now all are restored.

| Layer | Fields added / wired |
|---|---|
| `SessionCheckpointState` (save, all Optional for back-compat) | Game result breakdown: `whiteCheckmates`, `blackCheckmates`, `stalemates`, `fiftyMoveDraws`, `threefoldRepetitionDraws`, `insufficientMaterialDraws`, `totalGameWallMs`. Step delay: `stepDelayMs`, `lastAutoComputedDelayMs` |
| Restore in `startRealTraining` | `ParallelWorkerStatsBox` seeded init (all counters + training steps). `TrainingLiveStatsBox.seed()` sets step counter so heartbeat doesn't overwrite. `tournamentHistory` rebuilt from `arenaHistory`. `selfPlayWorkerCount` restored. `trainingStepDelayMs` + `lastAutoComputedDelayMs` restored |
| UI affordance | Button label flips to "**Continue Training**" when a session is loaded |
| Verified (from recheck) | Loss normalization `(1000·pLoss + vLoss) / 1001` is consistent on save and restore; logged `policyLoss` is pre-normalization |

---

## 2026-04-16 16:57 CDT — Fix crash: snap off-ladder delay values to nearest rung (`f011203`)

The auto-adjuster produces arbitrary ms values (e.g. 258 ms) outside the step ladder `[0,5,10,15,20,25,50,…,2000]`. Toggling auto off and clicking the Stepper tried `firstIndex(of:)` and hit `preconditionFailure`. Fixed in two places: the auto-toggle-off path snaps to the nearest rung, and the Stepper binding itself gracefully snaps off-ladder values.

---

## 2026-04-16 16:52 CDT — Rewrite auto-delay: overhead from measured consumption, damped convergence (`6b8f043`)

Previous approaches all failed for the same reason: they couldn't accurately estimate per-step overhead (GPU + buffer locks + task scheduling + gate checks ≈ 560 ms total vs 277 ms GPU-only).

| Step | Formula / action |
|---|---|
| 1. Measure overhead | `overhead = batchSize / consumptionRate − currentDelay` — captures **all** overhead automatically via the 1-minute consumption window |
| 2. Floor overhead | floor at EMA of GPU step time so it can't collapse to 0 when delay exceeds stale cycle during a transition |
| 3. Target delay | `targetDelay = desiredCycle − overhead` |
| 4. Damping | 10 % per-step toward target; at ~3 steps/s converges in ~15 s without oscillating against the 60 s measurement window |

Simulated with live numbers (production = 1826/s, consumption = 1251/s, delay = 258 ms, emaGpu = 277 ms): converges delay to 0 ms in ~15 s, ratio reaches 1.0 after the 60 s window refreshes. Reverse direction (production drops) shows mild overshoot floored by EMA, corrects after one window. No oscillation in either case.

---

## 2026-04-16 12:16 CDT — Revert per-position CE clipping to isolate normalization change (`8e9abb3`)

Pulled the per-position clip from `cc9400b` so the effect of the `/1001` normalization (`6c67953`) could be measured in isolation.

---

## 2026-04-16 12:15 CDT — Normalize total loss so policy weight doesn't inflate effective LR (`6c67953`)

| | Before | After |
|---|---|---|
| Total loss | `valueLoss + 1000·policyLoss` | `(valueLoss + 1000·policyLoss) / 1001` |

Intent: preserve the 1000 : 1 gradient ratio between heads while keeping total gradient magnitude the same as the original unweighted sum. Without normalization, the ×1000 also multiplied the effective learning rate for the shared trunk by ~1000×, so `lr=1e-4` behaved like `lr=0.1` — cause of the `lr=0.1` session (20260416-121926) where `pLoss` went to `−3.9 × 10⁸` and `pEnt` collapsed from 8.30 to 0.53 within two hours.

*Note (corrected next day):* this normalizer turned out to be too heavy a hammer — see `1ec8a13` (2026-04-17 13:09 CDT) for the fix that drops the `/1001` and sets `K = 50`.

---

## 2026-04-16 12:05 CDT — Stats every 15 min after ramp-up, STATS line at arena start (`b6d8ac0`)

| | Before | After |
|---|---|---|
| Periodic STATS cadence | 30 s · 1 m · 2 m · 5 m · 15 m · 30 m · 1 h · then **hourly** | 30 s · 1 m · 2 m · 5 m · 15 m · then **every 15 min forever** |
| Arena start | (no dedicated log line) | `[STATS] arena-start` with losses/entropy/buffer, so trainer's state entering an arena is visible regardless of the fixed schedule |

Motivation: the hourly cadence left 60-minute gaps that hid divergence onset (exactly the failure mode of the `lr=0.1` blowup).

---

## 2026-04-16 11:48 CDT — Clip per-position policy CE, reset game stats on promotion, log post-promote (`cc9400b`)

| Change | Detail |
|---|---|
| Per-position CE clip | clip to `[0, log(4096)]` before `z`-weighting. Caps the gradient contribution from any single low-probability move at "maximally surprising". Prevents the unbounded-loss catastrophe that caused NaN weights after promotion (trainer at `pEnt=7.46`, new champion at `pEnt=8.28` produced diverse moves the trainer assigned near-zero probability to; ×1000 amplification pushed gradients to infinity) |
| Reset on promote | `ParallelWorkerStatsBox` game counters reset on promotion — panel reflects only the newly-promoted champion. Training step count + session anchor preserved |
| `[STATS]` post-promote | emitted immediately after promotion so the session log captures the post-promotion state without waiting up to an hour for the fixed ticker |

*(Clip was reverted in `8e9abb3` the next commit to isolate the normalization change.)*

---

## 2026-04-16 10:01 CDT — Rewrite delay auto-adjuster to eliminate oscillation (`1646ee4`)

The delta-accumulation approach (`newDelay = currentDelay + error`) oscillated wildly because adjustments were applied every step but the 60 s measurement window took minutes to reflect the new delay — classic high-gain + long-delay instability.

Replaced with direct computation from two independent, smooth inputs:

```
desiredCycle = batchSize / (targetRatio × productionRate)
delay        = max(0, desiredCycle − emaGpuTime)
```

- `productionRate`: 1-minute rolling window, smooth by construction.
- `emaGpuTime`: exponential moving average of per-step GPU duration (α = 0.05, ~20-step half-life). **Measured independently of the delay — no feedback loop through the measurement window.**

No accumulation, no delta, no oscillation. *(Superseded two commits later by `6b8f043`, which derives overhead empirically from end-to-end consumption rather than just GPU EMA.)*

---

## 2026-04-16 09:46 CDT — Smooth auto/manual delay transitions on toggle (`96e2f6b`)

| Toggle direction | Behaviour |
|---|---|
| auto **ON** | seed computed delay from current manual value so display doesn't jump to a stale value; adjuster moves it gradually once warmup window fills |
| auto **OFF** | inherit last auto-computed delay as the new manual Stepper value so training pace doesn't jump when user takes manual control |

Added public `computedDelayMs` setter on `ReplayRatioController` to support the ON-toggle sync.

---

## 2026-04-16 09:42 CDT — Persist auto-computed delay so next session starts where adjuster left off (`237c027`)

Added `@AppStorage lastAutoComputedDelayMs`. When auto-adjust is on, the controller seeds from this instead of the manual Stepper value; the heartbeat writes the latest computed delay back each tick. Prevents the delay from resetting to 50 ms on every session start when the adjuster had converged to a different value.

---

## 2026-04-16 09:40 CDT — Fix recheck issues: LR restore, delay oscillation, LR ND array reset (`19a6cbb`)

| # | Fix |
|---|---|
| 1 | Restore learning rate from saved session on resume (previously resumed sessions used global `@AppStorage` LR instead of session's saved value) |
| 2 | Fix circular delay computation in `ReplayRatioController`: old approach subtracted previous iteration's delay to estimate GPU time → feedback loop / oscillation. Replaced with `newDelay = currentDelay + (desiredCycle − measuredCycle)` delta controller. *(Superseded by `1646ee4`, `6b8f043`.)* |
| 3 | Recreate `lrNDArray` and `lrTensorData` in `resetNetwork()` so the new graph's LR placeholder maps to a fresh tensor-data wrapper instead of reusing the old graph's allocation |

---

## 2026-04-16 09:31 CDT — Raise training step delay cap from 500 ms to 2000 ms (`c4016b9`)

| | Before | After |
|---|---|---|
| `stepDelayLadder` max rung | 500 ms | 2000 ms |

---

## 2026-04-16 09:31 CDT — Persist step delay, replay ratio target, and learning rate across launches (`8711594`)

| Field | `@State` → `@AppStorage` |
|---|---|
| `trainingStepDelayMs` | ✓ |
| `replayRatioTarget` | ✓ |
| `trainerLearningRate` | ✓ (also written on LR text field `onSubmit`) |

---

## 2026-04-16 09:26 CDT — Fix LR text field: only apply on Enter, don't reformat mid-type (`89d9222`)

Replaced two-way `Binding` (reformatted on every keystroke) with plain `@State string + .onSubmit`. Invalid input reverts to current LR. Seeded at Play-and-Train start.

---

## 2026-04-16 09:24 CDT — Use 1-minute average step time for delay auto-adjustment (`e268bb2`)

| | Before | After |
|---|---|---|
| GPU step time source | per-step `stepTimeMs` parameter to `recordStepAndGetDelay` | derived from 1-minute consumption window: `total wall time / steps in window − current delay` |

Smooths out per-step variance instead of jittering on a single fast or slow step.

---

## 2026-04-16 09:16 CDT — Make learning rate adjustable while training is running (`beb9474`)

| | Before | After |
|---|---|---|
| LR representation | MPSGraph **constant** baked into the graph | MPSGraph **placeholder** fed each step via a pre-allocated scalar ND array |
| `trainer.learningRate` | `let` | `var` — writes take effect on the next step with no graph rebuild |
| UI | — | text field in Play-and-Train training panel; parses & applies on commit |

---

## 2026-04-16 07:31 CDT — Learning rate 0.01 → 0.1 (`5ca881b`)

One-line change. Subsequently proved catastrophic at the prevailing (unnormalized) `1000·pLoss + vLoss` total-loss formulation — session `20260416-121926` drove `pLoss` to `−3.9 × 10⁸` and `pEnt` from 8.30 to 0.53 over ~2 h. Root cause (effective shared-trunk LR ~1000× the nominal value) was diagnosed in `6c67953` (normalize by /1001) and properly fixed in `1ec8a13` (use `K=50`, drop normalizer).

---

## 2026-04-15 23:20 CDT — Fix auto-adjust warmup guard: use half-window threshold (`51b6f8c`)

| | Before | After |
|---|---|---|
| Warmup guard | `dt >= windowSeconds` (impossible — pruning keeps samples strictly younger than the window) | `dt >= windowSeconds * 0.5` (30 s) — enough data for a meaningful rate estimate while still skipping the initial buffer-fill period |

---

## 2026-04-15 23:11 CDT — Show ratio rates after 3 s, keep 60 s guard for auto-adjust only (`e6adf92`)

Split the two gates: display shows rates after 3 s of data; the auto-adjuster still waits for a 60 s baseline before touching the delay. Prior behaviour showed dashes for several minutes (buffer fill + 60 s window).

---

## 2026-04-15 22:43 CDT — Fix session load: make ratio fields truly Optional for old files (`200bfc5`)

Swift's synthesized `Codable` `init(from:)` calls `decode` (not `decodeIfPresent`) for non-optional `var` properties **even with defaults**. Changed `replayRatioTarget` and `replayRatioAutoAdjust` to `Double?` / `Bool?`; use sites unwrap with `?? 1.0` / `?? true`. Also improved `invalidJSON` error to include underlying `DecodingError` description and the first 2000 bytes of the file.

---

## 2026-04-15 22:40 CDT — Default replay-ratio fields in session.json for backward compat (`fe95771`)

Initial (incorrect) attempt at backward-compat: changed `let` → `var` with defaults. Did not work; see `200bfc5` above.

---

## 2026-04-15 22:20 CDT — Default file importer to the canonical save directories (`545e388`)

Load Model opens to `~/Library/Application Support/DrewsChessMachine/Models/`, Load Session to `.../Sessions/`, via `fileDialogDefaultDirectory` with a ternary on which importer is active.

---

## 2026-04-15 21:12 CDT — Normalize directory URL in session load to fix file-not-found (`628d80e`)

macOS file importer can return file-reference or bookmark URLs whose `appendingPathComponent` doesn't resolve to the expected child path. Reconstruct the directory URL via `URL(fileURLWithPath:isDirectory:true)` before building `champion`/`trainer`/`session.json` children, stripping metadata that breaks child resolution.

---

## 2026-04-15 20:59 CDT — Wait for full 60 s window before ratio auto-adjustment (`d8bfa12`)

During the first minute self-play is filling the buffer while training hasn't started (or just started), so the production/consumption ratio is meaninglessly skewed. Changed guard from `dt > 1s` to `dt >= windowSeconds` (60 s) in both `recordStepAndGetDelay` and `snapshot`. *(Relaxed to half-window in `51b6f8c`.)*

---

## 2026-04-15 20:53 CDT — Save/load checkpoints, replay ratio controller, and tuning changes (`4929d93`)

Large commit. Three substantive systems plus a hyperparameter bump.

### Checkpoint system

| File | Role |
|---|---|
| `ModelCheckpointFile.swift` | `.dcmmodel` binary format: trailing SHA-256, arch-hash validation, length-prefixed metadata JSON |
| `SessionCheckpointFile.swift` | `.dcmsession` directory: `champion.dcmmodel` + `trainer.dcmmodel` + `session.json` (counters, hyperparams, arena history) |
| `CheckpointManager.swift` | save/load orchestration; post-save verification (bit-exact weight round-trip + forward-pass round-trip on a throwaway scratch network); atomic writes via tmp+rename; save dir `~/Library/Application Support/DrewsChessMachine/` with timestamped never-overwrite filenames |
| UI | Save Session · Save Champion · Load Session · Load Model · Reveal Saves; autosave on arena promotion (default on) using pre-captured weights with zero post-return gate interaction to avoid deadlock |

### Replay ratio controller

| File / UI | Role |
|---|---|
| `ReplayRatioController.swift` | tracks 1-min rolling production (self-play) and consumption (training) rates; with auto-adjust on, computes training step delay that drives the ratio toward target (default 1.0). Prevents the training-outpaces-self-play divergence observed during device sleep |
| `ReplayBuffer.swift` | added `totalPositionsAdded` monotonic counter and `bytesPerPosition` for RAM display |
| UI | current ratio · target stepper · auto-adjust toggle; Step Delay shows "(auto)" and disables manual Stepper when auto is on; buffer line shows estimated RAM; 1-min generation and consumption rates shown |

### Threading / safety (from recheck)

- `WorkerPauseGate.pauseAndWait(timeoutMs:)` bounded variant prevents deadlock when workers exit before acknowledging a pause.
- Save Champion pauses worker 0 with timeout; disabled during arena and non-Play-and-Train busy modes.
- Chart scroll binding guards against multi-update-per-frame warning.

### Hyperparameters

| Parameter | Before | After |
|---|---|---|
| Learning rate | `1e-4` | **`0.01`** |
| Batch size | `256` | **`1024`** |
| Replay buffer | `500 000` | **`1 000 000`** |

Design-doc update: added Lc0 LR/batch-size scaling reference table link.

---

## 2026-04-15 15:42 CDT — Plan: model and session save/load with post-save verification (`46d4472`) (DESIGN)

Details v1 design for two file formats (`.dcmmodel` flat binary, `.dcmsession` directory), fixed Library save locations with never-overwrite history, autosave-on-promotion default-on, and per-save bit-exact round-trip verification (re-read + byte-compare + forward-pass compare) that runs automatically on every manual and auto save. No code changes — plan only, per the rule that features must be fully planned before implementation.

---

## 2026-04-15 07:34 CDT — Document bootstrap policy loss weighting and fused CE op (`1b4e9ec`)

Captures in `chess-engine-design.md`:

| Detail | Reason |
|---|---|
| 1000× policy-loss weight during pre-MCTS bootstrap | REINFORCE on a 4096-way softmax has per-logit gradient ~`1/(N·batch)`, three orders of magnitude below the value head |
| Use `MPSGraph.softMaxCrossEntropy` for policy loss | manual softMax→log NaNs under the 1000× gradient, and the stable-log-softmax fix using `reductionMaximum` crashes in `gradientForPrimaryTensor` because MPSGraph's autodiff has no gradient implementation for that op |
| Policy entropy keeps its own stable log-softmax | safe only because it's not reachable from `totalLoss` |

---

## 2026-04-15 07:25 CDT — Use fused `softMaxCrossEntropy` for policy loss (`745aa27`)

Manual stable log-softmax used `reductionMaximum`, which MPSGraph's autodiff has no gradient implementation for — `buildTrainingOps` crashed inside `gradientForPrimaryTensor` with "Op gradient not implemented" as soon as Play and Train created the trainer.

| | Before | After |
|---|---|---|
| Policy loss | manual `x - max(x) - log(sum(exp(x - max(x))))` + gather + multiply | `graph.softMaxCrossEntropy(.none)` + reshape + outcome-weighted multiply |
| Policy entropy diagnostic | manual stable log-softmax | unchanged (not in `totalLoss`, autodiff never walks it) |

---

## 2026-04-15 07:15 CDT — Scale policy loss 1000× and compute log-softmax stably (`b651e41`)

| | Before | After |
|---|---|---|
| Policy loss weight in `totalLoss` | `1 × pLoss` | **`1000 × pLoss`** |
| Log-softmax form | naive `softMax → log` (underflowed to `log(0) = -inf` under strong gradients, contaminating both `pLoss` and `pEnt` with NaN) | stable `logSoftmax = x − max(x) − log(sum(exp(x − max(x))))`; recover softmax for entropy as `exp(logSoftmax)` |

Motivation: bootstrap policy loss is REINFORCE on the played move over a 4096-way softmax, so per-logit gradient was ~1000× weaker than value's `(z−v)²`. `pEnt` sat at ~8.297 (uniform) for hours while `vLoss` converged normally.

---

## 2026-04-15 02:38 CDT — Reorder Progress rate chart layers: combined → self-play → training (`2c8b318`)

Draws the combined series first (bottom of Z-stack), then self-play, then training on top. Colors unchanged (combined green, self-play blue, training orange).

---

## 2026-04-15 02:28 CDT — Use native Swift Charts scrolling for Progress rate chart (`3c8bf75`)

| | Before | After |
|---|---|---|
| Zoom/pan | custom `MagnificationGesture + DragGesture` overlay | `chartScrollableAxes + chartXVisibleDomain + chartScrollPosition` (Swift Charts native: trackpad, mouse-wheel, keyboard) |
| Pinch zoom | available | **dropped** — fixed 10-minute window matches the "last 10 m" stats column |
| Follow-latest | implicit | explicit flag pauses 1 Hz auto-advance when user scrolls back, resumes within one sampler tick of the right edge |
| Net | — | 226 lines deleted, 74 added |

---

## 2026-04-15 02:26 CDT — Add Abort and Promote arena buttons, surface promoted model ID in logs (`2cc0127`)

| Button | Effect |
|---|---|
| Abort | ends tournament with **no promotion** regardless of score |
| Promote | ends tournament **early** and forcibly promotes the candidate regardless of score |

Decision is set-once via a new `ArenaOverrideBox` polled by `isCancelled` between games, so conflicting rapid clicks can't produce contradictory state. `TournamentRecord` now carries `promotedID`; stdout `[ARENA]` header, session log, and on-screen arena history all surface `PROMOTED=<id>` instead of bare `PROMOTED`.

---

## 2026-04-15 02:19 CDT — Exclude Play-and-Train setup delay from session rate denominators (`e4500b1`)

`ParallelWorkerStatsBox.sessionStart` was stamped at button-press time, so network builds, trainer reset, and weight copies baked a multi-second setup tax into every session average for the life of the session. Made `sessionStart` a lock-protected `var` and advanced once, right before the worker task group spawns.

---

## 2026-04-15 02:18 CDT — Add Progress rate chart and live %CPU/%GPU utilisation (`f8792a0`)

| Area | Change |
|---|---|
| New tab | third Play-and-Train board tab: Swift Charts line chart of rolling moves/hr for self-play, training, and combined; 1 Hz sampling, 3-min trailing window; pinch-zoom + drag-pan with reset |
| `ProcessUsageSample` | reads `proc_pid_rusage` (CPU ns) and `task_info(TASK_POWER_INFO_V2)` (GPU ns), sampled every 5 s from heartbeat; busy label shows live %CPU and %GPU alongside memory stats |

---

## 2026-04-15 01:55 CDT — Move Concurrency and Step Delay into their stats sections (`a81d6bd`)

The Workers and Step Delay Steppers lived in the top button row, detached from the numbers they affect. Both now render inside the stats panels: Concurrency Stepper = first row of Self Play column; Step Delay Stepper = first row of Training column. `playAndTrainStatsText` / `trainingStatsText` now return `(header, body)` splits so SwiftUI can inject the control `HStack`s between header and monospaced body.

| Default | Before | After |
|---|---|---|
| `initialSelfPlayWorkerCount` | 6 | **5** |
| `trainingStepDelayMs` | 0 ms | **50 ms** (so a fresh session doesn't let training starve the N self-play workers of GPU time) |

---

## 2026-04-15 01:45 CDT — Wire training-step delay into the worker loop (`103add5`)

Training worker now reads `stepDelayBox.milliseconds` at the bottom of each iteration and sleeps that long (skipping sleep at 0 ms), so Stepper clicks take effect on the very next step. Tightened `trainingStepDelayBinding` to crash on off-ladder current value instead of silently snapping (later relaxed in `f011203` after the auto-adjuster started producing off-ladder values). Cleared `trainingStepDelayBox` in session-end cleanup.

---

## 2026-04-15 01:40 CDT — Add `TrainingStepDelayBox` scaffolding for adjustable per-step pause (`33b6e36`)

Data plane only: `TrainingStepDelayBox`, `@State trainingStepDelayMs` / `trainingStepDelayBox`, and `stepDelayLadder` constant (fine 5 ms rungs at the low end, 25 ms rungs up to 500 ms) that the forthcoming Stepper will walk.

---

## 2026-04-15 01:39 CDT — Document idle-worker memory-vs-latency trade-off in ROADMAP (`9beafd0`)

Expands the N-worker entry to cover the current `initialSelfPlayWorkerCount` / `absoluteMaxSelfPlayWorkers` split, the live Stepper, the runtime `countBox.count==1` check for `GameWatcher` wiring, and — most importantly — **why idle workers stay allocated instead of being torn down**:

- Keeping all tasks and networks alive buys ≤ 50 ms live-tuning latency at the cost of ~180 MB idle network state plus ~74 MB player scratch at the ceiling.
- Alternative (release on shrink, rebuild on grow) would cost ~100–300 ms per `+` click for MPSGraph construction, first-run kernel JIT, and weight sync.

---

## 2026-04-15 01:33 CDT — Mark N-worker concurrent self-play as completed in ROADMAP (`6903d85`)

First entry under a new Completed section. Notes the replay-ratio motivation (~8.4× down to ~1–3× at the default N) and the ~12 MB per extra network memory cost.

---

## 2026-04-15 01:33 CDT — Spawn N concurrent self-play workers with live tuning and aggregate stats (`ae40697`)

| Area | Change |
|---|---|
| Self-play parallelism | up to `absoluteMaxSelfPlayWorkers = 16` concurrent workers; Stepper next to Run Arena for live N adjustment in `[1, 16]` |
| Worker 0 | uses existing champion network |
| Workers 1..N−1 | use dedicated secondary inference networks mirrored from the champion at session start and every arena promotion |
| Per-worker `WorkerPauseGate` | arena coordinator pauses exactly the workers whose networks a given sync point touches |
| Player reuse | each worker owns its own pair of reusable `MPSChessPlayer` instances surviving across games via `ChessMachine.beginNewGame`'s `onNewGame` calls |
| `WorkerCountBox` | self-play tasks read current N between games without hopping to the main actor |
| Live display | runtime decision `liveDisplay = isWorker0 && countBox.count == 1`; toggling N between 1 and >1 re-enables/suppresses the animated board on the next game |
| `ParallelWorkerStatsBox` | per-outcome counters, total game wall time, rolling 10-minute window — single source of truth for aggregate self-play stats |
| UI | new `playAndTrainStatsText` with Concurrency row, lifetime totals, 10-min column beside Avg move / Avg game / Moves/hr / Games/hr; column headers carry model IDs ("Self Play [id]" / "Training [id]"); dropped old Trainer ID / Champion ID rows |
| Top busy row | replaces rate line with total session time + memory-stats line (app footprint, GPU allocated/target, total unified RAM), refreshed out-of-band every 10 s |
| Training Run Totals | rates now computed against `Date().timeIntervalSince(parallelStats.sessionStart)` so moves/sec is directly comparable to the self-play column; Last Step trimmed to Total + Entropy; removed Avg GPU, Min step, Max step, Proj 250× |
| Board slot | "N = X concurrent games" overlay when N>1 and not in Candidate test mode |

---

## 2026-04-15 01:33 CDT — Disable MainThreadChecker and performance antipattern checker in scheme (`0b50476`)

Empty body. Scheme-only change to silence false positives from the heavy parallel worker refactor.

---

## 2026-04-14 22:03 CDT — Scale replay buffer to 500 k positions with a proportional warmup gate (`d3510c4`)

| | Before | After |
|---|---|---|
| Replay buffer capacity | 50 000 | **500 000** |
| Warmup threshold | fixed `16 × batch` (4 096 positions, ~8 % of old ring) | `max(25 000, capacity / 5)` — 20 % fractional gate for large rings, meaningful absolute floor for small ones. At 500 k this holds off training until 100 k positions have landed |

Gives the trainer a substantially more diverse / decorrelated warmup cohort and reduces the window where a tiny initial batch can dominate early gradient updates.

---

## 2026-04-14 22:02 CDT — Clear pending arena trigger on arena completion (`66fd879`)

Training worker runs in parallel with the arena and polls `shouldAutoTrigger` against the pre-arena `_lastArenaTime`. If the interval elapsed mid-arena, it stamped `_pending` while the arena was still running, and without clearing the flag on completion the coordinator would fire a back-to-back arena the instant it looped back. `recordArenaCompleted` now resets `_pending` alongside the last-arena timestamp.

---

## 2026-04-14 22:02 CDT — Widen self-play and arena opening sampling windows (`eb0294b`)

| Schedule | Opening plies/player | Opening τ | Main τ |
|---|---|---|---|
| Self-play before | 8 | 1.0 | 0.5 |
| **Self-play after** | **25** | **1.0** | **0.25** |
| Arena before | 4 | 1.0 | 0.1 |
| **Arena after** | **15** | **1.0** | **0.1** (kept) |

Longer exploratory window gives the replay buffer broader opening + early-middlegame coverage; sharper main τ produces fewer drawn technical endings and more non-zero `z` labels. Arena widening prevents color-alternating tournaments from collapsing into identical deterministic lines before the scoring phase.

---

## 2026-04-14 22:02 CDT — Add policy entropy as a training diagnostic (`b29e6db`)

Wires a policy-entropy tensor through the trainer graph alongside the existing policy and value loss outputs, tracks its rolling mean in the live stats box, and surfaces it in the session `STATS` line and the training snapshot display. **Not part of `totalLoss`** — diagnostic for spotting policy collapse (entropy → 0) or stuck-at-uniform learning failure (entropy pinned near `log(4096) ≈ 8.318`).

---

## 2026-04-14 19:58 CDT — Sampling schedules, model IDs, session logging, hot-path cleanup (`5c9a567`)

Multi-area commit.

### Sampling schedules (`sampling-parameters.md`)

Two-phase τ applied in `MPSChessPlayer.sampleMove`:

| Schedule | Opening plies/player | Opening τ | Main τ |
|---|---|---|---|
| Self-play | 8 | 1.0 | **0.5** |
| Arena | 4 | 1.0 | **0.1** |
| Play Game / Forward Pass | — | — | flat 1.0 via `.uniform` preset (legacy behaviour unchanged) |

Fixes the arena-pinned-at-0.5 stall: τ = 1 sampling was drowning candidate policy preferences in noise, and the high-draw rate left no decisive-game signal to measure improvement.

### Model IDs (`ModelID.swift`)

| Property | Detail |
|---|---|
| Shape | `yyyymmdd-N-XXXX` (per-date counter in `UserDefaults`, 4-char base62 random suffix for cross-machine dedup) |
| Mint at | Build Network, Play-and-Train start, arena snapshots |
| Inherit by | probe copies, champion→arenaChampion snapshots, promotions |
| Trainer | now forks from champion's weights at Play-and-Train start (previously re-randomized → arena at step 0 was two unrelated random inits) |
| Surfaced in | training status text, `[ARENA]` stdout log (trainer + champion + arena-candidate IDs) |

### Session logging (`SessionLogger.swift`)

Thread-safe file logger at `~/Library/Logs/DrewsChessMachine/dcm_log_yyyymmdd-HHMMSS.txt`, fsync'd per line. Hooks: `APP launched`, `BUTTON` taps for every main-row button, `ARENA` start + 3-line result, plus a **STATS** ticker at 30 s / 1 m / 2 m / 5 m / 15 m / 30 m / 60 m then hourly with steps / games / buffer fill / rolling losses / IDs.

### Hot-path allocation cleanup

| Layer | Change |
|---|---|
| `ReplayBuffer` | rewritten around flat `UnsafeMutablePointer` rings (boards / moves / outcomes) with pre-allocated reusable sample batches; `TrainingBatch` now non-owning views |
| `BoardEncoder.encode(_:into:)` | overload writes into caller-owned buffer so `MPSChessPlayer` keeps per-game tensor scratch alive (no fresh `[Float](1152)` per ply) |
| `ChessNetwork` | caches feeds dict and target tensor list at init; exposes raw-pointer readback scratches so inference returns `UnsafeBufferPointer` with zero per-call allocation |
| `TournamentDriver` | no longer collects `TrainingPositions`; players push directly into their attached `ReplayBuffer` at game end, saving ~184 MB per arena evaluation |
| Xcode scheme | LaunchAction → Release build, no debugger attached — `Cmd+R` runs optimized code |

---

## 2026-04-13 17:39 CDT — Reuse MPSNDArray pools across inference and training hot paths (`bfc9662`)

Pre-allocate `MPSNDArray` + `MPSGraphTensorData` wrappers once and write new values in place each call, so per-move inference and per-step training no longer allocate `MPSGraphTensorData`, `Data`, or `NSNumber` shape arrays on the hot path.

| Layer | Detail |
|---|---|
| `ChessNetwork` | one `[1,18,8,8]` inference-input pool reused by `evaluate()`; one zero-filled dummy shared by `exportWeights`/`loadWeights`; one pool entry per persistent variable for `loadWeights` to write through; new `boardSizeMismatch` error and `writeInferenceInput` / `writeFloats` helpers |
| `ChessTrainer` | per-batch-size `BatchFeeds` cache that lazily builds the three placeholder ND arrays on first use and reuses them forever (or until `resetNetwork` clears the cache); warmup step at each new batch size pays allocation; timed loop runs allocation-free |
| Float16 paths | `fatalError` loud until a reused half-scratch is added |

---

## 2026-04-13 17:17 CDT — Run Play and Train self-play and training as concurrent workers with a four-network arena (`00c3d10`)

Replaces the sequential Play-and-Train driver (alternating one game → 10 training steps) with **three concurrent tasks inside a `withTaskGroup`**:

| Worker | Role |
|---|---|
| Self-play | tight loop, one game at a time on the champion; streams positions into replay buffer; records per-game counts on shared `ParallelWorkerStatsBox`; pauses at `selfPlayGate` for the two brief champion-write moments each arena |
| Training | tight-loop single-step SGD on the trainer (no more blocks of 10); samples batches each step; records timings + parallel counters; calls candidate test probe between steps; auto-triggers arena every 30 wall-clock min via shared `ArenaTriggerBox`; pauses at `trainingGate` for the one brief trainer-read moment at each arena start |
| Arena coordinator | polls the trigger; on fire runs `runArenaParallel` on a **fourth network** ("arenaChampionNetwork", built lazily, cached across sessions) copied from the real champion once at arena start so self-play's champion stays free throughout the ~80 s tournament; candidate probe and arena mutually excluded via `ArenaActiveFlag` |

Coordination types:

| Type | Purpose |
|---|---|
| `WorkerPauseGate` | request/ack gate for brief per-worker pauses with cancellation-safe spin-waits |
| `ArenaTriggerBox` | trigger inbox + last-arena timestamp for both 30-min auto and Run Arena button |
| `ArenaActiveFlag` | probe/arena mutex |
| `ParallelWorkerStatsBox` | shared rolling counters for live pos/sec rate display |

| | Before | After |
|---|---|---|
| Arena cadence | every **5000 SGD steps** | **wall-clock, every 30 min** (`secondsPerTournament`); `stepsPerTournament` removed |
| Run Arena button | — | visible only during Play and Train, disabled while arena in flight |
| Busy label (parallel) | — | "Self-play: N games, M moves/s · Train: K steps, L moves/s · Buf: B" |
| Training Run Totals | Steps/sec only | Moves/sec + Moves/hr alongside Steps/sec |
| Stop latency | unbounded during arena | ≤ one in-flight self-play game (~400 ms) or one arena game (~400 ms) via `CancelBox` in `withTaskCancellationHandler` wrapping the detached tournament driver |

---

## 2026-04-13 15:45 CDT — Show live elapsed time in arena busy label and history (`f3bb253`)

`TournamentProgress` gains a `startTime` carried through every per-game update; busy label computes elapsed wall clock on each render via `Date().timeIntervalSince(startTime)`. `TournamentRecord` gains `durationSec` displayed in Arena History. New `formatElapsed` renders "12.3s" under a minute and "m:ss" from one minute on.

---

## 2026-04-13 15:41 CDT — Add arena tournament every 5000 SGD steps with 0.55 promotion threshold (`998f0d5`)

| Parameter | Value |
|---|---|
| Arena cadence | every **5000 individual SGD steps** |
| Arena games | **200**, alternating colors |
| Promotion threshold | **candidate score ≥ 0.55** (AlphaZero paper) — draws = 0.5 win |
| Candidate source | trainer snapshot synced into dedicated candidate inference network at top of arena |
| Champion source | self-play network |

`TournamentDriver` gains three optional parameters: `collectTrainingPositions` (to skip ~184 MB position accumulation arena callers don't need), `isCancelled` (cooperative cancellation from outer tasks that can't propagate `Task.isCancelled`), and `onGameCompleted` (live per-game progress). All defaulted. New types in `ContentView`: `TournamentProgress`, `TournamentRecord`, `TournamentLiveBox` (`NSLock`-protected). `runArenaTournament` is an `@MainActor async` helper called at gap point #2 when `trainingStats.steps − lastTournamentAtStep >= 5000`. Clicking Stop during an arena aborts at the next per-game boundary (worst ~400 ms). **Promotion gate requires full 200 games AND score ≥ 0.55**; partial arenas from cancellation cannot promote.

---

## 2026-04-13 14:58 CDT — Add Play and Train Candidate test probe with proper BN running stats and weight transfer (`f847bc2`)

Builds out the Play and Train mode into **three distinct networks**:

| Network | Role |
|---|---|
| Champion (`self.network`) | untouched by training; drives self-play, Play Game, Play Continuous, Run Forward Pass. Reserved for future arena-based promotion |
| Trainer (`trainer.network`) | SGD-updated with training-mode BN that EMA-tracks running mean/variance alongside weight updates (**momentum 0.99**). Each `trainStep` runs SGD assigns + BN running-stat assigns in the same graph execution |
| Candidate inference | new cached `ChessMPSNetwork`, built lazily on first Play-and-Train session. Inference-mode BN so outputs are calibrated like a deployed network. Used only by Candidate test probe — no self-play through it |

Weight transfer (conv/FC weights + BN γ/β + running stats) trainer → candidate inference happens inside `fireCandidateProbeIfNeeded` right before each probe's forward pass. In Game run mode zero transfers fire; in Candidate test mode one ~11.6 MB copy every 15 s (or immediately on drag / side-to-move / Board picker flip). `ChessNetwork` gains `exportWeights` and `loadWeights` sharing a per-variable placeholder + assign op pair built once at init time (load is a single atomic graph execution).

UI: button rename "Train on Self-Play" → **"Play and Train"**; Board segmented picker (Game run | Candidate test) visible only during Play and Train; probe counter line in training stats; more decimal places across inference text output so drift is readable at early-training magnitudes.

---

## 2026-04-13 11:47 CDT — Add interactive forward-pass editor, split training loss, wire self-play replay buffer (`dfc6166`)

| Area | Change |
|---|---|
| Forward-pass board | free-placement editable: drag to move, drop off-board to delete, side-to-move picker flips perspective. Auto-reruns inference on every edit; persists across Build Network and mode switches. `ChessRunner.evaluate` now takes the display board + flip flag so arrows land on correct squares regardless of side-to-move |
| Training loss | **split into policy and value** components. Separate rolling windows on `TrainingLiveStatsBox`; UI shows both in self-play mode and Last Step block |
| Default LR | **`1e-3` → `1e-4`** as a stability-diagnostic baseline — the bounded value MSE (`[0,4]` via tanh + `{−1,0,1}` outcomes) makes value oscillation a genuine instability signal, distinct from policy-term metric noise |
| Replay buffer wiring | `MPSChessPlayer` optionally pushes labeled game positions into a shared `ReplayBuffer` at game end. Non-training paths (Play Game, Play Continuous) default to `nil` and are unchanged |

---

## 2026-04-13 00:18 CDT — Add training-mode batch-size sweep with empirical memory guard (`7334110`)

`ChessTrainer` builds a training-mode copy of the network, runs SGD steps on synthetic inputs, and times steady-state training throughput across a ladder of batch sizes. The sweep walks the full ladder but refuses to run any batch size whose predicted resident footprint exceeds **75 %** of `min(recommendedMaxWorkingSetSize, maxBufferLength)`, or whose largest single buffer would exceed `maxBufferLength`. Prediction comes from a least-squares linear fit over `(batch, peak phys_footprint)` pairs already observed during the same sweep — no per-architecture fudge factors.

Process-wide `phys_footprint` is sampled by the UI heartbeat (~10 Hz) plus once at the start and end of each row so transient spikes don't slip past us the way `MTLDevice.currentAllocatedSize` would. Table header reports device caps; skipped rows show predicted RAM + largest buffer + reason.

---

## 2026-04-12 08:59 CDT — Hold ChessMachine strongly during delegate dispatch (`8980f65`)

`DelegateBox` held the machine via a weak reference → race when the final `gameEnded` event was dispatched. In continuous play this manifested as a stuck spinner after Stop. Fix: hold machine strongly in the box (each box keeps the machine alive only until its own queued event is delivered); delegate stays weak so events become no-ops when the UI owning it goes away.

---

## 2026-04-12 08:46 CDT — Detect threefold repetition draws (`e06e423`)

FIDE Article 9.2. `PositionKey` = piece placement + side-to-move + all four castling rights + en passant target. `ChessGameEngine` maintains a `[PositionKey: Int]` tally seeded with the starting position. Each `applyMoveAndAdvance` clears the table on `halfmoveClock == 0` (pawn move / capture → no prior position can recur after an irreversible move) then inserts/increments. Count of 3 triggers `.drawByThreefoldRepetition`. Wired through every `GameResult` switch. En passant included verbatim (not FIDE's strict "only if a capture is actually playable" exception — can miss a small number of legitimate draws but never declares a wrong one).

---

## 2026-04-12 02:20 CDT — Use active play time as the basis for session rates (`a9c5aed`)

Games/hr was visibly drifting downward during an in-progress game because the denominator was wall-clock since session start — even though `totalGames` only changed at game-end, the displayed rate fell throughout each game. Replaced with active-play stopwatch: `Snapshot` tracks `activePlaySeconds` (cumulative) + `currentPlayStartTime`; `setPlayingLocked(_:)` toggles `isPlaying` and starts/stops the stopwatch atomically; Games/hr is now discrete `totalGames / (totalGameTimeMs / 3.6e6)` updated only inside `gameEnded`. Moves/hr stays live but uses `activeSeconds()` as denominator. Session "Time" also shows `activeSeconds()`.

---

## 2026-04-12 02:09 CDT — Smooth live stats display and broaden insufficient-material draws (`6773c0a`)

| Area | Change |
|---|---|
| Moves/hr | now counts in-progress moves so rate updates smoothly (was sagging during game, snapping at game-end) |
| Session Moves | shows live count |
| Per-game `moveCount` reset | atomic inside `gameEndedWith` |
| Last Game section | hidden during continuous play |
| Session Time | wall-clock elapsed since session start, not sum of completed game durations |
| Formatting | comma-group Games, Moves, Moves/hr, Games/hr; indent White/Black wins under Checkmate |
| Insufficient material | now catches **K+B(s) vs K+B(s)** when every bishop sits on a single color complex (FIDE 5.2.2). Still correctly does **not** flag K+N+N vs K (FIDE only requires forced draws, KNN-K mate is technically reachable with cooperation) |

---

## 2026-04-12 01:04 CDT — Tighten game loop, decouple UI from inference throughput, add ROADMAP (`8ccf59d`)

Perf + threading + code-review commit.

| Area | Change |
|---|---|
| Legal-move generation | **once per ply** (was 3×) via threading through player call + `ChessGameEngine.applyMoveAndAdvance` |
| `GameState.board` | nested `[[Piece?]]` → flat `[Piece?]` of 64 — single CoW copy per ply |
| `ChessMachine.beginNewGame` | throws if game in progress (was silent cancel); stop-after-current documented on `cancelGame` |
| Delegate callbacks | serial `userInteractive DispatchQueue` (`drewschess.delegate`); game loop fires-and-forgets |
| `GameWatcher` | no longer `@Observable`; lock-protected state exposed via `snapshot()`; `ContentView` polls via 100 ms `Timer.publish + onReceive` heartbeat — **decouples UI redraw rate from game throughput** |
| `gameWatcher` | `@State` (was `let` — would reconstruct across view rebuilds, breaking weak delegate refs) |
| `playSingleGame` | refreshes snapshot synchronously after `markPlaying(true)` so the button disables before a fast double-click |
| Policy softmax | moved **out of MPSGraph** (network emits logits); `MPSChessPlayer.sampleMove` does numerically-stable softmax over only legal-move logits |
| `ChessNetwork` | data type switchable: `makeWeightData` / `readFloats` branch on `dataType`, converting via Accelerate vImage for float16 |
| He init | vectorized with `vDSP`/`vForce` (Box-Muller via `vvlogf`, `vvsqrtf`, `vvcosf`, `vDSP_vmul`) |
| `ChessRunner` | takes network in `init`; `ContentView` no longer builds twice; build errors surface via `Result` |
| `MoveGenerator.applyMove` | no longer silently no-ops on missing source square; callers pass legal moves |
| Canvas | redraws asynchronously |
| Dead code | removed `ChessGameEngine.playGame`, `isInCheck`, `ChessGameError.illegalMove`, `ChessRunner.networkBuildTimeMs` |
| ROADMAP | added with deferred items: bitboard repr, engine-level legality validation, compiled `MPSGraphExecutable`, fused mask+softmax in graph, partial heap / quickselect for top-k |

---

## 2026-04-10 22:13 CDT — Add macOS chess engine app with MPSGraph neural network (`bab8654`)

First running engine. Complete forward-pass and self-play scaffolding.

| Component | Detail |
|---|---|
| Neural network | 18×8×8 input, 128-channel stem, 8 residual blocks, policy head (4096 moves) + value head, ~2.9 M parameters via MPSGraph |
| Board encoder | general `GameState → tensor` with perspective flip for black, He weight initialization |
| Legal move generator | full chess rules: castling, en passant, promotion, pin detection, check/checkmate/stalemate |
| Game engine | `ChessGameEngine` (rules), `ChessMachine` (orchestration) with async game loop, delegate callbacks, per-move timing |
| Players | `MPSChessPlayer` (policy sampling + training data recording), `RandomPlayer`, `NullPlayer` |
| Tournament driver | multi-game series, alternating colors, stats, training position aggregation |
| UI | SwiftUI with board visualization (SVG piece assets), move arrows with gradient opacity, tensor channel overlay browser, live game display, comprehensive stats (timing, win/loss/draw breakdown by type, games/hr, moves/hr), continuous play mode |

---

## 2026-04-10 17:36 CDT — Fix MPSGraphTensorData initializer to use correct API (`1f42d3a`)

`MPSGraphTensorData` requires `(device:data:shape:dataType:)`, not `[Float]` directly. Added `makeTensorData` helper that converts `[Float]` to `Data` via `withUnsafeBytes`. Fixed training step and inference function to use correct `MPSGraphDevice` and `Data` types.

---

## 2026-04-10 14:53 CDT — Update MPSGraph primitives doc to match design doc (`50ea141`) (DOC)

| Fix | Detail |
|---|---|
| Input planes | `19 → 18` throughout (placeholder, weights, shapes, inventory) |
| Parameter count | `~2.6 M → ~2.9 M` |
| MCTS | all references removed; one-hot move targets |
| FC biases | added to policy head, value head FC1, value head FC2 |
| API fixes (3) | `MPSGraphAdamOptimizer class → graph.adam()` method · `graph.crossEntropyLoss → graph.softMaxCrossEntropy` (with Apple's `reuctionType` typo) · `graph.meanSquaredError → manual subtract/multiply/mean` |
| Batch norm | compute mean/variance from batch via `graph.mean` / `graph.variance` |
| Illegal-move masking | moved from graph ops to CPU-side Swift |
| Stem conv | now shows both `3x3x18` (stem) and `3x3x128` (tower) |
| Pseudocode | replaced with real implementations (`readBytes`, `guard let`s, `withUnsafeMutableBytes`) |
| API verification | all 14 MPSGraph APIs verified against framework headers |

---

## 2026-04-10 14:16 CDT — Overhaul chess engine design doc (`f5b03eb`) (DOC)

| Area | Change |
|---|---|
| Input tensor | `19 → 18` planes (removed dead opponent en-passant plane) |
| Plane list | converted to table format |
| Parameter counts | fixed with per-section breakdowns (total ~2.9 M, not ~2.6 M) |
| MCTS | removed from initial design, moved to Future Improvements with full reference material |
| Self-play loop | updated for pure network play (no tree search) |
| New explanations | convolution math, batch norm with symbols, skip connections, ReLU placement, padding mechanics, width-vs-depth trade-off |
| Structure | architecture flow (stem/tower/heads) first; math detail after; internal anchor links |
| Pipeline | PyTorch → **Swift + MPSGraph** implementation stack |

---

## 2026-04-04 12:23 CDT — add `__PUBLIC_REPO` (`f31a598`)

Marker file for repository visibility.

---

## 2026-04-04 12:13 CDT — Initial commit (`1a8f51e`)

Empty repository bootstrap.
