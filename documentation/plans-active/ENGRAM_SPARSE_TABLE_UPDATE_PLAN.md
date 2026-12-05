# Plan: Engram tables updated only on the rows a batch looks up

Status: **phases 0–4 built (2026-12-05, uncommitted when written); phase 5 local validations recorded at the end; POC-D not started (the owner launches it).** Owner decisions 2026-12-04/05 replace the recommendations where they differ; "As built" notes mark where the build departs from the text. Summary: "As built (2026-12-05)" at the end.

Paths are relative to `DrewsChessMachine/DrewsChessMachine/` unless they start with `DrewsChessMachine/`, `DrewsChessMachineTests/`, `documentation/`, `scripts/` or `experiments/`.

Background: `documentation/engram.md` (Training, Limits, Measured cost) and `documentation/plans-active/ENGRAM_MEMORY_PLAN.md` (R1, R11, phase 8, "Later work: row-sparse optimiser updates").

## Problem

Today the optimizer treats each Engram table like every other weight (`ChessTrainer.buildTrainingOps`, the update loop):

1. Autodiff of the row gather (`ForwardGraphOps.gatherRows`, MPSGraph `gather` axis 0) yields a **dense** table gradient `[rows, width]`: zero everywhere except the looked-up rows, where it is the sum of that row's lookups' gradients.
2. The global norm squares and sums that whole gradient.
3. Every row steps: `v ← μ·v + clip·g`, `w ← w − lr·mult·v (− lr·mult·d·w when table decay is on)` on the fp32 master; the bf16 working copy is re-derived for the whole table (by default in the separate split working-sync pass, `splitWorkingWeightSync`, `buildWorkingSyncOps`).
4. `[STATS]` `vNorm` squares and sums the whole new velocity every step.

Two consequences:

- **Cost.** At 3 × 2²⁰ × 32 (100,663,296 table numbers) the Engram step cost +184 ms (+21%) in phase 8, against ~27 ms estimated for gather, gradient and momentum alone. Most of it is full-table passes (gradient fill and scatter, norm, momentum, master, decay, working sync).
- **Semantics.** A row that is not looked up keeps moving: its momentum carries it `lr·mult·μᵏ·v` per step for many steps after its last lookup (at μ = 0.9, 90% of a gradient's total displacement lands on the following steps, whether or not they look the row up), and with table decay on it shrinks every step. POC-C trains at `engram_table_lr_multiplier` 100, so that unobserved drift is 100× the base LR's.

Measured lookup density (POC-C session log `dcm_log_20261204-204131.txt`, trainer step 1, a real batch of 4096): 262,144 lookups per head, **77,067–77,222 distinct rows per head** (29.5% of lookups, 7.4% of the 1,048,576 rows).

## Goal

A training option that updates only the rows the batch looked up, with `dense` the default and **bit-identical to today** when selected (graph op for op, weights bit for bit on a deterministic step).

## Decisions (recommendation each; alternatives one line each)

### S1 — The parameter

**Recommendation:** `engram_table_update`, Int-coded enum like `negative_advantage_policy_loss`: `0` = `dense` (default), `1` = `touched_rows`. Swift: `enum EngramTableUpdate: Int { case dense = 0, touchedRows = 1 }`, one converter; key type `EngramTableUpdateParameter` (the `NegativeAdvantagePolicyLossParameter` precedent). Category Optimizer, beside the two existing table parameters. `absentValue: .preFeature(0)`: every run before the feature trained dense. **`liveTunable: false`** (S8): the mode decides which graph the trainer builds. No effect on a model without Engram.

- Alt: a Bool `engram_table_sparse_update` — closes the door on a third mode (S2 b/c) without a rename.
- Alt: a string-valued enum — the macro's existing Int enums are the precedent; no new `ValueKind`.

Full checklist (CLAUDE.md "Adding / removing / renaming a parameter"):

1. Declare with `absentValue: .preFeature(0)`; add to `allKeys`.
2. Singleton: stored property + `didSet` → `commitAssignment`, `init` read, `collectValues` / `applyOne`, snapshot accessor; `TrainerHyperparameters.engramTableUpdate` (S8 says how the trainer uses it).
3. `parameters.json`: present in `--show-default-parameters`; `--create-parameters-file` → edit → reload round-trips; a value other than 0/1 is refused (`[PARAM-REJECTED]` in the GUI, a refusal on the CLI).
4. Session: `SessionCheckpointState.engramTableUpdate: Int?` written by `withEngramTableSettings` (the one writer for the GUI and train-vs-UCI, widened by one argument); one `restore(EngramTableUpdateParameter.self, saved: rs.engramTableUpdate, into: \.engramTableUpdate)` line in `SessionParameterResume.applyGuiSession`.
5. `results.json`: `CliTrainingRecorder` hyperparameters `engram_table_update`; `engram.table_training.table_update` (`EngramRunTelemetry` / `EngramTableTraining`).
6. Runtime log: `[ENGRAM] config (run start …)` gains `table_update=dense|touched_rows` beside `lr_multiplier=` / `table_weight_decay=`; `EngramLogParsing` reads lines with and without it (without = not stated, never assumed). A trainer rebuilt for a mode change logs one `[PARAM]` line (S8).
7. UI: Optimizer tab of `TrainingSettingsPopover`, next to the two table controls: a two-segment picker "Dense / Touched rows" with help text, binding + validation in `TrainingSettingsPopoverModel`; note "applies at the next start".
8. Live tunability: none (S8).
9. Not a rename. Also: rewrite the two existing descriptions, which become wrong or incomplete — `engram_table_lr_multiplier` says "A table row moves only on the steps whose batch looks it up" (false under dense: momentum moves it), `engram_table_weight_decay`'s rationale ("decay shrinks every row on every step") holds only under dense.

Lineage: the snapshot carries the key automatically; GUI edits are journalled in `configuration.parameter_changes` by the commit hook. **No `LineageRecord.currentSchema` bump** (precedent of the two table keys: an added key that changes nothing on a model without tables; older builds refuse every Engram model at format v13 before reading a snapshot).

### S2 — Untouched rows: no table momentum (OWNER DECISION 2026-12-04)

**Decision (owner, 2026-12-04): under `touched_rows` the tables use no momentum.** On a step whose batch looks row r up: `w_r ← w_r − η_t·m·clip_t·g_r − η_t·m·d_t·w_r` (decay term only when table decay is on). On any other step row r is untouched, bit for bit. No momentum means nothing is stored for a row between lookups, there is no delayed burst when a rare row is next seen, and the result is exactly the dense update at μ = 0 (the plan's bit-equality test becomes the definition, not a special case). The tables carry **no velocity variable** in `touched_rows` (128 MiB of fp32 per head-set at 3 × 2²⁰ × 32 saved); trainer files of a `touched_rows` run hold no `opt.<table>.velocity` tensors, and a mode change across a resume handles their presence or absence explicitly (S9). Every other tensor keeps momentum as today.

Rejected: (a) frozen momentum (stale velocity delivered in a burst at the next lookup — large at multiplier 100); (b) momentum catch-up (per-row last-step counter in every trainer file, and still not dense-equivalent).

**Effective step size:** with μ = 0.9 a gradient's total displacement is ≈ η·g/(1−μ) = 10·η·g; without momentum it is η·g. So `touched_rows` at multiplier m moves a looked-up row ≈ 10× less (in total) than dense at the same m. POC-D therefore runs at multiplier 100 (the parameter's maximum; owner chose 100 for POC-C and thought it might be high): a gentler table learning rate than POC-C's effective one. Raising the parameter's range is a separate owner decision if 100 proves too slow.

**Weight decay, table decay on:** a row decays only when looked up, by `(1 − η·m·d)` per lookup — decay proportional to lookup frequency (an L2 weighted by frequency). Rare rows keep what they learned, which removes the reason table decay defaults to off; the default stays off (no change without evidence). The decay description says so (S1 item 9).

**Gradient clipping:** unchanged rule (owner decision E7: tables are in the global norm). The tables' Σg² is summed over the per-row gradient of the looked-up rows, the same non-zero values the dense gradient holds, so the norm is the same quantity; only the reduction order differs (last-bit). The relative gradient cap, `gNorm`, `gNormMax`, near-miss crash dumps and `grad_share` keep their meaning.

**Other optimizer settings, unchanged meaning:** `engram_table_lr_multiplier` 0 freezes the tables; a promotion's `rewindToArenaStart` and `resetVelocitiesToZero` act on whole tensors (of the velocities that exist) as today.

**As built — table momentum is its own switch (owner request 2026-12-05).** `engram_table_momentum` (Bool, default on, not live) turns table momentum off in either mode: off, the tables keep no velocity variable and step by `η·m·clip·g` (+ decay). `touched_rows` with it on is refused by name at every entry point (`EngramTableOptimizer`), never silently overridden. `dense` + momentum off equals `touched_rows` bit for bit with table decay off while the clip does not bind (tested; a binding clip's scale comes from norms reduced in different orders and can differ in its last bits); with decay on, dense also decays rows no step looked up.

### S3 — Where the per-row gradient comes from

**Recommendation: leave the network's forward graph unchanged; the trainer forms the compact gradient.** The network exposes each head's gathered rows (`EngramBranchTensors.headRows`, `[batch·64, width]`, the existing `gatherRows` outputs). In `touched_rows` mode the trainer's `graph.gradients(of:with:)` list holds those row tensors instead of the table variables, giving `dRows` — one row per lookup, no accumulation. The per-unique-row gradient is then MPSGraph's own gather gradient applied to a compact proxy: `proxy = gather(table, U)` (`[P, width]`, S4), `L′ = Σ(gather(proxy, slots) ⊙ dRows)`, `dU = ∂L′/∂proxy` — the same op, in the table's dtype, accumulating the same duplicates in the same lookup order as the dense gradient does today, but into P rows instead of all rows.

Why: no change to any network entry point (inference, value baseline, batch stats, analysis taps, KL probe, dummy feeds); duplicate accumulation identical in kind to dense, so the μ = 0 equality test (V2) and R1's repeatability carry over if phase 0 confirms; no dense `[rows, width]` gradient, no zero-fill, no full-table norm pass.

- (A) Keep the dense table gradient and gather its looked-up rows: smallest change, but keeps the full-table gradient fill, scatter and norm pass every step.
- (B) A two-stage gather inside the network (`gather(gather(table, U), slots)`): every training-network entry point would need the compact feeds.
- (C) An explicit fp32 scatter-add of `dRows` by slot: more precise than a bf16 gather gradient, but differs from dense by design and fp32 scatter-add is not bit-repeatable (R1).

Phase 0 decides between this and (A) on two facts: gradients with respect to an intermediate tensor work and are exact, and `dU` equals `gather(denseGradient, U)` bit for bit (bf16 and fp32 tables, duplicate-heavy batches).

### S4 — Static shapes, unique rows, padding

The training executable is compiled per batch size with fixed feed shapes (`trainingExecutable(batchSize:)`), so the unique-row count cannot vary per step in the graph.

**Recommendation:**

- Per head, P = min(rows, batch × 64) slots (262,144 at batch 4096, 2²⁰ rows: 25% of the table; the measured unique count is ~77,000). Static per batch size, so a step's cost never depends on its data and the random-data benchmark measures the real cost.
- Computed on the CPU in phase 1 of the step (trainer queue, right after `EngramIndexer.computeIndices`, from the `[Int32]` indices the step already holds), by one new pure type `Engram/EngramTouchedRows.swift`: per head, `U` = the distinct rows in ascending order (deterministic, cache-friendly scatter), `slots` = each lookup's position in `U` (in the gather's flattened order: position-major, square-minor, the head's plane of `[batch, totalHeads, 8, 8]`), and the count n (1 ≤ n ≤ P). Method: mark a per-head bitset (reused, 128 KiB at 2²⁰), walk set bits in order writing slot numbers into a reused row→slot `[Int32]` (4 MiB at 2²⁰), map lookups through it; heads in parallel (`DispatchQueue.concurrentPerform`, never inside a `Task`). Out-of-range index or a wrong array length throws a named error. Estimated 1–3 ms per batch of 4096 (the telemetry's bit marking of the same 786,432 indices is ≈ 1 ms); phase 2 measures it.
- **Padding by repeating the last real row:** slots n…P−1 of `U` hold `U[n−1]`, and the update gathers each slot's gradient through `src = min(slot, n−1)` (built in the graph from the fed n and a constant iota). Every padded slot therefore computes exactly the bits of slot n−1, so the duplicate scatter writes are identical and their order cannot matter; no row outside the unique set is ever written. Nothing is masked.
  - Alt: pad with distinct untouched rows and write their gathered old values back (needs a free-row scan, and a write of untouched rows).
  - Alt: an extra sentinel row in every table — changes the tensor shape, the file format and the architecture.
- Feeds per head: `U` Int32 `[P]`, `slots` Int32 `[batch·64]`, n Int32 `[1]` (≈ 2 MiB per head per step at batch 4096). They exist only in `touched_rows` training graphs; the random-data step derives them from its drawn indices with the same type.

### S5 — The update in the graph

Per head, in `touched_rows` mode (all optimizer math fp32, every cast keyed on the variable's own dtype as today):

As built (S2: no table momentum, so no velocity term):

```
g      = cast32(gather(dU, src)) · clipScale          [P, W]
w_old  = gather(optWeight, U)                          (fp32 master, or the table itself under fp32)
Δw     = η·m·g (+ η·m·(w_old·d) when table decay is on)
w_new  = w_old − Δw
optWeight ← scatterWithData(optWeight, U, w_new, .set)
working   ← scatterWithData(working,   U, cast(w_new), .set)   (bf16 tables; S6)
```

The per-element operation sequence is dense's at μ = 0 (`μ·v_old + g` is then exactly `g`), so a looked-up row's new values equal dense's whenever its gradient and clip scale are equal (V2, bit for bit). Op: `scatterWithData` along axis 0, mode `.set` (phase 0: `scatterNDWithData` equally correct; whether the assign copies the variable was not separable from the allocation numbers).

### S6 — The working-copy sync

Today's default (`splitWorkingWeightSync`, the macOS-27 fused dual-write stomp workaround) re-derives every working weight in a separate pass after the update, a full-table cast per step.

**Recommendation:** in `touched_rows` mode the tables' entries of that separate pass become `working ← scatterSet(working, U, cast(gather(master, U)))`, fed the step's `U` (the pass keeps its own command buffer, the property the workaround depends on); non-table entries unchanged. Under the fused path (`splitWorkingWeightSync = false`) the scatter goes into the training executable as the cast assign does today.

- Alt: keep the full-table cast in the split pass — correct and simplest, one full-table read+write per step left in; the fallback if phase 0 finds the compact pass misbehaves.

### S7 — Size and time estimates (batch 4096, 3 heads × 2²⁰ rows, bf16 model)

| | width 4 (POC) | width 32 (phase 8) |
|---|---|---|
| table numbers | 12,582,912 | 100,663,296 |
| compact numbers (3 × P × W) | 3,145,728 (25%) | 25,165,824 (25%) |
| persistent state, either mode (working 2 + master 4 + velocity 4 B) | 120 MiB | 960 MiB |
| one fp32 full-table tensor / one compact tensor | 48 / 12 MiB | 384 / 96 MiB |
| per-step transient, upper bound if nothing fuses: dense ~8 full-table fp32 equivalents | ~384 MiB | ~3 GiB |
| same, touched ~11 compact fp32 equivalents | ~132 MiB | ~1.0 GiB |
| extra if the scatter assign copies the variable (phase 0) | up to 120 MiB | up to 960 MiB, ≈ 1.9 GiB moved per step (≈ 4 ms of bandwidth) |
| feeds per step | 6 MiB | 6 MiB |
| CPU scratch (bitset + row→slot map, resident) | 12.4 MiB | 12.4 MiB |

Measured for scale: the dense W = 32 training executable's first run allocates +1,129 MiB over plain without the `[DYNAMICS]` region and +2,413 MiB with it (MPSGraph fuses much of the upper bound).

Time: every per-step table pass shrinks from 3·R·W to 3·P·W elements, a factor 4 at these sizes, independent of width; the dense gradient fill and its norm pass go entirely. **Expectation, to be measured:** at W = 32 most of the ~150 ms of full-table work goes, leaving the Engram overhead at roughly +40–70 ms instead of +184 ms; at W = 4 the full-table work is 8× smaller to begin with and the saving may sit inside run-to-run noise — the reason to run W = 4 touched is the semantics (S2), not speed. Plus 1–3 ms of CPU per step (S4) and one full-table velocity read for `vNorm` (S9; ≈ 1 ms at W = 32).

### S8 — Liveness and how the trainer picks up the mode

**Recommendation:** the trainer graph is built for one mode; `dense` builds exactly today's ops (no extra placeholders, gradients or scatters — the bit-identity guarantee rests on this). The mode is a construction argument of `ChessTrainer` (and of its network-reset path); `TrainerHyperparameters.apply(to:)` throws if the in-force value differs from the built one (a missed rebuild is a code bug, never silently trained under the other mode). **As built:** `apply(to:)` does not touch the mode (the popover's live apply runs mid-run, where a setting edited for the next start legitimately differs); each start checks instead (`ChessTrainer.requireEngramTableOptimizer`), so a missed rebuild is a refused start. Owner decision 2026-12-04: this recommendation (not live; the GUI rebuilds at a start whose settings differ).

- CLI (`--replay-corpus`, `--train-vs-uci`, `--train-variant-benchmark`, the sharpness CLI (`App/SharpnessCLI.swift`) if its steps update weights): the trainer is built at run start with the parameters in force.
- GUI: the trainer outlives runs. At a Play-and-Train start (including a continue after Stop) whose setting differs from the trainer's built mode, the trainer is rebuilt in place: export weights + masters + velocity → `resetNetwork(.overwrittenByLoad)` with the new mode → load (an exact round trip, V9), logged `[PARAM] engram_table_update: trainer rebuilt dense -> touched_rows (Engram model)`. A plain model never rebuilds (the mode does not change its graph).
- The behavior fingerprint's recipe trainer stays `dense` (it measures build/OS/device behavior, not settings).

- Alt: build both modes' ops into the graph and recompile the executable on a change — no rebuild, but two autodiff subgraphs per Engram trainer and a dense graph that is no longer op-for-op today's.
- Alt: live switching mid-run — a segment would mix two optimizers, which no comparison can read.

### S9 — Observers and records

| Reader | Under `touched_rows` |
|---|---|
| `[STATS]` `vNorm` | As built: sums the velocities that exist; without table momentum the tables have none (no table read). |
| `[DYNAMICS]` per table | As built: `g` (Σg² over `dU`, the dense gradient's non-zero values) and `dww` (‖Δw‖ over real slots; whole-table ‖w_old‖ = Σw_new² read in the region − Σ_real w_new² + Σ_real w_old²) keep their meaning; **`v` and `cos` print `n/a`** (no velocity exists — never a 0). The `all` reading counts the tables' velocity as zero. Same for dense with momentum off. |
| `[ENGRAM] step` | Row usage comes from the indices (observer, unchanged; it keeps its own scan rather than sharing the training math's, probe isolation). `grad_share` unchanged (Σg² over tables / global). Row norms read from masters on step lines, unchanged. |
| Health rules 15–19 | Unchanged inputs and meaning; thresholds stay provisional. |
| `[LAYER-HEALTH]` | No table reads (BN, ReZero, SE FC1, value FC1); unchanged. |
| `[ENGRAM] config` | `table_update=` at run start (S1 item 6). `table_gradients=` stays as phase 0 measures for this mode. |
| Crash dumps | Weights and velocity exported whole, as today; the manifest's `[RUN]` line carries the parameter hash; add `engram_table_update` to the manifest for direct reading. |
| Trainer save / restore | As built: a trainer without table momentum writes no `opt.<table>.velocity`; the layout (`TrainerVelocityLayout`) is identified by a file's velocity names or an export's tensor count, any other set refused. |
| Exact resume | As built: `[RESUME] EXACT` reachable in every setting. A changed update mode or table momentum across a resume is a **parameter change, not a gap**: state converted (table velocity dropped, or started at zero) with a `[PARAM] engram table velocity: …` line, beside the usual parameter-difference lines. Reason: a step without table momentum is the step at zero table velocity, so zero is exactly that run's table momentum; dropped velocity is state the new setting never reads. |
| Lineage / `results.json` | Snapshot key; `configuration.parameter_changes`; `engram.table_training.table_update`; recorder hyperparameters. |
| Graft onto a trainer-state file | Branch tensors start with zero velocity in either mode; unchanged. |
| `--derive-model` precision changes | No optimizer state involved beyond copying; unchanged. |

### S10 — Determinism

Compact gathers, the ascending `U`, the identical-value padding writes and fixed reductions are deterministic. The only accumulation of duplicates is `dU`, the same MPSGraph gather gradient dense uses — so `touched_rows` should repeat exactly where dense does (R1: bf16 tables 20/20, fp32 0/19). **Recommendation:** phase 0 repeats R1's 20-run test for `touched_rows` (bf16 and fp32 tables) and the `[ENGRAM] config` `table_gradients=` field states the measured result per mode. Deterministic segmented sums (a CPU-sorted fixed-fanout reduction) are deferred: at batch 4096 their padded intermediates approach the dense table's size.

### S11 — What `touched_rows` does not change

Network architecture, format, presets, inference graphs, every evaluation entry point, the replay buffer, corpora, session and model file formats, `--describe-model`, Core ML / graph-audit refusals, the KL probe's and dropout's sequences (V13), plain models (V10).

### S12 — The learning comparison

**Recommendation: POC-D = POC-C with `engram_table_update: 1`** (b's graft file, R-mxrv's seed and parameters with `engram_table_lr_multiplier` 100, 40,000 steps, enumerated checkpoints, large-set probe every 1,000 steps), judged by R9's rule against POC-C, POC-B and R-mxrv (per-cycle means over each LR cycle's 10 checkpoints and the low-LR window; a difference counts at ≥ 30 pElo sustained over the four cycles), plus `--analyze-engram` row drift and row-norm percentiles at 10k / 20k / 40k. Starts only on the owner's go (GPU is scarce).

- Alt: POC-E = POC-B (multiplier 1) with `touched_rows` as well, to separate the mode from the multiplier — one more GPU run; only if POC-D is ambiguous.

## Phases

Each phase: implement → build (drews-xcode-mcp) → targeted tests for the classes touched → `/recheck` → independent review → commit → push. Full test suite only with the owner's go.

### Phase 0 — Feasibility spike (graph-level tests, no production change)

A test class `EngramSparseUpdateFeasibilityTests`: tiny-size checks ungated (they pin correctness), the 3 × 2²⁰ × {4, 32}, batch-4096 size and timing runs gated with `SlowTestGate`:

1. `graph.gradients(of:with:)` with respect to a gathered-rows intermediate returns `dRows` equal to the gradient a direct row-wise CPU computation gives.
2. `dU` through the compact proxy (S3) equals `gather(denseTableGradient, U)` bit for bit, bf16 and fp32 tables, on batches with heavy duplicates (one row hit by every lookup) and with none.
3. Scatter `.set` into a variable inside one compiled executable: correct rows written, all others bit-unchanged; padded duplicate writes of identical values deterministic; whether the assign is in place (`currentAllocatedSize` before/after first run, GPU ms vs a full copy).
4. A variable read inside the `[DYNAMICS]` `if` region after a scatter assign holds the assigned values (as measured for full assigns).
5. Repeatability: 20 runs of one touched step per table dtype (R1's protocol).
6. Prototype timing of the touched update vs the dense update at W = 4 and 32.

**Validation / exit:** a short report in this plan (numbers, which scatter op, in place or not, S3 or fallback (A), S6 compact or fallback). Stop and report if 1–3 fail.

### Phase 1 — The parameter (no graph change)

S1 checklist items 1–9 and the two rewritten descriptions; `TrainerHyperparameters` field; the trainer stores the value but builds dense only, and `apply` refuses `touched_rows` with an explicit error until phase 3 (no stub path that trains).

**Tests:** `EngramTrainingParameterTests` / `TrainerDeclaredDefaultsTests` / `TrainerHyperparametersTests` extended: default 0, range 0…1, out-of-range refused, `parameters.json` round trip, absent in an old snapshot → `.preFeature(0)` with its `[RESUME-DIFF]` reason, session save/restore, a GUI edit journalled in `parameter_changes`.

### Phase 2 — `EngramTouchedRows` (pure CPU)

**Tests (`EngramTouchedRowsTests`):** every lookup to one row (n = 1, P − 1 padding slots); all lookups distinct (n = P, no padding); a table with fewer rows than lookups (P = rows, n = rows); several heads and two branches with different row counts, head order matching the indexer's plane order; `U` ascending and unique; `U[slots[k]] == indices[k]` for every lookup; padding slots equal `U[n−1]`; out-of-range or negative index throws; wrong lengths throw; batch of 1 position; scratch reuse across batches leaves no stale slots (a row from batch k absent in batch k+1); identical output from repeated calls; a `measure` test at batch 4096 × 3 heads × 2²⁰ rows reporting ms.

### Phase 3 — Trainer graph and feeds

Mode as construction argument; `EngramBranchTensors.headRows`; the touched gradient list, `dU`, the S5 update, the S6 working sync, the tables' norm terms from `dU`, `vNorm` and `[DYNAMICS]` inputs per S9; feeds in `buildFeeds` for real batches and in the random-data step; the GUI rebuild at start (S8); CLI construction sites.

**Regression and correctness tests (`EngramSparseUpdateTests`):**

- **V1 Dense is today.** A `dense` Engram trainer and a plain trainer build no new placeholders, gradients or scatters (structural check of the training targets/feeds); a tiny fp32 Engram model's weights after 3 steps on fixed batches equal a golden hash recorded from the current build before this phase's code change (the test is shown to fail against a deliberately perturbed update first).
- **V2 μ = 0 equality.** μ = 0, decay off, multiplier 1, clip inactive (`gradClipMaxNorm` above any norm, so the scale is exactly 1): `touched_rows` and `dense` from the same state over 5 steps of the same batches give bit-identical masters and working tables on every row (if phase 0 shows `dU` bit-equal; otherwise exact on rows looked up once and within the measured bound on duplicated rows — the bound written into the test with its phase-0 reason). Velocity equal on each step's looked-up rows; on the others `touched_rows` keeps the previous value where dense writes 0.
- **V3 CPU reference, μ > 0.** A tiny model (two heads of 16 and 24 rows, width 3, fp32 and bf16 storage), μ = 0.9, multiplier 2.5, decay on and off, clip active on at least one step, 8 steps whose batches include: rows looked up every step, once then never, never, many times within one batch, and again after a gap of several steps (stale momentum applied). The test reads back each step's `dU` and checks the optimizer bit for bit against an independent CPU implementation of S2 with the same fp32 op order; separately checks `dU` against the CPU sum of read-back `dRows` (bit for bit in bf16 if phase 0 says so, else within its bound).
- **V4 Untouched rows are frozen:** masters, working copies and velocity of rows not looked up are bit-unchanged over all steps, decay on included.
- **V5 Padding never writes outside `U`:** rows ∉ `U` unchanged, the padded row's value equals the CPU reference, n = 1 and n = P cases.
- **V6 Norm and clip:** `gradGlobalNorm` within last-bit tolerance of dense's on the same step; with the clip active, table rows scaled by the same clip scale as every other trainable.
- **V7 `[DYNAMICS]`:** `TrainingDynamicsSampleTests` extended with the mode — every sum against masters and velocity read before and after the step, `cos` over the looked-up rows; a sampled and an unsampled step give identical weights.
- **V8 Save / resume:** a `touched_rows` run exported after step 3 and continued from the export equals the uninterrupted run at step 6 bit for bit (bf16 tables).
- **V9 Rebuild round trip:** export → rebuild in the other mode → load is bit-exact (weights, masters, velocity); `apply` with a mismatched mode throws.
- **V10 Plain model:** `touched_rows` on an architecture without Engram builds the same graph and steps the same weights as `dense`.
- **V12 Random-data step** (`--train-variant-benchmark` path) feeds the compact arrays and runs.
- **V13** KL-probe and dropout sequences unchanged under `touched_rows` (`DropoutRNGStateTests` pattern).

### Phase 4 — Logging, records, docs

`[ENGRAM] config` field and its parser, `results.json` fields, crash-dump manifest field, GUI rebuild `[PARAM]` line; `documentation/engram.md` (Training table, Limits "Dense updates", Measured cost after phase 5, the `cos` note), `documentation/training-health-alarms.md` only if a rule's reading changed (none expected), CLAUDE.md `[ENGRAM]` tag line, `ENGRAM_MEMORY_PLAN.md` pointer, CHANGELOG.

**Tests (V11):** `EngramLoggingTests` — config line with the field, old lines without it parse as not stated; recorder JSON has the key; `--replay-health-log` over an old log unchanged.

### Phase 5 — Validation runs (owner's go for GPU time)

1. **Identity replays (seeded, 300 steps).** On a quiet GPU (MPSGraph steps repeat bit for bit only there): `--replay-corpus 20260704-215145-op24Gp --start-model <R-mxrv seed model> --seed 7039237889981393104 --parameters <R-mxrv's file> --training-step-limit 300 --enumerate-checkpoints` with the last frozen build and with the new build (default `dense`): `[BATCH-HASH]` at 100 / 200 / 300 identical (hash and chain), step lines' losses identical, and the `-step300` files' tensor data byte-identical (headers differ by build and lineage; compare the tensor data sections with a small script). Repeat with the POC-B graft (Engram, bf16 tables, `dense`).
2. **Benchmark.** `--train-variant-benchmark --batch 4096 --seconds-per-variant 60` on R-mxrv's plain architecture, the POC architecture (W = 4) and the phase-8 architecture (W = 32), each Engram architecture timed `dense` then `touched_rows` (one trainer at a time), bracketed A/B/A by plain runs: median / p10 / p90 total and GPU ms, `[GPU-ALLOC]` compile and first run, `[MEM]` footprint; CPU ms of `EngramTouchedRows` from the step timing. Report against S7's estimates.
3. **Smoke run.** 500 corpus-replay steps of the POC-B graft in `touched_rows`, final save, `--resume-exact` for 100 steps → `[RESUME] EXACT`; `[ENGRAM] config … table_update=touched_rows`; no `[ALARM]`; row norms and `[DYNAMICS]` table values sane; a GUI start that rebuilds the trainer logs its `[PARAM]` line and trains.
4. **POC-D** (S12), owner's go.

## Done means

- Phases 0–4 tests pass (unit-test status reported per class); full suite with the owner's go.
- Identity replays byte-identical for a plain and a dense Engram model.
- Benchmark numbers recorded here and in `engram.md`, with the touched-rows saving stated against dense at both widths.
- Smoke run exact-resumes; docs and CLAUDE.md updated; POC-D queued for the owner.

## Risks

- **MPSGraph mechanics (main risk).** Whether gradients with respect to an intermediate are exact, whether the compact gather gradient matches dense bit for bit, and whether a scatter assign into a 128 MiB variable is in place. If the scatter copies the variable, the saving shrinks by ≈ 1.9 GiB of memory traffic per step at W = 32 (still far below today's full-table passes); if the gradient route fails, fallback (A) keeps the dense gradient. Phase 0 settles all three before any production code.
- **Learning behaviour.** Frozen momentum delivers stale velocity in bursts at a rare row's next lookup (at multiplier 100 those bursts are large). It may learn better (no unobserved drift) or worse; POC-D measures it, and the option stays off by default.
- **Hidden full-table passes.** Any remaining reader of the whole table per step (velocity norm, split working sync, a missed consumer) erodes the saving; the benchmark's GPU ms and a review of the compiled training targets catch them.
- **Bit-identity of `dense`.** Protected by building no new op in `dense` mode, V1 and the identity replays.

## Open questions for the owner

1. ~~S2~~ decided 2026-12-04: no table momentum under `touched_rows`.
2. ~~S8~~ decided 2026-12-04: not live; the GUI rebuilds the trainer at a start whose settings differ.
3. ~~S9~~ resolved by S2: tables print `v:n/a,cos:n/a`.
4. ~~S12~~ decided 2026-12-04: POC-D only, launched by the owner.

## As built (2026-12-05)

Phase 0 (`EngramSparseUpdateFeasibilityTests`, ungated; `EngramSparseUpdateFeasibilityAtScaleTests`, gated; macOS 27.2, M5 Max, GPU shared with POC-C):

- `dRows` (gradient with respect to the gathered rows): exact against a CPU computation (fp32).
- `dU` through the compact proxy equals `gather(denseGradient, U)` **bit for bit for bf16 tables** (one row hit by every lookup, all distinct, Engram-like duplicates), and for fp32 tables without duplicates; fp32 with heavy duplicates differs (unordered fp32 accumulation, R1). A direct `scatter(.add)` of `dRows` gave the same bits. **As built: the scatter-add** (`scatterWithData` onto zeros shaped from `U` at run time): in the training graph `U` has a dynamic shape (the slot count depends on the batch), and with it MPSGraph aborts building the proxy's gradient ("Couldn't get gradient Tensor for tensor of op : mps_gather", standalone probe 2026-12-05). Padding rows of `dU` are exactly zero.
- `scatterWithData` / `scatterNDWithData` `.set` in one run: exactly the unique rows written, every other row bit-unchanged, padded duplicates identical, repeatable (fp32, bf16; n = 1, 17, P).
- A variable read inside an `if` region after a scatter assign holds the assigned values.
- Repeatability (R1 protocol, 2²⁰ × 32, 262,144 lookups): bf16 touched step 19/19 identical; fp32 0/19.
- One table 2²⁰ × 32 bf16: dense 5.4–7.8 ms, touched 3.0 ms; width 4: dense 0.7–0.8, touched 0.9 ms. First-run allocation dense 786 MiB, touched 468 MiB. The per-table dense update is much smaller than phase 8's +184 ms for the whole Engram step, so the full-step saving is expected to be modest.

Built: `Training/EngramTableUpdate.swift` (`EngramTableUpdate`, `EngramTableOptimizer`, `TrainerVelocityLayout`), `Engram/EngramTouchedRows.swift`, the trainer's touched-rows graph, `rebuild(forEngramTableOptimizer:)`, parameters `engram_table_update` and `engram_table_momentum` (full checklist), `[ENGRAM] config` `table_update=` / `table_momentum=`, results.json and crash-dump fields, `--train-variant-benchmark --engram-table-update / --engram-table-momentum`, and (owner request 2026-12-05) Engram `value_init` `{"style": "normal", "std": s}`.

Departures from the text: no table velocity without table momentum (S2); compaction runs in `buildFeeds` on the trainer queue (the indices the step feeds) rather than phase 1; `apply(to:)` does not throw (S8); `vNorm` covers only existing velocities; the sharpness probe and the behavior fingerprint's recipe trainer always build dense with momentum. V1's golden-hash check was replaced by a structural check (dense builds no touched-rows input and a velocity per trainable) plus V2's dense-vs-dense control; the identity replay (phase 5 item 1) was not run (GPU shared).

### Phase 5 local validations (2026-12-05, build 2845, M5 Max; GPU shared with POC-C throughout, so absolute times are inflated)

`--train-variant-benchmark --batch 4096 --seconds-per-variant 60`, interleaved dense / touched_rows (momentum off) / dense per width, random data:

| architecture | mode | plain step median (p10–p90) ms | GPU median ms | step-line median ms | data prep ms | device alloc after first step | footprint |
|---|---|---|---|---|---|---|---|
| POC-B (W = 4, 14.4M params) | dense | 1200.3 (1152.6–1281.1) | 1158.3 | 1314.7 | 40.9 | +7,677 MiB | 8,686 MiB |
| | touched_rows | 1243.1 (1166.1–1321.1) | 1185.0 | 1269.6 | 56.5 | +7,640 MiB | 8,578 MiB |
| | dense | 1259.9 (1230.1–1319.0) | 1199.0 | 1193.2 | 60.7 | +7,677 MiB | 8,686 MiB |
| phase 8 (W = 32, 102.5M params) | dense | 1225.1 (1164.4–1326.5) | 1188.6 | 1388.1 | 36.3 | +9,263 MiB | 12,819 MiB |
| | touched_rows | 1260.6 (1183.9–1344.9) | 1205.2 | 1449.4 | 54.8 | +7,772 MiB | 10,557 MiB |
| | dense | 1222.4 (1164.8–1320.1) | 1184.3 | 1228.3 | 36.6 | +9,263 MiB | 12,819 MiB |

Reading: no step-time saving at either width under this contention (touched_rows is within the run-to-run spread, slightly slower: +~18 ms of CPU compaction in data prep at W = 32, GPU time unchanged within noise). The memory saving is real at W = 32: −1,491 MiB device allocation, −2,262 MiB footprint (no table velocity, no full-table gradient). The expectation in S7 (+40–70 ms instead of +184 ms) is not met; phase 0's per-table numbers (3–8 ms) already showed the full-table passes were a small part of the Engram step on this hardware. The case for touched_rows is the semantics (S2) and memory, not speed.

Smoke (build 2845): 300 corpus-replay steps from the POC-B graft with `engram_table_update` 1, `engram_table_momentum` false, multiplier 100, buffer 100,000 / 50,000: `[ENGRAM] config … table_update=touched_rows table_momentum=off`, no `[ALARM]`, finite losses; the final trainer file holds 59 velocity tensors and none for the three tables. `--resume-exact` from it for 100 steps: `[RESUME] EXACT`, trained to trainer step 400, no alarm. Not run: the identity replays (item 1; the GPU was shared) and a GUI start that rebuilds the trainer.
