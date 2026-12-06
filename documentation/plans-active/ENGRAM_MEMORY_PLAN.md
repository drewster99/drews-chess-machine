# Plan: Engram memory tables in the network

Status: **draft for owner review (2026-12-02; decisions and recheck 2026-12-03). Nothing here is built.** Implementation starts only on the owner's explicit go.

Background and sizing evidence: `documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md` (passes 1–6) and the write-up `documentation/artifacts/engram-table-sizing.html`. This plan is the "step 3" build that the frequency plan left for its own go, widened by the owner (2026-12-02) to full configurability.

## Goal

Add an optional, fully configurable Engram branch to the network: per board square, a pattern key is hashed into one row of each of several learned tables; the rows are joined, projected to the trunk's channels, gated by the trunk's own state, and added to the trunk after a chosen block. The first use is a 40,000-step corpus-replay test against R-mxrv (frequency plan, step 3). Everything the owner listed is configurable and stored with the model:

- which pattern (feature set) keys each branch; initially only `patch3x3_square` is supported, every other value is refused by `validate()` with a clear error (no stubs);
- the number of hash heads (tables), each head's row count (as row bits) and row width;
- the hash algorithm, seeded from the run's overall seed;
- the 64-bit bit-split layout: any number of heads with any row-bit lengths that fit, using more than one 64-bit hash word when one is not enough;
- where branches insert: after the stem or after any block, any number of branches;
- table initialisation, projection initialisation, gate style, storage precision;
- training treatment of the tables (learning-rate multiplier, weight decay), as training parameters.

Non-goals for this plan: a GUI builder (owner: later, separately), Core ML export of Engram models (refused with a clear error; separate phase), feature sets other than `patch3x3_square`, sparse (row-only) optimiser updates (only if the benchmark demands it, with its own go).

## Owner requirements (2026-12-02) and where each is met

| requirement | where |
|---|---|
| everything configurable: rows, feature set, width, number of hashes, hash algorithm | `EngramConfiguration` (data model), P1 |
| seeds and hashes derived from the overall seed | Seeds section; hash seed stored in the architecture, P1–P2 |
| variable-length bit-split indices, as many as fit | Hash layout section, P2 |
| logging | Logging section, P6 |
| defined in data (JSON / safetensors) | architecture JSON field `engram`, format v13, P1 |
| GUI builder later | Later work |
| insert after any block, on or off per block | `insertion` per branch; any number of branches, P1/P3 |
| don't break any app feature; all data types | Feature coverage table; P3–P5 |

## Data model (architecture, format v13)

A new optional field on `NetworkArchitecture`, JSON key `engram`. `null` (or, in files older than v13, absent) means no Engram. From v13 the key is required (null allowed), following the format rule that a current-version file missing a field is a load error. Encode/decode are hand-written like every other field; JSON keys are snake_case.

```
engram: {
  branches: [ EngramBranch, ... ]          // 1 or more
}

EngramBranch {
  name: String                 // tensor-name prefix, e.g. "engram0"; unique; [a-z0-9_]
  feature_set: enum            // "patch3x3_square" only (others refused by validate)
  insertion: enum              // "after_stem" | "after_block" + block_index (0-based index into expandedBlocks)
  placement: enum              // "after_output_norm" (only value at first; R2)
  hash: {
    algorithm: enum            // "splitmix64_bit_slice" (only value at first)
    seed: UInt64 (decimal string in JSON, like random_seed)
    heads: [ { rows: Int (power of two for bit slicing, ≤ 2³¹), width: Int (≥1) }, ... ]   // 1 or more (R6)
  }
  table_init: { style: "normal" | "zero", std: Float }          // std ignored for zero
  value_init: "zero" | "standard"                               // value projection W_V, 1×1 conv Σwidth → C
  key_init: "standard"                                          // key projection W_K, 1×1 conv Σwidth → C (He)
  gate: "key_value_dot" | "none"                                // α = σ(RMSNorm(h)·RMSNorm(k)/√C), or α = 1
  storage: "model_compute_dtype" | "fp32"                       // table variable dtype in the graph
}
```

Rules enforced by `validate()` (each with its own error case naming the branch):

- feature set supported; algorithm supported; names unique and well-formed;
- insertion index in range of `expandedBlocks`; at most one branch per insertion point (two branches at one point would need an ordering rule — refused for now, noted as later work);
- every head: rows a power of two from 2 to 2³¹ for `splitmix64_bit_slice` (indices are Int32 in MPSGraph), width ≥ 1;
- the bit layout fits (see Hash layout; always true by construction, checked anyway);
- parameter count with checked arithmetic, like the rest of the architecture.

Derived, not stored: the trunk channel count at the insertion point (from the block's output channels), the resolved bit layout (logged and shown by `--describe-model`), each table's tensor name and shape.

Why the seed lives in the architecture: the init seed recorded in a model file can be null (branches, derives, copies), and networks built `.overwrittenByLoad` (UCI, Lichess, probes, test-set evaluation) never see one. Every loader must rebuild the same rows from the file alone.

Format v13: `ArchitectureFormat.currentVersion = 13`, `engramRequiredFromVersion = 13`, older files resolve to `null`, recorded in the `[ARCH] legacy file` line like every other gated field. Two rules added after review (2026-12-03): an older carrier that states a non-null `engram` is refused (`FormatError.fieldNewerThanFormat`), because a v12 build ignores the unknown key and would build the plain network from the same file; and the v13 requirement follows the carrier's version in both tower forms (the uniform-tower keys lift the gates of fields older than block groups, not this one). Builds before v13 refuse every v13 file, including presets and `architecture.json`; that includes the frozen builds the experiment probe loops pin (see Tooling).

`architectureSummary` gets an Engram clause rendered only when enabled, so every existing preset's golden summary string stays byte-identical. `shortLabel` gets a `+ engram` marker only when enabled.

## Hash layout and seeds

Algorithm `splitmix64_bit_slice`:

- key: the feature set's 64-bit key for one square (for `patch3x3_square`: the 41-bit key `patch | square << 35` already defined by `EngramFeatureVariant.patch3x3Square`).
- word w (w = 0, 1, …): `DCMSplitMix64.mix(key ^ wordSeed(w))`, with `wordSeed(w) = childSeed(seed, "engram.hash.word/<w>")`, except that a branch whose seed is 0 uses `wordSeed(0) = 0`, so the layout reproduces the sixth pass's rows exactly (`EngramRowHash`), for parity tests and comparisons.
- heads are packed in order: head h takes the next `row_bits(h)` bits of the current word; when a head does not fit in the bits left, it starts at bit 0 of the next word. Row index = that bit field.
- the layout is deterministic, depends only on the head list, and is computed in one function (`EngramHashLayout`) used by the network, the capacity tool and the logs.

Examples: 3 × 21 bits → one word (63 of 64 bits). 4 × 16 → one word (64 bits). 2 × 22 + 1 × 21 → word 0 holds the two 22-bit heads (44 bits); the 21-bit head does not fit in the 20 bits left, so it takes bits 0–20 of word 1. 3 × 31 → heads 0 and 1 share word 0 (62 bits), head 2 takes word 1.

Seeds, all from the overall seed:

- Fresh corpus-replay / train-vs-UCI runs already derive the model init seed from the run's master seed (`freshModelInitSeed = childSeed(master, "init")`). The hash seed is `childSeed(initSeed, "engram/<branch name>/hash")`, written into the architecture when the model is created.
- `--new-model`, GUI Build Network and graft derive their init seed from the run's overall seed too (owner decision E11; see R7 for the CLI shape); the hash seed derives from the init seed the same way.
- Table initial values come from the existing per-tensor scheme, `childSeed(initSeed, "init/<tensor name>")`: adding tables cannot change any other tensor's initial values (verified: init is keyed by tensor name, not order).
- An architecture file or preset can state a seed explicitly; `0` means the unseeded sixth-pass layout.

## Graph

Per branch, built in `ChessNetwork` at its insertion point (after the stem, or right after `residualBlock` returns for block k, before the `block<k>_output` tap):

1. Input: a second placeholder `engram_indices`, Int32, shape `[B, totalHeads, 8, 8]` (all branches' heads, in branch then head order), in the encoder's square order (`row * 8 + col`, row 0 = the encoder's top row). Fed by every entry point (see Inputs).
2. For each head: slice its index plane, reshape to `[B·64]`, gather rows from table `[2^row_bits, width]` → `[B·64, width]`.
3. Concatenate heads → `[B·64, Σwidth]`, reshape/transpose to NCHW `[B, Σwidth, 8, 8]`, cast to the compute dtype.
4. Value and key projections: two 1×1 convolutions Σwidth → trunk channels C, built through `ChessNetwork.convolution` (so the fp32 weight-gradient workaround sees them), weights `<name>.value.weight` (zero init: the network starts exactly as the same network without Engram) and `<name>.key.weight` (He init).
5. Gate (`key_value_dot`, owner decision E3/E4, the paper's Eq. 4): per square, α = sigmoid(RMSNorm(h)·RMSNorm(k) / √C), with h the trunk's C numbers at that square. RMSNorm is built from existing `ForwardGraphOps` ops (multiply, mean, add, square root, divide); whether it gets learned scales is fixed in phase 3 (paper: plain RMSNorm). `none`: α = 1 and no key projection.
6. Add: `x = x + α · v`. In a pre-activation tower this is the un-normalised residual stream, the same place a block's output lands.

New `WeightKind.embeddingTable` (shape `[rows, width]`, torch layout identical, like `nn.Embedding.weight`). Every exhaustive switch on `WeightKind` gets a case (initialisation, safetensors layout transforms, graft, sharpness vector math). `weightTensorPlan()` lists, per branch, in build order: the tables, value weight, key weight. `shouldDecay` per table follows the training parameter (below); value and key weights decay like other convolutions.

Every forward op goes through `ForwardGraphOps`: add `gather` (and an Int32 placeholder) to it. The inference-graph recorder and the Core ML exporter do not support gather or a second, integer input yet: an Engram network refuses recording with an explicit `InferenceGraphRecorder` error naming the feature, and `--coreml-benchmark` / export / `GraphAudit` refuse an Engram model up front with the same message. Supporting them is its own later phase.

## Inputs: computing indices everywhere the network runs

Every evaluation and training path already hands `ChessNetwork` / `ChessTrainer` encoded fp32 planes, and planes 0–11 (the current position, side-to-move frame) are present in every encoding. So the indices are computed from the planes at the points where `board_input` is fed — one component, no caller changes, no replay-buffer, corpus or session format change.

`EngramIndexer` (one per network, built from its architecture): reads planes 0–11 of N positions, builds the 64 square codes with an off-board border, packs each square's key, hashes, writes `[N, totalHeads, 8, 8]` Int32. Hot-path rules: no per-position allocation (reused scratch), parallel over positions in chunks, throws a named error on a malformed plane value (two pieces on a square, a value other than 0/1) instead of trapping. All-zero dummy planes are valid (every square empty).

Entry points that get the index feed (from the surveys; each listed in the phase checklist):

- `ChessNetwork`: `evaluate(board:)` / `evaluateWithValueDistribution` / `evaluateValueDistribution` (single-position feeds), `evaluateBatched` (both forms; `BatchInputEntry` gains the Int32 array), `computeValueBaselineGPU`, `evaluateAnalysisTaps`, BN calibration, `exportWeights` / `loadWeights` / `dummyInferenceInputTensorData` dummy feeds.
- `ChessTrainer`: `buildFeeds` / `feedsForBatch` (real batches), `stageSyntheticFeeds` (random-data steps: benchmark, arch sweep), every dummy-feed site (about ten), the dropout RNG advance (check the indices don't reach it), the KL probe (picks up the step feeds).
- `GraphAudit` board feed and the graph-level test helpers that build feeds by hand.

Callers then work unchanged: self-play, arena, Play Game / human vs network, Forward Pass UI, candidate probe, Run Engine Diagnostics, `--uci`, Lichess bot, train-vs-UCI, corpus replay, test-set evaluation on save, `--probe-model`, Lichess probe watcher, eval-corpus, replay-buffer analyzer, numerics audit (dynamic taps), save verification.

## Training

Optimizer (momentum SGD with decoupled weight decay, dense) treats tables like any trainable, with two additions as training parameters:

- `engram_table_lr_multiplier` (default 1.0; range 0…100; live): a per-variable LR scale. Implementation: the update loop multiplies `lr` by a per-trainable constant (1 for every non-table trainable); fed as a scalar placeholder so it stays live without recompiling.
- `engram_table_weight_decay` (default off): whether tables decay. Dense decay shrinks rarely used rows every step, which is why the default is off.

Both: full 9-step parameter checklist (CLAUDE.md), `absentValue: .preFeature(<default>)` (a run without tables is unaffected by either), Optimizer tab in the training popover, `TrainerHyperparameters`, the parameter-count test (100 → 102), lineage snapshot (automatic).

Gradient clipping: tables are part of the global norm (one rule for all trainables). Their share of the norm is logged (below) so a table dominating the clip is visible.

Costs to measure before the 40,000-step run (`--train-variant-benchmark` with an Engram architecture): the dense table gradient (MPSGraph's gather gradient is a dense scatter-add), the dense momentum/decay update, fp32 master and velocity copies, and the six per-tensor `[DYNAMICS]` sums, each a full pass over 201M numbers per step. If the step time is unacceptable, options (each its own go): skip the per-step dynamics sums for tables (compute them on step lines only), or a row-sparse update (changes the optimiser's semantics: rows not looked up would stop drifting under momentum).

Memory (at the recommended 3 × 2²¹ × 32 = 201,326,592 table numbers; the E8 test size is half of every figure here): per network copy 768 MiB fp32 / 384 MiB bf16 for the variable, plus today's full-size per-variable load buffer allocated at network init (another copy). The trainer adds fp32 master, velocity, gradient. The GUI keeps up to five network copies (champion, trainer, candidate, arena champion, probe/test-set networks). Work item: make the per-variable load buffers transient (allocate at load, release after) at least for tables. Size guidance gets a table term: tables count fully toward the physical-memory refusal (training state), but not toward the batch-scaled "recommended / trains at batch N" thresholds, which model activation memory.

## Persistence

- Safetensors: tables are ordinary F32 tensors named `<branch>.table<h>.weight`; trainer files carry `opt.<name>.velocity` for them automatically. File sizes: model file ≈ 768 MiB + base; trainer file ≈ 2×.
- Whole-file in-memory read/write, SHA-256 over the data region, `verifyModelFile`'s re-read + scratch-network forward pass, and two test-set evaluations per session save (champion and trainer): all work as written, at real time and memory cost. Measure in the smoke run; log save timings.
- Disk: enumerated checkpoints every 1,000 steps (E9): about 768 MiB per trainer checkpoint at E8's size, about 30 GiB for the 40,000-step test.
- `--describe-model`: architecture JSON includes `engram` automatically; add the resolved hash layout and per-branch table bytes.
- Graft (`--derive-model --graft-to <arch with engram>`) is the way to add Engram to an already trained model: matching tensors copy, new tables init fresh, projection zero-init ⇒ identical outputs at the start. Hash seed from the graft's `--init-seed`. `--derive-model` operations stay layout-preserving (no Engram derive ops in v1).
- Resume: an architecture can't change across a resume; `BehaviorFingerprint` covers the Engram configuration (it is part of the architecture). No new resume gap: the seed lives in the architecture, the table velocity in the trainer file.
- Lineage: the two new parameters enter the parameter snapshot automatically. Check whether older builds misread a snapshot that carries them; bump `LineageRecord.currentSchema` if so (schema 5/6 precedent).
- Legacy `.dcmmodel`: untouched (no Engram in that format; `legacyTopologyVersion` and its hash never change).

## Logging

- `[ARCH] <event> | <summary>`: the Engram clause (branch, feature set, insertion, heads × rows × width, algorithm, seed).
- `[ENGRAM] config`: once per network build and at each run start, per branch: resolved bit layout (word, offset, bits per head), table shapes and bytes, storage dtype, gate and init settings, LR multiplier, decay.
- `[ENGRAM] step`: on the shared step-line cadence, per branch: fraction of each table's rows looked up since the previous line and since the run began (CPU bitsets over the indices already computed, 256 KiB per 2²¹-row head), mean / min / max gate value (one reduction added as a training-step target), projection weight norm, the tables' share of the global gradient norm.
- `[DYNAMICS]`: tables and branch weights appear automatically (named from the plan).
- `[GPU-ALLOC]`, `[MEM]`: table memory appears automatically.
- `[RUN]`: add `engram=off` or the short summary, so a run's provenance line says whether it had Engram.
- `results.json`: an `engram` block (configuration, final row-usage fractions, gate statistics).
- Run Engine Diagnostics: `[DIAG]` checks that indices for a known position match an independently computed reference, and that a zero-value-projection Engram network evaluates identically to its plain twin.

## Feature coverage (nothing may break)

| feature | Engram model | non-Engram model |
|---|---|---|
| corpus replay, train-vs-UCI, GUI Play-and-Train, `--train` | supported | unchanged |
| self-play, arena, promotion copies | supported (indices computed inside the network) | unchanged |
| Play Game, Forward Pass, candidate probe, diagnostics | supported | unchanged |
| `--uci`, Lichess bot | supported | unchanged |
| test sets on save, `--probe-model`, Lichess probes | supported | unchanged |
| save / load / verify / sessions / `--list-sessions` | supported | unchanged (written as v13) |
| `--new-model`, graft | supported | unchanged |
| `--derive-model` ops | layout-preserving ops only | unchanged |
| `--describe-model`, `dcm_arch.py`, `dcm_lineage.py` | supported | unchanged |
| `--analyze-numerics`, `--train-variant-benchmark`, KL probe, layer health | supported | unchanged |
| Core ML export / benchmark / parity, `GraphAudit` | refused with a clear error (later phase) | unchanged |
| GUI Build New Model | not offered yet (later) | unchanged |
| compute dtypes fp32 / bf16 / fp16, both policy tails | supported; tables follow `storage` | unchanged |

## Tooling and documentation

- `documentation/dashboards/tests/app_files.py`: add the v13 field handling to the fixture.
- Experiment loops pin frozen builds (e.g. R-mxrv's `tick.sh` uses `DCM-2701`); an Engram run's probe loop needs a frozen build at v13 or later. R-mxrv's own running process and probe build are unaffected (they read only v12 files).
- `scripts/dcm_coreml_export.py`: refuse an Engram graph with the same message as the app.
- New `documentation/engram.md` (design, configuration reference, examples, logs).
- CLAUDE.md: an "Engram branch" paragraph with the owner's decisions, the format v13 rule, and the "indices computed inside the network" rule.

## Phases

Each phase: implement → build (drews-xcode-mcp) → targeted tests for the classes touched → `/recheck` → commit → push. Full test suite only with the owner's go (standing rule), before the 40,000-step run.

0. **Feasibility spike (R1).** Graph-level test: gather from bf16/fp32 variables, gradients vs CPU reference, bit-for-bit repeatability, timing at E8 size and batch 4096. Stop and report if it fails.
1. **Data model and format v13.** `EngramConfiguration` types, Codable, `validate()`, parameter counting, size-guidance table term, summary / short label, `--describe-model` layout, presets untouched. Tests: round-trip, snake_case keys, v12 files read as no-Engram, v13 file without `engram` refused, every validation error, parameter count = plan element sum, golden summaries unchanged.
2. **Keys, hash, indexer.** `EngramHashLayout` (multi-word bit packing), seeded `splitmix64_bit_slice`, fast `EngramIndexer` from planes. Tests: seed 0 reproduces `EngramRowHash` rows; layout packing (fits, spills to the next word, 31-bit heads); indexer equals the analysis code's keys on corpus positions and on hand-built boards (edges, corners, black to move); malformed planes throw; determinism.
3. **Graph and inference.** `WeightKind.embeddingTable`, plan entries, `ForwardGraphOps.gather`, branch builder at every insertion point, index placeholder and feeds at every inference entry point, dummy feeds, recorder / Core ML / GraphAudit refusals. Tests: zero-value-projection Engram network equals its plain twin bit for bit (every insertion point, fp32 and bf16); gather picks the right rows; every evaluation entry point accepts an Engram model; plan/graph contract tests pass with Engram.
4. **Training.** Trainer feeds (real, synthetic, dummy), per-trainable LR scale, table decay flag, the two training parameters (full checklist), gate statistic target. Tests: finite-difference gradient check on a tiny table; LR multiplier and decay applied only to tables; one training step changes only looked-up rows' gradients (momentum aside); KL probe and dropout sequences unchanged for non-Engram models.
   - **Done (2026-12-03), as built:** the trainer feeds `engram_indices` in every feed (real batches: computed once per batch on the trainer queue and handed to both the value baseline and the step, R5; dummy feeds via `ChessNetwork.dummyInputFeeds`; the dropout advance and the KL probe take the step's own indices). The random-data step draws each index uniformly from its head's rows (random planes are not boards the indexer accepts); it measures the same gathers, gradients and dense update. The optimizer keys every cast on the variable's own dtype (fp32 tables in a bf16 model train; their masters, velocity and working sync follow), and tables are in the global gradient norm (E7). The two parameters are fed as scalar placeholders built only when the network has a table, so a plain network's training graph is unchanged. The table multiplier scales the tables' whole step, decay included (as a per-group LR does in decoupled SGD); table decay uses the shared `weight_decay` coefficient. Gate statistics (per branch: batch mean of α, mean of ‖α·v‖ / (‖h‖ + 1e-6)) are computed by every training step and read back on diagnostics steps into `TrainStepTiming.engramBranchStatistics`; logging them (`[ENGRAM] step`) and the health rules are phase 6. `LineageRecord.currentSchema` is not bumped (the precedent for added keys; schemas 5 and 6 were bumped for replaced keys): the two keys change nothing on a model without tables, and an older build refuses every Engram model (format v13) before reading its snapshot. Tests: `EngramTrainingTests`, `EngramTrainingParameterTests`.
5. **Persistence and memory.** Save / load / inspect / trainer velocity / sessions / verify / test-set evaluation / graft; transient load buffers. Tests: bit-exact round trips (model, trainer, session) with Engram; graft adds Engram with identical outputs; v12 files load unchanged.
   - **Done (2026-12-03), as built:** persistence needed no format change: tables are F32 safetensors tensors `<branch>.table<h>.weight` in every storage dtype (a bf16 table's values exactly), trainer files carry `opt.<table>.velocity`, and save (with `verifyModelFile`), load, sessions, `--list-sessions`, `--describe-model` (`engram_layout`), test-set evaluation on save and its memo, and graft all worked as phases 1–4 left them; phase 5 pins them with tests. **Hash seed:** `EngramHash.seed` stays required (no "unstated" value, no sentinel); every creation path (`--new-model`, Build Network, graft) keeps the seed the architecture states, 0 included; `EngramBranchHasher.branchSeed(initSeed:branchName:)` is for code that creates a branch itself (none yet: a later GUI builder, or phase 6a if the owner wants arch files without seeds — that would make the field optional in architecture files and required in model files). (Superseded by phase 6a: architecture files may now omit it; see 6a.) A graft target's stated seed therefore wins over its `--init-seed`, which draws the new tables. **Transient load buffers:** `VariableLoadStaging` — an Engram table's staging array for a weight load (`ChessNetwork`) and for the trainer's velocity and fp32-master restores is made for each load and released after it; every other variable keeps its resident array. Saves one table-sized copy per network and two fp32 ones per trainer (at the recommended size: 384 MiB per bf16 network, 2 × 768 MiB in the trainer). Tests: `EngramPersistenceTests` (the staging test failed with tables resident, 139,001,856 B held vs a 100,663,296 B limit, and passes with them per load).
6. **Logging, analyzer, health rules.** `[ENGRAM]` config and step lines, `[ARCH]` clause, `[RUN]` field, results.json block, diagnostics checks; `--analyze-engram`; the five health rules with their parameters.
   - **Part 1 done (2026-12-03), as built — logging and health rules:** `[ENGRAM] config` (one line per branch) at every Engram network build (`ChessNetwork` init, `network build training|inference`) and at every run start on all paths (`EngramRunTelemetry.beginRun`, beside `[RUN]`): trunk channels, each head's bit field (`rows x width @w<word>:<offset>+<bits>`), table sizes on disk and in the graph, init, gate, both epsilons, and at a run start the trainer's LR multiplier and decay; `table_gradients=` states R1 — `not_bit_repeatable` for fp32 tables (fp32 storage, or any fp32 model), `bit_repeatable` for bf16, `unmeasured` for fp16. `[ENGRAM] step` (one line per branch, after `[DYNAMICS]` on every step line, all paths, session log only): per head rows used in the window / since the run began (`EngramRowUsage` bitsets marked in the trainer's phase 1 from the indices it already computes; real-data steps only), distinct rows, out-of-table lookups; gate mean / std / fraction < 0.05 / > 0.95 and the contribution ratio, averaged over the window's diagnostics steps (the phase-4 reduction widened to five numbers per branch: three more small reductions over the `[B,1,8,8]` gate); the tables' share of the **squared** global gradient norm (from the per-tensor sums the optimizer already reports for `[DYNAMICS]`; no GPU work); and, read on step lines only, row-norm p50 / p99 / max and non-finite rows per head plus the value and key projections' norms (`ChessTrainer.readEngramTableState`: reductions built with the training graph but targeted by no training executable, run on the trainer queue between steps, from the fp32 masters under mixed precision; one vDSP sort per head). Not built from the live list: the "rows moved > 1% from their initial norm" fraction (needs a stored initial-norm copy per head; left to `--analyze-engram`). `[RUN]` gains `engram=off` / `engram=<n>[<branch>:<heads>]` (not on `--uci`'s launch line, which precedes any model). results.json gains `engram` (`enabled`, `configuration`, `table_training`, `latest` with per-head usage and norms and the gate statistics); `enabled: false` without Engram. The `[ARCH]`-style summary clause (phase 1) already prints wherever summaries print (`[REPLAY-ARCH]`, `[VS-UCI-ARCH]`, `[BUTTON] Build Network`, `[DERIVE]`). Health rules 15–19 (`Training/TrainingHealthEngramRules.swift`, provisional thresholds in `TrainingHealthThresholds.engram*`, `documentation/training-health-alarms.md`): `engram_memory_ignored` (gate < 0.02 or value norm < 1e-4 past the learning gate), `engram_memory_dominant` (contribution > 1.0, 3 evaluations / 100 steps), `engram_table_runaway` (max row norm ≥ 50 × std·√width warning; any non-finite critical; a zero-init table has no scale), `engram_gradient_dominance` (squared share > 0.5, 3 evaluations / 100 steps), `engram_index_anomaly` (critical: any out-of-table index, or distinct rows < ½·min(64, rows) — every position gives 64 distinct keys; warning: < 1% of min(lookups, rows)). They read only the step line's `EngramStepObservation` (a new evaluation tier, counted under `checkpoint=`), so they have no data — and never count as `nodata` or fire — on any other model; five `training_health_action_engram_*` parameters (full checklist; 102 → 107). Offline `--replay-health-log` does not parse `[ENGRAM]` lines (later). Tests: `EngramLoggingTests`, `EngramHealthRuleTests`.
   - **Part 2 done (2026-12-03), as built — snapshot analyzer and offline replay:** `--analyze-engram <files…> [--positions <n>] [--corpus <id or folder>] [--json-out <new file>]` (`App/EngramAnalyzerCLI.swift`; logic `Engram/EngramSnapshotAnalyzer.swift`, arithmetic `Engram/EngramSnapshotAnalysis.swift`; JSON schema in the command's doc comment). Every file is checked from its header first; a non-Engram file is refused (exit 141). Per branch and head: row norms (mean, p50/p90/p99/max); drift from the initial rows rebuilt exactly — `engramTableStoredValues(init seed, tensor name)` narrowed to the table's graph dtype (what the variable held and the fp32 masters were seeded from) — when the lineage records `rng.init_seed` under `dcm-init-1`, otherwise "initial values unrecorded" with the reason (no record, or a branch / derive / graft / copy, whose record has no init seed) and no drift: rows never moved (bit-identical), rows whose norm moved > 1% (a zero initial row: any non-zero norm), the distance distribution and the 20 farthest-moved rows. Collision picture from the position sample (indices from the network's own `EngramIndexer`, exact counts by sorting (row, key) pairs): rows touched, distinct patterns, colliding rows and their lookups, and for the farthest-moved and the 20 most-shared rows their top 5 patterns, decoded as centre square (mover's frame, named as if the mover were White) + 3×3 window. **Positions (choice):** the bundled test sets' 4,635 positions by default (fixed across files and runs; `--positions` caps, default 20,000, shortfall reported), or `--corpus`: one position per game at a seeded ply (`DCMRandom`, fixed seed), sealed shards in order — the corpus's first games. **Rank measure (choice):** singular values by one-sided Jacobi in Double (not LAPACK: `sgesdd_` is reachable from Swift only through the deprecated CLAPACK interface without a project-wide `ACCELERATE_NEW_LAPACK` flag, a warning per call); reported as the entropy effective rank (Roy & Vetterli) and the count above 1% of σmax, for W_V and W_K. **Gate:** the `<branch>_gate` analysis taps of an inference network loaded with the file's weights (`ChessNetwork.evaluateAnalysisTaps(…tapNames:)` added: reads back only the named taps), 512 positions per pass: mean, p10/p50/p90, fractions < 0.05 / > 0.95, by centre-square content (13 classes), by **phase = the replay buffer's material bucket** (non-pawn pieces incl. kings, `ReplayBufferAnalyzer.materialBuckets`; read from the planes, so the same for corpus and puzzle positions) and mean by square. **Ablation:** the test sets through `ModelTestSetEvaluator` normally and, per branch, with that branch's value projection zeroed in a copy of the weights loaded into a fresh inference network (no graph flag); deltas are memory off − normal (pElo only between two estimates). Several files: a trend table (one row per file and branch). Measured on a 280k-parameter model (two tables 4096×8 / 2048×8), 3,000 positions, Debug build: 70 s for two files, most of it the four test-set evaluations. `--replay-health-log` now replays rules 15–19: `[ENGRAM] config` and `[ENGRAM] step` lines are read by `Training/EngramLogParsing.swift` (the lines' one reader; the writer's gate keys and the initial-scale formula are shared, `EngramLog.gateClosedKey` / `EngramStepObservation.initialRowNormScales`); each step's branch lines are one evaluation, judged by the branch's latest config line, evaluated where the app evaluates them; numbers at printed precision, run row usage rebuilt from the printed fraction (no rule reads it). Tests: `EngramAnalyzerTests` (11).
   - **Review fixes (2026-12-03), batch A, as built:** Jacobi rotations are overflow-safe (`hypot`, √α·√β) and columns at or below max(m, n)·ε·‖A‖_F are deflated, so a rank-deficient projection converges (the rank-one 3×3 [[4,5,6],[8,10,12],[12,15,18]] used to spin to the sweep limit). Gate statistics skip non-finite α in every mean and fraction (counted; `null` where no finite value), so the JSON always serializes. The analyzer encodes, indexes and taps the sample one 512-position batch at a time and keeps only indices, keys, square codes, phases and α (never the planes: 1 GiB at 20,000 × 210 planes). The corpus sample draws from the named stream `analyzer.engram.position_sample` (`DCMStream.engramAnalyzerPositionSample`) under the fixed seed; the report records `sample_stream` and `rng_stream_derivation`. `[ENGRAM] step` lines print counts as integers (new `run:` distinct rows, `positions=` distinct positions, `+` at the cap) and measured values at round-trip precision; the reader validates the display fractions and refuses malformed values with file and line. `--replay-health-log` groups a step's lines by the run start's configured branches (other lines between them no longer split a group; an incomplete group is reported, not evaluated). Live telemetry: a batch's lookups are staged in phase 1 and counted when its update lands; the step line drains the window and reads the tables in one trainer-queue turn (`ChessTrainer.readEngramStepLineCut`); corpus replay and train-vs-UCI write a final `[ENGRAM] step` line before the final save when steps landed since the last one; `engram_index_anomaly`'s warning floor is 1% of min(rows, 64 × distinct positions) (piece-placement fingerprints, counted up to ⌈largest head's rows / 64⌉); critical runaway / out-of-table raises name the offending head; results.json writes a non-finite Engram value as `null` and lists its key in `non_finite`.
   - **Review fixes (2026-12-03), batch A follow-ups and batch B, as built:** `--replay-health-log` keeps a run start's config lines one set until that run's first `[ENGRAM] step` line or the next `[RUN]` line, so other loggers' lines between config lines no longer split it. The step-line reader refuses impossible counts (positions above lookups / 64, a head's distinct rows or oob above lookups, oob sums past `Int.max`) with file and line; the live key bound and the rule's oob total saturate instead of trapping. The config line prints `table_init` std at round-trip `Float` precision. Placement fingerprints now come from the indexer's own pass (`EngramIndexer.computeIndices(…placements:)`, 8 word mixes per position over the square codes it decodes anyway) and always travel with the staged batch, so a drain between staging and landing no longer drops them: measured at 4,096 positions (Debug, live training sharing the GPU) the indexer takes 37–46 ms alone and 47–53 ms with fingerprints, against 169–213 ms for the separate plane scan it replaced. The count helpers throw `sizeOverflow` instead of trapping, and the kernel and `EngramBranchHasher.rows(ofKey:)` share one word-mix and one row-extraction function. Value baseline (F1): a same-size `evaluateBatched` / `computeBatchStats` / `evaluateAnalysisTaps` on a network with a pending (committed, unverified) baseline now waits for it without taking it (`PendingValueBaseline`); the training step still verifies it. Measured before the fix: with a 2,048-position baseline pending, the next call's boards changed every baseline value in several of four tries per site. The trainer's own step never calls these entry points, and the GUI's legal-mass probes run on a separate inference network, so the training path is unchanged. `ChessTrainer.weightDecayC` is lock-guarded and read once per step for the weights' and the tables' decay feeds (`drawPenalty` likewise read once). bf16 equality tests (zero-W_V twin, graft) check each element against its own bf16 spacing (absolute below 1/16), with bounds about 1.8× the measured kernel-choice differences.
6a. **Seeds (E11, R7).** `--new-model --seed`, GUI init seed from the configured run seed, `--init-seed` as a logged override; tests that the same seed gives the same model.
   - **Done (2026-12-04), as built:** one rule, `ModelInitSeedChoice` (`Training/ModelInitSeedChoice.swift`): `derived(from: RunRandomSeed)` = `freshModelInitSeed` (`childSeed(master, "init")`), or `entered(seed)`. Corpus replay and train-vs-UCI fresh runs go through it (same init seed as before, bit-identical); `--new-model` and graft take `--seed <u64>` or `--init-seed <u64>` (`ModelInitSeedArguments`; both together refused: `--new-model` exit 79, derive exit 94; `--seed` with a same-layout derive refused, exit 94), and without either the configured `random_seed_mode` / `random_seed` through `RunRandomSeed.resolve` (mode 0 draws a run seed, logged — never an init seed drawn directly, as before E11). GUI Build Network: the Build New Model init-seed field when filled (entered, wins over a `--train --seed`), else the settings / `--seed`; the seed settings are never changed. Logs: `RunRandomSeed.parameterNotes`, then `init_seed=… (from run seed: seed=… mode=… derivation=v1)` or `(entered)` on `[NEW-MODEL]`, `[BUTTON] Build Network` / `[BUILD]`, `[DERIVE] graft`; `--new-model` now logs `[ARCH]` and a `[RUN] path=new_model` line, and its and the graft's `[RUN]` lines carry the run seed. **Recording (choice):** `ModelInitRecord.seedSource` → lineage `rng.init_seed_source` beside `init_seed`, which needed lineage **schema 7** (every key is required on decode; an older record reads the source as unrecorded). Rejected: run seeds in `run_seeds` (that field means "trained under", null exactly when untrained) and a bare `init_seed` without its source. Older builds refuse schema-7 files (as with every schema bump). Ancestry's `initialization` keeps seed and scheme only. A graft records it in its derivation arguments (`init_seed_origin` = `run_seed` / `entered`, `run_master_seed`, `run_seed_origin`, `run_seed_stream_derivation`), typed at the call (`ModelInitSeedSource`). **Hash seed (TRIAGE P5#1, choice):** `EngramHash.seed` is `EngramHashSeed` (`.stated(UInt64)` / `.derivedFromModelInitSeed`) rather than a separate unresolved architecture type, which would have changed every consumer of `NamedArchitecture`; the guarantee is enforced where it matters instead: only an architecture file's carrier (`NamedArchitecture`, `VersionedArchitectureFile`, via `DecodeFormat.forArchitectureFile()` / `EngramHashSeedRule`) may omit the key (null refused) and writes it back omitted; every creation path calls `NetworkArchitecture.resolvingEngramHashSeeds(initSeed:)` (`branchSeed(initSeed, name)`; a stated seed, 0 included, wins) before building — `NewModelCLI.mint`, Build Network, `GraftFreshTarget.build`, fresh replay / vs-UCI runs (no built-in preset has a branch yet), `--train-variant-benchmark --architecture` (its drawn init seed); `ChessNetwork` and `EngramBranchHasher` refuse an unresolved seed (`engramHashSeedNotResolved`), and the default (`.stated`) encoding refuses one, so no model file can be written without it; a model file without it is a load error. Summaries print the resolved seed (`[ARCH]`, `[NEW-MODEL]`, `[DERIVE]   architecture:`). Not tested end to end: the GUI Build Network path (its rule is `ModelInitSeedChoice.resolve`, tested). Tests: `EngramSeedTests` (14), written alongside the change rather than failing first; edits to existing tests forced by the types (`EngramHash.seed` comparisons, `ModelInitRecord(…seedSource:)`, graft `initSeedOrigin: .entered`).
   - **Review fixes (2026-12-04), as built:** (1) Build Network's run seed rides with the champion (`SessionController.builtChampionRunSeed`) and seeds its first Play-and-Train start (`freshRunSeed`), so a mode-0 build and its run draw one seed, not two; a change of champion origin (load, rebuild) drops it; continue-after-Stop and resume logic unchanged. (2) A graft that copies a source branch's table keeps the source's hash (`ModelDerivation.targetHashSeeds`): a left-out target seed takes the source branch's seed, a stated different one is refused (`copiedTableHashSeedDiffers`, naming branch and both seeds); tables from differently seeded source branches, another head, feature set, algorithm or head rows are refused too. (3) The legacy `.dcmmodel` writer requires the architecture to equal its preset exactly (`architectureNotLegacyPreset`); its shape-only hash never saw an Engram branch. (4) `--new-model` arguments are parsed once (`NewModelArguments`): any repeated flag or a value flag without a value is refused (exit 76). (5) The Build New Model seed field reads "from the run seed" (`BuildInitSeedEntry.derivedFromRunSeed`). Tests: 6 more in `EngramSeedTests`.
   - **Review fixes, second pass (2026-12-04):** the carried build seed is spent only when the start's lineage segment begins (`noteRunLineageBegan`), so a start that fails during network setup retries on the same seed; it is dropped when a weight replacement begins (`noteChampionWeightsReplaced`) and by a failed build or auto-build (which now clear `championOrigin`). A graft judges each copied head by its bit field (word, offset, width) instead of the whole row list, so a target that appends heads copies the earlier ones. `NewModelArguments` reads tokens left to right and refuses a stray value (`--seed 1 2`). Tests: 3 more in `EngramSeedTests` (failed-start retry and weight replacement through the controller's own Build Network; appended head / moved bit field through real grafts).
7. **Tooling and docs.** Dashboard fixture, exporter refusal, `documentation/engram.md`, CLAUDE.md, frozen build for the test's probe loop.
   - **Partly done (2026-12-04); open step: the frozen build (below), which must wait for the committed tree.** Built: `documentation/dashboards/tests/app_files.py` gains `engram_files()`: the tiny model's architecture with one branch (after block 0, heads 256×4 and 128×2, hash seed left out) minted by `--new-model` (init seeds 1, 1 again, 3), the plain tiny model grafted onto it, and the minted model grafted onto it (copying its tables); an explicit `DCM_BINARY` that is empty or does not run now fails the fixtures instead of skipping them. `test_engram_files.py` (10 tests) checks that a left-out hash seed is the same for the same init seed, differs for another, and is kept by a graft that copies the branch, that `dcm_arch.describe` returns the branch with its resolved seed, `engram_layout` and the `embeddingTable` weight plan, that the parameter count adds tables and projections, that the ReZero / site-activation readers are unchanged, that a v12 header stating `engram` surfaces the app's refusal, that `dcm_lineage` reads the schema-7 records (init seed source, the graft's `per_tensor_init`) and derives a run per file, and that `ckpt_inventory.scan` lists both files without error. The dashboard tracker needed no change: no Python reader counts parameters, summarises architectures or parses `[RUN]` / `[DYNAMICS]` / `[ENGRAM]` lines; `replay.py`'s tensor reader reads only BN and ReZero tensors; `safetensors_tensor_hash.py`, `safetensors_tensor_compare.py` and `ckpt_inventory.py` ran clean on an Engram file. `dcm_lineage.py`'s docstring now names schema 7. **Exporter (choice):** the app refuses an Engram model before writing a graph folder (`--export-inference-graph`, `--coreml-parity`, graph audit; verified), so `scripts/dcm_coreml_export.py` cannot meet an Engram graph and surfaces the app's reason (exit 2) — no second copy of the rule in Python (owner rule: no architecture knowledge in the script); pinned by `test_coreml_export.EngramRefusalTests` (`main()` and the script process: exit 2, the app's reason on stderr, nothing written). Not fixed: the fixtures' mint and graft processes leave their session logs in `~/Library/Logs/DrewsChessMachine/` — the app has no supported way to direct a command-line process's log (only an XCTest host's goes to a temporary folder; `HOME` does not move it), and adding one only for tests is a test-only production hook. New `documentation/engram.md` (outside-reader document, checked against the code); CLAUDE.md links it, adds an Engram architecture bullet (indices computed inside the network) and corrects the `[RUN]` field form. **Frozen build (open):** not made (it must come from the committed tree); the procedure is in `documentation/engram.md` "Running the experiment" — after phases 7 and 8 are committed: build the `DrewsChessMachine` scheme with drews-xcode-mcp (its Run action is Release), check `--version` (no `*`), `ditto` the Release bundle to `FrozenBuilds/DCM-<build>-<git8>.app` (refusing an existing path), verify with `--version`, `cmp` and `--describe-model` on an Engram file, commit the build stamp as "Build <N> (frozen as …)", and point the experiment's launch / tick / probe scripts at it.
8. **Benchmark and smoke run.** `--train-variant-benchmark` with and without Engram (step time, memory); a 500-step corpus-replay smoke run with the recommended configuration (save, resume-exact, probe). Report numbers; the 40,000-step run waits for the owner's go.
   - **Measured (2026-12-04), Release build 2813, `--version`: `git=93572ef0 branch=main configuration=Release` (no `*`), run from a copy of the bundle; M5 Max, 64 GiB, macOS 27.2.1. R-mxrv (frozen DCM-2701, ~550 ms/step alone) trained on the same GPU throughout, so every time below is under contention; the plain runs bracket the Engram run (A/B/A) to bound it.** Configuration: R-mxrv's architecture (5 × 3×3 @128, bf16, 1,788,975 parameters) plus one branch after block index 0, 3 × 2²⁰ × 32, table std 1/√32, `value_init: zero`, gate `key_value_dot`, storage `model_compute_dtype` (bf16): 102,476,847 parameters.
   - **Benchmark** (`--train-variant-benchmark --architecture <file> --batch 4096 --seconds-per-variant 60`, random data). Total step ms, median / p10 / p90 (GPU median):

     | step type | A1 plain | B Engram | A2 plain |
     |---|---|---|---|
     | plain | 865.6 / 829.1 / 912.0 (852.1) | 1051.1 / 1002.1 / 1116.1 (1012.9) | 868.4 / 821.6 / 995.4 (854.8) |
     | diagnostics | 868.4 / 819.3 / 944.4 (849.8) | 1051.0 / 1001.9 / 1095.9 (1013.2) | 881.8 / 829.7 / 959.1 (867.8) |
     | probe | 956.5 / 902.7 / 1000.5 (860.3) | 1124.4 / 1074.4 / 1213.0 (1010.4) | 968.1 / 889.6 / 1036.2 (873.7) |

     Engram adds **+184 ms per plain step (+21%)**, +159 ms of GPU time, against phase 0's estimate of ~27 ms (gather, gradient and momentum only): the dense masters, velocity, decay-free update and the per-tensor `[DYNAMICS]` sums over 100,663,296 numbers cost most of it (R11). Device allocation (MiB, `currentAllocatedSize`): before compile 164 → 1,634; training executable's first run +6,850 → +7,979 (`[GPU-ALLOC] training batch=4096`); after the plain window 7,011 → 9,615 (+2,604); KL probe +653 → +767; process footprint 7,487 → 11,937.
   - **Start model.** Graft of R-mxrv's seed model (`20261201-041023-20261201-3-MxRV-manual`) with `--seed 7039237889981393104` (R-mxrv's master seed): 5.0 s, 2.70 GiB peak resident, 390.9 MiB file; its embedded test-set results equal the seed's exactly (lichess-wide pElo 524.27, NLL 3.53986). A graft's lineage has no init seed, so `--analyze-engram` cannot measure drift on any of its descendants. **Better start for the 40,000-step run:** `--new-model --architecture <engram arch> --init-seed 17026497628901686051` (the seed model's recorded init seed) — measured: all 85 shared tensors byte-identical to the seed model (R10), the same test-set results, and `--analyze-engram` rebuilds the initial rows (drift measured: 100% never moved).
   - **Smoke run** (`--replay-corpus 20260704-215145-op24Gp --start-model <graft> --parameters <R-mxrv's file with replay_buffer_capacity 100000 / min 50000> --seed 7039237889981393104 --training-step-limit 500 --enumerate-checkpoints`): exit 0; 500 steps in 570.8 s of training, 1,093–1,267 ms per step line (R-mxrv's own step-500 line: 556.9 ms alone). `[GPU-ALLOC]` value baseline +511.7, training +8,362.0, KL probe +382.7, total 10,744.4 MiB. `[MEM]` start footprint 5.29 GB; at the end 13.73 GB footprint, GPU 10.97 GB, system pressure `warning` for 19 s before the final save, then `normal` (15.29 GB during the save). Final save: rolling file and `-step500` (781.9 MiB each, 819,856,362 B) in 9.8 s from the step line, including the verification network (batch-16 training graph, +1,320 MiB) and the test sets (924 ms). No `[ALARM]`; final `[HEALTH] check` active=none (`engram_memory_dominant` nodata 1).
   - **`[ENGRAM] step` at trainer step 500:** 13,107,200 lookups per 50-step window; each head used 58.1% of its rows in the window and 97.6% since the start (1,022,959 of 1,048,576), oob 0; gate mean 0.5065, std 0.2103, < 0.05 0.16%, > 0.95 0.10%; contrib 1.90e-4 (rising linearly from 5.4e-6 at step 50); value_norm 0.0245 (0 at the graft); key_norm 15.8747 → 15.8735; grad_share mean 1.5e-9, max 2.1e-9; row norms p50 / p99 / max 0.9896 / 1.292 / 1.664, unchanged since step 1. The tables barely train this early (R3: their gradient scales with W_V, here at warmup LR ≤ 0.001): between the graft and step 500 the fp32 masters changed in 3.6–3.8% of rows, by at most 1.2e-5 per row, none by > 1% of its norm. The smoke run therefore does not calibrate rules 15–19's thresholds; the 40,000-step run's first thousands of steps will.
   - **Exact resume** of `-step500` for 100 steps: `[RESUME] EXACT` (sampler, dropout, gradient-norm history restored); `-step600` and the rolling file written (save 6.9 s); `[ENGRAM] step` at 600: value_norm 0.0310, contrib 2.44e-4; the `run:` row-usage counter restarts with each process (74.4% at step 600). No alarms.
   - **Probes** (`--probe-model … --probe-set-file lichess_probes_large.json`, 90,378 positions, ~5 s each): graft 546.8 pElo / NLL 3.5516; step 500 515.2 / 7.0136; step 600 504.0 / 6.3699 (early training moves NLL fast; buffer capacity differs from R-mxrv's, so not comparable to its record). `--describe-model` on the final file: format 13, lineage schema 7, `trainer_step` 600, `engram_layout` present. `--analyze-engram` on steps 500 and 600 (5.9 s): drift unrecorded (graft); collisions in the test-set sample 8.2–11.1% of lookups; W_V effective rank 70.4 → 71.0 of 96; gate mean 0.501 in every centre class and phase; memory-off ablation Δ ≈ 0 (expected while W_V is tiny).
   - **Open for the owner:** (1) the +21% step cost before the 40,000-step run (R11 options: table `[DYNAMICS]` sums on step lines only, or a row-sparse update); (2) start from `--new-model --init-seed 17026497628901686051` instead of a graft, to keep drift analysis; (3) the 40,000-step run itself.
   - **Follow-ups (owner decisions 2026-12-04), as built (uncommitted at writing):** (1) `[DYNAMICS]` sums only on step-line steps, every layer: computed inside an MPSGraph `if` in the one training executable, fed per step (`ChessTrainer.buildTrainingDynamics`); the trainer samples fixed line steps itself and any step a line writer requests (`requestDynamicsSample`); CLI runners request every step that may write the next line (`TrainingStepLineSchedule.shouldSampleStep`) and keep deciding lines at the step's end (lines and results.json rows unchanged), the GUI requests 10 s before its time-based line; one drain per line feeds `[DYNAMICS]` and `grad_share` (`takeStepLineSample`). Measured: variables read inside an `if` region hold the step's assigned values (identity / control-dependency snapshots did not change that in the full graph), so the region reads the update's own operands computed before the assigns (μ·v_old, Δw; w_old = w_new + Δw) — no reconstruction (a first version inverted the update and divided by 1 − lr·d; review fix); cos is undefined at μ = 0. `[DYNAMICS]` now prints the sampled step's values (no `steps=`, no mean/max); `grad_share=share:<x>,step:<N>` (rule 18 judges it; old `mean:` form still read). Benchmark after the review fixes (build 2824, R-mxrv on the GPU; median ms): plain arch 854.1 then 860.0; Engram plain step 999.8, step-line step 1024.7 — the sums were not the Engram cost (phase 8: 1033–1109); Engram training executable first run +9,263 MiB (phase 8 +7,979; the region's pre-assignment operands are kept every step), plain +6,852 (unchanged). (2) Allocation audit: row-norm summary sorts the readback in place (was a 4 MiB copy per head per line); the rest left (see the change report). (3) `--analyze-engram` rebuilds a grafted lineage's drawn tables from the graft operation's seed (`EngramGraftedTables`), per table; copied / later-rewritten / later-precision-changed tables are unrecorded with the reason. (4a) `[ENGRAM] step` head field `run:` → `since_start:` (honest label; not persisted). (4b) The `[PARAM] dropoutRate applied … 0.1000` line came from the behavior fingerprint's recipe trainer (dropout 0.1 by design), not the run's graph; the line now names the trainer's queue and the recipe trainer's queue is labelled `BehaviorFingerprint.recipeTrainer`.
   - **Fork from a training checkpoint (owner decision 2026-12-04, replaces "a graft refuses a trainer-state file"), as built (uncommitted at writing):** `--derive-model --graft-to` takes a trainer-state file when the target is the source's architecture plus added Engram branches and nothing else (`ModelDerivation.engramBranchesAdded`; no `--graft-map`). Every copied tensor's fp32 master, BN statistics and velocity are carried bit-exact, the branch tensors are drawn as any graft draws them with zero velocity, and the source's clock, schedule, gradient-norm history and lineage record are carried (no new run; derivation entry `graft` with `trainer_state`). `--resume-exact` continues it as the run's next segment with the new `graft` gap (`--accept-inexact graft`); the fingerprint is computed for the pre-graft architecture (`TrainerStateCapture.graftedEngramBranches`, `ResumeGap.graftGaps`). The analyzer takes a carried graft over the run's own init seed for the tables it drew. Tests: `GraftTrainerStateTests` (8), `GraftTrainerStateResumeTests` (1, corpus replay: refusal without `graft`, then the same corpus position and sampler state as the plain exact resume after the same steps). End to end on R-mxrv's step-420,000 file (scratch outputs): `[RESUME] NOT EXACT: graft` only (build changed, fingerprint matches), `[RUN] … seg=4 (resume of <graft>, not exact: graft)`, trainer steps 420,001–420,300 with the LR R-mxrv's schedule feeds, and `[BATCH-HASH]` at 420,100 / 420,200 / 420,300 identical to R-mxrv's (hash and chain): the same batches. Rules: `documentation/deriving-models.md` "Grafting Engram onto a trainer-state file".

## Validation (done means)

- Every phase's tests pass; the full suite passes before the 40,000-step run (owner go).
- A non-Engram model built and trained on the new build matches the old build: identical weight plan, initial weights and `[BATCH-HASH]` chain, and identical losses for the first steps where MPSGraph is deterministic (quiet GPU, fp32) — proves nothing changed for existing models.
- A zero-value-projection Engram model's outputs equal its plain twin's at step 0, at every entry point.
- The smoke run saves, resumes exactly (`[RESUME] EXACT`), and probes; save timings and memory are logged and within the Mac's limits.
- `--describe-model` shows the layout; logs show `[ENGRAM] config` and step lines.

## Recheck findings (2026-12-03)

Problems and gaps found on rechecking the plan against the code and the decisions. Each has a resolution folded into the phases.

- **R1 MPSGraph gather gradient: support and determinism (highest risk).** The whole design assumes `graph.gradients` differentiates through a gather from a variable, in bf16 and fp32, and that the resulting scatter-add is affordable. A GPU scatter-add may also accumulate in a nondeterministic order, which would make two identical runs differ slightly (and weaken the "identical losses" validation and exact-resume weight equality). Resolution: a **phase 0 feasibility spike** before any app code: a standalone graph-level test that gathers from a bf16 and an fp32 variable, takes gradients, checks them against a CPU reference, runs the same step twice and compares bit for bit, and times it at the E8 size and batch 4096. If gradients are unsupported or nondeterministic, stop and bring options to the owner.
- **R1 result (phase 0, 2026-12-03, macOS 27.2, M5 Max, standalone plain-MPSGraph spike with the GPU shared by R-mxrv):**
  - Gradients through `gather(withUpdatesTensor:indicesTensor:axis:0)` from a variable work. Relative error vs a float64 scatter-add reference: fp32 2.3e-9; bf16 1.6e-3 (bf16 accumulation of up to thousands of duplicate rows).
  - Repeatability at the test size (2²⁰ × 32, 262,144 lookups, duplicate-heavy): **bf16 identical in 20 of 20 runs; fp32 differed in 19 of 19.** bf16 tables (E5) keep training steps repeatable; an fp32-stored table would not. The data model keeps `storage: fp32` but the `[ENGRAM] config` line and the resume report must state that fp32 tables make steps non-repeatable (to decide in phase 1: allow with that flag, or refuse).
  - Cost: one table's gather + gradient + dense fp32 momentum update: median 9.1 ms (4.1–14.9) per step. Three tables ≈ 27 ms on R-mxrv's ~560 ms step (~5%), before the `[DYNAMICS]` sums.
  - Pinned by `DrewsChessMachineTests/EngramGatherGradientFeasibilityTests.swift` (fp32 non-repeatability asserted as a bug map). The XCTest itself is not yet run in Xcode: the MCP test tool runs only the whole suite (a narrowed test plan was ignored; the started full run was stopped and the plan restored); the same code ran as a standalone script.
- **R2 Insertion relative to the block's output LayerNorm.** R-mxrv's blocks end in `output_norm: layer_norm` (per-square LayerNorm after the residual add), so "after block 1" means after that LayerNorm: the memory is added to a normalised stream feeding block 2, unnormalised. That is what E1 says and is the default; the value projection's zero init keeps step 0 identical. The data model reserves a placement field (`after_output_norm` now; `before_output_norm` later) so the other placement needs no format change. The live contribution ratio (below) shows whether the memory swamps the normalised stream.
- **R3 Gradient flow at step 0.** With v = 0, the gate's and the key's gradients are exactly 0 at step 0 (they scale with v), and so are the tables' (W_V = 0). Only W_V moves on the first step; tables, key and gate engage from step 1. Intended; a test pins it.
- **R4 Gate numerics in bf16.** RMSNorm of 128 numbers and a 128-term dot product in bf16 are coarse. The gate's norms and dot product run in fp32 (cast in, α cast back), at negligible cost (B × 64 × 128). An epsilon in each RMSNorm (stated in the config log) keeps α finite.
- **R5 Indices computed once per batch.** A training step evaluates the value baseline and then trains on the same boards; both need the indices. The trainer computes them once from the sampled planes and feeds both.
- **R6 Store row counts, not row bits.** The paper uses prime table sizes with a multiplicative-XOR hash; bit slicing needs powers of two. The data model stores `rows` per head; `splitmix64_bit_slice` validates that each is a power of two. A modulo-prime algorithm later is then a new enum case, not a format change.
- **R7 E11 on the CLI and GUI.** `--new-model` gains `--seed` (and the GUI uses the configured `random_seed` / `random_seed_mode`): init seed = `childSeed(master, "init")`, the master logged on `[RUN]`-style provenance and in the lineage record. `--init-seed` remains as an explicit, logged override (still reproducible); giving both `--seed` and `--init-seed` is refused. This changes how non-Engram models get their init seed in the GUI and `--new-model`, so it lands as its own small phase with its own tests.
- **R8 Size guidance at E8.** 100,663,296 table numbers make the model ~102M parameters, which today's guidance would call "likely too large". The table term (phase 1) is required before the test run can be created.
- **R9 Decision rule vs. probe noise.** Single checkpoints swing ±50–100 pElo, most at the LR peak. The comparison against R-mxrv (whose large and wide probes exist for every 1,000 steps from 1,000 to 40,000) uses per-cycle means over the 10 checkpoints of each LR cycle and the low-LR window (the trough checkpoint and the two either side); a win is ≥ +30 on those means, sustained over the four cycles.
- **R10 Same data and same base weights as R-mxrv.** The test uses R-mxrv's parameters file and run seed. Because initial values are keyed by tensor name, every non-Engram tensor starts identical to R-mxrv's. Checked at start: the shared tensors' initial-weight checksums equal R-mxrv's step-0 values (rebuilt from the same seed), and the `[BATCH-HASH]` chain matches R-mxrv's for the steps it logged. R-mxrv's first 40,000 steps ran on an older build, so loss curves may differ in later digits from GPU arithmetic even with identical inputs; the batch hashes prove the data is identical.
- **R11 Per-step cost of the dense table.** Momentum, master, decay and six `[DYNAMICS]` sums each touch all 100M table numbers every step. The phase 8 benchmark measures it; if needed, the dynamics sums for tables move to step lines only (an observability change, recorded as such).
- **R12 Health rules add parameters.** Each new health rule (below) gets its action parameter in the `training_health_*` family, so the parameter count rises by one per rule plus the two training parameters; the count test changes with the approved design, per the standing rule.
- **R13 Per-branch training treatment.** The LR multiplier and decay are global parameters now. The data model leaves room for optional per-branch overrides (absent = the global parameter) so several tables with different treatment need no format change.

## Telemetry: live lines and a snapshot analyzer

Two layers, both built: cheap live numbers that warn early, and a snapshot analyzer that costs training nothing and does the deep reading.

Live, on the shared step-line cadence (`[ENGRAM] step`), per branch:

- row usage: fraction of each head's rows looked up since the previous line and since the run began (CPU bitsets over indices already computed);
- gate α: mean, standard deviation, and the fractions below 0.05 and above 0.95 (training-step reduction targets over α);
- contribution ratio: mean over squares of ‖α·v‖ / ‖h‖ at the insertion point — how loud the memory is relative to the trunk;
- row norms per head: p50, p99 and max, plus the fraction of rows looked up at least once whose norm moved by more than 1% from its initial norm (one GPU reduction to a per-row norm vector, read back at step-line cadence only: 4 MiB per 2²⁰-row head);
- value and key projection weight norms;
- the tables' share of the global gradient norm.

Snapshot analyzer, a new app command `--analyze-engram <model files…> [--positions <n>] [--json-out <file>]` (logic in Swift like every other model tool; reads checkpoints the run already writes):

- per head: row-norm distribution, drift from the initial values (rebuilt exactly from the stored seeds), rows never moved, the most-changed rows;
- which patterns live in a row: for a sample of corpus positions, the patterns that map to each of the most-changed and most-shared rows, with their counts (collision picture);
- value projection: singular values (how many directions the memory actually writes into the trunk);
- gate on a fixed position set: α distribution by square, by centre-square piece, by game phase;
- memory-off ablation: the bundled test sets scored normally and with α·v forced to 0 — the pElo / NLL the model owes to its memory;
- across several checkpoints: one row per file, so the trend over a run is one command.

## Warning signs (health rules)

New `TrainingHealthEvaluator` rules, each with an action parameter defaulting to log, thresholds provisional until the smoke run measures normal values:

- `engram_memory_ignored`: gate mean below 0.02, or value projection norm still near 0, after a grace period (the branch never engaged);
- `engram_memory_dominant`: contribution ratio above 1.0 sustained (memory louder than the trunk);
- `engram_table_runaway`: max row norm above 50× its initial scale, or any non-finite table value;
- `engram_gradient_dominance`: tables above 50% of the global gradient norm for several lines (the clip throttling the trunk);
- `engram_index_anomaly`: row usage far outside its expected range for the batch size (an indexing or hashing bug: for example all lookups landing on a few rows).

## Configurability now and next

Already data, stored with the model and checked by `validate()`: feature set, insertion point and placement, heads with rows and width each, hash algorithm and seed, table / key / value init, gate style, table storage precision, any number of branches. Training treatment: global parameters now, per-branch overrides reserved (R13).

Extension points designed in so the next steps are additions, not rewrites:

- feature sets behind one protocol (key function over planes 0–11), each sized by the frequency tooling first;
- hash algorithms as enum cases with their own layout function (R6);
- placement enum (R2), several branches per insertion point and shared tables (later work);
- the GUI builder edits the same `EngramConfiguration` and calls the same `validate()`; no rule lives in the UI.

## Owner decisions (2026-12-03)

- **E1 Insertion point:** after block 1 (expanded block index 0).
- **E5 Table storage:** bf16 (the model's compute dtype for R-mxrv), fp32 masters in the trainer like every other tensor.
- **E7 Gradient clip:** tables are part of the global gradient norm and clip; their share is logged.
- **E8 Test size:** half the recommended size: 3 tables × 2²⁰ rows × 32 (100,663,296 numbers; 192 MiB in bf16). Known from the counting tests: 2²⁰ misses the all-patterns bar at 64M positions (0.019 bits lost).
- **E9 Checkpoints:** enumerated every 1,000 steps, as now (about 768 MiB per trainer checkpoint at E8's size, about 30 GiB for 40,000 steps; 457 GiB free on 2026-12-03).
- **E10 Core ML:** Engram models refused with a clear error for now.
- **E11 Seeds:** every seed derives from the run's overall seed, everywhere: `--new-model` and GUI Build Network change to derive their init seed from the configured run seed (`childSeed(master, "init")`, as corpus replay already does), so every model and run is reproducible.
- **E2 Table init:** normal, std = 1/√width (each row starts at about unit length), seeded per tensor by name from the init seed like every other tensor.
- **E3/E4 Projection and gate: the paper's key/value form.** Per square, the joined rows e (Σwidth numbers) go through two 1×1 projections to the trunk's C channels: key k = W_K·e (He init, like other convolutions) and value v = W_V·e (zero init, so the network starts identical to the plain one). Gate α = sigmoid(RMSNorm(h)·RMSNorm(k) / √C), with h the trunk's C numbers at that square; output trunk += α·v. Gate styles in the data model: `key_value_dot` (default) and `none` (trunk += v). The paper's short depthwise convolution over the token sequence has no direct board analogue and is left out (a 3×3 depthwise conv on v is a later option).
- **E6 Table weight decay:** owner indifferent; off (the paper's reported treatment of embedding parameters, and how biases are treated here). The `engram_table_weight_decay` parameter still allows it.

Paper reference for E3/E4 (arXiv 2601.07372 v1, section 2): k_t = W_K e_t, v_t = W_V e_t (Eq. 3); α_t = σ(RMSNorm(h_t)ᵀ RMSNorm(k_t) / √d) (Eq. 4); Y = SiLU(Conv1D(RMSNorm(Ṽ))) + Ṽ, H ← H + Y (Eq. 5). Initialisation and optimiser treatment are not in section 2 (reported in section 4.1; not yet read verbatim).

## Decisions asked on 2026-12-02 (answered: see Owner decisions above; kept for the record)

1. Insertion point for the first test: after the stem, or **after block 1 (index 0)**. (The frequency plan said after the stem; the sizing write-up says after block 1.)
2. Table init: **normal, std = 1/√width**, or zero (zero tables get no gradient until the projection moves, and with a zero projection nothing moves).
3. Projection init: **zero** (starts identical to the plain network).
4. Gate: **`sigmoid_per_square`, bias 0** (gate 0.5 at start), `sigmoid_per_channel`, or none.
5. Table storage: **follow the model's compute dtype** (bf16 for a bf16 model: half the memory), or always fp32.
6. LR multiplier: **1.0** to start; table weight decay **off**.
7. Global gradient clip **includes the tables** (one rule), with their share logged.
8. Size for the test: **3 heads × 2²¹ rows × 32** (or 2²⁰).
9. Checkpoint enumeration for the test: every 1,000 steps (30–60 GiB) or **an enumerate-every-N option, N = 5,000**.
10. Core ML export of Engram models: **refused for now**, later phase.
11. `--new-model` / GUI init seeds: keep explicit-or-drawn-and-logged (**today's behaviour**), or derive them from the configured run seed too.

## Multi-feature-set branch and joint keys (owner decisions 2026-12-05)

### Owner decisions

- **M1 One branch, several feature sets.** A branch keeps one insertion, one value projection W_V, one key projection W_K, one gate and one add into the trunk. It reads any number of feature sets; each set has its own hash heads. Per square the rows of every head of every set are gathered and joined into one vector e (Σwidth over all heads), then v = W_V·e, k = W_K·e, α as before, h + α·v. Not several branches, not several insertions.
- **M2 Two trainable joint keys**, the ones the frequency tool measured (`EngramJointKeys`): `patch3x3_pawn_window5x5` (3×3 patch + 5×5 pawn window at the same square) and `patch3x3_knight_squares` (3×3 patch + the 8 knight-jump squares at the same square).
- **M3 Seeds per feature set**, derived from the model init seed, the branch name and the feature set name; existing single-set branches derive exactly the seed they derive today.

### Data model (format v14)

A branch's `feature_set` and `hash` become one list, `feature_sets`, each entry a feature set with its own hash (algorithm, seed, heads):

```json
{"name": "engram0",
 "feature_sets": [
   {"feature_set": "patch3x3_square",
    "hash": {"algorithm": "splitmix64_bit_slice", "seed": "…", "heads": [{"rows": 1048576, "width": 4}, …]}},
   {"feature_set": "patch3x3_pawn_window5x5", "hash": {…}},
   {"feature_set": "patch3x3_knight_squares", "hash": {…}}],
 "insertion": {"point": "after_block", "block_index": 0}, "placement": "after_output_norm",
 "table_init": …, "value_init": …, "key_init": "standard", "gate": "key_value_dot", "storage": "model_compute_dtype"}
```

- `ArchitectureFormat.currentVersion = 14`, `engramFeatureSetsRequiredFromVersion = 14`. A v14 branch must state `feature_sets` (at least one entry) and must not state the branch-level `feature_set` / `hash` (`retiredField`). A v13 branch must state `feature_set` + `hash` and reads as a one-entry list (recorded on the `[ARCH] legacy file` line); a v13 carrier stating `feature_sets` is refused (`fieldNewerThanFormat`), like every newer field. The writer always writes the list. Old files stay readable, never rewritten. Builds before v14 refuse every v14 file (all of them: the version is the carrier's, so a plain model minted by this build is v14 too).
- Swift: `EngramBranch.featureSets: [EngramFeatureSetHash]` (`featureSet`, `hash: EngramHash`); `EngramBranch.heads` is every set's heads in set order (the global head order). The single-set initializer stays (one entry).
- `validate()`: at least one feature set per branch, each with at least one head (rows supported by its algorithm, width ≥ 1, bit layout computable), no feature set twice in one branch (its seed and keys would repeat).

### Keys

- `patch3x3_square`: unchanged, `EngramFeatureVariant.patch3x3Square` (`patch | square << 35`).
- Joint keys: the pair the frequency tool counted, `EngramJointKeys.components(of:codes:square:)` = (`EngramFeatureVariant.patch3x3` key — the patch **without** the square — and `EngramJointKeys.otherKey`: `EngramFeatureSet.pawnWindowKey` / `knightKey`). The tool gives each pair a dense ID; the network cannot (the ID depends on the stream), so the pair is folded into one 64-bit key: **key = SplitMix64(patch) XOR other**. SplitMix64 is a bijection on 64 bits, so two pairs with the same patch never collide (their others differ), and two pairs with different patches collide only when SplitMix64(p₁) XOR SplitMix64(p₂) equals o₁ XOR o₂ (o < 2⁵⁰ for the pawn window, < 2³¹ for knight squares): a 64-bit coincidence. The pair itself needs 85 / 66 bits, so no packing is exact. The branch then hashes the key like any other (`SplitMix64(key XOR wordSeed)`).
- **No square in the joint keys** (decision M-K1): they are the measured keys (0.728 / 0.750 held-out choice bits at 16M), and the branch's `patch3x3_square` set already carries the square. Adding it would multiply the distinct keys by up to 64 and spread each pattern's lookups over 64 rows, which the measurement never sized.
- One definition each: the indexer and the frequency tool both call `EngramJointKeys.components`; the trainable key is `EngramJointKeys.trainingKey(_:)`; `EngramBranchFeatureSet.key(_:square:)` is the one per-set key the indexer and tools read (the indexer keeps its flat inline form for `patch3x3_square`, pinned bit for bit by `EngramIndexerTests` as before).
- Health rule 19's per-position key floor: 64 for `patch3x3_square`; 1 for the joint keys (two squares can share one: empty windows far from any pawn), so only its coverage test applies to them.

### Seeds

`EngramBranchHasher.hashSeed(initSeed:branchName:featureSet:)`: `patch3x3_square` keeps `childSeed(initSeed, "engram/<branch>/hash")` (today's, so every existing single-set branch derives the same seed); any other set `childSeed(initSeed, "engram/<branch>/<feature set>/hash")`. Each set's words, bit layout and heads are its own (`EngramHashLayout` per set), so a set's heads slice that set's words exactly as a single-set branch's do. A stated seed (0 included) is always kept.

### Indices, graph, names

- `engram_indices` `[N, totalHeads, 8, 8]`: branches in order, then each branch's sets in order, then each set's heads.
- Graph: every head's rows gathered and concatenated in that order; W_V and W_K are `[C, Σwidth over every head of every set, 1, 1]`. A one-set branch builds op for op what it built before.
- Tensors: `<branch>.table<h>.weight` with h the branch-global head index (set order, then head order); a one-set branch's names are unchanged. Velocity `opt.<branch>.table<h>.weight.velocity` likewise.

### Everything else that follows

- `[ENGRAM] config`: a one-set branch's line is unchanged; a multi-set branch writes `feature_set=<a>+<b>+…`, `seed=<a>+<b>+…`, `words=<a>+<b>+…`, `heads=` every head in global order (word and offset within its own set's words) and `set_heads=<n_a>+<n_b>+…`. The parser reads both.
- `[ARCH]` summary: a one-set branch's clause is unchanged; a multi-set branch lists each set with its hash seed and heads.
- `[RUN]` `engram=`: a one-set branch unchanged; sets joined by `/`.
- `--describe-model` `engram_layout`: per branch `feature_sets` (feature set, algorithm, seed, words, first head, head count); per head `feature_set`; the branch-level `hash_algorithm` / `hash_seed` / `hash_word_count` stay for a one-set branch and are JSON null for a multi-set one.
- Graft: per (feature set, head): a copied table must come from a source head of the same feature set and algorithm with the same bit field; each target set's seed is settled from its own copied heads (left out → the source's; stated and different → refused).
- `--analyze-engram`: each head reports its feature set; the collision picture uses that set's keys; a joint key's patterns print as their 64-bit key in hex (the fold cannot be undone).
- Touched rows, `[DYNAMICS]`, telemetry, rules 15–18: per global head, unchanged.
- Core ML export and the graph audit still refuse Engram.

### Validation

- Keys: every set's key equals the frequency tool's component computation (`EngramJointKeys.components` + `trainingKey`) on random legal positions; the joint fold's bit definition pinned on hand values; determinism.
- Indexer: shape and order for a 3-set branch (plane `firstHead + h` = reference rows of set s, head h through `EngramBranchHasher`); a one-set branch's indices unchanged.
- `validate()` refusals: no feature sets, a set without heads, a duplicated set, unsupported rows / width in a set.
- Format: v13 single-set JSON and model file read as a one-entry list (logged), build and index identically to the same branch written as v14; v13 carrier stating `feature_sets` refused; v14 stating `feature_set` / `hash` refused; v14 round trip.
- Graph: a 3-set branch's e, W_V, W_K, gate shapes; forward pass equals a hand-computed reference on a tiny config.
- Training: one step moves every set's tables.
- Graft of a multi-set branch onto the step-0 plain tiny model; persistence round trip bit-exact; analyzer on a multi-set file.
- Existing Engram tests stay green (format-forced edits listed in the commit).

### Follow-up (2026-12-06, review of commit 34342673)

- **Flat joint keys in the indexer.** The indexer computes every key from its padded code grid, now with a 2-square off-board border (the widest window: the 5×5 pawn window, the knight jumps): no per-position allocation, no bounds tests, no shared tables on the worker threads, and the joint keys reuse the `patch3x3_square` key's patch (its low 35 bits). Pinned bit for bit to `EngramBranchFeatureSet.key` / `EngramJointKeys.components` + `trainingKey` on random boards with pieces on every edge, and the indices in other set orders, with and without a `patch3x3_square` set. Timing (batch 4096, 3 sets × 3 heads of 2²⁰, the indexer alone through a standalone harness of the app's sources (-O), this Mac with a training run live beside it, medians over 20 calls): 1.35–1.77 ms before, 0.67–0.73 ms after; one `patch3x3_square` set unchanged (0.26–0.40 ms both). Index checksums identical before and after for both configurations.
- **A v13 fixture from the build before v14.** `DrewsChessMachineTests/Resources/EngramV13/`: a tiny fp32 Engram model minted by the frozen DCM-2861-c700f54f (`--new-model`, init seed 1, from the architecture file beside it) and that build's `--analyze-engram --positions 512` JSON. `EngramMultiFeatureSetTests` checks that this build's analysis of the file reproduces it (collision pictures from the indices, gate α from the forward pass, both test sets with the branch on and off); the Python tests describe the same file.
- **Graft refusals by feature set:** a `--graft-map` moving a `patch3x3_square` table onto a joint set's head, and a target listing the sets in another order, are refused even with matching shapes and bit fields.

### Decisions made while implementing (noted for the owner)

- M-K1: joint keys without the square (above).
- M-K2: the fold is SplitMix64(patch) XOR other, not a 128-bit hash: the pair's collision probability is already 2⁻⁶⁴-scale and the branch hash mixes again.
- M-F1: each set carries its own `hash` object (algorithm, seed, heads), so a set's layout is exactly a v13 branch's; the algorithm is per set.
- M-F2: a duplicated feature set in one branch is refused.
- M-N1: `patch3x3_square` keeps the legacy seed name in any branch, so adding sets beside it never changes its rows; a graft that copies its tables keeps working.
- M-L1: a v13 Engram file's one-set read is recorded on the `[ARCH] legacy file` line, like every other version-gated reading.

## Later work (not in this plan)

- GUI builder section (Build New Model), diagram, editor validation.
- Core ML export: Int32 input, multiple inputs, gather op, exporter, parity.
- More feature sets (king zone) — sized with the frequency tooling first. (3×3 + pawn window and 3×3 + knight squares: done, "Multi-feature-set branch and joint keys".)
- Two branches at one insertion point; tables shared between branches.
- Other hash algorithms (each added as an enum case with its own tests).
- Row-sparse optimiser updates, if the benchmark calls for them. Plan (2026-12-04, draft for owner review): `documentation/plans-active/ENGRAM_SPARSE_TABLE_UPDATE_PLAN.md` (`engram_table_update`: `dense` | `touched_rows`).
