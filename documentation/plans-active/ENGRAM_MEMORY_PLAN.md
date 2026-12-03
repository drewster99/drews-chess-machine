# Plan: Engram memory tables in the network

Status: **draft for owner review (2026-12-02). Nothing here is built.** Implementation starts only on the owner's explicit go.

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
  hash: {
    algorithm: enum            // "splitmix64_bit_slice" (only value at first)
    seed: UInt64 (decimal string in JSON, like random_seed)
    heads: [ { row_bits: Int (1...31), width: Int (≥1) }, ... ]   // 1 or more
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
- every head 1 ≤ row_bits ≤ 31 (indices are Int32 in MPSGraph, so 2³¹ − 1 is the ceiling) and width ≥ 1;
- the bit layout fits (see Hash layout; always true by construction, checked anyway);
- parameter count with checked arithmetic, like the rest of the architecture.

Derived, not stored: the trunk channel count at the insertion point (from the block's output channels), the resolved bit layout (logged and shown by `--describe-model`), each table's tensor name and shape.

Why the seed lives in the architecture: the init seed recorded in a model file can be null (branches, derives, copies), and networks built `.overwrittenByLoad` (UCI, Lichess, probes, test-set evaluation) never see one. Every loader must rebuild the same rows from the file alone.

Format v13: `ArchitectureFormat.currentVersion = 13`, `engramRequiredFromVersion = 13`, older files resolve to `null`, recorded in the `[ARCH] legacy file` line like every other gated field. Builds before v13 refuse every v13 file, including presets and `architecture.json`; that includes the frozen builds the experiment probe loops pin (see Tooling).

`architectureSummary` gets an Engram clause rendered only when enabled, so every existing preset's golden summary string stays byte-identical. `shortLabel` gets a `+ engram` marker only when enabled.

## Hash layout and seeds

Algorithm `splitmix64_bit_slice`:

- key: the feature set's 64-bit key for one square (for `patch3x3_square`: the 41-bit key `patch | square << 35` already defined by `EngramFeatureVariant.patch3x3Square`).
- word w (w = 0, 1, …): `DCMSplitMix64.mix(key ^ wordSeed(w))`, with `wordSeed(w) = childSeed(seed, "engram.hash.word/<w>")`, except that a branch whose seed is 0 uses `wordSeed(0) = 0`, so the layout reproduces the sixth pass's rows exactly (`EngramRowHash`), for parity tests and comparisons.
- heads are packed in order: head h takes the next `row_bits(h)` bits of the current word; when a head does not fit in the bits left, it starts at bit 0 of the next word. Row index = that bit field.
- the layout is deterministic, depends only on the head list, and is computed in one function (`EngramHashLayout`) used by the network, the capacity tool and the logs.

Examples: 3 × 21 bits → one word (63 of 64 bits). 4 × 16 → one word (64 bits). 2 × 22 + 1 × 21 → word 0 holds the two 22-bit heads (44 bits); the 21-bit head does not fit in the 20 bits left, so it takes bits 0–20 of word 1. 3 × 31 → one head per word, three words.

Seeds, all from the overall seed:

- Fresh corpus-replay / train-vs-UCI runs already derive the model init seed from the run's master seed (`freshModelInitSeed = childSeed(master, "init")`). The hash seed is `childSeed(initSeed, "engram/<branch name>/hash")`, written into the architecture when the model is created.
- `--new-model`, GUI Build Network and graft take or draw an init seed today; the hash seed derives from that seed the same way, so it is reproducible from the logged init seed. (Making `--new-model` / GUI init seeds come from the overall seed is a separate question noted for the owner; today they are explicit or drawn and logged.)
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

Memory (3 × 2²¹ × 32 = 201,326,592 table numbers): per network copy 768 MiB fp32 / 384 MiB bf16 for the variable, plus today's full-size per-variable load buffer allocated at network init (another copy). The trainer adds fp32 master, velocity, gradient. The GUI keeps up to five network copies (champion, trainer, candidate, arena champion, probe/test-set networks). Work item: make the per-variable load buffers transient (allocate at load, release after) at least for tables. Size guidance gets a table term: tables count fully toward the physical-memory refusal (training state), but not toward the batch-scaled "recommended / trains at batch N" thresholds, which model activation memory.

## Persistence

- Safetensors: tables are ordinary F32 tensors named `<branch>.table<h>.weight`; trainer files carry `opt.<name>.velocity` for them automatically. File sizes: model file ≈ 768 MiB + base; trainer file ≈ 2×.
- Whole-file in-memory read/write, SHA-256 over the data region, `verifyModelFile`'s re-read + scratch-network forward pass, and two test-set evaluations per session save (champion and trainer): all work as written, at real time and memory cost. Measure in the smoke run; log save timings.
- Disk: enumerated checkpoints every 1,000 steps × 40 = 30–60 GiB for one test run. Decision needed: keep every 1,000, or an enumerate-every-N option.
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
- Run Engine Diagnostics: `[DIAG]` checks that indices for a known position match an independently computed reference, and that a zero-projection Engram network evaluates identically to its plain twin.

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

1. **Data model and format v13.** `EngramConfiguration` types, Codable, `validate()`, parameter counting, size-guidance table term, summary / short label, `--describe-model` layout, presets untouched. Tests: round-trip, snake_case keys, v12 files read as no-Engram, v13 file without `engram` refused, every validation error, parameter count = plan element sum, golden summaries unchanged.
2. **Keys, hash, indexer.** `EngramHashLayout` (multi-word bit packing), seeded `splitmix64_bit_slice`, fast `EngramIndexer` from planes. Tests: seed 0 reproduces `EngramRowHash` rows; layout packing (fits, spills to the next word, 31-bit heads); indexer equals the analysis code's keys on corpus positions and on hand-built boards (edges, corners, black to move); malformed planes throw; determinism.
3. **Graph and inference.** `WeightKind.embeddingTable`, plan entries, `ForwardGraphOps.gather`, branch builder at every insertion point, index placeholder and feeds at every inference entry point, dummy feeds, recorder / Core ML / GraphAudit refusals. Tests: zero-projection Engram network equals its plain twin bit for bit (every insertion point, fp32 and bf16); gather picks the right rows; every evaluation entry point accepts an Engram model; plan/graph contract tests pass with Engram.
4. **Training.** Trainer feeds (real, synthetic, dummy), per-trainable LR scale, table decay flag, the two training parameters (full checklist), gate statistic target. Tests: finite-difference gradient check on a tiny table; LR multiplier and decay applied only to tables; one training step changes only looked-up rows' gradients (momentum aside); KL probe and dropout sequences unchanged for non-Engram models.
5. **Persistence and memory.** Save / load / inspect / trainer velocity / sessions / verify / test-set evaluation / graft; transient load buffers. Tests: bit-exact round trips (model, trainer, session) with Engram; graft adds Engram with identical outputs; v12 files load unchanged.
6. **Logging.** `[ENGRAM]` lines, `[ARCH]` clause, `[RUN]` field, results.json block, diagnostics checks.
7. **Tooling and docs.** Dashboard fixture, exporter refusal, `documentation/engram.md`, CLAUDE.md, frozen build for the test's probe loop.
8. **Benchmark and smoke run.** `--train-variant-benchmark` with and without Engram (step time, memory); a 500-step corpus-replay smoke run with the recommended configuration (save, resume-exact, probe). Report numbers; the 40,000-step run waits for the owner's go.

## Validation (done means)

- Every phase's tests pass; the full suite passes before the 40,000-step run (owner go).
- A non-Engram model built and trained on the new build matches the old build: identical weight plan, initial weights and `[BATCH-HASH]` chain, and identical losses for the first steps where MPSGraph is deterministic (quiet GPU, fp32) — proves nothing changed for existing models.
- A zero-projection Engram model's outputs equal its plain twin's at step 0, at every entry point.
- The smoke run saves, resumes exactly (`[RESUME] EXACT`), and probes; save timings and memory are logged and within the Mac's limits.
- `--describe-model` shows the layout; logs show `[ENGRAM] config` and step lines.

## Owner decisions (2026-12-03)

- **E1 Insertion point:** after block 1 (expanded block index 0).
- **E5 Table storage:** bf16 (the model's compute dtype for R-mxrv), fp32 masters in the trainer like every other tensor.
- **E7 Gradient clip:** tables are part of the global gradient norm and clip; their share is logged.
- **E8 Test size:** half the recommended size: 3 tables × 2²⁰ rows × 32 (100,663,296 numbers; 192 MiB in bf16). Known from the counting tests: 2²⁰ misses the all-patterns bar at 64M positions (0.019 bits lost).
- **E9 Checkpoints:** enumerated every 1,000 steps, as now (about 768 MiB per trainer checkpoint at E8's size, about 30 GiB for 40,000 steps; 457 GiB free on 2026-12-03).
- **E10 Core ML:** Engram models refused with a clear error for now.
- **E11 Seeds:** every seed derives from the run's overall seed, everywhere: `--new-model` and GUI Build Network change to derive their init seed from the configured run seed (`childSeed(master, "init")`, as corpus replay already does), so every model and run is reproducible. - **E2 Table init:** normal, std = 1/√width (each row starts at about unit length), seeded per tensor by name from the init seed like every other tensor.
- **E3/E4 Projection and gate: the paper's key/value form.** Per square, the joined rows e (Σwidth numbers) go through two 1×1 projections to the trunk's C channels: key k = W_K·e (He init, like other convolutions) and value v = W_V·e (zero init, so the network starts identical to the plain one). Gate α = sigmoid(RMSNorm(h)·RMSNorm(k) / √C), with h the trunk's C numbers at that square; output trunk += α·v. Gate styles in the data model: `key_value_dot` (default) and `none` (trunk += v). The paper's short depthwise convolution over the token sequence has no direct board analogue and is left out (a 3×3 depthwise conv on v is a later option).
- **E6 Table weight decay:** owner indifferent; off (the paper's reported treatment of embedding parameters, and how biases are treated here). The `engram_table_weight_decay` parameter still allows it.

Paper reference for E3/E4 (arXiv 2601.07372 v1, section 2): k_t = W_K e_t, v_t = W_V e_t (Eq. 3); α_t = σ(RMSNorm(h_t)ᵀ RMSNorm(k_t) / √d) (Eq. 4); Y = SiLU(Conv1D(RMSNorm(Ṽ))) + Ṽ, H ← H + Y (Eq. 5). Initialisation and optimiser treatment are not in section 2 (reported in section 4.1; not yet read verbatim).

## Decisions needed from the owner (my picks in bold)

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

## Later work (not in this plan)

- GUI builder section (Build New Model), diagram, editor validation.
- Core ML export: Int32 input, multiple inputs, gather op, exporter, parity.
- More feature sets (king zone, 3×3 + pawn window, knight squares) — each sized with the frequency tooling first.
- Two branches at one insertion point; tables shared between branches.
- Other hash algorithms (each added as an enum case with its own tests).
- Row-sparse optimiser updates, if the benchmark calls for them.
