# Engram memory branches

An Engram branch gives the network a large, learned lookup memory: for every square of the board, the local pattern around that square picks one row from each of a few big tables, and what those rows hold is mixed into the network's own computation. The network learns both what to store in the rows and how much to trust them.

This document describes Engram as it is built in DrewsChessMachine (DCM). Design history, decisions and the phase record are in `documentation/plans-active/ENGRAM_MEMORY_PLAN.md`; the sizing study that chose the pattern and the table sizes is `documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`.

## Background

DCM plays chess with one forward pass and no search: a stack of convolutional residual blocks (the *trunk*) reads the encoded position and two heads produce move probabilities and a value estimate (a win / draw / loss distribution in current models; a scalar value head is also supported). Every piece of chess knowledge the network has must be stored in its dense weights: the convolutions, the heads' fully connected layers and the normalisation parameters.

Engram (after the "conditional memory" paper, arXiv 2601.07372) adds a second kind of storage: a hash table of learned vectors indexed by an exact pattern. A convolution has to *compute* "this exact pawn-and-king arrangement on g1–h2" from weights shared with every other arrangement; a table can simply hold a vector for it. Reading the table costs memory but little compute (one row read per square per head), so a network can hold many more parameters at almost the same forward-pass cost. Training is another matter: the optimizer still updates every table number on every step (see Training and Limits), so the tables are not free to train.

## Terms

| Term | Meaning |
|---|---|
| **trunk** | The residual stream the blocks read and write; at a square it holds C numbers (the channels at that point of the tower). |
| **branch** | One Engram memory: its tables, projections and gate, inserted at one point of the trunk. A model may have several branches, at different points. |
| **feature set** | The rule that turns a position into one 64-bit **key** per square. Built: `patch3x3_square`, and the joint keys `patch3x3_pawn_window5x5` and `patch3x3_knight_squares` (format v14), plus four directional ray keys (format v15). A branch reads one or more feature sets. |
| **head** | One hash table of a branch: `rows × width` learned numbers. Each feature set of a branch has one or more heads; each reads its own row for every key of its set. |
| **hash word** | A 64-bit SplitMix64 hash of the key. Each head's row index is a bit field of a word. |
| **joined rows** `e` | The rows a square's keys select in every head of every feature set, laid end to end (set order, then head order): Σwidth numbers. |
| **value / key projection** | Two 1×1 convolutions from Σwidth to C: value v = W_V·e, key k = W_K·e. |
| **gate** α | A number in (0, 1) per square: how much of v the trunk takes. |
| **contribution** | α·v, what the branch adds to the trunk. |

## How it works

For every position the network evaluates and every square of it:

```
planes 0–11 ──► square codes ──► key (41 bits) ──► SplitMix64 words ──► one row per head
                                                                            │
trunk h (C numbers) ◄── h + α·v ◄── gate α = σ(RMSNorm(h)·RMSNorm(k)/√C) ◄──┤ k = W_K·e
                                                       v = W_V·e ◄──────────┘ e = joined rows
```

1. **Key.** Each feature set of the branch gives one key per square (several sets: see "Several feature sets in one branch" below). `patch3x3_square` reads the 3×3 window around the square from the piece planes, in the side to move's frame. Each square is one of 14 codes: empty, the mover's P N B R Q K, the opponent's P N B R Q K, or off the board (window squares past an edge). The nine codes pack base 14 into 35 bits, and the square's own index (0–63) goes above them: `key = patch | square << 35`. Two identical windows on different squares are different keys. Code: `Engram/EngramFeatureKeys.swift` (`EngramSquareCodes`, `EngramFeatureVariant.patch3x3Square`).
2. **Hash.** Algorithm `splitmix64_bit_slice`: hash word w is `SplitMix64(key XOR wordSeed(w))`, with `wordSeed(w) = childSeed(seed, "engram.hash.word/<w>")`. Seed 0 is special: its word 0 is `SplitMix64(key)` exactly, the hash of the frequency study (`EngramRowHash`), so its collision numbers describe that branch. Code: `Engram/EngramBranchHasher.swift`.
3. **Bit layout.** Heads take consecutive bit fields of word 0, `log2(rows)` bits each; a head that does not fit in the bits left starts at bit 0 of the next word (a field never spans two words). Examples: 3 heads of 2²¹ rows use bits 0–20, 21–41, 42–62 of one word; 3 heads of 2³¹ rows need two words. Rows must therefore be powers of two, from 2 to 2³¹ (MPSGraph gathers with 32-bit indices). The layout depends only on the row counts. Code: `Engram/EngramHashLayout.swift`.
4. **Indices.** `EngramIndexer` (`Engram/EngramIndexer.swift`) computes every head's row for every square of a batch, as the Int32 network input `engram_indices` of shape `[batch, total heads, 8, 8]`. Callers never supply indices: they pass encoded planes as before, and the indices are computed from those planes where the planes are fed. `ChessNetwork`'s evaluation entry points compute them for each call (self-play, arena, Play Game, `--uci`, the Lichess bot, test-set evaluation and probes call them unchanged). The trainer computes a real batch's indices once and feeds the same array to that batch's value baseline and its training step. The random-data step of `--train-variant-benchmark` (whose random planes are not positions) draws each index uniformly from its head's rows instead. So no caller, replay buffer, corpus or session file changes. A plane value other than 0 or 1, or two pieces on one square, is an error, never a guess.
5. **Rows.** Each head's rows are gathered from its table, the heads' rows joined (Σwidth numbers per square), laid out NCHW `[batch, Σwidth, 8, 8]` so each square's rows sit where the trunk holds that square, and cast to the model's compute type.
6. **Projections and gate.** With gate `key_value_dot` (the paper's equation 4): α = sigmoid(RMSNorm(h) · RMSNorm(k) / √C), where h is the trunk's C numbers at that square and RMSNorm(t) = t / √(mean(t²) + 10⁻⁶) has no learned scale. The gate's norms and dot product run in fp32 whatever the model's precision. With gate `none`, α = 1 and there is no key projection.
7. **Add.** The trunk becomes h + α·v at the branch's insertion point: after the stem, or after block k (after that block's output norm, if it has one; placement `after_output_norm`).

**Starting identical to the plain network.** With `value_init: zero` (plan decision E3/E4; the field is required in every architecture, and `standard` is the other choice) W_V is exactly 0, so v = 0 and the network computes exactly what the same network without the branch computes, whatever the gate. On the first training step only W_V receives a gradient (the gate's, the key's and the tables' gradients all scale with W_V); from step 1 on everything trains. A graft onto a trained model therefore keeps its outputs only with `value_init: zero`; with `standard` the branch adds a random α·v from the start. With gate `none`, α = 1: v reaches the trunk at full strength, and the branch has no key tensor. A `zero` table init together with `value_init: zero` makes the branch permanently inert: e = 0 gives W_V no gradient, and W_V = 0 gives the tables none.

### Several feature sets in one branch

Owner decisions 2026-12-05 (plan "Multi-feature-set branch and joint keys"). A branch may read several feature sets: still **one** insertion, one value projection W_V, one key projection W_K, one gate and one add into the trunk. Each set has its own hash (algorithm, seed, heads, bit layout over its own hash words). Per square, the rows of every head of every set are joined into one e (set order, then head order), and v = W_V·e, k = W_K·e, α and h + α·v are as above. It is not several branches.

The two joint keys are the pairs the frequency study measured (`EngramJointKeys`, 0.728 and 0.750 held-out choice bits per involved lookup at 16M positions, against 0.351 for the 3×3 patch alone):

| Feature set | Pair | Key |
|---|---|---|
| `patch3x3_pawn_window5x5` | the 3×3 patch **without** the square (35 bits) and the 5×5 pawn window at the same square (50 bits, `EngramFeatureSet.pawnWindowKey`) | SplitMix64(patch) XOR pawn window |
| `patch3x3_knight_squares` | the 3×3 patch without the square and the 8 knight-jump squares (31 bits, `EngramFeatureSet.knightKey`) | SplitMix64(patch) XOR knight squares |
| `ray_rank`, `ray_file`, `ray_diagonal`, `ray_antidiagonal` | the corresponding board line through the square in the mover’s frame | Frequency-analysis ray key, including ordered pieces, count, direction and line ID. Squares on the same line share the lookup. |

The pair needs 85 / 66 bits, so it is folded into 64 (`EngramJointKeys.trainingKey`): SplitMix64 is a bijection on 64 bits, so two pairs with the same patch never collide, and pairs with different patches collide only by a 64-bit coincidence. The branch then hashes the folded key like any other. The joint keys carry no square, as measured; the branch's `patch3x3_square` set already does. The component keys are the frequency study's own code (`EngramJointKeys.components`), shared, never copied. Health rule 19's per-position key floor is 64 for `patch3x3_square` and 1 for a joint key (two squares can share one).

Graph code: `ChessNetwork.engramBranch` and `engramGate` (`Network/ChessNetwork.swift`). Every forward op goes through `ForwardGraphOps`, which adds `gatherRows` and the integer index placeholder for Engram.

## Configuration

A branch lives in the model's architecture under the key `engram` (architecture format v13; `feature_sets` from v14). `null` means no Engram. The data model is `EngramConfiguration` (`Network/EngramConfiguration.swift`); every token is decoded strictly, so a value this build does not know is an error naming the field and the values it supports.

Example: one branch after the first block (`block_index` 0) reading `patch3x3_square` with three heads of 2²⁰ rows × 32 (the size planned for the first experiment; plan decisions E1, E2, E8):

```json
"engram": {
  "branches": [
    {
      "name": "engram0",
      "feature_sets": [
        {
          "feature_set": "patch3x3_square",
          "hash": {
            "algorithm": "splitmix64_bit_slice",
            "heads": [ { "rows": 1048576, "width": 32 },
                       { "rows": 1048576, "width": 32 },
                       { "rows": 1048576, "width": 32 } ]
          }
        }
      ],
      "insertion": { "point": "after_block", "block_index": 0 },
      "placement": "after_output_norm",
      "table_init": { "style": "normal", "std": 0.17677669 },
      "value_init": "zero",
      "key_init": "standard",
      "gate": "key_value_dot",
      "storage": "model_compute_dtype"
    }
  ]
}
```

| Field | Values | Notes |
|---|---|---|
| `name` | `[a-z0-9_]+`, unique | Tensor-name prefix. Not `stem`, `blocks`, `tower_final_bn`, `feature_skip`, `policy`, `value`, `opt`. |
| `feature_sets` | `[{"feature_set": …, "hash": {…}}, …]` | At least one; no feature set twice. Format v14; a v13 branch states `feature_set` + `hash` instead and reads as a one-entry list. |
| `feature_sets[].feature_set` | `patch3x3_square`, `patch3x3_pawn_window5x5`, `patch3x3_knight_squares`, `ray_rank`, `ray_file`, `ray_diagonal`, `ray_antidiagonal` | Joint keys need v14 or later, ray keys v15 or later. |
| `insertion` | `{"point":"after_stem"}` or `{"point":"after_block","block_index":k}` | k is 0-based over the expanded tower. At most one branch per insertion point. |
| `placement` | `after_output_norm` | The only one built. |
| `feature_sets[].hash.algorithm` | `splitmix64_bit_slice` | |
| `feature_sets[].hash.seed` | decimal string (`"0"` … `"18446744073709551615"`) | Required in a model file. An architecture file may leave it out (see Seeds); JSON `null` is refused. |
| `feature_sets[].hash.heads` | `[{"rows": 2…2³¹, power of two, "width": ≥ 1}, …]` | At least one per set. |
| `table_init` | `{"style":"normal","std":s}` (s finite, > 0) or `{"style":"zero"}` | Plan decision E2: std = 1/√width, so a row starts at about unit length. |
| `value_init` | `zero`, `standard` (He) or `{"style": "normal", "std": s}` (s finite, > 0) | `zero` keeps step 0 identical to the plain network. `normal` draws W_V at std s from the init seed by tensor name (owner request 2026-12-05: 0.01–0.02 starts the memory almost silent while the tables get a gradient from step 1). The two strings read as they always did; the object form makes builds from before it refuse the file instead of misreading it. Shown on the `[ARCH]` summary only for `normal`, and on `[ENGRAM] config`. |
| `key_init` | `standard` (He) | |
| `gate` | `key_value_dot` or `none` | |
| `storage` | `model_compute_dtype` or `fp32` | The tables' type in the graph. See Limits for fp32. |

Rules checked by `NetworkArchitecture.validate()` (`validateEngram`): at least one branch, at least one feature set per branch, no feature set twice in a branch, at least one head per set; names well formed, unique, not reserved; insertion in range and unshared; rows supported by the algorithm; width ≥ 1; std finite and positive; the bit layout exists; every parameter count with overflow-checked arithmetic.

**Size.** A branch adds Σ(rows × width) table numbers and 2 × C × Σwidth projection weights (Σ over every head of every set) (C × Σwidth with gate `none`). The example: 3 × 2²⁰ × 32 = 100,663,296 table numbers (192 MiB in bf16, 384 MiB in fp32). Size guidance (`ModelSizeGuidance`, the `[ARCH] size guidance` line) counts the tables toward the physical-memory refusal (training state) but not toward the batch-scaled recommendations, which model activation memory; it prints `dense_parameters=` and `table_parameters=` separately.

**Summaries.** The architecture summary (`[ARCH]`, including `--new-model`'s; `[DERIVE]   architecture:`; `[REPLAY-ARCH]`; `[VS-UCI-ARCH]`) gains a clause only when a branch exists, so every plain preset's summary is unchanged:

```
. engram engram0(patch3x3_square after_block 0, hash splitmix64_bit_slice seed 639904576997009260, heads 1x256x4+1x128x2, gate key_value_dot, storage model_compute_dtype)
```

A branch of several feature sets lists each with its seed and heads:

```
. engram engram0(after_block 0, feature sets patch3x3_square{hash splitmix64_bit_slice seed 7, heads 3x1048576x4} patch3x3_pawn_window5x5{hash splitmix64_bit_slice seed 11, heads 3x1048576x4} patch3x3_knight_squares{hash splitmix64_bit_slice seed 13, heads 3x1048576x4}, gate key_value_dot, storage model_compute_dtype)
```

**GUI.** Build New Model's Engram sections edit every field above: add or remove branches, feature sets (each pattern at most once per branch) and heads (rows from the algorithm's powers of two, width), the insertion point (after the stem or after a block; one the tower no longer has stays and is named by the validation line), placement, the hash algorithm and seed (derived from the init seed, or a stated decimal UInt64), table / value / key init, gate and storage. Everything is checked by `validate()`; Build and Save as Preset are disabled while anything is invalid. A new branch starts as the example above (seed derived). The diagram beside the form draws each branch beside the trunk, joined at its insertion point (`MODEL_STRUCTURE_VIEW_PLAN.md`).

## Seeds

Every Engram number derives from the run's overall seed (plan decision E11):

- The model's **init seed** comes from the run seed: `childSeed(master, "init")` for `--new-model` and `--derive-model --graft-to` (`--seed <n>`, else the `random_seed_mode` / `random_seed` settings), GUI Build Network and fresh `--replay-corpus` / `--train-vs-uci` runs. `--init-seed <n>` (or the Build New Model init-seed field) names it directly instead and overrides the derivation (recorded as `entered`); `--seed` and `--init-seed` together are refused. A minted model's lineage record keeps the seed as `rng.init_seed` with its source `rng.init_seed_source` (lineage schema 7). A graft records them in its derivation operation instead (`init_seed`, `init_seed_origin` `run_seed` / `entered`, and for `run_seed` the master seed and how it was chosen); its own `rng.init_seed` is null.
- A **hash seed** an architecture file leaves out is derived when the model is created, per feature set (`EngramBranchHasher.hashSeed`): `childSeed(initSeed, "engram/<branch name>/hash")` for `patch3x3_square` (the derivation every branch had before v14, so existing branches keep their rows) and `childSeed(initSeed, "engram/<branch name>/<feature set>/hash")` for any other set, and written into the model's architecture. A seed the architecture states, `0` included, is always kept and overrides the derivation. A model file must state every hash seed (a missing one is a load error), so every loader — UCI, the Lichess bot, probes, test-set evaluation — rebuilds the same rows from the file alone, without the init seed.
- **Table values** come from the per-tensor scheme every weight uses, `childSeed(initSeed, "init/<tensor name>")`: adding a branch changes no other tensor's initial values.
- A **graft** that copies a source branch's table keeps that table's hash, per feature set: a left-out target seed takes the source set's, a different stated seed is refused, and each copied head's bit field (word, offset, width), feature set and algorithm must match.

## Commands

**Make an Engram model.** Write an architecture file (a preset JSON: `{"label": …, "format_version": 14, "architecture": {…, "engram": {…}}}`; `--describe-model` on any model prints an architecture to start from) and mint it:

```sh
DrewsChessMachine --new-model --architecture my-engram.json --out-model engram.safetensors --seed 20261204
```

**See a model's structure.** Text, or one self-contained HTML page with the same diagram the GUI draws (feature sets, tables with their hash bit fields, W_V / W_K, gate, the add into the trunk, every parameter count):

```sh
DrewsChessMachine --model-structure engram.safetensors
DrewsChessMachine --model-structure-html my-engram.json --out my-engram.html
```

**Add Engram to a trained model.** A graft builds the target architecture, copies every tensor whose name and shape match, and initialises the new ones (tables from the init seed, the value projection by `value_init`). With `value_init: zero` the result plays exactly like its source until it trains:

```sh
DrewsChessMachine --derive-model --from trained.safetensors --graft-to my-engram.json --seed 20261204 --out grafted.safetensors
```

**Fork an Engram model from a training checkpoint, as a continuation** (owner decision 2026-12-04). Graft a trainer-state file (a corpus-replay or train-vs-UCI checkpoint, with velocity) onto an architecture that is the source's plus Engram branches and nothing else. The output is a trainer-state file: every copied tensor's fp32 master, batch-norm statistics and velocity bit-exact, the branch tensors drawn as above with zero velocity, and the source's trainer clock, schedule, gradient-norm history and lineage record (run, corpus position, sampler and dropout streams) carried. Continue it with `--resume-exact --accept-inexact graft`: trainer steps, the LR schedule and momentum continue, the buffer is rebuilt from the saved corpus position, and the run trains on the same batches the source's run trains on from that step (the `[BATCH-HASH]` lines match), so the branch is the only difference. Use a new `--out-model` stem. Any other architecture change, or a `--graft-map`, refuses a trainer-state file. Details: `documentation/deriving-models.md` "Grafting Engram onto a trainer-state file".

```sh
DrewsChessMachine --derive-model --from Models/20261201-mxrv-elite-unlik-latest-step420000.safetensors \
  --graft-to experiments/20261204-engram-poc/arch-poc-a.json --seed 7039237889981393104 \
  --out Models/20261204-engram-poc-a-graft.safetensors
DrewsChessMachine --replay-corpus 20260704-215145-op24Gp --start-model Models/20261204-engram-poc-a-graft.safetensors \
  --resume-exact --accept-inexact graft --parameters experiments/20261201-mxrv-5x3x3-elite/parameters.json \
  --out-model Models/20261204-engram-poc-a-latest.safetensors --epochs 7 --enumerate-checkpoints …
```

**A runnable example**, end to end (`APP` is the app binary, for example `…/DrewsChessMachine.app/Contents/MacOS/DrewsChessMachine`; run it in an empty folder). It mints a plain model of the default preset, takes the architecture the app describes, adds a small branch (3 heads of 2¹⁶ rows × 16, hash seed left out so it derives from the init seed), mints an Engram model from it, and grafts the plain model onto it:

```sh
"$APP" --new-model --architecture v4_5block_7x7 --out-model plain.safetensors --init-seed 1
"$APP" --describe-model "$PWD/plain.safetensors" | python3 -c '
import json, sys
description = json.loads(sys.stdin.read())["description"]
architecture = description["architecture"]
architecture["engram"] = {"branches": [{
    "name": "engram0",
    "feature_sets": [{"feature_set": "patch3x3_square",
                      "hash": {"algorithm": "splitmix64_bit_slice", "heads": [{"rows": 65536, "width": 16}] * 3}}],
    "insertion": {"point": "after_block", "block_index": 0}, "placement": "after_output_norm",
    "table_init": {"style": "normal", "std": 0.25}, "value_init": "zero", "key_init": "standard",
    "gate": "key_value_dot", "storage": "model_compute_dtype"}]}
json.dump({"label": "my-engram", "format_version": description["format_version"],
           "architecture": architecture}, sys.stdout, indent=1)' > my-engram.json
"$APP" --new-model --architecture "$PWD/my-engram.json" --out-model engram.safetensors --seed 20261204
"$APP" --derive-model --from plain.safetensors --graft-to "$PWD/my-engram.json" --seed 20261204 --out grafted.safetensors
"$APP" --describe-model "$PWD/engram.safetensors"
```

The derivation record lists `rewritten_tensors` and `per_tensor_init` (`engram_table_normal`, `zero`, `he_normal`). Other `--derive-model` operations keep the layout and work on Engram models (for example `--set-compute-dtype`); none adds, removes or reshapes a branch.

**Inspect.** `--describe-model <file>` prints the resolved architecture, the weight plan (tables are kind `embeddingTable`, shape `[rows, width]`) and `engram_layout`: per branch its insertion, trunk channels, `feature_sets` (each set's `feature_set`, `hash_algorithm`, `hash_seed`, `hash_word_count`, `first_head`, `head_count`), each head's `feature_set` / `word` / `bit_offset` / `bit_count` / `rows` / `width` / `tensor`, and the table elements and bytes on disk and in the graph. The branch-level `hash_algorithm` / `hash_seed` / `hash_word_count` are stated for a one-set branch and null for a branch of several sets. The Python wrappers `scripts/dcm_arch.py` and `scripts/dcm_lineage.py` read Engram files through it unchanged.

**Train.** Every training path trains an Engram model: `--replay-corpus` and `--train-vs-uci` from `--start-model <minted or grafted file>` (their fresh-run `--preset` names built-in presets only, none of which has a branch), and the GUI from a loaded model or session. `--train-variant-benchmark --architecture <file>` times training steps with the branch.

**Analyze a snapshot.** `--analyze-engram <files…> [--positions <n>] [--corpus <id or folder>] [--json-out <new file>]` (read only; `App/EngramAnalyzerCLI.swift`, JSON schema in its doc comment) reports, per branch and head:

- the head's feature set (a joint key's patterns print as `joint:<16 hex>`, the folded key, which cannot be undone);
- row-norm distribution, and drift from the initial rows. Drift needs the initial rows rebuilt exactly, under an init scheme this build draws (`dcm-init-1`): from the lineage record's init seed for a minted run, or, for a grafted lineage (its record has no init seed), from the newest graft operation's `init_seed` in `derivation_history` for each table that graft drew (`per_tensor_init`), table by table. A table the graft copied from its source, one a later derive rewrote, or every table after a later derive that changed the compute dtype or the branch is "unrecorded" with the reason, as is a file with neither record (a legacy file, no lineage record, a branch, derive or copy without a graft, or another scheme). When rebuilt: rows bit-identical to their initial values at this snapshot ("never moved", which says nothing about earlier snapshots), rows whose norm moved > 1%, and the farthest-moved rows;
- the collision picture of a position sample: rows touched, distinct patterns, rows shared by several patterns, and the top patterns of the most-moved and most-shared rows, decoded as a 3×3 window. The sample is the bundled test sets' 4,635 positions, or one seeded position per game from `--corpus`; `--positions` caps it (default 20,000);
- singular values and effective rank of the value and key projections;
- the gate α distribution (mean, percentiles, closed / open fractions) by centre-square content and by material phase, and its mean per square;
- the bundled test sets scored normally and with each branch's value projection zeroed (memory off).

Several files give a trend table. A file without Engram is refused (exit 141).

**Replay health rules offline.** `--replay-health-log <log>…` reads the `[ENGRAM]` lines and judges rules 15–19 the way the live monitor did.

**Core ML and the graph audit.** `--export-inference-graph`, `--coreml-benchmark` and `--coreml-parity` refuse an Engram model with "Engram models are not supported by the inference-graph recording, the graph audit or Core ML export / benchmark / parity yet (no form for the row gather or the Int32 engram_indices input)"; `--export-inference-graph` writes no graph folder. `scripts/dcm_coreml_export.py` passes the app's reason on and exits 2 without writing a package. `--graph-audit` refuses each Engram case with the same reason, recorded as a `case_error` event in its output file (which it has already created).

## Training

The optimizer (momentum SGD with decoupled weight decay) updates the tables with four training parameters, and decays the projections under two more (Optimizer tab of the training settings; `parameters.json`):

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `engram_table_lr_multiplier` | 1.0 | 0 … 1000 | Scales the tables' whole step (gradient or momentum term and, if on, decay). 0 freezes them. Live. |
| `engram_table_weight_decay` | off | on / off | Whether tables decay, at the shared `weight_decay` coefficient. Under `dense` every row decays every step, while a row gets a gradient only on the steps that look it up; under `touched_rows` a row decays only when looked up. Live. |
| `engram_table_update` | 0 `dense` | 0 / 1 | `dense`: every row steps every step (today's graph op for op). `touched_rows`: only the rows the batch looked up step, through a compact per-row gradient and a scatter (`EngramTouchedRows`, plan `ENGRAM_SPARSE_TABLE_UPDATE_PLAN.md`); every other row stays bit for bit. Requires `engram_table_momentum` off (refused otherwise). Not live: a change applies at the next start (the GUI rebuilds its trainer with its state). |
| `engram_table_momentum` | on | on / off | Off: the tables step by their clipped gradient alone (the update at μ = 0) and keep no velocity; every other tensor keeps momentum. A gradient's total movement of a row is then ≈ 1/(1−μ) times smaller at the same multiplier. Not live, like the update. |
| `engram_value_projection_weight_decay` | on | on / off | Whether the value projections (W_V, `<branch>.value.weight`) decay, at the shared `weight_decay` coefficient and the plain learning rate. Off: W_V steps by its momentum step alone (gradient and momentum unchanged). A W_V that gets little gradient otherwise shrinks steadily under decay, which keeps the memory's contribution near zero. Live. |
| `engram_key_projection_weight_decay` | on | on / off | The same for the key projections (W_K, `<branch>.key.weight`). A branch with gate `none` has no key projection: no effect there. Live. |

`dense` with momentum off trains exactly like `touched_rows` with table decay off — bit for bit on a bf16 model while the gradient clip does not bind (tested). When the clip binds, the clip scale comes from the global gradient norm, which the two modes reduce in different orders (the dense table gradient over every row, the compact one over the looked-up rows), so it can differ in its last bits and so can every update it scales. With decay on, dense also decays rows no step looked up.

**Velocity layouts.** A trainer without table momentum keeps no `opt.<table>.velocity` tensors, in memory or in its trainer files (`TrainerVelocityLayout`, identified by the file's velocity names, or by an export's tensor count). A trainer state of the other layout loads with a logged conversion: table velocity dropped (into a trainer without table momentum) or started at zero (into one with it). That is a parameter change, not a resume gap: a step without table momentum is the step at zero table velocity, so zero is exactly that run's table momentum, and the dropped velocity is state the new setting does not use. A changed setting across a resume is logged like any parameter difference (`[RESUME-DIFF]` in the GUI, the parameter-difference lines on the command line). A GUI resume restores the two settings as a pair: a session stating both restores both as settings; one stating only one key (a partial or hand-edited file) has the resolved pair (the missing key at its pre-feature value: dense, momentum on) held for that run, neither key written to the settings, so the user's own pair comes back afterwards; a pair no trainer can be built for (an unknown mode, or touched rows with momentum on) stops the load for review.

**`[DYNAMICS]` without table momentum.** A table layer prints `v:n/a,cos:n/a`; under `touched_rows` its `g` is over the looked-up rows (the dense gradient's only non-zero rows) and `dww` is the update over those rows against the whole table's ‖w‖. `vNorm` sums only the velocities that exist.

Both have no effect on a model without Engram. The tables are part of the global gradient norm and its clip (plan decision E7); their share is logged. The projections decay like every convolution unless their switch above is off. The trainer feeds each projection kind its own decay coefficient (`engram_value_projection_weight_decay_coeff`, `engram_key_projection_weight_decay_coeff`): the shared coefficient when on — the same value, so the step is bit for bit the one before the switches existed — and exactly 0 when off. A network without Engram gets neither input (its training graph is unchanged), a gate-`none` branch no key input. A training step computes the indices once per batch and feeds them to both the value baseline and the step.

## Logs

All in the session log (`~/Library/Logs/DrewsChessMachine/dcm_log_*.txt`); formats in `Training/EngramLog.swift`.

**`[ENGRAM] config`** — one line per branch at every Engram network build (`network build training|inference`) and every training run start (`run start <path>`):

```
[ENGRAM] config (network build inference) branch=engram0 feature_set=patch3x3_square insertion=after_block:0 placement=after_output_norm trunk_channels=8 hash=splitmix64_bit_slice seed=18441558460866372677 words=1 heads=256x4@w0:0+8,128x2@w0:8+7 table_elements=1280 disk=0.0MB(5120B) graph_dtype=float32 graph=0.0MB(5120B) storage=model_compute_dtype table_init=normal(std=0.5) value_init=zero key_init=standard gate=key_value_dot rms_norm_epsilon=1e-06 contribution_epsilon=1e-06 table_gradients=not_bit_repeatable (…)
```

`heads=` gives each head as `rows x width @w<word>:<bit offset>+<bits>`. A branch of several feature sets writes `feature_set=`, `hash=`, `seed=` and `words=` as each set's value joined by `+` (`feature_set=patch3x3_square+patch3x3_pawn_window5x5`), every head in branch order in `heads=` (word and offset within its own set's words), and `set_heads=` with each set's head count (`set_heads=3+3+3`); a one-set branch's line is unchanged and has no `set_heads=`. `disk=` / `graph=` are base-2 megabytes with exact bytes. A run start adds `lr_multiplier=`, `table_weight_decay=`, `table_update=` (`dense` / `touched_rows`), `table_momentum=` (`on` / `off`), `value_projection_weight_decay=` and `key_projection_weight_decay=` (`on` / `off`; the key field is stated on a gate-`none` branch too, where it has no effect); lines written before `table_update=` / `table_momentum=` existed parse with them not stated. The hyperparameter lines (`[REPLAY-HPARAMS]`, `[VS-UCI-HPARAMS]`, the GUI's `[STATS]`) carry `engramValueProjDecay=` / `engramKeyProjDecay=` beside `engramTableDecay=`. `table_gradients=` states whether training steps repeat bit for bit (see Limits).

**`[ENGRAM] step`** — one line per branch on every step line (the shared step-line cadence), after `[DYNAMICS]`, on every training path:

```
[ENGRAM] step trainerStep=1000 branch=engram0 lookups=4096 positions=64 gate=mean:0.5,std:0.125,lt0.05:0.01,gt0.95:0.02,steps:5 contrib=0.0625 value_norm=0.25 key_norm=3.0 grad_share=share:0.1,step:1000 head0=used:0.2500/0.5000,distinct:256,since_start:512,rows:1024,oob:0,norm:p50:1.0/p99:1.5/max:2.0,nonfinite:0
```

| Field | Meaning |
|---|---|
| `lookups` | Row lookups per head since the previous step line (64 per position per real-data step). |
| `positions` | Distinct positions (by piece placement) in that window; `+` when the count stopped at its cap. |
| `gate` | α over the window's diagnostics steps, each statistic taken per step and averaged over the steps: mean, standard deviation, fraction below 0.05, fraction above 0.95, steps averaged. |
| `contrib` | Mean over squares of ‖α·v‖ / (‖h‖ + 10⁻⁶): how loud the memory is relative to the trunk. |
| `value_norm`, `key_norm` | Frobenius norms of W_V and W_K (`none` without a key projection). |
| `grad_share` | The tables' share of the squared global gradient norm at one sampled step: `share:` and the trainer `step:` it was measured at — the newest step since the previous line that computed the `[DYNAMICS]` sums (the line's own step on `--replay-corpus` / `--train-vs-uci`; in the GUI a step or a few before a time-based line). `--` when no step since the previous line sampled. Logs written before 2026-12-04 carry `mean:…,max:…,steps:…` over the window; `--replay-health-log` reads them as the mean. |
| `head<h>` | `used:` fraction of rows touched in the window / since this process's training run started; `distinct:` / `since_start:` those row counts. The start count is not saved, so it restarts at every run start, an exact resume included (logs before 2026-12-04 call it `run:`); `rows:` table rows; `oob:` out-of-table lookups (always 0 unless something is broken); `norm:` row-norm p50 / p99 / max and non-finite rows. |

`--` means not measured in that window (for example no diagnostics step yet).

**Elsewhere.** `[RUN]` carries `engram=off` or `engram=<branch count>[<name>:<heads>]`, for example `engram=1[engram0:3x1048576x32]` (several feature sets: each set's heads joined by `/`, `engram0:3x1048576x4/3x1048576x4/3x1048576x4`). `results.json` (CLI runs and `--train`) has an `engram` block: `enabled`, `configuration`, `table_training` (`lr_multiplier`, `table_weight_decay`, `table_update`, `table_momentum`, `value_projection_weight_decay`, `key_projection_weight_decay`), and `latest` (the last step line's per-head usage and norms, the gate statistics, and `table_gradient_share` with `table_gradient_share_trainer_step`; per head `window_rows_used_fraction` and `since_start_rows_used_fraction`). Tables also appear in `[DYNAMICS]`, `[GPU-ALLOC]` and `[MEM]` like any other weight.

## Health rules

Five rules of the shared training-health monitor apply only to Engram models (rules 15–19; `Training/TrainingHealthEngramRules.swift`). They read only the step line's Engram observation, so on a plain model they never have data and never fire. Each has an action parameter `training_health_action_engram_*` defaulting to log only. **Thresholds are provisional** until a smoke run measures normal values.

| # | Rule | Raises when |
|---|---|---|
| 15 | `engram_memory_ignored` | past warmup + the learning grace, a branch's gate mean < 0.02 or value norm < 10⁻⁴, sustained (the memory never engaged) |
| 16 | `engram_memory_dominant` | contribution ratio > 1.0, sustained (the memory louder than the trunk) |
| 17 | `engram_table_runaway` | a table's largest row norm ≥ 50 × its starting scale std·√width (warning); any non-finite row norm — a NaN or Inf value, or squares that overflow (critical) |
| 18 | `engram_gradient_dominance` | tables' squared-gradient share (at the line's sampled step, `grad_share`) > 0.5, sustained over step lines (the tables dominate the norm the global clip acts on; whether a clip happened is on the step line's `clips=`); a line with no sample has no data |
| 19 | `engram_index_anomaly` | any out-of-table index, or too few distinct rows for the keys the window offered (a hashing or indexing defect) |

Exact raise and clear conditions: `documentation/training-health-alarms.md`, "Rules 15–19".

## Persistence

- **Model files.** Tables are ordinary safetensors tensors `<branch>.table<h>.weight`, h the branch-global head index (feature-set order, then head order; a one-set branch's names are those it always had), stored F32 in every storage type (a bf16 table's values exactly); projections are `<branch>.value.weight` and `<branch>.key.weight`. Nothing else in the file format changed; save, load, verification, sessions, `--list-sessions` and test-set evaluation on save work unchanged.
- **Trainer files** carry the tables' momentum as `opt.<branch>.table<h>.weight.velocity`, like every trainable, so an exact resume restores them — except a trainer without table momentum (`engram_table_momentum` off, which `touched_rows` requires), whose files have none (Training, "Velocity layouts").
- **Format.** Engram needs architecture format v13; `feature_sets` (several feature sets, the joint keys) v14. A file older than v13 that states a non-null `engram` is refused (a v12 build would ignore the key and build the plain network). A v13 branch (`feature_set` + `hash`) reads as a one-entry `feature_sets`, logged on the `[ARCH] legacy file` line; a v13 file stating `feature_sets` or a joint key is refused, and a v14 branch stating the branch-level `feature_set` / `hash` is refused. Every writer writes v14. Builds before v13 refuse every v13 file, builds before v14 every v14 file (any model this build writes, plain ones included).
- **Resume.** The architecture cannot change across a resume, and the hash seed lives in it, so Engram adds no resume gap.
- **Memory.** A weight load stages each table in an array made for that load and released after it (`VariableLoadStaging`), not one kept for the network's life; every other variable keeps its resident staging array. At 3 × 2²¹ × 32 that saves 384 MiB per bf16 network and 2 × 768 MiB in the trainer.
- **Legacy `.dcmmodel`** cannot hold Engram; its writer refuses any architecture that is not exactly its preset.

## Limits

- **fp32 tables are not bit-repeatable.** MPSGraph's fp32 gather gradient adds duplicate rows in no fixed order: in plan recheck R1 (macOS 27.2, M5 Max) bf16 tables repeated 20 of 20 runs, fp32 tables differed in 19 of 19. A branch whose tables train in fp32 (`storage: fp32`, or any fp32 model) says so on its config line (`table_gradients=not_bit_repeatable`), and its weights after an exact resume can differ from an uninterrupted run's (R1 measured the repeated gather gradient, not a whole run). fp16 tables were not measured.
- **Core ML export and the graph audit** refuse Engram models (above).
- **Three feature sets** (`patch3x3_square` and the two joint keys), **one placement, one hash algorithm**; one branch per insertion point; no tables shared between branches; no per-branch training treatment yet.
- **Dense updates** (`engram_table_update` `dense`, the default). Every table number is touched by every optimizer step (momentum, masters), whether or not its row was looked up; the `[DYNAMICS]` sums touch them only on the sampled step-line steps (since 2026-12-04). `touched_rows` touches only the looked-up rows (Training).

## Measured cost

Plan phase 8 (2026-12-04, build 2813 `git=93572ef0`, M5 Max, 64 GiB, GPU shared with another training run, so absolute times are inflated): R-mxrv's architecture (1.79M parameters, bf16) with one branch of 3 × 2²⁰ × 32 bf16 tables after block 0, batch 4096.

| | plain | with Engram |
|---|---|---|
| training step, median (`--train-variant-benchmark`, random data) | 865.6 / 868.4 ms (two runs) | 1051.1 ms (+21%) |
| device allocation after the plain window | 7,011 MiB | 9,615 MiB (+2,604) |
| process footprint | 7,487 MiB | 11,937 MiB |
| model / trainer file | 6.8 / 13.9 MiB | 390.9 / 781.9 MiB |
| corpus-replay final save (verification and test sets included) | — | 9.8 s |

Most of the added time is the dense per-step work over all 100,663,296 table numbers (momentum, masters, update), not the gather. It is not the `[DYNAMICS]` sums: computed only on step-line steps since 2026-12-04, a step without them measured 999.8 ms against 1024.7 ms with them (build 2824, same contention, plain bracket 854–860 ms), inside the spread of the phase-8 runs. The conditional reads the update's operands, which MPSGraph then keeps in memory every step: the Engram training executable's first-run allocation rose from +7,979 to +9,263 MiB (plain: +6,852, unchanged). Early in training the tables barely move: their gradient scales with the value projection, which starts at zero, so after 500 steps of warmup only about 4% of rows had changed at all. Full numbers: the plan's phase 8 entry.

## Running the experiment

The first test (plan "Phases", 8 and after) trains R-mxrv's architecture with one branch after the first block (expanded block index 0; plan decision E1), 3 × 2²⁰ × 32 bf16 tables (E5, E8), for 40,000 corpus-replay steps against R-mxrv's own record, with enumerated checkpoints every 1,000 steps (E9). Its probe loop (`experiments/probe_loop.sh`, `PROBE_BIN=`) and launch scripts must use a build that reads format v13: the frozen builds that existing experiments pin (for example R-mxrv's `DCM-2701-e5e79ab2`) refuse every Engram file.

**Freezing the build** (after the Engram phases 7 and 8 are committed; never from an uncommitted tree):

1. Confirm the commit holding phases 7 and 8 is `HEAD` (`git log -1`) and that the compiled scope is clean: `git status --short -- DrewsChessMachine` lists nothing besides `DrewsChessMachine/build_counter.txt` and `DrewsChessMachine/DrewsChessMachine/App/BuildInfo.swift` (the build script rewrites those two on every build). The build's dirty flag covers only `DrewsChessMachine/` (tracked, staged and untracked non-ignored files), because nothing outside it is compiled; edits elsewhere change no binary.
2. Build the `DrewsChessMachine` scheme with drews-xcode-mcp (`build_project`). The scheme's Run action is the Release configuration, so the product is `~/Library/Developer/Xcode/DerivedData/DrewsChessMachine-<hash>/Build/Products/Release/DrewsChessMachine.app`.
3. Read its identity: `<that app>/Contents/MacOS/DrewsChessMachine --version` prints `DrewsChessMachine build <N> git=<hash> branch=<branch> configuration=Release …`. `<hash>` is `git rev-parse --short HEAD` (its length is git's choice, usually 8 here) and must equal it; `<branch>` is the current branch. A `*` after the hash means the compiled scope was dirty: stop and commit first.
4. Copy the bundle. The script stops, copying and checking nothing, if the destination exists:

   ```sh
   set -eu
   APP="$HOME/Library/Developer/Xcode/DerivedData/DrewsChessMachine-<hash>/Build/Products/Release/DrewsChessMachine.app"
   DEST="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-<N>-<git hash>.app"
   if [ -e "$DEST" ]; then echo "refusing: $DEST exists" >&2; exit 1; fi
   ditto "$APP" "$DEST"
   "$DEST/Contents/MacOS/DrewsChessMachine" --version
   cmp "$APP/Contents/MacOS/DrewsChessMachine" "$DEST/Contents/MacOS/DrewsChessMachine"
   ```

   `ditto` keeps the bundle's code signature and extended attributes. The `--version` line must match step 3 and `cmp` must print nothing.
5. Check that it reads an Engram file: `"$DEST/Contents/MacOS/DrewsChessMachine" --describe-model <absolute path of an Engram model>` prints the file's `"format_version"` (13 or later) and an `engram_layout`.
6. Commit the build stamp the build left (`build_counter.txt`, `BuildInfo.swift`) as "Build <N> (frozen as DCM-<N>-<git hash>): …", as earlier frozen builds were.
7. Point the experiment's launch, tick and probe scripts (`BIN=`, `PROBE_BIN=`) at `$DEST/Contents/MacOS/DrewsChessMachine`, and mint the run's seed model and presets with that same build.

## Where the code lives

| Area | Files |
|---|---|
| Configuration, validation, size | `Network/EngramConfiguration.swift`, `Network/NetworkArchitecture.swift` (`validateEngram`, `engramTrunkChannels`, parameter count), `Network/ArchitectureFormat.swift` (v13, v14), `Network/ModelSizeGuidance.swift` |
| Keys, hash, indices | `Engram/EngramFeatureKeys.swift`, `Engram/EngramFeatureSets.swift`, `Engram/EngramKeyStreams.swift` (joint keys, `EngramBranchFeatureSet.key`), `Engram/EngramHashLayout.swift`, `Engram/EngramBranchHasher.swift`, `Engram/EngramIndexer.swift` |
| Graph | `Network/ChessNetwork.swift` (`engramBranch`, `engramGate`, index feeds), `Network/ForwardGraphOps.swift` (`gatherRows`, `InferenceGraphRecorder.refuseEngram`), `Network/WeightInitialization.swift` (table and projection init) |
| Training | `Training/ChessTrainer.swift` (index feeds, table LR and decay, the touched-rows graph and feeds, gate statistics, table reads), `Training/EngramTableUpdate.swift` (`EngramTableUpdate`, `EngramTableOptimizer`, `TrainerVelocityLayout`), `Engram/EngramTouchedRows.swift`, `Training/TrainingParameters.swift`, `Training/TrainerHyperparameters.swift` |
| Telemetry and health | `Training/EngramLog.swift`, `Training/EngramLogParsing.swift`, `Training/EngramRunTelemetry.swift`, `Training/EngramTelemetry.swift`, `Training/EngramBranchStepStatistics.swift`, `Training/TrainingHealthEngramRules.swift` |
| Persistence and memory | `Persistence/SafetensorsModelIO.swift`, `Persistence/ModelGraft.swift`, `Persistence/ModelDerivation.swift`, `Network/VariableLoadStaging.swift` |
| Seeds | `Training/ModelInitSeedChoice.swift`, `App/NewModelCLI.swift`, `Persistence/LineageRecord.swift` (schema 7) |
| Analyzer | `App/EngramAnalyzerCLI.swift`, `Engram/EngramSnapshotAnalyzer.swift`, `Engram/EngramSnapshotAnalysis.swift` |
| Sizing study (not the network) | `App/EngramFrequencyCLI.swift` (`--engram-frequency`), `Engram/EngramFrequencyCounter.swift`, `Engram/EngramCapacity.swift`, `scripts/engram_frequency_report.py` |
| Swift tests | `DrewsChessMachineTests/Engram*Tests.swift` (scheme "DrewsChessMachine Engram Tests") |
| Python tests | `documentation/dashboards/tests/test_engram_files.py`, `test_coreml_export.py` (`EngramRefusalTests`) |
