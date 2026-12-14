# Network ablation map

Owner request 2026-12-12: a tool that removes pieces of a network one at a time (all of them, or the ones chosen),
runs a puzzle set with each piece removed (the large set by default, the wide set when chosen), and maps what each
piece is for: the network's strengths and weaknesses by category, rating and Lichess tag. Status: **approved to build (D8), not
started** -> **phases 1-5 done, phase 6 under way (2026-12-13)**: maps 1-2 (R-mxrv 782,000 wide), map 3
(file-every-block 80,000 wide, every Engram site) written up; map 4 (R-mxrv 782,000 large, every site) running;
exemplars recorded per pass and shown in the browser and the report; scoring parallel (large pass ~3 s). Left: the
browser's second release (compare, clustering, CSV/PNG export), maps of 614,000 / 300,000, and an Engram run on the
large set. Phase 1 log: `--ablation-map` built (block branch / pre-activation / value fc1
sites, zero and mean, reference sample, intact-vs-production check, records, resume, lock); controls pass (intact =
production exactly; channel 13 reproduces -210 / -4.8724 pElo exactly; value-only unit leaves the policy unchanged;
`experiments/20261201-mxrv-5x3x3-elite/ablation-phase1-controls-20261213/`). Phase 1 decisions: (a) scoring stays
on the CPU scorer (`buildProbeResult`, the one `--probe-model` uses) for now: its tie order comes from an unstable
sort, so an in-graph scorer cannot promise equal ranks, and the measured cost is acceptable on the wide set (a large
pass about 6 s); revisit after the large-set pilot. (b) An ablation network refuses both recorders (export and
audit). (c) Run folders live in `~/Library/Application Support/DrewsChessMachine/Ablation/` (out of the repo;
`.gitignore` untouched); manifests and summaries are copied into the experiment folder. (d) means in `means.json`
for now (safetensors with the full registry later). Phase 2 (2026-12-13): every site R-mxrv has (input planes zero only, stem, pre-activation,
mid, branch, skip projection, state, tower, policy intermediate, value conv, value fc1) and the Engram sites (value
projection channels = the branch, heads and feature sets as unit groups over the joined row coordinates, gate);
still to add: SE (whole and fc1 units) and feature-skip sites. (e) **Masks must not split fused bf16 work.** On
POC-G a select on the Engram value projection's output moved 41 of 4,435 puzzles with every unit kept (max abs NLL
0.14), a select on the rows moved NLL by 0.05; bisected with a temporary skip switch. Both sites now remove units
through the convolutions' weights (output channels of the value projection, input columns of the value and key
projections), which is exact for bias-free convolutions and leaves the activations unselected: intact = production
again (0 puzzles, 1.8e-5). Engram rows (and their heads / feature sets) are zero ablation only. The intact-vs-
production check stays the guard for every other site and architecture (SE and ReZero multiply before the branch
mask). (g) **One network per site** (2026-12-13): a run builds each selected site's network on its own
(`AblationSiteRecorder.only`), with its own intact pass checked against production; a site whose mask moves more
than 1 in 1,000 puzzles with every unit kept is skipped and named (exit 156 after the summaries of the rest), or run
with `--ablation-allow-intact-difference` (warned; recorded). Measured: R-mxrv (bf16 pre-activation) every site
clean; an older SE / post-activation test model: stem, mid, state and the last block's SE intrusive, every other SE
site clean. Each unit's summary pairs it with its own site's intact pass. SE sites added (whole SE bypassed, zero
only; SE fc1 units) and the feature-skip site. (f) Phase 3 statistics (`AblationSummary`) and the full selection grammar are done; phase 5's report
(`scripts/dcm_ablation_report.py`) is done; maps 1 and 2 of R-mxrv 782,000 (wide) are written up in the experiment
folder. Revision 2 (2026-12-13) folds in two independent reviews,
`NETWORK_ABLATION_MAP_PLAN_REVIEW_A_2026-12-13.md` and `NETWORK_ABLATION_MAP_PLAN_REVIEW_B_2026-12-13.md`; the
changes they caused are listed at the end. **Code review fixes (2026-12-14)**, from two independent code reviews:
- **Run folders, manifest schema 2** (`App/AblationRunFolder.swift`): the model is named by the SHA-256 of the whole
  file (the safetensors content hash covers only the data region and is absent on hashless files; two absent hashes
  no longer match); the set by its fingerprint plus a new breakdown fingerprint (category, rating, distinct tags per
  puzzle; a change to `all_themes` alone moves it); the reference sample by its source, count and a digest of the
  encoded input planes; the resolved selection is recorded. A resume refuses another model file, set, build,
  methods or reference sample, refuses a narrower selection and records the union of a wider one (manifest `units`
  and `sites`, which the browser and summaries read), and reruns each site's intact pass and refuses any difference
  from the stored record (naming the puzzle and field). Means files (`passes/means.<site>.json`) carry the sample
  digest, the model file hash and a digest of their values (the plan's "means digest"), checked on reuse.
- **Crash windows:** a pass's exemplars are published before its record, a site's agreement before its intact
  record, so a record on disk always has its companion; a companion left by an interrupted pass is replaced.
- **`--ablation-summaries-only`** rebuilds the run's recorded selection and methods (it takes no `--ablation-units`
  or `--ablation-method`; before, it used the default zero-only method and the given units). It reads schema-1
  runs: maps 1-3 (`passes/intact.bin`, manifest `intact_vs_production`) and per-site runs (map 4,
  `persite-se-wide`); a schema-1 run's selection is every unit of its sites with a record. A missing pass record or
  intact record is an error naming it, never a smaller rebuild (before, maps 1-3 rebuilt to empty summaries).
  Records are validated against the run's row and value-class counts.
- **Whole gated Engram branch, mean ablation refused** (zero only): the site is the value projection before the
  gate, so every channel at its mean leaves gate(position) × mean(value), not the contribution's mean
  mean(gate × value). Single value channels keep mean ablation (a channel replaced by its own mean, still gated);
  an ungated branch's whole mean is the contribution's mean and stays. **Map 3's affected rows** (file-every-block
  80,000 wide; Δ solved): `engram.engram0` mean −16, `engram1` −17, `engram2` −21, `engram3` −39, `engram4` −65.
  A summary rebuild of map 3 leaves them out, with a note.
- **Statistics:** the specialist contrast uses Student's t with Welch–Satterthwaite df (the normal tail understated
  p on 30-puzzle categories); Wilcoxon is exact up to 50 non-zero differences (the permutation distribution of the
  tie-averaged ranks, so ties are exact), normal above; a tag repeated in one puzzle's `all_themes` counts once.
  `--ablation-units` refuses empty items. Site order is total (build order, then name) and matches the build
  order on Engram models (the state site after the branch). Unit names pad to four digits from 1,000 units (as
  this plan says; the code padded only from 1,001; no mapped model has a site that size).
- **Report:** intact solves per site (a range in the headline when sites differ), the pElo point estimate shown
  without its interval, the reference sample's count and corpus from the run, a mean-only run opens on Mean, the
  worst agreement over mapped sites only with skipped sites listed apart. **Browser:** switching zero / mean selects
  the same unit's pass of the new method.
- **Tests:** oracles for mean fills (hidden unit, per-square channel fill, constant channel fill), post-activation
  mid, SE bypass (both styles), skip projection, feature skip, Engram value channel / head / feature set / gate /
  whole branch, the additive fill, Engram intact = production and build order; selection through `allUnits(of:)`;
  run-folder checks on temporary folders of both schemas.

## Decisions (owner, 2026-12-12)

- **D1 Granularity, all four levels:** whole blocks; every channel; input planes; head parts.
- **D2 Method, both:** zero-ablation and mean-ablation.
- **D3 In the app, as a CLI:** one load of the model, ablations applied inside the network graph, the puzzle set run
  in-process. No rewritten model files (replaces one-off rewriting such as
  `experiments/20261209-engram-series-analysis/ablate.py` and the hand-made block-4 channel-13 copy of 2026-12-05).
- **D4 Every analysis type available, and pick and choose:** all levels, both methods and every measure are
  available; a run may select any subset of units and either method or both.
- **D5 Choice of puzzle set:** the large set by default; the wide set, the 200 set or any curated set file when chosen.
- **D7 Initial testing on the wide set (owner 2026-12-13):** the vertical slice, the controls and the first maps run on
  the wide set to save time; the large set (still the CLI default) comes after the wide-set maps look right.
- **D8 Build it (owner 2026-12-13):** approved to build after the analyzer coverage plan, if the plan is sound.
- **D6 A browser for the results, both forms:** an in-app window with the full data and board drill-down, and a
  shareable HTML artifact of the summaries.

## Sites and units

### One site registry, filled by the builder

A **site** is a point in the forward graph where a mask can act; a **unit** is the slice of one site that one
ablation removes (a channel, a plane, a hidden unit, or the whole site). Sites are recorded by the graph builder
itself while it builds (`AblationSites`, passed to `ChessNetwork`'s builders like `AnalysisTapRecorder`): each record
holds a typed site ID, the tensor, its shape, its dtype and its consumer semantics. The unit list, the mean
collector, `--ablation-list-units`, the manifest and the browser all read that registry; nothing derives sites a
second way (`weightTensorPlan()` lists stored weights, not activation sites). A test checks the recorded site IDs and
shapes against the resolved architecture (every expanded block's in and out widths). A production network passes nil
and builds no site nodes.

### Where each site is (exact placement)

| level | site ID | placement | notes |
|---|---|---|---|
| input planes | `input.plane<NN>` | the encoded input, before the stem | Plane names from `InputEncoding`. **Zero only** (a fractional mean plane is no chess position). On Engram models the CPU-computed Engram indices still see the original pieces: these units are labelled "stem-input only" there. Structural no-ops (a plane constant over the set and the reference sample) are skipped and reported. Puzzle positions carry no move history, so the history planes of the 200/210-plane encodings are reported as unsupported by the set. |
| stem | `stem.ch<NNN>` | after stem BN and activation, **before** `stemOutputTensor` is captured (`ChessNetwork.swift:882`) and before an after-stem Engram branch | the channel is gone from the trunk, the final-block skip and the feature skips alike |
| blocks | `block<i>.branch` (whole) and `block<i>.branch.ch<NNN>` | the residual branch immediately before the merge: **after** SE (both styles) and the bounded ReZero scale (`:3650`), before the skip add | the skip path (identity or 1×1 projection), a gated merge's activation and the output norm still run; with layer-norm output, removing one channel renormalizes the others at that square (reported). Masking after SE removes the channel's output, not its influence on the other channels' SE gates (stated in the report). |
| blocks | `block<i>.mid.ch<NNN>` | **the input of conv2**, in both activation styles (post-activation: after bn1+act1; pre-activation: after bn2+act2) | one definition across styles |
| blocks | `block<i>.preact.ch<NNN>` | pre-activation blocks only: after bn1+act1, the input of conv1 (and of a width-change projection, which sees the masked copy) | reproduces the kind of test made on 2026-12-05 (block-4 BN1 channel 13) |
| blocks | `block<i>.state.ch<NNN>` | the residual stream after block i (after the merge, the norm and any Engram insertion) | "where a feature lives" at each depth |
| blocks | `block<i>.se` (whole), `block<i>.se.fc1.u<NN>` | SE models only: the gate bypassed (gate 1, bias 0) or fixed to its reference mean; the SE hidden units | |
| blocks | `block<i>.skip_proj` | width-change blocks only: the projected skip | |
| tower | `tower.ch<NNN>` | after the tower-end BN/activation, **before** any feature-skip fusion | removes the tower component only; a routed head can still read the stem |
| feature skip | `feature_skip` (whole), `feature_skip.ch<NNN>` | architectures with a stem→heads skip: the routed stem edge, and the compress node's channels (one node feeds both heads) | |
| policy head | `policy.pre.ch<NNN>` | `intermediate_conv` and `fc_bottleneck`: the K intermediate channels (post-activation, in the tail's own dtype under `fp32_from_pre_bn`) | `simple_conv` has no intermediate site |
| value head | `value.conv.ch<NN>`, `value.fc1.u<NNN>` | the post-BN/post-activation conv output before flattening; the post-bias/post-activation hidden units | a value-only unit must leave the policy unchanged: checked, not measured |
| Engram | `engram<b>` (whole), `engram<b>.set.<name>`, `engram<b>.head<h>`, `engram<b>.gate` | whole branch: the gated contribution before the trunk add; feature set / head: the gathered embedding coordinates of that set's (head's) rows, before both key and value projections (so it is gone from the value and the gate alike); gate: α fixed to its reference mean, or to 1 | means are of retrieved embeddings over reference positions |

Unit names are zero-padded to the site's width (`ch042`; `ch0042` at 1,000 channels or more).

### R-mxrv's units

Pre-activation, no SE, no skip projections, no feature skip, `intermediate_conv` (128), value head 24 conv + 128
hidden:

| site | units | methods |
|---|---:|---|
| input planes | 25 | zero |
| stem channels | 128 | both |
| block branches (whole) | 5 | both |
| block branch channels | 640 | both |
| block mid channels | 640 | both |
| block pre-activation channels | 640 | both |
| block state channels | 640 | both |
| tower channels | 128 | both |
| policy intermediate channels | 128 | both |
| value conv channels / hidden units | 24 + 128 | both |

## How a unit is removed

- The site computes `select(mask, fill, x)` with a fed per-channel/per-unit mask, never `keep·x + fill` (`0·Inf` is
  NaN). `mask` and `fill` are fed in the **site's own dtype**.
- **Zero-ablation:** fill = 0 on the unit.
- **Mean-ablation:** fill = the unit's mean of the **intact, pre-mask tensor at that exact site**, per square
  (`[C, 8, 8]`; a scalar for an fc unit), in the encoder's mover-relative frame. Means are reduced **inside the
  graph** (sum and count per chunk, accumulated in fp32, rounded to the site dtype once), never by reading back
  activations. Mean replacement removes the between-position variation at each square and the unit's dependence on
  other units; it keeps only that mean.
- All sites' masks live in one graph; each pass changes only fed values. Masks are fed through the network's normal
  per-shape feed dictionary and executable feed order, set and submitted on the network's own queue, so a pass in
  flight never sees another unit's mask.
- Every mask op goes through `ForwardGraphOps`. An ablation network refuses the Core ML export recorder
  (`Purpose.inferenceExport`) but not the graph audit (`.audit`).
- Weights load through the probe's normal load path (as played), not the numerics audit's "as stored".

**The intact baseline is the ablation graph's own intact pass** (every mask off), on the same executable and the
same chunk schedule as every unit. Bit-identity with the production network is **measured, not assumed**: the run
records max |Δ logit|, rank flips and solve differences against ordinary inference on the same file, and refuses to
continue when its solves differ from `--probe-model` by more than a threshold set from the Phase 1 pilot.

**Reference sample (mean-ablation only).** 16,384 positions, one seeded position per game, from the corpus given with
`--ablation-reference-corpus`, or the model's training corpus when its lineage names exactly one and it is on this
Mac; otherwise the run refuses (zero-only and list-only runs need none). The sampler's real output is recorded: the
count, the ordered shard list, the position digest, the ply rule and the encoding. A sample short of the requested
count is refused unless `--ablation-reference-positions` is lowered to what the corpus gives.

## Scoring: in the graph

The existing probe reads back all 4,864 policy logits per position (about 1.6 GB per large-set pass) and scores on
the CPU (legal moves, softmax, sort). Over thousands of passes that dominates. The ablation graph instead computes per
position, on the GPU: the right move's logit, the log-sum-exp over the legal moves (so the NLL), the rank as the
count of legal logits above the right move's, and the value outputs. About 6 floats per position come back.

- Legal-move masks and right-move indices are computed once per run on the CPU with the existing scorer's rules
  (`SessionController+TacticalProbe.swift`) and kept resident on the GPU.
- **The existing scorer stays the reference:** a test compares in-graph rank and NLL with it on a fixed set (equal
  ranks, NLL within float tolerance), including ties, the legal-probability fallback and the NLL floor.
- The chunk composition is fixed for the run (the probe's 8,192 positions plus one remainder chunk, identical every
  pass); chunks overlap so the GPU never waits on the CPU.
- A nil rank, a GPU failure or a non-finite result fails the pass; it never enters as an ordinary loss.
- Value: a W/D/L head returns its three probabilities; a `scalar_tanh` head returns its scalar (style-aware from the
  start, no `count × 3` assumption).

## What is measured

Per pass, per puzzle: solved (the right move ranked first), rank, NLL, value outputs. Per unit, paired against the
intact pass on the same puzzles:

- **Overall:** Δ pElo (the existing maximum-likelihood rating fitted to each condition on exactly the same puzzles;
  sign ablated − intact) with a paired bootstrap interval (puzzle rows resampled, both ratings refitted; all-solved /
  none-solved / empty states explicit, never Inf or NaN in JSON); Δ solve rate with puzzles lost and gained; exact
  McNemar on the discordant pairs; mean Δ NLL with its paired interval.
- **Per breakdown cell** (13 categories, rating buckets of 400 points, every Lichess tag): Δ solve rate (lost,
  gained, denominator), exact McNemar, mean Δ NLL. **No per-cell pElo** (unstable on small cells, and the rating is
  barely identified inside a rating bucket). Cells under 30 puzzles are shown, flagged and left out of the
  correction family.
- **Value units:** the paired per-puzzle Δ of the native value (signed and absolute means, Wilcoxon signed-rank), and
  for W/D/L heads the probability shifts. **No "value accuracy":** puzzles carry no game outcome, and they hold
  almost no drawn positions, so a value map cannot see draw knowledge (stated in the report).
- **Multiple comparisons, declared before the run:** the family is one unit's breakdown table (all cells of one unit
  and method); Benjamini–Yekutieli at 5% (the tags overlap, so dependence is not assumed away); a cell is flagged
  only when its q passes **and** |Δ solve rate| ≥ 1 point. Raw and adjusted p-values are both written. No "free
  unit" label (a non-significant result is not equivalence) and no "scale-only" label; a "specialist" is a unit whose
  effect on one category differs significantly from its effect on the rest (a contrast, not one significant cell).
- **The large set is a stratified sample** (categories are disjoint sampling strata, flat per 100 rating points);
  overall Δ values reflect that design (stated in the report).
- **Tags need a loader change:** the curated JSON's `all_themes` is dropped by the Swift parser
  (`LichessProbeData.swift:120`) and is not in the set fingerprint. Add it to the shared parser and add a separate
  breakdown fingerprint, without changing existing set IDs.

## The CLI

```
DrewsChessMachine --ablation-map <model file> --ablation-out <new folder>
    [--ablation-units <selection>] [--ablation-units-file <file>] [--ablation-list-units]
    [--ablation-method zero|mean|both]
    [--ablation-set large|wide|200 | --probe-set-file <set.json>]
    [--ablation-reference-corpus <id or folder>] [--ablation-reference-positions <n>]
    [--resume]
```

- **The large set** is `~/Library/Application Support/DrewsChessMachine/OpsScripts/lichess_probes_large.json` (not
  `LichessProbeData.largeSet`, which is the bundled 200 set); `large` resolves to that file and its fingerprint, and
  is refused when the file is missing.
- **Selection grammar** (`AblationUnitSelection`, pure): an item is an exact unit name (`block3.branch.ch017`), a
  site with a trailing `.*` (`block3.mid.*`), a level keyword (`inputs`, `stem`, `blocks`, `channels`, `heads`,
  `engram`), or a range inside one site (`block3.branch.ch000-031`); `-` before an item removes it. Items apply left
  to right, starting from the empty set, or from everything when the first item is a removal; duplicates collapse;
  the result is in canonical run order. An empty result, an item naming nothing, or a range outside its site is
  refused with the nearest names. `--ablation-units-file` is read first, then `--ablation-units`.
  `--ablation-list-units` needs only the model.
- **Methods per unit:** input planes are zero only; `--ablation-method mean` skips them with a note.
- **Output** (binary, one folder per run, kept out of git; only summaries and reports are committed):
  - `manifest.json`: model path and content SHA-256, architecture, build, OS, set file and fingerprints (set and
    breakdown), puzzle count, chunk schedule, site registry version, resolved selection, methods, reference sample
    identity, means digest, the intact-vs-production comparison, schema version.
  - `puzzles.json`: the ordered puzzle index (ID, FEN, right move, rating, category, tags), so the browser can draw
    boards without the original set file.
  - `means.safetensors`.
  - `passes/<unit>.<method>.bin`: per-puzzle records (solved, rank as UInt16, NLL as Float32, value outputs as
    Float32), little-endian, with a header (schema version, row count, checksum).
  - `units.jsonl`: one summary line per finished pass (the statistics above), rebuildable from the records.
  - `exemplars/<unit>.<method>.json`: for each pass, the 25 most-costed and 25 most-gained puzzles with the network's
    top 5 moves and probabilities, intact and ablated (recorded during the pass, so the HTML report and the browser
    show exactly what the run saw).
- **Resume:** one writer per folder (an exclusive lock); each pass record is staged and published through
  `FileSafety` and validated (header, row count, value classes, checksum) before it counts, and only with its
  exemplars beside it (published first); `units.jsonl` is rebuilt from the records, never trusted alone. `--resume`
  checks the manifest's model file SHA-256, build, set fingerprints (set and breakdown), methods, reference sample
  (source, count, positions digest) and selection, and refuses any mismatch; each site's intact pass is rerun and
  must equal the stored one; means files must match the sample, the model and their own digest. Extending a run
  with more units is `--resume` with a wider selection (the manifest records the union); a narrower selection is
  refused. `--resume --ablation-summaries-only` rebuilds the recorded selection with any build. (Implemented
  2026-12-14, manifest schema 2; there is no site registry version: the model file hash and the build pin the
  sites.)
- Exit codes assigned in `CommandLineHelp`, as for the other CLIs.

## Browser (D6)

### In-app: Window ▸ Ablation Browser

Opens result folders read-only; loads `manifest.json`, `puzzles.json` and `units.jsonl` first and per-puzzle records
on demand. One SwiftUI `View` per file under `App/AblationBrowser/`; an `@Observable` model loads off the main actor.
Statistics come from the same Swift component the CLI used (`AblationSummary`); the browser never recomputes them.

First release:
- **Map:** heatmaps of unit × category / rating bucket / tag per site, colored by Δ solve rate; zero / mean toggle;
  channels ordered by index or by overall cost; unflagged cells muted.
- **Unit detail:** the overall row and the full breakdown table, both methods.
- **Puzzles:** the puzzles a unit costs or gains, sortable; selecting one draws it on the app's board with the right
  move and the recorded top moves intact and ablated (from `exemplars/`). For a puzzle outside the exemplars, a live
  forward pass with that unit's mask runs on demand when the model file at the manifest's path matches its SHA; it
  warns when the build differs and shows recorded results only when the model is missing.
- **Ranked lists:** most costly units, specialists (the contrast above), largest zero-vs-mean differences.

Second release (after the first map): compare (two units, two methods, or one unit across two checkpoints of one
lineage as a paired difference of the per-puzzle effects; across different networks only whole-network outcomes,
since channel 17 of two networks need not mean the same thing), channel clustering (computed once in
`AblationSummary` and written out, so browser and report use one order), CSV and PNG export.

### Shareable: HTML artifact

`scripts/dcm_ablation_report.py <folder> [<folder> …]` reads only `manifest.json`, `units.jsonl` and `exemplars/`
and writes `ablation.md` and a self-contained page (artifact-design and dataviz skills): heatmaps, ranked tables,
per-unit breakdowns, each unit's exemplar puzzles with Lichess links, tooltips, unit search, method toggle, light and
dark.

## Phases

Each phase: implement, build (drews-xcode-mcp), recheck plus an independent review, commit and push. Phase 1 changes
`ChessNetwork` graph builders, for which CLAUDE.md calls for the full test suite before merging, while the owner's
standing rule is to run no suite unasked: **open question Q3**.

1. **Vertical slice.** `AblationSites` with three site kinds (block branch whole and per channel, pre-activation
   channel, value fc1 unit), select masks with dtype-matched feeds, in-graph scoring against the CPU scorer, zero and
   mean (in-graph reduction), `--ablation-map` on R-mxrv with a fixed selection, records, resume.
   **Controls:** the 2026-12-05 result (on 484,000, intact 44,390 solves, channel 13 off 44,180: −210, −4.87 pElo;
   first check which tensors that copy zeroed), one value-only unit (policy unchanged), one structural no-op
   (identity result); the channel-13 control alone runs on the large set, where its numbers were measured (D7).
   **Pilot timing** on the wide set (D7), alone and beside a trainer: setup, reference means,
   masked forward, scoring, statistics, writes, peak memory, trainer slowdown. The measured wall time replaces every
   estimate here.
   Tests (`AblationSitesTests`): the intact pass vs production outputs (measured, with the tolerance); hand-edited
   oracles (a post-BN channel: zero its BN γ **and** β; a branch-output fixture with a non-zero SE bias, ReZero and a
   projected skip, asserting the contribution at the add and the surviving skip); mean fills checked at selected and
   untouched entries on identifiable positions; production graphs unchanged.
2. **Full site registry.** Every site in the table, for every architecture feature (both block styles, width
   transitions, both SE styles, ReZero, both output norms, feature skips, the policy head styles, the scalar value
   head, both policy tail precisions, Engram with both gate modes, partial final chunks). Tests per feature on small
   fixtures; the registry-vs-architecture check.
3. **Selection, sets, statistics.** `AblationUnitSelection` (every grammar form, ranges, removals, empty and unknown
   refused); set choice and the `all_themes` loader change; `AblationSummary` (bootstrap Δ pElo, exact McNemar, NLL
   intervals, Wilcoxon, BY correction, the specialist contrast) tested against hand-worked cases.
4. **In-app browser, first release.** Map, unit detail, puzzles with exemplars and the on-demand live pass, ranked
   lists. Tests for the browser model (loading, refusal of mismatched sets, filtering, ordering); views checked by
   screenshot.
5. **HTML report.**
6. **First maps (D7: wide set first):** R-mxrv 782,000 on the wide set (inputs, block branches and heads first; the
   channel sites after that first map shows they are worth it); then the large set, compared with the wide map; the browser's second release; then
   614,000 / 300,000 and an Engram run (replacing `ablate.py`). Add the map to the `dcm-network-analysis` skill.

## Validation

- The Phase 1 controls reproduce (channel 13, value-only, no-op) and the intact baseline is within tolerance of
  `--probe-model`.
- In-graph rank and NLL equal the CPU scorer on the test set.
- Re-running one unit gives identical records.
- An interrupted run resumes to the same records and summaries as an uninterrupted one.
- Removing every block branch reproduces an explicit weight-edited reference (each branch's last stage zeroed by γ and
  β, keeping skip projections, merges, norms and the tower-end BN), not a "stem and heads only" network.

## Cost

Not estimated until the Phase 1 pilot measures it. Known inputs: an ordinary large-set probe pass on R-mxrv took
2.5–2.7 s of GPU time including readback (measured 2026-12-12 beside two trainers; over the 790 passes in R-mxrv's
probe log, median 1.7 s, range 1.1–12.9 s), plus CPU scoring that this plan moves into the graph. Per-puzzle records
are about 11 B × 90,378 ≈ 1 MB per pass, a few GB per full map, kept out of git.

## Open questions

- Q1: Resample-ablation (another position's activation) stays out of scope unless zero and mean disagree a lot.
- Q2: Pairs of units (interactions) are out of scope.
- Q3: The full test suite after Phase 1's graph-builder change (CLAUDE.md) vs the owner's rule to run no suite unasked.

## Changes from revision 1 (review findings)

- Sites placed exactly (stem before its capture; branch after SE and ReZero; mid = conv2 input in both styles; tower
  before fusion); new sites: pre-activation conv1 input, residual state per block, SE, skip projection, feature skip,
  Engram head and gate; units come from one builder-filled registry.
- `select` masks in the site dtype; the intact baseline is the ablation graph's own intact pass; bit-identity measured.
- Hand-zeroed oracle corrected (BN γ and β); all-branches-off oracle corrected; the channel-13 control moved to the
  pre-activation site it actually was.
- Input planes zero only, labelled stem-input only on Engram models; structural no-ops skipped.
- In-graph scoring (removes ~1.6 GB of readback and the CPU fold per pass); means reduced in the graph.
- Statistics: no per-cell pElo; bootstrap overall Δ pElo; exact McNemar; BY with a minimum effect; no value-accuracy,
  free-unit or scale-only labels; specialist = a contrast; the `all_themes` loader change.
- Large-set path explicit; selection grammar unambiguous; binary records out of git; puzzle index and exemplars
  stored; resume validated and locked.
- Cost replaced by a pilot; browser split into a first and a second release; phases start with a verified vertical
  slice.
