# Network ablation map

Owner request 2026-12-12: a tool that knocks out each piece of a network in turn (all of them, or the ones chosen), runs the large puzzle set with
each piece removed (or the wide set, when chosen), and maps what each piece is for: the network's strengths and weaknesses by theme, rating and
Lichess tag. Status: **planned, not started** (waiting for the owner's "start").

## Decisions (owner, 2026-12-12)

- **D1 Granularity, all four levels:** whole blocks; every channel; input planes; head parts.
- **D2 Method, both:** zero-ablation and mean-ablation, every unit run twice.
- **D3 In the app, as a CLI:** one load of the model, ablations applied inside the network graph, the puzzle set run
  in-process. No rewritten model files. (Replaces one-off file rewriting such as
  `experiments/20261209-engram-series-analysis/ablate.py` and the hand-made block-4 channel-13 copy of 2026-12-05.)
- **D4 Every analysis type available, and pick and choose:** all levels, both methods and every measure are always
  available; a run may select any subset of pieces (by level, site, block, channel range or an explicit list) and
  either method or both.
- **D5 Choice of puzzle set:** the large set by default; the wide set (or the 200 set, or any curated set file) when
  chosen.
- **D6 A browser for the results, both forms:** an in-app window with the full data and board drill-down, and a
  shareable HTML artifact of the summaries.

## What a unit is

A unit is one piece that can be removed on its own. Units come from the model's own architecture (the plan of
`ArchitectureDescription` / `weightTensorPlan()`), never from a list kept here, so every architecture (block groups,
heterogeneous widths, SE, Engram) is covered. On R-mxrv (5 blocks × 128 channels, basic25, intermediate-conv policy
head, value head 24 conv channels + 128 hidden units):

| level | unit | site (where the mask acts) | R-mxrv count |
|---|---|---|---:|
| input planes | one input plane | the encoded input, before the stem | 25 |
| stem | one stem output channel | stem output (the trunk's first state) | 128 |
| blocks | one residual block's whole branch | branch output, before the skip add | 5 |
| channels | one channel inside a block (mid-branch) | output of the block's first conv stage (after BN and activation) | 640 |
| channels | one channel of a block's branch output | branch output, before the skip add | 640 |
| channels | one channel of the tower output | tower output (what both heads read) | 128 |
| head parts | one policy-head intermediate channel | policy head, before its final projection | 128 |
| head parts | one value-head conv channel | value head conv output | 24 |
| head parts | one value-head hidden unit | value fc1 output | 128 |
| Engram (Engram models only) | one branch; one feature set | branch contribution; that set's rows | per model |

R-mxrv: 1,846 units × 2 methods = 3,692 large-set passes, plus the intact pass.

## How a unit is removed

At each site the graph computes `x' = keep ⊙ x + fill`, with `keep` and `fill` fed per pass (shape `[1, C, 1, 1]` for
channels, `[1, C, 8, 8]` for fills, `[1, N]` for fc units).

- **Intact:** keep = 1, fill = 0 everywhere. Must give bit-identical outputs to the plain network (P1 test).
- **Zero-ablation:** keep = 0, fill = 0 for the unit's channels.
- **Mean-ablation:** keep = 0, fill = the unit's mean activation, **per square** (`[C, 8, 8]` for a channel, so the
  spatial prior a channel carries stays; a scalar for an fc unit), measured over a reference sample (below). Removes
  the information the piece carries without shifting the scale downstream.
- Whole block: every channel of its branch output at once (zero = the block contributes nothing; the skip carries
  the trunk through).
- One graph with every site's mask built once; each pass only changes fed values, so nothing is rebuilt per unit.
  Production networks build no sites (the `AnalysisTapRecorder` pattern: nil → no nodes, byte-identical graphs).
  An ablation network refuses an `InferenceGraphRecorder` (Core ML export never sees it).

**Reference sample for the means:** 16,384 positions, one seeded position per game from the model's training corpus
(the sampler `--analyze-engram --corpus` uses), never puzzle positions, so a mean says nothing about the puzzles.
The means and the sample's identity (corpus, seed, positions) are written to the output.

## What is measured

Per pass, per puzzle of the chosen set (large: 90,378 puzzles, `lichess_probes_large.json`; wide: 4,435; 200; or a
curated set file): rank of the right move (1 =
solved), NLL of the right move, and the value head's W/D/L — the compact per-puzzle record `probe_all.py` already
uses. Positions are encoded once per run and reused by every pass.

Per unit, against the intact pass (paired, the same puzzles):
- overall: Δ pElo (the probe's MLE rating), Δ NLL, puzzles lost / gained, McNemar z;
- per category (13), per rating bucket (5), per Lichess tag (all 73 `all_themes` tags: phase, mate, crushing vs
  advantage, short / long / veryLong, motifs, …);
- value head: Δ mean W/D/L and value accuracy (the side to move should be winning in a puzzle) — value-head units
  change only the value, never the move choice, so this is their measure.

Multiple comparisons: thousands of unit × theme cells. Each cell carries its paired interval; the report flags a cell
only after Benjamini–Hochberg control at 5% across that table.

## The CLI

```
DrewsChessMachine --ablation-map <model file> --ablation-out <new folder>
    [--ablation-units <selection>] [--ablation-units-file <file>] [--ablation-list-units]
    [--ablation-method zero|mean|both]
    [--ablation-set large|wide|200 | --probe-set-file <set.json>]
    [--ablation-reference-corpus <id or folder>] [--ablation-reference-positions <n>]
    [--resume]
```

Defaults: every unit, both methods, the large set, the model's training corpus, 16,384 positions.

**Selecting units (D4).** `--ablation-list-units` prints the model's unit names (one per line, in run order) and
exits, so a selection can be written against them. Unit names are stable and readable: `input.plane07`,
`stem.ch042`, `block3`, `block3.mid.ch017`, `block3.out.ch017`, `tower.ch100`, `policy.ch005`, `value.conv.ch12`,
`value.fc1.u077`, `engram0`, `engram0.set.file`. `--ablation-units` takes a comma-separated selection; each item is a
level (`inputs`, `stem`, `blocks`, `channels`, `heads`, `engram`), a site (`block3.mid`, `tower`, `value.fc1`), a
unit, or a range (`block3.out.ch000-031`, `input.plane00-11`); a leading `-` removes items
(`channels,-block0`). `--ablation-units-file` reads the same items one per line. The selection is resolved against
the model's units before anything runs; an item that names no unit is refused with the list of near names, never
skipped. The manifest records the selection and the units it resolved to.

**Choosing the set (D5).** `--ablation-set large` (default), `wide` or `200`, or `--probe-set-file` for any curated
set; the set's fingerprint is in the manifest, and the browser refuses to compare runs on different sets. The output folder
holds `manifest.json` (model, build, units in order, reference sample, set fingerprint), `means.safetensors`, one
per-puzzle record per pass, and `units.jsonl` (one summary line per pass). `--resume` continues a stopped run, skipping
passes whose records exist; a finished pass is never redone. Refuses an existing folder without `--resume`.

## Browser (D6)

### In-app: Window ▸ Ablation Browser

Opens one or more ablation output folders (read only; `manifest.json` identifies each). One SwiftUI window, one
`View` struct per file under `App/AblationBrowser/`, data loaded off the main actor into an `@Observable` model.

- **Map:** heatmaps of unit × breakdown (category, rating bucket, Lichess tag), per site, colored by the change in
  solve rate; zero / mean / their difference as a toggle. Channels can be ordered by index, by overall cost, or by
  clustering on their theme profiles. Cells failing the false-discovery control are drawn muted.
- **Unit detail:** select a unit (click a cell or row, or search its name): overall Δ pElo / Δ NLL / lost / gained /
  McNemar z, and its full table by category, rating bucket and every tag, both methods side by side.
- **Puzzles:** the puzzles a unit costs or gains, sortable by rating, theme, tag or NLL change; selecting one draws it
  on the app's board view with the right move and the network's top moves (with probabilities) intact and ablated.
  The ablated moves come from a single forward pass in the browser with that unit's mask (the same graph sites, the
  model and means from the folder), so nothing per-move is stored.
- **Compare:** two units, two methods, or the same unit across two folders (checkpoints or models on the same set):
  the difference tables and a scatter of per-theme effects.
- **Ranked lists:** most costly units, specialists, free units, zero-vs-mean disagreements; each row opens the unit.
- Export: the current table as CSV; the current view's figure as PNG.

### Shareable: HTML artifact

`scripts/dcm_ablation_report.py <folder> [<folder> …]` (reads only the app's output) writes `ablation.md` and a
self-contained HTML page for publishing (artifact-design and dataviz skills), from summaries only — the per-puzzle
records stay in the folder:
- block × category and input plane × category heatmaps (Δ solve rate), zero and mean side by side;
- channel × category heatmap per site, channels ordered by clustering on their theme profiles;
- ranked tables: the units whose removal costs most overall; "specialists" (large cost on one category or tag, small
  overall); "free" units (nothing measurable anywhere);
- where zero and mean disagree (a unit that matters only through its scale);
- value-head units: Δ W/D/L and value accuracy;
- per unit: the full category / rating / tag table, and its 25 most-costed puzzles (id, rating, tags, Lichess link);
- interactive: hover tooltips, unit search, method toggle; light and dark mode.

## Phases

Each phase: implement, build (drews-xcode-mcp), recheck + Codex review, commit and push; tests run per the owner's
test rules (focused classes only, no full suite unless asked).

1. **Ablation sites in the graph.** `AblationSites` (like `AnalysisTapRecorder`) passed to `ChessNetwork` builders;
   masks at every site in the table; unit enumeration from the architecture. Tests (`AblationSitesTests`): intact
   masks give bit-identical policy and value to the plain network on fixed positions; zero-ablating one conv output
   channel equals a network whose weights for that channel (and its BN β) were zeroed by hand; mean-ablation with the
   fill set to a channel's measured mean leaves that channel's mean unchanged; a production network builds no site
   nodes (graph node count unchanged).
2. **Reference means.** Sample the reference positions, measure every site's per-square means through the taps; tests:
   seeded sample is reproducible; means match a CPU reduction of the tapped activations.
3. **`--ablation-map` CLI.** Encode the set once; intact pass; every unit × method; records, `units.jsonl`, resume;
   exit codes and refusals (`CommandLineHelp`); `--describe-model`-style identity checks. Tests: a tiny model's map
   over a tiny set — unit list, record count, resume skips finished passes, intact pass equals `--probe-model`.
   Unit selection grammar (`AblationUnitSelection`, pure; tests for every item form, ranges, removals, unknown names
   refused, order kept) and set choice.
4. **Statistics in the app.** The per-unit paired statistics and breakdowns (Δ pElo, Δ NLL, McNemar, per category /
   rating / tag, false-discovery control) computed once in Swift (`AblationSummary`, pure, tested against hand-worked
   cases) and written to `units.jsonl`, so the browser and the HTML report read the same numbers and never recompute
   them.
5. **In-app Ablation Browser.** Map, unit detail, puzzles with board drill-down and live ablated forward pass,
   compare, ranked lists, export. Tests for the browser model (folder loading, refusal of mismatched sets, filtering
   and ordering); views checked by screenshot.
6. **HTML report.** `dcm_ablation_report.py` + artifact page from `units.jsonl` and the manifest.
7. **First maps: R-mxrv 782,000** on the large set, then 614,000 (best) and 300,000 for how specialization changes,
   and one wide-set run to compare sets; an Engram run to replace `ablate.py`. Add the map to the
   `dcm-network-analysis` skill.

## Validation

- P1 bit-identity and hand-zeroed equivalence tests pass; production graph node counts unchanged.
- The intact pass's pElo / NLL equal `--probe-model --probe-set-file` on the same file and build.
- Re-running one unit gives identical records (determinism of the forward pass on this Mac).
- The block-4 BN1 channel-13 result of 2026-12-05 (~5 pElo) is reproduced as that channel's zero-ablation row on the
  484,000 checkpoint.
- Zero-ablating every block branch at once reproduces the stem-and-heads-only network's pass.

## Cost

R-mxrv: one large-set pass ≈ 2.3 s of GPU plus little CPU once positions are cached → 3,693 passes ≈ 2.5–3 hours per
model, beside the trainers (they slow while it runs); on the wide set (4,435 puzzles) about 10 minutes. Bigger models
scale with parameters; `--ablation-units` narrows a run.

## Open questions

- Q1: Mean-ablation for whole blocks uses the branch's per-square mean; resample-ablation (another position's
  activation) is an alternative — add later only if mean and zero disagree a lot.
- Q2: Pairs of units (interactions) are out of scope; the map is one unit at a time.
