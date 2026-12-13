# Network ablation map

Owner request 2026-12-12: a tool that knocks out each piece of a network in turn, runs the large puzzle set with
each piece removed, and maps what each piece is for: the network's strengths and weaknesses by theme, rating and
Lichess tag. Status: **planned, not started** (waiting for the owner's "start").

## Decisions (owner, 2026-12-12)

- **D1 Granularity, all four levels:** whole blocks; every channel; input planes; head parts.
- **D2 Method, both:** zero-ablation and mean-ablation, every unit run twice.
- **D3 In the app, as a CLI:** one load of the model, ablations applied inside the network graph, the large set run
  in-process. No rewritten model files. (Replaces one-off file rewriting such as
  `experiments/20261209-engram-series-analysis/ablate.py` and the hand-made block-4 channel-13 copy of 2026-12-05.)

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

Per pass, per puzzle of the large set (90,378 puzzles, `lichess_probes_large.json`): rank of the right move (1 =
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
    [--ablation-levels inputs,stem,blocks,channels,heads,engram] [--ablation-method zero|mean|both]
    [--probe-set-file <set.json>] [--ablation-reference-corpus <id or folder>] [--ablation-reference-positions <n>]
    [--resume]
```

Defaults: every level, both methods, the large set, the model's training corpus, 16,384 positions. The output folder
holds `manifest.json` (model, build, units in order, reference sample, set fingerprint), `means.safetensors`, one
per-puzzle record per pass, and `units.jsonl` (one summary line per pass). `--resume` continues a stopped run, skipping
passes whose records exist; a finished pass is never redone. Refuses an existing folder without `--resume`.

## Report

`scripts/dcm_ablation_report.py <folder>` (reads only the app's output) writes `ablation.md` and an artifact page:
- block × category and input plane × category heatmaps (Δ solve rate), zero and mean side by side;
- channel × category heatmap per site, channels ordered by clustering on their theme profiles;
- ranked tables: the units whose removal costs most overall; "specialists" (large cost on one category or tag, small
  overall); "free" units (nothing measurable anywhere);
- where zero and mean disagree (a unit that matters only through its scale);
- value-head units: Δ W/D/L and value accuracy;
- links each finding to its puzzles (ids, ratings, tags).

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
4. **Report.** `dcm_ablation_report.py` + artifact page (artifact-design skill); paired statistics shared with
   `experiments/20261209-engram-series-analysis/analyze.py` (one implementation).
5. **First map: R-mxrv 782,000**, then 614,000 (best) and 300,000 for how specialization changes; an Engram run to
   replace `ablate.py`. Add the map to the `dcm-network-analysis` skill.

## Validation

- P1 bit-identity and hand-zeroed equivalence tests pass; production graph node counts unchanged.
- The intact pass's pElo / NLL equal `--probe-model --probe-set-file` on the same file and build.
- Re-running one unit gives identical records (determinism of the forward pass on this Mac).
- The block-4 BN1 channel-13 result of 2026-12-05 (~5 pElo) is reproduced as that channel's zero-ablation row on the
  484,000 checkpoint.
- Zero-ablating every block branch at once reproduces the stem-and-heads-only network's pass.

## Cost

R-mxrv: one large-set pass ≈ 2.3 s of GPU plus little CPU once positions are cached → 3,693 passes ≈ 2.5–3 hours per
model, beside the trainers (they slow while it runs). Bigger models scale with parameters; `--ablation-levels`
narrows a run.

## Open questions

- Q1: Mean-ablation for whole blocks uses the branch's per-square mean; resample-ablation (another position's
  activation) is an alternative — add later only if mean and zero disagree a lot.
- Q2: Pairs of units (interactions) are out of scope; the map is one unit at a time.
