# Ablation browser, second release: puzzle types, similarity, spatial units, propagation, 3D

Owner request 2026-12-13. Builds on `NETWORK_ABLATION_MAP_PLAN.md` (the map, its run folders and the first
browser) and replaces that plan's "second release" line. Status: **proposed**; implementation starts after the
review fixes of the first release land.

## What the owner asked for, and the answer

| # | Request | Feasible? | Data needed | Where |
|---|---|---|---|---|
| R1 | Per unit: which puzzle types it affects, net and split into lost / gained | Yes, data on disk | `breakdowns.jsonl` cells (solved, lost, gained, q per theme / category / rating) | Unit detail |
| R2 | Similarity of units' behaviour when ablated | Yes | per-puzzle effect vectors from the pass records | New Similarity view |
| R3 | Dismiss the overlay after tapping the heat grid | Yes (bug) | — | Heat canvas |
| R4 | A heat grid of units × puzzle types, losses and gains as two grids | Yes, data on disk | `breakdowns.jsonl` | New Theme grid view |
| R5 | What each named tensor is | Yes | `ArchitectureDescription` (the one description of every site) | Glossary + tooltips |
| R6 | Ablate single ranks / files / squares of the 8×8, not only channels | Yes, new map runs | new unit kinds | Map CLI + browser |
| R7 | Means, norms and similar for every unit | Yes | reference-sample activation statistics + weights | Unit detail |
| R8 | How an ablation changes the rest of the network | Yes, new map runs | per-site activation deltas (`.siteSums` readback exists) | Propagation view |
| R9 | 3D view of the network | Yes, after R8 | R7 + R8 | 3D window |
| R10 | What each input plane is | Yes | `InputEncoding` plane names and meanings | Everywhere a plane shows |
| R11 | Pick one or several puzzle types (click / hover / multi-select) and see which parts of the whole model affect them most, visually and as exact numbers | Yes, data on disk | pass records (per-puzzle solve bits) + puzzle themes | Model-wide puzzle filter |
| R12 | The same, filtered by puzzle rating range | Yes, data on disk | pass records + puzzle ratings | Same filter |

## Design

### R1 / R4 — puzzle types (no new runs)

- Unit detail gets a **theme profile**: for each theme with ≥ 30 puzzles, Δ solve rate, lost, gained, q, flagged.
  Two sortable bars per theme (lost to the left, gained to the right) and the net; specialist themes (Welch
  contrast, q < 0.05) marked.
- **Theme grids** (new view): rows = units of the selected site(s), columns = themes (grouped: tactics, mates,
  phases, endgame kinds, lengths, rating bands). Two grids side by side: losses (red scale, lost / theme size)
  and gains (blue scale). Same zero / mean toggle as the site map. Click a cell: that unit × theme's puzzles in
  the exemplar list (filtered from the pass record, not just the stored 25).
- A **theme-first lookup**: pick a theme, get the units that carry it ranked by specificity (theme Δ rate minus
  overall Δ rate, q < 0.01) — the table posted 2026-12-13 (block2.state ch011 promotion, block0.state ch035
  zugzwang, block0.state ch018 mates, block2.state ch073 hanging pieces).

### R2 — similarity

- Effect vector per pass: per-puzzle Δ NLL of the right move (from the pass record and the site's intact record;
  90,378 floats on the large set). Also the cheap profile vector: Δ solve rate per theme (73 + 13 + 7).
- Similarity: Pearson correlation of effect vectors (cosine of the centred vectors), computed with Accelerate
  (`cblas_sgemm` on the standardized matrix: 3,126 units × 90,378 puzzles ≈ 1.1 GB fp32 for map 4 — streamed in
  blocks of units so peak memory stays under 1 GB) and written once per run as `similarity/<method>.bin`.
- Views: nearest neighbours of the selected unit (top 20 with r), a clustered heat map of a site's channels
  (average-linkage hierarchical clustering on 1 − r; the first release's deferred clustering), and "channels
  that behave like ch015" across blocks (the residual stream carries the same channel number forward).

### R11 / R12 — a puzzle filter over the whole model

- One filter, shared by every view: a set of puzzle types (click a theme anywhere — theme profile, theme grid,
  a legend — to add it; hover previews it; any / all of the selected types) and a rating range (a two-handled
  slider over the set's ratings, plus the seven bands as presets).
- With a filter on, every unit's numbers are recomputed **for the filtered puzzles only**, from the pass records'
  per-puzzle solve bits and the site's intact bits: solved, lost, gained, Δ solve rate, exact McNemar p, and the
  BY q across the units shown. The site map, heat strips and ranked lists recolour by that; the 3D view (R9)
  colours by it too. Bitsets (90,378 puzzles = 1.4 KB per pass) make a full recompute over 6,217 passes a few
  milliseconds; the records are memory-mapped, loaded once.
- Exact numbers: a table of the top units for the filter (Δ solved, lost / gained, Δ rate, q, the unit's
  overall Δ rate for contrast, and specificity = filtered Δ rate − overall Δ rate), sortable, exportable as CSV;
  clicking a row shows that unit's filtered puzzles on the exemplar board.
- Small filters are flagged: fewer than 30 puzzles shows counts only, no p-values.

### R3 — overlay

The tap overlay on the heat canvas closes on Escape, a click outside it, a close button, and on selecting
another cell; never stays stuck.

### R5 / R10 — what things are

- Site glossary from `ArchitectureDescription` (single source; no second description): for each site, the
  tensor it masks, its shape, where it sits (e.g. "block 1 state: the residual stream after block 1's add, the
  input to block 2"), and what zero / mean ablation means there. Shown as a sidebar section and as tooltips on
  site names, unit names and heat-strip rows.
- Input planes: name and meaning per plane from `InputEncoding` (e.g. "plane 11: opponent's king", "plane 24:
  all ones — board-edge marker for zero-padded convolutions", "planes 18-19: threefold repetition counts"),
  extended where `InputEncoding+ChannelNames` has only names. One table in `InputEncoding`, used by the board
  views, the analyzer labels and the browser.

### R6 — spatial units

New unit kinds per site, all channels at once: `<site>.rank<r>` (8), `<site>.file<f>` (8), `<site>.sq<a1..h8>`
(64), and optionally a channel × rank / file cross (`<site>.ch<c>.rank<r>`, 1,024 per 128-channel site — run only
on request). Masks: keep becomes `[1,C,8,8]` (spatial pattern), fill stays `[1,C,8,8]` (mean per channel per
square). The intact-vs-production check covers the new keep shape. Board-frame note: squares are in the
encoder's frame (flipped for black), reported both ways. Browser: an 8×8 board heat map per site for rank /
file / square units.

### R7 — statistics per unit

Reference-sample activation statistics per site and channel (and per square): mean, standard deviation, mean
|x|, L2 norm, fraction > 0, max — computed with the means pass (one extra readback) and stored as
`stats/<site>.json`. Plus the unit's weights from the existing analyzers (incoming / outgoing kernel norms, BN
γ / β, β/|γ|). Shown in unit detail beside the ablation result, so "constant-offset channel" (high |mean|, low
std) is visible directly.

### R8 — propagation (how an ablation changes the rest of the network)

For each ablated unit, the change at every later site: per channel, mean over puzzles of |Δ activation| relative
to that channel's reference standard deviation, plus each site's relative L2 change. Uses the existing
`.siteSums` readback extended to sums of squares and of |Δ| (on the GPU, so nothing large comes back). Stored as
`propagation/<unit>.<method>.bin` (~15 sites × 128 channels × 4 B = 8 KB per pass; 50 MB for map 4). Cost: one
extra readback per pass, measured before committing to it on the large set. Views: a downstream heat map (sites ×
channels) for the selected unit, and "what feeds this channel" (units whose removal changes it most).

### R9 — 3D view

Feasible with SceneKit (or RealityKit) instancing: each site an 8×8 × C slab of cubes (≈ 15 sites × 128 × 64 ≈
123,000 instances — fine with instancing), stacked along the forward path, Engram branches as side slabs. Colour
and size from one chosen quantity: activation mean / std (R7), the selected unit's propagation (R8), or ablation
cost. Orbit, zoom, slice by channel or by square, click a cube to select its unit. Built after R7 / R8, since
without them it has nothing new to show.

## Phases (each: build → targeted tests → recheck + Codex + fresh-agent review → commit → push)

1. R3, R5, R10 (overlay fix, glossary, plane meanings).
2. R1, R4, R11, R12 (theme profile, theme grids, the model-wide puzzle-type and rating filter).
3. R2 (similarity files, neighbours, clustering).
4. R7 (activation statistics in the means pass; weights stats in detail).
5. R6 (spatial units; a spatial map of R-mxrv 782,000 on the wide set first).
6. R8 (propagation readback; timing measured on the wide set before the large set).
7. R9 (3D window).

## Validation

- R1 / R4: for a map-4 unit, the theme cells shown equal `breakdowns.jsonl`; the specificity table reproduces
  the 2026-12-13 one.
- R11 / R12: with one theme selected and the full rating range, every unit's filtered numbers equal its
  `breakdowns.jsonl` cell for that theme; a rating-band preset equals the rating cell; a two-theme "any" filter
  equals a CPU recount from the records; the recompute over map 4 is timed (target under 100 ms).
- R2: correlation of a unit with itself = 1; with its zero / mean pair checked by hand on 3 units; blocked
  computation equals a single-block one bit for bit on a small run.
- R5 / R10: every site and plane of every architecture in `Presets/` has a description (test iterates them).
- R6: the intact check passes with the spatial keep shape; a rank unit equals zeroing that rank by hand in a
  production network (oracle test); all-ranks-together equals the whole site.
- R7: statistics equal a CPU computation over the same reference sample on a small network.
- R8: for a unit, the propagated deltas equal a production network with the unit removed by hand, read through
  the analysis taps.
- R9: the scene's instance count and colours match R7 / R8 data for a small network (test); screenshot check.
- Every phase: all `Ablation*` test classes pass; the full suite before the last commit.

## Candidate analyses beyond the browser (2026-12-14)

Owner asked for creative ideas from three independent sources: this session (C), Codex (X) and agy (A). Each
wrote its list without seeing the others' (the full lists and the shared prompt are in
`analysis-ideas-20261214/`). Merged and ranked here by value for cost; the owner picks which become phases.

| # | Analysis | What it reveals | Data / cost | Proposed by |
|---|---|---|---|---|
| 1 | Puzzle learning and forgetting across checkpoints | durable solves, flips with the LR cycle, late learning, persistent misses | probe every 20k steps on the wide set; minutes | C X A |
| 2 | Failure atlas / persistent miss clusters | which motifs, phases, move types the net never gets | reuses #1 + board labels; CPU minutes | C X A |
| 3 | Where Engram file memory earns its keep | genuine new solves vs restored ones, by open file, ray length, first blocker | existing paired records + board labels; CPU minutes | X A |
| 4 | Dose-response for "harmful" units (block1.branch ch011) | whether removing it helps beyond puzzles, offset vs signal | tens of passes + ordinary game positions; GPU minutes | X A |
| 5 | Linear probes for chess concepts per block | where material, attacks, pins, passed pawns, king safety become readable | one shared activation dump (10-20k positions) + CPU fits | C X A |
| 6 | Logit lens / tuned lens per block | how early the right move is known; reversals in late blocks | same dump; minutes | C X A |
| 7 | Channel feature cards (top-activating boards + matched quiet ones) | what a channel responds to | same dump; minutes | C X A |
| 8 | Board saliency (occlusion, gradient × input on solution − rival logit) | which squares decided the move | 64 passes per puzzle or a gradient capture; seconds-minutes | C X A |
| 9 | Policy vs value: does value prefer the move policy missed? calibration | head disagreement, over/under-confidence by phase | two child evaluations per miss; minutes | C X A |
| 10 | What wrong move wins (rival classification) | the training data a fix needs | one pass exporting chosen move + logits; CPU minutes | C X |
| 11 | CKA and channel identity across checkpoints, runs, architectures | stable vs reorganizing layers; whether Engram changes the trunk | same dump; minutes | C X A |
| 12 | Minimal board edits that flip a decision + activation patching | where decisive information travels | pair mining + injection hook; minutes once built | C X A |
| 13 | Pairwise / cumulative ablations | backup circuits, substitutes, cancellation | tens of passes; GPU minutes | C X A |
| 14 | Training dynamics folded on the LR cycle | what changes at peaks; telemetry joined to #1 | existing logs; CPU minutes | X A |
| 15 | Checkpoint averaging (soup / SWA) across LR troughs | possible free strength; basin connectivity | average a few checkpoints, probe; seconds of GPU | A |
| 16 | Left-right mirror invariance | learned file biases, augmentation value | one pass on eligible positions | X A |
| 17 | Illegal-move mass anatomy | which near-legal moves soak up probability | one pass + rule labels | X A |
| 18 | Multi-ply puzzle continuation | recognition vs follow-through failures | full puzzle lines; minutes | X A |
| 19 | Puzzle gains vs ordinary play | screen interventions before training time | 5-10 settings on held-out corpus; minutes | X |
| 20 | Engram key frequency, collisions, generalization to rare keys | interference and memorization limits | analyzer key accounting; CPU tens of minutes | X A |
| 21 | Stockfish centipawn-loss curves | blunder size by phase and rating, beyond solve/miss | external engine evaluations; hours of CPU | A |
| 22 | Negative-advantage signal audit | what the unlikelihood loss pushes on, in replay data | replay batches; minutes | A |
| 23 | Weight spectra, effective rank, residual dimensionality | capacity use; collinear channel twins | weights + dump; CPU minutes | C A |
| 24 | Unit card / puzzle card / position microscope (UI) | one place for every lens on a unit or a puzzle | builds on the browser | C X A |

Shared prerequisite: one activation-dump command (sampled positions × every site, written once per checkpoint)
unlocks #5, #6, #7, #11 and #23. All three lists suggest starting with #1-#4, which need little or no new GPU work.
