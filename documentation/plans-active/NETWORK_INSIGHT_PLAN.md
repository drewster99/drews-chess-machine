# Network insight tools: ablation browser second release and interpretability analyses

Owner requests 2026-12-13 / 2026-12-14. Builds on `NETWORK_ABLATION_MAP_PLAN.md` (the ablation map, its run
folders and the first browser). Status: **planned** (owner 2026-12-14: do every item the owner asked for, plus every
analysis all three idea lists proposed, folding them together where they overlap); implementation starts after
the first release's review fixes land.

## Scope

Two sources, numbered so every later reference is unambiguous:

- **R1-R12**: what the owner asked for (2026-12-13/14).
- **A1-A11**: the analyses proposed independently by all three idea lists (this session, Codex, agy;
  `analysis-ideas-20261214/`). Their numbers in the merged candidate table at the end are given as "cand. #".
- **B1-B6**: candidates proposed by one or two lists that the owner added on 2026-12-14.

| ID | Item | Folded into | Phase |
|---|---|---|---|
| R1 | Per unit: puzzle types affected, net and split into lost / gained | Puzzle-type views | 2 |
| R2 | Similarity of units' behaviour when ablated | Similarity | 4 |
| R3 | Dismiss the heat-grid overlay | Basics | 1 |
| R4 | Unit × puzzle-type heat grids, losses and gains separately | Puzzle-type views | 2 |
| R5 | What each named tensor (site) is | Basics | 1 |
| R6 | Ablate single ranks / files / squares of the 8×8 | Spatial units | 6 |
| R7 | Means, norms and similar for every unit | Activation statistics + feature cards | 5 |
| R8 | How an ablation changes the rest of the network | Propagation + patching | 8 |
| R9 | 3D view of the network | 3D | 11 |
| R10 | What each input plane is | Basics | 1 |
| R11 | Pick puzzle types (click / hover / multi-select); see which parts of the model affect them, visually and exactly | Puzzle filter | 2 |
| R12 | The same with a puzzle rating range | Puzzle filter | 2 |
| A1 | Puzzle learning and forgetting across checkpoints (cand. #1) | Checkpoint history | 3 |
| A2 | Failure atlas: persistent miss clusters, with the move played instead (cand. #2, #10) | Checkpoint history | 3 |
| A3 | Linear probes for chess concepts per block (cand. #5) | Concept probes | 7 |
| A4 | Logit lens / tuned lens per block (cand. #6) | Concept probes | 7 |
| A5 | Channel feature cards: top-activating boards and matched quiet ones (cand. #7) | Activation statistics + feature cards | 5 |
| A6 | Board saliency for a chosen move (cand. #8) | Saliency + heads | 9 |
| A7 | Policy vs value disagreement and calibration (cand. #9) | Saliency + heads | 9 |
| A8 | Representation similarity (CKA) and channel identity across checkpoints, runs, architectures (cand. #11) | Concept probes | 7 |
| A9 | Minimal board edits that flip a decision, and activation patching on them (cand. #12) | Propagation + patching | 8 |
| A10 | Pairwise and cumulative ablations (cand. #13) | Similarity | 4 |
| A11 | Unit card, puzzle card, position microscope (cand. #24) | Cards | 10 |
| B1 | Stockfish centipawn loss of the played move vs the right move, by phase, theme, rating (cand. #21; owner 2026-12-14) | Checkpoint history | 3 |
| B2 | Checkpoint averaging across LR troughs: does an average of nearby checkpoints play better? (cand. #15) | Checkpoint history | 3 |
| B3 | Dose-response for "harmful" units (block1.branch ch011 first), checked on ordinary game positions as well as puzzles (cand. #4 + #19) | Similarity | 4 |
| B4 | Where Engram file memory earns its keep, by board geometry (cand. #3) | Checkpoint history | 3 |
| B5 | Training dynamics folded on the LR cycle, joined to A1's flapping puzzles (cand. #14) | Checkpoint history | 3 |
| B6 | Negative-advantage signal audit: what the unlikelihood loss pushes on in replay batches (cand. #22) | Concept probes | 7 |

## Shared foundations (phase 0)

Built once, used by many items; each is the one source for what it provides.

- **F1 Board labels** (`BoardConceptLabels`, pure Swift, tested against hand-built positions): per position and
  square — material balance, side in check, squares attacked by each side, pinned pieces (absolute), passed /
  isolated / doubled pawns, king-ring squares and their attackers, hanging pieces, mobility, legal-move count,
  game phase (material-based), and per move — moving piece, capture / check / promotion / underpromotion /
  castling / quiet. Used by A2, A3, A6, A7, A9 and the puzzle filter's extra facets.
- **F2 Puzzle-results store**: per checkpoint and puzzle set, per puzzle: solved, rank and NLL of the right move,
  the move played and its probability, top-5 legal moves, value W/D/L. One binary file per checkpoint
  (`PuzzleResults`, versioned, written by `--probe-model --record-puzzles`), read by A1, A2, A7, R11/R12. The
  probe loop writes it at every probed checkpoint from now on; a backfill command fills past checkpoints.
- **F3 Streamed activation statistics** (owner 2026-12-14: a full dump is too large). A full dump of R-mxrv is
  about 384 KB per position in fp16 (about 24 sites × 128 channels × 64 squares), so 3.7 GB per 10,000 positions
  per checkpoint. Instead, `--activation-stats <model> --positions <n>` makes one pass over n sampled positions
  (corpus games, one position per game, fixed seed) and accumulates only what the analyses read: per site and
  channel (and square) mean, second moment, |x| sum, fraction > 0, max (R7); probe sufficient statistics XᵀX and
  Xᵀy against every F1 label (A3); cross-site covariance blocks for linear CKA (A8); top-k and matched-quiet
  positions per channel (A5); the per-block policy readout statistics (A4). Tens of MB and about a minute per
  checkpoint. An optional small raw dump (2,000 positions, residual-stream sites only, ≈ 200 MB) stays for ad hoc
  work.
- **F4 Intervention hook**: generalizes the ablation masks to per-position fills (activation injection) and
  readback of every site in one pass. Used by R6, R8, A6, A9, A10.

## Design: owner items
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

## Design: the analyses all three lists proposed

### A1 / A2 — checkpoint history and the failure atlas

- From F2 over R-mxrv's checkpoints (every 20k steps on the wide set, then 1k steps around transitions; the large
  set at a few milestones): a puzzle × checkpoint raster (solved / missed, shaded by right-move rank), sortable by
  first solve, last solve, number of flips. Classes: durable, flapping (with the LR cycle — phase-folded on the
  schedule), late, forgotten, never.
- Failure atlas: never-solved and forgotten puzzles clustered by F1 features (motif, phase, moving piece, move
  type, legal-move count, rating) and by the move played instead (same piece wrong square, wrong piece same
  target, capture instead of quiet, check instead, missed underpromotion). Each cluster shows representative
  boards and its nearest solved counterparts.
- Browser: a Checkpoints tab (raster + class filters); each puzzle opens its puzzle card (A11).

### A3 / A4 / A8 — concept probes, logit lens, representation similarity

- A3: ridge / logistic probes from F3 activations to F1 labels, per site (per square for square labels, pooled for
  global ones), with held-out positions split by game; controls: input-only probe and a randomly initialized
  network of the same architecture. Output: probe accuracy by site and checkpoint ("pins become readable at
  block 2").
- A4: at each block, the policy head applied to the residual stream (logit lens) and a small fitted readout per
  block (tuned lens); per puzzle, the right move's rank by depth; per theme, the depth where it reaches rank 1.
- A8: linear CKA between sites on the same F3 positions — across checkpoints of one run, across runs
  (R-mxrv vs file-every-block, bf16 vs fp32) — and channel identity matching (Hungarian on activation
  correlation) so per-channel results can be followed across checkpoints.

### A5 — feature cards (with R7)

Per channel, from F3: the top-activating positions and squares and an equal number of matched positions where it
stays quiet (same piece configuration near the square), shown as boards with the square highlighted, plus R7's
statistics and the channel's ablation themes.

### A6 / A7 — saliency and the two heads

- A6: for a puzzle, occlusion saliency (remove each piece / blank each square, 64 passes) and gradient × input
  on (right-move logit − rival logit), shown on the board; aggregated per theme aligned on the moving piece;
  sanity check against a randomly initialized network.
- A7: for misses, the value of the position after the right move and after the played move (from the mover's
  view): how often value prefers the right move; value calibration (predicted W/D/L against held-out game results,
  by phase and material); policy calibration (top-1 probability against puzzle accuracy).

### A9 — minimal edits and activation patching (with R8)

Mine legal position pairs differing by one change (a blocker, a pinned defender, a pawn's blocker) where the
decision flips; with F4, patch one site's activations at one square from the clean board into the edited one,
block by block, and measure how much of the decision returns; controls: self-patch (must reproduce inference) and
an unrelated square.

### A10 — pairwise and cumulative ablations (with R2)

Pairs chosen from R2's similarity (correlated, anticorrelated, unrelated) and the top units by cost: interaction =
joint Δ − sum of single Δ, per puzzle; redundant backups and synergistic pairs; cumulative top-k ablation curves.

### B1-B6 — owner-added analyses

- **B1 Stockfish centipawn loss**: for each puzzle and checkpoint (from F2), Stockfish (installed) evaluates the
  position after the right move and after the played move at a fixed depth (14 first); centipawn loss by phase,
  theme, rating, and over checkpoints. ~180,000 evaluations for the large set ≈ 20 min on the CPU; cached per
  (position, move, depth) so each checkpoint only evaluates moves not seen before. Also on held-out corpus
  positions for ordinary-play blunder curves.
- **B2 Checkpoint averaging**: average the weights of k consecutive checkpoints (around an LR trough, and across
  a whole cycle), probe on the wide and large sets; BN running statistics recomputed on the averaged weights
  (calibration pass), since averaged weights don't match averaged statistics. Seconds of GPU per average.
- **B3 Dose-response**: scale one unit by g ∈ {0, 0.25, 0.5, 0.75, 1, 1.25} and separately replace its
  constant part with its mean while keeping its signal; ~12 passes per unit (the wide set first: ~0.3 s per pass,
  so seconds; the large set ~40 s per unit), on 2-3 checkpoints, plus ordinary corpus positions scored by the
  policy loss against played moves and value loss against results. Starts with block1.branch ch011, block0.mid
  ch113 and block1.state ch034 / ch118 (the units whose removal helped). Small next to the maps already run.
- **B4 Engram by geometry**: per puzzle, R-mxrv vs Engram-on vs Engram-off at matched steps; enrichment of
  genuine new solves by F1 geometry (open files, ray length to the first blocker, rook-king alignment, pawn
  direction). CPU over existing paired records, re-probing only where records are missing.
- **B5 Dynamics on the LR cycle**: phase-fold `[DYNAMICS]`, `[LAYER-HEALTH]` and step-line metrics on the
  schedule's cycle; overlay A1's solved→missed / missed→solved counts. CPU over existing logs.
- **B6 Negative-advantage audit**: on replay batches, which moves the unlikelihood branch pushes down (by F1 move
  type and phase), how often it pushes down a move that a later checkpoint plays and wins with, and its gradient
  share against the positive branch. Needs the trainer's per-sample loss terms on a sampled batch (a read-only
  probe; probe isolation rules apply).

### A11 — cards

- Unit card: ablation result and theme profile (R1), statistics (R7), feature card (A5), similarity neighbours
  (R2), probes it carries (A3), propagation (R8), checkpoint history of its cost.
- Puzzle card: board with saliency (A6), right / played / top-5 moves, logit lens by depth (A4), the units whose
  removal breaks it, its checkpoint history (A1), value-head view (A7).
- Every view links to these two cards; the position microscope is the puzzle card for any position (paste a FEN or
  edit the board), evaluated live.


## Phases

Each phase: build → its tests (and all `Ablation*` classes) → recheck → independent reviews (Codex, a fresh
agent, agy) → fixes → commit → push. Data-producing phases run their commands on R-mxrv 782,000 first (wide set),
then wider.

0. **Foundations**: F1 board labels, F2 puzzle-results store (+ probe-loop writing, backfill), F3 activation
   dump, F4 intervention hook.
1. **Basics**: R3 overlay, R5 site glossary, R10 input-plane meanings.
2. **Puzzle types**: R1 theme profile, R4 theme grids, R11 / R12 puzzle-type and rating filter.
3. **Checkpoint history**: A1 learning and forgetting, A2 failure atlas, B1 Stockfish centipawn loss, B2
   checkpoint averaging, B4 Engram by geometry, B5 dynamics on the LR cycle.
4. **Similarity**: R2 unit similarity and clustering, A10 pairwise / cumulative ablations, B3 dose-response.
5. **Statistics and feature cards**: R7, A5.
6. **Spatial units**: R6.
7. **Concept probes**: A3, A4, A8, B6 negative-advantage audit.
8. **Propagation and patching**: R8, A9.
9. **Saliency and heads**: A6, A7.
10. **Cards**: A11 (unit card, puzzle card, position microscope).
11. **3D**: R9.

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
- F1: every label checked on hand-built positions (pins through each piece type, en passant, promotions,
  discovered checks); legal moves agree with the move generator on 10k corpus positions.
- F2: a recorded checkpoint's per-puzzle results reproduce `--probe-model`'s totals exactly; the file round-trips;
  a backfilled checkpoint equals one recorded live.
- F3: dumped activations equal the analysis taps for the same positions; the position index maps back to boards.
- F4: an injection of a position's own activations reproduces inference exactly (self-patch); a zero injection
  equals the existing zero ablation.
- A1 / A2: raster totals per checkpoint equal the checkpoint's solved counts; clusters are stable on a second
  disjoint puzzle sample.
- A3: probes beat the input-only and random-network controls on held-out games before any is reported.
- A4: the logit lens at the last block equals the network's own policy.
- A6: occlusion of a square with no piece and no effect on the move gives ~0; saliency fails the randomization
  sanity check on a random network (it must change).
- A7: value of a terminal child equals the game rule (mate = loss for the side to move).
- A8: CKA of a site with itself = 1; across two seeds of one architecture well above a random-network baseline.
- A9: self-patch reproduces inference bit for bit (fp32) or within the intact tolerance (bf16).
- A10: a pair's joint pass with one unit kept equals that unit's single pass.
- A11: card numbers equal the views they summarize (tests read both).

## Not planned (proposed by one or two lists; kept for later)

From the merged candidate table: mirror invariance (cand. #16), illegal-move mass anatomy (cand. #17),
multi-move puzzle continuation (cand. #18), Engram key frequency and collisions (cand. #20), weight spectra and
effective rank (cand. #23). (#3, #4 with #19, #14, #15, #21, #22 were added as B1-B6.)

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
