# Network insight tools: ablation browser second release and interpretability analyses

Owner requests 2026-12-13 / 2026-12-14. Builds on `NETWORK_ABLATION_MAP_PLAN.md` (the ablation map, its run
folders and the first browser). Status: **planned, revision 2** (2026-12-14; owner: do every item the owner asked
for, plus every analysis all three idea lists proposed, folding them together where they overlap); implementation
starts after the first release's review fixes land.

Revision 2 folds in three independent reviews of revision 1 (commit `3e465e0f`): Codex, a fresh agent and agy, with
their shared prompt, copied verbatim to `insight-plan-reviews-20261214/`. Every finding was checked against the code
and is listed with its verdict in "Review record (revision 2)". The reviews read revision 1, before B1-B6 and the
streamed F3 (commit `b8bc2e95`). Findings about the old F3 dump are applied to the streamed design.

Sizes are base-2 (1 KB = 1024 B, 1 MB = 1024² B, 1 GB = 1024³ B), with exact byte counts where they were computed.

## What changed in revision 2

1. **Phase order.** Owner-visible browser work comes first: phases 1-2 need no new GPU work. Each foundation is
   built just before its first consumer: F1 and F2 in phase 3, F4a in 4, F3 in 5, F4b in 8, F5 in 9.
2. **New F0, a run-folder index.** It writes `puzzles.json` (promised by the base plan but never written), records
   the set-file path, and builds a packed solve-bit index (67.0 MB for map 4). This is the data join R11/R12
   actually need.
3. **F2 is not a third per-puzzle format.** `AblationPassRecord` schema 2, with optional top-5 moves, is the one
   per-puzzle store, and `--probe-model` writes it. `--probe-positions-out` gains top 2-5 from the same
   `ProbeResult`.
4. **F4 is split by what each site can do.** Each site declares its interventions (`select`, `spatial`, `scale`,
   `inject`), and weight-masked or bypass sites refuse the ones they cannot do. Multi-site networks exist only for
   pairs, and each gets its own intact check.
5. **R8 is redesigned.** `.siteSums` cannot give |Δ| per position. R8 now subtracts matched intact activations, held
   resident on the GPU, on a fixed 1,024-puzzle sample.
6. **Numbers corrected, with the arithmetic shown.** R-mxrv has 26 sites and 191,680 activation elements per
   position, so a full dump is 3.57-7.14 GB per checkpoint. A solve bitset is 11,298 B per pass. R8 needs 147 MB
   per map, and the 3D view (R9) draws 191,680 instances.
7. **Statistics fixed.** Specificity has one definition: a tag against its complement, computed in
   `AblationSummary`. Benjamini-Yekutieli (BY) families are fixed, and interactive filters are labelled
   exploratory. R2 uses rank correlation and residualized effects against a shuffled baseline. A10 measures
   interactions on NLL and logit margin against random-pair nulls.
8. **Probe hygiene for A3, A4 and A8.**
   - Positions come from the held-out elite corpus (2026-10), deduplicated by position key.
   - Folds are frozen across checkpoints, and labels are in the encoder frame.
   - Binary labels are scored by AUROC and average precision, with prevalence shown.
   - Controls are always reported beside results and never gate them.
9. **A1 probes every 1,000-step checkpoint** (866) on the large set. The 20,000-step spacing aliased R-mxrv's
   10,000-step learning-rate (LR) cycle.
10. **A cost and contention section.** Every data command is piloted beside both trainers, with their step rates
    recorded, and each phase has an estimate. Every validation step is rewritten so it can fail for the bug it
    claims to catch.

## Scope

Four sources, numbered so every later reference is unambiguous:

- **R1-R12**: what the owner asked for (2026-12-13/14).
- **A1-A11**: the analyses proposed independently by all three idea lists (this session, Codex, agy;
  `analysis-ideas-20261214/`). Their numbers in the merged candidate table at the end are given as "cand. #".
- **B1-B6**: candidates proposed by one or two lists that the owner added on 2026-12-14.
- **S1-S2**: the base plan's browser second-release items not covered elsewhere (compare, CSV / PNG export;
  `NETWORK_ABLATION_MAP_PLAN.md` "Second release"). Its third item, channel clustering, is R2.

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
| S1 | Compare: two units, two methods, one unit at two checkpoints of a lineage | Puzzle-type views | 2 |
| S2 | CSV export of every table, PNG export of every map and grid | Puzzle-type views | 2 |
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

Base-plan open question Q2 (pairs of units out of scope) is closed by the owner's 2026-12-14 scope (A10).

## Reference numbers (R-mxrv 782,000, map 4)

All size estimates below use these; each was counted from the map-4 manifest or measured.

- **Sites:** 26. These are the input planes (25), stem, and per block (5 blocks) preact, mid, branch and state, plus
  tower, policy.pre, value.conv (24 channels) and value.fc1 (128 units). Every other site has 128 channels.
- **Activation elements per position:** 191,680. That is input 25 × 64 = 1,600, plus 23 channel sites × 128 × 64 =
  188,416, plus value.conv 24 × 64 = 1,536, plus value.fc1 128.
- **Passes:** 6,217 passes in 6.0 h beside both trainers (≈ 3.5 s per large-set pass), with peak 2.3 GB. Records
  take 10 GB on disk, and `units.jsonl` has 3,126 zero-method lines.
- **Pass record:** 19 B per row (UInt8 solved, UInt16 rank, Float32 NLL, 3 × Float32 value). The large set is
  90,378 rows, so a pass is 1,717,182 B.
- **Large-set probe of one checkpoint:** median 1.7 s, from R-mxrv's probe log. All 866 checkpoints (every 1,000
  steps) exist on disk, and all were probed on the large set (summary lines only, `large_probe.jsonl`).
- **LR schedule:** a 0.002 ↔ 0.02 cosine cycle with a 10,000-step period (`experiments/20261201-mxrv-5x3x3-elite/README.md`).

## Cost and contention

Two trainers share the GPU with every command this plan adds.

- **Pilot first.** Each data command runs first on the wide set beside both trainers. The pilot records each
  trainer's steps/s from its step lines (before, during, after), the command's peak footprint, and any `[GPU-SLOW]`
  line (a command buffer ≥ 5 s, `GPUSubmission.slowBufferMs`). A `[GPU-SLOW]` line or a GPU fault stops the pilot,
  and the chunk size is lowered before a rerun. A slower trainer is recorded, not refused: the owner accepts
  slowdowns (2026-10-05).
- **Chunk sizes.** Forward chunks stay at most `ProbeModelCLI.forwardChunkPositions` (8,192). Any readback
  of intermediate tensors is chunked so one chunk's readback stays ≤ 512 MB. A fp32 readback of every site at
  8,192 positions would be 8,192 × 191,680 × 4 B = 6,280,970,240 B (5.85 GB); at 512 positions it is 392,560,640 B
  (374 MB).
- **The pilot replaces estimates.** Each phase's measured times replace the estimates in this table, as in the base
  plan:

| Item | Work | Estimate (large set beside both trainers) |
|---|---|---|
| A1 | 866 checkpoints × one large probe | 25-45 min GPU; F2 records 3.57 GB |
| R6 | 23 channel sites × (8 ranks + 8 files + 64 squares) × 2 methods = 3,680 passes, + 80 input passes (zero) | ≈ 3.7 h (wide ≈ 20 min) |
| R6 channel × rank / file | 1,024 units × 2 methods per site | ≈ 2 h per site, on request only |
| R8 | every unit of a map on 1,024 sampled puzzles (1/88 of a large pass) | ≈ 15 min for map 4 + readback; pilot first |
| A10 | ~200 chosen + 200 random pairs × 2 methods = 800 joint passes, singles reused | ≈ 47 min |
| B3 | 4 units × 12 settings × 3 checkpoints | ≈ 9 min |
| F3 | 20,000 positions per checkpoint, 2 passes (statistics, then probe scoring) | minutes per checkpoint |
| A4 | one puzzle pass with a readout per block | ≈ 2 × a probe pass per checkpoint |
| A6 | 64 edited boards per puzzle, batched per chunk | ≈ 1 min per 1,000 puzzles |

## Shared foundations

Built once, each just before its first consumer. Each is the one source for what it provides.

### F0 Run-folder index (phase 1)

- **`puzzles.json`.** `--ablation-map` writes the ordered puzzle index (ID, FEN, accepted moves, rating or none,
  category, tags) that the base plan specified but the CLI never wrote. The manifest gains `set.path`.
- **Backfill.** `--ablation-index <run folder> [--ablation-set … | --probe-set-file …]` writes `puzzles.json` and
  `index/` for existing runs. It writes them only when the set's fingerprint and puzzle count match the manifest
  (`AblationRunFolder.requireSameSet`). Schema-1 runs (maps 1-4) recorded no breakdown fingerprint, so a later tag
  change cannot be detected. Their index records that, and the browser shows the note `requireSameSet` returns.
- **`index/solved.bits`.** One packed bitset per pass record and per site intact record, rows in record order.
  ⌈90,378 / 8⌉ = 11,298 B per pass; for map 4, 6,217 × 11,298 = 70,239,666 B (67.0 MB).
  - It is built once by reading every record (10 GB for map 4; the cold build time is measured and recorded).
  - Each row is keyed by its record's SHA-256 trailer, so a changed record invalidates exactly its row.
  - The records stay unmapped. Mapping 6,217 files would still read 10 GB on first touch.
- **No architecture JSON in the run folder.** The model file's hash names the architecture, and the manifest's site
  list plus `AblationSiteID` describe the sites. A copy would be a second description.

### F1 Board labels (phase 3)

`BoardConceptLabels`, pure Swift, built on what the app already has:

- **Reused, not reimplemented.**
  - From `MoveGenerator`: `legalMoves`, `isInCheck`, `isSquareAttacked`, and `pinnedSquares`, made internal rather
    than private.
  - `MaterialCount` for material.
  - `ReplayBufferAnalyzer.materialBuckets` for the material-based game phase.
  - `ChessMove` and `SANFormatter` for move types (capture / check / promotion / underpromotion / castling / quiet).
- **New.** Passed / isolated / doubled pawns, king-ring squares and their attackers, mobility, and hanging pieces.
  A hanging piece is attacked and either undefended or attacked by a lower-value piece.
- **Two frames, one conversion.** Every square label exists in the absolute frame (`GameState`) and in the encoder
  frame (mover-relative, vertically flipped for black). The conversion is `BoardEncoder`'s own square mapping, called,
  never copied. Activations are in the encoder frame; displays use the absolute frame.
- **Identity.** A position's identity is its `PositionKey`.

### F2 Puzzle-results store (phase 3)

- **One format.** The per-puzzle store is `AblationPassRecord` **schema 2**. Rows are as in schema 1, plus an
  optional top-5 block (policy index UInt16 in the encoder frame + Float32 probability, 6 B per move), announced in
  the header. Schema-1 records still read.
  - A row with top-5 is 19 + 5 × 6 = 49 B. The large set is 90,378 × 49 = 4,428,522 B (4.22 MB) per checkpoint,
    and 866 checkpoints are 3,835,100,052 B (3.57 GB).
- **Writer.** `--probe-model … --probe-records-out <folder>` writes one record per checkpoint × set, named by
  `model_id` and `training_step`. Beside it goes a JSON companion: model file SHA-256, set ID / fingerprint /
  count, build.
  - `--probe-positions-out` gains top 2-5 from the same `ProbeResult` (one scorer, two renderings of the same
    result; JSONL for people, the record for tools).
  - "Backfill" is running `--probe-model` over past checkpoints. There is no second command.
- **Ablation maps.** A map may record top-5 per row (`--ablation-record-top-moves`). This is opt-in: map 4 would grow
  from 10 GB to 6,217 × 4,428,522 B = 25.6 GB. Without it, a puzzle outside the exemplars gets its top moves from
  the base plan's on-demand live pass (specified there, not built yet; built in phase 2).
- **Logit margin** (A9, A10, B-items): log p(accepted) − log p(best non-accepted move). It comes from the stored NLL
  (`ProbeBookmoveNLL`, the summed acceptable probability) and the top 5. It is recorded as unavailable when no
  non-accepted move is in the top 5.
- **Probe loop.** `experiments/probe_loop.sh` runs a frozen `PROBE_BIN` that refuses unknown flags. Recording from
  the loop starts only with a new frozen build. The script is replaced only between runs, because zsh reads a
  running script as it goes.

### F3 Streamed activation statistics (phase 5)

Owner 2026-12-14: a full dump is too large.

- **Full-dump sizes (why not).** 191,680 elements × 2 B (bf16) = 383,360 B per position.
  - 10,000 positions = 3,833,600,000 B (3.57 GB); 20,000 = 7,667,200,000 B (7.14 GB) per checkpoint.
  - The 90,378 large-set puzzles would be 34,647,310,080 B (32.3 GB).
- **Command.** `--activation-stats <model> --sample <sample file>` streams over a fixed sample.
- **Sample.** Drawn once from the held-out elite corpus of 2026-10 (`HELDOUT_EVAL_AND_SHARPNESS_PLAN.md`, phase 0;
  same filter as training, never trained on).
  - One position per game, deduplicated by `PositionKey`, fixed seed.
  - Stored as game ID + FEN + history, not encoded planes, so each model encodes the same boards with its own
    encoding.
  - Folds (train 60 / validation 20 / test 20) by game-ID hash, frozen in the sample file and reused for every
    checkpoint and run. All squares of a board stay in one fold.
- **Readback.** Sites are read through `AblationSiteRecorder` in a readback-only mode: no select inserted, sites
  named by `AblationSiteID`, the one registry.
  - `AnalysisTapRecorder` stays the numerics audit's, and its names are unchanged.
  - The readback network's outputs must equal production under the map's intact rule (≤ 1 in 1,000 puzzles
    moved).
  - All-site readback runs in 512-position chunks (374 MB fp32).
- **Accumulators** (fp64, per fold):
  - Per site, channel and square: count, Σx, Σx², Σ|x|, count(x > 0), max, min. These use the same
    `ActivationStatistics` type as R7.
  - Ridge statistics per site: XᵀX, Xᵀy and yᵀy for every F1 label. The feature is either the 128-vector at one
    square (square labels) or the per-channel board mean (global labels).
  - Cross-site XᵀY (C × C), with the extra terms debiased CKA needs: Σx, Σy, Σ‖x‖²‖y‖², Σx‖y‖², Σ‖x‖²y, rows =
    (position, square). For 26 sites that is 351 site pairs × 128² × 8 B ≈ 44 MB per fold.
  - Per-channel top-32 heaps of (position, square), plus quiet-candidate heaps.
- **Second pass** (A3). Applies the fitted probes and bins scores into 1,024-bin histograms per label for AUROC and
  average precision.
- **Raw dump** (optional, for ad hoc work). Residual-stream sites only (stem, 5 states, tower), stored in each
  site's own dtype (bf16 for R-mxrv; fp16 overflows above 65,504). That is 7 × 8,192 × 2 B = 114,688 B per
  position, so 2,000 positions = 229,376,000 B (219 MB). preact is a per-channel function of state, so it is left
  out.

### F4a Interventions per site (phase 4)

Each `AblationSiteID` declares what it supports, beside `meanRefusal`: `interventionRefusal(kind) -> String?`. A
request it cannot honour is refused and named, never approximated.

| Site kind | channel select | spatial `[1,C,8,8]` keep | scale | inject (F4b) |
|---|---|---|---|---|
| Select sites (stem, preact, mid, branch, skip_proj, state, tower, policy.pre, value.conv, feature_skip) | yes | yes | yes | yes |
| Hidden units (value.fc1, se.fc1) | yes | no (no squares) | yes | yes (`[B, units]`) |
| Input planes | zero only | yes: every plane but the plane-24 board-edge marker | no (a fractional plane is no position) | no |
| Weight-masked Engram sites (rows, contribution) | yes, through weights | no (a shared convolution weight cannot touch one square) | contribution: yes, scaling the output-channel weights (exact for a bias-free convolution); rows: no | no |
| Whole-SE bypass | whole module only | no | no | no |

- **Scale (B3).** `out = g·x + (1 − g)·fill` on select sites, with g fed per unit. At g = 1 the network must equal
  intact. The site's intact check covers the new graph.
- **Multi-site networks.** These are built only for an explicit site set: A10's cross-site pairs and R8's ablated
  site plus its readback taps. Each multi-site network gets its own intact pass against production under the
  1-in-1,000 rule. This is the same rule as the base plan's decision (g), because a select on fused bf16 work moved
  41 of 4,435 POC-G puzzles with every unit kept. All arms of a comparison run on the same network.

### F4b Activation injection (phase 8)

- **Shape and scope.** A per-position fill placeholder (`[B, C, 8, 8]`, or `[B, units]`) is built only on the
  target site (`ablationSiteFilter`). No other site needs per-position feeds, so no dummy feeds are sized for
  sites that are not patched. Select sites only (table above).
- **Feeds.** A patch can be confined to a square mask with the spatial keep.

### F5 Input-gradient graph (phase 9)

Inference networks have no backward graph; today only `GraphAudit` builds `gradients(of:with:)`. An fp32 analysis
network builds ∂(logit margin)/∂(input planes) the same way. Engram indices are hashed on the CPU and fed as Int32,
so the gradient omits the memory path. On Engram models, occlusion is the method, and any gradient shown is
labelled "trunk only".

## Statistics rules (one place)

- **ST1 Families.**
  - A unit's stored breakdown cells (one method) are one BY family, as in `AblationSummary`.
  - Specialist contrasts are one family per unit and kind (categories, tags, rating bands).
  - A filter's per-unit q is BY over **every unit of the run** for that method and filter, never the visible
    units.
- **ST2 Specificity** has one definition: a group (category, tag, rating band, filter) against its complement,
  using the mean per-puzzle solve change inside minus outside (Welch t, `AblationSummary`'s specialist code). It is
  flagged at q ≤ 0.05 and |contrast| ≥ 0.01 (the summary's `falseDiscoveryRate`, `minimumEffect`). "Filtered Δ
  rate − overall Δ rate" is shown as context, never ranked or flagged.
- **ST3 Exploratory label.** Results for a filter chosen interactively are labelled "exploratory (filter chosen
  after looking)". Only stored families are confirmatory.
- **ST4 Small groups.** A group under 30 puzzles (`minimumCellPuzzles`) shows counts only.
- **ST5 One implementation.** Every statistic is computed by `AblationSummary`'s functions, including the
  browser's filtered numbers (called on a subset), never re-implemented in a view.

## Design: owner items

### R1 / R4 — puzzle types (no new GPU runs)

- **Extend `AblationSummary`.** Specialist contrasts (ST2) cover tags and rating bands as well as the 13 categories.
  Existing runs get them with `--ablation-summaries-only`; the browser never recomputes them.
- **Theme profile.** Unit detail gets a profile for each theme with ≥ 30 puzzles: Δ solve rate, lost, gained, the
  cell's q, and the contrast with its q. It shows two sortable bars per theme (lost to the left, gained to the right)
  and the net; specialist themes are marked.
- **Theme grids** (new view).
  - Rows = units of the selected site(s). Columns = themes, grouped: tactics, mates, phases, endgame kinds,
    lengths, rating bands.
  - Two grids side by side: losses (red scale, lost / theme size) and gains (blue scale).
  - The same zero / mean toggle as the site map.
  - Clicking a cell lists that unit × theme's puzzles from the record through F0's index, not only the stored 25.
- **Theme-first lookup.** Pick a theme and get the units that carry it, ranked by contrast (ST2). The 2026-12-13
  table (block2.state ch011 promotion, block0.state ch035 zugzwang, block0.state ch018 mates, block2.state ch073
  hanging pieces) was ranked by filtered − overall at q < 0.01. It is re-derived under ST2, and the differences are
  listed.

### R2 — similarity

- **Effect vectors.**
  - Policy units: per-puzzle Δ NLL of the right move, from the pass record and the site's intact record.
  - Value-only units (value.conv, value.fc1: 152 in map 4): their policy Δ NLL is identically 0. They are compared
    on per-puzzle Δv (v = p_win − p_loss) in a separate value space.
  - A unit whose vector is constant in its space shows "undefined", never 0 or NaN.
- **Similarity.** Spearman rank correlation, which keeps the NLL floor's tail from dominating, computed two ways:
  - raw;
  - residualized, after regressing each vector on the run's first principal component. Any damage raises NLL on
    the same fragile puzzles, so raw correlations mostly rank effect size.
- **Baseline.** The distribution of r over 10,000 random unit pairs. Neighbours are shown with their percentile
  against it.
- **Cheap profile vector.** Δ solve rate per theme, shown beside the full similarity.
- **Computation.** Accelerate on rank-transformed, standardized blocks of 256 units: 256 × 90,378 × 4 B = 88.3 MB
  per block. The full matrix would be 3,126 × 90,378 × 4 B = 1,130,086,512 B (1.05 GB), so peak stays under
  512 MB. Results are written once per run as `similarity/<method>.bin`.
- **Views.**
  - Nearest neighbours of the selected unit (top 20, r and percentile).
  - A clustered heat map of a site's channels (average-linkage on 1 − r; the base plan's deferred clustering,
    written once so browser and report share the order).
  - "Channels like ch015 across blocks", only among sites that share residual coordinates within one width group:
    stem, each block's preact (a per-channel function of state), branch (added into state's channels), state, and
    tower. mid, skip_proj, policy.pre and the value sites are excluded, because their channel numbers are
    unrelated.

### R11 / R12 — a puzzle filter over the whole model

- **One shared filter.** A set of puzzle types (click a theme anywhere to add it; any / all) and a rating range (a
  two-handled slider plus the seven bands as presets). Unrated puzzles are excluded while a range is set, and their
  count is shown.
- **Data.** F0's `puzzles.json` is joined to records by row order; schema-1 runs show the tag-authentication note.
- **Hover** previews a single theme or rating band straight from its stored breakdown cell, with no recompute.
  **Click** (multi-select) recomputes.
- **What is recomputed.** For the filtered puzzles, from F0's bitsets: solved, lost, gained, Δ rate and exact
  McNemar p, using a precomputed log-factorial table; then ST1's q and ST2's contrast. This is computed off the main
  actor, and a "computing" state is shown while it runs. The site map, heat strips, ranked lists and the 3D view
  (R9) recolour by the result.
- **Exact numbers.** A table of the top units for the filter: Δ solved, lost / gained, Δ rate, q, contrast and its
  q, plus the unit's overall Δ rate for context. It is sortable, exportable (S2), and labelled per ST3. Clicking a
  row shows that unit's filtered puzzles on the exemplar board.
- **Moves for a non-exemplar puzzle.** Board and right move come from `puzzles.json`. Top moves come from an F2
  schema-2 record when the run has one, or from the base plan's live pass when the model file matches (not built
  yet; built in this phase).
- **Small filters** follow ST4.

### R3 — overlay

The only heat-grid overlay that exists is the HTML report's `#tip` (`scripts/dcm_ablation_report.py`). It hides only
on `mouseleave`, so it sticks after scrolling, touch, or leaving through another element. The in-app heat canvas has
none.

- **The report's tip** closes on Escape, a click outside it, a close button, and selecting another cell.
- **Every overlay this plan adds** (R4 cell popover, R11 hover preview, A11 cards) follows the same four rules
  through one overlay-state model.

### R5 / R10 — what things are

- **Site glossary on `AblationSiteID`.** The builder-filled registry already holds `meanRefusal` and `unitName`.
  - Per site kind: what the tensor is, and what zero, mean, spatial and scale mean there.
  - Placement text comes from the built site's position: block, group, before or after which operation.
  - `ArchitectureDescription` describes sections, not sites, and supplies only the section a site belongs to.
  - Shown as a sidebar section and as tooltips on site names, unit names and heat-strip rows.
- **Input planes: one per-plane table in `InputEncoding`.** Each row holds meaning, short name and analyzer label.
  - `planeGroups` (which already carries meanings, including the repetition thresholds) is derived from it.
  - So are the names now held in three literal tables in `Views/Board/InputEncoding+ChannelNames.swift` (names, short
    names, analyzer labels). Those three tables are removed.

### R6 — spatial units

- **Unit kinds per site, all channels at once:** `<site>.rank<r>` (8), `<site>.file<f>` (8), `<site>.sq<a1..h8>`
  (64), and on request `<site>.ch<c>.rank<r>` / `.file<f>`. The grammar adds `site.rank*`, `site.file*`,
  `site.sq*`, and `units.jsonl` records each unit's pattern.
- **Masks.** Spatial keep `[1,C,8,8]` with fill `[1,C,8,8]` (per-channel per-square mean). Both methods run. Mean is
  shown first, because a zero rank at a convolution site adds an artificial edge. Only sites that allow spatial
  units take them (F4a).
- **Frame.** Ranks are mover-relative (encoder rank r = the mover's rank r + 1); files are the same for both
  sides. One pass mixes both sides to move, so `AblationSummary` gains a `side_to_move` breakdown key. The board
  view shows mover-relative ranks, and, split by side, absolute ranks.
- **Browser.** An 8×8 board heat map per site for rank / file / square units.

### R7 — statistics per unit

- **A stats pass for every selected site.** It runs whatever the method; the means pass skips zero-only sites today
  (`AblationMapCLI`, the means condition).
- **Reductions in the graph.** Σx, Σx², Σ|x|, count(x > 0), max and min per channel and square, through
  `ActivationStatistics`, the type F3 uses. Max, min and count need their own reductions; the existing `batchSum`
  gives only Σx.
- **Samples, labelled.** Computed on the run's reference sample (corpus positions, the one mean ablation uses), and
  optionally on the puzzle set.
- **Storage.** Stored as `stats/<site>.json`. The unit's weight statistics (incoming / outgoing kernel norms, BN γ /
  β, β/|γ|) come from `NetworkWeightAnalyzer`. The CLI writes them into `stats/`, so the browser never loads the
  model.
- **Shown** in unit detail beside the ablation result, so a constant-offset channel (high |mean|, low std) is
  visible directly.

### R8 — propagation (how an ablation changes the rest of the network)

- **Sample.** A fixed sample of 1,024 puzzles (stratified by category, recorded in the run).
- **Graph.** One network per ablated site, with readback taps on every later site and no masks downstream (F4a
  multi-site rule; its intact check applies).
- **Intact activations, uploaded once.**
  - Per chunk, the intact activations of all later sites are uploaded once as resident `MTLBuffer`-backed tensor
    data and reused for every unit's pass. Unified memory means no per-pass copy. 1,024 × 191,680 × 2 B =
    392,560,640 B (374 MB).
  - The graph subtracts them from the ablated activations and reduces per channel: Σ|Δ| and ΣΔ². Only those come
    back.
  - Batch sums cannot give |Δ|: `batchSum` taps the pre-mask tensor, and Σa − Σa₀ loses the per-position pairing.
- **Stored per pass.** For each later channel, the mean |Δ| relative to that channel's reference standard deviation,
  plus each site's relative L2 change.
  - A channel with reference σ < 1e-6 × its site's median σ is reported "constant", with absolute |Δ|.
  - The worst case is 3,096 later channels × 2 × 4 B = 24,768 B per pass; map 4's 6,217 passes are 153,982,656 B
    (147 MB).
- **Views.** A downstream heat map (sites × channels) for the selected unit, and "what feeds this channel" (units
  whose removal changes it most).

### R9 — 3D view

- **Renderer.** A Metal instanced renderer in an `MTKView` hosted in SwiftUI. SceneKit was deprecated in 2025, and
  RealityKit was considered. Metal gives per-instance colour / scale buffers and ID-buffer picking in one draw call,
  with the Metal the app already links.
- **Instances.** For R-mxrv, one per activation element: 191,680. Channel sites are 8×8 × C slabs stacked along
  the forward path. Hidden-unit sites are 1-D rows. Engram branches are side slabs.
- **Colour and granularity.** Colour and size come from one chosen quantity: activation statistics (R7), the
  selected unit's propagation (R8), ablation cost, or the R11 filter. The view states its granularity: R8 is per
  channel; R6 is per square, across all channels. Clicking selects the unit that quantity is defined on.
- **Navigation.** Orbit, zoom, slice by channel or by square.
- **Timing.** Built after R7 / R8, since without them it has nothing new to show.

### S1 / S2 — compare and export (base plan's second release)

- **S1 Compare.** Two units, two methods, or one unit at two checkpoints of one lineage, as a paired difference of
  per-puzzle effects from the records. Across different networks, only whole-network outcomes are compared.
- **S2 Export.** CSV of every table and PNG of every map and grid.

## Design: the analyses all three lists proposed

### A1 / A2 — checkpoint history and the failure atlas

- **Coverage.** F2 records of every R-mxrv checkpoint (866, every 1,000 steps) on the large set. That is about
  25-45 min of GPU and 3.57 GB, and it is not aliased: the old 20,000-step spacing sampled the same phase of the
  10,000-step cycle every time.
- **Phase-fold.** Folded on the schedule through `LRMomentumCycleReadout`, the trainer's own readout.
- **Raster.** Puzzle × checkpoint, joined by puzzle ID, shaded by right-move rank, sortable by first solve, last
  solve and number of flips.
- **Classes,** defined over observed checkpoints, with gaps shown as gaps:
  - durable: solved at every checkpoint after its first solve;
  - flapping: ≥ 2 flips;
  - late: first solve after half the steps;
  - forgotten: solved somewhere, missed at every checkpoint of the last 10%;
  - never.
- **Failure atlas.**
  - Never-solved and forgotten puzzles are clustered by F1 features and by the move played instead (same piece wrong
    square, wrong piece same target, capture instead of quiet, check instead, missed underpromotion).
  - Method: k-medoids on Gower distance; k by silhouette.
  - Difficulty is controlled: each cluster is shown against rating-matched solved puzzles (same category, ±100
    rating), so clusters do not just rediscover difficulty.
  - Stability is the adjusted Rand index (ARI) between clusterings of two disjoint halves; "stable" needs
    ARI ≥ 0.5.
- **Browser.** A Checkpoints tab (raster + class filters). Each puzzle opens its puzzle card (A11).

### A3 / A4 / A8 — concept probes, logit lens, representation similarity

- **A3 probes.**
  - Ridge probes from F3's statistics, with λ chosen on the validation fold and scored on the test fold. Logistic
    probes are dropped: they cannot be fitted from streamed sufficient statistics.
  - Square labels read the 128-vector at that square; global labels read per-channel board means.
  - Metrics: R² / MAE for continuous labels; AUROC and average precision with the label's prevalence for binary
    ones (pins, hanging pieces, checks), from F3's second pass.
  - **Controls, always reported beside results, never as a gate:**
    - an input-only probe (material is linear in the inputs, so a block that merely matches it is the finding);
    - a randomly initialized network of the same architecture, with λ tuned on its own validation fold;
    - a control task (labels shuffled within piece type per square), giving selectivity = score − control score.
  - Null results are reported.
- **A4 logit and tuned lens, computed in the graph on puzzles.** Per-puzzle ranks need puzzle activations, which F3
  does not hold.
  - One network adds, per block state i, a readout that replays the production tail exactly: tower-end BN and
    activation (pre-activation nets), the feature-skip fusion (concat or compress) when the policy head reads it,
    then the policy head. It is scored like an ablation pass.
  - The raw lens exists only where block i's width equals the tower width.
  - The tuned lens is a per-block 1×1 map (C_i → C_tower) + bias. Ridge fits it on F3's train fold to predict the
    `tower` site activation from block i's state, using the cross-site covariance A8 also uses; the production tail
    follows. Width staircases use the tuned lens only.
  - Output: per puzzle, the accepted move's rank by depth; per theme, the first depth whose median rank is 1.
- **A8 representation similarity.**
  - Debiased linear CKA from F3's accumulators: rows (position, square), columns channels. A per-position variant
    (columns C · 64) runs only on the raw dump.
  - Across checkpoints of one run, the diagonal (channel c vs c) correlation is checked first, since the residual
    stream keeps coordinates.
  - Across runs and architectures, Hungarian matching on activation correlation, after removing low-variance
    channels. A match is accepted only at r ≥ 0.5; other channels are "unmatched". The match margin is reported.
  - Across architectures, each model encodes F3's stored FENs with its own encoding.

### A5 — feature cards (with R7)

- **Top-activating.** Per channel, from F3's heaps: the top-activating (position, square) pairs.
- **Matched quiet positions.** The channel is below its median at the same square, matched on the 3×3 piece
  configuration around it. An exact match is used first; otherwise the nearest by Hamming distance over the 9
  squares × 13 states, with the distance shown. Matches come from different games.
- **Card.** Shown as boards with the square highlighted, plus R7's statistics and the channel's ablation themes.

### A6 / A7 — saliency and the two heads

- **A6 saliency.**
  - **Target.** The change in a frozen solution-rival logit margin. The rival is the best non-accepted move on the
    original board. An edit that makes either move illegal is reported as "move removed", not a saliency value.
  - **Legal board edits.** Remove a non-king piece. Skip an edit that leaves the side not to move in check.
    Recompute castling and en-passant rights. Each edit is evaluated as a position.
  - **Encoded-plane occlusion.** Zero one square's planes, except plane 24. Reported separately and labelled.
  - **Gradient × input** through F5 on the same margin. It is zero on empty squares (binary planes), so it cannot
    credit a missing blocker; the view says so.
  - **Batching and aggregation.** A puzzle's 64 edits run in one chunk. Results aggregate per theme, aligned on the
    moving piece.
  - **Sanity check.** A weight-randomized network of the same architecture.
- **A7 the two heads.**
  - **Children.** For misses, the positions after the right move and after the played move, from a puzzle-children
    pass (F2 holds only the parent's value).
    - Terminal children (mate, stalemate) are scored by the rule and reported separately. Otherwise the mate rule
      would make "value prefers the right move" automatic on mate puzzles.
    - Non-terminal children are valued by the network from the opponent's view and negated (win ↔ loss).
    - Results are stratified by move type: a sacrifice loses material on the 1-ply count; also capture, quiet,
      check.
  - **Value calibration.** Extends `EvalCorpusCLI` rather than adding a second corpus loop. It uses the held-out
    elite corpus of 2026-10, with the training filter, so there is no rating shift. Output: reliability bins per W/D/L,
    Brier score and log score, one position per game.
  - **Policy calibration** is labelled "top-1 probability vs agreement with the puzzle's accepted move set". The
    scorer takes the best acceptable rank and the summed acceptable probability.

### A9 — minimal edits and activation patching (with R8)

- **Pairs.** Mined pairs are legal positions differing by one change (a blocker, a pinned defender, a pawn's
  blocker) where the decision flips. Both positions are legal, with the side not to move not in check. Selection
  bias is stated: these are fragile positions by construction.
- **Patching.** With F4b, block by block, patch every square (an 8×8 restore map per block) and the receptive-field
  region around the edited square. The measure is the fraction of the logit margin restored.
- **Controls.**
  - Positive: a full-board patch at block k from position Q into P reproduces Q's downstream outputs.
  - Matched negative: a donor from an unrelated board at the same squares.

### A10 — pairwise and cumulative ablations (with R2)

- **Multi-unit passes.**
  - Named `a+b` (canonical order). They get records, summaries, the manifest union and resume exactly like single
    passes.
  - Within-site pairs run on the site's network. Cross-site pairs run on a two-site network with its own intact
    check, and all four arms (intact, A, B, A+B) run on it.
- **Interaction.** Per puzzle, on Δ NLL and Δ logit margin, which are unbounded: I = Δ_AB − Δ_A − Δ_B.
  - On solve bits, interactions are fake by construction: a puzzle is lost only once.
  - Solve bits are compared only with independence per category: 1 − (1 − p_A)(1 − p_B).
- **Pairs and nulls.** Chosen pairs (R2 correlated, anticorrelated, unrelated; top units by cost) are reported against
  200 random same-site pairs.
- **Cumulative top-k** curves are drawn against random-k baselines.

### B1-B6 — owner-added analyses

- **B1 Stockfish centipawn loss.** For each puzzle and checkpoint, the played move is F2's top-1. Stockfish (installed)
  evaluates the position after the right move and after the played move at a fixed depth (14 first).
  - Centipawn loss by phase, theme, rating, and over checkpoints.
  - ~180,000 evaluations for the large set ≈ 20 min on the CPU, cached per (position, move, depth), so each
    checkpoint only evaluates moves not seen before.
  - Also on held-out corpus positions, for ordinary-play blunder curves.
- **B2 Checkpoint averaging.** Average the weights of k consecutive checkpoints (around an LR trough, and across a
  whole cycle), then probe on the wide and large sets.
  - BN running statistics are recomputed on the averaged weights (a calibration pass), since averaged weights don't
    match averaged statistics.
  - Seconds of GPU per average.
- **B3 Dose-response.** Through F4a's scale kind:
  - scale one unit by g ∈ {0, 0.25, 0.5, 0.75, 1, 1.25};
  - separately, replace its constant part with its mean while keeping its signal.
  - ~12 passes per unit, on 2-3 checkpoints, plus ordinary held-out corpus positions scored by `EvalCorpusCLI`'s
    policy and value losses.
  - Starts with block1.branch ch011, block0.mid ch113 and block1.state ch034 / ch118 (the units whose removal
    helped).
- **B4 Engram by geometry.** Per puzzle, R-mxrv vs Engram-on vs Engram-off at matched steps. Enrichment of genuine
  new solves by F1 geometry (open files, ray length to the first blocker, rook-king alignment, pawn direction). CPU
  over existing paired records, re-probing only where records are missing.
- **B5 Dynamics on the LR cycle.** Phase-fold `[DYNAMICS]`, `[LAYER-HEALTH]` and step-line metrics on the
  schedule's cycle (`LRMomentumCycleReadout`), and overlay A1's solved → missed / missed → solved counts from the
  dense records. CPU over existing logs.
- **B6 Negative-advantage audit.** On replay batches:
  - which moves the unlikelihood branch pushes down (by F1 move type and phase);
  - how often it pushes down a move that a later checkpoint plays and wins with;
  - its gradient share against the positive branch.
  It needs the trainer's per-sample loss terms on a sampled batch: a read-only probe under the probe isolation rules.

### A11 — cards

Each field names its producer. A missing producer shows an explicit "not available: <reason>".

- **Unit card.**
  - Ablation result and theme profile (R1), statistics (R7), feature card (A5; channel sites), similarity
    neighbours (R2), propagation (R8).
  - Probes (A3): the site's probe scores, plus this channel's probe weight, labelled as a weight, not as "the unit
    that carries the concept".
  - History of its cost: only from maps of the same lineage at other checkpoints (the base plan's 614,000 /
    300,000 maps), opened together through a multi-run loader. Without such maps: "no map at other checkpoints".
- **Puzzle card.**
  - Board with saliency (A6); right, played and top-5 moves (F2 or the live pass); lens by depth (A4).
  - The units whose removal breaks it (from loaded maps), its checkpoint history (A1), the value-head view (A7).
- **Position microscope.** Any FEN or edited board, evaluated live: top moves, value, lens, saliency.
  - Puzzle-only fields (accepted move, history, breaking units) appear only for a user-selected move, otherwise as
    unavailable.
  - A FEN carries no repetition history; the view says so.
- **Links.** Every view links to the unit and puzzle cards.

## Phases

Each phase: build → its tests (and all `Ablation*` classes) → recheck → independent reviews (Codex, a fresh agent,
agy) → fixes → commit → push. Data-producing phases pilot on the wide set beside both trainers (see "Cost and
contention"), then run on R-mxrv 782,000, then wider.

1. **Basics and run-folder index:** F0, R3 overlay, R5 site glossary, R10 input-plane table.
2. **Puzzle types:** R1 theme profile (with `AblationSummary`'s tag and rating contrasts), R4 theme grids, R11 / R12
   filter, S1 compare, S2 export, and the base plan's on-demand live pass for puzzles outside the exemplars.
3. **Checkpoint history:** F1 board labels, F2 records (schema 2, `--probe-records-out`, a new frozen probe build);
   A1, A2, B1, B2, B4, B5.
4. **Similarity and interventions:** F4a (intervention kinds, scale, multi-site networks); R2, A10, B3.
5. **Statistics and feature cards:** F3 (sample file, streamed statistics); R7, A5.
6. **Spatial units:** R6.
7. **Concept probes:** A3, A4, A8, B6.
8. **Propagation and patching:** F4b injection; R8, A9.
9. **Saliency and heads:** F5 input gradients; A6, A7 (with the `EvalCorpusCLI` reliability extension).
10. **Cards:** A11 (unit card, puzzle card, position microscope, multi-run loader).
11. **3D:** R9.

## Validation

Each step names the item it checks. Each one fails for the bug it names.

- **V-F0:**
  - `puzzles.json` row order equals the set file's. A set file with two puzzles swapped is refused by fingerprint.
  - Each bitset row equals its record's solved bytes.
  - A record altered after indexing is detected by its checksum, and its row is rebuilt.
- **V-R1/R4:**
  - For map-4 units, the profile's cells equal `breakdowns.jsonl`.
  - Category contrasts equal the stored specialists.
  - The tag-vs-complement contrast and its BY q equal a hand-worked fixture.
  - A test where "filtered − overall" and the complement contrast rank two tags differently shows the ST2 ranking.
- **V-R11/R12:**
  - With one stored theme and the full rating range, every unit's counts, Δ rate and McNemar p equal its breakdown
    cell. q is excluded: it is a different family (ST1).
  - A rating preset equals the rating cell.
  - A two-theme "any" filter equals a recount read from the raw records, not the bitsets.
  - BY q equals a hand-worked family.
  - Cold index build, warm load and filter recompute (including McNemar, BY and UI publish) are timed separately
    against the 100 ms target.
- **V-R2:**
  - Correlations equal a scalar oracle within 1e-5 on positive, negative and constant vectors; constant →
    "undefined".
  - Blocked equals single-block within 1e-5. (Accelerate's summation order varies with block size, so not bit for
    bit.)
  - A fixture of three units sharing a common damage component, two of which also share a specific effect: raw
    correlation ranks all three alike, and only the residualized one pairs the two.
- **V-R3:**
  - The overlay-state model closes on each of the four paths (unit test).
  - The published report's tip is checked by hand for each path.
- **V-R5/R10:**
  - For every architecture fixture in `AblationSitesTests` (SE, Engram, feature skip, scalar head, width
    staircase), each built site has a glossary entry, and its stated shape and unit count equal the built site's.
  - For each encoding, the per-plane table has `inputPlanes` rows.
  - Names derived from the table equal the removed literal tables for basic30, so a changed label fails.
- **V-R6:**
  - The intact check passes with the spatial keep.
  - On a Black-to-move position, encoder rank 0 equals zeroing the mover's back rank by hand in a production network
    (an absolute-rank implementation fails).
  - All 8 ranks together equal the whole-channel unit.
  - Hidden-unit and weight-masked sites refuse spatial units.
- **V-R7:** Statistics equal a CPU computation over the same sample on a small network, including a zero-only site
  (input planes) that the means pass skips today.
- **V-R8:**
  - On a fixture, per-channel mean |Δ| equals a CPU computation from two production readbacks: intact, and the unit
    removed by hand-edited weights.
  - A fixture unit with mixed-sign effects (Σ|Δ| ≠ |ΣΔ|) fails a sums-based implementation.
  - A zero-σ channel is reported "constant", not Inf or NaN.
  - A value.fc1 unit gives exactly 0 at policy.pre.
- **V-R9:**
  - The instance count equals the sites' element total (191,680 for R-mxrv).
  - Picking selects the right unit on a spatial site, a hidden-unit row and an Engram side slab (scene-model test).
  - Screenshot check.
- **V-S1/S2:**
  - Comparing a unit with itself gives all zeros.
  - A two-checkpoint compare equals a CPU paired difference.
  - Exported CSV re-reads equal to the table; the PNG is written.
- **V-F1:**
  - Hand-built positions: pins through each piece type, en passant, discovered checks, promotions.
  - On 10,000 held-out positions, legal-move lists and checkers equal Stockfish's (`go perft 1`, `d`). This is an
    independent implementation; comparing with the app's own generator would be a tautology.
  - Encoder-frame labels of a Black-to-move position line up with `BoardEncoder`'s piece planes.
- **V-F2:**
  - Totals equal `--probe-model`'s summary.
  - Records round-trip.
  - Schema-2 top-1 equals `--probe-positions-out`'s `top1Move`.
  - Schema-1 records still read.
- **V-F3:**
  - Moments and ridge statistics equal a CPU computation from a raw readback on a small fixture.
  - The readback network equals production under the intact rule.
  - Folds are identical across two checkpoints' runs, and no `PositionKey` appears in two folds.
- **V-F4a:**
  - g = 1 equals intact.
  - g = 0 with a zero fill equals the zero-ablation record.
  - Every refusal in the table is named.
  - A pair's four arms run on one network whose intact check was run.
- **V-F4b:**
  - Positive control: a full patch from Q into P at block k reproduces Q's downstream outputs within the intact
    tolerance. It fails if injections are ignored.
  - A self-patch equals intact. This is necessary but not sufficient.
  - A zero injection equals zero ablation.
- **V-F5:** Input gradients equal central finite differences on the continuous plane 17 (halfmove clock) and on a
  fixture, within tolerance.
- **V-A1/A2:**
  - A synthetic trajectory with two flips and unchanged endpoints is classified flapping (an endpoints-only
    implementation fails).
  - Raster rows match `--probe-positions-out` per puzzle ID on 3 checkpoints (row permutation fails).
  - Planted clusters are recovered (ARI ≥ 0.9); real clusters report ARI.
- **V-A3:**
  - A planted linear label in synthetic activations is recovered.
  - Shuffled labels give AUROC within 0.02 of 0.5.
  - Folds share no `PositionKey`.
- **V-A4:**
  - The raw lens at block4.state equals the production policy within the intact tolerance. This exercises the tower
    BN, activation and fusion replay.
  - On feature-skip and width-staircase fixtures, the raw lens is refused where widths differ, and a tuned lens
    fitted at the last block on noise-free data gives max |W − I| < 1e-3.
- **V-A5:** Matched quiet positions satisfy the neighbourhood rule and come from other games (test reads the
  boards).
- **V-A6:**
  - Occlusion of square s equals a separate forward pass on the hand-edited board.
  - An edit removing the rival move is reported "move removed".
  - Trained vs weight-randomized saliency must have Spearman ≤ 0.5, or the check fails.
- **V-A7:**
  - With asymmetric W/D/L, a child's value from the mover's view equals the network's value negated (win ↔ loss); a
    sign error fails.
  - Terminal children are counted apart.
  - Reliability-bin totals equal the position count, and the Brier score equals a per-position recomputation.
- **V-A8:**
  - CKA of a site with itself = 1 (sanity only).
  - Shuffling one checkpoint's rows drops CKA to the shuffled baseline (fails if the pairing is unused).
  - A known channel permutation is recovered exactly.
  - The random-network baseline uses debiased CKA.
- **V-A9:**
  - V-F4b's positive control.
  - On a fixture with a known injected effect, the matched patch restores more than the unrelated-donor control.
- **V-A10:**
  - On a fixture, two units on disjoint paths give I ≈ 0 on NLL, and two identical duplicate channels give I > 0.
  - The random-pair null is reported with every chosen pair.
- **V-A11:**
  - Card numbers equal the views they summarize (tests read both).
  - Each "not available" state renders for a run that lacks its producer.
- **V-B1:**
  - The right move's centipawn loss is 0 by construction on a fixture.
  - A cached evaluation equals a fresh one.
- **V-B2:** Averaging k copies of one checkpoint, without recalibration, reproduces its probe exactly.
- **V-B3:** g = 1 equals intact (V-F4a); g = 0 equals the zero record.
- **V-B4:** Re-probed records equal existing paired records where both exist.
- **V-B5:** Phase-folding the fed LR itself reproduces the schedule's cycle.
- **V-B6:** Trainer, optimizer, replay-buffer and random-number-generator (RNG) state are identical before and after
  the audit (probe isolation).
- **Every phase:** all `Ablation*` test classes pass; the full suite before the last commit.

## Review record (revision 2)

Sources: **RX** = Codex (`insight-plan-reviews-20261214/codex.md`), **RC** = fresh agent (`claude.md`), **RA** =
agy (`agy.md`; numbered section.item). Verdicts: adopted, partly (what was taken and why the rest wasn't), rejected
(one-line reason). "Where" names the plan section.

| ID | Finding (short) | Verdict | Where |
|---|---|---|---|
| RX1 | Universal intervention graph repeats the bf16 select failure; declare interventions per site; pairs on one instrumented graph; one-unit-kept test can't catch a wrong interaction | adopted | F4a table, multi-site rule; A10; V-A10 |
| RX2 | Dump size 3.83-7.67 (10⁹ B) per checkpoint; 6.28 (10⁹ B) all-site readback at 8,192; `.siteSums` can't give mean \|Δ\|; σ = 0; measure trainers' rates | adopted (sizes restated base-2: 3.57-7.14 GB, 5.85 GB) | Reference numbers; F3; R8; Cost and contention |
| RX3 | Phase 0 front-loads GPU work; missing data join (ordered set, fingerprints, schema 1); record lacks moves; reuse `--probe-positions-out` | partly: F0 join and phase order adopted; the binary store is `AblationPassRecord` schema 2, not the JSONL (a JSONL row is over 10× a 49 B record row; 866 checkpoints would pass 35 GB); JSONL gains top-5 from the same result | F0; F2; Phases |
| RX4 | Filter q can't equal stored q; specialist label misused for tags; fixed families; exploratory | adopted | ST1-ST3; R1/R4; R11/R12; V-R11/R12 |
| RX5 | Probe leakage (transpositions), fit on train/val only, prevalence, don't suppress nulls, CKA mispairing, Hungarian forced | adopted | F3 sample and folds; A3; A8; V-A3; V-A8 |
| RX6 | Last block ≠ policy-head input (tower BN, fusion, widths); puzzle activations needed | adopted | A4; V-A4 |
| RX7 | 20k sampling aliases the 10k cycle; define classes over observed checkpoints; synthetic two-flip test; raster permutation | adopted (every 1k checkpoint instead of a phase-balanced subset: all 866 exist) | A1/A2; V-A1/A2 |
| RX8 | Bitset 11,298 B, ~70 MB (10⁶ B) for 6,217; mmap gives no packed index; cold vs warm; value-only units undefined r | adopted (67.0 MB base-2) | F0; R11/R12; R2; V-R2 |
| RX9 | Legality explains flips; frozen solution-rival pair; plane vs board edits; Engram gradient; self-patch can't fail; batch edits | adopted | A6; A9; F5; V-F4b; V-A6 |
| RX10 | A7 calibration untested; terminal override; two child evaluations; proper scores; policy calibration wording | adopted | A7; V-A7 |
| RX11 | Use existing descriptions at their granularity (site registry, `planeGroups`); R7 zero-only sites; R9 granularity | adopted | R5/R10; R7; R9; V-R5/R10; V-R7; V-R9 |
| RX12 | Card fields without producers; restore compare and PNG export; R3 dismissal test | adopted | A11; S1/S2; R3; V-A11; V-R3 |
| RC1 | A1 aliased; probe all 866 on the large set | adopted | A1/A2 |
| RC2 | R8 needs paired intact; cost "one readback" wrong; 26 sites not ~15 | adopted (resident intact instead of a twin graph: no 2× cost) | R8; Reference numbers |
| RC3 | F3 4× too low; preact redundant; chunk readback; store site dtype not fp16 | adopted; preact partly: left out of the raw dump, kept in streamed statistics (cheap, post-activation moments differ) | F3 |
| RC4 | R2 dominated by common damage; heavy tails; self-r can't fail; bit-for-bit blocked fails spuriously | adopted | R2; V-R2 |
| RC5 | A10 solve-bit interactions non-additive; random-pair null; multi-unit pass bookkeeping unspecified | adopted | A10; V-A10 |
| RC6 | A3 opening leakage, training corpus, probe input/regularization/metric/control task, label frame | adopted | F1 frames; F3 sample; A3 |
| RC7 | A7 mate rule manufactures agreement; held-out corpus rating shift | adopted (held-out elite 2026-10 uses the training filter, so no rating shift) | A7 |
| RC8 | R11 q moves with view; contradicts base family; two specificity definitions | adopted | ST1-ST3 |
| RC9 | F2 would be a third format; extend `AblationPassRecord`; ~4 GB for 866; overlap with `LichessProbeComparison` | partly: schema 2 adopted, sized 3.57 GB; `LichessProbeExporter` JSON stays the GUI's snapshot format (a different consumer), and `LichessProbeComparison` compares two GUI exports, not a sequence | F2 |
| RC10 | Glossary from the site registry, not `ArchitectureDescription` | adopted | R5/R10 |
| RC11 | Plane names in three tables; replace, don't add a fourth | adopted | R5/R10; V-R5/R10 |
| RC12 | F4 readback should reuse `AnalysisTapRecorder`, with site list and chunk | partly: readback through `AblationSiteRecorder` (one site registry, `AblationSiteID` names); `AnalysisTapRecorder` stays the audit's, since renaming its taps would change audit output; chunking adopted | F3 |
| RC13 | No GPU budget; R6 ≈ 3,700 passes ≈ 3 h; channel × rank ≈ 40 h; pilot | adopted | Cost and contention |
| RC14 | Bitset 11.3 KB not 1.4 KB; mmap reads all 10 GB; cached bitset file | adopted | F0 |
| RC15 | SceneKit deprecated; 26 sites | adopted (Metal `MTKView`) | R9 |
| RC16 | Phase 0 too early; R6 needs only a new keep shape; R7 needs the means pass, not F3 | adopted; partly on R6: spatial keep also needs per-site refusals (F4a) | Phases; F4a; R7 |
| RC17 | Lens in the graph; must include tower BN; last-block validation passes by construction | adopted | A4; V-A4 |
| RC18 | Validations that can't fail (CKA self, r self, raster totals, "has a description", cluster stability, CKA bias) | adopted | Validation (V-R2, V-R5/R10, V-A1/A2, V-A8) |
| RC19 | A9 bit-exact self-patch impossible in bf16; patch the receptive field; selection bias | adopted | A9; V-F4b |
| RC20 | A6 gradient zero on empty squares; occlusion legality; randomization wording | adopted | A6; V-A6 |
| RC21 | R6 "both ways" impossible in one pass; mover-relative ranks; mean default | adopted (side-to-move breakdown) | R6; V-R6 |
| RC22 | R7 sample source; max / fraction need their own reductions | adopted | R7 |
| RC23 | Channel numbers align only on residual sites | partly: preact also aligned (a per-channel function of state), mid not | R2 |
| RA1.1 | R8 from `.siteSums` impossible; per-site networks; σ = 0; small sample | adopted | R8 |
| RA1.2 | Per-position fills on every site cost dummy feeds; weight-masked / bypass sites can't take spatial or inject | adopted | F4a; F4b |
| RA1.3 | No contention budget; ~5 s watchdog kills both trainers | partly: budget, pilot and chunk caps adopted; 5 s is the app's `[GPU-SLOW]` log threshold, not macOS's watchdog, so it is used as the pilot's stop signal | Cost and contention |
| RA1.4 | Bitset 8× off; 6,217 files can't be mapped (FD limit); McNemar loop cost | partly: sizes, packed index, precomputed log-factorials adopted; a mapping outlives its file descriptor, so FD count isn't the limit — the 10 GB first read is | F0; R11/R12 |
| RA1.5 | Dump 4× low; fp16 overflow; dump trunk only; stream R7 / A5 | adopted (F3 already streamed since `b8bc2e95`; raw dump residual only, site dtype) | F3 |
| RA1.6 | A6 needs a backward graph; Engram gradient zero | adopted | F5; A6 |
| RA1.7 | Raw lens broken on pre-act, staircase, feature skip; tuned lens spec | adopted; tuned lens fitted by ridge to the `tower` activation rather than by KL training (fits from F3's statistics, no training loop) | A4 |
| RA1.8 | SceneKit instancing wrong; Metal | adopted | R9 |
| RA2.1 | `puzzles.json` never written; manifest lacks set path and structured architecture; no top-5 in records | partly: `puzzles.json`, set path, index adopted; architecture JSON rejected — the model hash names it and a copy would be a second description | F0; F2 |
| RA2.2 | Phases 1-2 need no F1-F4; reorder | adopted | Phases |
| RA2.3 | A11 cost history has no producer; compare and PNG export dropped | adopted | A11; S1/S2 |
| RA2.4 | Probe loop runs a frozen binary; replace the script only between runs | adopted | F2 |
| RA3.1 | R5 via `ArchitectureDescription` violates "nothing derives sites a second way" | adopted | R5/R10 |
| RA3.2 | F1 duplicates material, phase, pins, attacks, move types | adopted | F1 |
| RA3.3 | F2 third store beside `--probe-positions-out` and `AblationPassRecord` | adopted | F2 |
| RA3.4 | F3 third tap registry; unify on `AblationSiteID` | partly: F3 reads through `AblationSiteRecorder`; audit tap names kept (RC12) | F3 |
| RA3.5 | Browser recomputation contradicts `AblationSummary`; families | adopted | ST1, ST5 |
| RA3.6 | R7 vs F3 source contradiction | adopted (R7 in the map's stats pass; one `ActivationStatistics` type) | R7; F3 |
| RA3.7 | A7 calibration duplicates `EvalCorpusCLI` | adopted | A7 |
| RA4.1 | A10 floor effect; NLL / margin; independence baseline; multi-site intact check | adopted | A10 |
| RA4.2 | A3 leakage, metrics, frame, material is linear in inputs, λ for controls | adopted | A3; F1 |
| RA4.3 | R2 outliers; 152 value units give NaN | adopted | R2 |
| RA4.4 | A7 terminal OOD boards, sign flip, sacrifice confound, game clustering, puzzle shift | adopted | A7 |
| RA4.5 | A8 flattening, debiasing, diagonal first, dead channels, raw positions across architectures | adopted | A8; F3 sample |
| RA4.6 | A1 aliasing (variable-period keyframes); rating confound in the atlas | adopted (R-mxrv's cycle is fixed at 10k; folding uses `LRMomentumCycleReadout`, which handles keyframes either way) | A1/A2 |
| RA4.7 | A9 single square too small; weak control; edit legality | adopted | A9 |
| RA4.8 | Specialists only for categories; q thresholds 0.05 vs 0.01; contrast definition | adopted | ST2; R1/R4 |
| RA5.1 | A6 empty-square occlusion can't fail | adopted (V-A6 checks against a hand-edited board instead) | V-A6 |
| RA5.2 | A6 randomization "must change" too weak | adopted (Spearman ≤ 0.5) | V-A6 |
| RA5.3 | R11 equality fails for q | adopted | V-R11/R12 |
| RA5.4 | R2 bit-for-bit; self-correlation on zero-variance units | adopted | V-R2 |
| RA5.5 | F3 equality with analysis taps impossible (coverage, fp16) | adopted (CPU oracle from a raw readback) | V-F3 |
| RA5.6 | F1 legal-move check is a tautology | adopted (Stockfish as oracle) | V-F1 |
| RA5.7 | A3 "beat controls" gate impossible / suppresses nulls | adopted | A3; V-A3 |
| RA5.8 | A7 terminal-child test checks only the rule branch | adopted | V-A7 |
| RA5.9 | R6 all-ranks test blind to a black-flip error | adopted | V-R6 |
| RA5.10 | A4 last-block lens fails on feature skip, doesn't test tuned lens | adopted | V-A4 |
| RA5.11 | A2 stability unfalsifiable | adopted (ARI, threshold) | A1/A2; V-A1/A2 |
| RA6.1 | R3: no overlay in the in-app canvas; which surface? | adopted (the report's `#tip`; the same rules for new overlays) | R3 |
| RA6.2 | R6 non-spatial / weight-masked / input sites, grammar, schema, side to move | adopted | R6; F4a |
| RA6.3 | R11 unrated puzzles, non-exemplar moves, hover stutter | adopted | R11/R12 |
| RA6.4 | R7 weight statistics: CLI or browser; per-square display | adopted (CLI writes `stats/`) | R7 |
| RA6.5 | A5 exact matches mostly empty; distance; dedupe | adopted | A5 |

No finding was rejected outright. The partly-adopted ones reject only the sub-points named in their rows: JSONL as
the store, architecture JSON in the manifest, renaming the audit's taps, the 5 s watchdog claim, the FD-limit claim
and KL-trained tuned lenses.

## Not planned (proposed by one or two lists; kept for later)

From the merged candidate table: mirror invariance (cand. #16), illegal-move mass anatomy (cand. #17),
multi-move puzzle continuation (cand. #18), Engram key frequency and collisions (cand. #20), weight spectra and
effective rank (cand. #23). (#3, #4 with #19, #14, #15, #21, #22 were added as B1-B6.)

## Candidate analyses beyond the browser (2026-12-14)

Owner asked for creative ideas from three independent sources: this session (C), Codex (X) and agy (A). Each
wrote its list without seeing the others' (the full lists and the shared prompt are in
`analysis-ideas-20261214/`). Merged and ranked here by value for cost; the owner picks which become phases. (Kept as
written; costs here are the lists' first guesses, superseded by "Cost and contention".)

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

Shared prerequisite (as the lists proposed it): one activation-dump command (sampled positions × every site,
written once per checkpoint) unlocks #5, #6, #7, #11 and #23; revision 2 replaces it with F3's streamed statistics.
All three lists suggest starting with #1-#4, which need little or no new GPU work.
