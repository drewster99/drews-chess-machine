# Network insight tools: ablation browser second release and interpretability analyses

Owner requests 2026-12-13 / 2026-12-14. Builds on `NETWORK_ABLATION_MAP_PLAN.md` (the ablation map, its run
folders and the first browser). Status: **implemented, revision 3** (phases 1-11 done 2026-12-16, see the phase table; planned 2026-12-14; owner: do every item the owner asked
for, plus every analysis all three idea lists proposed, folding them together where they overlap); implementation
starts after the first release's review fixes land, unattended, phase by phase, by agents that read only this plan
(see "Running unattended").

Revision 2 folds in three independent reviews of revision 1 (commit `3e465e0f`): Codex, a fresh agent and agy, with
their shared prompt, copied verbatim to `insight-plan-reviews-20261214/`. Every finding was checked against the code
and is listed with its verdict in "Review record (revision 2)". The reviews read revision 1, before B1-B6 and the
streamed F3 (commit `b8bc2e95`). Findings about the old F3 dump are applied to the streamed design.

Revision 3 folds in the final pre-implementation review of revision 2 (commit `854339bd`), by Codex, copied verbatim
with its prompt to `insight-plan-reviews-20261214/rev2-codex.md` and `rev2-prompt.md`. Every finding was checked
against the code it cites; verdicts are in "Review record (revision 3)". Scope is unchanged (owner): R1-R12, A1-A11,
B1-B6 and S1-S2 all stay; only how they are done changed.

Sizes are base-2 (1 KB = 1024 B, 1 MB = 1024² B, 1 GB = 1024³ B), with exact byte counts where they were computed.

## Implementation status

| Phase | State | Notes |
|---|---|---|
| 1 — Basics and run-folder index | done 2026-12-14 (code `34ed1d7f`, frozen DCM-2971-34ed1d7f); maps 1-4 indexed (map 4: 70,646,394 B of rows, 702.9 s cold); map 4 `stem` replay accepted bit-identical | decisions, deviations, review verdicts: `insight-plan-notes.md` "Phase 1"; data: `experiments/20261214-network-insight/README.md`. Left: on-screen checks of the browser glossary and the report tip (V-R3) |
| 2 — Puzzle types | done 2026-12-14 (code `5a98b1a1` + `5af5d5e2`, frozen DCM-2982-5af5d5e2); maps 1-4 summaries rebuilt with tag and rating-band contrasts (map 4: 6,227 passes, 41,532 specialists); 2026-12-13 theme table re-derived under ST2; map-4 filter recompute 52.7-131 ms (load-dependent) | decisions, Codex verdicts: `insight-plan-notes.md` "Phase 2"; data: `experiments/20261214-network-insight/README.md`. Left: screenshots of the new views and the on-screen checks (GUI not launched unattended), full test suite |
| 3 — Checkpoint history | done 2026-12-14 (code `3325e982` + speed-only `e524a2d3`, `fe3d6c73`, `36b7df1e`, `5c83b44b`, `e01df9be`; frozen DCM-3001-36b7df1e (records), DCM-3007-e01df9be (history, averages, losses), DCM-2993-3325e982 (Engram geometry)); 895-checkpoint frozen list; 895 schema-2 records (4.5 GB), totals equal `large_probe.jsonl` 895/895; classes, flips on the LR cycle, atlas (k = 2, ARI median 0.32: not stable), B5 dynamics, B1 on 100k/500k/890k (puzzles + 2,000 held-out positions), B2 trough / cycle averages with a k = 1 calibration control, B4 over 461 run-steps | decisions, Codex verdicts: `insight-plan-notes.md` "Phase 3"; data: `experiments/20261214-network-insight/README.md`. Left: Checkpoints-tab screenshots (GUI not launched unattended), full test suite |
| 4 — Similarity and interventions | done 2026-12-14 (code `5a39073b` + speed / memory `5a0bf362`, `d400ac6f`, `27318c28`; frozen DCM-3017 (similarity), DCM-3019 (pair choice), DCM-3021 (pilot ladders, pair run), DCM-3023 (similarity memory check, B3)); `similarity/{zero,mean}.bin` and selection-half files for map 4; both pilot ladders clean through 8,192; pair run complete (400 pairs incl. 200 nulls, 20 curves, 1,274 arms, 66 networks each passing its intact check, interactions on the 45,122-puzzle evaluation half); B3 for 4 units × 12 settings × 3 checkpoints with held-out corpus losses | decisions, Codex verdicts: `insight-plan-notes.md` "Phase 4"; data: `experiments/20261214-network-insight/README.md`. Left: browser screenshots and on-screen checks (GUI not launched unattended), a cost-matched A10 null, full test suite |
| 5 — Statistics and feature cards | done 2026-12-15 (code `9b5f6b56` + review fixes `9bcaf60e`, `14d80cc5`, `fef5d724` and validation-only `08223ced`, `4c721c33`; frozen DCM-3045-fef5d724 for every data run); one readback network per site (an all-site network moved 806 puzzles); 21 of 26 sites bit-identical to production, the five `block<i>.branch` sites (309-591 puzzles: reading conv2's output stops its fusion) kept under a named allowance; 20,000-position held-out sample; F3 statistics of 782,000 (472 MB); map 4's `analysis/stats/` for all 26 sites; quiet matches for block0.state and block2.state | decisions, Codex verdicts: `insight-plan-notes.md` "Phase 5"; data: `experiments/20261214-network-insight/README.md`. Left: browser screenshots and on-screen checks, the branch-allowance call, full test suite |
| 6 — Spatial units | done 2026-12-15 (code `699af67a` + review fixes `502a9545`; frozen DCM-3057-699af67a for every data run); pilot ladder clean through 8,192 (intact = production, 0 puzzles, on both piloted sites); map5 (wide, block2.state, 160 passes) and map6 (large, `spatial`: 3,920 passes, 12.7 h, every site's intact = production); summaries split by side to move; browser Board tab | decisions, Codex verdicts: `insight-plan-notes.md` "Phase 6"; data: `experiments/20261214-network-insight/README.md`. Left: Board-tab screenshot and on-screen checks, maps 5-6 index and report, the zero-ablation file / rank asymmetry at block0.state, full test suite |
| 7 — Concept probes | done 2026-12-16 (code `84ca1bab` + review fixes `de03c390`, `b470d873`, `a8c73eb9`, `66103981`; frozen DCM-3065 (lens ladder), DCM-3076 (probes, twin, pairs, lenses), DCM-3079 (B6)); maps 5-6 indexed, map 6 report; lens ladder clean through 8,192; A3 probes with control task and untrained twin on 782,000 (replay of F3 bit-identical); A4 raw lens at 7 checkpoints, tuned at 772k / 782k; A8 CKA within 782,000 and the twin, five paired passes 732k→782k plus 782k vs twin with channel matching; B6 on the 782,000 snapshot with 5 later checkpoints and Stockfish | decisions, Codex verdicts: `insight-plan-notes.md` "Phase 7"; data: `experiments/20261214-network-insight/README.md`. Left: full test suite, end-to-end CLI fixture tests, tuned lenses before 772k |
| 8 — Propagation and patching | done 2026-12-16 (code `efdadc7a` + review / redesign fixes `1ff69369`, `2bcdea2e`, `32925b17`, `f2c1a481`, `71ab9bf1`, `ab0f73a1`, `b3d7ca81` and the browser caption fix; frozen DCM-3102 (injection ladder 512-8,192: intact = production, positive control exact), DCM-3107 (A9), DCM-3111 (R8)); map 4 means regenerated (equal to the legacy arrays); R8 for all 6,227 map-4 passes with per-unit floors; A9 on 2,048 large-set pairs over 5 blocks | decisions, six Codex reviews, the two bf16 effects (rounding of a put-back tensor; R8's floor): `insight-plan-notes.md` "Phase 8"; data: `experiments/20261214-network-insight/README.md`. Left: browser screenshot and on-screen check, full test suite |
| 9 — Saliency and heads | done 2026-12-16 (code `980c1fa2` + review fixes `477fb254`, `8d0d978e`; frozen DCM-3126 (pilot ladder 512-8,192: fp32 vs production 0.98 % of solved bits, plane-17 check 99.37 %; A6), DCM-3128 (A7, value reliability)); A6 on 1,000 missed large-set puzzles (sanity check passed: trained vs random median Spearman ≈ 0); A7 policy calibration on 90,378 puzzles and head agreement on 40,265 misses (terminal children apart); value reliability on 50,000 held-out games for 782,000 and 1,000,000 | decisions, three Codex reviews, the plane-17 step diagnostic: `insight-plan-notes.md` "Phase 9"; data: `experiments/20261214-network-insight/README.md`. Left: full test suite, an evaluator-level `--eval-reliability` test, A6 / A7 at other checkpoints |
| 10 — Cards | done 2026-12-16 (code `77173571` + review fixes `8c6570f6`, `863c773b`; no data command, so no frozen build); unit card, puzzle card and position microscope as the browser's overlay under R3's rules; insight products found by their own model / set provenance (newest build, others named); multi-run lineage loader (map 4's lineage: the other maps of the 782,000 file and the 484,000 timing map); breaking units across maps of the model on the set; CSV / PNG export | decisions, Codex verdicts: `insight-plan-notes.md` "Phase 10"; data sources: `experiments/20261214-network-insight/README.md`. Left: screenshots and on-screen checks (GUI not launched unattended), full test suite, full maps at other checkpoints for cost history |
| 11 — 3D | done 2026-12-16 (code `66e1c6d1` + review fixes `edb76d53`, `75431a34`, `0f2595e6`, `65f905dd`; no data command, so no frozen build); the browser's 3D tab: one instanced Metal cube per activation element of every site with a tensor (191,680 for R-mxrv), ID-buffer picking that selects the unit the shown quantity is defined on (channel, R6 square, or R8 feeder target), quantities ablation cost and filtered cost (per channel, per square), R7 activation statistics (per element) and R8 propagation (per downstream channel), slices by channel or square, PNG export; offscreen layout preview in `experiments/20261214-network-insight/phase11/` | decisions, five Codex reviews: `insight-plan-notes.md` "Phase 11"; README phase 11. Left: on-screen screenshot and checks (GUI not launched unattended), full test suite |

## What changed in revision 3

1. **Unattended running is specified** (new section "Running unattended"): how to build and test overnight
   (`xcodebuild build-for-testing` + `test-without-building -only-testing:` into a scratch derived-data folder,
   trashed after), frozen builds for data commands, and the GPU rules beside the two live trainers.
2. **The pilot climbs to the production chunk.** The wide set (4,435) never reaches the 8,192-position chunk, so
   every new graph is piloted at 512 → 1,024 → 2,048 → 4,096 → 8,192 positions on the large set. A GPU fault in any
   process ends all analysis GPU work for the night.
3. **The logit margin comes from raw logits.** The stored NLL is floored at 1e-8 and the top 5 can omit the rival,
   so schema-2 rows carry a margin block (rival index, own margin, margin against the intact pass's rival), computed
   while scoring.
4. **New GPU products for existing maps go to a versioned `analysis/` folder**, never into the map's resume. Legacy
   schema-1 means are regenerated, not trusted, and each analysis replays stored rows before using a new build.
5. **A4's lens maps to the last block state**, then runs the production tail once. `.tower` is recorded after the
   tower-end BN and activation, so revision 2's lens applied that tail twice.
6. **A8 across checkpoints needs a paired pass.** One checkpoint's statistics cannot give cross-model products, so a
   two-model streamed pass accumulates them. Channel matches are fitted on the train fold and scored on test.
7. **A10 runs every arm on its own instrumented network**, keyed by the instrumented site set. Nulls are matched by
   site pair and method. Interactions are confirmed on held-out puzzles, and a fixture has an analytically known
   softmax interaction.
8. **Corrected numbers.** Map 4 has 6,253 records (3,126 zero + 3,101 mean + 26 intact). R6 has 24 spatial
   non-input sites (3,920 passes). A channel × rank / file sweep has 2,048 units per 128-channel site. A1's 1.7 s
   was GPU time only.
9. **Producers named for every promised quantity:** A5's quiet-match pass, R7's reference sample on zero-only runs,
   B3's two dose equations through one affine intervention, B6's gradient at the logits on an offline trainer
   snapshot, and B1's terminal, mate and cache rules.
10. **Encoder geometry and constant planes come from the code.** One extracted `BoardEncoder` square mapping (tensor
    row 7 is the mover's back rank), and constant or broadcast planes come from `InputEncoding`, not plane 24.
    F4a lists the Engram gate site.
11. **Statistics edge cases.** Count-based `AblationSummary` functions for filters. An all-puzzles filter has no
    complement. "Full rating range" means no rating filter. The 100 ms target is for a warm recompute only.
12. **Checkpoint history uses the real trajectory:** 866 files, seven model IDs and five off-grid segment ends. They
    are sorted by trainer step into a frozen list, and flips are normalized by interval. ARI compares two medoid
    fits on one common puzzle set.
13. **Phases are concrete.** Each lists files, commands, test classes, validation and acceptance.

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
- **Records (counted on disk, `map4-782k-large/passes/`):** 6,253 `.bin` records: 3,126 zero + 3,101 mean ablation
  passes (6,227 passes) + 26 site intact records. They hold 10,741,750,002 B (10.0 GB). `units.jsonl` has 6,227
  lines. The run took ≈ 6.0 h beside both trainers (≈ 3.5 s per large-set pass), with peak 2.3 GB.
- **Means files:** 25 `means.<site>.json`, written by schema 1 as bare Float arrays, with no site, sample, model or
  digest. The current reader, `AblationRunFolder.SiteMeans.read`, refuses them.
- **Pass record:** 19 B per row (UInt8 solved, UInt16 rank, Float32 NLL, 3 × Float32 value). The large set is
  90,378 rows: 1,717,182 B of rows, 1,717,234 B per file with header and trailer.
- **Spatial sites:** 24 non-input sites have an 8×8 layout: stem, 5 × (preact, mid, branch, state), tower,
  policy.pre (all 128 channels) and value.conv (24 channels). value.fc1 has none.
- **Large-set probe of one checkpoint:** median `gpuMs` 2.07 s over the 866 lines of `large_probe.jsonl`. `gpuMs`
  covers the batched forward and readback only (`SessionController+TacticalProbe.runBatch`). It excludes model load,
  encoding, the CPU fold and any record writing, so a complete checkpoint is timed in phase 3's pilot.
- **Checkpoints:** the 866 large-probe lines name 866 distinct files under seven model IDs (one per lineage
  segment's writer). 861 are on the 1,000-step grid; five are segment ends at trainer steps 765, 106,140, 382,386,
  440,982 and 502,757 (`experiments/20261201-mxrv-5x3x3-elite/README.md`).
- **LR schedule:** a 0.002 ↔ 0.02 cosine cycle with a 10,000-step period (`experiments/20261201-mxrv-5x3x3-elite/README.md`).
- **Held-out corpus:** `20261108-100629-lahw9i` (name `elite-heldout-2026-10`, `HELDOUT_EVAL_AND_SHARPNESS_PLAN.md`
  phase 0): Lichess October 2026, the training corpus's elite filter, never trained on.
- **Live trainers** (both frozen builds, `--replay-corpus` on the elite corpus): R-mxrv (`DCM-2701-e5e79ab2`) and
  file-every-block (`DCM-2898-4886bc9d`). A GUI-less Lichess bot (`DCM-2893-226b406c`) also runs. None of them is ever
  touched.

## Cost and contention

Two trainers share the GPU with every command this plan adds.

- **Pilot ladder, through the production size.** The wide set has 4,435 puzzles, below the 8,192-position forward
  chunk, so a wide-set pilot never runs the full-size executable. Every new graph (each new network kind, readback
  mode, intervention or chunk size) is therefore piloted on the large set at 512, 1,024, 2,048, 4,096 and then
  8,192 positions per submission. Each rung runs only after the previous one finished clean. For each rung the pilot
  records:
  - each trainer's steps/s from its step lines, before, during and after;
  - the command's peak footprint and per-chunk GPU time;
  - any `[GPU-SLOW]` line (a command buffer ≥ 5 s, `GPUSubmission.slowBufferMs`) in the command's own log.
- **Stop rules.**
  - A `[GPU-SLOW]` line in the command's log stops the ladder. The largest clean rung becomes the command's chunk
    size, recorded in its output.
  - A GPU fault anywhere ends all analysis GPU work for the night, with no retry. That means `[GPU-ERR]`,
    `[GPU-SYSLOG]` or `[GPU-INFLIGHT]` in the command's log or either trainer's session log, or a trainer exiting
    (exit 36 = GPU fault). The fault is written to the phase's notes for the owner. A GPU reset kills the other
    processes' in-flight work: R-mxrv lost segment 5 this way on 2026-12-07 (exit 36, no save after the fault).
  - A slower trainer is recorded, not refused: the owner accepts slowdowns (2026-10-05).
- **Watching the trainers.** Their session logs are the newest `dcm_log_*.txt` files whose `[APP]` line names
  build 2701 or 2898. A small watcher, started in the background before each GPU command and stopped after it, runs
  `tail -F` on both logs and on the command's log. It also checks `kill -0` on both PIDs every 30 s. On a stop rule
  it writes one line to the phase's notes and sends SIGINT to the analysis command only (never to a trainer).
- **Chunk sizes.** Forward chunks stay at most `ProbeModelCLI.forwardChunkPositions` (8,192), lowered by the ladder.
  Any readback of intermediate tensors is chunked so one chunk's readback stays ≤ 512 MB. A fp32 readback of every
  site at 8,192 positions would be 8,192 × 191,680 × 4 B = 6,280,970,240 B (5.85 GB); at 512 positions it is
  392,560,640 B (374 MB).
- **The pilot replaces estimates.** Each phase's measured times replace the estimates in this table, as in the base
  plan:

| Item | Work | Estimate (large set beside both trainers) |
|---|---|---|
| A1 | 866 checkpoints × one large probe | ≥ 866 × 2.07 s = 30 min of GPU time alone; load, encode, CPU fold and record writing timed on one checkpoint first; F2 records 4.37 GB |
| R6 | 24 spatial non-input sites × (8 ranks + 8 files + 64 squares) × 2 methods = 3,840 passes, + 80 input-plane passes (zero only) = 3,920 | ≈ 3.8 h (3,920 × 3.5 s) |
| R6 channel × rank / file | 128 channels × 16 = 2,048 units × 2 methods = 4,096 passes per 128-channel site | ≈ 4.0 h per site, on request only |
| R8 | every unit of a map on 1,024 sampled puzzles (1/88 of a large pass) | ≈ 15 min for map 4 + readback; pilot first |
| A10 | per arm one pass; ≈ 200 chosen pairs and 200 matched random pairs, × 2 methods, × 3 arms (A, B, A+B) = 2,400 passes, + one intact pass per instrumented network, + cumulative curves (≈ 160 passes) | ≈ 2.6 h |
| B3 | 4 units × 11 settings × 3 checkpoints = 132 passes, + held-out corpus scoring per setting | ≈ 8 min GPU + corpus scoring |
| F3 | 20,000 positions per checkpoint, 2 passes (statistics, then probe scoring) | minutes per checkpoint |
| A4 | one puzzle pass with a readout per block | ≈ 2 × a probe pass per checkpoint |
| A6 | 64 edited boards per puzzle, batched per chunk | ≈ 1 min per 1,000 puzzles |

## Running unattended (builds, tests, data commands)

Every phase is implemented by an agent that reads only this plan, overnight, beside the two live trainers. These
rules override the project's interactive defaults for this plan's implementation only (owner, 2026-12-14).

- **Never touch the trainers or the bot.** Never signal, renice, pause or restart a process running from
  `FrozenBuilds/` or a `--replay-corpus` / `--lichess-bot` process. Never open their sessions, logs (except to read
  them) or model files for writing.
- **Builds.** From the repo root, with `DD=/private/tmp/claude-501/s/382961172324/scratchpad/dd-insight` (never
  Xcode's own `~/Library/Developer/Xcode/DerivedData`):
  ```
  xcodebuild build-for-testing -project DrewsChessMachine/DrewsChessMachine.xcodeproj \
    -scheme DrewsChessMachine -destination 'platform=macOS' -derivedDataPath "$DD" -quiet
  ```
  - The build must finish with no errors and no new warnings. Compare warnings against the phase's first build.
  - Every build bumps `DrewsChessMachine/build_counter.txt` and regenerates `App/BuildInfo.swift`. Never hand-edit
    them, and stage them only in a frozen-build commit (below).
  - One build at a time. Never run two `xcodebuild` processes at once.
- **Tests.** After `build-for-testing`, one test class (or method) per invocation:
  ```
  xcodebuild test-without-building -project DrewsChessMachine/DrewsChessMachine.xcodeproj \
    -scheme DrewsChessMachine -destination 'platform=macOS' -derivedDataPath "$DD" \
    -only-testing:DrewsChessMachineTests/<Class>[/<method>]
  ```
  - The scheme's test plan sets `DCM_RUN_SLOW_TESTS=1`, so never select a gated forensic class
    (`MacOS27NaNIsolationTests`, `ConvKernelExecutionPathNumericsTests`, `MPSGraphFP32ConvWeightGradientBugMapTests`,
    or any class calling `SlowTestGate.requireEnabled`).
  - A test class that runs MPSGraph is GPU work: it follows the GPU rules below and runs only when no analysis GPU
    command is running.
  - The full suite is not run unattended (owner: no full suite unless asked; queue long suites for low
    contention). Each phase runs its own new classes, every `Ablation*` class (`AblationRunFolderTests`,
    `AblationRunTests`, `AblationSitesTests`, `AblationSummaryTests`, `AblationUnitSelectionTests`) and the
    existing classes named in its "Tests" line. The full suite is left to the owner, listed in the final summary.
  - New tests follow the project's rules. Private `UserDefaults` through `makeTemporaryDefaultsSuite()`. Test real
    files the app writes; never add an app input path only for tests. A bug-fix test is shown failing before the
    fix.
- **Data commands run from a frozen build.** After a phase's code is committed and built, copy the product:
  `ditto "$DD/Build/Products/Debug/DrewsChessMachine.app" "$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-<build>-<git8>.app"`
  (build number from `BuildInfo.swift`, 8 characters of `git rev-parse HEAD`). Then commit
  `build_counter.txt` + `BuildInfo.swift` as "Build <N> (frozen as DCM-<N>-<git8>): <phase>", as earlier frozen
  builds were. Every data command in this plan runs from that frozen path, never from `$DD`.
- **GPU rules.** One analysis GPU process at a time (data command or GPU test class), each under the watcher and
  stop rules of "Cost and contention". New graphs climb the pilot ladder first. Long commands run in the background
  with a completion notification, never a sleep loop.
- **Cleanup.** At the end of the night (and before any rebuild from scratch), `trash "$DD"`. Never `rm -rf`.
- **Commits.** Per phase: stage only the files the phase changed (never the dashboards, experiment data or other
  untracked files already in the tree) with `git add <file>…`. Commit with a plain message and no AI attribution,
  then a bare `git push`. Never amend, stash, reset, rebase or force-push.
- **Reviews.** Codex runs with stdin closed: `codex exec -s read-only -o <out>.md - < <prompt>.md`. Every finding is
  checked against the code before acting on it.
- **Blockers.** Record the decision taken and its reason in the phase's notes (`documentation/plans-active/insight-plan-notes.md`,
  one section per phase), then continue. Never stop for a question the plan answers.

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
  ⌈90,378 / 8⌉ = 11,298 B per record; for map 4, 6,253 × 11,298 = 70,646,394 B (67.4 MB).
  - It is built once by reading every record (10.0 GB for map 4; the cold build time is measured and recorded).
  - Each row is keyed by its record's SHA-256 trailer, so a changed record invalidates exactly its row.
  - The records stay unmapped. Mapping 6,253 files would still read 10.0 GB on first touch.
- **Writing safely.** `--ablation-index` takes the run folder's `.lock` (`FileSafety.openExistingRegularFileWithExclusiveLock`,
  as `--resume` does), so it never runs beside a map writing the same folder. Every file it writes is staged and
  published through `FileSafety` (`replaceRegularFile` with the identity read at inspection), `index/` last, so a
  reader never sees a half-written index.
- **No architecture JSON in the run folder.** The model file's hash names the architecture, and the manifest's site
  list plus `AblationSiteID` describe the sites. A copy would be a second description.

### F0b Analysis outputs for existing maps (phase 1)

R7 statistics, R8 propagation, A5 quiet matches and the on-demand live pass add GPU products to maps that already
exist. A map's own resume refuses another build (`AblationMapCLI`: "only `--ablation-summaries-only` may use another
build"), and that guard stays. So new products never resume the map.

- **Folder.** `<run>/analysis/<product>/`, with its own `manifest.json`: product name and schema, build and git,
  model file SHA-256 (must equal the map's `model_content_sha256`), set fingerprint, sites. Each product has its own
  schema number, separate from the map's.
- **Replay check before any new GPU product.** The analysis command re-runs, on its own build, each involved site's
  intact pass and three of that site's stored zero-method unit passes (the first, middle and last unit by name;
  zero needs no means, so the check does not depend on the legacy means). It compares
  them with the stored rows under the map's intact rule (≤ 1 in 1,000 puzzles changes solved). A larger difference
  refuses the product and names the site. `--ablation-allow-intact-difference` is not honoured here.
- **Legacy means.** Schema-1 `means.<site>.json` files are bare arrays with no provenance, so they are never read by
  new code. Map 4's `reference_sample.json` is a recipe (corpus `20260704-215145-op24Gp`, seed, stream
  `analyzer.engram.position_sample`, 16,384 positions, one per game) with no positions digest. A product that needs
  means regenerates the positions from that recipe through the same sampler the map used. It records their SHA-256
  and recomputes the means on them, written as `SiteMeans` (site, sample digest, model SHA-256, values digest) under
  `analysis/means/`. The max |difference| from the legacy array is recorded in the product's manifest. A difference
  above 1e-3 × the site's mean |value| means the recipe did not reproduce: it is flagged there and in the browser,
  and the regenerated means are still the ones used.
- **Lock and publication** as F0: the run folder's `.lock` is held for the whole command, and every file is
  published through `FileSafety`.
- **One reader.** `AblationRunFolder` gains `analysisProduct(named:)`, the only reader of `analysis/`, used by the
  browser and the CLI products (the HTML report, as built, reads only the run's own files).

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
  frame (mover-relative, vertically flipped for black). Activations are in the encoder frame; displays use the
  absolute frame.
  - Today the flip is inline in `BoardEncoder.writeBasicBlock` (`sourceRow = flip ? 7 - row : row`; also the
    en-passant row). Phase 3 extracts it as `BoardEncoder.encoderSquare(row:col:perspective:) -> (row, col)` and its
    inverse. `writeBasicBlock` calls them, and so do F1, R6 and A6. There is no second copy.
  - Geometry: `GameState.board` row 0 is rank 8, so for either mover, tensor row 7 is the mover's back rank and row 0
    is the opponent's. Mover-relative rank m (1 = the mover's back rank) is tensor row 8 − m.
- **Constant and broadcast planes come from `InputEncoding`.** A plane is per-square only if the encoding says so. A
  plane that is the same on every square (castling, halfmove clock, repetition counts and patterns, the `basic25`
  board-edge marker) is a broadcast plane. `InputEncoding` gains one per-plane property (part of R10's table):
  `.perSquare` / `.broadcast` / `.constant`. Every consumer (R6 input units, A6 occlusion, F5 labels) reads it,
  never a plane index: plane 24 is the edge marker only in `basic25`, and a repetition-pattern plane in `basic30`.
- **Identity.** A position's identity is its `PositionKey`.

### F2 Puzzle-results store (phase 3)

- **One format.** The per-puzzle store is `AblationPassRecord` (`App/AblationMapCLI.swift`) **schema 2**. Rows are
  as in schema 1 (19 B), plus two blocks announced in the header. Schema-1 records still read; their margin and
  moves read as "not recorded".
  - **Margin block (always in schema 2), 10 B:** rival policy index UInt16 (encoder frame; `0xFFFF` = none), margin
    Float32, frozen margin Float32 (NaN = unavailable).
  - **Top-moves block (optional), 31 B:** count UInt8 (0-5; fewer than five legal moves gives fewer), then 5 ×
    (policy index UInt16 + Float32 probability), padded with `0xFFFF` / NaN.
  - A row is 29 B, or 60 B with top moves. The large set with top moves is 90,378 × 60 = 5,422,680 B (5.17 MB) per
    checkpoint, and 866 checkpoints are 4,696,040,880 B (4.37 GB).
- **Writer.** `--probe-model … --probe-records-out <folder>` writes one record per checkpoint × set, named by
  `model_id` and `training_step`. Beside it goes a JSON companion: model file SHA-256, set ID / fingerprint /
  count, build.
  - `--probe-positions-out` gains top 2-5 from the same `ProbeResult` (one scorer, two renderings of the same
    result; JSONL for people, the record for tools).
  - "Backfill" is running `--probe-model` over past checkpoints. There is no second command.
- **Ablation maps.** New maps write schema 2 with the margin block: 6,227 passes would take 15.2 GB instead of
  10.0 GB. Top moves per row are opt-in (`--ablation-record-top-moves`; 31.4 GB for a map-4-sized run). Without
  them, a puzzle outside the exemplars gets its top moves from the base plan's on-demand live pass (specified there,
  not built yet; built in phase 2). Existing maps (schema 1) have no margins and no moves.
- **Logit margin** (A6, A9, A10, B-items), computed from the raw policy logits while scoring, in Float64, never from
  the stored NLL. `ProbeBookmoveNLL` floors the accepted probability at 1e-8 (NLL ≤ 18.42), and the top 5 can omit
  the rival.
  - Over the legal moves, with A = the puzzle's accepted moves that are legal (multi-answer puzzles have several)
    and R = the other legal moves: margin = logsumexp(z_A) − max(z_R). The softmax normalizer cancels.
  - The rival is argmax over R; its index is recorded.
  - Margin is NaN when A or R is empty (a puzzle whose every legal move is accepted, or an accepted move that is
    illegal in the record's encoding). The count of NaN rows is shown with every margin statistic.
  - **Frozen margin**: logsumexp(z_A) − z_{r₀}, where r₀ is the rival recorded by the reference pass. A map's
    reference is its site's intact pass (which runs first today), so every arm of a comparison uses the same legal
    pair. A probe record's reference is itself (frozen = own margin). A comparison whose reference rival became
    illegal in an arm's position is reported "move removed" (A6 edits only).
  - One function computes both, `PolicyMargin.compute(logits:legal:accepted:frozenRival:)`, shared by
    `--probe-model`, the ablation scorer and the live passes.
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
  - Cross-site XᵀY (C × C) within this checkpoint, with the extra terms debiased CKA needs: Σx, Σy, Σ‖x‖²‖y‖²,
    Σx‖y‖², Σ‖x‖²y, rows = (position, square). For 26 sites that is 351 site pairs × 128² × 8 B ≈ 44 MB per fold.
    These serve A4's tuned lens and A8 within one checkpoint. They cannot give products between two checkpoints
    (see the paired pass).
  - value.fc1 has no square axis: its rows are positions, never (position, square). Its products with spatial sites
    use the spatial site's per-channel board mean, so both have one row per position.
  - Per-channel top-32 heaps of (position, square) by activation.
- **Second pass** (A3). Applies the fitted probes and bins scores into 1,024-bin histograms per label for AUROC and
  average precision.
- **Quiet-match pass** (A5, per site, on request): `--activation-stats … --quiet-matches <site>`.
  - For each channel c, it takes the distinct squares S_c of c's top-32 heap.
  - It streams the sample again, keeping every position's activation (Float32) for every (c, s ∈ S_c). The 3×3
    neighbourhood code (9 squares × 13 states, encoder frame, packed in a UInt64) is kept once per (position,
    square), independent of channel.
  - From these it computes the exact median per (c, s), and for each top board the nearest board below that median
    (exact neighbourhood match first, else the smallest Hamming distance, from another game; ties go to the lower
    activation).
  - Memory: at most 128 × 32 × 20,000 × 4 B = 327,680,000 B (312.5 MB) per site, plus 20,000 × 64 × 8 B =
    10,240,000 B (9.8 MB) of codes. Results go to `analysis/stats/<site>.quiet.json` (F0b) for a map, or beside the
    statistics output otherwise.
- **Paired pass** (A8 across checkpoints or runs): `--activation-pair-stats <model A> <model B> --sample … --sites
  <a-sites> : <b-sites>`.
  - Both models evaluate the same chunk of the sample, each with its own encoding and its own all-site readback
    (chunked as above; peak ≈ 2 × 374 MB).
  - It accumulates, per selected site pair (A site, B site) and fold: X_Aᵀ X_B and the debiasing terms above, with
    the same row definition (rows = (position, square), or positions for value.fc1 and board means).
  - Selection is explicit: adjacent checkpoints of a run, or the matching sites of two runs (`--sites` lists them),
    never all pairs.
  - Output: `pairstats/<modelA>-<modelB>.bin` plus a companion with both model SHA-256s, sample digest and fold
    hashes.
- **Raw dump** (optional, for ad hoc work). Residual-stream sites only (stem, 5 states, tower), stored in each
  site's own dtype (bf16 for R-mxrv; fp16 overflows above 65,504). That is 7 × 8,192 × 2 B = 114,688 B per
  position, so 2,000 positions = 229,376,000 B (219 MB). preact is a per-channel function of state, so it is left
  out.

### F4a Interventions per site (phase 4)

Each `AblationSiteID` declares what it supports, beside `meanRefusal`: `interventionRefusal(kind) -> String?`. A
request it cannot honour is refused and named, never approximated.

| Site kind | channel select | spatial `[1,C,8,8]` keep | affine | inject (F4b) |
|---|---|---|---|---|
| Select sites (stem, preact, mid, branch, skip_proj, state, tower, policy.pre, value.conv, feature_skip) | yes | yes | yes | yes |
| Engram gate α (`.engramGate`, a select on the `[B,1,8,8]` gate, one unit) | yes | yes | yes | no (refused: no consumer) |
| Hidden units (value.fc1, se.fc1) | yes | no (no squares) | yes | yes (`[B, units]`) |
| Input planes | zero only | `.perSquare` planes only (F1; never `.broadcast` or `.constant` planes) | no (a fractional plane is no position) | no |
| Weight-masked Engram sites (rows, contribution) | yes, through weights | no (a shared convolution weight cannot touch one square) | contribution: g only (b = 0), scaling the output-channel weights (exact for a bias-free convolution); rows: no | no |
| Whole-SE bypass | whole module only | no | no | no |

- **Affine (B3).** `out = g·x + b` on select sites, with g and b fed per unit (b per channel, or per channel and
  square). It covers both B3 dose equations: g·x + (1 − g)·fill (b = (1 − g)·fill), and x − h·μ (g = 1,
  b = −h·μ). At g = 1, b = 0 the network must equal intact. The site's intact check covers the new graph.
- **Multi-site networks.** These are built only for an explicit site set: A10's cross-site pairs and cumulative
  curves, and R8's ablated site plus its readback taps. Each multi-site network gets its own intact pass against
  production under the 1-in-1,000 rule. This is the same rule as the base plan's decision (g), because a select on
  fused bf16 work moved 41 of 4,435 POC-G puzzles with every unit kept. All arms of a comparison run on the same
  network.
- **Identity of a record.** A record's identity includes the instrumented site set of the network it ran on (sorted
  site names), in its file name and companion: `pairs/<siteA>+<siteB>/<arm>.<method>.bin`. A single-unit pass on a
  two-site network is never mistaken for, or reused as, the ordinary map's single pass.

### F4b Activation injection (phase 8)

- **Shape and scope.** A per-position fill placeholder (`[B, C, 8, 8]`, or `[B, units]`) is built only on the
  target site (`ablationSiteFilter`). No other site needs per-position feeds, so no dummy feeds are sized for
  sites that are not patched. Select sites only (table above).
- **Feeds.** A patch can be confined to a square mask with the spatial keep.
- **Every downstream input path.** A position's information reaches the heads by more than the block state: the
  stem's routed feature skip (`ChessNetwork`, `routedSkipSource`, the `.featureSkip` site) and every later Engram
  branch, whose rows are hashed from the board planes. A "full patch from Q into P at block k" therefore patches
  block k's state and also the `.featureSkip` site (a select site, so it takes an injection) with Q's activations.
  - Later Engram branches cannot be patched: their indices are hashed from the input planes inside the network's
    entry points, and callers never supply indices (project rule). A patch on a model with an Engram branch after
    block k is labelled "partial patch: Engram <branch names> read P", never "full".
  - The site registry gains `downstreamInputPaths(after:)`, which names these paths per architecture;
    `--ablation-list-units` prints them.
  - R-mxrv has neither path, so its full patch is the block state alone.
  - The positive controls (V-F4b, V-A9) run on fixtures without later Engram branches, plus a feature-skip fixture
    that fails when the skip is not patched.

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
- **ST4 Small groups.** A group under 30 puzzles (`minimumCellPuzzles`) shows counts only. A group whose complement
  is empty (a filter that keeps every puzzle) or under 30 has no specificity: "n/a (no complement)".
- **ST5 One implementation.** Every statistic is computed by `AblationSummary`'s functions, including the
  browser's filtered numbers, never re-implemented in a view.
  - Today `AblationSummary.summarize` builds every breakdown cell and every specialist test at once. Calling it per
    unit per filter would run unrelated statistics. Phase 2 splits out count-based functions, which `summarize`
    itself then calls (one implementation):
    - `cellStatistics(lost:gained:intactSolved:solved:count:)` → Δ rate and exact McNemar p (the existing
      `mcnemarExactP`);
    - `welch(lostCount:gainedCount:unchangedCount:…)`, the specialist contrast. A per-puzzle solve change is −1, 0
      or +1, so each group's mean and variance follow from three counts. It must equal the existing
      `welch(_:_:)` on the expanded arrays.
    - the existing `benjaminiYekutieli(_:)` on a family's p-values.
  - The filter path calls them on popcounts of F0's bitsets.
- **ST6 Rating range.** "Full range" on the slider means no rating filter, so unrated puzzles stay in. A narrower
  range excludes unrated puzzles and shows their count. A stored rating cell equals the filter for that band (both
  exclude unrated puzzles).
- **ST7 Which q.** A stored breakdown cell's q is from its unit's breakdown family (ST1, first bullet). A filter's q
  is from the filter family (all units of the run, one method). Tests compare counts and p between the two, never
  q.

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
  two-handled slider plus the seven bands as presets). Unrated puzzles follow ST6.
- **Latency.** The 100 ms target is for one filter recompute over a loaded index (all units of the run, one
  method, McNemar, BY and publishing to the UI). Loading `index/solved.bits` (67.4 MB for map 4) is timed and
  shown, with no target. The cold build (10.0 GB read) is a CLI step, never done by the browser.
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
  - Per site kind: what the tensor is, and what zero, mean, spatial and affine mean there.
  - Placement text comes from the built site's position: block, group, before or after which operation.
  - `ArchitectureDescription` describes sections, not sites, and supplies only the section a site belongs to.
  - Shown as a sidebar section and as tooltips on site names, unit names and heat-strip rows.
- **Input planes: one per-plane table in `InputEncoding`.** Each row holds meaning, short name and analyzer label.
  - `planeGroups` (which already carries meanings, including the repetition thresholds) is derived from it.
  - So are the names now held in three literal tables in `Views/Board/InputEncoding+ChannelNames.swift` (names, short
    names, analyzer labels). Those three tables are removed.

### R6 — spatial units

- **Unit kinds per site, all channels at once:** `<site>.rank<m>` (8, m = mover-relative rank 1-8), `<site>.file<f>` (8),
  `<site>.sq<a1..h8>` (64), and on request `<site>.ch<c>.rank<m>` / `.file<f>`. The grammar adds `site.rank*`, `site.file*`,
  `site.sq*`, and `units.jsonl` records each unit's pattern.
- **Sites.** The 24 spatial non-input sites of R-mxrv (Reference numbers) and the input planes. Input-plane units
  zero only the `.perSquare` planes at their squares (F1). Broadcast and constant planes are left whole.
- **Masks.** Spatial keep `[1,C,8,8]` with fill `[1,C,8,8]` (per-channel per-square mean). Both methods run. Mean is
  shown first, because a zero rank at a convolution site adds an artificial edge. Only sites that allow spatial
  units take them (F4a).
- **Frame.** Units are named by mover-relative rank m (1 = the mover's back rank), which is tensor row 8 − m through
  F1's extracted `BoardEncoder.encoderSquare`, never a separate formula. Files are the same for both sides (the
  encoder flips rows only). Squares are named in the mover's frame as for white (`sq_e1` = mover's back rank,
  file e). One pass mixes both sides to move, so `AblationSummary` gains a `side_to_move` breakdown key. The board
  view shows mover-relative ranks, and, split by side, absolute ranks.
- **Browser.** An 8×8 board heat map per site for rank / file / square units.

### R7 — statistics per unit

- **A stats pass for every selected site.** It runs whatever the method; the means pass skips zero-only sites today
  (`AblationMapCLI`, the means condition).
- **Reference sample on every run.** The runner loads the reference sample only when the methods include mean
  (`if options.methods.contains(.mean), let corpus = options.referenceCorpus`). It changes to load it whenever
  statistics are requested (`--ablation-stats`), including zero-only runs. A run that asks for statistics without
  `--ablation-reference-corpus` is refused with a usage error. For an existing map the stats pass is an F0b product
  (`analysis/stats/`), using the map's regenerated reference sample.
- **Reductions in the graph.** Σx, Σx², Σ|x|, count(x > 0), max and min per channel and square, through
  `ActivationStatistics`, the type F3 uses. Max, min and count need their own reductions; the existing `batchSum`
  gives only Σx.
- **Samples, labelled.** Computed on the run's reference sample (corpus positions, the one mean ablation uses), and
  optionally on the puzzle set.
- **Storage.** Stored as `stats/<site>.json` in a new run, or `analysis/stats/<site>.json` for an existing map
  (F0b). The unit's weight statistics (incoming / outgoing kernel norms, BN γ /
  β, β/|γ|) come from `NetworkWeightAnalyzer`. The CLI writes them into `stats/`, so the browser never loads the
  model.
- **Shown** in unit detail beside the ablation result, so a constant-offset channel (high |mean|, low std) is
  visible directly.

### R8 — propagation (how an ablation changes the rest of the network)

- **Sample.** A fixed sample of 1,024 puzzles (stratified by category, recorded in the run).
- **Graph.** One network per ablated site, with readback taps on every site downstream of it in the dataflow graph
  and no masks downstream (F4a multi-site rule; its intact check applies). "Downstream" means reachable from the
  site through the graph, not later in the site list. The policy and value heads are parallel: policy.pre is not
  downstream of value.conv or value.fc1, and the value sites are not downstream of policy.pre. The registry provides
  `downstreamSites(of:)` from the built graph's site order and head membership.
- **Output.** An F0b product (`analysis/propagation/`), so map 4 gets it without resuming the map.
- **Intact activations, uploaded once.**
  - Per chunk, the intact activations of all downstream sites are uploaded once as resident `MTLBuffer`-backed tensor
    data and reused for every unit's pass. Unified memory means no per-pass copy. 1,024 × 191,680 × 2 B =
    392,560,640 B (374 MB).
  - The graph subtracts them from the ablated activations and reduces per channel: Σ|Δ| and ΣΔ². Only those come
    back.
  - Batch sums cannot give |Δ|: `batchSum` taps the pre-mask tensor, and Σa − Σa₀ loses the per-position pairing.
- **Stored per pass.** For each downstream channel, the mean |Δ| relative to that channel's reference standard deviation,
  plus each site's relative L2 change.
  - A channel is "constant" when σ ≤ max(1e-6 × its site's median σ, 1e-12) (the absolute floor covers a site whose
    median σ is 0). It is reported with absolute |Δ|, never a ratio.
  - The worst case is 3,096 downstream channels × 2 × 4 B = 24,768 B per pass; map 4's 6,227 passes are
    154,230,336 B (147 MB).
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

- **Coverage.** F2 records of every R-mxrv checkpoint on the large set: the 866 files of `large_probe.jsonl`
  (≥ 30 min of GPU, 4.37 GB). It is not aliased: the old 20,000-step spacing sampled the same phase of the
  10,000-step cycle every time.
- **The checkpoint list is frozen first.** `experiments/20261201-mxrv-5x3x3-elite/insight/checkpoints.json` lists
  each file with its path, model file SHA-256, `model_id` and trainer step.
  - Model ID and step come from `--describe-model` (the lineage record and `ModelFileStepReading`), never from the
    file name.
  - Sorted by trainer step across all seven model IDs (one per segment writer). The five off-grid segment ends
    (765, 106,140, 382,386, 440,982, 502,757) stay in, and a step held by two files is refused, naming both.
  - Every later A1 / A2 / B2 / B5 output names this list's SHA-256, and records missing from it are refused.
- **Phase-fold.** Folded on the schedule through `LRMomentumCycleReadout`, the trainer's own readout, at each
  checkpoint's trainer step.
- **Raster.** Puzzle × checkpoint, joined by puzzle ID, shaded by right-move rank, sortable by first solve, last
  solve and number of flips. Columns are placed by trainer step, so unequal intervals show as unequal widths.
- **Flip rates** are flips per 10,000 trainer steps: flips between consecutive checkpoints divided by the step
  interval between them. Raw counts are shown beside them.
- **Classes,** defined over observed checkpoints in step order, with gaps shown as gaps:
  - durable: solved at every checkpoint after its first solve;
  - flapping: ≥ 2 flips;
  - late: first solve after half the trainer steps (step > half the last checkpoint's step);
  - forgotten: solved somewhere, missed at every checkpoint in the last 10% of trainer steps;
  - never.
- **Failure atlas.**
  - Never-solved and forgotten puzzles are clustered by F1 features and by the move played instead (same piece wrong
    square, wrong piece same target, capture instead of quiet, check instead, missed underpromotion).
  - Method: k-medoids on Gower distance; k by silhouette.
  - Difficulty is controlled: each cluster is shown against rating-matched solved puzzles (same category, ±100
    rating), so clusters do not just rediscover difficulty.
  - **Stability.** The clustered puzzles are split into two disjoint halves by puzzle-ID hash. k-medoids is fitted
    on each half separately, at the chosen k. Then every clustered puzzle (the common evaluation set) is assigned to
    its nearest medoid of fit 1 and of fit 2. ARI is computed between those two assignments of the same puzzles.
    "Stable" needs ARI ≥ 0.5. Repeated over 20 seeded splits, with the median and range reported.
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
  - **Where the tail starts.** The `.tower` site is recorded after the tower-end BN and its activation
    (`ChessNetwork`, "Tower-end normalization": `tower_final_bn`, `tower_final_act`, then the `.tower` mask and the
    `tower_output` tap). The lens's input is therefore the last block's state, the tensor the tower-end BN reads. The
    tail, applied exactly once, is: tower-end BN and activation (when `hasTowerEndBN`), the feature-skip fusion
    (concat or compress) when the policy head reads it, then the policy head.
  - One network adds, per block i, a readout from a lens state L_i through that shared tail, built by the same
    builder calls as production (no second description). It is scored like an ablation pass.
  - The raw lens sets L_i = block i's state. It exists only where block i's width equals the last block's width.
  - The tuned lens sets L_i = W_i · state_i + b_i, a per-block 1×1 map (C_i → C_last) + bias. Ridge fits it on F3's
    train fold to predict the **last block's state** (`block<n−1>.state`) from block i's state, using F3's
    cross-site covariance (with λ on the validation fold). It is never fitted to `.tower`, which already includes
    the tail. Width staircases use the tuned lens only.
  - Output: per puzzle, the accepted move's rank by depth; per theme, the first depth whose median rank is 1.
- **A8 representation similarity.**
  - Debiased linear CKA: rows (position, square), columns channels. value.fc1 is compared on its own, with rows =
    positions. A per-position variant (columns C · 64) runs only on the raw dump.
  - **Sources.** Between sites of one checkpoint, F3's accumulators. Between two checkpoints, runs or
    architectures, only F3's paired pass: a single checkpoint's statistics hold no product across models, and
    identical folds do not recover one.
  - Across checkpoints of one run, the diagonal (channel c vs c) correlation is checked first, since the residual
    stream keeps coordinates.
  - **Channel matching** across runs and architectures. Hungarian matching on the correlation matrix from the
    paired pass's **train** fold, after removing low-variance channels (σ below 1e-3 × the site's median σ). The
    matched pairs' correlations are then reported on the **test** fold, so a match is not judged on the data that
    chose it. A match is accepted only at test r ≥ 0.5; other channels are "unmatched". The match margin (best minus
    second-best train r) is reported.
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
  - **Encoded-plane occlusion.** Zero one square's `.perSquare` planes (F1); broadcast and constant planes are left
    whole. Reported separately and labelled.
  - **Gradient × input** through F5 on the same frozen margin, summed per square over the `.perSquare` planes only.
    On those (binary piece and en-passant planes) it is zero on an empty square, so it cannot credit a missing
    blocker; the view says so. The broadcast planes' share (castling, halfmove clock, repetition, edge marker) is
    shown as one separate "whole-board planes" number, never spread over squares.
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

- **Its own run folder.** `--ablation-pairs <pairs file> --ablation-out <folder>`, a new run with schema-2 records
  (margin block). Map 4's records are never reused: they lack margins, and their singles ran on single-site
  networks.
- **Multi-unit passes.**
  - Named `a+b` (canonical order). They get records, summaries, the manifest union and resume exactly like single
    passes. Records are keyed by the instrumented site set (F4a "Identity of a record").
  - Every arm of a pair runs on one network instrumented for exactly the pair's sites: intact, A, B and A+B. A
    within-site pair uses the site's own network. A cross-site pair uses a two-site network with its own intact
    check.
  - Single-unit arms are shared between pairs only on the same instrumented network (same site set, same build).
  - Margins use the network's intact pass as the frozen reference (F2), so every arm compares the same legal pair.
- **Interaction.** Per puzzle, on Δ NLL and Δ frozen margin, which are unbounded: I = Δ_AB − Δ_A − Δ_B.
  - Units on disjoint paths can still interact on NLL through the softmax's shared denominator, so I ≠ 0 is not
    by itself evidence of a shared circuit. The frozen margin shares that limit (a logsumexp over accepted moves).
    Both are reported, and the fixture in V-A10 pins the expected softmax interaction analytically.
  - On solve bits, interactions are fake by construction: a puzzle is lost only once.
  - Solve bits are compared only with independence per category: 1 − (1 − p_A)(1 − p_B).
- **Pairs, nulls and held-out puzzles.**
  - Puzzles are split in two by puzzle-ID hash. Pairs are chosen (R2 correlated, anticorrelated, unrelated; top
    units by cost) from similarities computed on the **selection half** only. Interactions are reported on the
    **evaluation half**.
  - Nulls are matched to each chosen pair by site pair and method: for each distinct (site A, site B, method) among
    the chosen pairs, random unit pairs from the same two sites, as many as chosen pairs there (≈ 200 in all). They
    run on the same instrumented network.
- **Cumulative top-k** (k ≤ 8 units, ranked by single cost on the selection half). The network is instrumented
  for the union of the curve's sites (it may have more than two) and gets its own intact check. Random-k baselines
  draw k units from the same sites in the same proportions and run on the same network.

### B1-B6 — owner-added analyses

- **B1 Stockfish centipawn loss.** For each puzzle and checkpoint, the played move is F2's top-1. Stockfish
  (`/Users/andrew/bin/stockfish`) evaluates the position after the right move and after the played move at a fixed
  depth (14 first).
  - **Perspective.** Each child is evaluated with the opponent to move. Its score is negated into the puzzle
    mover's view. Loss = max(0, score(right child) − score(played child)), with the right move being the best-scored
    accepted move.
  - **Mates and terminals.** A child that is checkmate scores +100,000 for the mover (stalemate: 0). Stockfish's
    `mate n` becomes ±(100,000 − 100·|n|). Losses are capped at 2,000 cp for averages, and the uncapped count of
    "mate missed" rows is shown separately.
  - **Ordinary play** (held-out corpus `20261108-100629-lahw9i`, one position per game): the reference is the move
    played in the game; loss is measured for the network's top-1 against it, and against Stockfish's best move.
  - **Cache key:** FEN, move, depth, Stockfish binary SHA-256, its `id name` line, and the options (Threads = 1,
    Hash = 64 MB, MultiPV = 1). A changed binary or option never reuses a row.
  - **CPU only, paced:** at most 4 Stockfish processes at once (the trainers use the CPU too).
  - Centipawn loss by phase, theme, rating, and over checkpoints.
  - ~180,000 evaluations for the large set ≈ 20 min on the CPU per new checkpoint, cached, so each checkpoint only
    evaluates moves not seen before.
- **B2 Checkpoint averaging.** Average the weights of k consecutive checkpoints of the frozen list (around an LR
  trough, and across a whole cycle), then probe on the wide and large sets.
  - BN running statistics are recomputed on the averaged weights by a calibration pass over 16,384 held-out corpus
    positions (training-mode batch statistics, accumulated in fp64 as the true mean and variance over the sample,
    not an EMA), since averaged weights don't match averaged statistics. The calibration changes running statistics
    only.
  - Seconds of GPU per average.
- **B3 Dose-response.** Through F4a's affine kind, with μ = the unit's reference mean (per channel, or per channel
  and square), two distinct equations:
  - **Toward the mean:** out = g·x + (1 − g)·μ, g ∈ {0, 0.25, 0.5, 0.75, 1, 1.25}. At g = 0 it is mean ablation;
    at g = 1 it is intact.
  - **Remove the offset, keep the signal:** out = x − h·μ, h ∈ {0.25, 0.5, 0.75, 1, 1.25}. At h = 1 the unit's
    constant part is gone and its variation (x − μ) is kept whole.
  - 11 settings per unit (g = 1 doubles as h = 0), on 3 checkpoints. Ordinary held-out corpus positions are scored
    by `EvalCorpusCLI`'s policy and value losses through the same affine network.
  - Starts with block1.branch ch011, block0.mid ch113 and block1.state ch034 / ch118 (the units whose removal
    helped).
- **B4 Engram by geometry.** Per puzzle, R-mxrv vs Engram-on vs Engram-off at matched steps. Enrichment of genuine
  new solves by F1 geometry (open files, ray length to the first blocker, rook-king alignment, pawn direction). CPU
  over existing paired records, re-probing only where records are missing.
- **B5 Dynamics on the LR cycle.** Phase-fold `[DYNAMICS]`, `[LAYER-HEALTH]` and step-line metrics on the
  schedule's cycle (`LRMomentumCycleReadout`), and overlay A1's solved → missed / missed → solved counts from the
  dense records. CPU over existing logs.
- **B6 Negative-advantage audit.** On replay batches, from an **offline snapshot**: a saved trainer-state file
  (R-mxrv's enumerated checkpoints carry trainer state) loaded into a fresh trainer inside the analysis command.
  Never the live trainer. Batches are drawn from the elite corpus with the run's sampler settings and a seeded
  analysis stream (`probe.negadv_audit.<step>`).
  - **What it computes per sample**, in one forward pass of the snapshot in training-loss form: the advantage A,
    the played move, and the policy logits z. No backward pass and no optimizer step.
  - **Which moves are pushed down:** samples with A < 0 (the unlikelihood branch's weight max(0, −A) > 0), by F1
    move type and phase.
  - **Gradient share at the logits** (labelled so; not a parameter-gradient share). Both branches' logit gradients
    are analytic:
    - positive branch: max(0, A) · (p − onehot(played));
    - unlikelihood branch: max(0, −A) · ∂(−log Σ_{legal j≠played} p_j)/∂z.
    - Share = Σ‖g_neg‖₂ / (Σ‖g_pos‖₂ + Σ‖g_neg‖₂) over the batch, with A as the trainer computes it
      (RMS-normalized, the same function).
  - **"A later checkpoint plays it and it is sound":** for a pushed-down (position, move), "plays" = a later
    checkpoint of the frozen list ranks it top-1 on that position. "Sound" = B1's Stockfish loss for that move
    ≤ 50 cp. One forward pass cannot show a later model winning with it, so outcome is never inferred.
  - Probe isolation: the snapshot trainer is the command's own; V-B6 checks that nothing shared changed.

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

Each phase runs in this order:

1. Build the code.
2. Run its tests (and every `Ablation*` class).
3. Recheck the diff.
4. Get independent reviews (Codex, a fresh agent, agy) and fix what they find.
5. Commit and push.
6. Freeze the build (see "Running unattended").
7. Run the data commands from the frozen build: pilot ladder first, then R-mxrv 782,000, then wider.
8. Write up and commit the results.

A phase is done only when its acceptance list holds. Anything left undone goes into the phase's notes with the
reason.

**Paths.** Source paths are relative to `DrewsChessMachine/DrewsChessMachine/` unless they start with `scripts/`,
`experiments/` or `documentation/`. Tests live in `DrewsChessMachine/DrewsChessMachineTests/`. Every new CLI flag is
registered in `App/DrewsChessMachineApp.swift`'s dispatch and in `App/CommandLineHelp.swift`.

**Data locations.**
- Large outputs (records, statistics, pair stats) go under `~/Library/Application Support/DrewsChessMachine/Insight/<product>/`,
  never in git.
- Run-folder products go in the run folder (F0, F0b).
- Small summaries, run logs, launch scripts and each phase's README section go in
  `experiments/20261214-network-insight/` (one README; a section per phase, written per the project's
  experiment write-up rules).

### Phase 1 — Basics and run-folder index (F0, F0b, R3, R5, R10)

- **Files.**
  - `App/AblationMapCLI.swift`: write `puzzles.json` and `set.path` for new runs. Add `--ablation-index`.
  - `App/AblationRunFolder.swift`: index reader and writer, `analysisProduct(named:)`, the F0b manifest and replay
    check, and `SiteMeans` regeneration from a reference recipe.
  - `Network/AblationSites.swift`: glossary per site kind, `downstreamSites(of:)`, `downstreamInputPaths(after:)`.
  - `Network/NetworkArchitecture.swift` (`InputEncoding`): the per-plane table (meaning, short name, analyzer label,
    `.perSquare` / `.broadcast` / `.constant`). `planeGroups` is derived from it.
  - `Views/Board/InputEncoding+ChannelNames.swift`: its three literal tables are removed, and callers read the
    table.
  - `App/AblationBrowser/`: glossary sidebar and tooltips; one overlay-state model (new file
    `AblationOverlayState.swift`).
  - `scripts/dcm_ablation_report.py`: `#tip` closes on Escape, an outside click, a close button and another cell.
- **Commands.**
  - `--ablation-index <run> [--ablation-set … | --probe-set-file …]`.
  - Data: index maps 1-4. Map 4 is a 10.0 GB cold read, with CPU and disk only, no GPU. Record the time.
  - The F0b replay check is exercised on map 4's `stem` site: one intact pass and three unit passes, 4 GPU passes,
    after the pilot ladder for the plain ablation network at the frozen build.
- **Tests.**
  - New `AblationRunIndexTests`: row order, swapped-puzzle refusal, checksum invalidation, lock refusal while a map
    holds `.lock`, atomic publication (a staged file never visible under the final name).
  - New `AblationAnalysisProductTests`: build mismatch accepted for products but refused for map resume, replay
    check refusal on an altered stored row, regenerated means vs a legacy bare array.
  - New `AblationSiteGlossaryTests`, `InputEncodingPlaneTableTests` (V-R5/R10).
  - New `AblationOverlayStateTests` (V-R3).
  - Existing: `AblationSitesTests`, `AblationRunFolderTests`, `BoardEncoderTests`.
- **Validation:** V-F0, V-F0b, V-R3, V-R5/R10.
- **Acceptance.**
  - Maps 1-4 have `puzzles.json` and `index/solved.bits`. Map 4's is 70,646,394 B of rows.
  - Map 4's `stem` replay check is recorded in `analysis/replay/manifest.json`.
  - The browser shows the glossary.
  - No trainer step-rate change beyond what the pilot recorded.

### Phase 2 — Puzzle types (R1, R4, R11, R12, S1, S2, live pass)

- **Files.**
  - `App/AblationSummary.swift`: count-based `cellStatistics`, the count form of `welch`, tag and rating-band
    specialist families (ST1, ST2). `summarize` calls the new functions.
  - `App/AblationMapCLI.swift`: `--ablation-summaries-only` writes the new specialists.
  - `App/AblationBrowser/`: new views `AblationThemeProfileView`, `AblationThemeGridView`, `AblationPuzzleFilterView`
    (+ an `@Observable` `AblationPuzzleFilterModel`, recompute off the main actor), `AblationFilterTableView`,
    `AblationCompareView`, and `AblationExport` (CSV + PNG through `ImageRenderer`). One View struct per file.
  - Live pass: `App/AblationBrowser/AblationLivePass.swift`. It loads the run's model only when its SHA-256 equals
    the manifest's, and scores one puzzle with `ProbeModelCLI`'s scorer.
- **Commands.** `--ablation-summaries-only` on maps 1-4 (CPU). Then re-derive the 2026-12-13 theme table under
  ST2 and write the differences into the phase's README section.
- **Tests.**
  - New `AblationSummaryCountTests`: the count form equals the array form; filter recompute equals a stored cell's
    counts and p; empty-complement n/a; full range = no filter.
  - New `AblationPuzzleFilterTests` (V-R11/R12, including the 100 ms warm recompute timed on map 4's index,
    recorded, as a measured result rather than a pass/fail).
  - New `AblationCompareExportTests` (V-S1/S2).
  - Existing: `AblationSummaryTests`, `ProbeModelCLIOutputTests`.
- **Validation:** V-R1/R4, V-R11/R12, V-S1/S2.
- **Acceptance.**
  - Every map has tag and rating specialists.
  - The filter recomputes over map 4 with times recorded (cold build, warm load, recompute).
  - The live pass refuses a model whose hash differs.
  - Screenshots of each new view, written to `experiments/20261214-network-insight/screens/`. Use
    `screencapture -l <window id>` on the app's browser window only, opened with `open -n` from the frozen build.
    Never steal focus from another app.

### Phase 3 — Checkpoint history (F1, F2, A1, A2, B1, B2, B4, B5)

- **Files.**
  - New `Chess/BoardConceptLabels.swift` (F1).
  - `Chess/MoveGenerator.swift`: `pinnedSquares` made internal.
  - `Encoding/BoardEncoder.swift`: extract `encoderSquare(row:col:perspective:)` and its inverse, used by
    `writeBasicBlock` (pieces and en passant).
  - `App/AblationMapCLI.swift` (`AblationPassRecord` schema 2, margin block, `--ablation-record-top-moves`).
  - New `Network/PolicyMargin.swift`.
  - `App/ProbeModelCLI.swift`: `--probe-records-out`, top 2-5 in `--probe-positions-out`.
  - `App/SessionController+TacticalProbe.swift`: `buildProbeResult` keeps the raw legal logits needed by
    `PolicyMargin`.
  - New `App/CheckpointHistoryCLI.swift`: `--checkpoint-history`, covering A1 classes and the raster data, A2
    clustering and atlas, and B5.
  - New `App/StockfishLossCLI.swift`: `--stockfish-loss` (B1), reusing the external-engine process code of
    `Training/TrainVsUciDriver.swift`.
  - New `App/CheckpointAverageCLI.swift`: `--average-checkpoints` with BN calibration (B2), writing a normal model
    file through `CheckpointManager`'s writer with test-set results.
  - Browser: `AblationCheckpointsView` (raster and class filters).
  - `experiments/probe_loop.sh`: switch to the new frozen build between runs only.
- **Commands.**
  - `--probe-model <file> --probe-set-file <large> --probe-records-out <dir>`. First time one complete checkpoint
    (load → record published). Then run the ladder: the probe's single executable at 8,192 is already production,
    so run one checkpoint while watching. Then the 866, in trainer-step order from the frozen
    `checkpoints.json`.
  - `--checkpoint-history`.
  - `--stockfish-loss` on the large set for 3 checkpoints first (CPU, ≤ 4 engines).
  - `--average-checkpoints` for one trough (k = 3, 5) and one full cycle (k = 10), each probed on the wide and
    large sets.
  - B4 runs from E-0031's paired records (`experiments/20261209-engram-series-analysis/`), re-probing only
    checkpoints without a record.
- **Tests.**
  - New: `BoardConceptLabelsTests` (V-F1; the Stockfish `perft 1` / `d` comparison over 10,000 held-out positions
    runs in a test that skips with a reason when `/Users/andrew/bin/stockfish` is absent), `PolicyMarginTests`,
    `AblationPassRecordSchema2Tests` (V-F2), `CheckpointHistoryTests` (V-A1/A2, V-B5), `StockfishLossTests`
    (V-B1), `CheckpointAverageTests` (V-B2), `EngramGeometryEnrichmentTests` (V-B4).
  - Existing: `BoardEncoderTests` (must pass unchanged after the extraction), `ProbePositionRecordTests`,
    `ProbeModelCLIOutputTests`, `ProbeModelCLINonFiniteTests`, `LRMomentumCycleReadoutPinTests`.
- **Validation:** V-F1, V-F2, V-A1/A2, V-B1, V-B2, V-B4, V-B5.
- **Acceptance.**
  - 866 schema-2 records, each with a companion, named by `model_id` and trainer step.
  - Totals equal the existing `large_probe.jsonl` line for that file (pElo, n, top-1 count).
  - Classes, atlas (with ARI), B1 losses on ≥ 3 checkpoints, B2 averages probed, B4 and B5 written.

### Phase 4 — Similarity and interventions (F4a, R2, A10, B3)

- **Files.**
  - `Network/AblationSites.swift`: `interventionRefusal(_:)` per site, including `.engramGate`.
  - `Network/ChessNetwork.swift`: spatial keep, the affine kind, multi-site networks through
    `AblationSiteRecorder`, each with its own intact pass.
  - `App/AblationMapCLI.swift`: `--ablation-pairs`, `--ablation-affine`, records keyed by site set.
  - New `App/AblationSimilarity.swift` (R2, Accelerate, blocks of 256 units; `similarity/<method>.bin`).
  - Browser: `AblationNeighboursView`, `AblationChannelClusterView`.
  - `EvalCorpusCLI` gains `--eval-affine <unit> <g> <b>` through the same affine network (B3 ordinary positions).
- **Commands.**
  - Pilot ladder for the two-site and affine networks.
  - R2 on map 4 (CPU).
  - `--ablation-pairs` with the chosen and null pairs.
  - B3 on checkpoints 762,000, 772,000 and 782,000 (three LR-cycle-aligned checkpoints).
- **Tests.**
  - New: `AblationInterventionTests` (V-F4a; every refusal named), `AblationSimilarityTests` (V-R2),
    `AblationPairTests` (V-A10, including the analytic softmax fixture), `AblationAffineTests` (V-B3).
  - Existing: `AblationSitesTests`, `AblationRunTests`, `CorpusEvaluationMetricsTests`.
- **Validation:** V-F4a, V-R2, V-A10, V-B3.
- **Acceptance.**
  - `similarity/zero.bin` and `similarity/mean.bin` for map 4.
  - The pair run is complete with nulls and held-out-half interactions.
  - B3 curves for 4 units × 3 checkpoints, with corpus losses.

### Phase 5 — Statistics and feature cards (F3, R7, A5)

- **Files.**
  - New `App/ActivationStatsCLI.swift`: `--activation-stats`, `--quiet-matches`, `--activation-pair-stats`, and the
    sample builder `--activation-sample <corpus> --count 20000 --seed <n> --out <file>`.
  - New `Network/ActivationStatistics.swift` (the one moments type).
  - `Network/AblationSites.swift` / `ChessNetwork.swift`: readback-only `AblationSiteRecorder` mode.
  - `App/AblationMapCLI.swift`: `--ablation-stats` (R7; reference sample loaded for zero-only runs), and the F0b
    stats product for existing maps.
  - Browser: unit detail shows statistics; new `AblationFeatureCardView`.
- **Commands.**
  - Build the sample from `20261108-100629-lahw9i`.
  - Pilot ladder for the readback network (512 is the planned chunk; climb only to the largest rung within 512 MB
    of readback).
  - `--activation-stats` on R-mxrv 782,000.
  - `--ablation-stats` as an F0b product on map 4.
  - `--quiet-matches` for block0.state and block2.state.
- **Tests.**
  - New: `ActivationStatisticsTests` (V-F3, V-R7), `ActivationSampleFoldTests`, `QuietMatchTests` (V-A5).
  - Existing: `AblationSitesTests`.
- **Validation:** V-F3, V-R7, V-A5.
- **Acceptance.**
  - The statistics file for 782,000; map 4's `analysis/stats/` (all 26 sites, the input planes included).
  - Two sites' quiet matches.
  - The readback network's intact agreement is recorded.

### Phase 6 — Spatial units (R6)

- **Files.**
  - `App/AblationMapCLI.swift`: unit kinds `rank<m>`, `file<f>`, `sq<…>` and `ch<c>.rank<m>`, with the grammar.
  - `App/AblationSummary.swift`: the `side_to_move` breakdown.
  - Browser: `AblationBoardHeatView` (8×8 per site).
- **Commands.**
  - Pilot ladder for the spatial keep.
  - A wide-set run of block2.state first (160 passes), then the large-set run of all 3,920 passes (≈ 3.8 h).
  - Channel × rank / file is not run unattended (on request only).
- **Tests.** New `AblationSpatialUnitTests` (V-R6, including the Black-to-move named-square test through
  `BoardEncoder.encoderSquare`). Existing: `AblationUnitSelectionTests`, `BoardEncoderTests`.
- **Validation:** V-R6.
- **Acceptance.** The spatial map run is complete and summarized, and the browser board view is shown in a
  screenshot.

### Phase 7 — Concept probes (A3, A4, A8, B6)

- **Files.**
  - New `App/ConceptProbeCLI.swift` (A3 ridge fits, controls, second pass).
  - New `App/LogitLensCLI.swift` (A4: raw and tuned lens network from the shared tail builders).
  - New `App/RepresentationSimilarityCLI.swift` (A8: CKA and Hungarian matching from F3 and pair stats).
  - New `App/NegativeAdvantageAuditCLI.swift` (B6: offline snapshot trainer, analytic logit gradients).
- **Commands.**
  - A3 on 782,000 and on a randomly initialized twin.
  - A4 on 782,000 and 6 earlier checkpoints.
  - `--activation-pair-stats` for 5 adjacent checkpoint pairs (772k/782k, …), then A8.
  - B6 on the 782,000 trainer-state file.
- **Tests.**
  - New: `ConceptProbeTests` (V-A3), `LogitLensTests` (V-A4), `RepresentationSimilarityTests` (V-A8),
    `NegativeAdvantageAuditTests` (V-B6).
  - Existing: `DropoutRNGStateTests`.
- **Validation:** V-A3, V-A4, V-A8, V-B6.
- **Acceptance.** Probe tables with controls (nulls included), lens ranks by depth, CKA and matches with test-fold r,
  and the B6 report.

### Phase 8 — Propagation and patching (F4b, R8, A9)

- **Files.**
  - `Network/ChessNetwork.swift` / `AblationSites.swift`: injection placeholders on the target site only, and
    downstream readback with resident intact activations.
  - New `App/PropagationCLI.swift`: R8 as an F0b product.
  - New `App/PatchingCLI.swift`: A9 pair mining and patching.
  - Browser: `AblationPropagationView`.
- **Commands.**
  - Pilot ladder for the injection and propagation networks.
  - R8 on map 4 (F0b, after its replay check).
  - A9 on mined pairs from the large set.
- **Tests.** New `ActivationInjectionTests` (V-F4b, with the feature-skip fixture), `PropagationTests` (V-R8),
  `PatchingTests` (V-A9).
- **Validation:** V-F4b, V-R8, V-A9.
- **Acceptance.** Map 4's `analysis/propagation/` is complete, and the A9 restore maps are written for the mined
  pairs.

### Phase 9 — Saliency and heads (F5, A6, A7)

- **Files.**
  - New `Network/InputGradientNetwork.swift` (F5, built as `GraphAudit` builds `gradients(of:with:)`).
  - New `App/SaliencyCLI.swift` (A6).
  - `App/EvalCorpusCLI.swift`: the reliability extension.
  - New `App/HeadAgreementCLI.swift` (A7 children pass).
- **Commands.** Pilot ladder for the gradient network, then A6 on 1,000 missed large-set puzzles, the A7 children
  pass on misses, and the reliability run on the held-out corpus.
- **Tests.** New `InputGradientTests` (V-F5), `SaliencyTests` (V-A6), `HeadAgreementTests` (V-A7). Existing:
  `CorpusEvaluationMetricsTests`.
- **Validation:** V-F5, V-A6, V-A7.
- **Acceptance.** Saliency per theme, the head-agreement tables split into terminal and non-terminal children, and
  the reliability bins.

### Phase 10 — Cards (A11)

- **Files.** Browser: `AblationUnitCardView`, `AblationPuzzleCardView`, `PositionMicroscopeView`, and the multi-run
  loader in `AblationRun.swift`.
- **Tests.** New `AblationCardTests` (V-A11).
- **Acceptance.** Every card field shows a value or its "not available: <reason>" state. Screenshots are taken.

### Phase 11 — 3D (R9)

- **Files.** New `App/AblationBrowser/Network3D/`: `Network3DSceneModel.swift` (pure: instances, picking),
  `Network3DRenderer.swift` (Metal), `Network3DView.swift` (`MTKView` host).
- **Tests.** New `Network3DSceneModelTests` (V-R9).
- **Acceptance.** 191,680 instances for R-mxrv, picking works on the three site kinds, and a screenshot is taken.

## Validation

Each step names the item it checks. Each one fails for the bug it names.

- **V-F0:**
  - `puzzles.json` row order equals the set file's. A set file with two puzzles swapped is refused by fingerprint.
  - Each bitset row equals its record's solved bytes.
  - A record altered after indexing is detected by its checksum, and its row is rebuilt.
  - With `.lock` held by another process, `--ablation-index` refuses. A crash simulated between staging and
    publication leaves no file under its final name.
- **V-F0b:**
  - A product written by a build other than the map's is accepted, and a map `--resume` from that build is still
    refused.
  - The replay check refuses when one stored row of the checked unit is altered so that 2 in 1,000 puzzles change
    solved.
  - Means regenerated from map 4's recipe equal the legacy bare arrays within the flag threshold. A recipe with a
    different seed fails that threshold.
- **V-pilot (every data phase):** the phase's notes hold, for every rung of every new graph, the chunk size, the
  command's peak footprint and GPU time per chunk, both trainers' steps/s before, during and after, and "no
  `[GPU-SLOW]` / fault lines". A ladder missing a rung up to its chosen chunk size fails the phase's acceptance.
- **V-R1/R4:**
  - For map-4 units, the profile's cells equal `breakdowns.jsonl`.
  - Category contrasts equal the stored specialists.
  - The tag-vs-complement contrast and its BY q equal a hand-worked fixture.
  - A test where "filtered − overall" and the complement contrast rank two tags differently shows the ST2 ranking.
- **V-R11/R12:**
  - With one stored theme and no rating filter (ST6), every unit's counts, Δ rate and McNemar p equal its breakdown
    cell. q is excluded: it is a different family (ST7).
  - A rating preset equals the rating cell. A fixture with unrated puzzles shows "full range" keeping them and a
    narrower range dropping them, with their count.
  - A two-theme "any" filter equals a recount read from the raw records, not the bitsets.
  - The count form of `welch` equals the array form on random fixtures within 1e-12. A filter keeping every puzzle
    gives specificity "n/a (no complement)", not NaN.
  - BY q equals a hand-worked family.
  - Cold index build, warm load and filter recompute (including McNemar, BY and UI publish) are timed separately.
    Only the warm recompute is held to 100 ms.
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
  - `basic25` plane 24 is `.constant` (edge marker) and `basic30` plane 24 is a repetition-pattern plane; a
    consumer keyed on index 24 fails this test.
- **V-R6:**
  - The intact check passes with the spatial keep.
  - Named squares map to the encoder's actual array offsets. For White and Black to move, a piece placed on e1, e8,
    a1 and h8 is found in `BoardEncoder`'s output at the offset `encoderSquare` gives: the mover's back rank is row
    7. A separately written formula would not be tested, so the test reads the encoder's tensor.
  - On a Black-to-move position, unit `rank1` (the mover's back rank) equals zeroing tensor row 7 by hand in a
    production network (an absolute-rank implementation fails).
  - All 8 ranks together equal the whole-channel unit.
  - Hidden-unit and weight-masked sites refuse spatial units.
- **V-R7:** Statistics equal a CPU computation over the same sample on a small network, including a zero-only site
  (input planes) that the means pass skips today. A zero-only run with `--ablation-stats` and no reference corpus is
  refused, and with one it loads the sample.
- **V-R8:**
  - On a fixture, per-channel mean |Δ| equals a CPU computation from two production readbacks: intact, and the unit
    removed by hand-edited weights.
  - A fixture unit with mixed-sign effects (Σ|Δ| ≠ |ΣΔ|) fails a sums-based implementation.
  - "Constant" in three cases: σ = 0 in a site whose median σ > 0; σ = 0 in a site whose median σ = 0 (the
    absolute floor); and σ just above the threshold, which is not constant. None gives Inf or NaN.
  - `downstreamSites(of:)` on the value-head and policy-head sites of a fixture: policy.pre is absent for
    value.conv and value.fc1, and the value sites are absent for policy.pre. A forced readback of a parallel site in
    a test build shows exactly 0 change.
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
  - Schema-1 records still read, with margin and moves "not recorded".
  - Margin equals a Float64 CPU computation from the raw logits in four cases:
    - one accepted move;
    - a multi-answer puzzle (logsumexp over two accepted moves);
    - an accepted move with probability below 1e-8, where the floored-NLL formula gives a wrong margin;
    - a rival outside the top 5.
  - A position with only accepted legal moves gives NaN. A position with three legal moves gives a top-moves count
    of 3.
  - The frozen margin of an ablated arm uses the intact pass's rival even when the arm's own rival differs.
- **V-F3:**
  - Moments and ridge statistics equal a CPU computation from a raw readback on a small fixture.
  - The readback network equals production under the intact rule.
  - Folds are identical across two checkpoints' runs, and no `PositionKey` appears in two folds.
  - The paired pass's X_Aᵀ X_B equals a CPU product of two raw readbacks of the same chunk. Swapping one model's
    chunk order fails it.
  - value.fc1's rows are positions. A test that feeds it (position, square) rows fails.
- **V-F4a:**
  - g = 1, b = 0 equals intact.
  - g = 0 with b = fill equals the zero-ablation record (fill 0) and the mean-ablation record (fill μ).
  - Every refusal in the table is named, including `.engramGate` inject and broadcast input planes under spatial
    units.
  - A pair's four arms run on one network whose intact check was run. A single-unit record from a two-site network
    is never found by the ordinary map's reader.
- **V-F4b:**
  - Positive control on a fixture without later Engram branches: a full patch from Q into P at block k reproduces
    Q's downstream outputs within the intact tolerance. It fails if injections are ignored.
  - On a feature-skip fixture, patching only the block state does not reproduce Q, and patching state and
    `.featureSkip` does. A request on an Engram fixture with a later branch is labelled partial.
  - A self-patch equals intact. This is necessary but not sufficient.
  - A zero injection equals zero ablation.
- **V-F5:** Input gradients equal central finite differences on the continuous plane 17 (halfmove clock) and on a
  fixture, within tolerance.
- **V-A1/A2:**
  - A synthetic trajectory with two flips and unchanged endpoints is classified flapping (an endpoints-only
    implementation fails).
  - Raster rows match `--probe-positions-out` per puzzle ID on 3 checkpoints (row permutation fails).
  - The frozen list built from the 866 files is in trainer-step order, has 866 entries, 7 model IDs and the five
    off-grid steps. A list sorted by file name or modification time fails.
  - Flip rate on a synthetic trajectory with intervals of 765 and 1,000 steps equals the hand-computed per-10,000
    rate. A per-checkpoint count fails.
  - Planted clusters are recovered (ARI ≥ 0.9 between the two half-fits on the common set). A shuffled common set
    for one fit drops ARI to ≈ 0, so an implementation comparing different puzzles fails.
- **V-A3:**
  - A planted linear label in synthetic activations is recovered.
  - Shuffled labels give AUROC within 0.02 of 0.5.
  - Folds share no `PositionKey`.
- **V-A4:**
  - The raw lens at the last block (block4.state on R-mxrv) is compared with an independent production
    `evaluateBatched` on the same boards (not the lens network's own tail). It must agree within the intact
    tolerance. A lens that applies the tower-end BN and activation twice fails it. This is shown on a fixture
    whose tower activation is SiLU.
  - On feature-skip and width-staircase fixtures, the raw lens is refused where widths differ, and the lens on the
    feature-skip fixture matches production (fusion replayed once).
  - Tuned lens fitting: on synthetic activations with a planted map Y = A·X + b (non-identity A), ridge at λ → 0
    recovers A and b within 1e-3. Fitting the last block onto itself gives max |W − I| < 1e-3. A fit whose target
    is `.tower` fails the last check on the SiLU fixture.
- **V-A5:** Matched quiet positions satisfy the neighbourhood rule, lie below the exact median for (channel,
  square) (computed by a CPU oracle over the fixture's stored values), and come from other games (test reads the
  boards).
- **V-A6:**
  - Occlusion of square s equals a separate forward pass on the hand-edited board.
  - On an empty square of a position with castling rights, gradient × input over `.perSquare` planes is 0, and the
    "whole-board planes" number is non-zero. Spreading broadcast planes over squares fails.
  - An edit removing the rival move is reported "move removed".
  - Trained vs weight-randomized saliency must have Spearman ≤ 0.5, or the check fails.
- **V-A7:**
  - With asymmetric W/D/L, a child's value from the mover's view equals the network's value negated (win ↔ loss); a
    sign error fails.
  - Terminal children are counted apart.
  - Reliability-bin totals equal the position count, and the Brier score equals a per-position recomputation.
- **V-A8:**
  - CKA of a site with itself = 1 (sanity only).
  - Shuffling one checkpoint's rows in the paired pass drops CKA to the shuffled baseline (fails if the pairing is
    unused, or if cross-checkpoint CKA is computed from separate single-checkpoint statistics).
  - A known channel permutation is recovered exactly. On a fixture with pure-noise channels, train-fold matches
    above r ≥ 0.5 by chance fall below it on the test fold and are reported "unmatched".
  - The random-network baseline uses debiased CKA.
- **V-A9:**
  - V-F4b's positive control.
  - On a fixture with a known injected effect, the matched patch restores more than the unrelated-donor control.
- **V-A10:**
  - Analytic fixture: a network whose policy logits are z_1 = w_a·a and z_2 = w_b·b (units a and b on disjoint
    paths). The NLL interaction I for removing a and b equals the closed-form softmax value. It is generally
    non-zero, so "disjoint ⇒ I ≈ 0" is not assumed. An implementation that reports I = 0 there fails.
  - Two identical duplicate channels give I > 0 on the frozen margin.
  - Records: a pair's A arm on its two-site network and the ordinary map's single pass of A have different
    identities. A reader asking for one never gets the other.
  - Nulls: every chosen pair has nulls from its own site pair and method. Interactions are computed on the
    evaluation half only; the selection half's puzzles are absent from them.
  - The random-pair null is reported with every chosen pair.
- **V-A11:**
  - Card numbers equal the views they summarize (tests read both).
  - Each "not available" state renders for a run that lacks its producer.
- **V-B1:**
  - A position with a known inferior move (a hanging queen move in a quiet position) gives the played move a
    positive loss of the right sign. Reversed perspective (no negation of the child's score) gives a negative loss
    and fails. The right move's own loss is 0.
  - A mate-in-1 puzzle whose played move misses the mate counts as "mate missed", with a capped loss of 2,000. A
    stalemating played move scores 0 for the child.
  - A cache row made with other options (Hash, depth) or another binary SHA-256 is not reused. A cached evaluation
    equals a fresh one.
- **V-B2:**
  - Averaging k copies of one checkpoint, without recalibration, reproduces its probe exactly.
  - Calibration: on a small fixture, the recalibrated running mean and variance equal a CPU fp64 computation of
    the per-channel batch statistics over the calibration sample. Weights are bit-identical before and after
    calibration.
- **V-B3:**
  - g = 1, b = 0 equals intact (V-F4a); g = 0 with fill μ equals the mean record; zero fill equals the zero record.
  - On a fixture unit x = μ + s (known constant μ, signal s), h = 1 gives exactly s at the site and g = 0 gives
    exactly μ: the two equations differ.
- **V-B4:** Re-probed records equal existing paired records where both exist.
- **V-B5:** Phase-folding the fed LR itself reproduces the schedule's cycle.
- **V-B6:**
  - The analytic logit gradients of both branches equal central finite differences of the two loss terms on a
    fixture, within 1e-4.
  - The advantage used equals the trainer's own function's output on the same batch.
  - The audit runs on an offline snapshot. Its source file's bytes and SHA-256 are unchanged after the run, and no
    live process is opened.
  - Trainer, optimizer, replay-buffer and random-number-generator (RNG) state of the snapshot trainer are identical
    before and after (probe isolation).
- **Every phase:** its new classes, every `Ablation*` class and the existing classes its "Tests" line names pass
  ("Running unattended"). The full suite is run by the owner, not unattended, and is listed as left in the final
  summary.

## Review record (revision 3)

Source: **R2X** = Codex's review of revision 2 (`insight-plan-reviews-20261214/rev2-codex.md`, prompt
`rev2-prompt.md`), numbered as in the review. Each claim was checked against the code or data it cites; what was
checked is in the "Checked" column. Verdicts as in revision 2.

| ID | Finding (short) | Checked | Verdict | Where |
|---|---|---|---|---|
| R2X1 | Wide pilot (4,435) never runs the 8,192 executable; a GPU fault can kill a trainer; GPU tests count; scheme enables slow suites | `forwardChunkPositions = 8192`; R-mxrv README seg 5 ended on a GPU fault (exit 36); test plan sets `DCM_RUN_SLOW_TESTS=1` | adopted: ladder 512 → 8,192 on the large set, fault anywhere ends the night's GPU work, watcher on both trainer logs, GPU test classes under the same rules, gated classes never selected | Cost and contention; Running unattended; V-pilot |
| R2X2 | Per-checkpoint statistics cannot give cross-checkpoint CKA or matching; value.fc1 has no square axis; fit matches on train, score on held-out | F3 accumulates products within one model only | adopted: paired two-model pass; value.fc1 rows = positions; train-fold matching, test-fold r | F3 (paired pass, value.fc1); A8; V-F3; V-A8 |
| R2X3 | `.tower` is after tower-end BN + activation, so the lens applied the tail twice; identity test wrong under SiLU | `ChessNetwork`: `tower_final_bn`, `tower_final_act`, then `.tower` mask and `tower_output` tap | adopted: lens targets the last block state, tail runs once; validated against an independent `evaluateBatched`; planted-map and SiLU fixtures | A4; V-A4 |
| R2X4 | Margin not recoverable: NLL floored at 1e-8, top 5 can omit the rival, rival changes after an edit, map 4 has no moves; multi-answer and < 5 legal moves unspecified | `ProbeBookmoveNLL.probabilityFloor = 1e-8`; map-4 records are schema 1 (19 B rows) | adopted: margin block from raw logits (rival index, own and frozen margin), one `PolicyMargin` function, multi-answer logsumexp, NaN rules, top-moves count | F2; A6; A10; V-F2 |
| R2X5 | Cross-site arms must share one instrumented network and be keyed by site set; top-k needs > 2 sites; same-site nulls don't control cross-site; softmax couples disjoint paths; held-out puzzles; analytic fixture | design review (no code yet) | adopted: own run folder, all arms per network, records keyed by site set, nulls matched by site pair and method, selection / evaluation halves, multi-site top-k networks, analytic softmax fixture; budget 2,400 passes ≈ 2.6 h | F4a; A10; Cost table; V-F4a; V-A10 |
| R2X6 | Existing maps can't take new GPU products: resume refuses another build; schema-1 means are bare arrays the reader refuses; need versioned output, legacy handling, replay check, lock | `AblationMapCLI` build guard; map 4 `means.*.json` are bare arrays; `SiteMeans.read` requires provenance; map 4's `reference_sample.json` is a recipe with no digest | adopted: F0b `analysis/` products with their own schema, replay check of stored rows, means regenerated from the recipe (difference recorded), lock + `FileSafety` publication for F0 and F0b | F0; F0b; R7; R8; V-F0; V-F0b |
| R2X7 | Full patch leaves the stem skip and later Engram inputs; V-R8's policy.pre check reads a non-downstream site; σ rule fails at median 0 | `routedSkipSource` from the stem feeds the heads; sites are parallel heads | partly: feature skip patched, `downstreamSites` by dataflow, σ absolute floor, three-case test adopted. Patching later Engram branches rejected: their indices are hashed inside the network from the planes, and the project forbids callers supplying indices, so such patches are labelled partial and the controls use fixtures without later branches | F4b; R8; V-F4b; V-R8 |
| R2X8 | Moments + heaps don't give per-square medians or nearest quiet boards; R7 needs a reference sample on zero-only runs; B3's "constant part" equation is the identity | `AblationMapCLI` loads the reference only when methods contain mean | adopted: quiet-match pass (exact medians for the heap squares, ≤ 312.5 MB per site), reference sample loaded for `--ablation-stats` (refused without one), B3 split into g·x + (1 − g)·μ and x − h·μ through one affine kind | F3; R7; F4a; B3; V-R7; V-A5; V-B3 |
| R2X9 | Irregular trajectory (seven model IDs, off-grid saves); flips need intervals; ARI must compare the same puzzles | `large_probe.jsonl`: 866 rows, 7 model IDs, off-grid 765, 106,140, 382,386, 440,982, 502,757 | adopted: frozen `checkpoints.json` by trainer step from `--describe-model`, flips per 10,000 steps, ARI of two half-fits on one common set over 20 splits | A1/A2; V-A1/A2 |
| R2X10 | Map-4 counts 6,253 records / 70,646,394 B; R6 24 spatial sites, 3,920 passes; 2,048 channel × rank/file units; 1.7 s is `gpuMs` only | counted on disk: 3,126 zero + 3,101 mean + 26 intact `.bin`; median `gpuMs` now 2.07 s; `runBatch` doc says `gpuMs` = forward + readback | adopted | Reference numbers; Cost table; F0; R6; R8 |
| R2X11 | B1 fixture can't catch reversed perspective; mate / terminal / reference move / cache key; B2 test skips recalibration; B6 gradient undefined, can't infer a later win, needs an offline snapshot | design review; Stockfish at `/Users/andrew/bin/stockfish` | adopted: B1 perspective, mate and terminal rules, ordinary-play reference, full cache key, inferior-move test; B2 calibration test; B6 analytic logit gradients on an offline trainer-state snapshot, "sound" from B1's loss instead of a win | B1; B2; B6; V-B1; V-B2; V-B6 |
| R2X12 | Full rating range drops unrated; all-puzzles filter has no complement; 100 ms vs cold read; which q; count-based summary functions | `AblationSummary.summarize` builds every cell and specialist; `mcnemarExactP`, `welch`, `benjaminiYekutieli` exist | adopted: ST4 empty complement, ST5 count functions (count-form `welch`), ST6 full range = no filter, ST7 which q, latency split | ST4-ST7; R11/R12; V-R11/R12 |
| R2X13 | Plane 24 meaning differs by encoding; broadcast planes break gradient × input on empty squares; encoder row 7 is the mover's back rank with an inline flip; F4a omits `.engramGate` | `BoardEncoder.writeBasicBlock` inline flip (`sourceRow = flip ? 7 - row : row`); `.engramGate` mask in `ChessNetwork` | adopted: extracted `encoderSquare`, rank m = row 8 − m, plane kinds from `InputEncoding`, broadcast planes reported apart in A6, `.engramGate` row in F4a | F1; F4a; R6; A6; V-R5/R10; V-R6; V-A6 |

**Revision-1 findings the review found still open, now closed:**
- RX1 (pairs on one instrumented graph; a test that can catch a wrong interaction) → R2X5.
- RX5 / RA4.5 (CKA pairing; held-out matching) → R2X2.
- RC5 (multi-unit bookkeeping) → R2X5.
- RX6 / RC17 (lens tail) → R2X3.

Rejected: only R2X7's Engram-branch patching sub-point, for the reason in its row.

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
