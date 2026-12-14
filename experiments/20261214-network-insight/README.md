# Network insight tools: implementation data

Data runs of `documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, one section per phase. Decisions and review
verdicts are in `documentation/plans-active/insight-plan-notes.md`. Sizes are base-2.

## Phase 1 — run-folder index and replay check (2026-12-14)

**Build.** Frozen as `FrozenBuilds/DCM-2971-34ed1d7f.app` (code commit `34ed1d7f`, frozen-build commit `84294799`).
Every command below ran from it, beside both live trainers (R-mxrv, DCM-2701; file-every-block, DCM-2898) and
the Lichess bot, none of them touched.

### Index of maps 1-4 (`phase1/run_index.sh`, CPU and disk only)

| Map | Set | Records | Rows (bytes) | Cold build |
|---|---|---|---|---|
| map1-782k-wide | wide (4,435) | 2,827 | 1,568,985 | 15.1 s |
| map2-782k-wide | wide (4,435) | 3,402 | 1,888,110 | 19.4 s |
| map3-feb-80k-wide | wide (4,435) | 7,668 | 4,255,740 | 47.4 s |
| map4-782k-large | large (90,378) | 6,253 | 70,646,394 | 702.9 s (10.0 GB read) |

Map 4's rows equal the plan's 6,253 × 11,298 B. Its `index/solved.bits` is 71,360,100 B with the header naming
every record and its checksum; `puzzles.json` is 24,480,289 B. All four maps are schema 1: each index carries the
note that tags are read from the set as it is now (no recorded breakdown fingerprint). Logs: `phase1/index-*.log`.

During map 4's cold read, file-every-block logged one step interval at 0.21 steps/s (01:47-01:50) against its
usual ≈ 0.56; R-mxrv held ≈ 0.87-0.92 (one 1.19 interval). Recorded, not refused (owner accepts slowdowns).

### Replay check, map 4 `stem` (`phase1/run_replay.sh`, GPU, under `gpu_watch.sh`)

`--ablation-analysis map4-782k-large --ablation-product replay --ablation-sites stem --ablation-set large`:
the intact pass and stored zero passes `stem.ch000`, `stem.ch064`, `stem.ch127` re-run on build 2971.

| Record | Puzzles changing solved | max \|ΔNLL\| |
|---|---|---|
| intact.stem.bin | 0 of 90,378 | 0 |
| stem.ch000.zero.bin | 0 | 0 |
| stem.ch064.zero.bin | 0 | 0 |
| stem.ch127.zero.bin | 0 | 0 |

Bit-identical to build 2943's stored rows: accepted, recorded in `map4-782k-large/analysis/replay/manifest.json`.
246.5 s wall (4 passes plus model load and encoding), peak footprint 1,380.8 MB (1,447,919,616 B RSS), chunk
8,192 positions (the map's own graph, no new graph to pilot: notes decision 15). No `[GPU-SLOW]` or fault line
in the command's log or either trainer's; the watcher raised no stop. Trainer step rates (steps/s, from step
lines): R-mxrv before 0.88-0.90, during 0.869; file-every-block before 0.56-0.58, during 0.579.

### Reproduce

```
DD=/private/tmp/…/xcb-p1   # any scratch derived-data folder
xcodebuild build-for-testing -project DrewsChessMachine/DrewsChessMachine.xcodeproj -scheme DrewsChessMachine \
  -destination 'platform=macOS' -derivedDataPath "$DD" -quiet   # at commit 34ed1d7f
ditto "$DD/Build/Products/Debug/DrewsChessMachine.app" ~/Library/Application\ Support/DrewsChessMachine/FrozenBuilds/DCM-2971-34ed1d7f.app
experiments/20261214-network-insight/phase1/run_index.sh  <frozen app>
experiments/20261214-network-insight/phase1/run_replay.sh <frozen app>   # trainer PIDs/logs inside the script
```

## Phase 2 — puzzle types, filter, compare, export, live pass (2026-12-14)

**Build.** Code commits `5a98b1a1` (phase 2) and `5af5d5e2` (puzzleElo bisection over raw buffers, same results);
frozen as `FrozenBuilds/DCM-2982-5af5d5e2.app` (frozen-build commit `59bfe01d`). Every data command below ran from
it, CPU and disk only (no GPU command in this phase), beside both live trainers and the Lichess bot, none of them
touched. A first rebuild from `DCM-2980-5a98b1a1` was stopped by me after 31 minutes on map 1 (the bisection's
generic iteration dominated the unoptimized build; originals untouched, replaced only at the end of a rebuild).

### Summaries rebuilt with tag and rating-band contrasts (`phase2/run_summaries.sh`)

The summaries being replaced were copied first to `Insight/phase2-summaries-backup/<map>/` and compared byte for
byte. Logs: `phase2/summaries-*.log`.

| Map | Passes | Wall time | Specialists: category / tag / rating band |
|---|---|---|---|
| map1-782k-wide | 2,826 | 851 s | 370 / 1,627 / 351 |
| map2-782k-wide | 3,401 | 1,016 s | 766 / 3,112 / 737 |
| map3-feb-80k-wide | 7,662 | 2,330 s | 784 / 3,087 / 717 |
| map4-782k-large | 6,227 | 15,456 s (4 h 18 min) | 8,145 / 29,992 / 3,395 |

Map 3 has 5 lines fewer than before: its gated Engram branches' whole-branch mean passes (`engram.engram0-4.mean`) are
recorded but left out by the current rule (`AblationRunFolder.recordedPasses`, named in its log), as every rebuild
since that rule. Map 4's `breakdowns.jsonl` grew from 142,394,445 B to 210,574,489 B (the contrasts). Map 4's
rebuild time is the unoptimized build's bootstrap (200 resamples × 90,378 draws per pass); it is CPU only.

Checked on map 4's rebuilt files (`AblationPuzzleFilterTests.testMap4StoredSummariesProfileAndFilterAgree`, passed):
for `stem.ch000.zero`, `block2.state.ch011.zero` and `block0.state.ch035.mean` the stored cells and contrasts equal
`summarize` on the records, the stored specialists are exactly the flagged contrasts and the theme profile reads the
stored cells (V-R1/R4); a `zugzwang` filter over all 3,126 zero units gives every unit's stored tag cell (counts, Δ
rate, McNemar p; V-R11/R12).

Map 1's category specialists: 2,818 of 2,826 passes keep the same set; the 8 that changed sit at q ≈ 0.047 → 0.050
because map 1's old summaries were written before the specialist test used Student's t tail (old p 0.00114, new
0.00122, same contrast); counts and McNemar p agree (largest relative McNemar change 1.3e-11, the new log-factorial
form).

Trainer step rates (steps/s, `phase2/step_rates.py`): R-mxrv (DCM-2701) 0.920 before (01:30-02:40) and 0.843 during the rebuilds (03:20-08:47, 112
intervals), −8%; file-every-block (DCM-2898) 0.537 before and 0.578 during. Recorded, not refused (owner accepts
slowdowns). No GPU work, so no `[GPU-SLOW]` or fault watch applied.

### The 2026-12-13 theme table under ST2 (`phase2/rederive_theme_table.py`)

Full tables: `phase2/theme-table-st2.md`. Within one theme the ST2 contrast is the "filtered − overall" number times
N / (N − n) (N puzzles, n in the theme), the same factor for every unit, so the two rules order the units of one
theme identically; they differ in which units qualify (cell q < 0.01 vs a flagged contrast) and across themes of
different sizes (`AblationSummaryCountTests.testTheComplementContrastRanksTagsWhereFilteredMinusOverallDoesNot`).
On map 4 the top 10 of each rule are the same units for all four themes and both methods; the qualifying sets
differ in size, e.g. zero ablation `mate`: 1,585 units at cell q < 0.01, 442 flagged contrasts; `zugzwang`: 107 vs
382. The four 2026-12-13 rows under zero ablation are all flagged specialists under ST2, at the same rank under both
rules:

| Unit | Tag | Lost / gained | f − o (pts) | Contrast (pts) | Contrast q | Rank (both rules) |
|---|---|---|---|---|---|---|
| block2.state.ch011 | promotion | 1,019 / 460 | −6.75 | −7.38 | 4.5e-45 | 42 |
| block0.state.ch035 | zugzwang | 122 / 37 | −17.27 | −17.37 | 8.5e-11 | 15 |
| block0.state.ch018 | mate | 2,858 / 1,787 | −3.57 | −5.01 | 2.9e-57 | 28 |
| block2.state.ch073 | hangingPiece | 698 / 239 | −7.84 | −8.47 | 5.6e-71 | 41 |

Under mean ablation only `block2.state.ch073` × hangingPiece stays a specialist (contrast −7.10 pts, rank 13); the
other three are not significant (q ≈ 1, or 1.9e-3 for ch018 × mate with a +0.84 pt contrast, under the 1 pt
minimum). None of the four is in its theme's top 10: input planes and policy.pre channels lead every list.

### Filter timings on map 4 (`AblationPuzzleFilterTests.testMap4FilterTimings`, test build of the same code)

| Step | Time |
|---|---|
| Cold index build (phase 1, `--ablation-index`) | 702.9 s (10.0 GB read) |
| Warm load (`puzzles.json`, `index/solved.bits`, every record's trailer, the set check) | 1.25-4.61 s over 8 runs |
| One recompute over all 3,126 zero units (counting, McNemar, BY, main-actor publish), filter `zugzwang` (504 puzzles) | 52.7-131 ms over 8 runs (93-128 ms in the last 5, beside both trainers and the summary rebuild's aftermath) |
| Of which the membership mask | 0.1 ms |

The 100 ms target is met in some runs and missed in others, depending on the load the two trainers put on the CPU;
the unoptimized build is what the frozen app is. The first implementation (per-puzzle theme matching) took
100-103 ms at the lower load where the current one took 52.7 ms.

### Not done unattended

Screenshots of the new views (`screens/`): the GUI was not launched (its resume countdown would start training
beside the live trainers; phase 1 made the same call). Left for the owner with V-R3's hand check.

## Phase 3 — checkpoint history, Stockfish loss, averages, Engram geometry (2026-12-14)

**Builds.** Code `3325e982` (phase 3), then three speed-only commits that keep every result bit for bit: the probe's
CPU fold in parallel (`e524a2d3`), the softmax without range iterators (`fe3d6c73`, `36b7df1e`; a 50-vector
bit-identity test), and the atlas's distance matrices in parallel over flat copies (`5c83b44b`, `e01df9be`). Frozen
builds: **DCM-3001-36b7df1e** wrote the probe records (its record of step 890,000 is byte-identical to the first
pilot's on DCM-2993); **DCM-3007-e01df9be** ran the history, atlas, Stockfish losses and averages; the Engram
geometry ran on **DCM-2993-3325e982** (its code is unchanged since). Every data
command ran beside both live trainers (R-mxrv, DCM-2701; file-every-block, DCM-2898) and the Lichess bot, none of them
touched. Large outputs live under `~/Library/Application Support/DrewsChessMachine/Insight/`; small outputs, logs and
launch scripts in `phase3/`.

### Frozen checkpoint list

`experiments/20261201-mxrv-5x3x3-elite/insight/checkpoints.json` (SHA-256 `136c3cd7…3329727`), frozen by
`--freeze-checkpoint-list` from the snapshot `insight/large_probe-snapshot-20261214.jsonl` of R-mxrv's
`large_probe.jsonl`: 895 checkpoints (steps 765 … 890,000), seven model IDs, the five off-grid segment ends 765,
106,140, 382,386, 440,982, 502,757, sorted by the header's trainer step (model ID and step from `--describe-model`'s
reader, never the file name). The plan's 866 was the count when it was written; R-mxrv kept training.

### Pilot (probe records)

One complete large-set checkpoint (step 890,000; load → record published), `phase3/run_gpu.sh` under the watcher:

| Build | Wall time | GPU (forward + readback) | Peak RSS | Note |
|---|---|---|---|---|
| DCM-2993 | 176 s | 2.92 s | 1,544 MB | serial CPU fold: 173 s user |
| DCM-2997 | 39 s | 2.76 s | 1,554 MB | parallel fold; record byte-identical |
| DCM-3001 | 26 s | — | 1,556 MB | softmax without iterators; record byte-identical |

The probe's single executable at 8,192 positions is the production one (the plan's ladder exercises new graphs; this
phase adds none). No `[GPU-SLOW]` or fault line in any pilot's or either trainer's log. Trainer step rates (steps/s,
`phase2/step_rates.py`): R-mxrv 0.853 before (05:00-08:30), 0.869 during (10:40-11:20); file-every-block 0.582 and
0.576. Two stopped sweeps (DCM-2997, DCM-2999, ~40 s a checkpoint) are recorded in `phase3/gpu-runs.txt`; their records
were discarded. `--probe-model` has no SIGINT handler, so the first stop needed SIGTERM; `gpu_watch.sh` now follows its
SIGINT with SIGTERM after 10 s.

### Probe records of all 895 checkpoints (F2)

`--probe-model insight/checkpoints.json --probe-set-file <large> --probe-records-out Insight/probe-records`
(`phase3/run_gpu.sh records-all`, DCM-3001): 895 schema-2 records with the margin and top-moves blocks plus a companion
each, named `<model_id>-step<trainer step>.lichess-large.{bin,json}`, 4.5 GB, 23,666 s (6 h 34 min; ~26 s a checkpoint
beside both trainers and, for 3.6 h of it, four Stockfish processes), peak RSS 1.79 GB, exit 0, no error lines, no
`[GPU-SLOW]` / fault line in its log or either trainer's, no watcher stop.

Acceptance (`phase3/check_records.py`): every companion's model SHA-256 equals the list's, and its top-1 count and pElo
equal R-mxrv's `large_probe.jsonl` line for the same file — **895 of 895, 0 differences** (the probe lines were written
by builds 2701 / 2896; same scores to the last bit of the pElo). The history raster's rows equal
`--probe-positions-out`'s `expectedRank` per puzzle ID at steps 765, 440,982 and 890,000 — 90,378 puzzles each, 0
mismatches (`phase3/raster-check.txt`; V-A1).

### Checkpoint history and failure atlas (A1, A2)

`phase3/run_history.sh` (DCM-3007, CPU only, 318 s): products in `Insight/history-rmxrv/` (raster 80.9 MB, puzzles
16.0 MB), small ones copied to `phase3/history-rmxrv/`.

| Class (895 checkpoints, steps 765 … 890,000) | Puzzles of 90,378 |
|---|---|
| durable (solved at every checkpoint from the first solve on) | 2,376 |
| flapping (≥ 2 solved ↔ missed changes) | 79,351 |
| late (first solved after step 445,000) | 2,944 |
| forgotten (solved somewhere, missed at every checkpoint after 801,000) | 9,272 |
| never solved | 8,385 |

- Solved count 5,964 at step 765 → 49,888 at 890,000, but the set churns: from 100,000 on about 5,000 puzzles are
  gained and 5,000 lost between consecutive 1,000-step checkpoints (means: 5,051 / 5,009 over 100-300k, 5,115 / 5,104
  over 300-600k, 5,035 / 5,032 over 600-890k). Only 2.6% of puzzles are durable.
- On the LR cycle (bins of 500 cycle steps; the 1,000-step checkpoints fill the even bins, the off-grid ends bins 3
  and 19): flips per 10,000 steps rise from ~29,500 gained / 28,000 lost at the trough (bin 0) to ~77,000 / 72,000 just
  after the peak (bin 12), 2.6× the trough rate; the mean solved count of checkpoints after 200,000 falls from 47,571
  (bin 0) to 44,906 (bin 10, the peak).
- **Failure atlas** (17,657 never-solved or forgotten puzzles; k-medoids on Gower distance over 5 categorical + 11
  numeric board / move features, k by silhouette): k = 2, mean silhouette 0.149 (k = 2…10: 0.099-0.149); split-half
  ARI median 0.315 (range 0.174-0.628) over 20 seeded splits — **not stable** (< 0.5). The two clusters are a mate-in-2
  middlegame group (11,600; mean rating 1,835 vs 1,559 for its rating-matched durable controls — only 1,266 members
  found a same-category control within ±100) and a discovered-attack group (6,057; 1,883 vs 1,261, 194 matched). The
  controls are scarce because only 2,376 puzzles are durable, so the difficulty control is weak. Moves played instead
  (last checkpoint's top 1): 9,519 other, 4,021 same piece to the wrong square, 3,030 a capture instead of the quiet
  right move, 586 a check instead, 480 the wrong piece to the right square, 21 a missed underpromotion.

### Dynamics on the LR cycle (B5)

`history-rmxrv/dynamics.json`: 815,758 step-line, `[DYNAMICS]` (every layer) and `[LAYER-HEALTH] live` values from
R-mxrv's seven segment logs (314 values of segment 5's tail past its last save superseded by segment 6; 14 values not
finite numbers skipped), each at the LR fed for its update. Folding the schedule's own fed LR gives 0.0020 at phase 0
rising to 0.0196 at bins 9-10 and back (V-B5). Per bin (bin 0 also holds the first, untrained steps):

- update size ‖Δw‖/‖w‖ follows the LR (0.0001 at the trough, 0.0005 at the peak); gradient norm peaks with it
  (0.80 → 0.87); cos(g, v_old) stays 0.436 ± 0.001;
- loss shows no cycle structure beyond ±0.01 (1.817-1.838 outside bin 0); policy entropy alternates by bin parity
  (2.232-2.246) — the step-line cadence, not the cycle;
- BN running-variance max/median alternates 33-39 between odd and even bins.
- With A1: the peak bins are where flips are 2.6× the trough rate and ~2,700 fewer puzzles are solved.

### Engram geometry (B4)

`--engram-geometry` (DCM-2993, CPU, ~3 min) over every step where an E-0031 ray run has intact and memory-off records
and R-mxrv a record of the same build (DCM-2896): 461 run-steps, records copied to `Insight/engram-geometry/records/`
(538 MB), spec `phase3/geometry-spec.json`, result `phase3/engram-geometry.json`.

| Run | Steps | Genuine new solves | Restored solves | Genuine / at risk |
|---|---|---|---|---|
| rays | 75 | 56,566 | 54,683 | 1.25% |
| rays-tall | 75 | 43,105 | 43,332 | 0.96% |
| early-rays-tall | 113 | 76,909 | 69,389 | 1.18% |
| rays-file | 98 | 56,932 | 64,366 | 0.99% |
| file-every-block | 100 | 126,945 | 239,906 | 2.13% |

Genuine new solves (memory on solves, memory off and R-mxrv at the same step do not) are enriched (Mantel-Haenszel
odds ratio over steps, BY q ≤ 0.05) for: long slider moves (distance 4+: OR 1.37-1.43 in rays / rays-tall) and a free
ray of 4+ squares to the first blocker (1.29-1.34); an open destination file (1.22-1.71, largest in file-every-block
and rays-file); no piece on the opponent king's file (1.62-1.75 in the file runs); king moves (1.46-1.85) and pawn
captures (1.6-2.4). They are depleted for knight and bishop moves (0.48-0.70), a destination file holding the mover's
own pawn (0.56-0.81) and a blocked rook / queen line to the king (0.67-0.75). The file memory earns its new solves on
open files and long lines. Caveats: the same puzzles recur at every step, so the strata are not independent and the q
values are optimistic; "R-mxrv does not solve it" includes R-mxrv's own trajectory noise (±8 pElo between unchanged
runs, E-0031).

### Checkpoint averages (B2)

`phase3/run_averages.sh` (DCM-3007): weights of consecutive checkpoints averaged in Float64, all 14 batch norms
recalibrated layer by layer on 16,384 held-out positions (corpus `20261108-100629-lahw9i`, one per game, seed
`CALIBR`), written as model files with their own lineage and test-set results (`Insight/averages/`), each probed on the
wide and large sets. The LR trough falls at trainer step 881,000 (cycle step 880,000). 288-408 s per average (the
calibration's CPU reduction dominates), peak RSS ≤ 1.84 GB, no watcher stop. Because recalibration alone changes a
network, one more file isolates it: step 881,000 "averaged" alone (k = 1, recalibrated) — a control the plan did not
list (decision in the notes).

| Average (batch norms recalibrated) | Large pElo (top-1) | Sources' mean / best large pElo | Wide pElo (top-1) | Sources' mean / best wide pElo | Large NLL vs sources' mean |
|---|---|---|---|---|---|
| k = 1, step 881,000 (calibration only) | 1677.6 (48,611) | 1689.8 (the step itself) | 1686.5 (2,321) | 1705.0 | 1.6452 vs 1.6165 |
| trough, k = 3 (880,000-882,000) | 1679.5 (48,695) | 1699.8 / 1715.2 | 1688.5 (2,325) | 1710.8 / 1726.6 | 1.6449 vs 1.5997 |
| trough, k = 5 (879,000-883,000) | 1691.5 (49,210) | 1700.3 / 1715.2 | 1704.0 (2,355) | 1712.7 / 1726.6 | 1.6289 vs 1.5972 |
| one cycle, k = 10 (872,000-881,000) | 1694.7 (49,344) | 1681.5 / 1719.0 | 1713.7 (2,374) | 1698.3 / 1743.1 | 1.6206 vs 1.6164 |

- Recalibrating the running statistics on held-out game positions costs 12.2 large / 18.5 wide pElo by itself (the
  trained running statistics come from the training batches' EMA, which a held-out sample does not reproduce).
- Against that calibrated baseline, averaging helps with width: +1.9 (k = 3), +13.9 (k = 5), +17.1 (k = 10) large pElo.
  The whole-cycle average beats its sources' mean (+13.2 large, +15.4 wide) but none of them is above the best source
  (−24.3 large, −29.4 wide); the trough averages stay below their sources' mean (the calibration loss).
- Next step left for the owner: average the trained running statistics instead of recalibrating (the plan rules that
  out because averaged weights do not match averaged statistics; with k ≤ 10 neighbouring checkpoints that mismatch may
  be smaller than the calibration loss measured here).

### Stockfish loss (B1)

Puzzles: `--stockfish-loss` on steps 100,000, 500,000 and 890,000 (DCM-3007, Stockfish dev-20260529-b1053e60, depth
14, Threads 1, Hash 64, MultiPV 1, four engines): 153,210 child evaluations for step 100,000 (3 h 37 min beside the
probe sweep), 18,728 more for 500,000, 9,157 more for 890,000 — every later checkpoint reuses the cache
(`Insight/stockfish-cache/`, parts per run). Full table by phase, rating band and category:
`phase3/stockfish-loss/puzzles-table.md`; per-puzzle rows in `Insight/stockfish-loss/`. Cells: mean loss capped at
2,000 cp / median uncapped / share "mate missed" / share where the network's move is an accepted move.

| Group | Step 100,000 | Step 500,000 | Step 890,000 |
|---|---|---|---|
| all 90,378 | 688 / 470 / 20.0% / 40.8% | 502 / 0 / 13.9% / 53.5% | 481 / 0 / 13.5% / 55.2% |
| phase 0-4 non-pawn pieces | 345 / 0 / 4.0% / 56.9% | 278 / 0 / 3.1% / 63.1% | 264 / 0 / 3.1% / 65.0% |
| phase 9-14 | 775 / 548 / 23.7% / 35.9% | 561 / 0 / 16.5% / 50.3% | 533 / 0 / 15.8% / 52.5% |
| rating 400-799 | 663 / 0 / 25.7% / 55.2% | 363 / 0 / 12.8% / 72.5% | 359 / 0 / 12.9% / 73.1% |
| rating 1600-1999 | 801 / 552 / 25.1% / 34.1% | 650 / 400 / 20.7% / 45.0% | 622 / 355 / 19.7% / 47.0% |
| rating 2400-2799 | 500 / 427 / 3.5% / 36.3% | 413 / 338 / 3.1% / 43.8% | 400 / 317 / 3.1% / 45.1% |
| mate in 1 | 1357 / mate / 67.8% / 31.6% | 820 / 0 / 41.0% / 58.3% | 749 / 0 / 37.5% / 61.8% |
| mate in 2 | 1394 / mate / 69.7% / 30.3% | 1053 / mate / 52.7% / 47.3% | 1034 / mate / 51.7% / 48.3% |
| sacrifice | 1059 / 822 / 39.6% / 22.9% | 815 / 524 / 28.7% / 35.9% | 813 / 517 / 28.9% / 36.0% |
| hanging piece | 243 / 0 / 0.3% / 72.7% | 143 / 0 / 0.1% / 83.0% | 138 / 0 / 0.2% / 83.3% |

The "played right" share equals the probe's top-1 rate (49,888 / 90,378 = 55.2% at 890,000). Most of the loss after
500,000 is missed mates: half the mate-in-2 puzzles still end in a non-mating move.

Ordinary play: 2,000 held-out positions (corpus `20261108-100629-lahw9i`, one per game, seed `SFLOSS`); the network's
top 1 (a forward pass per checkpoint) against the move the game played and against Stockfish's own best move
(`phase3/stockfish-loss/corpus-summary.json`, 230 s). Mean loss capped at 2,000 cp; "same" = the network chose that
move.

| Step | vs game move: mean / same | vs Stockfish best: mean / same | vs best, phase 0-4 / 5-8 / 9-14 / 15-22 |
|---|---|---|---|
| 100,000 | 68.9 cp / 44.9% | 83.7 cp / 41.6% | 88.7 / 111.0 / 114.8 / 18.2 |
| 500,000 | 54.4 cp / 48.9% | 71.0 cp / 46.0% | 109.1 / 82.8 / 94.8 / 13.1 |
| 890,000 | 55.9 cp / 49.9% | 71.9 cp / 46.6% | 114.0 / 93.0 / 89.6 / 13.4 |

Between 500,000 and 890,000 ordinary-play loss does not improve (puzzle loss falls only 21 cp); endgames with few
pieces (phase 0-4) get slightly worse at 890,000 than at 100,000 against Stockfish's move (88.7 → 114.0 cp, 242
positions, so noisy).

### Reproduce

```
DD=…; xcodebuild build-for-testing … -derivedDataPath "$DD"            # at the commit of each frozen build above
ditto "$DD/Build/Products/Debug/DrewsChessMachine.app" ~/Library/Application\ Support/DrewsChessMachine/FrozenBuilds/DCM-<build>-<git8>.app
B=…/FrozenBuilds/DCM-3001-36b7df1e.app/Contents/MacOS/DrewsChessMachine
$B --freeze-checkpoint-list experiments/20261201-mxrv-5x3x3-elite/insight/large_probe-snapshot-20261214.jsonl \
   --checkpoint-list-out experiments/20261201-mxrv-5x3x3-elite/insight/checkpoints.json
phase3/run_gpu.sh records-all <DCM-3001 app> --probe-model …/insight/checkpoints.json --probe-set-file <large> \
   --probe-records-out ~/Library/Application\ Support/DrewsChessMachine/Insight/probe-records
phase3/run_history.sh <DCM-3007 app>
phase3/run_averages.sh <DCM-3007 app>            # plus the k = 1 control (phase3/gpu-runs.txt, average-k1-881000)
<DCM-3007> --stockfish-loss … --loss-steps 100000,500000,890000 (--probe-records … | --loss-corpus 20261108-100629-lahw9i)
phase3/make_geometry_spec.py <ProbePositions folder>; <DCM-2993> --engram-geometry --geometry-spec … --geometry-out …
phase3/check_records.py <list> <records> <large_probe snapshot> <history> <positions-out files…>
```

### Not done unattended

- Screenshots of the Checkpoints tab (the GUI was not launched; phases 1-2 made the same call).
- The puzzle card a raster row should open (A11, phase 10); the tab names the puzzle under the pointer instead.
- The full test suite.
