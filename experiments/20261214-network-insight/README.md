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

## Phase 4 — similarity and interventions (2026-12-14)

**Builds.** Code commit `5a39073b` (phase 4), frozen as `FrozenBuilds/DCM-3017-5a39073b.app`; then three speed and
memory commits, each frozen anew (decisions 13-15 in `insight-plan-notes.md` "Phase 4"): `5a0bf362` → DCM-3019 (the
probe fold without generic `max` / `allSatisfy` / slice copies), `d400ac6f` → DCM-3021 (a pass's boards copied board
by board), `27318c28` → DCM-3023 (similarity's row reads and pair results released per read; the corpus scorer's
finiteness loop). Every change keeps the arithmetic: pilot records at chunk 512 are byte-identical between DCM-3017
and DCM-3019, and the 3017 and 3023 selection-half similarity matrices are bit-identical (only `build` and `git` in
their headers differ). Every command ran beside both live trainers (R-mxrv, DCM-2701; file-every-block, DCM-2898) and
the Lichess bot, none of them touched. GPU commands ran one at a time under `gpu_watch.sh` (`phase4/run_gpu.sh`).

### R2 — unit similarity of map 4 (`phase4/run_similarity.sh`, CPU and disk only)

`--ablation-similarity map4-782k-large --ablation-method both [--ablation-puzzle-subset selection]` wrote
`similarity/{zero,mean}.bin` (every puzzle) and `{zero,mean}.selection.bin` (A10's selection half, 45,256 puzzles;
the evaluation half is the other 45,122) into the map's run folder. The files in place are DCM-3023's; the pairs
were chosen from DCM-3017's selection files, kept byte for byte in `Insight/pairs-map4-inputs/` (their SHA-256 are the
ones `pairs.json` names).

| File | Units (defined) | First component: share of variance (policy / value) | Random-pair baseline, policy r p1 / p50 / p99 (raw; residualized) | Wall | Peak footprint |
|---|---|---|---|---|---|
| zero.bin | 3,126 (3,120) | 0.040 / 0.193 | −0.180 / 0.027 / 0.227; −0.153 / 0.028 / 0.198 | 576 s | 1,077,102,248 B (both methods, one process) |
| mean.bin | 3,101 (3,101) | 0.048 / 0.091 | −0.118 / 0.039 / 0.190; −0.134 / −0.002 / 0.162 | 572 s | (same process) |
| zero.selection.bin | 3,126 (3,120) | 0.040 / 0.193 | −0.180 / 0.027 / 0.227; −0.154 / 0.028 / 0.196 | 310 s | 969,180,720 B (both methods) |
| mean.selection.bin | 3,101 (3,101) | 0.048 / 0.090 | −0.118 / 0.039 / 0.192; −0.134 / −0.002 / 0.161 | 288 s | (same process) |

Every first component converged (power iteration, 43-254 iterations). Six zero-ablation units have a constant effect
vector (undefined). Findings (from the files; `phase4/summarize.py similarity`):

- The shared "fragility" direction is weak on the policy: 4.0 % (zero) and 4.8 % (mean) of the rank variance, so raw
  and residualized correlations rank most neighbours alike. On the value units it is 19.3 % (zero).
- **The same channel number is similar across the residual stream.** Between two sites of one residual-coordinate
  group (stem, pre-activations, branches, states, tower), channel c against channel c has mean residualized r 0.142
  (zero; 17,408 pairs), channel c against c + 1 has 0.024; under mean ablation 0.121 against −0.001. Examples:
  `stem.ch000`'s nearest neighbour is `block0.preact.ch000` (0.660), then `block1.preact.ch000` (0.442);
  `block2.state.ch011`'s is `block2.branch.ch011` (0.574).
- The units B3 starts with have specific neighbours: `block1.branch.ch011` → `block1.state.ch011` 0.341,
  `block1.branch.ch118` 0.313 (residualized; raw 0.624 / 0.587), all above the baseline's 99th percentile.

The first DCM-3017 run held every scratch-row read until exit (15,220,665,960 B peak footprint for "all"); DCM-3023
releases them (1,077,102,248 B). The plan's 512 MB bound was for the vectors; the 1.00 GB that remains is the two
n × n result matrices, the Float64 Gram matrix and the encoded file with its read-back check (decision 16).

### Pilot ladder (`phase4/run_pilot.sh`, DCM-3021, the large set, model R-mxrv 782,000)

| Network | 512 | 1,024 | 2,048 | 4,096 | 8,192 |
|---|---|---|---|---|---|
| affine, `block1.branch` (production, intact, means, 2 arms) | 92 s | 87 s | 90 s | 92 s | 80 s |
| two-site channel select, `block0.branch+block0.state` (production, intact, 3 arms) | 99 s | 102 s | 103 s | 102 s | 88 s |

Every rung exit 0, no `[GPU-SLOW]` or fault line in the command's log or either trainer's, no watcher stop; peak RSS
2.58-2.90 GB. Both ladders are clean through 8,192, the chunk every run below uses. Every rung gave the same records
(intact = production, 0 puzzles differ; `block1.branch.ch011` g 0, b 1: 49,967 solved, exactly map 4's mean record).
A pass costs ~10 s, almost all of it the CPU scoring of 90,378 positions in the unoptimized build (DCM-3017 took 72 s
before decisions 13-14; the ladder was restarted on each faster build, `phase4/pilot-ladder.txt`).

### A10 — pairwise and cumulative ablations (`phase4/run_pairs.sh`, DCM-3021, GPU)

**Choice** (`--ablation-choose-pairs map4-782k-large`, DCM-3019, CPU; `phase4/pairs.json`, `phase4/choose-pairs.log`).
Per method, the 64 costliest pairable units on the selection half, then 34 most correlated, 33 most anticorrelated
and 33 least correlated pairs by residualized r: 200 chosen pairs, 200 nulls (one per chosen pair, random units of the
same two sites and method), and per method a top-8 curve with 9 random-8 curves from the same sites. 400 pairs across 64
site sets; the curves add 2 networks (66 in all), 1,274 arms.

**Run** (`--ablation-pairs pairs.json --ablation-out Insight/pairs-map4 --ablation-reference-corpus 20260704-215145-op24Gp
--ablation-chunk-positions 8192`): 12,073 s (3 h 21 min), exit 0, 1,274 passes, peak RSS 2.90 GB, 1,340 records
(3,512,164,120 B). Every one of the 66 networks passed its own intact check (0 puzzles differ from production, max
|ΔNLL| 1.5e-5; intact 50,113 solved on each). No `[GPU-SLOW]` or fault line in its log or either trainer's; no watcher
stop. Products: `interactions.jsonl`, `curves.jsonl`, `summary.json` in the run folder (copies in `phase4/pairs-results/`).

Interactions on the evaluation half (45,122 puzzles; I = Δ_AB − Δ_A − Δ_B, damage signed so larger is worse, so I < 0
means the pair does less damage together than its parts):

| Method | Kind | Pairs | Median single damage (Δ NLL) | Mean I (NLL) | Median I (NLL) | Median \|I\| (NLL) | Mean I (margin) | Above / below their nulls' 95th / 5th percentile (NLL) |
|---|---|---|---|---|---|---|---|---|
| mean | anticorrelated | 33 | 0.2555 | -0.0013 | -0.0160 | 0.0166 | +0.0073 | 3 / 26 of 33 |
| mean | correlated | 34 | 0.2663 | -0.2153 | -0.1994 | 0.2037 | -0.1146 | 5 / 29 of 34 |
| mean | null | 100 | 0.0084 | +0.0002 | +0.0000 | 0.0003 | +0.0002 | — |
| mean | unrelated | 33 | 0.2003 | +0.0086 | +0.0028 | 0.0073 | +0.0003 | 18 / 12 of 33 |
| zero | anticorrelated | 33 | 0.5180 | -0.0556 | -0.0610 | 0.0647 | +0.0020 | 6 / 26 of 33 |
| zero | correlated | 34 | 0.4903 | -1.7401 | -0.3395 | 0.3533 | -0.2559 | 5 / 29 of 34 |
| zero | null | 100 | 0.0026 | -0.0035 | +0.0003 | 0.0015 | +0.0007 | — |
| zero | unrelated | 33 | 0.3614 | -0.0683 | +0.0167 | 0.1304 | +0.0011 | 16 / 14 of 33 |

Solve bits against independence per category (pooled over each kind's pairs: puzzles the intact pass solved that A+B
loses, observed, against 1 − (1 − p_A)(1 − p_B)):

| Method | Kind | Lost under A+B | Expected (independence) | Observed / expected |
|---|---|---|---|---|
| mean | anticorrelated | 221,395 | 237,614 | 0.932 |
| mean | correlated | 163,343 | 248,355 | 0.658 |
| mean | null | 171,565 | 198,344 | 0.865 |
| mean | unrelated | 237,076 | 255,818 | 0.927 |
| zero | anticorrelated | 332,960 | 352,212 | 0.945 |
| zero | correlated | 406,519 | 474,012 | 0.858 |
| zero | null | 257,491 | 294,694 | 0.874 |
| zero | unrelated | 484,094 | 500,350 | 0.968 |

Findings:

- **Selection-half similarity predicts held-out interaction.** Among the costliest units (similar single damage across
  the three kinds), correlated pairs interact far more than unrelated or anticorrelated ones on the evaluation half:
  median |I| 0.353 vs 0.130 (unrelated) and 0.065 (anticorrelated) under zero ablation, 0.204 vs
  0.007 and 0.017 under mean ablation. The interaction is sub-additive (I < 0): two correlated units share
  their damage, so removing both costs less than the sum. On solve bits correlated pairs lose 0.66 (mean) and 0.86
  (zero) of what independence predicts.
- The largest interactions are among block 1's state channels (zero ablation): `block1.state.ch015` + `.ch021`
  I = −9.02 ± 0.02 nats (frozen-margin I −1.42), each alone costing 9-12 nats.
- **Cumulative curves.** Zero ablation saturates at once: the costliest unit alone (`block1.state.ch015`) costs 53.2
  points of solve rate and seven more change nothing (−52.8 at k = 8). Random units from the same sites cost 0.2-6.4
  points on average (k = 1…8). Mean ablation accumulates: −12.7 points at k = 1, −33.0 at k = 8, against −1.5 … −4.3
  for random units.

Limits:

- **The nulls are matched by site set and method (the plan's rule), not by effect size.** Random units are mostly weak
  (median single damage 0.003-0.008 nats against 0.20-0.52 for the chosen units), so nearly any chosen pair sits outside
  its nulls; the comparison among the three chosen kinds (matched in cost) is the informative one.
- 73 pairs have evaluation puzzles where some arm's NLL sits at the probe's floor (1e-8): 108,236 puzzle-pairs in all,
  at most 14,968 in one pair; their NLL interaction is computed on the rest (decision 9), the margin interaction on all.

### B3 — dose-response on puzzles and ordinary positions (`phase4/run_b3.sh`, DCM-3023, GPU)

Per checkpoint (762,000, 772,000, 782,000: the same point of three consecutive 10,000-step LR cycles), one
`--ablation-affine` run (`phase4/b3-settings.json`: 4 units × 12 settings, b = β·μ with μ the unit's reference mean
per square over the reference sample) into `Insight/b3-affine/DCM-3023-27318c28/step<N>/`, then one
`--eval-corpus 20261108-100629-lahw9i --eval-games 1000` (107,141 held-out positions) with all 48 arms
(`--eval-affine … --eval-affine-means <that run>`). Affine runs 477-503 s, corpus evaluations 328-359 s, all exit 0, no
`[GPU-SLOW]` or fault line, no watcher stop. Products in `phase4/b3/` (`summary-…-step<N>.jsonl`, `eval-…-step<N>.jsonl`,
`table.md` with every setting, `compact.md`).

Checks (V-B3, V-F4a on data): every affine network's intact pass equals production (0 puzzles differ, 0 max |ΔNLL|);
the g 1, b 0 arm equals the plain corpus line exactly (policy NLL and value CE to the last digit, all 12 unit ×
checkpoint pairs); at 782,000 the g 0, b 0 and g 0, b 1 arms solve exactly as many puzzles as map 4's zero and mean
records of the same unit (all 8), and the g 0, b 1 record of `block1.branch.ch011` is byte-identical to the pilot
ladder's at chunk 512.

Δ solve rate on the large set (points) / Δ policy NLL on held-out positions (nats), against each checkpoint's intact
network ("h" is the remove-the-offset equation x − h·μ; "toward μ" is g·x + (1 − g)·μ):

| Step | Unit | zero: puzzles / corpus | mean (g 0): puzzles / corpus | g 0.5 toward μ: puzzles / corpus | h 0.5: puzzles / corpus | h 1: puzzles / corpus | h 1.25: puzzles / corpus |
|---|---|---|---|---|---|---|---|
| 762,000 | block1.branch.ch011 | +5.27 / +0.072 | -0.05 / +0.007 | -0.15 / +0.002 | +1.91 / +0.012 | +4.81 / +0.090 | +5.98 / +0.186 |
| 762,000 | block0.mid.ch113 | +4.78 / +0.022 | -0.95 / +0.005 | -0.51 / +0.001 | +2.81 / +0.004 | +4.84 / +0.020 | +5.69 / +0.035 |
| 762,000 | block1.state.ch034 | +3.07 / +0.254 | -4.93 / +0.011 | -3.31 / +0.005 | +4.67 / +0.058 | +5.68 / +0.345 | +3.78 / +0.533 |
| 762,000 | block1.state.ch118 | +4.50 / +0.509 | -0.86 / +0.001 | -0.58 / -0.000 | +4.71 / +0.085 | +3.45 / +0.517 | -1.53 / +0.785 |
| 772,000 | block1.branch.ch011 | +5.20 / +0.071 | -0.04 / +0.007 | -0.15 / +0.002 | +1.93 / +0.011 | +4.69 / +0.083 | +5.92 / +0.172 |
| 772,000 | block0.mid.ch113 | +4.97 / +0.019 | -0.78 / +0.005 | -0.39 / +0.001 | +2.81 / +0.002 | +5.05 / +0.016 | +5.87 / +0.029 |
| 772,000 | block1.state.ch034 | +3.06 / +0.277 | -5.19 / +0.011 | -3.39 / +0.005 | +4.84 / +0.065 | +5.44 / +0.371 | +2.94 / +0.570 |
| 772,000 | block1.state.ch118 | +4.44 / +0.601 | -0.92 / +0.000 | -0.67 / -0.001 | +5.23 / +0.108 | +3.31 / +0.605 | -2.94 / +0.880 |
| 782,000 | block1.branch.ch011 | +5.18 / +0.080 | -0.16 / +0.006 | -0.24 / +0.002 | +1.94 / +0.012 | +4.85 / +0.092 | +5.96 / +0.192 |
| 782,000 | block0.mid.ch113 | +4.72 / +0.024 | -0.83 / +0.005 | -0.28 / +0.001 | +2.67 / +0.005 | +4.77 / +0.023 | +5.46 / +0.039 |
| 782,000 | block1.state.ch034 | +4.27 / +0.295 | -5.21 / +0.009 | -3.31 / +0.004 | +4.82 / +0.066 | +5.78 / +0.403 | +3.80 / +0.633 |
| 782,000 | block1.state.ch118 | +4.27 / +0.527 | -1.04 / +0.001 | -0.68 / -0.000 | +4.85 / +0.089 | +3.24 / +0.532 | -1.91 / +0.802 |

Findings:

- **The four "helpful removals" help puzzles by removing the unit's offset, not its signal.** Removing the offset and
  keeping the variation (h = 1) gains about as much as zero ablation (+3.2 to +5.8 points against +3.1 to +5.3);
  replacing the signal by the mean (g = 0, b = μ) never helps (−0.04 to −5.2). The gain still grows at h = 1.25 for
  `block1.branch.ch011` and `block0.mid.ch113`; it peaks near h = 1 for `block1.state.ch034` and near h = 0.5-0.75
  for `block1.state.ch118` (`table.md`).
- **The same interventions hurt ordinary play.** On held-out positions every gain on puzzles costs policy NLL:
  h = 1 costs +0.016 to +0.605 nats, zero ablation +0.019 to +0.601; the two block-1 state channels cost 0.35-0.88
  nats at h ≥ 1 (top-1 down 9.5 and 10.6 points at h = 1 at 762,000). Mean ablation is nearly free on ordinary
  positions (≤ 0.011 nats). The units are not harmful: their offsets suit ordinary games and mislead on puzzles.
- The picture is the same at all three checkpoints (differences ≤ 1.5 points on puzzles at every setting shown).

### Trainers beside the runs

Step rates (steps/s, `phase2/step_rates.py` on their session logs): R-mxrv (DCM-2701) 0.963 before (17:00-18:40),
0.861 during the pair run (19:50-23:10), 0.836 during B3 (23:11-23:52); file-every-block (DCM-2898) 0.575, 0.546 and
0.524. Recorded, not refused (the owner accepts slowdowns). No `[GPU-ERR]` or `[GPU-INFLIGHT]` line in either
trainer's log over the phase; the watcher never stopped a command (`phase4/gpu-runs.txt` holds every start and end).

### Reproduce

```
DD=…; xcodebuild build-for-testing … -derivedDataPath "$DD"      # at each frozen build's commit above
ditto "$DD/Build/Products/Debug/DrewsChessMachine.app" ~/Library/Application\ Support/DrewsChessMachine/FrozenBuilds/DCM-<build>-<git8>.app
phase4/run_similarity.sh <DCM-3023 app>                         # similarity/{zero,mean}{,.selection}.bin in map 4
<DCM-3019 app>/Contents/MacOS/DrewsChessMachine --ablation-choose-pairs <map4 folder> --ablation-pairs-out phase4/pairs.json
                                                                # from DCM-3017's selection files (Insight/pairs-map4-inputs/)
phase4/run_pilot.sh affine <DCM-3021 app> phase4/pilot-affine-settings.json
phase4/run_pilot.sh pairs  <DCM-3021 app> phase4/pilot-pairs.json
phase4/run_pairs.sh <DCM-3021 app> 8192
phase4/run_b3.sh <DCM-3023 app> 8192
phase4/summarize.py similarity <map4 folder> | pairs <Insight/pairs-map4> | b3 <Insight/b3-affine/DCM-3023-27318c28> phase4 DCM-3023-27318c28
```

Trainer PIDs and logs are inside `phase4/run_gpu.sh`.

### Not done unattended

- Screenshots and on-screen checks of the browser's new views (neighbours in the unit detail, the Similarity tab's
  cluster heat map): the GUI was not launched (phases 1-3 made the same call).
- A cost-matched null for A10 (notes decision 18).
- The full test suite.

## Phase 5 — activation statistics, statistics per unit, feature cards (2026-12-15)

Model: R-mxrv 782,000 (`20261201-mxrv-elite-unlik-latest-step782000.safetensors`, model ID `20261210-1628-iEMZ`, bf16).
Data: frozen build DCM-3045-fef5d724 (code `fef5d724`; the validation-only fixes after it, `08223ced` and `4c721c33` (`insight-plan-notes.md`
"Phase 5" third and fourth reviews), change no number below). Decisions and review verdicts: `insight-plan-notes.md` "Phase 5".

### The sample (`--activation-sample`, CPU)

20,000 positions of the held-out elite corpus `20261108-100629-lahw9i` (Lichess October 2026, never trained on), one per
game, games in an order shuffled under seed 20261215, repeats by position skipped; folds by a hash of the game ID:
train 12,122, validation 4,002, test 3,876. 63 s. File (7.3 MB):
`~/Library/Application Support/DrewsChessMachine/Insight/activation-stats/heldout-2026-10-sample-20000.json`, SHA-256
`5ce658a6bfaea0684bd1984ce2e13f92e2a89d391bc12d10a655b190dc7599de`.

### Readback networks against production, and the pilot (`phase5/run_gpu.sh`, the large set, chunk 512)

The plan's one readback rung is 512 positions (one site at 512 is ≤ 16 MB; every site at 512 would be 374 MB).

| Build | Readback | Sites within the intact rule | Puzzles moved | Result |
|---|---|---|---|---|
| DCM-3033 | one network reading all 26 sites (fp32 casts) | — | 806 of 90,378 (max \|ΔNLL\| 0.30) | refused, nothing written |
| DCM-3038 | one network per site (fp32 casts) | 21 of 26, all bit-identical (max \|ΔNLL\| 0) | branch: 591 / 563 / 497 / 376 / 309 | refused |
| DCM-3042 | one network per site, each site in its own dtype | 21 of 26, bit-identical | the same five, the same counts | refused |
| DCM-3045 | as 3042, the five branches allowed by name | 21 of 26 + 5 allowed | the same | written (pilot: 1,024 positions) |

Reading `block<i>.branch` (conv2's output) stops production's fusion of conv2 into the merge, cast or no cast; every
other site, the input planes and value.fc1 included, reads back with production's outputs bit-for-bit. The branch
statistics are kept as the site's values up to bf16 rounding of that tensor (notes decision 3). Pilot (DCM-3045,
1,024 positions): exit 0, 470 s (all but ≈ 20 s of it the 26 production checks), peak RSS 3.2 GB, ≈ 4 s per 512-position
chunk of 26 readbacks plus the Gram products; no `[GPU-SLOW]` or fault line in its log or either trainer's.

### F3 statistics of R-mxrv 782,000 (`phase5/run_phase5.sh`)

859 s (473 s of production checks, then 7.8 s per 512 chunk), peak RSS 2.6 GB, 472 MB on disk
(`Insight/activation-stats/DCM-3045-fef5d724-782000/`: `stats.bin` 467 MB of Float64 blocks, `heaps.json`,
`manifest.json`). Gram matrices: 3,051 columns on 775,808 (position, square) train rows (constant, 24 channel sites,
25 norms, 32 square labels) and 3,156 on position rows. `phase5/stats-782000-summary.txt` holds the tables below in full.

Channels whose sign hardly ever changes (all folds, 20,000 positions × 64 squares):

| Site | Never > 0 | > 0 below 1% | > 0 above 99% |
|---|---|---|---|
| block0.state | 5 | 19 | 16 |
| block1.state | 1 | 30 | 20 |
| block2.state | 0 | 28 | 20 |
| block3.state | 0 | 20 | 14 |
| block4.state | 0 | 0 | 1 |
| every preact, mid, stem, tower, head site | 0 | 0 | 0 |

Debiased linear CKA between residual-stream states (train fold; 1 is identical up to rotation and scale):

| | stem | block0 | block1 | block2 | block3 | block4 | tower |
|---|---|---|---|---|---|---|---|
| block0.state | 0.776 | 1 | 0.904 | 0.820 | 0.583 | 0.632 | 0.649 |
| block1.state | 0.700 | 0.904 | 1 | 0.906 | 0.690 | 0.692 | 0.685 |
| block2.state | 0.597 | 0.820 | 0.906 | 1 | 0.740 | 0.748 | 0.727 |
| block3.state | 0.574 | 0.583 | 0.690 | 0.740 | 1 | 0.787 | 0.716 |
| block4.state | 0.543 | 0.632 | 0.692 | 0.748 | 0.787 | 1 | 0.944 |

What the numbers say:
- **Blocks 1 and 2 change the stream little; block 3 changes it most.** Adjacent states 0→1 and 1→2 have CKA 0.90 and
  0.91; block 3's state is 0.74 to block 2's, the largest step, then block 4 (0.79 to block 3) and block 0 (0.78 to
  the stem).
- **The early stream carries many near-constant-sign channels** (14-30 per state at each end), which block 4 removes:
  its state has none below 1% and one above 99%, and the tower is 0.944 to it.
- value.conv is far from every trunk site (CKA ≤ 0.35): the value head re-describes the board rather than reading
  one block's representation.

### R7 on map 4 (`--ablation-analysis … --ablation-product stats`)

Replay check of all 26 sites first (intact + three stored zero passes each, 104 passes: every one 0 puzzles moved,
max |ΔNLL| 0), then the 26 per-site checks (as above), then statistics over map 4's regenerated reference sample
(16,384 positions of `20260704-215145-op24Gp`, positions digest `024089fcb216…`): 1,488 s, peak RSS 3.3 GB;
`analysis/stats/` holds 26 site files and the manifest. `phase5/r7-map4-summary.txt`: per site, the unit with the
largest |mean| / std.

**The costliest zero ablations are mostly constant offsets, not features.** Of the 32 units whose zero ablation costs
more than 10,000 puzzles (net lost − gained), 26 have |mean| / std > 2 (311 of the 3,119 units with any spread do). They are residual
stream channels with a large steady negative value, and mean ablation of the same channels costs almost nothing:

| Unit | Zero: net lost | Mean: net lost | Mean | Std | \|mean\| / std |
|---|---|---|---|---|---|
| block1.state.ch015 | 48,407 | −57 | −3.260 | 0.440 | 7.4 |
| block1.state.ch021 | 48,199 | −225 | −2.877 | 0.253 | 11.4 |
| block1.state.ch042 | 47,234 | 343 | −2.263 | 0.251 | 9.0 |
| block1.state.ch072 | 45,766 | 36 | −2.652 | 0.337 | 7.9 |
| block1.branch.ch021 | 45,652 | −286 | −1.838 | 0.678 | 2.7 |
| block1.state.ch030 | 44,931 | 4,333 | −1.095 | 0.227 | 4.8 |
| block0.state.ch103 | 44,732 | −287 | −1.277 | 0.294 | 4.3 |
| block2.state.ch019 | 43,739 | 93 | −1.710 | 0.268 | 6.4 |

(map 4's intact pass solves 50,113 of 90,378; zero-ablating `block1.state.ch021` loses 48,901 of them, ΔNLL +12.4.)
Channel 21 is the same kind of channel in blocks 0-3 (|mean| / std 8.1-11.4). Zeroing a channel that sits near −3
on every square shifts the following LayerNorm's mean and variance for the whole board, so its cost measures that
shift, not what the channel encodes; the map's mean method is the reading of these units. Across all 3,096 units with
both methods the rank correlation of |mean| / std with (zero cost − mean cost) is 0.007: the effect sits entirely in
the tail of large offsets.

### A5 quiet matches (`--activation-stats … --quiet-matches <site> --ablation-run <map 4>`)

| Site | Channels | Cards | Exact 3×3 match | No match | Median Hamming | Top values re-read |
|---|---|---|---|---|---|---|
| block0.state | 128 | 4,096 | 1,051 | 0 | 1 of 9 squares | identical (difference 0) |
| block2.state | 128 | 4,096 | 1,670 | 0 | 1 of 9 squares | identical (difference 0) |

119 s and 141 s (a production check of the site, the replayed pass, 20 s of matching). Every top board has a quiet
partner from another game below the channel's median at the same square; a third (block 0) to two fifths (block 2)
share the whole 3×3 neighbourhood, so what lifts those boards to the top lies outside it. Written to map 4's
`analysis/stats/` and shown in the browser's feature card.

### Trainers beside the runs

R-mxrv (DCM-2701) 0.973 steps/s before (00:00-00:30), 0.893 during the data runs (01:16-02:00); file-every-block
(DCM-2898) 0.569 and 0.554. No `[GPU-ERR]`, `[GPU-INFLIGHT]` or fault line in either trainer's log; no `[GPU-SLOW]` in
any analysis command's log; the watcher never stopped a command (`phase5/gpu-runs.txt`).

### Reproduce

```
DD=…; xcodebuild build-for-testing … -derivedDataPath "$DD"            # at fef5d724
ditto "$DD/Build/Products/Debug/DrewsChessMachine.app" ~/Library/Application\ Support/DrewsChessMachine/FrozenBuilds/DCM-3045-fef5d724.app
<app>/Contents/MacOS/DrewsChessMachine --activation-sample 20261108-100629-lahw9i --activation-count 20000 \
    --activation-seed 20261215 --activation-out <Insight/activation-stats/heldout-2026-10-sample-20000.json>
phase5/run_phase5.sh <DCM-3045 app>                                    # F3 statistics, map 4's R7 product, quiet matches
phase5/summarize.py stats <Insight/activation-stats/DCM-3045-fef5d724-782000> | r7 <map 4> | quiet <map 4>
```

The pilots: `--activation-sample … --activation-count 1024 --activation-seed 1` and one `--activation-stats` run per
build (`phase5/gpu-runs.txt`). Trainer PIDs and logs are inside `phase5/run_gpu.sh`.

### Not done unattended

- Screenshots and on-screen checks of the unit detail's statistics rows and the feature card (GUI not launched).
- F3's second pass (A3's probe histograms, phase 7), the optional raw dump, R7 on the puzzle set.
- The full test suite.

## Phase 6 — spatial units (R6) (2026-12-15)

Model: R-mxrv 782,000 (`20261201-mxrv-elite-unlik-latest-step782000.safetensors`, model ID `20261210-1628-iEMZ`, bf16).
Data: frozen build DCM-3057-699af67a (code `699af67a`; the follow-ups `502a9545` and the script fixes after the run change
no number below). Decisions and review verdicts: `insight-plan-notes.md` "Phase 6".

### What a spatial unit is

A spatial unit removes one rank, one file or one square of a site, across every channel (at the input, only the
per-square planes: pieces and en passant; castling, clocks and repetition planes are left whole). Ranks are
mover-relative: rank 1 is the side to move's back rank, rank 8 the opponent's. The encoder flips the board for Black,
so one tensor row is one mover-relative rank for both sides. Squares are named as White sees the mover's board
(`sqe1` = file e of the mover's back rank). Zero fills the cut with 0; mean fills it with the site's per-channel,
per-square mean over the map's reference sample (corpus `20260704-215145-op24Gp`, 16,384 positions, as map 4).
Zero is far out of distribution at the state sites (their values sit well away from 0), so **mean is the reading**;
zero is shown for completeness.

### Pilot ladder (`phase6/run_pilot.sh`, large set, input.rank1 zero + block2.state.rank1 zero and mean)

| Chunk | Wall time | Peak RSS | Intact vs production (both sites) | Results | R-mxrv steps/s before / during | file-every-block |
|---:|---:|---:|---|---|---|---|
| 512 | 131 s | 2.5 GB | 0 puzzles differ | −7,159 / −14,030 / −3,396 | 0.953 / 0.932 | 0.571 / 0.579 |
| 1,024 | 130 s | 2.4 GB | 0 | same | 0.960 / 0.909 | 0.572 / 0.561 |
| 2,048 | 136 s | 2.6 GB | 0 | same | 0.956 / 0.902 | 0.572 / 0.560 |
| 4,096 | 126 s | 2.7 GB | 0 | same | 0.955 / 0.924 | 0.573 / 0.566 |
| 8,192 | 140 s | 2.9 GB | 0 | same | 0.951 / 0.857 | 0.573 / 0.531 |

No `[GPU-SLOW]`, fault or watcher stop on any rung; 8,192 approved. A large-set pass took 10-12 s (12 submissions of
8,192; session-log timestamps), not the plan's 3.5 s. Each rung's numbers are identical at every chunk.

### Maps (`phase6/run_r6.sh`)

| Map (`~/Library/Application Support/DrewsChessMachine/Ablation/`) | Set | Units | Passes | Time | Peak RSS | On disk |
|---|---|---|---:|---:|---:|---:|
| map5-782k-spatial-block2-wide | wide (4,435) | block2.state's 80 | 160 | 197 s | 1.9 GB | 32 MB |
| map6-782k-spatial-large | large (90,378) | `spatial`: 24 sites × 80 × zero + mean, input 80 zero | 3,920 | 45,711 s (12.7 h) | 2.9 GB | 9.9 GB |

All 25 sites' intact passes equal production exactly (0 puzzles differ). No fault, slow buffer or stop. Trainers during
the large map: R-mxrv 0.931 → 0.837 steps/s, file-every-block 0.567 → 0.538. Per-site tables of every rank and file and
the costliest square: `phase6/r6-large-spatial.md` (and `.json`, which also has every square and the side split);
the wide map: `phase6/r6-wide-block2-state.md`.

### Findings (mean ablation unless stated; intact solves 50,113 of 90,378)

- **White and Black agree.** For every rank the change in solve rate on White-to-move and Black-to-move puzzles agrees to
  within about half a point (stem rank 6: −23.6 % / −22.8 %; block2.state rank 5: −19.7 % / −19.2 %). A rank named in
  absolute terms would have mirrored; the mover-relative frame is the network's own.
- **Where the network looks moves with depth.** Early sites cost most on the opponent's half: stem ranks 5-7 (−18,451 to
  −20,982), block1's mid / branch rank 7 (−16,514 / −16,037), worst squares f6 / f7. By block4, the tower and the policy
  input, the costliest ranks are 3-5 (−6,115 to −6,937) and the worst square is f3 (−1,734) — the side to move's own
  half, where its pieces are.
- **Centre files dominate everywhere:** the costliest of files d-f costs about two to four times file a at every site
  (tower: d −6,672, a −2,202, h −3,616; stem: f −18,309, a −5,145).
- **The mover's back rank is nearly free early.** At block 0-2's preact, mid and branch, removing rank 1 changes solves by
  −850 to +863 (several gain a few hundred puzzles); at the state sites it costs about 3,400 (the stream carries it on).
- **block4.state, tower and policy.pre are one picture** (every rank and file within a few puzzles): the tower-end norm
  and the policy head's input keep the spatial layout of the last state unchanged.
- **value.conv: 0 everywhere.** Puzzle solving reads the policy head only; the value head's convolution cannot change it.
  (Its value change is in each pass's summary.)
- **Zero ablation at the state sites is a different measurement.** block1.state zero costs 29,294-47,488 for any single
  rank (mean: 3,318-20,156), and block0.state zero costs 34,837-43,928 for any single file but 5,119-28,722 for a rank
  (mean: files 3,688-15,606, ranks 3,518-19,932). The file / rank asymmetry under zero at block0.state is not explained
  here (left for the owner); mean shows none.

### Reproduce

```
DD=<scratch derived data>; xcodebuild build-for-testing … -derivedDataPath "$DD"   # code 699af67a
ditto "$DD/Build/Products/Debug/DrewsChessMachine.app" ~/Library/Application\ Support/DrewsChessMachine/FrozenBuilds/DCM-3057-699af67a.app
phase6/run_pilot.sh <DCM-3057 app>          # ladder 512 … 8,192, writes approved-chunk-<build>.txt
phase6/run_r6.sh <DCM-3057 app> both        # map5 (wide, block2.state), map6 (large, `spatial`)
phase6/summarize_r6.py <Ablation/map6-782k-spatial-large> phase6/r6-large-spatial.json phase6/r6-large-spatial.md
phase6/step_rates.py r6                     # trainers' steps/s around each command
```

### Not done unattended

- The browser's Board tab screenshot and on-screen checks (GUI not launched, as in phases 1-5).
- Channel × rank / file units (on request only; 2,048 units per 128-channel site).
- `--ablation-index` of maps 5 and 6 (needed by the browser's puzzle filter), the HTML report of map 6.
- The full test suite.

## Phase 7 — concept probes, logit lens, representation similarity, negative-advantage audit (2026-12-15/16)

**Builds.** Code `84ca1bab`, review fixes `de03c390`, `b470d873`, `a8c73eb9`, `66103981` (reader only, after the last run); frozen `DCM-3065-84ca1bab` (lens
ladder), `DCM-3072-de03c390` (a first 782,000 probe run, superseded), `DCM-3076-b470d873` (twin statistics and probes,
782,000 probes, paired passes, lenses, a first B6 run), `DCM-3079-a8c73eb9` (B6, identical to DCM-3076's to 1e-15).
Every GPU command ran under `phase7/run_gpu.sh` (watcher and stop rules) beside the live trainers and the Lichess bot,
none touched; no fault, slow buffer or watcher stop on any command (`phase7/gpu-runs.txt`). R-mxrv finished its
1,000,000 steps overnight; the last B6 run watched file-every-block alone. Trainer rates around each command:
`phase7/step-rates.txt` (R-mxrv 0.88-0.96 steps/s before, 0.80-0.97 during, except one 95 s lens interval at 0.63;
file-every-block 0.54-0.59 throughout).

### Phase 6's open items

`--ablation-index` of map5 (161 records, 0.2 s) and map6 (3,945 records, 44,570,610 B of rows, 155 s; DCM-3057), so
the browser's filter works on both; map 6's report: `phase7/report-map6/` (`scripts/dcm_ablation_report.py`).

### Pilot ladder (the lens network, the one new graph; large set, 10 lenses + production per rung, DCM-3065)

| Chunk | Wall time | Peak RSS | Results | R-mxrv steps/s before / during | file-every-block |
|---:|---:|---:|---|---|---|
| 512 | 218 s | 1.0 GB | raw block 4 = production (50,113, 0 differ) | 0.954 / 0.802 | 0.559 / 0.594 |
| 1,024 | 226 s | 1.1 GB | identical | 0.936 / 0.868 | 0.562 / 0.556 |
| 2,048 | 237 s | 1.1 GB | identical | 0.932 / 0.866 | 0.565 / 0.553 |
| 4,096 | 256 s | 1.1 GB | identical | 0.917 / 0.843 | 0.564 / 0.558 |
| 8,192 | 251 s | 1.4 GB | identical | 0.895 / 0.886 | 0.561 / 0.553 |

8,192 approved. Every other command reused a piloted graph (per-site readback networks at 512, production inference,
the trainer's own forward executables; B6 ran one batch first).

### A3 concept probes (`phase7/probes.md`; data `Insight/concept-probes/DCM-3076-b470d873-{782000,twin-step0}/`)

Held-out sample (20,000 positions, phase 5), test fold 3,876 positions. Each fold's Gram matrix replayed F3's
statistics bit for bit (max relative difference 0 on all 26 sites). The untrained twin (R-mxrv's start model) needed
`block0.branch` allowed by name (118 of 90,378 puzzles; the other branch sites were within tolerance), as phase 5's
trained statistics did for all five branch sites.

Selected test AUROC, probe / control task / untrained twin:

| site | opponent attacked-by (prev. 0.50) | mover king ring attacked (0.018) | opponent hanging (0.004) | checker (0.001) |
|---|---|---|---|---|
| input | 0.696 / 0.680 / 0.696 | 0.700 / 0.647 / 0.700 | 0.940 / 0.936 / 0.940 | 0.971 / 0.974 / 0.971 |
| stem | 0.952 / 0.793 / 0.871 | 0.973 / 0.793 / 0.929 | 0.981 / 0.959 / 0.919 | 0.985 / 0.975 / 0.946 |
| block1.state | 0.995 / 0.791 / 0.832 | 0.994 / 0.789 / 0.904 | 0.996 / 0.959 / 0.857 | 0.995 / 0.975 / 0.897 |
| block4.state | 0.940 / 0.785 / 0.802 | 0.979 / 0.782 / 0.864 | 0.996 / 0.930 / 0.780 | 0.999 / 0.960 / 0.844 |
| policy.pre | 0.868 / 0.763 / 0.771 | 0.919 / 0.762 / 0.830 | 0.970 / 0.868 / 0.711 | 0.995 / 0.894 / 0.789 |

Position labels, test R² (in check: AUROC), probe / twin: in check: input 0.762, block1.state 0.965 / 0.794, block2.state
onward 1.000 / 0.79; material balance: input 1.000, block1.state 0.947 / 0.259, block4.state 0.877 / 0.109,
policy.pre 0.769 / 0.071; legal moves: input 0.491, block2.state 0.881 / 0.527, block4.state 0.882 / 0.485.

- **The control task is the yardstick, not chance.** Square labels are so tied to the piece on the square that a probe
  of the control (values permuted within square and piece) already reaches AUROC 0.76-0.98; selectivity is what moves.
  At the input it is near 0 for everything (the planes hold the pieces, not the relations); by block1.state it is
  0.2 for attacked squares and king-ring pressure and 0.02-0.04 for pins and hanging pieces.
- **Relations are built in blocks 0-1 and partly given up later.** Attacked squares peak at block1.state (0.995) and
  fall to 0.940 at block4.state and 0.868 at policy.pre; king-ring pressure the same way. Checking pieces and pins stay
  near 0.997 to the last block.
- **"In check" is exact from block 2 on** (AUROC 1.000), and material, linear in the planes, is kept less and less
  linearly through the tower (R² 1.000 → 0.877 → 0.769 at the policy head's input).
- **Training made the difference.** The untrained twin's probes are well below the trained ones everywhere after the
  stem (its input row is the same planes), so the trained network's relational features are learned, not an artefact
  of random convolutions.

### A4 logit and tuned lens (`phase7/lens.md`; records `Insight/logit-lens/DCM-3076-b470d873-*/`)

Large set, per block: solved, rank-1 share, median rank of the accepted move.

| checkpoint | lens | block 0 | block 1 | block 2 | block 3 | block 4 = production |
|---|---|---|---|---|---|---|
| 100,000 | raw | 5,179 (0.057, 15) | 6,718 (0.074, 14) | 8,398 (0.093, 13) | 11,297 (0.125, 11) | 36,862 (0.408, 2) |
| 400,000 | raw | 4,623 (0.051, 16) | 6,640 (0.073, 15) | 8,898 (0.098, 16) | 9,933 (0.110, 13) | 46,688 (0.517, 1) |
| 700,000 | raw | 4,020 (0.044, 17) | 4,860 (0.054, 16) | 9,896 (0.109, 16) | 10,538 (0.117, 13) | 49,794 (0.551, 1) |
| 772,000 | tuned | 8,817 (0.098, 15) | 12,631 (0.140, 13) | 17,138 (0.190, 9) | 25,557 (0.283, 4) | 49,498 (0.548, 1) |
| 782,000 | raw | 4,080 (0.045, 17) | 4,754 (0.053, 16) | 9,797 (0.108, 16) | 10,284 (0.114, 13) | 50,113 (0.554, 1) |
| 782,000 | tuned | 8,662 (0.096, 15) | 12,720 (0.141, 13) | 17,951 (0.199, 8) | 25,685 (0.284, 4) | 50,114 (0.554, 1) |

The raw lens at the last block equals production at every checkpoint (0 puzzles, 0 NLL difference). Tuned fits
(validation R² of the map onto block 4's state at 782,000): 0.606, 0.600, 0.629, 0.743.

- **The answer is made in the last block.** Read through the production tail, blocks 0-3 solve 4-11 % of puzzles; the
  last block takes it to 55 %. Even the tuned lens, which first maps a block onto the last block's coordinates, has the
  median accepted move at rank 4 after block 3.
- **Training moved the gain into block 4, not earlier.** From 100,000 to 782,000 production solves rose 36,862 → 50,113,
  while the raw lens at blocks 0-3 stayed flat or fell (block 3: 11,297 → 10,284).
- **Themes** (tuned lens, 782,000): pawn endgames reach median rank 1 at block 2, promotion and advanced pawns at block 3;
  mate in 1, back-rank mate, fork, pin, skewer, hanging piece, opening and middlegame only at block 4; sacrifice, kingside
  attack, deflection, discovered attack, mate in 2 and intermezzo stay at median rank 2-3 even after it.

### A8 representation similarity (`phase7/similarity.md`, `phase7/similarity-*.json`)

- **Within 782,000** (debiased linear CKA, (position, square) rows): consecutive states are similar (block0→1 0.904,
  block1→2 0.906), block 3 is a break (0.740 to block 2), block4.state and the tower are nearly one representation
  (0.945); value.conv resembles nothing upstream (≤ 0.35). In the untrained twin the stream changes smoothly instead
  (0.89-0.94 between neighbouring states, stem to input 0.79 against the trained 0.32).
- **Across one LR cycle (732k → 782k, five pairs 10,000 steps apart):** the trunk keeps its coordinates. CKA 0.987-0.999
  at every trunk site, median diagonal test r 0.966-0.996, and every one of the 128 channels at every trunk site is
  matched to itself (Hungarian on train, accepted at test r ≥ 0.5); value.fc1 is the least stable (CKA 0.93-0.97,
  125-128 matched).
- **Against the untrained start model:** CKA 0.42 at the stem falling to 0.13-0.16 at block4.state, the tower and
  value.fc1; 36 stem channels keep their identity, 2 in block0.state, none deeper.

### B6 negative-advantage audit (`phase7/negadv.md`; data `Insight/negadv-audit/DCM-3079-a8c73eb9-782000/`)

R-mxrv's 782,000 trainer snapshot restored into the command's own trainer (file and trainer state unchanged after,
checked), 4 batches of 4,096 drawn from the elite corpus with the run's sampler settings.

- **The unlikelihood branch carries 27.8 % of the summed per-sample gradient norm at the logits.** 8,127 of 16,384
  samples (49.6 %) have a negative advantage and are pushed down; mean normalized advantage −0.91, mean probability of
  the pushed-down move 0.25.
- **What is pushed down is mostly the move the network goes on to prefer, and sound.** Each later checkpoint (800k,
  850k, 900k, 950k, 980k) ranks the pushed-down move first in 4,042-4,138 cases (≈ 50 %); 5,034 (62 %) are played by at
  least one of them, and of those Stockfish (depth 14) finds 4,407 (87.5 %) within 50 cp of its best move. Captures
  (1,705) and quiet moves (5,958) dominate; captures are played later more often (82 % vs 55 %).
- Read with care: the positions come from the game record, so the "pushed-down" moves are moves strong players made in
  games they went on to lose or draw; the audit shows the branch is not pushing on blunders, not that it harms.

### Reproduce

```
DD=<scratch derived data>; xcodebuild build-for-testing … -derivedDataPath "$DD"   # code a8c73eb9 (or the build named per row)
ditto "$DD/Build/Products/Debug/DrewsChessMachine.app" ~/Library/Application\ Support/DrewsChessMachine/FrozenBuilds/DCM-<N>-<git8>.app
phase7/run_index.sh <DCM-3057 app>                       # maps 5-6 index
scripts/dcm_ablation_report.py <Ablation/map6-782k-spatial-large> --out phase7/report-map6
phase7/run_p7.sh <app> ladder                            # lens ladder 512 … 8,192
TWIN_ALLOW="--activation-allow-readback-difference block0.branch" phase7/run_p7.sh <app> twin probes pairs lenses negadv
<app>/Contents/MacOS/DrewsChessMachine --representation-similarity <statistics or pair folder> --similarity-out <file>
phase7/summarize_p7.py ~/Library/Application\ Support/DrewsChessMachine/Insight DCM-3076-b470d873 DCM-3079-a8c73eb9
phase7/step_rates.py > phase7/step-rates.txt
```

### Not done unattended

- The full test suite.
- An end-to-end test of `--concept-probes` on a written fixture and of `--negadv-audit` on a saved snapshot (both
  check their inputs and isolation at run time).

## Phase 8 — activation injection, propagation, activation patching (2026-12-16)

**Builds.** Code `efdadc7a`, review and redesign fixes `1ff69369`, `2bcdea2e`, `32925b17`, `f2c1a481`, `71ab9bf1`,
`ab0f73a1`, `b3d7ca81` (and a browser caption fix after the last run); frozen `DCM-3102-32925b17` (injection pilot
ladder), `DCM-3107-ab0f73a1` (A9), `DCM-3111-b3d7ca81` (R8). Superseded rungs and runs: DCM-3090 / 3093 (self-patch
failed, see below), 3098 (a flawed pilot control, stopped), 3105 (a propagation rung measured with two compiled
graphs), 3107's R8 (no per-unit floor; same numbers as 3111's). Every GPU command ran under `phase8/run_gpu.sh` beside
file-every-block (R-mxrv had finished) and the Lichess bot, none touched; no fault, slow buffer or watcher stop
(`phase8/gpu-runs.txt`). file-every-block ran 0.77-1.02 steps/s during the commands against 0.90-1.01 before
(`phase8/step-rates.txt`). Decisions and the six review rounds: `documentation/plans-active/insight-plan-notes.md` "Phase 8".

### What the three tools measure

- **F4b injection.** An injection network replaces a site's tensor with another position's (a per-position fill,
  `[B, C, 8, 8]`) where a keep mask is 0. Donor values are read from the same injection network's own intact pass.
- **R8 propagation.** For every recorded pass of map 4 (6,227 passes over 26 sites), how removing the unit changes every
  site downstream of it in the dataflow graph: per downstream unit the mean |Δ| over (position, square) rows of 1,024
  category-stratified puzzles, against the same network's own intact tensors, relative to the unit's reference σ (R7
  statistics). One network per ablated site.
- **A9 patching.** Pairs of a solved large-set puzzle P and a legal one-piece removal Q that flips the decision. Q runs
  with P's block-k activations put in on the whole board, on each single square, and on the removed square's
  convolutional receptive field; the measure is the fraction of the frozen logit margin (accepted moves vs Q's rival)
  restored, (m(patched) − m(Q)) / (m(P) − m(Q)). Each patch also runs with an unrelated donor (another pair's P).

### Two bf16 effects found on the way (both now part of the method)

- **Putting a tensor back is not the identity.** On R-mxrv, feeding block 2's own read-back state through the
  injection select moves 455 of 90,378 large-set puzzles (max 0.41 logit), at every chunk size, while the intact pass
  equals production on all of them. The read tensor is bit-identical across passes (`phase8/rounding-diagnostic.txt`);
  it is the bf16 rounding of a value the intact graph keeps unrounded inside fused kernels. So every A9 pass carries the
  whole site through the fill (the recipient's own values, the donor's on the patched squares), the baselines are
  self-patches, and the self-patch's difference from intact is reported as the rounding effect. The full-patch
  positive control is then exact: 0 difference at every rung and block.
- **R8's floor.** A propagation pass that keeps every unit reads up to 0.0126 mean |Δ| against its own intact tensors.
  Deterministic (two kept passes agree bit for bit, against either of two intact buffers; `phase8/null-floor-diagnostic.txt`),
  0 at convolution outputs (`mid`, `branch`), non-zero at BN + activation and layer-norm outputs (`preact`, `state`):
  where the subtraction fuses into the producer's epilogue, x is compared unrounded against the bf16-rounded intact
  tensor. Each unit's floor is stored; a change counts as resolved only above twice it.

### Pilot ladder (injection network at block 2, large set, DCM-3102)

| Chunk | Wall time | Peak RSS | Intact vs production | Rounding effect (solve diff, max Δ) | Positive control (solve diff, max Δ) |
|---:|---:|---:|---|---|---|
| 512 | 422 s | 1.0 GB | 0 of 90,378 | 455, 0.411 | 0, 0 |
| 1,024 | 472 s | 1.1 GB | 0 | 455, 0.411 | 0, 0 |
| 2,048 | 426 s | 1.4 GB | 0 | 455, 0.411 | 0, 0 |
| 4,096 | 456 s | 1.9 GB | 0 | 455, 0.411 | 0, 0 |
| 8,192 | 461 s | 2.7 GB | 0 | 455, 0.411 | 0, 0 |

8,192 approved for A9. The propagation network ran 512 and 1,024 (the sample's size and R8's chunk: all of a stem
network's downstream intact tensors at 1,024 positions are inside the 512 MB readback bound): both clean.

### R8 on map 4 (`map4-782k-large/analysis/propagation/`, DCM-3111; `phase8/r8-summary.md`)

Map 4's means were regenerated first (`--ablation-product means`): replay accepted on every site, regenerated means equal
to the legacy arrays to the bit. Every propagation network that reads many downstream tensors moves 4-12 of the 1,024
sample puzzles against production (the same fusion effect as phase 5's all-site readback), inside the bounded by-name
allowance (≤ 1.31 %) and recorded per file.

| Ablated site | Passes | Downstream sites | Network vs production | Null-pass floor | Median relative L2 at the next site (zero / mean) | Resolved at the next site | Largest relative L2 at the tower (unit) |
|---|---:|---:|---|---:|---|---:|---|
| block0.branch | 258 | 21 | 11 of 1024 (allowed) | 0.0118 | block0.state: 0.039 / 0.018 | 84 % | tower: 0.799 (block0.branch.zero) |
| block0.mid | 256 | 22 | 8 of 1024 (allowed) | 0.0119 | block0.branch: 0.027 / 0.022 | 100 % | tower: 0.124 (block0.mid.ch113.zero) |
| block0.preact | 256 | 23 | 8 of 1024 (allowed) | 0.0119 | block0.mid: 0.062 / 0.051 | 100 % | tower: 0.128 (block0.preact.ch116.zero) |
| block0.state | 256 | 20 | 6 of 1024 (allowed) | 0.0106 | block1.preact: 0.113 / 0.079 | 1 % | tower: 0.983 (block0.state.ch103.zero) |
| block1.branch | 258 | 17 | 8 of 1024 (allowed) | 0.0106 | block1.state: 0.025 / 0.018 | 77 % | tower: 1.033 (block1.branch.ch021.zero) |
| block1.mid | 256 | 18 | 6 of 1024 (allowed) | 0.0106 | block1.branch: 0.041 / 0.037 | 100 % | tower: 0.228 (block1.mid.ch049.zero) |
| block1.preact | 256 | 19 | 6 of 1024 (allowed) | 0.0106 | block1.mid: 0.073 / 0.066 | 100 % | tower: 0.116 (block1.preact.ch096.zero) |
| block1.state | 256 | 16 | 9 of 1024 (allowed) | 0.00703 | block2.preact: 0.121 / 0.083 | 1 % | tower: 1.488 (block1.state.ch015.zero) |
| block2.branch | 258 | 13 | 8 of 1024 (allowed) | 0.00705 | block2.state: 0.025 / 0.018 | 79 % | tower: 0.658 (block2.branch.zero) |
| block2.mid | 256 | 14 | 8 of 1024 (allowed) | 0.00703 | block2.branch: 0.044 / 0.040 | 100 % | tower: 0.097 (block2.mid.ch107.zero) |
| block2.preact | 256 | 15 | 8 of 1024 (allowed) | 0.00703 | block2.mid: 0.074 / 0.069 | 100 % | tower: 0.110 (block2.preact.ch021.mean) |
| block2.state | 256 | 12 | 7 of 1024 (allowed) | 0.00675 | block3.preact: 0.114 / 0.084 | 1 % | tower: 1.075 (block2.state.ch019.zero) |
| block3.branch | 258 | 9 | 8 of 1024 (allowed) | 0.00678 | block3.state: 0.032 / 0.026 | 79 % | tower: 0.723 (block3.branch.zero) |
| block3.mid | 256 | 10 | 6 of 1024 (allowed) | 0.00676 | block3.branch: 0.054 / 0.048 | 100 % | tower: 0.123 (block3.mid.ch022.zero) |
| block3.preact | 256 | 11 | 6 of 1024 (allowed) | 0.00676 | block3.mid: 0.072 / 0.067 | 100 % | tower: 0.148 (block3.preact.ch019.zero) |
| block3.state | 256 | 8 | 10 of 1024 (allowed) | 0.00611 | block4.preact: 0.109 / 0.079 | 1 % | tower: 0.725 (block3.state.ch069.zero) |
| block4.branch | 258 | 5 | 4 of 1024 (allowed) | 0.00608 | block4.state: 0.049 / 0.039 | 94 % | tower: 1.042 (block4.branch.zero) |
| block4.mid | 256 | 6 | 7 of 1024 (allowed) | 0.00608 | block4.branch: 0.047 / 0.039 | 100 % | tower: 0.103 (block4.mid.ch107.zero) |
| block4.preact | 256 | 7 | 7 of 1024 (allowed) | 0.00608 | block4.mid: 0.068 / 0.060 | 100 % | tower: 0.284 (block4.preact.ch090.mean) |
| block4.state | 256 | 4 | 4 of 1024 (allowed) | 0.00262 | tower: 0.090 / 0.069 | 1 % | tower: 0.278 (block4.state.ch002.zero) |
| input | 25 | 25 | 12 of 1024 (allowed) | 0.0126 | stem: 0.161 / — | 72 % | tower: 0.977 (input.plane024.zero) |
| policy.pre | 256 | 0 | not run | — | — | — | — |
| stem | 256 | 24 | 8 of 1024 (allowed) | 0.0118 | block0.preact: 0.091 / 0.074 | 1 % | tower: 0.188 (stem.ch116.zero) |
| tower | 256 | 3 | 0 of 1024 | 0.00114 | policy.pre: 0.095 / 0.077 | 100 % | value.fc1: 0.535 (tower.ch037.zero) |
| value.conv | 48 | 1 | 0 of 1024 | 0 | value.fc1: 0.167 / 0.134 | 100 % | value.fc1: 0.440 (value.conv.ch002.zero) |
| value.fc1 | 256 | 0 | not run | — | — | — | — |

- **The structure shows in "resolved".** Removing one channel of a block's `state` resolves a change in about 1 % of
  the next `preact`'s channels: `preact` is a per-channel BN + activation of `state`, so exactly the removed channel
  moves (1 of 128). A `mid` channel resolves change in every channel of the next site (a convolution mixes them); a
  `branch` channel in 77-94 % of the next `state`'s channels (the merge adds it to one channel and the layer norm
  spreads it).
- **Single channels of the residual stream reach the tower.** The largest single-unit effect at the tower is a state
  channel (block1.state ch015: relative L2 1.49 at the tower; block0.state ch103: 0.98), as large as removing a whole
  block branch (0.66-1.04 for blocks 0, 2, 3, 4). Mid and preact channels stay small at the tower (0.10-0.28).
- **Zero vs mean.** Zero ablation moves the next site more than mean ablation everywhere (median relative L2, e.g.
  0.113 vs 0.079 after block0.state), as expected when the mean is not 0.

### A9 on the large set (`Insight/patching-782000-DCM-3107-ab0f73a1/`, `phase8/a9-summary.*`)

2,048 pairs from 4,096 drawn solved puzzles (58,570 legal removals scored, 8,588 flips); every selected pair's flip held
when the 2,048 pairs were scored together. Removed pieces: pawns 651, rooks 493, queens 383, bishops 319, knights 202. Restore = 1 is
full restoration; "pairs" are those whose flip holds on the block's own baselines.

| Block | Pairs | RF radius | Full matched mean / median | Full unrelated mean / median | Region matched | Region unrelated | Removed square matched / unrelated | Best square matched / unrelated | Best square in region | Full ≥ 0.5 | Rounding effect (solve diff, max Δ) | Positive control (solve diff, max Δ) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2027 | 4 | 1.000 / 1.000 | 0.330 / 0.407 | 0.999 / 1.000 | 0.139 / 0.388 | 0.226 / 0.077 | 0.429 / 7.597 | 2027 | 2027 | 9, 0.325 | 0, 0 |
| 1 | 2023 | 6 | 1.000 / 1.000 | 0.357 / 0.412 | 1.000 / 1.000 | 0.337 / 0.409 | 0.100 / 0.039 | 0.418 / 7.660 | 2023 | 2023 | 9, 0.343 | 0, 0 |
| 2 | 2030 | 8 | 1.000 / 1.000 | 0.325 / 0.407 | 1.000 / 1.000 | 0.325 / 0.407 | 0.048 / 0.024 | 0.476 / 7.693 | 2030 | 2030 | 6, 0.285 | 0, 0 |
| 3 | 2036 | 10 | 1.000 / 1.000 | 0.630 / 0.405 | 1.000 / 1.000 | 0.630 / 0.405 | 0.018 / 0.010 | 0.552 / 8.379 | 2036 | 2036 | 6, 0.243 | 0, 0 |
| 4 | 2034 | 12 | 1.000 / 1.000 | 0.182 / 0.412 | 1.000 / 1.000 | 0.182 / 0.412 | 0.000 / 0.000 | 0.925 / 8.985 | 2034 | 2034 | 3, 0.175 | 0, 0 |

Where each pair's best single-square patch sits (`phase8/a9-best-square.md`):

| Block | Pairs | Accepted move's from | Accepted move's to | Rival's from | Rival's to | Removed square | Other | Median best restore |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2027 | 3 % | 9 % | 1 % | 12 % | 39 % | 35 % | 0.384 |
| 1 | 2023 | 6 % | 19 % | 3 % | 16 % | 15 % | 41 % | 0.359 |
| 2 | 2030 | 7 % | 25 % | 5 % | 16 % | 5 % | 41 % | 0.433 |
| 3 | 2036 | 14 % | 18 % | 8 % | 13 % | 1 % | 46 % | 0.513 |
| 4 | 2034 | 72 % | 0 % | 28 % | 0 % | 0 % | 0 % | 1.000 |

- **The decision moves from the removed square to the move's from-squares.** At block 0 the best single square is the
  removed one for 39 % of pairs; by block 4 it is never the removed square and always the from-square of the accepted
  move (72 %) or of the rival (28 %), where one square restores the whole margin (median 1.000). That is the policy
  head's layout: a move's logit sits at its from-square column (`PolicyEncoding`), so after the last block one square
  carries the decision.
- **The receptive field holds the whole effect.** Patching the removed square's convolutional receptive field (radius 4
  at block 0) restores 0.999 on average already at block 0 (an unrelated donor there: 0.14).
- **The matched donor is specific.** A full patch from an unrelated board restores 0.18-0.63 on average (median about
  0.41): the margin moves, but not to the donor's decision.

### Reproduce

```
DD=<scratch derived data>; xcodebuild build-for-testing … -derivedDataPath "$DD"   # at the commit each build names
ditto "$DD/Build/Products/Debug/DrewsChessMachine.app" ~/Library/Application\ Support/DrewsChessMachine/FrozenBuilds/DCM-<N>-<git8>.app
phase8/run_data.sh <DCM-3102 app> patch-ladder means      # injection ladder 512 … 8,192; map 4 means
phase8/run_data.sh <DCM-3111 app> prop-ladder prop        # R8 (stem at 512, 1,024; then all 26 sites)
phase8/run_data.sh <DCM-3107 app> patch                   # A9
phase8/summarize_p8.py propagation <map4 folder>; phase8/summarize_p8.py patching <A9 folder>; phase8/summarize_p8.py bestsquare <A9 folder>
phase8/step_rates.py > phase8/step-rates.txt
```

### Not done unattended

- The full test suite; the browser's propagation view on screen (screenshot).
- R8 on maps 5-6 (spatial units), and A9 at other checkpoints.
- The R7 σ rounding of nearly constant units (E[x²] − E[x]², phase 5's code) is left for the owner.

## Phase 9 — saliency and the two heads (F5, A6, A7) (2026-12-16)

**Builds.** Code `980c1fa2`, review fixes `477fb254` and `8d0d978e`; frozen `DCM-3126-477fb254` (pilot ladder, A6),
`DCM-3128-8d0d978e` (A7, value reliability). Superseded: `DCM-3122-980c1fa2`'s 512 rung (its plane check used a step of 1e-2,
see below). Every data command ran under `phase9/run_gpu.sh` (the plane-step diagnostic was a throwaway test, see below) beside file-every-block and the Lichess bot, none touched
(`phase9/gpu-runs.txt`). Decisions and the review rounds: `documentation/plans-active/insight-plan-notes.md` "Phase 9".

### What the three tools measure

- **F5 input gradient.** An fp32 graph holding the checkpoint's stored weights (fp32 tensors; bf16 production rounds them) with the frozen margin
  m = logsumexp(z_A) − z_r (A: the puzzle's accepted moves, r: production's rival on the original board) and
  ∂m/∂(input planes) built into its graph. Every pass checks the graph's margin against `PolicyMargin` on the same
  logits. Checked against central differences of the halfmove-clock plane (plane 17, the one continuous plane) on every
  position.
- **A6 saliency.** For 1,000 missed large-set puzzles, how much of the margin each square carries, by three methods:
  removing the piece (a legal position, scored by production), zeroing the square's per-square input planes
  (occlusion, production), each m(P) − m(P without it), and gradient × input (F5), its first-order estimate. Broadcast planes (castling, clock,
  repetition, edge marker) go to one whole-board number. The same maps from a randomly initialized network of the same
  architecture are the sanity check (per-puzzle Spearman; a map that survives weight randomization reflects the input,
  not the network).
- **A7 two heads.** Policy calibration over every large-set puzzle; for every miss, the value head's reading of the
  positions after the right move and after the move played, from the mover's side (terminal children by the rule,
  counted apart). Value calibration on 50,000 held-out games, one position per game.

The runs: 1,000 missed large-set puzzles for A6 (of 40,265 misses with a margin, stream `saliency.puzzles`, seed 11);
every large-set puzzle for the policy calibration and every miss (40,265) for the head agreement; 50,000 games of the
held-out elite corpus `20261108-100629-lahw9i` (October 2026, never trained on) for the value calibration.
file-every-block ran 0.87-0.96 steps/s during the commands against 0.94-0.97 before (`phase9/step-rates.txt`).

### Pilot ladder (the input-gradient network, the one new graph; whole large set per rung, DCM-3126; `phase9/pilot-summary.md`)

| Chunk | fp32 vs production (solved bits) | Max \|Δ margin\| | Plane-17 check agrees | FD relative error median / p99 | Submissions | GPU ms median / max | Run (s) | Peak footprint |
|---:|---:|---:|---:|---|---:|---|---:|---:|
| 512 | 884 of 90,378 (0.98 %) | 0.322 | 89,810 (99.37 %) | 0.0009 / 0.067 | 531 | 42 / 117 | 347 | 2.7 GB |
| 1,024 | 884 (0.98 %) | 0.322 | 89,810 (99.37 %) | 0.0009 / 0.067 | 267 | 68 / 195 | 316 | 3.5 GB |
| 2,048 | 884 (0.98 %) | 0.322 | 89,810 (99.37 %) | 0.0009 / 0.067 | 135 | 171 / 311 | 372 | 4.7 GB |
| 4,096 | 884 (0.98 %) | 0.322 | 89,810 (99.37 %) | 0.0009 / 0.067 | 69 | 324 / 503 | 371 | 7.7 GB |
| 8,192 | 884 (0.98 %) | 0.322 | 89,810 (99.37 %) | 0.0009 / 0.067 | 36 | 642 (upper median) / 1,095 | 401 | 13.8 GB |

Each rung: three submissions per chunk (P, plane 17 ± 1e-3), no fault, slow buffer or watcher stop; the fp32 network's
results are the same at every chunk. 8,192 approved for A6. The fp32 network differs from bf16 production on 0.98 % of
the puzzles' solved bits, inside the recorded 2 % allowance.

- **The first rung's plane check failed, and why.** At a step of 1e-2 (DCM-3122) only 46.8 % agreed. On 48 puzzles
  the central difference converged to the gradient as the step shrank (median relative error 89 % at 0.1, 5 % at
  1e-2, 0.15 % at 1e-3, 0.13 % at 3e-4; single piece-plane elements agree at 1e-2; `phase9/fd-step-diagnostic.txt`):
  R-mxrv (SiLU, smooth) is strongly curved in the clock plane when all 64 squares move together. The gradient was
  right; the step was too large.

### A6 saliency (`Insight/saliency-782000-DCM-3126-477fb254/`; `phase9/a6-summary.md`)

| Check | Result |
|---|---|
| Weight randomization (median per-puzzle Spearman, trained vs random; ≤ 0.5 to pass) | edits 0.000, occlusion −0.003, gradient × input 0.001 (1,000 puzzles each): passed |
| Plane-17 gradient vs central difference | 995 of 1,000 agree (99.5 %) |
| fp32 network vs production | 8 of 1,000 solved bits differ; max \|Δ margin\| 0.168 |
| Method agreement (median per-puzzle Spearman) | edits vs occlusion 1.00; edits vs gradient × input 0.71; occlusion vs gradient × input 0.64 |

Saliency is m(P) − m(P without the square) (gradient × input estimates it to first order): positive where the square supports the solution against the rival. The
puzzles are misses, so m(P) < 0 (median −0.87).

| | Solution's from-square | Solution's to-square | Rival's from-square | Rival's to-square |
|---|---:|---:|---:|---:|
| Occlusion: mean share of \|saliency\| (1,000 puzzles) | 0.301 | 0.028 | 0.318 | 0.052 |
| Gradient × input: mean share (1,000) | 0.154 | 0.037 | 0.119 | 0.038 |
| Edits: mean share (puzzles that measured the square) | — (move removed) | 0.191 (269) | — (move removed) | 0.338 (290) |
| Square with the largest \|occlusion\| (puzzles; a square in two roles counts in both) | 273 | 14 | 527 | 64 |
| Square with the largest \|gradient × input\| (puzzles; same rule) | 294 | 51 | 160 | 45 |

- **The two moving pieces carry the decision.** Occluding the solution's or the rival's moving piece takes about 30 %
  each of a puzzle's total |occlusion saliency|, and for 76 % of puzzles one of the two is the most salient square.
  Most other pieces push the margin the other way (56 % of non-zero occlusion values are negative: removing them
  helps the solution). This matches A9's last-block picture: a move's logit sits at its from-square column.
- **Board edits and plane occlusion nearly agree** (median Spearman 1.00; 109 of 1,000 puzzles differ on some jointly
  measured square): removing a piece and zeroing its planes encode the same input except where castling or en passant
  change. Gradient × input ranks squares
  differently (0.64-0.71): it credits the solution's moving piece more often (294 vs 273 puzzles) and the rival's far
  less (160 vs 527). As a first-order estimate it misses how much removing the rival's piece changes the margin.
- **Whole-board planes** (castling, clock, repetition, the edge marker) hold 15 % of |gradient × input| on average (12 %
  in the middlegame, 19 % in endgames, 23 % for advanced-pawn puzzles), a share no per-square map can show.
- **Edits** cannot measure a removal that makes a required move illegal (1,858 squares: 1,610 moving-piece origins,
  248 elsewhere, such as a pawn capture's target) or kings (2,000);
  250 removals left the side not to move in check.

### A7 the two heads (`Insight/heads-782000-DCM-3128-8d0d978e/`; `phase9/a7-summary.md`)

**Policy calibration** over the 90,378 large-set puzzles (top-1 legal probability against agreement with the accepted
moves; ECE 0.180; bins under 30 puzzles show counts only):

| Top-1 probability | Puzzles | Mean top-1 probability | Agreement | Mean summed acceptable probability |
|---|---:|---:|---:|---:|
| 0.0–0.1 | 24 | — | — | — |
| 0.1–0.2 | 4,711 | 0.172 | 0.212 | 0.105 |
| 0.2–0.3 | 22,174 | 0.257 | 0.346 | 0.172 |
| 0.3–0.4 | 29,143 | 0.349 | 0.517 | 0.257 |
| 0.4–0.5 | 20,086 | 0.445 | 0.714 | 0.360 |
| 0.5–0.6 | 10,098 | 0.542 | 0.824 | 0.476 |
| 0.6–0.7 | 3,318 | 0.640 | 0.898 | 0.585 |
| 0.7–0.8 | 715 | 0.736 | 0.908 | 0.676 |
| 0.8–0.9 | 96 | 0.832 | 0.885 | 0.747 |
| 0.9–1.0 | 13 | — | — | — |

- **The policy is underconfident on puzzles**: at every top-1 probability from 0.1 to 0.8 its top move is the accepted
  one more often than it says (0.35 forecast → 0.52 agreement), by up to 0.28 (0.5–0.6). Its probability is spread over the legal
  moves of a game-trained policy; a puzzle's single accepted move is a stricter target.

**Head agreement on the 40,265 misses** (value from the mover's side, p_win − p_loss after each move):

| Pairs | Pairs | Value prefers the right move | Prefers the played move | Tie | Share right |
|---|---:|---:|---:|---:|---:|
| Both children valued by the network | 36,724 | 23,601 | 13,123 | 0 | 0.643 |
| Right move mates (by rule) | 3,470 | 3,470 | 0 | 0 | 1 |
| Played move mates or stalemates | 4 | 1 | 3 | 0 | (under 30) |
| Both mate (an unaccepted second mate played) | 67 | 0 | 0 | 67 | 0 |
| Network-valued, right move a sacrifice | 21,488 | 13,464 | 8,024 | 0 | 0.627 |
| … a capture | 5,192 | 3,721 | 1,471 | 0 | 0.717 |
| … a check | 8,820 | 5,871 | 2,949 | 0 | 0.666 |
| … a quiet move | 1,224 | 545 | 679 | 0 | 0.445 |

- **On two thirds of the policy's misses the value head prefers the right move to the played one** (23,601 of 36,724
  network-valued pairs): the value head holds information the policy does not use. This compares two children only;
  whether a one-ply value choice would find the right move needs every legal child scored (not measured; the engine
  plays without search). The value head is least helpful on quiet right moves (44.5 %), where the
  played move looks better to it too.
- **"Sacrifice" here is the 1-ply count**: the mover's material after the move and the opponent's best single capture is
  below before it. 53 % of right moves in these tactical positions qualify (a piece is often left en prise), so the
  class is broad.
- **67 misses are an unaccepted mate**: mate-in-1 puzzles where the policy played another mating move (the set accepts
  one).

**Value calibration on 50,000 held-out games** (one position per game; `phase9/reliability-summary.md`):

| Checkpoint | Brier | Log score | Value accuracy | ECE win / draw / loss |
|---|---:|---:|---:|---|
| 782,000 | 0.523 | 0.886 | 0.580 | 0.042 / 0.057 / 0.031 |
| 1,000,000 (final) | 0.536 | 0.910 | 0.567 | 0.050 / 0.087 / 0.049 |

- **Draws are under-forecast** at both checkpoints: positions given a draw probability of 0.2-0.3 end drawn 37 % of
  the time (782,000) and 51 % (1,000,000). The final checkpoint forecasts fewer draws (mean p_draw 0.123 vs 0.155) and
  is worse calibrated on them (draw ECE 0.087 vs 0.057), with a worse Brier and log score on these held-out games.
- **Win and loss** are slightly overconfident in the middle (forecast 0.45 → 0.40 observed) and usually
  underconfident above 0.7.

### Reproduce

```
DD=<scratch derived data>; xcodebuild build-for-testing … -derivedDataPath "$DD"   # at the commit each build names
ditto "$DD/Build/Products/Debug/DrewsChessMachine.app" ~/Library/Application\ Support/DrewsChessMachine/FrozenBuilds/DCM-<N>-<git8>.app
phase9/run_data.sh <DCM-3126 app> grad-ladder                     # 512 … 8,192, each rung checked by check_ladder.py
SALIENCY_CHUNK=8192 phase9/run_data.sh <DCM-3126 app> saliency    # A6 (refused unless the ladder clears the chunk)
phase9/run_data.sh <DCM-3128 app> heads reliability               # A7 and the held-out value calibration
phase9/summarize_p9.py pilot <pilot folder> phase9/gpu-runs.txt; phase9/summarize_p9.py saliency <A6 folder>
phase9/summarize_p9.py heads <A7 folder>; phase9/summarize_p9.py reliability phase9/reliability-50k-DCM-3128-8d0d978e.jsonl
phase9/step_rates.py > phase9/step-rates.txt
```

### Not done unattended

- The full test suite.
- A6 on solved puzzles and at other checkpoints; A7 at other checkpoints (the value calibration covers 782,000 and
  1,000,000).
- An evaluator-level test of `--eval-reliability` (unequal game lengths through a real corpus and model file); the
  pure ply selection is tested and the run scored exactly one position per game (50,000 positions for 50,000 games).
- `reliability-DCM-3128-8d0d978e` (the first try) was stopped by the runner: `--eval-corpus` writes its first log line
  only after reading and screening the corpus (> 120 s for 50,000 games); the retry waited up to 900 s (`LOG_WAIT`;
  nothing runs on the GPU before that line).

## Phase 10 — cards: unit card, puzzle card, position microscope (A11) (2026-12-16)

**Builds.** Code `77173571` and the second review's fixes (next commit); no data command and no frozen build (the phase lists
none). Decisions and the three review rounds: `documentation/plans-active/insight-plan-notes.md` "Phase 10".

### What the cards are

One place for every lens on a unit or a puzzle, inside the Ablation Browser. Every field names its producer and shows
the producer's numbers or "not available: <reason>". Stored measurements are read as their commands wrote them; the
unit card's statistics, neighbours and propagation rows come from the detail view's own functions (with the detail's
formatting, "—" for a weight statistic a site does not map); the card derives only summaries of them (a probe weight's
rank by |w|, the count of downstream units changed above their floor, the specialist themes).

- **Unit card** (detail header ▸ Unit card): both methods' ablation rows; the specialist themes (R1); R7 statistics; the
  A5 feature card's strongest board (square, activation, game) and how its quiet match differs (the boards themselves
  are in the detail's feature card); the five nearest units (R2, in the detail's raw or residualized
  mode); the downstream sites the removal moves most (R8, relative L2 and the units changed above twice their floor);
  the site's six most selective concept probes (A3) with this unit's weight and its rank by |w| (a weight in a fitted
  readout, not "the unit that carries the concept"); and the same unit's cost in maps of the same lineage at other
  checkpoints.
- **Puzzle card** (any puzzle list, an exemplar, or a clicked row of the Checkpoints tab): the puzzle; the model's top
  five, right move's rank, margin and value from its F2 probe record; the A6 saliency maps over the board (edits,
  occlusion, gradient × input; green supports the solution, pink opposes it) for puzzles the saliency run measured;
  the right move's rank by depth through the raw and tuned lens (A4); the units whose removal breaks or fixes it in
  every loaded map of the model on the set; its checkpoint history (A1: classes, first and last solve, flips, the rank
  strip over 895 checkpoints); and the value head's view of the right and played children (A7) for missed puzzles.
- **Position microscope** (browser header): any FEN or edited board (palette, side to move; castling rights kept only
  while their king and rook stand home; refused: a king count other than one per side, a pawn on the first or last
  rank, the side not to move in check), evaluated live through the run's model: top
  five and W/D/L, the target's rank and top move per lens, and the three saliency maps of the target (the selected move,
  else production's top) against production's best other move. A FEN carries no repetition history. The accepted
  move appears for a selected move; history and breaking units live on the puzzle card, linked when a move is selected
  and exactly one run puzzle has this position (halfmove clock included).

Cards open as the browser's one overlay: Escape, a click outside, Close or selecting another cell closes them (R3).
Each exports its fields as CSV and the card (boards, maps, strip, fields) as PNG.

### Where the cards find their data

Products are found under `~/Library/Application Support/DrewsChessMachine/Insight/` by their own provenance: the
manifest or summary must name the run's model file SHA-256 and, for per-puzzle products, its set fingerprint; the
newest build is read and the others are named. Exceptions: the F2 record is found by its companion file's name (model
ID, trainer step, set) and checked against it; a history counts only when its frozen checkpoint list holds the model
file; F3 statistics prefer the model's single-model folder at any build. For map 4 (R-mxrv 782,000, large set) that is:

| Field | Folder read | Not read |
|---|---|---|
| A3 probes | `concept-probes/DCM-3076-b470d873-782000` | an older build's folder of the same model, if readable (`DCM-3072-de03c390-782000`) |
| A4 lens | `logit-lens/DCM-3076-b470d873-782000` | the five DCM-3065 pilot rungs (older build; named on the card) |
| A6 saliency | `saliency-782000-DCM-3126-477fb254` (1,000 missed puzzles) | — |
| A7 heads | `heads-782000-DCM-3128-8d0d978e` (40,265 misses) | — |
| F2 moves | `probe-records` (record `20261210-1628-iEMZ-step782000.lichess-large`) | — |
| A1 history | `history-rmxrv` (its frozen list holds the 782,000 file) | — |
| F3 for the microscope's tuned lens | `activation-stats/DCM-3045-fef5d724-782000` (single-model, preferred) | the same-build pilot statistics, the 772k/782k and 782k/twin paired passes |

The multi-run loader places a sibling map in the run's lineage by its model file's lineage record. Map 4's lineage
holds the other maps of the 782,000 file (maps 1, 2, 5, 6 and earlier smoke runs; map 6, same model and set, adds its
spatial units to the breaking units) and one readable map at another checkpoint, `timing-large-parallel` (484,000, block4.preact ch013-017, zero), which gives those five units a
cost history (e.g. block4.preact.ch013: Δ solved −210 at 484,000). `control-ch13-484k-large` predates the current
summary format and is listed as not read. No full map exists at another checkpoint, so most units show "the map has no
<unit> pass" there.

### Tests

`AblationCardTests` (12: product choice by model, set and build; a short or missing data file and a malformed newest
lens refused, not replaced; concept-probe layout; every field of a run without producers says why; a puzzle without
solved bits, and another set's puzzles refused; puzzles placed by the state the network reads; the microscope's
puzzle-only fields; board editing; the lineage loader on written model files; and map 4's cards against the views and products they
summarize, including breaking units against the filter's lists and the 484,000 cost row) and `PositionMicroscopeTests`
(the live reading against production, independently built lens networks at block 0 — raw and a non-identity tuned map —
and occlusion by hand). Every `Ablation*` class and `SaliencyTests`, `CheckpointHistoryTests`, `LogitLensTests`,
`ConceptProbeTests`, `PropagationTests` pass.

### Not done unattended

- Screenshots and on-screen checks of the three cards, the overlay's four closing paths and the Checkpoints row click
  (the GUI is not launched unattended; the tests render each card offscreen).
- The full test suite.
- Full maps at other R-mxrv checkpoints (the unit card's cost history has only the 484,000 timing map's five units).

## Phase 11 — the 3D view of the network (R9) (2026-12-16)

**Builds.** Code `66e1c6d1` and four rounds of review fixes (`edb76d53`, `75431a34`, `0f2595e6`, `65f905dd`); no data
command and no frozen build (the phase lists none). Decisions and the five reviews:
`documentation/plans-active/insight-plan-notes.md` "Phase 11".

### What the view is

A "3D" tab in the Ablation Browser draws the whole network the run mapped: one cube per activation element of every
site that has a tensor. For R-mxrv that is 26 sites and 191,680 cubes (input 25 × 64, 23 channel sites × 128 × 64,
value.conv 24 × 64, value.fc1 128). A whole SE module has no tensor of its own and is named, not drawn.

- **Layout.** The forward path runs left to right. A channel site is a card standing across the path, its channels laid
  out as 8 × 8 boards in a grid (16 × 8 boards for 128 channels); each board is the channel in the encoder frame, the
  side to move's back rank at the bottom. A hidden-unit site (value.fc1, an SE fc1) is one row of units. An Engram
  branch's sites stand beside the trunk card it joins.
- **Colour and size come from one quantity**, and the caption states what one colour covers:

| Quantity | One value per | Source | Full colour at |
|---|---|---|---|
| Ablation cost per channel | channel (all its squares) | each pass's change in solve rate (`units.jsonl`) | 0.20, as the map |
| Ablation cost per square | square, across all channels | R6's every-channel square units | the largest change shown, as the Board tab |
| Filtered cost (per channel or square) | as above | the browser's puzzle filter or theme preview (R11); recolours as the filter changes | as above |
| Activation mean, std, mean \|x\|, fraction > 0 | channel and square | R7's statistics files of every site | the 99th percentile of \|value\| |
| Propagation of the selected unit | downstream channel | R8's propagation product | 1σ (grey: constant units) |

  Orange / blue mark cost / gain (as everywhere in the browser); an activation's sign has its own yellow / cyan; indigo
  marks propagation. Small grey cubes have no value for the quantity. The selected unit is drawn in the label colour.
- **Navigation.** Drag to orbit, scroll or pinch to zoom, Reset view; a slice shows one channel of every site, or one
  square (file and mover-relative rank) of every site with squares.
- **A click selects the unit the colour is defined on**: the channel (or hidden unit), or for per-square cost the R6
  square unit; every other view of the browser follows the selection. Under propagation a click lists the clicked
  downstream unit's feeders instead. Picking reads one pixel of an instance-ID attachment drawn with the colours, never a
  ray test, and only from a frame that is on screen.
- **Export:** PNG of the frame on screen, drawn offscreen at the view's aspect (2,400 pixels on the longer side).

The view draws only when something changes, so an idle tab puts no load on the GPU the trainer shares.

### Layout preview

`phase11/layout-preview-synthetic-colours.png` is R-mxrv's scene rendered offscreen by the view's own renderer, with
**synthetic** colours (a sine of the instance index, not data) and the default camera: it shows the layout only. It was
made by a throwaway test through the export path (not committed). The on-screen screenshot with real quantities is left
for the owner.

### Tests

`Network3DSceneModelTests` (12, pure): 191,680 instances for R-mxrv, counted from the sites' shapes; picking on a channel
site, a hidden-unit row and an Engram side slab; no two cubes share a position; the three fill rules (per unit, per
square, per element); colour, size and slices; the statistics scale; which instances a pass covers (groups, square units,
input planes a square cut leaves whole); the Engram gate's whole-gate pass; click-to-pixel conversion; the overview at
landscape, square and portrait aspects. `Network3DRendererTests` (2, GPU, offscreen): the ID attachment holds the right
instance under elements of each site kind, off centre and at instance 0, and never a hidden instance. Every `Ablation*`
class passes.

### Not done unattended

- The on-screen screenshot and checks (GUI not launched): each quantity on map 4 and map 6, clicks on each site kind
  through the live view, light and dark mode, PNG export.
- The full test suite.
