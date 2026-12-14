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
