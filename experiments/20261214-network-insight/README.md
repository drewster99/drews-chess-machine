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
