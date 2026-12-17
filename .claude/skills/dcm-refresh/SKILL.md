---
name: dcm-refresh
description: Bring every live DCM data product up to date and republish the live artifacts - master dashboard (run CSVs, registry), training step tables, Engram series report. Use on every monitoring tick, after a run starts, stops or resumes, whenever new checkpoints or probes land, and whenever the owner asks whether the dashboard, tables, report or data are current.
---

# dcm-refresh - nothing left stale

The live products are fed by different mechanisms, and each one has gone stale without anything saying so. This skill
is the one checklist. Do every step; never report "up to date" from memory.

**Cadence (owner standing order 2026-12-13):** at least once an hour whenever any run is training. At the start of a
session with live training, schedule an hourly job (off the hour) that runs dcm-monitor then this checklist; a
session's scheduled jobs end with it, so schedule again in each session.

| product | fed by | repo copy | published |
|---|---|---|---|
| Master dashboard (run CSVs in `documentation/dashboards/data/`, `registry.json`) | cron tick every 5 min (CSV rows), `refresh_dashboard.py` (probes, render, copy) | `documentation/artifacts/dcm-master-dashboard.html` | https://claude.ai/artifact/LfMS23HF3QEVo1r2N4GYaU |
| Static dashboard (same CSVs and registry) | cron tick every 5 min and this script (`replay.py render`) | `documentation/dashboards/dcm_dashboard.html` (repo only, 17 MB: over the artifact page limit) | not published |
| Training step tables | `experiments/20261008-zlra-selfplay-lr/tables/refresh.sh` | `documentation/artifacts/dcm-training-step-tables.html` | https://claude.ai/artifact/JBDkj3xWshHd6RARZ1HwLe |
| Numerics audit of each ordered run's newest checkpoint (one per pass per run; full JSON in `~/Library/Application Support/DrewsChessMachine/NumericsAudits/<run>/`, build DCM-2917) | this script, step 4c | `documentation/dashboards/data/numerics_audits.jsonl` (one line per audit) | not published |
| Engram series report | `experiments/20261209-engram-series-analysis/hourly.sh` (probes, telemetry, analysis, report) | `documentation/artifacts/engram-series-report.html` | https://claude.ai/artifact/AaMq6FqoZbU9JHQgPE5hMX |

## Steps

1. Run, in the background (it probes checkpoints; minutes to an hour):
   `/usr/bin/python3 scripts/dcm_refresh_all.py --build "<frozen app binary>"`
   The build must read every live run's model format: use the newest frozen build in
   `~/Library/Application Support/DrewsChessMachine/FrozenBuilds/` that the live runs' formats allow, and say which.
2. Work through its numbered ACTION list, every item:
   - **registry: NEW SEGMENT** - add the segment's identity fields to the run in `documentation/dashboards/registry.json`
     (the line gives them; the log is the segment's `[RUN]` log). **NEW RUN** - add the run (label, color, logs) or
     list it under the registry's exclusions with the reason. Then rerun step 1.
   - **republish** - publish the named copy with the Artifact tool to its URL (read the artifact first if this
     session has not), then `scripts/dcm_refresh_all.py --mark-published <file>`.
   - **numerics audit** - a finding that applies to the run's own compute format and policy tail (the audit also
     builds the other formats; those findings are logged, not flagged). Report it to the owner with the finding's
     line; it stays listed until a newer checkpoint's audit is clean.
   - **watcher down / stale** - report it; restart only a loop this project owns (`hourly.sh`), never a trainer.
   - **commit** - commit the listed files and `documentation/artifacts/published.json`, then `git push`.
3. Rerun step 1 until it prints `nothing left to do`, or report what remains and why.
4. Hand-written conclusions are not data: when a report's prose (lede, tiles, findings) no longer matches its own
   numbers, say so to the owner; do not rewrite findings unasked.

## When a new run or page appears

Add it where the script looks, in the same commit that starts it: every corpus-replay run, Engram runs included, to
`registry.json` (both dashboards show every model; owner 2026-12-12); an Engram run also to `probe_all.py` (its
stem and build) and `report.py`, with `telemetry.py`'s `RUNS` (its logs come from the registry); a new live artifact to `LIVE_ARTIFACTS` in
`scripts/dcm_refresh_all.py`. Never keep a second copy of a run's log list - read it from `registry.json`.
