---
name: dcm-monitor
description: Monitor DCM training - what is training, how each run is doing, whether it matches the owner's standing orders - then bring every data product up to date and report. Use on every monitoring tick, whenever the owner asks for status ("what's training", "how are the runs", "update everything"), when a run starts, stops, resumes or reaches its target, and whenever the owner gives an order about a run.
---

# dcm-monitor - one tick, nothing lost

Monitoring used to live in per-run tick scripts and in memory notes holding the owner's orders; runs, orders and
products slipped between them. A tick is now these steps, in order, every time. Never answer status from memory.

## Sources of truth (read, never copy)

| what | where |
|---|---|
| the owner's standing order for every run (run / stopped, target step, launcher, what to do at the target) | `documentation/dashboards/run_orders.json` |
| every run, its segments, logs and step bases | `documentation/dashboards/registry.json` |
| what is actually training | the live `--replay-corpus` processes (`scripts/dcm_monitor.py` reads them) |
| the data products and how each is refreshed | the `dcm-refresh` skill |

## Steps

1. **Check.** `/usr/bin/python3 scripts/dcm_monitor.py` (read-only, seconds). It prints the live-trainer table, power,
   disk free and other GPU-heavy apps, and a numbered ACTION list.
2. **Act on every ACTION item:**
   - **Ordered to run, not training:** read the end of its log first: `[GPU-ERR]` / GPU fault (exit 36), health stop
     (exit 35), `refused`, step limit, crash. A GPU fault or health stop: report, push-notify, and restart only from a
     save written before the fault (the app guarantees the last save is clean). Otherwise restart it with the order's
     `launcher` pattern (exact resume from its newest step file, next segment), then add the new segment to the
     registry (dcm-refresh) and push-notify. No answer needed from the owner for a run whose order is `run`.
   - **Training but ordered stopped / not in the orders:** find the owner order that started it (conversation, commit
     messages, experiment README), record it in `run_orders.json`; if there is none, ask and push-notify. Never stop a
     run on my own.
   - **Past its target:** follow the order's `on_target` (write-up, report, push-notify); set its state to `stopped`.
   - **Alarm / GPU fault / refused lines:** quote them in the report with what they mean; a GPU fault or non-finite
     stop is push-notified.
   - **Disk below 20 GB, on battery:** tell the owner; never delete anything without permission.
   - **Unregistered out-model / new segment:** register it (dcm-refresh step 2).
3. **Refresh.** Run the `dcm-refresh` skill to completion (registry, both dashboards, step tables, Engram report,
   feeders, republish, commit). It must end with `nothing left to do`.
4. **Report** to the owner, terse:
   - the live-trainer table from step 1 as printed (full rows, no `~`), plus each run's newest large-set pElo and,
     for an Engram run, R-mxrv at the same step and memory on - off (from the Engram report's `analysis.json`);
   - disk free, power, feeders healthy or not;
   - what was done this tick (restarts, registrations, republished pages, commits) and anything needing the owner;
   - no re-narration of earlier ticks; 1-3 sentences of interpretation only when something changed.
5. **Commit and push** anything this tick changed that dcm-refresh did not (orders file, write-ups).

## Owner orders

- A new owner order about a run (start, stop, target, hold, restart conditions) goes into `run_orders.json` with its
  date, in the same commit as the action it causes. Memory notes point to the file; they never hold the order alone.
- A new run gets its `run_orders.json` entry and its registry entry (dcm-refresh "When a new run or page appears")
  in the commit that starts it.
- Standing rules that apply to every tick: never touch a live trainer except on the owner's order; never stop a run
  on my own; GPU is scarce - start nothing new without an order; never say "draw collapse" or "value head collapse"
  (report pW/pD/pL, vLoss, dead/off channels instead); base-2 sizes; blank cells where a run never reached a step.
