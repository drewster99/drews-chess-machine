#!/usr/bin/env python3
"""One monitoring pass over DCM training: what is training, how it is doing, and whether that matches the owner's
standing orders. Read-only: it starts, stops and writes nothing.

    /usr/bin/python3 scripts/dcm_monitor.py [--since-hours H]

Why this exists: monitoring used to live in per-run tick scripts (each with its own copy of file lists) and in memory
notes holding the owner's orders. Runs and orders were lost between them. This pass reads the three sources of truth
and nothing else:
  - the live `--replay-corpus` processes (ps / lsof): which runs are actually training, with which build and log;
  - `documentation/dashboards/registry.json`: which run an out-model belongs to, and each segment's step base;
  - `documentation/dashboards/run_orders.json`: the owner's standing order for each run.

It prints one row per live trainer (step on the run's own axis, seconds per step, learning rate, policy entropy,
predicted W/D/L, the newest checkpoint's lichess-wide pElo/NLL, alarm / GPU-fault / refusal counts in the log) and the
system state (power, disk free, other GPU-heavy apps), then a numbered ACTION list:
  - a run ordered to run that is not training, or one training that is ordered stopped;
  - a run past its target step;
  - a live trainer whose out-model no registry run names (register it: dcm-refresh);
  - [ALARM] / [GPU-ERR] / GPU fault / refused / health-stop lines in the last --since-hours (default 2);
  - disk free below 20 GB, a trainer running on battery or frozen on AC power, the battery watcher not running.
Other GPU-heavy apps (local LLM servers) are listed, not flagged: an idle server is normal.
Exit status 1 when the list is not empty. The dcm-monitor skill says what to do with each action.
"""
import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DASH = os.path.join(REPO, "documentation", "dashboards")
LOGDIR = os.path.expanduser("~/Library/Logs/DrewsChessMachine")
DISK_FREE_MIN_GB = 20
# Local LLM servers and the like that contend for the GPU and memory (the fp32fix order named these).
GPU_CONTENDERS = ("ollama", "LM Studio", "omlx", "mlx_lm")
NUM = r"(-?[\d.]+(?:e[-+]?\d+)?)"


def trainers():
    """[(pid, argv string)] of live --replay-corpus app processes (not their caffeinate wrappers)."""
    out = subprocess.run(["ps", "-axo", "pid=,args="], capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        pid, _, args = line.strip().partition(" ")
        if "--replay-corpus" in args and "/MacOS/DrewsChessMachine" in args and not args.startswith("caffeinate"):
            found.append((int(pid), args))
    return found


def arg_value(args, flag):
    """The value after `flag` in a ps argv string whose paths contain spaces: everything up to the next ' --'."""
    m = re.search(re.escape(flag) + r" (.+?)(?= --|$)", args)
    return m.group(1) if m else None


def open_log(pid):
    out = subprocess.run(["lsof", "-p", str(pid)], capture_output=True, text=True).stdout
    m = re.search(r"(/\S.*?dcm_log_[\w-]+\.txt)", out)
    return m.group(1) if m else None


def last_match(lines, pattern):
    for line in reversed(lines):
        if re.search(pattern, line):
            return line
    return None


def field(line, name):
    m = re.search(rf"\b{name}={NUM}", line or "")
    return float(m.group(1)) if m else None


def recent(lines, pattern, since):
    """Lines matching `pattern` stamped (HH:MM:SS) within the last `since`, assuming the log is in time order and the
    last line is now-ish; a log that crossed midnight is read by walking back from the end."""
    now = datetime.datetime.now()
    hits = []
    day_offset = 0
    previous = None
    for line in reversed(lines):
        m = re.match(r"(\d\d):(\d\d):(\d\d)", line)
        if not m:
            continue
        t = datetime.time(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if previous is not None and t > previous:
            day_offset += 1   # walked back over midnight
        previous = t
        stamp = datetime.datetime.combine(now.date() - datetime.timedelta(days=day_offset), t)
        if now - stamp > since:
            break
        if re.search(pattern, line):
            hits.append(line.strip())
    return list(reversed(hits))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--since-hours", type=float, default=2.0)
    a = ap.parse_args()
    since = datetime.timedelta(hours=a.since_hours)
    registry = json.load(open(os.path.join(DASH, "registry.json")))["runs"]
    orders = json.load(open(os.path.join(DASH, "run_orders.json")))["runs"]
    by_out_model = {cfg["out_model"]: key for key, cfg in registry.items() if cfg.get("out_model")}
    actions = []
    live = {}

    print("== training now")
    print("| run | pid | build | step | target | s/step | lr | pEnt | pW/pD/pL | wide pElo / NLL (step) | alarms | GPU faults | refused |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for pid, args in trainers():
        out_model = os.path.basename(arg_value(args, "--out-model") or "")
        build = (re.search(r"FrozenBuilds/(DCM-\d+)", args) or re.search(r"(DerivedData)", args) or [None, "?"])[1]
        run = by_out_model.get(out_model)
        log = open_log(pid)
        if run is None:
            actions.append(f"pid {pid} trains out-model {out_model}, which no registry run names: register it (dcm-refresh)")
            continue
        live[run] = pid
        lines = open(log, errors="replace").read().splitlines() if log else []
        seg = next((s for s in registry[run]["segments"] if log and s.get("log") == os.path.basename(log)), None)
        if seg is None:
            actions.append(f"{run}: its live log {log and os.path.basename(log)} is no registry segment's log (NEW SEGMENT: dcm-refresh)")
        step_line = last_match(lines, r"\[REPLAY\] step=")
        seg_step = field(step_line, "step")
        base = seg.get("cumstep_base") if seg else None
        step = int(base + seg_step) if seg_step is not None and base is not None else None
        ck = last_match(lines, r"\[CHECKPOINT\] test sets trainer step")
        ck_step = re.search(r"trainer step (\d+)", ck or "")
        wide = re.search(r"lichess-wide .*?nll=" + NUM + r" pElo=" + NUM, ck or "")
        target = orders.get(run, {}).get("target_step")
        alarms = recent(lines, r"\[ALARM\]", since)
        faults = recent(lines, r"\[GPU-ERR\]|\[GPU-SYSLOG\] (?!monitoring)(?!.*monitoring resumed).*(fault|error)|termination_reason: gpu_fault", since)
        refused = recent(lines, r"\brefused\b|health-stop|training suspended|non-finite: [1-9]", since)
        pwdl = "/".join(f"{field(step_line, k):.3f}" if field(step_line, k) is not None else "–" for k in ("pW", "pD", "pL"))
        fmt = lambda v, f: "–" if v is None else format(v, f)
        print(f"| {run} | {pid} | {build} | {fmt(step, ',')} | {fmt(target, ',')} | {fmt((field(step_line, 'ms') or 0) / 1000 or None, '.2f')} "
              f"| {fmt(field(step_line, 'lr'), '.5f')} | {fmt(field(step_line, 'pEnt'), '.3f')} | {pwdl} "
              f"| {wide.group(2) + ' / ' + wide.group(1) + ' (' + format(int(ck_step.group(1)), ',') + ')' if wide and ck_step else '–'} "
              f"| {len(alarms)} | {len(faults)} | {len(refused)} |")
        for kind, hits in (("alarm", alarms), ("GPU fault", faults), ("refused/health", refused)):
            for h in hits[-3:]:
                actions.append(f"{run} {kind}: {h[:240]}")
        if target is not None and step is not None and step >= target:
            actions.append(f"{run} is at {step:,}, past its target {target:,} ({orders[run].get('on_target', '')})")
        order = orders.get(run)
        if order is None or order.get("state") != "run":
            actions.append(f"{run} is training but run_orders.json says {order and order.get('state') or 'nothing'}: "
                           "find the owner order that started it and record it, or ask")

    for run, order in orders.items():
        if order.get("state") == "run" and run not in live:
            actions.append(f"{run} is ordered to run ({order.get('order')}) but is not training: read the end of its log "
                           f"(GPU fault, health stop, step limit, crash), then restart with {order.get('launcher')} per the "
                           "dcm-monitor skill")

    print("\n== system")
    batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    on_battery = "Battery Power" in batt
    pct = re.search(r"(\d+)%", batt)
    free_gb = shutil.disk_usage(os.path.expanduser("~")).free / 1024 ** 3
    ps_all = subprocess.run(["ps", "-axo", "args="], capture_output=True, text=True).stdout
    contenders = sorted({c for c in GPU_CONTENDERS if c.lower() in ps_all.lower()})
    print(f"power: {'BATTERY' if on_battery else 'AC'} {pct.group(1) + '%' if pct else ''}")
    print(f"disk free: {free_gb:.1f} GB")
    print(f"other GPU-heavy apps: {', '.join(contenders) or 'none'}")
    # Owner 2026-12-22: training pauses on battery. pause_training_on_battery.py freezes the trainers in place and
    # continues them on AC power, so a frozen trainer on battery is the order being followed, not a stall.
    frozen = {run for run, pid in live.items()
              if subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.startswith("T")}
    watching = subprocess.run(["pgrep", "-f", "scripts/pause_training_on_battery.py"], capture_output=True).returncode == 0
    print(f"paused trainers: {', '.join(sorted(frozen)) or 'none'} (battery watcher {'running' if watching else 'NOT RUNNING'})")
    if live and not watching:
        actions.append("the battery watcher is not running: start scripts/pause_training_on_battery.py (its docstring has the command)")
    for run in sorted(live if on_battery else frozen):
        if on_battery and run not in frozen:
            actions.append(f"{run} is training on battery; it should be paused (pause_training_on_battery.log)")
        elif not on_battery:
            actions.append(f"{run} is frozen on AC power: read pause_training_on_battery.log; it was stopped by hand or the watcher failed")
    if free_gb < DISK_FREE_MIN_GB:
        actions.append(f"disk free {free_gb:.1f} GB (< {DISK_FREE_MIN_GB}): tell the owner; delete nothing without permission")

    print("\n== ACTION" if actions else "\n== nothing to act on")
    for i, x in enumerate(actions, 1):
        print(f"{i}. {x}")
    return 1 if actions else 0


if __name__ == "__main__":
    sys.exit(main())
