#!/usr/bin/env python3
"""The live trainer's steps/s before, during and after each GPU command of phase 9 (V-pilot).

Reads gpu-runs.txt (start / end lines written by run_gpu.sh) and the two trainers' session logs, whose
[LEGAL-COST] lines carry the trainer step every 10 steps with a time of day (the date comes from the log's
file name and advances at each midnight wrap). For each command: the rate over the 30 minutes before its
start, over its run, and over the 30 minutes after its end (or up to now). Prints one line per command.
usage: step_rates.py [name-substring]
"""
import datetime as dt, os, re, sys

LOGS = {"file-every-block": "dcm_log_20261211-210236-2.txt"}  # R-mxrv finished at 1,000,000 before phase 8
DIR = os.path.expanduser("~/Library/Logs/DrewsChessMachine")
HERE = os.path.dirname(os.path.abspath(__file__))


def points(name):
    day = dt.datetime.strptime(name[8:16], "%Y%m%d")
    last, out = None, []
    for line in open(os.path.join(DIR, name), errors="replace"):
        m = re.match(r"(\d\d):(\d\d):(\d\d)\.(\d+)\s+\[LEGAL-COST\] step=(\d+)", line)
        if not m:
            continue
        t = dt.timedelta(hours=int(m[1]), minutes=int(m[2]), seconds=int(m[3]))
        if last is not None and t < last:
            day += dt.timedelta(days=1)
        last = t
        out.append((day + t, int(m[5])))
    return out


def rate(series, a, b):
    inside = [p for p in series if a <= p[0] <= b]
    if len(inside) < 2:
        return None
    (t0, s0), (t1, s1) = inside[0], inside[-1]
    return (s1 - s0) / (t1 - t0).total_seconds()


def main():
    wanted = sys.argv[1] if len(sys.argv) > 1 else ""
    series = {k: points(v) for k, v in LOGS.items()}
    starts = {}
    for line in open(os.path.join(HERE, "gpu-runs.txt")):
        m = re.match(r"(\S+ \S+) (start|end) ([^\s:]+)", line)
        if not m or wanted not in m[3]:
            continue
        t = dt.datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S")
        if m[2] == "start":
            starts[m[3]] = t
            continue
        a = starts.get(m[3])
        if a is None:
            continue
        half = dt.timedelta(minutes=30)
        cells = []
        for k, s in series.items():
            r = [rate(s, a - half, a), rate(s, a, t), rate(s, t, min(t + half, dt.datetime.now()))]
            cells.append(k + " " + "/".join("-" if x is None else f"{x:.3f}" for x in r))
        print(f"{m[3]} {a:%F %T}-{t:%T} ({(t - a).total_seconds():.0f} s): steps/s before/during/after: " + "; ".join(cells))


main()
