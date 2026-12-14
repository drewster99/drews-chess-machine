#!/usr/bin/env python3
"""Trainer steps/s between consecutive [REPLAY] step lines of a session log, within a time window.

usage: step_rates.py <log> <HH:MM:SS from> <HH:MM:SS to>
Lines carry no date: a step line earlier than the one before it starts a new day, and only the
log's last day is read.
"""
import re
import sys

log, start, end = sys.argv[1:4]
pattern = re.compile(r"^(\d\d:\d\d:\d\d)\.\d+\s+\[REPLAY\] step=(\d+) ")
days = [[]]
previous = None
with open(log, errors="replace") as f:
    for line in f:
        m = pattern.match(line)
        if not m:
            continue
        if previous is not None and m.group(1) < previous:
            days.append([])
        previous = m.group(1)
        h, mi, s = map(int, m.group(1).split(":"))
        days[-1].append((h * 3600 + mi * 60 + s, int(m.group(2)), m.group(1)))
points = [p for p in days[-1] if start <= p[2] <= end]
for (t0, s0, a), (t1, s1, b) in zip(points, points[1:]):
    if t1 > t0:
        print(f"{a}-{b} {(s1 - s0) / (t1 - t0):.3f} steps/s")
