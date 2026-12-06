#!/usr/bin/env python3
"""Per-1000-step table for R-mxrv (no comparison run: it is a baseline for later tests, owner 2026-11-30).

lichess-wide from each checkpoint's embedded dcm_test_set_results; lichess-large probed once per checkpoint and kept
in large_probe.jsonl; training columns from the session logs' [REPLAY] step lines.
Usage: table.py [from_step] [to_step]
"""
import json, os, re, subprocess, sys
sys.path.insert(0, "/Users/andrew/cursor/drews-chess-machine/scripts"); import dcm_arch
X = os.path.dirname(os.path.abspath(__file__))
M = os.path.expanduser("~/Library/Application Support/DrewsChessMachine/Models/")
STEM = "20261201-mxrv-elite-unlik-latest"
# Session logs of the run's segments, in order (stdout is block-buffered).
LOGS = ["dcm_log_20261130-221309.txt", "dcm_log_20261130-222312.txt", "dcm_log_20261201-184016.txt",
        "dcm_log_20261204-081726.txt", "dcm_log_20261205-002505.txt", "dcm_log_20261206-110019.txt"]
BIN = os.path.expanduser("~/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-2701-e5e79ab2.app/Contents/MacOS/DrewsChessMachine")
LARGE = os.path.expanduser("~/Library/Application Support/DrewsChessMachine/OpsScripts/lichess_probes_large.json")
LO = int(sys.argv[1]) if len(sys.argv) > 1 else 0
HI = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9

def log_lines():
    out = {}
    for log in LOGS:
        for l in open(os.path.expanduser(f"~/Library/Logs/DrewsChessMachine/{log}"), errors="replace"):
            if "[REPLAY] step=" in l and (m := re.search(r"trainerStep=(\d+)", l)) and int(m.group(1)) % 1000 == 0:
                out[int(m.group(1))] = dict(re.findall(r"(\w+)=([-\d.e+]+)", l))
    return out

def wide(s):
    fn = f"{M}{STEM}-step{s}.safetensors"
    if not os.path.exists(fn): return None
    r = json.loads(dcm_arch.read_header(fn)[0]["__metadata__"]["dcm_test_set_results"])
    w = [t for t in r["sets"] if t["id"] == "lichess-wide"][0]
    return (w["pelo"], w["nll"])

def large_probe(s):
    path = f"{X}/large_probe.jsonl"
    rows = {}
    if os.path.exists(path):
        for l in open(path):
            d = json.loads(l); rows[int(re.search(r"step(\d+)\.safetensors", d["model"]).group(1))] = d
    f = f"{M}{STEM}-step{s}.safetensors"
    if s not in rows and os.path.exists(f):
        tmp = f"{X}/.probe_{s}.jsonl"
        subprocess.run([BIN, "--probe-model", f, "--probe-set-file", LARGE, "--probe-out", tmp], check=True, capture_output=True)
        line = open(tmp).readline(); os.remove(tmp)
        with open(path, "a") as out: out.write(line if line.endswith("\n") else line + "\n")
        rows[s] = json.loads(line)
    return rows.get(s)

v = lambda x, f: format(x, f) if x is not None else ""
F = log_lines()
cols = ["step", "wide pElo", "wide NLL", "large pElo", "large NLL", "large top-1", "large top-5",
        "loss", "pLoss", "vLoss", "pEnt", "pD", "gNorm", "LR", "ms/step", "buffer avg plies/game"]
print("| " + " | ".join(cols) + " |"); print("|" + "---:|" * len(cols))
for s in sorted(k for k in F if LO <= k <= HI):
    f, w, p = F[s], wide(s), large_probe(s)
    row = [f"{s:,}", v(w and w[0], ".1f"), v(w and w[1], ".3f"), v(p and p["pElo"], ".1f"), v(p and p["nll"], ".4f"),
           v(p and p["argmaxCorrect"], ","), v(p and p["top5Correct"], ","),
           f["loss"], f["pLoss"], f["vLoss"], f["pEnt"], f["pD"], f["gNorm"], f["lr"], f"{float(f['ms']):.0f}",
           f"{int(f['plies']) / int(f['games']):.1f}"]
    print("| " + " | ".join(row) + " |")
