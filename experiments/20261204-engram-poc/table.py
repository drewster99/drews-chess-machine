#!/usr/bin/env python3
"""Per-1000-step table for an Engram POC arm against R-mxrv at the matching step.

Usage: table.py a|b|c|d|e|f|g|h [from_step] [to_step]. Arm b starts at R-mxrv's step 0; arm a continues R-mxrv's trainer clock
from 420,000. Both compare with R-mxrv at the same trainer step. lichess-wide from each checkpoint's embedded test-set results; lichess-large probed once per
checkpoint with the frozen build and kept in large_probe-<arm>.jsonl; training columns from the arm's session logs.
R-mxrv's numbers come from its own large_probe.jsonl and checkpoints (experiments/20261201-mxrv-5x3x3-elite).
"""
import json, os, re, subprocess, sys
sys.path.insert(0, "/Users/andrew/cursor/drews-chess-machine/scripts"); import dcm_arch
X = os.path.dirname(os.path.abspath(__file__))
MX = os.path.join(X, "..", "20261201-mxrv-5x3x3-elite")
M = os.path.expanduser("~/Library/Application Support/DrewsChessMachine/Models/")
ARM = sys.argv[1]
OFFSET = 0   # both arms log R-mxrv's trainer step (a continues R-mxrv's clock from 420,000)
STEM = f"20261204-engram-poc-{ARM}-latest"
MX_STEM = "20261201-mxrv-elite-unlik-latest"
LOGS = {"a": ["dcm_log_20261204-202524.txt"], "b": ["dcm_log_20261204-173723.txt"],
        "c": ["dcm_log_20261204-204131.txt"], "d": ["dcm_log_20261205-024051.txt"], "e": ["dcm_log_20261205-102134.txt"], "f": ["dcm_log_20261205-204352.txt"], "g": ["dcm_log_20261205-213517.txt", "dcm_log_20261206-122722.txt"], "h": ["dcm_log_20261206-140405.txt"]}[ARM]   # session logs of the arm's segments, in order
# Each arm is probed with the build it trains on.
BIN = os.path.expanduser("~/Library/Application Support/DrewsChessMachine/FrozenBuilds/"
                         + {"a": "DCM-2833-4af774d5", "b": "DCM-2826-4a5af699", "c": "DCM-2826-4a5af699", "d": "DCM-2848-93af3327", "e": "DCM-2848-93af3327", "f": "DCM-2861-c700f54f", "g": "DCM-2870-82f210cb", "h": "DCM-2870-82f210cb"}[ARM] + ".app/Contents/MacOS/DrewsChessMachine")
LARGE = os.path.expanduser("~/Library/Application Support/DrewsChessMachine/OpsScripts/lichess_probes_large.json")
LO = int(sys.argv[2]) if len(sys.argv) > 2 else 0
HI = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9

def log_lines():
    out = {}
    for log in LOGS:
        for l in open(os.path.expanduser(f"~/Library/Logs/DrewsChessMachine/{log}"), errors="replace"):
            if "[REPLAY] step=" in l and (m := re.search(r"trainerStep=(\d+)", l)) and int(m.group(1)) % 1000 == 0:
                out[int(m.group(1))] = dict(re.findall(r"(\w+)=([-\d.e+]+)", l))
    return out

def engram_lines():
    out = {}
    for log in LOGS:
        for l in open(os.path.expanduser(f"~/Library/Logs/DrewsChessMachine/{log}"), errors="replace"):
            if "[ENGRAM] step" in l and (m := re.search(r"trainerStep=(\d+)", l)) and int(m.group(1)) % 1000 == 0:
                g = re.search(r"gate=mean:([-\d.e]+),std:([-\d.e]+)", l)
                c = re.search(r"contrib=([-\d.e]+)", l)
                mx = [float(x) for x in re.findall(r"/max:([-\d.e]+)", l)]
                out[int(m.group(1))] = (g and float(g.group(1)), g and float(g.group(2)), c and float(c.group(1)),
                                        max(mx) if mx else None)
    return out

def wide(fn):
    if not os.path.exists(fn): return None
    r = json.loads(dcm_arch.read_header(fn)[0]["__metadata__"]["dcm_test_set_results"])
    w = [t for t in r["sets"] if t["id"] == "lichess-wide"][0]
    return (w["pelo"], w["nll"])

def probes(path):
    rows = {}
    if os.path.exists(path):
        for l in open(path):
            d = json.loads(l); rows[int(re.search(r"step(\d+)\.safetensors", d["model"]).group(1))] = d
    return rows

def large_probe(s):
    path = f"{X}/large_probe-{ARM}.jsonl"
    rows = probes(path)
    f = f"{M}{STEM}-step{s}.safetensors"
    if s not in rows and os.path.exists(f):
        tmp = f"{X}/.probe_{ARM}_{s}.jsonl"
        subprocess.run([BIN, "--probe-model", f, "--probe-set-file", LARGE, "--probe-out", tmp], check=True, capture_output=True)
        line = open(tmp).readline(); os.remove(tmp)
        with open(path, "a") as out: out.write(line if line.endswith("\n") else line + "\n")
        rows[s] = json.loads(line)
    return rows.get(s)

v = lambda x, f: format(x, f) if x is not None else ""
MXP = probes(os.path.join(MX, "large_probe.jsonl"))
F = log_lines()
A = f"POC-{ARM.upper()}"
E = engram_lines()
cols = ["trainer step", "LR",
        f"large pElo {A}", "large pElo R-mxrv", f"large NLL {A}", "large NLL R-mxrv",
        f"wide pElo {A}", "wide pElo R-mxrv",
        f"{A} loss", f"{A} policy loss", f"{A} value loss", f"{A} pD", f"{A} gNorm",
        "gate α mean", "gate α std", "memory contribution", "max table row norm", f"{A} ms/step"]
print("| " + " | ".join(cols) + " |"); print("|" + "---:|" * len(cols))
for s in sorted(k for k in F if LO <= k <= HI):
    f, w, p = F[s], wide(f"{M}{STEM}-step{s}.safetensors"), large_probe(s)
    ms = s + OFFSET
    mw, mp = wide(f"{M}{MX_STEM}-step{ms}.safetensors"), MXP.get(ms)
    e = E.get(s, (None, None, None, None))
    row = [f"{s:,}", f["lr"],
           v(p and p["pElo"], ".1f"), v(mp and mp["pElo"], ".1f"), v(p and p["nll"], ".4f"), v(mp and mp["nll"], ".4f"),
           v(w and w[0], ".1f"), v(mw and mw[0], ".1f"),
           f["loss"], f["pLoss"], f["vLoss"], f["pD"], f["gNorm"],
           v(e[0], ".3f"), v(e[1], ".3f"), v(e[2], ".3f"), v(e[3], ".3f"), f"{float(f['ms']):.0f}"]
    print("| " + " | ".join(row) + " |")
