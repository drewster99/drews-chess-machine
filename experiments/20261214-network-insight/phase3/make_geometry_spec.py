#!/usr/bin/env python3
"""B4 input: the paired per-puzzle records of the Engram ray runs (E-0031) at every step where a run has its intact
and memory-off records and R-mxrv has a record from the same build. The records are copied (byte-identical, checked)
into Insight/engram-geometry/records/ so the analysis never depends on the scratch folder they were rebuilt in, and
the spec naming the copies is written beside them (and to this folder).

usage: make_geometry_spec.py <positions folder>"""
import hashlib, json, os, shutil, sys

SRC = sys.argv[1]
DEST = os.path.expanduser("~/Library/Application Support/DrewsChessMachine/Insight/engram-geometry/records")
BUILD = "DCM-2896-036c2a81"
RUNS = ["rays", "rays-tall", "early-rays-tall", "rays-file", "file-every-block"]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def copy(run, name):
    src = os.path.join(SRC, run, name)
    dst = os.path.join(DEST, run, name)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        shutil.copyfile(src, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
    assert sha(src) == sha(dst), dst
    return dst


baseline = {int(n.split("-")[0]) for n in os.listdir(os.path.join(SRC, "rmxrv")) if n.endswith(f"-intact-{BUILD}.bin")}
spec = []
for run in RUNS:
    names = set(os.listdir(os.path.join(SRC, run)))
    steps = sorted(int(n.split("-")[0]) for n in names if n.endswith(f"-intact-{BUILD}.bin"))
    for step in steps:
        on, off = f"{step}-intact-{BUILD}.bin", f"{step}-off-{BUILD}.bin"
        if off in names and step in baseline:
            spec.append({"run": run, "step": step, "on": copy(run, on), "off": copy(run, off),
                         "baseline": copy("rmxrv", f"{step}-intact-{BUILD}.bin")})
out = json.dumps(spec, indent=1)
with open(os.path.join(os.path.dirname(DEST), "spec.json"), "w") as f:
    f.write(out)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "geometry-spec.json"), "w") as f:
    f.write(out)
for run in RUNS:
    print(run, [c["step"] for c in spec if c["run"] == run])
