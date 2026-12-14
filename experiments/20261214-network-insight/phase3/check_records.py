#!/usr/bin/env python3
"""Acceptance checks of the phase-3 probe records and history (V-F2 totals, V-A1 raster):
1. every listed checkpoint has a record + companion named by model_id and trainer step, and the companion's solved
   count (top-1) and pElo equal R-mxrv's large_probe.jsonl line for the same model file;
2. with --positions <jsonl>..., the history raster's rows equal --probe-positions-out's expectedRank (clamped to 255)
   per puzzle ID at those checkpoints.
usage: check_records.py <checkpoints.json> <records dir> <large_probe.jsonl> [<history dir> <positions.jsonl>...]"""
import json, os, sys

listing, records, probes = sys.argv[1:4]
entries = json.load(open(listing))["entries"]
by_model = {}
for line in open(probes):
    r = json.loads(line)
    by_model[r["model"]] = r
bad = 0
for e in entries:
    comp = os.path.join(records, f"{e['model_id']}-step{e['trainer_step']}.lichess-large.json")
    if not os.path.exists(comp) or not os.path.exists(comp[:-5] + ".bin"):
        print("MISSING", comp); bad += 1; continue
    c = json.load(open(comp))
    p = by_model[e["path"]]
    if c["model_file_sha256"] != e["sha256"] or c["solved"] != p["argmaxCorrect"] or abs((c.get("pelo") or 0) - p["pElo"]) > 1e-6:
        print("MISMATCH", e["trainer_step"], c["solved"], p["argmaxCorrect"], c.get("pelo"), p["pElo"]); bad += 1
print(f"{len(entries)} checkpoints checked, {bad} problems")
if len(sys.argv) > 4:
    hist = sys.argv[4]
    head = json.load(open(os.path.join(hist, "raster.json")))
    steps, n = head["steps"], head["puzzles"]
    raster = open(os.path.join(hist, "raster.bin"), "rb").read()
    ids = [json.loads(l)["id"] for l in open(os.path.join(hist, "puzzles.jsonl"))]
    row_of = {pid: i for i, pid in enumerate(ids)}
    step_of_model = {e["path"]: e["trainer_step"] for e in entries}
    for path in sys.argv[5:]:
        mism = checked = 0
        for line in open(path):
            d = json.loads(line)
            k = steps.index(step_of_model[d["model"]])
            i = row_of[d["puzzleId"]]
            checked += 1
            if raster[i * len(steps) + k] != min(d["expectedRank"], 255):
                mism += 1
        print(f"{path}: {checked} puzzles, {mism} raster mismatches")
        bad += mism
sys.exit(1 if bad else 0)
