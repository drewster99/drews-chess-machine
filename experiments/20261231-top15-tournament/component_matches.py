#!/usr/bin/env python3
"""Matches that isolate one part of the network or its training: two checkpoints at the same step whose runs differ in that
part (PAIRS, 2,000 games each), and round robins between differently shaped networks at one step (SHAPES, 1,000 games a
pair). Held-out openings, both colors, first choice, through --play-match. Results go to component_matches.jsonl; matches
already there are skipped. Checkpoints are found through the dashboard CSVs, which record each run's file at each step."""
import csv, itertools, json, os, pathlib, subprocess, sys
here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261231-stockfish-ladder"))
from cutechess_match import binary, support
models = support / "Models"
PAIRS = [  # variant run, base run, step
    ("nose2", "nose1", 32000), ("nose1", "fatty216", 32000), ("nose1", "fatconv98", 32000), ("fatconv98", "fatty216", 32000),
    ("fatty216", "fatty224", 32000), ("nt8y15x15", "nt8y3x3", 20000), ("se_sb", "se_none", 32000), ("se_att", "se_none", 32000),
    ("se_none", "nose1", 32000), ("rz0", "nose1", 32000), ("fc1leaky", "se_sb", 32000), ("lrBleaky", "lrB", 40000),
    ("lrBleakyall", "lrB", 40000), ("bsiluall", "lrB", 40000), ("lrBsilu_clip1", "lrB", 40000), ("rreplay", "bsiluall", 80000),
    ("relitefresh", "rreplay", 40000), ("relitefresh", "rreplay", 80000), ("lrB", "lrA", 40000), ("relitecyc_hilr", "relitecyc", 520000),
    ("lsC", "se_sb", 32000), ("lsmodeC", "lsmodeA", 38000), ("relitecyc_unlik", "relitecyc", 800000), ("relitecyc_fp32fix", "relitecyc", 450000),
]
SHAPES = {20000: ["v5", "qeu8", "qeu8b1128", "nt8y", "nt8y3x3", "nt8y15x15", "coxw", "b9x16se", "wxil"],
          120000: ["qeu8", "qeu8b1128", "nt8y", "mini2b", "coxw", "ykkk"]}
NEAR = {20000: 0, 120000: 10_000}  # the older runs' files near 120,000 are not on round steps
ledger = here / "component_matches.jsonl"


def checkpoint(run, step, slack=0):
    rows = [r for r in csv.DictReader(open(here.parents[1] / f"documentation/dashboards/data/{run}.csv")) if r.get("frozen_file") and (models / r["frozen_file"]).is_file()]
    row = min(rows, key=lambda r: abs(int(r["cum_step"]) - step))
    if abs(int(row["cum_step"]) - step) > slack:
        raise SystemExit(f"{run}: no file within {slack} of {step}")
    return int(row["cum_step"]), models / row["frozen_file"]


def play(kind, a, b, step, games, slack=0):
    name = f"{kind}-{a}-vs-{b}-{step // 1000}k"
    if name in done:
        return
    (step_a, file_a), (step_b, file_b) = checkpoint(a, step, slack), checkpoint(b, step, slack)
    out = support / "Matches" / f"component-{name}-{games}games.json"
    if not out.exists():
        run = subprocess.run([binary, "--play-match", file_a, "--match-against", file_b, "--match-openings-corpus", "20261108-100629-lahw9i",
                              "--match-games", str(games), "--match-out", out], capture_output=True, text=True, env={**os.environ, "LLVM_PROFILE_FILE": "/dev/null"})
        if run.returncode:
            raise SystemExit(f"{name}: exit {run.returncode}\n{run.stdout[-1500:]}\n{run.stderr[-1500:]}")
    match = json.loads(out.read_text())
    del match["game_records"]
    if match["games"] != games:
        raise SystemExit(f"{out.name} is not the match asked for")
    with open(ledger, "a") as f:
        f.write(json.dumps({**match, "name": name, "kind": kind, "run_a": a, "run_b": b, "at": step, "run_step_a": step_a, "run_step_b": step_b}, sort_keys=True) + "\n")
    print(f"{name}: {100 * match['score']:.1f}%, Elo {match['elo']:+.0f} ({match['elo_low']:+.0f} to {match['elo_high']:+.0f}), {match['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    done = {json.loads(l)["name"] for l in ledger.read_text().splitlines()} if ledger.exists() else set()
    for a, b, step in PAIRS:
        play("pair", a, b, step, 2000)
    for step, runs in SHAPES.items():
        for a, b in itertools.combinations(runs, 2):
            play("shape", a, b, step, 1000, NEAR[step])
    print("ALL MATCHES DONE", flush=True)
