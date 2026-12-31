#!/usr/bin/env python3
"""Follow-up matches for questions the round robin cannot answer because its checkpoints sit at different steps: the same
two networks at the same step, or one network early against late. 2,000 games each (held-out openings, both colors, first
choice) through --play-match; results go to equal_footing.jsonl. Matches already there are skipped."""
import json, os, pathlib, subprocess, sys
here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261231-stockfish-ladder"))
from cutechess_match import binary, support
models, games = support / "Models", 2000
matches = [  # name, a, b
    ("memory-vs-baseline-508k", "20261211-mxrv-file-every-block-step0-latest-step508000", "20261201-mxrv-elite-unlik-latest-step508000"),
    ("rmxrv-954k-vs-508k", "20261201-mxrv-elite-unlik-latest-step954000", "20261201-mxrv-elite-unlik-latest-step508000"),
    ("relitecyc-760k-vs-410k", "20261011-zlra-elitecyc-latest-step760000", "20261011-zlra-elitecyc-latest-step410000"),
    ("selfplay-Ejp0-vs-seed", "../KeptSelfPlayModels/Ejp0/20260727-1-Ejp0-1-step20241-promote-20260809-021726", "20260806-Qeu8sp-seed-from-step1300000"),
    ("selfplay-Ejp0r1-vs-seed", "../KeptSelfPlayModels/Ejp0r1/20260727-1-Ejp0-4-step104903-promote-20260808-051503", "20260806-Qeu8sp-seed-from-step1300000"),
    ("selfplay-final-champion-vs-seed", "../KeptSelfPlayModels/Ejp0/20260727-1-Ejp0-66-step1183795-promote-20260830-185905", "20260806-Qeu8sp-seed-from-step1300000"),
]
ledger = here / "equal_footing.jsonl"
done = {json.loads(l)["name"] for l in ledger.read_text().splitlines()} if ledger.exists() else set()
for name, a, b in matches:
    if name in done:
        continue
    out = support / "Matches" / f"equal-footing-{name}-{games}games.json"
    if not out.exists():
        run = subprocess.run([binary, "--play-match", models / f"{a}.safetensors", "--match-against", models / f"{b}.safetensors",
                              "--match-openings-corpus", "20261108-100629-lahw9i", "--match-games", str(games), "--match-out", out],
                             capture_output=True, text=True, env={**os.environ, "LLVM_PROFILE_FILE": "/dev/null"})
        if run.returncode:
            raise SystemExit(f"{name}: exit {run.returncode}\n{run.stdout[-1500:]}\n{run.stderr[-1500:]}")
    match = json.loads(out.read_text())
    del match["game_records"]
    if match["games"] != games:
        raise SystemExit(f"{out.name} is not the match asked for")
    with open(ledger, "a") as f:
        f.write(json.dumps({**match, "name": name}, sort_keys=True) + "\n")
    print(f"{name}: {100 * match['score']:.1f}%, Elo {match['elo']:+.0f} ({match['elo_low']:+.0f} to {match['elo_high']:+.0f}), {match['seconds']:.0f} s", flush=True)
