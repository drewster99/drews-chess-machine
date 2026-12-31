#!/usr/bin/env python3
"""Every pair of competitors.json plays --games games (default 400) from the held-out openings, both colors, first-choice
moves, through the app's own --play-match. Pairs whose networks read
different board encodings, which --play-match refuses, play the same openings through cutechess-cli instead (via=cutechess).
Pairs already in round_robin.jsonl are skipped. A failed match stops the script."""
import itertools, json, os, pathlib, subprocess, sys

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261231-stockfish-ladder"))
import cutechess_match
from cutechess_match import binary, support

games = int(sys.argv[1]) if len(sys.argv) > 1 else 400
ledger = here / "round_robin.jsonl"
rows = [json.loads(l) for l in ledger.read_text().splitlines()] if ledger.exists() else []
done = {(r["run_a"], r["run_b"]) for r in rows}


def record(match, a, b):
    match.update(run_a=a["run"], run_b=b["run"])
    with open(ledger, "a") as f:
        f.write(json.dumps(match, sort_keys=True) + "\n")
    print(f"{a['run']} vs {b['run']}: {100 * match['score']:.1f}% (+{match['wins']} ={match['draws']} -{match['losses']}) {match['seconds']:.0f} s {match['via']}", flush=True)


for a, b in itertools.combinations(json.loads((here / "competitors.json").read_text()), 2):
    if (a["run"], b["run"]) in done:
        continue
    out = support / "Matches" / f"top15-{a['run']}-{a['step']}-vs-{b['run']}-{b['step']}-{games}games.json"
    if not out.exists():
        run = subprocess.run([binary, "--play-match", a["path"], "--match-against", b["path"], "--match-openings-corpus", "20261108-100629-lahw9i",
                              "--match-games", str(games), "--match-out", out], capture_output=True, text=True, env={**os.environ, "LLVM_PROFILE_FILE": "/dev/null"})
        if "the models read different inputs" in run.stdout + run.stderr:
            match = cutechess_match.play(a["run"], cutechess_match.dcm(a["run"], a["path"]), cutechess_match.dcm(b["run"], b["path"]), games, 5,
                                         f"top15-{a['run']}-{a['step']}-vs-{b['run']}-{b['step']}")
            record({**match, "via": "cutechess"}, a, b)
            continue
        if run.returncode:
            raise SystemExit(f"{a['run']} vs {b['run']}: exit {run.returncode}\n{run.stdout[-1500:]}\n{run.stderr[-1500:]}")
    match = json.loads(out.read_text())
    del match["game_records"]
    if match["games"] != games or match["a"]["path"] != a["path"] or match["b"]["path"] != b["path"]:
        raise SystemExit(f"{out.name} is not the match asked for")
    record({**match, "via": "play-match"}, a, b)
