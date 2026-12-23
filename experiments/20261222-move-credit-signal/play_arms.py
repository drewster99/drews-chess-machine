#!/usr/bin/env python3
"""Plays the two arms against each other at every judged checkpoint, 521,000 to 550,000: uniform against lambda08.

    play_arms.py        play what is missing, rewrite matches-uniform-vs-lambda08.jsonl, print each match and the total

Same match as play_matches.py (build, openings, 1,000 games, first-choice moves); wins are uniform's. The total's 95%
range is over the openings, as in match_table.py. The files with every game's moves stay in the app's Matches folder.
"""
import json, math, pathlib, statistics, subprocess

here = pathlib.Path(__file__).resolve().parent
support = pathlib.Path.home() / "Library/Application Support/DrewsChessMachine"
binary = support / "FrozenBuilds" / ((here / "match-build.txt").read_text().strip() + ".app") / "Contents/MacOS/DrewsChessMachine"
elo = lambda score: f"{-400 * math.log10(1 / score - 1):+.0f}" if 0 < score < 1 else "none"

matches = []
for step in range(521_000, 551_000, 1_000):
    out = support / "Matches" / f"mxrv-uniform-vs-lambda08-step{step}.json"
    if not out.exists():
        subprocess.run([binary, "--play-match", support / "Models" / f"20261222-mxrv-uniform-latest-step{step}.safetensors",
                        "--match-against", support / "Models" / f"20261222-mxrv-lambda08-latest-step{step}.safetensors",
                        "--match-openings-corpus", "20261108-100629-lahw9i", "--match-out", out], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       env={"HOME": str(pathlib.Path.home()), "LLVM_PROFILE_FILE": "/dev/null"})
    match = json.loads(out.read_text())
    if (match["a"]["trainer_step"], match["b"]["trainer_step"]) != (step, step):
        raise SystemExit(f"{out.name} does not hold step {step} of both arms")
    del match["game_records"]
    matches.append(match)
    print(f"{step:,}: {match['wins']} / {match['draws']} / {match['losses']}, {100 * match['score']:.1f}%, Elo {elo(match['score'])}", flush=True)
if len({(m["openings"]["fingerprint_sha256"], m["games"], json.dumps(m["temperature"], sort_keys=True), m["git"]) for m in matches}) != 1:
    raise SystemExit("the matches differ in openings, games, temperature or build")
(here / "matches-uniform-vs-lambda08.jsonl").write_text("".join(json.dumps(m, sort_keys=True) + "\n" for m in matches))
per_opening = [statistics.fmean(scores) for scores in zip(*(m["pair_scores"] for m in matches))]
mean, error = statistics.fmean(per_opening), 1.96 * statistics.stdev(per_opening) / math.sqrt(len(per_opening))
won, drawn, lost = (sum(m[k] for m in matches) for k in ("wins", "draws", "losses"))
print(f"all {len(matches)}: {won} / {drawn} / {lost}, {100 * mean:.1f}%, Elo {elo(mean)} [{elo(mean - error)}, {elo(mean + error)}]")
