#!/usr/bin/env python3
"""Each checkpoint's match against R-mxrv beside its puzzle score.

    match_table.py <run> [<first step> <last step>] [--games <n>]

--games <n> reads the ledger play_matches.py --apart keeps for matches of n games.

Per checkpoint: the large-set pElo of both networks, then the match (matches-<run>.jsonl). The last row takes all listed
checkpoints together. Its 95% range is over the openings, each opening's score averaged over the matches first: every
match uses the same openings and neighboring checkpoints are alike, so the games are not independent observations.
"""
import json, math, pathlib, statistics, sys

here = pathlib.Path(__file__).resolve().parent
arguments = sys.argv[1:]
suffix = ""
if "--games" in arguments:
    at = arguments.index("--games")
    suffix = f"-{int(arguments[at + 1])}games"
    del arguments[at:at + 2]
run = arguments[0]
first, last = (int(a) for a in arguments[1:3]) if len(arguments) > 1 else (0, 10**9)


def puzzles(path):
    rows = (json.loads(line) for line in path.read_text().splitlines())
    return {int(pathlib.Path(r["model"]).stem.rsplit("step", 1)[1]): r["pElo"] for r in rows if "-step" in r["model"]}


def elo(score):
    return f"{-400 * math.log10(1 / score - 1):+.0f}" if 0 < score < 1 else "none"


def spread(scores):
    mean, error = statistics.fmean(scores), statistics.stdev(scores) / math.sqrt(len(scores))
    return f"{100 * mean:.1f}% | {elo(mean)} | {elo(mean - 1.96 * error)} to {elo(mean + 1.96 * error)}"


arm, control = puzzles(here / f"large_probe-{run}.jsonl"), puzzles(here / "../20261201-mxrv-5x3x3-elite/large_probe.jsonl")
matches = [json.loads(line) for line in (here / f"matches-{run}{suffix}.jsonl").read_text().splitlines()]
matches = sorted((m for m in matches if first <= m["a"]["trainer_step"] <= last), key=lambda m: m["a"]["trainer_step"])
if len({(m["openings"]["fingerprint_sha256"], m["games"], json.dumps(m["temperature"], sort_keys=True), m["git"]) for m in matches}) != 1:
    raise SystemExit("the matches differ in openings, games, temperature or build")

print(f"| step | puzzles: R-mxrv | {run} | difference | games: won / drawn / lost | score | Elo | 95% range |\n|---|---|---|---|---|---|---|---|")
leads = []
for m in matches:
    step = m["a"]["trainer_step"]
    leads.append(arm[step] - control[step])
    print(f"| {step:,} | {control[step]:.0f} | {arm[step]:.0f} | {leads[-1]:+.0f} | {m['wins']} / {m['draws']} / {m['losses']} | {spread(m['pair_scores'])} |")
per_opening = [statistics.fmean(scores) for scores in zip(*(m["pair_scores"] for m in matches))]
won, drawn, lost = (sum(m[k] for m in matches) for k in ("wins", "draws", "losses"))
print(f"| all {len(matches)} | | | {statistics.fmean(leads):+.0f} | {won} / {drawn} / {lost} | {spread(per_opening)} |")
