#!/usr/bin/env python3
"""Plays each arm checkpoint against R-mxrv's checkpoint at the same trainer step: 1,000 games, 500 openings twice.
With --games <n> before the runs: n games, n / 2 openings. A run keeps one number of games for all its checkpoints.

    play_matches.py <run> [<run> ...]            play every match not yet in matches-<run>.jsonl, then stop
    play_matches.py <run> [<run> ...] --follow   repeat until every run's 550,000 checkpoint has been played

One line per match is appended to matches-<run>.jsonl: the app's own summary without the games. The whole file, with
every game's moves, is kept in ~/Library/Application Support/DrewsChessMachine/Matches/. The build is match-build.txt.
A match that fails stops the script: a gap must be noticed, not skipped.
"""
import json, pathlib, re, subprocess, sys, time

here = pathlib.Path(__file__).resolve().parent
support = pathlib.Path.home() / "Library/Application Support/DrewsChessMachine"
binary = support / "FrozenBuilds" / ((here / "match-build.txt").read_text().strip() + ".app") / "Contents/MacOS/DrewsChessMachine"
CONTROL = "20261201-mxrv-elite-unlik-latest-step{}.safetensors"
OPENINGS = "20261108-100629-lahw9i"  # held-out elite games, October 2026
LAST_STEP = 550_000
POLL_SECONDS = 60


def ledger(run):
    return here / f"matches-{run}.jsonl"


def played(run):
    return {json.loads(line)["a"]["trainer_step"] for line in ledger(run).read_text().splitlines()} if ledger(run).exists() else set()


def waiting(run):
    name = re.compile(rf"20261222-mxrv-{re.escape(run)}-latest-step(\d+)\.safetensors")
    steps = sorted(int(m[1]) for p in (support / "Models").iterdir() if (m := name.fullmatch(p.name)))
    done = played(run)
    return [s for s in steps if s % 1000 == 0 and s not in done]


def elo(value):
    return "none" if value is None else f"{value:+.0f}"  # none: a score of 0% or 100% has no finite Elo


def play(run, step):
    folder = support / "Matches"
    folder.mkdir(exist_ok=True)
    out = folder / f"mxrv-{run}-vs-mxrv-step{step}.json"
    if not out.exists():  # an earlier call may have ended between the match and its line
        subprocess.run([binary, "--play-match", support / "Models" / f"20261222-mxrv-{run}-latest-step{step}.safetensors",
                        "--match-against", support / "Models" / CONTROL.format(step), "--match-openings-corpus", OPENINGS,
                        "--match-games", str(games), "--match-out", out], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       env={"HOME": str(pathlib.Path.home()), "LLVM_PROFILE_FILE": "/dev/null"})
    match = json.loads(out.read_text())
    if (match["a"]["trainer_step"], match["b"]["trainer_step"]) != (step, step):
        raise SystemExit(f"{out.name}: the files hold steps {match['a']['trainer_step']} and {match['b']['trainer_step']}, not {step}")
    if match["games"] != games:
        raise SystemExit(f"{out.name} holds {match['games']} games, not {games}")
    del match["game_records"]
    with open(ledger(run), "a") as f:
        f.write(json.dumps(match, sort_keys=True) + "\n")
    print(f"{time.strftime('%F %T')} {run} {step}: {100 * match['score']:.1f}% (+{match['wins']} ={match['draws']} -{match['losses']}), "
          f"Elo {elo(match['elo'])} [{elo(match['elo_low'])}, {elo(match['elo_high'])}], {match['seconds']:.0f} s", flush=True)


arguments = sys.argv[1:]
games = 1000
if arguments[:1] == ["--games"]:
    games, arguments = int(arguments[1]), arguments[2:]
runs = [a for a in arguments if a != "--follow"]
if not runs or any(a.startswith("-") for a in runs):
    raise SystemExit(__doc__)
for run in runs:
    if ledger(run).exists() and {json.loads(line)["games"] for line in ledger(run).read_text().splitlines()} - {games}:
        raise SystemExit(f"{ledger(run).name} holds matches of another length than {games} games")
while True:
    for run in runs:
        for step in waiting(run):
            play(run, step)
    if "--follow" not in sys.argv or all(LAST_STEP in played(run) for run in runs):
        break
    time.sleep(POLL_SECONDS)
