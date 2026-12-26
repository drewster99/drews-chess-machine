#!/usr/bin/env python3
"""Plays each arm checkpoint against R-mxrv's checkpoint at the same trainer step: 1,000 games, 500 openings twice.

    play_matches.py [options] <run> [<run> ...]   play every match not yet in the run's ledger, then stop

    --games <n>        n games, n / 2 openings. A ledger holds matches of one length only.
    --apart            for a second match length: ledger matches-<run>-<n>games.jsonl, match files ...-<n>games.json
    --first-step <n>   leave out the checkpoints before step n
    --last-step <n>    where --follow ends (550,000 unless given)
    --follow           repeat until every run's last-step checkpoint has been played

On battery power no match is started until the Mac is plugged in again.

One line per match is appended to matches-<run>.jsonl: the app's own summary without the games. The whole file, with
every game's moves, is kept in ~/Library/Application Support/DrewsChessMachine/Matches/. The build is match-build.txt.
A match that fails stops the script: a gap must be noticed, not skipped.
"""
import argparse, json, pathlib, re, subprocess, time

here = pathlib.Path(__file__).resolve().parent
support = pathlib.Path.home() / "Library/Application Support/DrewsChessMachine"
binary = support / "FrozenBuilds" / ((here / "match-build.txt").read_text().strip() + ".app") / "Contents/MacOS/DrewsChessMachine"
CONTROL = "20261201-mxrv-elite-unlik-latest-step{}.safetensors"
OPENINGS = "20261108-100629-lahw9i"  # held-out elite games, October 2026
POLL_SECONDS = 60


def ledger(run):
    return here / f"matches-{run}{suffix}.jsonl"


def played(run):
    return {json.loads(line)["a"]["trainer_step"] for line in ledger(run).read_text().splitlines()} if ledger(run).exists() else set()


def waiting(run):
    name = re.compile(rf"20261222-mxrv-{re.escape(run)}-latest-step(\d+)\.safetensors")
    steps = sorted(int(m[1]) for p in (support / "Models").iterdir() if (m := name.fullmatch(p.name)))
    done = played(run)
    return [s for s in steps if s % 1000 == 0 and s >= options.first_step and s not in done]


def elo(value):
    return "none" if value is None else f"{value:+.0f}"  # none: a score of 0% or 100% has no finite Elo


def wait_for_wall_power():
    while "AC Power" not in subprocess.run(["pmset", "-g", "batt"], check=True, capture_output=True, text=True).stdout.splitlines()[0]:
        time.sleep(POLL_SECONDS)


def play(run, step):
    folder = support / "Matches"
    folder.mkdir(exist_ok=True)
    out = folder / f"mxrv-{run}-vs-mxrv-step{step}{suffix}.json"
    if not out.exists():  # an earlier call may have ended between the match and its line
        wait_for_wall_power()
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


parser = argparse.ArgumentParser(usage=__doc__)
parser.add_argument("runs", nargs="+")
parser.add_argument("--games", type=int, default=1000)
parser.add_argument("--apart", action="store_true")
parser.add_argument("--first-step", type=int, default=0)
parser.add_argument("--last-step", type=int, default=550_000)
parser.add_argument("--follow", action="store_true")
options = parser.parse_args()
games, runs = options.games, options.runs
suffix = f"-{games}games" if options.apart else ""
for run in runs:
    if ledger(run).exists() and {json.loads(line)["games"] for line in ledger(run).read_text().splitlines()} - {games}:
        raise SystemExit(f"{ledger(run).name} holds matches of another length than {games} games")
while True:
    for run in runs:
        for step in waiting(run):
            play(run, step)
    if not options.follow or all(options.last_step in played(run) for run in runs):
        break
    time.sleep(POLL_SECONDS)
