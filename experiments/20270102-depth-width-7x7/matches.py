#!/usr/bin/env python3
"""4x64 against 1x128 at every 1,000 trainer steps to 300,000, 10,000 games each; wins and Elo are 4x64's.

    matches.py            play every step both arms have saved, then stop
    matches.py --follow <pid> <pid>   wait for missing steps until both trainers have ended

Finished matches are kept in matches.jsonl and never replayed. Files with every game's moves stay in the app's Matches folder."""
import json, os, pathlib, shutil, subprocess, sys, time

here = pathlib.Path(__file__).resolve().parent
support = pathlib.Path.home() / "Library/Application Support/DrewsChessMachine"
binary = support / "FrozenBuilds/DCM-3240-f4e179df.app/Contents/MacOS/DrewsChessMachine"
ledger = here / "matches.jsonl"
GAMES, LAST = 10_000, 300_000
LOW_DISK = 8 * 2**30  # the same floor as disk_guard.py


def model(arm, step):
    return support / "Models" / f"{here.name}-{arm}-latest-step{step}.safetensors"


def play(step):
    out = support / "Matches" / f"{here.name}-step{step}-{GAMES}games.json"
    if not out.exists():
        run = subprocess.run([binary, "--play-match", model("4x64", step), "--match-against", model("1x128", step),
                              "--match-openings-corpus", "20261108-100629-lahw9i", "--match-games", str(GAMES), "--match-out", out],
                             capture_output=True, text=True, env={**os.environ, "LLVM_PROFILE_FILE": "/dev/null"})
        if run.returncode:
            raise SystemExit(f"step {step}: exit {run.returncode}\n{run.stdout[-1500:]}\n{run.stderr[-1500:]}")
    match = json.loads(out.read_text())
    if (match["a"]["trainer_step"], match["b"]["trainer_step"], match["games"]) != (step, step, GAMES):
        raise SystemExit(f"{out.name} is not the match asked for")
    del match["game_records"]
    with open(ledger, "a") as f:
        f.write(json.dumps({**match, "step": step}, sort_keys=True) + "\n")
    print(f"{time.strftime('%F %T')} {step:,}: {100 * match['score']:.1f}%, Elo {match['elo']:+.0f} "
          f"({match['elo_low']:+.0f} to {match['elo_high']:+.0f}), {match['seconds']:.0f} s", flush=True)


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


follow = "--follow" in sys.argv[1:]
trainers = [int(pid) for pid in sys.argv[2:]] if follow else []
done = {json.loads(line)["step"] for line in ledger.read_text().splitlines()} if ledger.exists() else set()
while True:
    ended = not any(alive(pid) for pid in trainers)  # read before looking for files, so the last ones are not missed
    for step in range(1_000, LAST + 1, 1_000):
        if step not in done and model("4x64", step).exists() and model("1x128", step).exists():
            while shutil.disk_usage(here).free < LOW_DISK:
                time.sleep(30)
            play(step)
            done.add(step)
    if not follow or ended or len(done) == LAST // 1_000:
        break
    time.sleep(30)
print(f"{len(done)} of {LAST // 1_000} matches done", flush=True)
