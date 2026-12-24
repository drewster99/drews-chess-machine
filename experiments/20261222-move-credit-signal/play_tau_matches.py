#!/usr/bin/env python3
"""Plays the step-550,000 pairs at sampled temperatures (--play-match --match-tau), to see whether sampling changes
the first-choice verdict in matches-step550000-10000games.jsonl.

    play_tau_matches.py <frozen build name, e.g. DCM-3245-87a823ab>

Every pair is played at every level, 10,000 games (5,000 held-out openings, colors swapped), both sides at the same
schedule. One line per match is appended to matches-tau-step550000.jsonl: the app's summary without the games (the
whole file stays in ~/Library/Application Support/DrewsChessMachine/Matches/). A match already in the ledger is
skipped. Matches run one at a time, each only when no other --play-match is running (the other session's per-checkpoint
matches share the GPU with the trainer). After each match the trainer's log and the match's own log are searched for
[GPU-ERR]; one stops the script, as does any failed match.
"""
import json
import pathlib
import subprocess
import sys
import time

here = pathlib.Path(__file__).resolve().parent
support = pathlib.Path.home() / "Library/Application Support/DrewsChessMachine"
logs = pathlib.Path.home() / "Library/Logs/DrewsChessMachine"
TRAINER_LOG = logs / "dcm_log_20261223-183413.txt"  # mxrv_lambda095
OPENINGS = "20261108-100629-lahw9i"  # held-out elite games, October 2026
GAMES = 10_000
STEP = 550_000
LEDGER = here / "matches-tau-step550000.jsonl"
MODELS = {
    "uniform": f"20261222-mxrv-uniform-latest-step{STEP}.safetensors",
    "lambda08": f"20261222-mxrv-lambda08-latest-step{STEP}.safetensors",
    "rmxrv": f"20261201-mxrv-elite-unlik-latest-step{STEP}.safetensors",
}
PAIRS = [("uniform", "rmxrv"), ("lambda08", "rmxrv"), ("uniform", "lambda08")]
# (name, start, decay per ply, floor); the ply counts from the first move after the 8-ply opening.
LEVELS = [
    ("flat0.5", "0.5", "0", "0.5"),
    ("bot0.11", "0.11", "0.02", "0.01"),      # the Lichess bot's default schedule
    ("selfplay0.2", "0.2", "0.02", "0.02"),   # the self-play schedule the other session named
    ("first", "0.0001", "0", "0.0001"),       # repeat of the default: must reproduce the build-3240 result
]


def others_running():
    found = subprocess.run(["pgrep", "-f", "--", "--play-match"], capture_output=True, text=True).stdout.split()
    return bool(found)


def gpu_errors(path, start_size):
    if not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(start_size)
        return [line for line in f.read().decode(errors="replace").splitlines() if "[GPU-ERR]" in line]


def played():
    if not LEDGER.exists():
        return set()
    return {(m["pair"], m["level"]) for m in map(json.loads, LEDGER.read_text().splitlines())}


def main():
    build = sys.argv[1]
    binary = support / "FrozenBuilds" / f"{build}.app" / "Contents/MacOS/DrewsChessMachine"
    assert binary.exists(), binary
    done = played()
    for level, start, decay, floor in LEVELS:
        for a, b in PAIRS:
            pair = f"{a}-vs-{b}"
            if (pair, level) in done:
                continue
            if level == "first" and pair != "uniform-vs-rmxrv":
                continue  # one repeat shows whether the default changed
            while others_running():
                time.sleep(5)
            out = support / "Matches" / f"tau-{level}-mxrv-{pair}-step{STEP}.json"
            trainer_size = TRAINER_LOG.stat().st_size if TRAINER_LOG.exists() else 0
            before = set(logs.glob("dcm_log_*.txt"))
            if not out.exists():
                subprocess.run([binary, "--play-match", support / "Models" / MODELS[a], "--match-against", support / "Models" / MODELS[b],
                                "--match-openings-corpus", OPENINGS, "--match-games", str(GAMES), "--match-tau", f"{start},{decay},{floor}",
                                "--match-out", out], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               env={"HOME": str(pathlib.Path.home()), "LLVM_PROFILE_FILE": "/dev/null"})
            errors = gpu_errors(TRAINER_LOG, trainer_size)
            for new_log in set(logs.glob("dcm_log_*.txt")) - before:
                errors += gpu_errors(new_log, 0)
            if errors:
                raise SystemExit(f"[GPU-ERR] after {pair} at {level}: {errors[:3]}")
            match = json.loads(out.read_text())
            match.pop("game_records")
            match.pop("pair_scores")
            match["pair"], match["level"] = pair, level
            with LEDGER.open("a") as f:
                f.write(json.dumps(match) + "\n")
            elo = "none" if match["elo"] is None else f"{match['elo']:+.1f} [{match['elo_low']:+.1f}, {match['elo_high']:+.1f}]"
            print(f"{level:12} {pair:22} {match['wins']}/{match['draws']}/{match['losses']} score {match['score']:.4f} "
                  f"Elo {elo} plies {match['mean_plies']:.1f} {match['seconds']:.0f} s", flush=True)


main()
