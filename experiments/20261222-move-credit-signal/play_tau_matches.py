#!/usr/bin/env python3
"""Plays the step-550,000 pairs at sampled temperatures (--play-match --match-tau), to see whether sampling changes
the first-choice verdict in matches-step550000-10000games.jsonl.

    play_tau_matches.py <frozen build name, e.g. DCM-3245-87a823ab> [--step 510000] [--pairs a-vs-b,...] [--levels name,...]
(SIDE_LEVELS run only when named in --levels.)

--step plays another trainer step (default 550,000; ledger matches-tau-step<step>.jsonl); --pairs and --levels pick a
subset of the pairs (arm names from STEMS) and levels.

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
STEMS = {"uniform": "20261222-mxrv-uniform", "lambda08": "20261222-mxrv-lambda08", "lambda09": "20261222-mxrv-lambda09",
         "lambda095": "20261222-mxrv-lambda095", "rmxrv": "20261201-mxrv-elite-unlik"}
PAIRS = [("uniform", "rmxrv"), ("lambda08", "rmxrv"), ("uniform", "lambda08")]
# (name, start, decay per ply, floor); the ply counts from the first move after the 8-ply opening.
LEVELS = [
    ("flat0.5", "0.5", "0", "0.5"),
    ("bot0.11", "0.11", "0.02", "0.01"),      # the Lichess bot's default schedule
    ("selfplay0.2", "0.2", "0.02", "0.02"),   # the self-play schedule the other session named
    ("first", "0.0001", "0", "0.0001"),       # repeat of the default: must reproduce the build-3240 result
]
# One side hot, the other at first choice (--match-tau-a/-b, build 3249+): (name, A's schedule, B's schedule). With a
# network against itself (e.g. rmxrv-vs-rmxrv) it measures what sampling alone costs that network.
SIDE_LEVELS = [
    ("a0.5-bfirst", "0.5,0,0.5", "0.0001,0,0.0001"),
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


def option(args, flag):
    if flag not in args:
        return None
    i = args.index(flag)
    value = args[i + 1]
    del args[i:i + 2]
    return value


def played(ledger):
    if not ledger.exists():
        return set()
    return {(m["pair"], m["level"]) for m in map(json.loads, ledger.read_text().splitlines())}


def main():
    args = sys.argv[1:]
    step = int(option(args, "--step") or STEP)
    pairs = [tuple(p.split("-vs-")) for p in option(args, "--pairs").split(",")] if "--pairs" in args else PAIRS
    wanted = option(args, "--levels")
    levels = [(name, ["--match-tau", f"{start},{decay},{floor}"]) for name, start, decay, floor in LEVELS
              if wanted is None or name in wanted.split(",")]
    levels += [(name, ["--match-tau-a", a, "--match-tau-b", b]) for name, a, b in SIDE_LEVELS
               if wanted is not None and name in wanted.split(",")]
    build = args[0]
    ledger = here / f"matches-tau-step{step}.jsonl"
    models = {arm: f"{stem}-latest-step{step}.safetensors" for arm, stem in STEMS.items()}
    for a, b in pairs:
        assert (support / "Models" / models[a]).exists() and (support / "Models" / models[b]).exists(), (a, b, step)
    binary = support / "FrozenBuilds" / f"{build}.app" / "Contents/MacOS/DrewsChessMachine"
    assert binary.exists(), binary
    done = played(ledger)
    for level, temperature_flags in levels:
        for a, b in pairs:
            pair = f"{a}-vs-{b}"
            if (pair, level) in done:
                continue
            if level == "first" and step == STEP and pair != "uniform-vs-rmxrv":
                continue  # one repeat shows whether the default changed
            while others_running():
                time.sleep(5)
            out = support / "Matches" / f"tau-{level}-mxrv-{pair}-step{step}.json"
            trainer_size = TRAINER_LOG.stat().st_size if TRAINER_LOG.exists() else 0
            before = set(logs.glob("dcm_log_*.txt"))
            if not out.exists():
                subprocess.run([binary, "--play-match", support / "Models" / models[a], "--match-against", support / "Models" / models[b],
                                "--match-openings-corpus", OPENINGS, "--match-games", str(GAMES), *temperature_flags,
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
            with ledger.open("a") as f:
                f.write(json.dumps(match) + "\n")
            elo = "none" if match["elo"] is None else f"{match['elo']:+.1f} [{match['elo_low']:+.1f}, {match['elo_high']:+.1f}]"
            print(f"{level:12} {pair:22} {match['wins']}/{match['draws']}/{match['losses']} score {match['score']:.4f} "
                  f"Elo {elo} plies {match['mean_plies']:.1f} {match['seconds']:.0f} s", flush=True)


main()
