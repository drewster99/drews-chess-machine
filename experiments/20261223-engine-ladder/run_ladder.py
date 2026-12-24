#!/usr/bin/env python3
"""Plays checkpoints against the fixed engine ladder (--play-engines) and rates everything on one scale with Ordo.

    run_ladder.py <frozen build name, e.g. DCM-3252-abcdef12> [--arms uniform,lambda08,...] [--steps 510000,550000]
                  [--games 1000] [--ladder ladder.txt] [--rate-only]

Plan: documentation/plans-active/ENGINE_LADDER_PLAN.md. Each (arm, step) plays --games games against every engine in
the ladder file (held-out openings, colors swapped, first choice). One line per match is appended to ledger.jsonl (the
app's summary without the game records; the whole file stays in ~/Library/Application Support/DrewsChessMachine/
Matches/engines/). A match already in the ledger is skipped. Matches run one at a time, each only when no
--play-match or --play-engines is running; afterwards the trainer's log and any new app log are searched for
[GPU-ERR], and one stops the script, as does a failed match.

After the matches, games.pgn is written from every match file of the ledger and Ordo rates all players
(ratings.txt, ratings.csv), anchored at 0 on the ladder's first engine. Engines are named by executable, go limit
and options (Threads and Hash left out).
"""
import hashlib
import json
import pathlib
import subprocess
import sys
import time

here = pathlib.Path(__file__).resolve().parent
support = pathlib.Path.home() / "Library/Application Support/DrewsChessMachine"
logs = pathlib.Path.home() / "Library/Logs/DrewsChessMachine"
matches = support / "Matches" / "engines"
TRAINER_LOG = logs / "dcm_log_20261223-183413.txt"  # mxrv_lambda095
ORDO = "/Users/andrew/checkouts/Ordo/ordo"
OPENINGS = "20261108-100629-lahw9i"  # held-out elite games, October 2026
STEMS = {"uniform": "20261222-mxrv-uniform", "lambda08": "20261222-mxrv-lambda08", "lambda09": "20261222-mxrv-lambda09",
         "lambda095": "20261222-mxrv-lambda095", "rmxrv": "20261201-mxrv-elite-unlik"}
LAMBDA_STEPS = [500_000, 510_000, 520_000, 530_000, 540_000, 550_000]


def option(args, flag, default=None):
    if flag not in args:
        return default
    i = args.index(flag)
    value = args[i + 1]
    del args[i:i + 2]
    return value


def others_running():
    for pattern in ("--play-match", "--play-engines"):
        if subprocess.run(["pgrep", "-f", "--", pattern], capture_output=True, text=True).stdout.split():
            return True
    return False


def gpu_errors(path, start_size):
    if not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(start_size)
        return [line for line in f.read().decode(errors="replace").splitlines() if "[GPU-ERR]" in line]


def model_path(arm, step):
    # Every lambda run starts from R-mxrv's step-500,000 file: that is their shared step 500,000.
    stem = STEMS["rmxrv"] if step == 500_000 else STEMS[arm]
    return support / "Models" / f"{stem}-latest-step{step}.safetensors"


def player_name(arm, step):
    return f"rmxrv@{step}" if step == 500_000 else f"{arm}@{step}"


def play(binary, arm, step, games, ladder, ladder_id, ledger, done):
    name = player_name(arm, step)
    if name in done:
        return
    model = model_path(arm, step)
    assert model.exists(), model
    while others_running():
        time.sleep(5)
    out = matches / f"{name.replace('@', '-step')}-{ladder_id}-{games}g.json"
    trainer_size = TRAINER_LOG.stat().st_size if TRAINER_LOG.exists() else 0
    before = set(logs.glob("dcm_log_*.txt"))
    if not out.exists():
        subprocess.run([binary, "--play-engines", model, "--engines-file", ladder, "--engines-openings-corpus", OPENINGS,
                        "--engines-games", str(games), "--engines-out", out],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       env={"HOME": str(pathlib.Path.home()), "LLVM_PROFILE_FILE": "/dev/null"})
    errors = gpu_errors(TRAINER_LOG, trainer_size)
    for new_log in set(logs.glob("dcm_log_*.txt")) - before:
        errors += gpu_errors(new_log, 0)
    if errors:
        raise SystemExit(f"[GPU-ERR] after {name}: {errors[:3]}")
    match = json.loads(out.read_text())
    for opponent in match["opponents"]:
        opponent.pop("game_records")
        opponent.pop("pair_scores")
    match["player"], match["arm"], match["step"], match["ladder"], match["file"] = name, arm, step, ladder_id, str(out)
    with ledger.open("a") as f:
        f.write(json.dumps(match) + "\n")
    done.add(name)
    cells = [f"{o['label']} {100 * o['score']:.1f}%" for o in match["opponents"]]
    print(f"{name:18} " + " | ".join(cells) + f"  {match['seconds']:.0f} s", flush=True)


def engine_name(opponent):
    """The rating name of a ladder engine: executable, go limit and every option but Threads and Hash."""
    options = [f"{o['name']} {o['value']}" for o in opponent["options"] if o["name"] not in ("Threads", "Hash")]
    return " ".join([pathlib.Path(opponent["command"]).stem, opponent["go"], *options])


def rate(ledger, ladder_labels):
    entries = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    if not entries:
        return
    pgn = []
    anchor = None
    for entry in entries:
        match = json.loads(pathlib.Path(entry["file"]).read_text())
        for opponent in match["opponents"]:
            for game in opponent["game_records"]:
                engine = engine_name(opponent)
                if opponent["label"] == ladder_labels[0]:
                    anchor = engine
                white, black = (entry["player"], engine) if game["a_is_white"] else (engine, entry["player"])
                score = game["a_score"] if game["a_is_white"] else 1 - game["a_score"]
                result = {1: "1-0", 0: "0-1"}.get(score, "1/2-1/2")
                pgn.append(f'[White "{white}"]\n[Black "{black}"]\n[Result "{result}"]\n\n{result}\n')
    (here / "games.pgn").write_text("\n".join(pgn))
    subprocess.run([ORDO, "-q", "-p", here / "games.pgn", "-a", "0", "-A", anchor, "-W", "-D", "-s", "200",
                    "-o", here / "ratings.txt", "-c", here / "ratings.csv"], check=True)
    print((here / "ratings.txt").read_text())


def main():
    args = sys.argv[1:]
    arms = option(args, "--arms", "uniform,lambda08,lambda09,lambda095,rmxrv").split(",")
    steps = [int(s) for s in option(args, "--steps", ",".join(map(str, LAMBDA_STEPS))).split(",")]
    games = int(option(args, "--games", "1000"))
    ladder = pathlib.Path(option(args, "--ladder", str(here / "ladder.txt"))).resolve()
    rate_only = "--rate-only" in args
    if rate_only:
        args.remove("--rate-only")
    ladder_text = ladder.read_text()
    ladder_id = hashlib.sha256(ladder_text.encode()).hexdigest()[:8]
    labels = []  # the labels --play-engines gives, in ladder order
    for line in ladder_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = [f.split("=", 1) for f in line.split(";") if f.strip()]
        keys = {k.strip().lower(): v.strip() for k, v in fields}
        base = f"{pathlib.Path(keys['cmd']).stem} {keys.get('go', 'depth 1')}"
        label, n = base, 2
        while label in labels:
            label, n = f"{base} #{n}", n + 1
        labels.append(label)
    ledger = here / f"ledger-{ladder_id}.jsonl"
    if not rate_only:
        binary = support / "FrozenBuilds" / f"{args[0]}.app" / "Contents/MacOS/DrewsChessMachine"
        assert binary.exists(), binary
        matches.mkdir(parents=True, exist_ok=True)
        done = {json.loads(line)["player"] for line in ledger.read_text().splitlines()} if ledger.exists() else set()
        for step in steps:
            for arm in arms:
                if step == 500_000 and arm != arms[0]:
                    continue  # the shared start is one player
                if not model_path(arm, step).exists():
                    print(f"skip {arm}@{step}: no checkpoint", flush=True)
                    continue
                play(binary, arm, step, games, ladder, ladder_id, ledger, done)
    rate(ledger, labels)


main()
