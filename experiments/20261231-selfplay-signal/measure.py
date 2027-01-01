#!/usr/bin/env python3
"""Does the change in a network's own value spot bad moves in SELF-PLAY games better than the final result does?

The self-play version of ../20261222-move-credit-signal (same referee, signals and scoring code, imported from there).
Each network plays itself through --play-match with both sides sampling at a self-play temperature schedule. One random
ply after the opening is taken per game, games kept in proportion to their length as in the replay buffer. Stockfish
only judges the sampled moves; nothing here reaches training.

    python measure.py --out <work folder> [--games 10000]     # needs python-chess
Steps whose output exists are skipped. The sampled, refereed moves and results.md are written beside this script.
"""
import argparse, gzip, json, math, os, pathlib, random, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
import chess

here = pathlib.Path(__file__).resolve().parent
human = here.parent / "20261222-move-credit-signal"
sys.path.insert(0, str(human))
import sample_and_referee as S
import score_signals as G

support = pathlib.Path(S.SUPPORT)
BINARY = support / "FrozenBuilds/DCM-3256-900fd6fa.app/Contents/MacOS/DrewsChessMachine"
OPENINGS, OPENING_PLIES, SEED = "20261108-100629-lahw9i", 8, 20261231
M = support / "Models"
NETWORKS = {
    "fixedlr": ("R-fixedlr champion (self-play from scratch)",
                support / "Sessions/20261106-010639-20261008-7-peGM-manual.dcmsession/champion.safetensors"),
    "ce": ("CE 876,000", M / "20261222-mxrv-ce-from-init-latest-step876000.safetensors"),
    "relitecyc": ("relitecyc 760,000", M / "20261011-zlra-elitecyc-latest-step760000.safetensors"),
}
HOT, COLD = "1.0,0.02,0.3", "0.2,0.02,0.02"   # R-fixedlr's own schedule; today's default schedule
SETS = [("fixedlr", "hot", HOT), ("ce", "hot", HOT), ("ce", "cold", COLD), ("relitecyc", "hot", HOT)]
HUMAN = ["ce", "relitecyc"]


def run(args):
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    if r.returncode or "[GPU-ERR]" in r.stdout + r.stderr:
        sys.exit(f"failed ({r.returncode}): {args}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")


def sample(match):
    """One move per kept game, in the record format of sample_and_referee.py (shard 0)."""
    rng, out = random.Random(SEED), []
    for g in match["game_records"]:
        moves = g["moves"].split()
        if len(moves) <= OPENING_PLIES or rng.random() > min(1, len(moves) / 250):
            continue
        k = rng.randrange(OPENING_PLIES, len(moves))
        board, fens = chess.Board(), []
        for j, uci in enumerate(moves[:k + S.WINDOW + 1]):
            m = chess.Move.from_uci(uci)
            assert m in board.legal_moves, (g["game"], j, uci)
            if j >= k:
                fens.append(board.fen())
            if j == k:
                legal, white = board.legal_moves.count(), board.turn
            board.push(m)
        if legal < 2:
            continue
        a = 2 * g["a_score"] - 1
        out.append(dict(shard=0, game=g["game"], ply=k, left=len(moves) - k, move=moves[k], ended_by=g["ended_by"],
                        z=int(a if white == g["a_is_white"] else -a), fens=fens))
    rng.shuffle(out)
    return out


def write_gz(path, value):
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(json.dumps(value).encode())


def signals(rows, value):
    """Today's signal and the lambda 0.8 blend over 8 plies, as in score_signals.evaluate."""
    def after(x, n):
        if n >= x["left"]:
            return float(x["z"])
        v = value[x["fens"][n]]
        return v if n % 2 == 0 else -v
    def blend(x, lam, horizon=8):
        return sum((1 - lam) * lam ** (n - 1) * after(x, n) for n in range(1, horizon)) + lam ** (horizon - 1) * after(x, horizon)
    v0 = [value[x["fens"][0]] for x in rows]
    return [x["z"] - v for x, v in zip(rows, v0)], [blend(x, .8) - v for x, v in zip(rows, v0)]


def score(job):
    name, moves_path, positions, probe = job
    moves = json.load(gzip.open(moves_path))
    fens = [p["fen"] for p in json.load(open(positions))["puzzles"]]
    value = {}
    for line in open(probe):
        p = json.loads(line)
        value[fens[p["index"]]] = p["valueWin"] - p["valueLoss"]
    def block(label, rows):
        loss = [x["wp_loss"] for x in rows]
        now, lam = signals(rows, value)
        def figures(ix):
            l = [loss[i] for i in ix]
            out = []
            for s in (now, lam):
                t = [s[i] for i in ix]
                down = [max(0, -a) for a in t]
                out += [-G.correlation(t, l), sum(d for d, q in zip(down, l) if q >= .05) / sum(down)]
            return out
        rng, n = random.Random(1), len(rows)
        full = figures(range(n))
        boot = [figures([rng.randrange(n) for _ in range(n)]) for _ in range(400)]
        def ci(f):
            v = sorted(f(b) for b in boot)
            return v[10], v[-11]
        d, p = ci(lambda b: b[2] - b[0]), ci(lambda b: b[3] - b[1])
        return (f"| {name} | {label} | {n:,} | {100 * mean(l >= .05 for l in loss):.1f}% | {full[0]:.3f} | {full[2]:.3f} | "
                f"{full[2] - full[0]:+.3f} [{d[0]:+.3f}, {d[1]:+.3f}] | {100 * full[1]:.1f}% | {100 * full[3]:.1f}% | "
                f"{100 * (full[3] - full[1]):+.1f} [{100 * p[0]:+.1f}, {100 * p[1]:+.1f}] |")
    lines = [block("all", moves)]
    for label, keep in (("decisive games", lambda x: x["z"] != 0), ("drawn games", lambda x: x["z"] == 0)):
        rows = [x for x in moves if keep(x)]
        if len(rows) >= 300:
            lines.append(block(label, rows))
    return lines


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", required=True, type=pathlib.Path)
    a.add_argument("--games", type=int, default=10000)
    a.add_argument("--workers", type=int, default=9)
    o = a.parse_args()
    o.out.mkdir(exist_ok=True)
    jobs, facts = [], []
    def probe(key, tag, positions):
        out = o.out / f"{tag}.probe.jsonl"
        if not out.exists():
            part = o.out / f"{tag}.probe.part"
            run([BINARY, "--probe-model", NETWORKS[key][1], "--probe-set-file", positions, "--probe-out", o.out / f"{tag}.summary",
                 "--probe-positions-out", part])
            part.rename(out)
        return out
    for key, heat, schedule in SETS:
        tag = f"{key}-{heat}"
        match = support / f"Matches/selfplay-signal-{tag}-{o.games}.json"
        if not match.exists():
            run([BINARY, "--play-match", NETWORKS[key][1], "--match-against", NETWORKS[key][1], "--match-openings-corpus", OPENINGS,
                 "--match-opening-plies", OPENING_PLIES, "--match-games", o.games, "--match-tau", schedule, "--match-out", match])
        d = json.load(open(match))
        g = d["game_records"]
        ends = {}
        for x in g:
            ends[x["ended_by"]] = ends.get(x["ended_by"], 0) + 1
        facts.append(f"| {NETWORKS[key][0]} | {schedule} | {len(g):,} | {d['mean_plies']:.0f} | {100 * d['draws'] / len(g):.1f}% | "
                     + ", ".join(f"{k} {100 * v / len(g):.0f}%" for k, v in sorted(ends.items(), key=lambda e: -e[1])) + " |")
        moves_path = here / f"moves-{tag}.json.gz"
        if not moves_path.exists():
            moves = sample(d)
            S.referee(moves, o.workers, os.path.expanduser("~/bin/stockfish"))
            write_gz(moves_path, moves)
        positions = o.out / f"{tag}.positions.json"
        S.write_position_set(json.load(gzip.open(moves_path)), positions)
        jobs.append((f"{NETWORKS[key][0]}, {heat} self-play", moves_path, positions, probe(key, tag, positions)))
        print(tag, "ready", flush=True)
    positions = o.out / "human.positions.json"
    S.write_position_set(json.load(gzip.open(human / "moves.json.gz")), positions)
    for key in HUMAN:
        jobs.append((f"{NETWORKS[key][0]}, elite human games", human / "moves.json.gz", positions, probe(key, f"human-{key}", positions)))
    with ProcessPoolExecutor(len(jobs)) as pool:
        rows = [line for lines in pool.map(score, jobs) for line in lines]
    text = "\n".join(["| network | temperature (start, decay per ply, floor) | games | mean plies | draws | ended by |", "|---|---|---:|---:|---:|---|", *facts, "",
                      "| network and games | moves from | moves | mistakes | correlation, final result | correlation, value change | difference [95%] | "
                      "push-down on mistakes, final result | push-down, value change | difference, points [95%] |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|", *rows, ""])
    (here / "results.md").write_text(text)
    print(text)
