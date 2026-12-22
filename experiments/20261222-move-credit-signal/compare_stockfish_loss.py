#!/usr/bin/env python3
"""Paired comparison of two --stockfish-loss runs on the same held-out positions (the arm against R-mxrv).

    compare_stockfish_loss.py <R-mxrv's folder> <the arm's folder>

Each folder holds corpus-step<N>.jsonl. A position's losses are averaged over the steps both have, then differenced, so
the interval (bootstrap over positions, 95%) is about positions, not checkpoints. Losses are capped at 2,000 cp.
It also counts how often the first choice is a capture, and how often each finds a quiet or a capturing best move.
"""
import json, pathlib, random, re, statistics, sys

a, b = map(pathlib.Path, sys.argv[1:])
steps = sorted({p.name for p in a.glob("corpus-step*.jsonl")} & {p.name for p in b.glob("corpus-step*.jsonl")})
rows = {side: [[json.loads(l) for l in open(folder / s)] for s in steps] for side, folder in (("R-mxrv", a), ("arm", b))}
n = len(rows["arm"][0])
assert all(x["fen"] == rows["arm"][0][i]["fen"] for side in rows for r in rows[side] for i, x in enumerate(r)), "positions differ"
mean = lambda side, f: [statistics.fmean(f(r[i]) for r in rows[side]) for i in range(n)]
rng = random.Random(1)
print(f"{n} positions, steps {[int(re.search(r'[0-9]+', s)[0]) for s in steps]}")


def report(name, f):
    x, y = mean("R-mxrv", f), mean("arm", f)
    d = [q - p for p, q in zip(x, y)]
    boot = sorted(statistics.fmean(rng.choices(d, k=n)) for _ in range(2000))
    print(f"{name:34} R-mxrv {statistics.fmean(x):8.3f}  arm {statistics.fmean(y):8.3f}  difference {statistics.fmean(d):+.3f}  95% {boot[50]:+.3f} … {boot[1949]:+.3f}")


report("loss vs Stockfish's best, cp", lambda r: min(2000, r["loss_vs_best"]) if r["loss_vs_best"] is not None else 2000)
report("chose Stockfish's best, %", lambda r: 100 * (r["network"] == r["best"]))
report("chose the game's move, %", lambda r: 100 * (r["network"] == r["game"]))
report("loses 100 cp or more, %", lambda r: 100 * (r["loss_vs_best"] is None or r["loss_vs_best"] >= 100))
report("loses 300 cp or more, %", lambda r: 100 * (r["loss_vs_best"] is None or r["loss_vs_best"] >= 300))


def is_capture(fen, move):
    """The target square is occupied, or a pawn changes file (en passant)."""
    board, *_ = fen.split()
    cells = {}
    for rank, row in zip("87654321", board.split("/")):
        file = 0
        for c in row:
            if c.isdigit():
                file += int(c)
            else:
                cells["abcdefgh"[file] + rank] = c
                file += 1
    start, end = move[:2], move[2:4]
    if cells[start] in "Kk" and end in cells and cells[start].isupper() == cells[end].isupper():
        return False  # castling written as king takes rook
    return end in cells or (cells[start] in "Pp" and start[0] != end[0])


report("first choice is a capture, %", lambda r: 100 * is_capture(r["fen"], r["network"]))
print(f"Stockfish's best is a capture: {100 * statistics.fmean(is_capture(r['fen'], r['best']) for r in rows['arm'][0]):.1f}%")
quiet = [i for i, r in enumerate(rows["arm"][0]) if not is_capture(r["fen"], r["best"])]
for name, chosen in (("best move is quiet", set(quiet)), ("best move is a capture", set(range(n)) - set(quiet))):
    x, y = ([v for i, v in enumerate(mean(side, lambda r: 100 * (r["network"] == r["best"]))) if i in chosen] for side in ("R-mxrv", "arm"))
    print(f"{name} ({len(chosen)} positions): finds it {statistics.fmean(x):.1f}% R-mxrv, {statistics.fmean(y):.1f}% arm")
