#!/usr/bin/env python3
"""Grades every legal move of each position with Stockfish MultiPV (all root moves) at one depth.

    grade.py <fens.txt> <depth> <out.jsonl> [--engines 8] [--limit N]

One line per position: fen, depth, seconds, and {move: score} from the side to move's view, a mate converted to
+/-(100000 - plies to mate). Already-graded positions in out.jsonl are skipped, so a rerun continues.
"""
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

STOCKFISH = "/Users/andrew/bin/stockfish"
MATE = 100000


class Engine:
    def __init__(self):
        self.p = subprocess.Popen([STOCKFISH], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("uci"); self.wait("uciok")
        self.send("setoption name Threads value 1")
        self.send("setoption name Hash value 64")
        self.send("setoption name MultiPV value 256")
        self.send("isready"); self.wait("readyok")

    def send(self, line):
        self.p.stdin.write(line + "\n")

    def wait(self, token):
        lines = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("stockfish exited")
            lines.append(line.rstrip("\n"))
            if line.startswith(token):
                return lines

    def legal(self, fen):
        self.send(f"position fen {fen}")
        self.send("go perft 1")
        moves = [l.split(":")[0] for l in self.wait("Nodes searched") if re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?: \d+", l)]
        return moves

    def grade(self, fen, depth):
        moves = self.legal(fen)
        self.send("ucinewgame")
        self.send(f"position fen {fen}")
        self.send("isready"); self.wait("readyok")
        start = time.time()
        self.send(f"go depth {depth}")
        lines = self.wait("bestmove")
        seconds = time.time() - start
        scores = {}
        for line in lines:  # the last line per multipv index at the target depth wins
            t = line.split()
            if not t or t[0] != "info" or "multipv" not in t or " pv " not in line or "depth" not in t:
                continue
            if int(t[t.index("depth") + 1]) != depth or "bound" in line.split(" pv ")[0]:
                continue
            kind, value = t[t.index("score") + 1], int(t[t.index("score") + 2])
            score = value if kind == "cp" else (MATE - abs(value)) * (1 if value > 0 else -1)
            scores[t[t.index("pv") + 1]] = score
        missing = set(moves) - set(scores)
        if missing:
            raise RuntimeError(f"{fen} depth {depth}: no score for {sorted(missing)}")
        return {"fen": fen, "depth": depth, "seconds": seconds, "legal": len(moves), "scores": scores}


def main():
    args = sys.argv[1:]
    engines = 8
    limit = None
    if "--engines" in args:
        i = args.index("--engines"); engines = int(args[i + 1]); del args[i:i + 2]
    if "--limit" in args:
        i = args.index("--limit"); limit = int(args[i + 1]); del args[i:i + 2]
    fens_path, depth, out = args[0], int(args[1]), args[2]
    fens = [l.strip() for l in open(fens_path) if l.strip()][:limit]
    try:
        done = {json.loads(l)["fen"] for l in open(out)}
    except FileNotFoundError:
        done = set()
    todo = [f for f in fens if f not in done]
    pool = [Engine() for _ in range(engines)]
    free = list(pool)
    import threading
    lock = threading.Lock()
    sink = open(out, "a")
    t0 = time.time()

    def work(fen):
        with lock:
            engine = free.pop()
        try:
            row = engine.grade(fen, depth)
        finally:
            with lock:
                free.append(engine)
        with lock:
            sink.write(json.dumps(row) + "\n"); sink.flush()
        return row

    with ThreadPoolExecutor(engines) as ex:
        rows = list(ex.map(work, todo))
    wall = time.time() - t0
    if rows:
        per = sum(r["seconds"] for r in rows) / len(rows)
        print(f"depth {depth}: {len(rows)} positions, {engines} engines, wall {wall:.1f} s, "
              f"{per:.2f} s per position per engine, mean legal moves {sum(r['legal'] for r in rows) / len(rows):.1f}")
    for e in pool:
        e.send("quit")


main()
