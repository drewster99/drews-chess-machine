#!/usr/bin/env python3
"""Can a network finish a won game against itself? Share of games won after first being ahead by 5+ pawns of material.

Counts a game once, at the first position after the opening where one side leads by at least 5 (pawn 1, knight and bishop 3,
rook 5, queen 9) for 4 plies in a row, so a piece in mid-exchange does not count. Uses the first --games games of each match.
    python conversion.py NAME=match.json [...] [--games 2000]
"""
import json, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import chess

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def measure(job):
    name, path, count = job
    d = json.load(open(path))
    games, out, draws = d["game_records"][:count], Counter(), 0
    for g in games:
        draws += g["a_score"] == 0.5
        board, lead, run = chess.Board(), 0, 0
        for k, uci in enumerate(g["moves"].split()):
            board.push_uci(uci)
            if k < 8:
                continue
            m = sum(v * (len(board.pieces(p, True)) - len(board.pieces(p, False))) for p, v in VALUE.items())
            side = (m >= 5) - (m <= -5)
            run = run + 1 if side and side == lead else (1 if side else 0)
            lead = side
            if run == 4:
                white_score = g["a_score"] if g["a_is_white"] else 1 - g["a_score"]
                out[{1: "won", 0.5: "drawn", 0: "lost"}[white_score if side > 0 else 1 - white_score]] += 1
                break
    n = sum(out.values())
    return (f"| {name} | {len(games):,} | {100 * draws / len(games):.0f}% | {100 * n / len(games):.0f}% | "
            f"{100 * out['won'] / n:.0f}% | {100 * out['drawn'] / n:.0f}% | {100 * out['lost'] / n:.0f}% |")


if __name__ == "__main__":
    args, count = sys.argv[1:], 2000
    if "--games" in args:
        i = args.index("--games"); count = int(args[i + 1]); del args[i:i + 2]
    jobs = [(*a.split("=", 1), count) for a in args]
    print("| network and temperature | games | all games drawn | games with a 5-pawn lead | leader won | drawn | leader lost |\n|---|---:|---:|---:|---:|---:|---:|")
    with ProcessPoolExecutor(6) as pool:
        print("\n".join(pool.map(measure, jobs)))
