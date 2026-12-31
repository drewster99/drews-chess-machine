#!/usr/bin/env python3
"""Plays DCM checkpoints against weakened Stockfish with cutechess-cli. Measures only: nothing here feeds training.

    play_ladder.py --games <even n> --levels <level> [<level> ...] [--networks ce mxrv] [--step 838000] [--concurrency 4]
                   [--competitors <competitors.json> --ledger <file.jsonl>]   that file's models instead of ce and mxrv

A level is nodes<N> (full-strength Stockfish allowed N positions per move) or elo<N> (UCI_Elo N, 0.1 s per move).
Every network meets every level from the same openings, each played twice with the colors swapped: the first openings of
the held-out matches (8 plies). DCM plays its first choice.
One line per match goes to ladder.jsonl; the games go to ~/Library/Application Support/DrewsChessMachine/Matches/.
"""
import argparse, json, pathlib, re

import cutechess_match
from cutechess_match import home, support

here = pathlib.Path(__file__).resolve().parent
stockfish = home / "bin/stockfish"
NETWORKS = {"ce": "20261222-mxrv-ce-from-init-latest-step{}.safetensors", "mxrv": "20261201-mxrv-elite-unlik-latest-step{}.safetensors"}

parser = argparse.ArgumentParser(usage=__doc__)
parser.add_argument("--games", type=int, required=True)
parser.add_argument("--levels", nargs="+", required=True)
parser.add_argument("--networks", nargs="+", default=None)
parser.add_argument("--step", type=int, default=838000)
parser.add_argument("--concurrency", type=int, default=4)
parser.add_argument("--competitors", type=pathlib.Path)
parser.add_argument("--ledger", type=pathlib.Path, default=here / "ladder.jsonl")
options = parser.parse_args()
if options.competitors:
    MODELS = {c["run"]: (c["step"], pathlib.Path(c["path"])) for c in json.loads(options.competitors.read_text())}
else:
    MODELS = {n: (options.step, support / "Models" / f.format(options.step)) for n, f in NETWORKS.items()}
networks = options.networks or list(MODELS)
if unknown := set(networks) - set(MODELS):
    raise SystemExit(f"unknown networks {sorted(unknown)}")
done = {(r["network"], r["step"], r["level"], r["games"]) for r in map(json.loads, options.ledger.read_text().splitlines())} if options.ledger.exists() else set()
if options.games < 2 or options.games % 2:
    raise SystemExit("--games must be even: every opening is played with both colors")


def stockfish_arguments(level):
    m = re.fullmatch(r"(nodes|elo)(\d+)", level)
    if not m:
        raise SystemExit(f"unknown level {level}")
    if m[1] == "nodes":
        return ["tc=inf", f"nodes={m[2]}"]
    return ["st=0.1", "timemargin=2000", "option.UCI_LimitStrength=true", f"option.UCI_Elo={m[2]}"]


def play(network, level):
    step, model = MODELS[network]
    if (network, step, level, options.games) in done:
        return
    opponent = [f"name=stockfish-{level}", f"cmd={stockfish}", "proto=uci", "option.Threads=1", "option.Hash=16", *stockfish_arguments(level)]
    row = cutechess_match.play(network, cutechess_match.dcm(network, model), opponent, options.games, options.concurrency, f"stockfish-{level}-vs-{network}-step{step}")
    row.update(network=network, step=step, level=level)
    with open(options.ledger, "a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    shown = lambda v: "none" if v is None else f"{v:+.0f}"
    print(f"{level:>10} {network:>18}: {100 * row['score']:5.1f}% (+{row['wins']} ={row['draws']} -{row['losses']}) Elo {shown(row['elo'])} "
          f"[{shown(row['elo_low'])}, {shown(row['elo_high'])}] {row['mean_plies']:.0f} plies, {row['seconds']:.0f} s", flush=True)


for level in options.levels:
    for network in networks:
        play(network, level)
