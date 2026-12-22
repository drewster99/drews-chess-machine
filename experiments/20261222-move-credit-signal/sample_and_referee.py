#!/usr/bin/env python3
"""Sample played moves from the elite corpus and measure how good each one was.

Writes, into --out:
  moves.json.gz   one record per sampled move: the position before it, the next plies of the game,
                  the mover's final result, and Stockfish's win-probability loss for the move
  positions.json  every distinct position of those windows, as a DCM --probe-set-file

Stockfish is the referee of this measurement only. Nothing it says reaches training.
Deterministic for a given --count: fixed seeds, fixed node count, one thread and a fresh hash per search.
"""
import argparse, gzip, json, math, os, random, struct, threading
import chess, chess.engine

SUPPORT = os.path.expanduser("~/Library/Application Support/DrewsChessMachine")
CORPUS = f"{SUPPORT}/Corpora/20260704-215145-op24Gp"
LARGE_SET = f"{SUPPORT}/OpsScripts/lichess_probes_large.json"   # only its metadata block is reused
SHARDS, GAMES_PER_SHARD, SEED = (8, 19, 30, 36), 8000, 77
WINDOW = 8            # plies after the move whose values the signals may use
NODES = 20000
PROMOTION = {0: None, 1: chess.KNIGHT, 2: chess.BISHOP, 3: chess.ROOK, 4: chess.QUEEN}


def square(s):
    return chess.square(s % 8, 7 - s // 8)


def games(shard):
    """(outcome, packed moves) of randomly chosen games, kept in proportion to length like the replay buffer."""
    raw = open(f"{CORPUS}/shard-{shard:05d}.dcmgames", "rb").read()
    assert raw[:8] == b"DCMGAME1" and raw[-64:-56] == b"DCMGSEAL", "not a sealed shard"
    offsets, i = [], 256
    while i < len(raw) - 64:
        length = struct.unpack_from("<I", raw, i)[0]
        offsets.append((i + 4, length))
        i += 4 + length + 4
    for start, length in random.sample(offsets, GAMES_PER_SHARD):
        record = raw[start:start + length]
        count = struct.unpack_from("<I", record, 3)[0]
        if record[0] & 1 or count < 2 or random.random() > min(1, count / 250):
            continue
        yield record[1], struct.unpack_from(f"<{count}H", record, 7)


def sample():
    random.seed(SEED)
    out = []
    for shard in SHARDS:
        for outcome, packed in games(shard):
            k = random.randrange(len(packed))
            board, fens, move = chess.Board(), [], None
            for j in range(min(len(packed), k + WINDOW + 1)):
                p = packed[j]
                m = chess.Move(square((p >> 6) & 63), square(p & 63), PROMOTION[(p >> 12) & 7])
                assert m in board.legal_moves, "illegal move decoded"
                if j >= k:
                    fens.append(board.fen())
                if j == k:
                    move, legal, white = m.uci(), board.legal_moves.count(), board.turn
                board.push(m)
            if legal < 2:
                continue
            z = 0 if outcome == 1 else (1 if (outcome == 0) == (white == chess.WHITE) else -1)
            out.append(dict(shard=shard, ply=k, left=len(packed) - k, move=move, z=z, fens=fens))
    random.shuffle(out)
    return out


def win_probability(cp):
    return 1 / (1 + math.exp(-0.00368208 * max(-1500, min(1500, cp))))


def referee(moves, workers, stockfish):
    pending, lock = iter(moves), threading.Lock()

    def work():
        engine = chess.engine.SimpleEngine.popen_uci(["/usr/bin/nice", "-n", "10", stockfish])
        engine.configure({"Threads": 1, "Hash": 32})
        try:
            while True:
                with lock:
                    x = next(pending, None)
                if x is None:
                    return
                board, move = chess.Board(x["fens"][0]), chess.Move.from_uci(x["move"])
                limit = chess.engine.Limit(nodes=NODES)
                best = engine.analyse(board, limit, game=object())
                played = best if best["pv"][0] == move else engine.analyse(board, limit, root_moves=[move], game=object())
                a, b = (r["score"].pov(board.turn).score(mate_score=3000) for r in (best, played))
                x.update(sf_best_cp=a, sf_played_cp=b, wp_loss=max(0, win_probability(a) - win_probability(b)))
        finally:
            engine.quit()

    threads = [threading.Thread(target=work) for _ in range(workers)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert all("wp_loss" in x for x in moves), "a referee worker stopped early"


def write_position_set(moves, path):
    """A probe set needs an accepted move per position: the played move at the sampled position, else any legal one."""
    accepted = {}
    for x in moves:
        for fen in x["fens"]:
            accepted.setdefault(fen, next(iter(chess.Board(fen).legal_moves)).uci())
    for x in reversed(moves):
        accepted[x["fens"][0]] = x["move"]
    metadata = json.load(open(LARGE_SET))["metadata"]
    metadata.update(id="move-credit-positions", title="Move-credit positions", description="Elite-corpus game windows; not puzzles.",
                    total=len(accepted))
    puzzles = [dict(id=f"c{i:06d}", theme="fork", rating=1500, popularity=90, nb_plays=500, fen=fen, best_move_uci=uci,
                    all_themes="fork") for i, (fen, uci) in enumerate(accepted.items())]
    json.dump(dict(metadata=metadata, puzzles=puzzles), open(path, "w"))
    return len(puzzles)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", required=True)
    a.add_argument("--count", type=int, default=6652)
    a.add_argument("--workers", type=int, default=10)
    a.add_argument("--stockfish", default=os.path.expanduser("~/bin/stockfish"))
    o = a.parse_args()
    chosen = sample()[:o.count]
    assert len(chosen) == o.count, f"only {len(chosen)} moves available"
    referee(chosen, o.workers, o.stockfish)
    n = write_position_set(chosen, os.path.join(o.out, "positions.json"))
    with gzip.GzipFile(os.path.join(o.out, "moves.json.gz"), "wb", mtime=0) as f:
        f.write(json.dumps(chosen).encode())
    print(f"{len(chosen)} moves, {n} positions, loss>=.10: {sum(x['wp_loss'] >= .1 for x in chosen)}, >=.05: {sum(x['wp_loss'] >= .05 for x in chosen)}")
