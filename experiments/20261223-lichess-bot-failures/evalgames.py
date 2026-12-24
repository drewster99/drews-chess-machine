"""Evaluate every position of selected R-mxrv games with Stockfish depth 14. Resumable via evals.jsonl."""
import json, os, sys, glob, multiprocessing as mp
import chess, chess.engine

BASE = "/Users/andrew/Library/Application Support/DrewsChessMachine/LichessBot"
OUT = "/private/tmp/claude-501/s/382961172324/scratchpad/botgames/evals.jsonl"
MODEL = "20261210-1628-iEMZ"
DEPTH = 14

def selected():
    rows = json.load(open(f"{BASE}/index.json"))["rows"]
    sel = [r for r in rows if r.get("modelIDs") == [MODEL] and any(
        g.get("trainingStep") == 1000000 for g in r.get("facts", {}).get("moves", {}).get("generations", []))]
    paths = {}
    for p in glob.glob(f"{BASE}/Games/*/*/*.json"):
        gid = os.path.basename(p)[:-5].split("-", 2)[2]
        paths[gid] = p
    return [(r["gameID"], paths.get(r["gameID"])) for r in sel]

engine = None
def init():
    global engine
    engine = chess.engine.SimpleEngine.popen_uci("/Users/andrew/bin/stockfish")
    engine.configure({"Threads": 1, "Hash": 64})

def score_dict(info_score):
    s = info_score.relative
    if s.is_mate():
        return {"mate": s.mate()}
    return {"cp": s.score()}

def work(arg):
    gid, path = arg
    if path is None:
        return {"gameID": gid, "error": "no json"}
    d = json.load(open(path))
    fen = d["setup"].get("initialFen", "startpos")
    board = chess.Board() if fen == "startpos" else chess.Board(fen)
    evals = []
    moves = d["moves"]
    engine.protocol.send_line("ucinewgame") if False else None
    for i in range(len(moves) + 1):
        if board.is_game_over(claim_draw=False):
            o = board.outcome()
            if o.termination == chess.Termination.CHECKMATE:
                evals.append({"ply": i, "mate": 0, "terminal": "checkmate"})
            else:
                evals.append({"ply": i, "cp": 0, "terminal": o.termination.name})
        else:
            info = engine.analyse(board, chess.engine.Limit(depth=DEPTH), game=gid)
            e = {"ply": i, **score_dict(info["score"])}
            pv = info.get("pv")
            e["best"] = pv[0].uci() if pv else None
            evals.append(e)
        if i < len(moves):
            mv = chess.Move.from_uci(moves[i]["uciAsGiven"])
            if mv not in board.legal_moves:
                # Lichess may give king-captures-rook castling; python-chess accepts both normally
                return {"gameID": gid, "error": f"illegal move at ply {i}: {moves[i]['uciAsGiven']}", "evals": evals}
            board.push(mv)
    return {"gameID": gid, "evals": evals}

if __name__ == "__main__":
    games = selected()
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            try:
                j = json.loads(line)
                if "error" not in j:
                    done.add(j["gameID"])
            except json.JSONDecodeError:
                pass
    todo = [g for g in games if g[0] not in done]
    print(f"selected {len(games)} done {len(done)} todo {len(todo)}", flush=True)
    with mp.Pool(6, initializer=init) as pool, open(OUT, "a") as f:
        for n, res in enumerate(pool.imap_unordered(work, todo), 1):
            f.write(json.dumps(res) + "\n"); f.flush()
            if "error" in res:
                print("ERR", res["gameID"], res["error"], flush=True)
            if n % 50 == 0:
                print(n, flush=True)
    print("finished", flush=True)
