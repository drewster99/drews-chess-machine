"""Build per-move feature table from evals.jsonl + game JSONs; write moves.jsonl."""
import json, math, sys
import chess
sys.path.insert(0, "/private/tmp/claude-501/s/382961172324/scratchpad/botgames")
from evalgames import selected, BASE

D = "/private/tmp/claude-501/s/382961172324/scratchpad/botgames"
rows = {r["gameID"]: r for r in json.load(open(f"{BASE}/index.json"))["rows"]}
paths = dict(selected())
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

def v(e):
    """Side-to-move value in capped centipawns."""
    if "mate" in e:
        m = e["mate"]
        return -1000 if m == 0 else (1000 if m > 0 else -1000)
    return max(-1000, min(1000, e["cp"]))

def es(cp):
    return 1 / (1 + math.exp(-0.00368208 * cp))

def material(board, color):
    return sum(VAL[p.piece_type] for p in board.piece_map().values() if p.color == color)

def npm(board):
    return sum(VAL[p.piece_type] for p in board.piece_map().values() if p.piece_type not in (chess.PAWN, chess.KING))

out = open(f"{D}/moves.jsonl", "w")
games_out = open(f"{D}/games.jsonl", "w")
seen = 0
for line in open(f"{D}/evals.jsonl"):
    g = json.loads(line)
    if "error" in g:
        continue
    gid = g["gameID"]; seen += 1
    r = rows[gid]; d = json.load(open(paths[gid]))
    ev = g["evals"]; moves = d["moves"]
    board = chess.Board()
    ours_color = chess.WHITE if d["ourColor"] == "white" else chess.BLACK
    gmeta = {"gameID": gid, "ourColor": d["ourColor"], "ourScore": d["outcome"].get("ourScore"),
             "status": d["outcome"].get("status"), "plies": len(moves),
             "oppKind": d["opponent"].get("kind"), "oppRating": d["opponent"].get("ratingBefore"),
             "oppName": d["opponent"].get("name"), "speed": d["setup"].get("speed"),
             "ourRating": d["us"].get("ratingBefore")}
    maxv = -9999; minv = 9999
    for i, m in enumerate(moves):
        if m["ours"] and i + 1 < len(ev):
            mv = chess.Move.from_uci(m["uciAsGiven"])
            vb = v(ev[i]); va = -v(ev[i + 1])
            best = ev[i].get("best")
            bm = chess.Move.from_uci(best) if best else None
            piece = board.piece_at(mv.from_square)
            dec = m.get("decision") or {}
            tops = dec.get("topMoves") or []
            rawp = next((t["probability"] for t in tops if t["uci"] == m["uciAsGiven"]), None)
            # opponent's best reply after our move
            board.push(mv)
            gives_check = board.is_check()
            reply = ev[i + 1].get("best")
            rm = chess.Move.from_uci(reply) if reply else None
            reply_capture = None; reply_check = False
            if rm is not None:
                if board.is_capture(rm):
                    cp_ = board.piece_at(rm.to_square)
                    reply_capture = chess.piece_name(cp_.piece_type) if cp_ else "pawn(ep)"
                reply_check = board.gives_check(rm)
            our_mat_after = material(board, ours_color); opp_mat_after = material(board, not ours_color)
            board.pop()
            rec = {
                "gameID": gid, "ply": i, "moveNo": i // 2 + 1, "fen": board.fen(), "san": board.san(mv),
                "uci": m["uciAsGiven"], "best": best, "bestSan": board.san(bm) if bm else None,
                "vb": vb, "va": va, "esb": es(vb), "esa": es(va),
                "rawb": ev[i], "rawa": ev[i + 1],
                "inCheck": board.is_check(), "legal": board.legal_moves.count(),
                "pieces": len(board.piece_map()), "npm": npm(board),
                "ourMat": material(board, ours_color), "oppMat": material(board, not ours_color),
                "piece": chess.piece_name(piece.piece_type),
                "capture": board.is_capture(mv), "givesCheck": gives_check,
                "promo": mv.promotion is not None, "castle": board.is_castling(mv),
                "bestCapture": board.is_capture(bm) if bm else None,
                "bestCheck": board.gives_check(bm) if bm else None,
                "bestPiece": chess.piece_name(board.piece_at(bm.from_square).piece_type) if bm else None,
                "playedBest": best == m["uciAsGiven"],
                "replyCapture": reply_capture, "replyCheck": reply_check,
                "ourMatAfter": our_mat_after, "oppMatAfter": opp_mat_after,
                "mateAfterAgainstUs": ("mate" in ev[i + 1] and ev[i + 1]["mate"] > 0),
                "mateBeforeForUs": ("mate" in ev[i] and ev[i]["mate"] > 0),
                "mateBeforeAgainstUs": ("mate" in ev[i] and ev[i]["mate"] <= 0),
                "chosenP": dec.get("chosenProbability"), "rawP": rawp,
                "top1": (tops[0]["uci"] == m["uciAsGiven"]) if tops else None,
                "top1P": tops[0]["probability"] if tops else None,
                "temp": dec.get("temperature"), "randomish": dec.get("randomish"),
                "dcmES": (dec["win"] + 0.5 * dec["draw"]) if "win" in dec else None,
                "clockMs": m.get("whiteClockMilliseconds") if d["ourColor"] == "white" else m.get("blackClockMilliseconds"),
                **{k: gmeta[k] for k in ("ourScore", "oppKind", "oppRating", "speed", "status", "plies", "ourColor")},
            }
            out.write(json.dumps(rec) + "\n")
            maxv = max(maxv, vb); minv = min(minv, vb)
        board.push(chess.Move.from_uci(m["uciAsGiven"]))
    gmeta["maxV"] = maxv; gmeta["minV"] = minv
    games_out.write(json.dumps(gmeta) + "\n")
print("games", seen)
