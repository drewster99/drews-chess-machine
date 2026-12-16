"""Skew of the phase 7 concept-probe sample: label balance, per-square base rates, and position mix.

Rebuilds every probe label for the 20,000-position sample (F3's held-out sample, one random ply per game) with
python-chess, following Chess/BoardConceptLabels.swift and App/ActivationSample.swift rule for rule, and checks the
rebuilt test-fold prevalence of every binary label against the prevalence the app recorded in probes.json, so a
disagreement between the two definitions shows up instead of being reported as skew.

Squares are reported in the encoder frame the probes read: mover-relative, rank 1 = the side to move's back rank.

Usage: venv-with-python-chess/bin/python probe_dataset_skew.py <sample.json> <probes.json> <out.json>
"""
import json, sys
from collections import Counter
import chess
import numpy as np

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
BUCKETS = [(0, 4), (5, 8), (9, 14), (15, 22), (23, 30)]
STATES = ["empty"] + [f"{s}_{p}" for s in ("mover", "opponent") for p in ("pawn", "knight", "bishop", "rook", "queen", "king")]
SETS = ["mover_attacked_by", "opponent_attacked_by", "mover_pinned", "opponent_pinned", "mover_hanging", "opponent_hanging",
        "mover_king_ring", "opponent_king_ring", "mover_king_ring_attacked", "opponent_king_ring_attacked",
        "mover_king_ring_attacker", "opponent_king_ring_attacker", "mover_passed_pawn", "opponent_passed_pawn",
        "mover_isolated_pawn", "opponent_isolated_pawn", "mover_doubled_pawn", "opponent_doubled_pawn", "checker"]
NAMES = STATES + SETS


def app_to_chess(sq):  # app square: row 0 = rank 8
    return chess.square(sq % 8, 7 - sq // 8)


def encoder_index(csq, mover):  # encoder row 0 = the opponent's back rank
    rank, file = chess.square_rank(csq), chess.square_file(csq)
    row = 7 - rank if mover == chess.WHITE else rank
    return row * 8 + file


def unpack(board, packed):
    to, frm, promo = packed & 0x3F, (packed >> 6) & 0x3F, (packed >> 12) & 0x7
    move = chess.Move(app_to_chess(frm), app_to_chess(to), [None, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN][promo])
    if move not in board.legal_moves:
        raise ValueError(f"illegal packed move {packed} in {board.fen()}")
    return move


def side(board, color):
    king = board.king(color)
    opp = not color
    pinned = {s for s in chess.SQUARES if board.color_at(s) == color and board.piece_type_at(s) != chess.KING and board.is_pinned(color, s)}
    attacks = {s for s in chess.SQUARES if board.is_attacked_by(color, s)}
    hanging = set()
    for s in chess.SQUARES:
        p = board.piece_at(s)
        if p is None or p.color != color or p.piece_type == chess.KING:
            continue
        att = board.attackers(opp, s)
        if not att:
            continue
        defended = bool(board.attackers(color, s))
        cheaper = any(board.piece_type_at(a) != chess.KING and VALUE[board.piece_type_at(a)] < VALUE[p.piece_type] for a in att)
        if not defended or cheaper:
            hanging.add(s)
    ring = {s for s in chess.SQUARES if chess.square_distance(s, king) <= 1}
    ring_att, ring_attackers = set(), set()
    for s in ring:
        att = board.attackers(opp, s)
        if att:
            ring_att.add(s)
            ring_attackers |= set(att)
    passed, isolated, doubled = set(), set(), set()
    fwd = 1 if color == chess.WHITE else -1
    own = board.pieces(chess.PAWN, color)
    enemy = board.pieces(chess.PAWN, opp)
    for s in own:
        f, r = chess.square_file(s), chess.square_rank(s)
        ahead = [chess.square(c, rr) for rr in range(r + fwd, 8 if fwd > 0 else -1, fwd) for c in (f - 1, f, f + 1) if 0 <= c < 8]
        if not any(a in enemy for a in ahead):
            passed.add(s)
        if not any(chess.square_file(o) in (f - 1, f + 1) for o in own):
            isolated.add(s)
        if any(o != s and chess.square_file(o) == f for o in own):
            doubled.add(s)
    b = board.copy(stack=False)
    b.turn = color
    if color != board.turn:
        b.ep_square = None
    mobility = sum(1 for _ in b.pseudo_legal_moves)
    return dict(pinned=pinned, attacks=attacks, hanging=hanging, ring=ring, ring_att=ring_att, ring_attackers=ring_attackers,
                passed=passed, isolated=isolated, doubled=doubled, mobility=mobility)


def labels(board):
    mover, opp = board.turn, not board.turn
    m, o = side(board, mover), side(board, opp)
    sq = np.zeros((64, len(NAMES)), dtype=np.uint8)
    for s in chess.SQUARES:
        p = board.piece_at(s)
        state = 0 if p is None else 1 + (0 if p.color == mover else 6) + p.piece_type - 1
        sq[encoder_index(s, mover), state] = 1
    sets = [m["attacks"], o["attacks"], m["pinned"], o["pinned"], m["hanging"], o["hanging"], m["ring"], o["ring"],
            m["ring_att"], o["ring_att"], m["ring_attackers"], o["ring_attackers"], m["passed"], o["passed"],
            m["isolated"], o["isolated"], m["doubled"], o["doubled"], set(board.checkers())]
    for k, st in enumerate(sets):
        for s in st:
            sq[encoder_index(s, mover), 13 + k] = 1
    white = sum(VALUE[p.piece_type] for p in board.piece_map().values() if p.color == chess.WHITE)
    black = sum(VALUE[p.piece_type] for p in board.piece_map().values() if p.color == chess.BLACK)
    nonpawn = sum(1 for p in board.piece_map().values() if p.piece_type != chess.PAWN)
    bucket = next(i for i, (lo, hi) in enumerate(BUCKETS) if lo <= nonpawn <= hi)
    open_files = sum(1 for f in range(8) if not any(chess.square_file(s) == f for s in board.pieces(chess.PAWN, True) | board.pieces(chess.PAWN, False)))
    pos = dict(in_check=int(board.is_check()), phase_bucket=bucket,
               material_balance=(white - black) if mover == chess.WHITE else (black - white),
               mover_mobility=m["mobility"], opponent_mobility=o["mobility"], legal_moves=board.legal_moves.count(),
               open_files=open_files, non_pawn_pieces=nonpawn)
    return sq, pos


def main():
    sample_path, probes_path, out_path = sys.argv[1:4]
    entries = json.load(open(sample_path))["entries"]
    sq_all, pos_all, meta = [], [], []
    for e in entries:
        # `fen` is the sampled position; `moves` are the game's moves from the standard start up to it. Replaying
        # them proves the two agree (and gives the ply); the labels are computed on the replayed board.
        board = chess.Board()
        for packed in e["moves"]:
            board.push(unpack(board, packed))
        if board.board_fen() != e["fen"].split()[0] or board.turn != chess.Board(e["fen"]).turn:
            raise ValueError(f"replayed moves do not reach the sample position {e['fen']}")
        sq, pos = labels(board)
        sq_all.append(sq)
        pos_all.append(pos)
        meta.append(dict(fold=e["fold"], mover="white" if board.turn == chess.WHITE else "black", ply=len(e["moves"]),
                         halfmove=board.halfmove_clock, castling=board.has_castling_rights(chess.WHITE) or board.has_castling_rights(chess.BLACK)))
    sq_all = np.stack(sq_all)  # positions x 64 x labels
    folds = np.array([m["fold"] for m in meta])
    test = folds == "test"

    # Cross-check against the app's own test-fold prevalence for every binary label.
    probes = json.load(open(probes_path))["sites"][0]
    check = {}
    for i, name in enumerate(NAMES):
        app = next(x for x in probes["square_labels"] if x["label"] == name)["test"]["prevalence"]
        mine = float(sq_all[test, :, i].mean())
        check[name] = dict(app=app, rebuilt=mine, ok=abs(app - mine) <= 1e-9 + 1e-6)
    app_check = next(x for x in probes["position_labels"] if x["label"] == "in_check")["test"]["prevalence"]
    mine_check = float(np.mean([p["in_check"] for p, t in zip(pos_all, test) if t]))
    check["in_check (position)"] = dict(app=app_check, rebuilt=mine_check, ok=abs(app_check - mine_check) <= 1e-6)

    per_square = {name: sq_all[test, :, i].mean(axis=0).reshape(8, 8).tolist() for i, name in enumerate(NAMES)}
    per_square_all = {name: sq_all[:, :, i].mean(axis=0).reshape(8, 8).tolist() for i, name in enumerate(NAMES)}
    positions_with = {name: float((sq_all[test, :, i].sum(axis=1) > 0).mean()) for i, name in enumerate(NAMES)}
    counts = {name: int(sq_all[test, :, i].sum()) for i, name in enumerate(NAMES)}
    pos_dist = {}
    for k in pos_all[0]:
        for fold in ("train", "validation", "test"):
            vals = [p[k] for p, f in zip(pos_all, folds) if f == fold]
            pos_dist.setdefault(k, {})[fold] = dict(mean=float(np.mean(vals)), std=float(np.std(vals)),
                                                    hist=sorted(Counter(vals).items()))
    meta_dist = {}
    for k in ("mover", "castling"):
        for fold in ("train", "validation", "test"):
            meta_dist.setdefault(k, {})[fold] = dict(Counter(str(m[k]) for m, f in zip(meta, folds) if f == fold))
    plies = {fold: np.percentile([m["ply"] for m, f in zip(meta, folds) if f == fold], [5, 25, 50, 75, 95]).tolist()
             for fold in ("train", "validation", "test")}
    json.dump(dict(positions=len(entries), folds=dict(Counter(folds.tolist())), check=check, per_square_test=per_square,
                   per_square_all=per_square_all, positions_with_label_test=positions_with, square_counts_test=counts,
                   position_labels=pos_dist, meta=meta_dist, ply_percentiles=plies), open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
