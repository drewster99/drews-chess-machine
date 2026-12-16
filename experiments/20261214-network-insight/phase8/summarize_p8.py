#!/usr/bin/env python3
"""Phase 8 summaries for the README: the A9 patching summary and the R8 propagation product of map 4.

usage: summarize_p8.py patching <patching folder>          -> markdown tables on stdout
       summarize_p8.py bestsquare <patching folder>        -> where the best single-square patch sits
       summarize_p8.py propagation <map run folder>        -> markdown tables on stdout
The propagation files are read by their documented layout (magic, UInt32 header length, JSON header, Float32 body:
per pass, per tap, per unit mean |Δ| then mean Δ²); ratios use the header's reference σ and the constant rule
max(1e-6 × median σ, 1e-12), as AblationPropagation.change does.
"""
import json, struct, sys, os, statistics as st

def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"

def patching(folder):
    s = json.load(open(os.path.join(folder, "summary.json")))
    m = json.load(open(os.path.join(folder, "manifest.json")))
    print(f"pairs {s['pairs']} (confirmed {s['confirmed_pairs']}) from {m['puzzles_drawn']} drawn solved puzzles; "
          f"{m['removals_scored']} removals scored, {m['flipping_removals']} flipping")
    print("removed pieces:", ", ".join(f"{k} {v}" for k, v in sorted(s["removed_pieces"].items(), key=lambda kv: -kv[1])))
    print()
    print("| Block | Pairs | RF radius | Full matched mean / median | Full unrelated mean / median | Region matched | Region unrelated | "
          "Removed square matched / unrelated | Best square matched / unrelated | Best square in region | Full ≥ 0.5 | "
          "Rounding effect (solve diff, max Δ) | Positive control (solve diff, max Δ) |")
    print("|" + "---:|" * 13)
    for b in s["blocks"]:
        c = b["controls"]
        d = lambda k: f"{fmt(b[k]['mean'])} / {fmt(b[k]['median'])}"
        print(f"| {b['block']} | {b['pairs']} | {c['receptive_field_radius']} | {d('full_matched')} | {d('full_unrelated')} | "
              f"{d('region_matched')} | {d('region_unrelated')} | {fmt(b['edited_square_matched']['mean'])} / "
              f"{fmt(b['edited_square_unrelated']['mean'])} | {fmt(b['best_square_matched']['mean'])} / "
              f"{fmt(b['best_square_unrelated']['mean'])} | {b['best_square_in_region']} | {b['full_matched_at_least_half']} | "
              f"{c['rounding_effect_solve_differences']}, {c['rounding_effect_max_abs_output_difference']:.3g} | "
              f"{c['positive_control_solve_differences']}, {c['positive_control_max_abs_output_difference']:.3g} |")

def bestsquare(folder):
    """Where each pair's best single-square matched restore sits, per block (pairs whose flip holds there)."""
    def sq(name): return (8 - int(name[1])) * 8 + "abcdefgh".index(name[0])
    rows = [json.loads(l) for l in open(os.path.join(folder, "pairs.jsonl"))]
    print("| Block | Pairs | Accepted move's from | Accepted move's to | Rival's from | Rival's to | Removed square | Other | Median best restore |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for b in range(len(rows[0]["blocks"])):
        cat = dict.fromkeys(["af", "at", "rf", "rt", "rm", "ot"], 0); vals = []
        for r in rows:
            blk = r["blocks"][b]
            if not (r["flip_confirmed"] and blk["flip_holds"]): continue
            v, i = max((x if x is not None else -1e18, k) for k, x in enumerate(blk["squares_matched"]))
            vals.append(v); a = r["accepted"][0]; rv = r["rival"]
            key = ("af" if i == sq(a[0:2]) else "at" if i == sq(a[2:4]) else "rf" if i == sq(rv[0:2])
                   else "rt" if i == sq(rv[2:4]) else "rm" if i == r["edit"]["square"] else "ot")
            cat[key] += 1
        n = len(vals)
        pct = lambda k: f"{100 * cat[k] / n:.0f} %"
        print(f"| {b} | {n} | {pct('af')} | {pct('at')} | {pct('rf')} | {pct('rt')} | {pct('rm')} | {pct('ot')} | {st.median(vals):.3f} |")

def read_prop(path):
    data = open(path, "rb").read()
    assert data[:8] == b"DCMPROP1"
    (n,) = struct.unpack_from("<I", data, 8)
    header = json.loads(data[12:12 + n])
    body = data[12 + n:]
    values = struct.unpack(f"<{len(body)//4}f", body)
    return header, values

def propagation(run):
    folder = os.path.join(run, "analysis", "propagation")
    man = json.load(open(os.path.join(folder, "manifest.json")))
    print(f"sample {len(man['payload']['sample']['indices'])} puzzles; build {man['build']}")
    print()
    print("| Ablated site | Passes | Downstream sites | Network vs production | Null-pass floor | Median relative L2 at the next site "
          "(zero / mean) | Resolved at the next site | Largest relative L2 at the tower (unit) |")
    print("|---|---:|---:|---|---:|---|---:|---|")
    for entry in man["payload"]["sites"]:
        h, v = read_prop(os.path.join(folder, entry["file"]))
        taps = h["taps"]
        per = sum(2 * t["units"] for t in taps)
        agree = h.get("agreement")
        agree_s = "not run" if not agree else f"{agree['solve_differences']} of {agree['puzzles']}"
        floor = max([t["null_pass_max_mean_absolute"] for t in taps], default=0)
        agree_s += " (allowed)" if agree and agree.get("difference_allowed") else ""
        def rel_l2(p, ti):
            off = p * per + sum(2 * t["units"] for t in taps[:ti])
            t = taps[ti]
            ms = sum(v[off + 2 * u + 1] for u in range(t["units"]))
            return (ms / t["intact_mean_square_total"]) ** 0.5 if t["intact_mean_square_total"] > 0 else None
        if not taps:
            print(f"| {h['site']} | {len(h['passes'])} | 0 | {agree_s} | — | — | — | — |")
            continue
        by = {"zero": [], "mean": []}
        for p, ps in enumerate(h["passes"]):
            r = rel_l2(p, 0)
            if r is not None: by[ps["method"]].append(r)
        last = next((i for i, t in enumerate(taps) if t["site"] == "tower"), len(taps) - 1)
        # Share of (pass, unit) changes at the next site above twice the unit's null-pass floor.
        t0 = taps[0]
        floors = t0.get("null_pass_mean_absolute", [0] * t0["units"])
        resolved = total = 0
        for p in range(len(h["passes"])):
            off = p * per
            for u in range(t0["units"]):
                total += 1
                resolved += v[off + 2 * u] > 2 * floors[u]
        best = max(((rel_l2(p, last) or 0, ps["unit"] + "." + ps["method"]) for p, ps in enumerate(h["passes"])), default=(0, "—"))
        med = lambda xs: fmt(st.median(xs)) if xs else "—"
        print(f"| {h['site']} | {len(h['passes'])} | {len(taps)} | {agree_s} | {floor:.3g} | {taps[0]['site']}: {med(by['zero'])} / "
              f"{med(by['mean'])} | {100 * resolved / max(total, 1):.0f} % | {taps[last]['site']}: {best[0]:.3f} ({best[1]}) |")

if __name__ == "__main__":
    {"patching": patching, "propagation": propagation, "bestsquare": bestsquare}[sys.argv[1]](sys.argv[2])
