#!/usr/bin/env python3
"""Phase 4 summaries for the README, from the products the app wrote (never recomputed statistics):
similarity files (header and matrices), the pair run's interactions.jsonl / curves.jsonl, and the B3
affine runs' summary.jsonl with the --eval-corpus lines.

usage: summarize.py similarity <map folder>
       summarize.py pairs <pair run folder>
       summarize.py b3 <b3 folder of one build> <phase4 folder> <build>
"""
import json, struct, sys, hashlib, statistics, collections
from pathlib import Path

def read_similarity(path):
    data = Path(path).read_bytes()
    body, digest = data[:-32], data[-32:]
    assert hashlib.sha256(body).digest() == digest, "checksum"
    assert body[:8] == b"DCMSIM01"
    (hl,) = struct.unpack_from("<I", body, 8)
    header = json.loads(body[12:12 + hl])
    n = len(header["units"])
    off = 12 + hl
    import array
    raw = array.array("f"); raw.frombytes(body[off:off + 4 * n * n])
    res = array.array("f"); res.frombytes(body[off + 4 * n * n:off + 8 * n * n])
    return header, raw, res

def q(values, fractions):
    s = sorted(values)
    return [s[min(len(s) - 1, int(f * (len(s) - 1)))] for f in fractions]

def similarity(folder):
    for method in ("zero", "mean"):
        for subset in ("", ".selection"):
            p = Path(folder) / "similarity" / f"{method}{subset}.bin"
            if not p.exists():
                continue
            h, raw, res = read_similarity(p)
            n = len(h["units"])
            print(f"## {method}{subset}: {n} units, {sum(u['defined'] for u in h['units'])} defined, "
                  f"{sum(u['residualDefined'] for u in h['units'])} residual-defined, puzzles {h['puzzles']}, build {h['build']}")
            for c in h["components"]:
                print(f"  component {c['space']}: eigenvalue {c['eigenvalue']:.2f}, share {c['share']:.3f}, "
                      f"iterations {c['iterations']}, converged {c['converged']}")
            for b in h["baselines"]:
                qr = q(b["raw"], [0.01, 0.5, 0.99]); qs = q(b["residual"], [0.01, 0.5, 0.99])
                print(f"  baseline {b['space']} raw p1/p50/p99 {qr[0]:.3f}/{qr[1]:.3f}/{qr[2]:.3f}; "
                      f"residual {qs[0]:.3f}/{qs[1]:.3f}/{qs[2]:.3f} ({len(b['raw'])} pairs)")
            if subset:
                continue
            names = [u["name"] for u in h["units"]]
            index = {u: i for i, u in enumerate(names)}
            for unit in ("block1.branch.ch011", "block2.state.ch011", "block0.state.ch035", "stem.ch000"):
                if unit not in index:
                    continue
                i = index[unit]
                row = [(res[i * n + j], names[j]) for j in range(n) if j != i and res[i * n + j] == res[i * n + j]]
                row.sort(reverse=True)
                rawrow = sorted(((raw[i * n + j], names[j]) for j in range(n) if j != i and raw[i * n + j] == raw[i * n + j]), reverse=True)
                print(f"  {unit}: residual top3 " + ", ".join(f"{u} {r:.3f}" for r, u in row[:3])
                      + "; raw top3 " + ", ".join(f"{u} {r:.3f}" for r, u in rawrow[:3]))
            # Same channel across blocks: mean residual r between the same channel at two residual sites.
            groups = {s["site"]: s.get("coordinateGroup") for s in h["sites"]}
            same, other = [], []
            units = h["units"]
            sites_res = [i for i, u in enumerate(units) if u.get("index") is not None and groups.get(u["site"]) is not None]
            by_site = collections.defaultdict(dict)
            for i in sites_res:
                by_site[units[i]["site"]][units[i]["index"]] = i
            sites = sorted(by_site)
            for a in range(len(sites)):
                for b in range(a + 1, len(sites)):
                    A, B = by_site[sites[a]], by_site[sites[b]]
                    for ch, i in A.items():
                        j = B.get(ch)
                        if j is not None and res[i * n + j] == res[i * n + j]:
                            same.append(res[i * n + j])
                        k = B.get((ch + 1) % 128)
                        if k is not None and res[i * n + k] == res[i * n + k]:
                            other.append(res[i * n + k])
            if same:
                print(f"  same channel across residual sites: mean residual r {statistics.mean(same):.3f} over {len(same)} pairs; "
                      f"neighbouring channel {statistics.mean(other):.3f} over {len(other)}")

def pairs(folder):
    folder = Path(folder)
    rows = [json.loads(l) for l in (folder / "interactions.jsonl").read_text().splitlines() if l]
    print(json.dumps(json.loads((folder / "summary.json").read_text()), sort_keys=True))
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["method"], r["kind"])].append(r)
    print("| Method | Kind | Pairs | Mean I (NLL) | Median I (NLL) | Mean I (margin) | Chosen pairs above their nulls' 95th pct (NLL) | below 5th |")
    print("|---|---|---|---|---|---|---|---|")
    for (m, k), rs in sorted(by.items()):
        nll = [r["nll"]["mean"] for r in rs if r.get("nll")]
        mar = [r["margin"]["mean"] for r in rs if r.get("margin")]
        if k == "null":
            hi = lo = "—"
        else:
            p = [r["nll_against_nulls"]["percentile"] for r in rs if r.get("nll_against_nulls")]
            hi = f"{sum(1 for x in p if x > 95)} / {len(p)}"; lo = f"{sum(1 for x in p if x < 5)} / {len(p)}"
        print(f"| {m} | {k} | {len(rs)} | {statistics.mean(nll):+.4f} | {statistics.median(nll):+.4f} | "
              f"{statistics.mean(mar):+.4f} | {hi} | {lo} |")
    # Independence on solve bits, pooled per kind.
    print("\n| Method | Kind | Lost under A+B (observed) | Expected under independence | Observed / expected |")
    print("|---|---|---|---|---|")
    for (m, k), rs in sorted(by.items()):
        obs = exp = 0.0
        for r in rs:
            # From the counts, which every category carries (a category under 30 puzzles has null rates, ST4);
            # pooled over categories the counts are large again.
            for c in r["independence"]:
                n = c["intactSolved"]
                obs += c["lostAB"]; exp += n * (1 - (1 - c["lostA"] / n) * (1 - c["lostB"] / n))
        print(f"| {m} | {k} | {obs:.0f} | {exp:.0f} | {obs / exp if exp else float('nan'):.3f} |")
    top = sorted((r for r in rows if r["kind"] != "null" and r.get("nll")), key=lambda r: -abs(r["nll"]["mean"]))[:8]
    print("\nLargest |mean I| (NLL) among chosen pairs:")
    for r in top:
        print(f"  {r['method']} {r['kind']} {r['a']} + {r['b']}: I {r['nll']['mean']:+.4f} ± {r['nll']['se']:.4f}, "
              f"margin {r['margin']['mean']:+.4f}, damage A/B/AB {r['mean_damage_a']:+.4f}/{r['mean_damage_b']:+.4f}/"
              f"{r['mean_damage_ab']:+.4f}, null pct {r['nll_against_nulls']['percentile'] if r.get('nll_against_nulls') else '—'}, "
              f"selection r {r['selection_residual_r']}")
    curves = [json.loads(l) for l in (folder / "curves.jsonl").read_text().splitlines() if l]
    print("\n| Method | k | Top-k Δ solve rate | Random-k mean | Random-k min / max |")
    print("|---|---|---|---|---|")
    for m in ("zero", "mean"):
        for k in range(1, 9):
            t = [c["solve_rate_change"] for c in curves if c["method"] == m and c["k"] == k and c["kind"] == "top"]
            rnd = [c["solve_rate_change"] for c in curves if c["method"] == m and c["k"] == k and c["kind"] == "random"]
            if t and rnd:
                print(f"| {m} | {k} | {100 * t[0]:+.2f} pts | {100 * statistics.mean(rnd):+.2f} pts | "
                      f"{100 * min(rnd):+.2f} / {100 * max(rnd):+.2f} |")

def b3(b3folder, phase4, build):
    print("| Step | Unit | Setting | Δ solved (pts) | Δ NLL | Δ v | Corpus Δ policy NLL | Corpus Δ value CE |")
    print("|---|---|---|---|---|---|---|---|")
    for step in (762000, 772000, 782000):
        lines = [json.loads(l) for l in (Path(b3folder) / f"step{step}" / "summary.jsonl").read_text().splitlines() if l]
        evals = [json.loads(l) for l in (Path(phase4) / "b3" / f"eval-{build}-step{step}.jsonl").read_text().splitlines() if l]
        plain = next(e for e in evals if "affine" not in e)
        ev = {(e["affine"]["unit"], e["affine"]["label"]): e for e in evals if "affine" in e}
        for l in lines:
            e = ev.get((l["unit"], l["label"]))
            cp = f"{e['policy_nll'] - plain['policy_nll']:+.4f}" if e else "—"
            cv = f"{e['value_ce'] - plain['value_ce']:+.4f}" if e else "—"
            print(f"| {step} | {l['unit']} | {l['label']} | {100 * l['solve_rate_change']:+.2f} | {l['mean_nll_change']:+.4f} | "
                  f"{l['mean_value_change']:+.4f} | {cp} | {cv} |")
        identity = [e for (u, lab), e in ev.items() if lab == "g1_b0"]
        for e in identity:
            print(f"  check {step} {e['affine']['unit']} g1_b0 corpus policy_nll {e['policy_nll']!r} vs plain {plain['policy_nll']!r}, "
                  f"value_ce {e['value_ce']!r} vs {plain['value_ce']!r}")

if __name__ == "__main__":
    {"similarity": similarity, "pairs": pairs, "b3": b3}[sys.argv[1]](*sys.argv[2:])
