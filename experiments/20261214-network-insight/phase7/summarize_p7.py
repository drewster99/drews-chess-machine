#!/usr/bin/env python3
"""Phase 7 tables (NETWORK_INSIGHT_PLAN.md phase 7) from the commands' own outputs, never recomputed here.

Writes phase7/<name>.md for each product present:
  lens.md         A4: solved / rank-1 share / median rank by block, raw and tuned, per checkpoint; themes
  probes.md       A3: per site, selected labels' test AUROC (or R²) beside the control and the untrained twin
  similarity.md   A8: within 782,000 CKA (from similarity-782000-within.json) and the paired passes
  negadv.md       B6: gradient share, pushed-down groups, later checkpoints, soundness
usage: summarize_p7.py <Insight folder> <frozen build name> [<build name of the B6 run>]
"""
import glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
insight, build = sys.argv[1], sys.argv[2]
negadv_build = sys.argv[3] if len(sys.argv) > 3 else build


def load(path):
    with open(path) as f:
        return json.load(f)


def write(name, lines):
    with open(os.path.join(HERE, name), "w") as f:
        f.write("\n".join(lines) + "\n")


def fmt(value, digits=3):
    return "" if value is None else f"{value:.{digits}f}"


# A4 ---------------------------------------------------------------------------------------------------------------
lens_dirs = sorted(glob.glob(os.path.join(insight, "logit-lens", f"{build}-*")))
lines = ["# A4 logit and tuned lens (large set, 90,378 puzzles)", ""]
rows = []
for d in lens_dirs:
    summary_path = os.path.join(d, "summary.json")
    if not os.path.exists(summary_path):
        continue
    s = load(summary_path)
    name = os.path.basename(d)[len(build) + 1:]
    if "chunk" in name and not name.endswith("chunk8192"):
        continue
    rows.append((name.replace("-chunk8192", ""), s))
if rows:
    lines += ["Solved (rank-1 share, median rank) per block; production = the checkpoint itself. "
              "`raw` reads the block's state through the production tail; `tuned` maps it onto the last block's "
              "state first (ridge on F3's train fold, λ on validation).", ""]
    lines += ["| checkpoint | lens | block 0 | block 1 | block 2 | block 3 | block 4 | production |",
              "|---|---|---|---|---|---|---|---|"]
    for name, s in rows:
        for kind in ["raw", "tuned"]:
            cells = []
            for b in range(s["blocks"]):
                lens = next((l for l in s["lenses"] if l["kind"] == kind and l["block"] == b), None)
                cells.append("" if lens is None else
                             f"{lens['solved']:,} ({lens['rank_one_fraction']:.3f}, {lens['median_rank']:g})")
            if any(cells):
                p = s["production"]
                lines.append(f"| {int(name):,} | {kind} | " + " | ".join(cells)
                             + f" | {p['solved']:,} ({p['rank_one_fraction']:.3f}, {p['median_rank']:g}) |")
    lines += ["", "Raw lens at the last block against production (must be 0): "
              + ", ".join(f"{int(n):,}: {s['last_block_raw_vs_production']['solve_differences']}" for n, s in rows), ""]
    tuned_fits = [(n, s) for n, s in rows if any(l["kind"] == "tuned" for l in s["lenses"])]
    for name, s in tuned_fits:
        lines.append(f"Tuned fits at {int(name):,} (validation R² onto the last block's state; λ relative): "
                     + ", ".join(f"block {l['block']}: {l['fit']['validation_r2']:.3f} ({l['fit']['lambda_relative']:g})"
                                 for l in s["lenses"] if l["kind"] == "tuned"))
    lines.append("")
    # Themes at 782,000: first block whose median rank is 1, tuned and raw.
    last = next((s for n, s in rows if n == "782000"), None)
    if last:
        lines += ["## Themes at 782,000 (themes with ≥ 500 puzzles)", "",
                  "| theme | puzzles | tuned median rank by block | first block at median 1 (tuned) | raw median rank by block | first (raw) |",
                  "|---|---:|---|---|---|---|"]
        raw = {t["theme"]: t for t in last.get("themes_raw", [])}
        for t in sorted(last.get("themes_tuned", []), key=lambda t: -t["puzzles"]):
            if t["puzzles"] < 500:
                continue
            r = raw.get(t["theme"], {})
            lines.append(f"| {t['theme']} | {t['puzzles']:,} | {' / '.join(f'{m:g}' for m in t['median_rank_by_block'])} | "
                         f"{'' if t['first_block_median_rank_one'] is None else t['first_block_median_rank_one']} | "
                         f"{' / '.join(f'{m:g}' for m in r.get('median_rank_by_block', []))} | "
                         f"{'' if r.get('first_block_median_rank_one') is None else r.get('first_block_median_rank_one')} |")
    write("lens.md", lines)

# A3 ---------------------------------------------------------------------------------------------------------------
probe_dirs = {os.path.basename(d)[len(build) + 1:]: d for d in glob.glob(os.path.join(insight, "concept-probes", f"{build}-*"))}
if "782000" in probe_dirs:
    trained = load(os.path.join(probe_dirs["782000"], "probes.json"))["sites"]
    twin = load(os.path.join(probe_dirs["twin-step0"], "probes.json"))["sites"] if "twin-step0" in probe_dirs else []
    twin_by = {s["site"]: s for s in twin}
    square_labels = ["mover_pinned", "opponent_hanging", "mover_hanging", "opponent_attacked_by", "mover_king_ring_attacked",
                     "opponent_passed_pawn", "mover_isolated_pawn", "checker"]
    position_labels = ["in_check", "material_balance", "legal_moves", "mover_mobility", "phase_bucket"]
    lines = ["# A3 concept probes (R-mxrv 782,000; held-out sample, test fold)", "",
             "Square labels: test AUROC of the probe / of its control task (labels permuted within fold, square and "
             "piece) / of the same probe on the untrained start model (twin). Prevalence in the first row.", ""]
    head = "| site | " + " | ".join(square_labels) + " |"
    lines += [head, "|---|" + "---|" * len(square_labels)]

    def label_row(site, kind, label):
        return next((r for r in site.get(kind, []) if r["label"] == label), None)

    first = next(s for s in trained if s.get("square_labels"))
    lines.append("| prevalence | " + " | ".join(fmt(label_row(first, "square_labels", l)["test"]["prevalence"], 4)
                                                for l in square_labels) + " |")
    for site in trained:
        if not site.get("square_labels"):
            continue
        cells = []
        for label in square_labels:
            r = label_row(site, "square_labels", label)
            t = label_row(twin_by.get(site["site"], {}), "square_labels", label)
            cells.append(f"{fmt(r['test']['auroc'])} / {fmt(r['control']['auroc'])} / {fmt(t['test']['auroc']) if t else ''}")
        lines.append(f"| {site['site']} | " + " | ".join(cells) + " |")
    lines += ["", "Position labels: test R² (AUROC for in_check) of the probe / control / twin.", "",
              "| site | " + " | ".join(position_labels) + " |", "|---|" + "---|" * len(position_labels)]
    for site in trained:
        cells = []
        for label in position_labels:
            r = label_row(site, "position_labels", label)
            t = label_row(twin_by.get(site["site"], {}), "position_labels", label)
            key = "auroc" if r["binary"] else "r2"
            cells.append(f"{fmt(r['test'][key])} / {fmt(r['control'][key])} / {fmt(t['test'][key]) if t else ''}")
        lines.append(f"| {site['site']} | " + " | ".join(cells) + " |")
    write("probes.md", lines)

# A8 ---------------------------------------------------------------------------------------------------------------
lines = ["# A8 representation similarity", ""]
within = os.path.join(HERE, "similarity-782000-within.json")
if os.path.exists(within):
    w = load(within)
    cka = {(e["a"], e["b"]): e["cka"] for e in w["cka"]}
    sites = ["input", "stem", "block0.state", "block1.state", "block2.state", "block3.state", "block4.state", "tower",
             "policy.pre", "value.conv"]
    lines += ["## Within 782,000 (debiased linear CKA, (position, square) rows, all folds)", "",
              "| | " + " | ".join(sites) + " |", "|---|" + "---|" * len(sites)]
    for a in sites:
        lines.append(f"| {a} | " + " | ".join(fmt(cka.get((a, b), cka.get((b, a))), 2) for b in sites) + " |")
    lines.append("")
pair_files = sorted(glob.glob(os.path.join(HERE, "similarity-pair-*.json")))
if pair_files:
    lines += ["## Paired passes (same site in both models)", "",
              "| pair | site | CKA | median diagonal test r | accepted matches | identity matches | low-variance A/B |",
              "|---|---|---:|---:|---:|---:|---|"]
    for path in pair_files:
        p = load(path)
        name = os.path.basename(path)[len("similarity-pair-"):-len(".json")]
        cka = {(e["a"], e["b"]): e["cka"] for e in p["cka"]}
        for m in p.get("matching", []):
            site = m["site"]
            lines.append(f"| {name} | {site} | {fmt(cka.get(('A:' + site, 'B:' + site)))} | "
                         f"{fmt(m['median_diagonal_test_r'])} | {m['accepted_matches']} / {m['channels_a']} | "
                         f"{m['identity_matches']} | {len(m['low_variance_a'])}/{len(m['low_variance_b'])} |")
    lines.append("")
write("similarity.md", lines)

# B6 ---------------------------------------------------------------------------------------------------------------
negadv = os.path.join(insight, "negadv-audit", f"{negadv_build}-782000", "report.json")
if os.path.exists(negadv):
    r = load(negadv)
    share = r["gradient_share_at_logits"]
    lines = ["# B6 negative-advantage audit (R-mxrv 782,000 trainer snapshot)", "",
             f"{r['samples']:,} samples in {r['sampler']['batches']} batches of {r['sampler']['batch_size']:,} "
             f". Unlikelihood share of the "
             f"summed per-sample gradient norms at the logits: {share['negative']:.3f}. Snapshot unchanged: "
             f"{r['snapshot']['unchanged_after']}.", "",
             "| group | pushed down | mean Â | mean p(played) | played by a later checkpoint | evaluated | sound (≤ 50 cp) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for g in r["groups"]:
        lines.append(f"| {g['group']} | {g['pushed_down']:,} | {g['mean_normalized_advantage']:.3f} | "
                     f"{g['mean_played_probability']:.3f} | {g['played_later']:,} | {g['evaluated']:,} | {g['sound']:,} |")
    lines += ["", "| later checkpoint | plays the pushed-down move (top 1) |", "|---|---:|"]
    for c in r["later_checkpoints"]:
        lines.append(f"| {c['training_step']:,} | {c['plays_pushed_down']:,} |")
    write("negadv.md", lines)
