#!/usr/bin/env python3
"""Markdown tables of phase 9's outputs (NETWORK_INSIGHT_PLAN.md phase 9).

usage:
  summarize_p9.py pilot <saliency pilot folder> [gpu-runs.txt]   # the gradient network's ladder
  summarize_p9.py saliency <A6 folder>                           # checks, method agreement, per theme
  summarize_p9.py heads <A7 folder>                              # policy calibration, head agreement
  summarize_p9.py reliability <eval-corpus jsonl>                # value calibration on held-out games
Reads only the files the app wrote; computes no statistic the app did not, except counts and the
selection of rows shown.
"""
import glob, json, os, re, sys


def fmt(x, digits=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def pilot(folder, runs=None):
    """One row per rung, joined to its run line by its exact name (grad-pilot-<chunk>-<build tag>)."""
    tag = os.path.basename(os.path.normpath(folder)).replace("saliency-pilot-", "")
    ends = {}
    if runs:
        for line in open(runs):
            m = re.search(r"end (grad-pilot-(\d+)-(\S+)) exit=(\d+) seconds=(\d+) peak_rss_bytes=(\d*) "
                          r"peak_footprint_bytes=(\d*) .*? fault=(.*?) slow=(.*?) watcher_stop=(.*?) problem=(.*)$", line)
            if m and m[3] == tag:
                ends[int(m[2])] = m
    print("| Chunk | Positions | fp32 vs production solve differences | Max \\|Δ margin\\| | Plane-17 FD agreement "
          "| FD relative error median / p99 / max | Submissions | GPU ms median / max | Wall s median / max "
          "| Run wall (s) | Peak footprint | Exit, fault, slow, watcher stop, problem |")
    print("|---:|---:|---:|---:|---:|---|---:|---|---|---:|---:|---|")
    for path in sorted(glob.glob(os.path.join(folder, "pilot-*.json")), key=lambda p: int(re.findall(r"\d+", p)[-1])):
        r = json.load(open(path))
        e = r.get("finite_difference_relative_error", {})
        t = r["submission_timing"]
        c = r["chunk_positions"]
        m = ends.get(c)
        peak = f"{int(m[7]) / 1024 ** 3:.1f} GB" if m and m[7] else "—"
        outcome = f"{m[4]}, {m[8]}, {m[9]}, {m[10]}, {m[11]}" if m else "—"
        print(f"| {c:,} | {r['positions']:,} | {r['fp32_vs_production_solve_differences']} "
              f"({100 * r['fp32_vs_production_solve_differences'] / r['positions']:.2f} %) "
              f"| {r['fp32_vs_production_max_abs_margin_difference']:.3f} | {r['finite_difference_agreeing']:,} "
              f"({100 * r['finite_difference_agreement']:.2f} %) | {fmt(e.get('median'), 4)} / {fmt(e.get('p99'), 4)} / "
              f"{fmt(e.get('max'), 3)} | {t['submissions']} | {fmt(t['gpu_ms_median'], 0)} / {fmt(t['gpu_ms_max'], 0)} "
              f"| {t['wall_seconds_median']:.2f} / {t['wall_seconds_max']:.2f} | {m[5] if m else '—'} | {peak} | {outcome} |")


def saliency(folder):
    s = json.load(open(os.path.join(folder, "summary.json")))
    m = json.load(open(os.path.join(folder, "manifest.json")))
    # Manifests before --saliency-select recorded missed puzzles only, under
    # missed_puzzles_with_margin; later ones name the selection.
    selection = m.get("puzzle_selection", "missed")
    candidates = m["candidate_puzzles_with_margin"] if "candidate_puzzles_with_margin" in m else m["missed_puzzles_with_margin"]
    print(f"Puzzles: {s['puzzles']} of {candidates:,} {selection} puzzles with a margin; "
          f"build {m['build']} ({m['git']}); {m['seconds']:.0f} s.\n")
    print("**Checks**\n")
    sc = s["sanity_check"]
    print("| Check | Value | Passed |\n|---|---|---|")
    for method, v in sc["by_method"].items():
        print(f"| Trained vs random weights, median Spearman, {method} ({v['puzzles_defined']} puzzles) "
              f"| {fmt(v['median_spearman'])} (≤ {sc['maximum_median_spearman']}) | {v['passed']} |")
    fd = s["finite_difference"]
    e = fd.get("relative_error", {})
    print(f"| Plane-17 gradient vs central difference | {fd['agreeing']} agree ({100 * fd['agreement']:.1f} %), "
          f"relative error median {fmt(e.get('median'), 4)}, p99 {fmt(e.get('p99'), 4)} | {fd['passed']} |")
    fp = s["fp32_vs_production"]
    print(f"| fp32 network vs production | {fp['solve_differences']} solve differences ({fp['margin_sign_differences']} "
          f"frozen-margin sign differences, max \\|Δ margin\\| {fp['max_abs_margin_difference']:.3f}) | {fp['within_bound']} |\n")
    print("**Method agreement (trained, median per-puzzle Spearman)**\n")
    print("| Pair | Median Spearman | Puzzles |\n|---|---:|---:|")
    for k, v in s["method_agreement"].items():
        print(f"| {k} | {fmt(v['median_spearman'])} | {v['puzzles_defined']} |")
    print("\n**Edit statuses (all squares of all puzzles)**\n")
    print("| Status | Squares |\n|---|---:|")
    for k, v in sorted(s["edit_status_counts"].items(), key=lambda kv: -kv[1]):
        print(f"| {k} | {v:,} |")
    print("\n**Share of |saliency| by square (mean over puzzles)**\n")
    print("| Theme | Puzzles | Method | Solution from | Solution to | Rival from | Rival to | Whole-board share (gradient) |")
    print("|---|---:|---|---:|---:|---:|---:|---:|")
    themes = sorted(s["by_theme"].items(), key=lambda kv: -kv[1]["puzzles"])
    shown = [t for t in themes if t[0] == "all"] + [t for t in themes if t[0] != "all"][:15]
    for theme, entry in shown:
        if "statistics" in entry:
            print(f"| {theme} | {entry['puzzles']} | — | {entry['statistics']} | | | | |")
            continue
        for method in ("edits", "occlusion", "gradient_x_input"):
            sh = entry[method]["mean_share_of_abs_saliency"]
            cell = lambda k: f"{fmt(sh[k]['mean'])} ({sh[k]['puzzles']})"
            whole = fmt(entry["gradient_whole_board_share_mean"]) if method == "gradient_x_input" else ""
            print(f"| {theme} | {entry['puzzles']} | {method} | {cell('solution_from')} | {cell('solution_to')} "
                  f"| {cell('rival_from')} | {cell('rival_to')} | {whole} |")
    print(f"\nGradient × input: {s['gradient']['note']} (trunk only: {s['gradient']['trunk_only']}).")
    side = s["aligned_grid"]["side"]
    centre = side // 2
    for method in ("edits", "occlusion", "gradient_x_input"):
        if method not in s["by_theme"]["all"]:
            continue
        grid = s["by_theme"]["all"][method]["aligned_mean"]
        counts = s["by_theme"]["all"][method]["aligned_count"]
        print(f"\n**All puzzles, {method}: mean saliency by offset from the solution's from-square "
              f"(mover's frame, row −1 = one rank forward; centre = the from-square)**\n")
        print("| row \\ col | " + " | ".join(f"{c - centre:+d}" for c in range(centre - 3, centre + 4)) + " |")
        print("|---|" + "---:|" * 7)
        for r in range(centre - 3, centre + 4):
            cells = []
            for c in range(centre - 3, centre + 4):
                k = r * side + c
                cells.append(fmt(grid[k]))
            print(f"| {r - centre:+d} | " + " | ".join(cells) + " |")


def heads(folder):
    s = json.load(open(os.path.join(folder, "summary.json")))
    m = json.load(open(os.path.join(folder, "manifest.json")))
    print(f"Puzzles {s['puzzles']:,}, misses {s['misses']:,}; build {m['build']} ({m['git']}); {m['seconds']:.0f} s.\n")
    pc = s["policy_calibration"]
    print(f"**Policy calibration** (forecast: {pc['forecast']}; outcome: {pc['outcome']}; "
          f"ECE {fmt(pc['expected_calibration_error'], 4)})\n")
    print("| Top-1 probability | Puzzles | Mean top-1 probability | Agreement | Mean summed acceptable probability |")
    print("|---|---:|---:|---:|---:|")
    for b in pc["bins"]:
        print(f"| {b['low']:.1f}–{b['high']:.1f} | {b['count']:,} | {fmt(b['mean_forecast'])} | {fmt(b['frequency'])} "
              f"| {fmt(b['mean_summed_acceptable_probability'])} |")
    ha = s["head_agreement"]

    def table(name, keys=None, limit=None):
        rows = ha.get(name, {})
        items = sorted(rows.items(), key=lambda kv: -kv[1]["pairs"])
        if keys:
            items = [(k, rows[k]) for k in keys if k in rows]
        if limit:
            items = items[:limit]
        print(f"\n**{name}**\n")
        print("| Key | Pairs | Value prefers right | Prefers played | Tie | Share right | Mean v(right) | Mean v(played) "
              "| Mean v(parent) |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k, v in items:
            print(f"| {k} | {v['pairs']:,} | {v['value_prefers_right']:,} | {v['value_prefers_played']:,} "
                  f"| {v['value_prefers_tie']:,} | {fmt(v.get('share_value_prefers_right'))} "
                  f"| {fmt(v.get('mean_value_right'))} | {fmt(v.get('mean_value_played'))} | {fmt(v.get('mean_value_parent'))} |")

    table("overall")
    table("by_terminal", ["both_network", "right_terminal", "played_terminal", "both_terminal"])
    table("both_network_by_right_move_type", ["sacrifice", "capture", "check", "quiet"])
    table("by_right_move_type", ["sacrifice", "capture", "check", "quiet"])
    table("by_played_move_type", ["sacrifice", "capture", "check", "quiet"])
    table("by_category")
    table("by_theme", limit=20)


def reliability(path):
    for line in open(path):
        r = json.loads(line)
        if r.get("event") != "eval":
            print(f"error line: {r}")
            continue
        rel = r["reliability"]
        print(f"\n**{os.path.basename(r['model'])}** (step {r['training_step']}): {rel['positions']:,} positions "
              f"({rel['position_choice']}); Brier {fmt(rel['brier'], 4)}, log score {fmt(rel['log_score'], 4)}; "
              f"value_acc {fmt(r['value_acc'], 4)}, mean W/D/L {fmt(r['p_win'])} / {fmt(r['p_draw'])} / {fmt(r['p_loss'])}\n")
        print("| Bin | " + " | ".join(f"{c} n / forecast / frequency" for c in ("win", "draw", "loss")) + " |")
        print("|---|---|---|---|")
        for b in range(len(rel["classes"]["win"]["bins"])):
            cells = []
            for c in ("win", "draw", "loss"):
                x = rel["classes"][c]["bins"][b]
                cells.append(f"{x['count']:,} / {fmt(x['mean_forecast'])} / {fmt(x['frequency'])}")
            lo = rel["classes"]["win"]["bins"][b]["low"]
            print(f"| {lo:.1f}–{lo + 0.1:.1f} | " + " | ".join(cells) + " |")
        print("| ECE | " + " | ".join(fmt(rel["classes"][c]["expected_calibration_error"], 4) for c in ("win", "draw", "loss")) + " |")


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "pilot":
        pilot(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif kind == "saliency":
        saliency(sys.argv[2])
    elif kind == "heads":
        heads(sys.argv[2])
    elif kind == "reliability":
        reliability(sys.argv[2])
    else:
        sys.exit(__doc__)
