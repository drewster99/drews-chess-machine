#!/usr/bin/env python3
"""Re-derive the 2026-12-13 theme table under ST2 (NETWORK_INSIGHT_PLAN.md, phase 2).

Reads only what the app wrote: a run's units.jsonl (overall solve change) and breakdowns.jsonl (every
cell and every tested contrast, computed by AblationSummary). No statistic is computed here; the two
rankings differ only in which stored number they sort by:

- the 2026-12-13 rule: filtered - overall (a tag cell's delta solve rate minus the unit's overall
  delta solve rate), among cells with q < 0.01;
- ST2: the stored contrast (the tag against its complement), among flagged contrasts
  (q <= 0.05, |contrast| >= 0.01).

usage: rederive_theme_table.py <run folder> <out.md>
"""
import json
import sys

ROWS = [("block2.state.ch011", "promotion"), ("block0.state.ch035", "zugzwang"),
        ("block0.state.ch018", "mate"), ("block2.state.ch073", "hangingPiece")]
TOP = 10


def load(run):
    overall = {}
    with open(f"{run}/units.jsonl") as f:
        for line in f:
            u = json.loads(line)
            if u["index"] is None:
                continue
            overall[(u["unit"], u["method"])] = (u["solved"] - u["intactSolved"]) / u["puzzles"]
    tags = {}
    with open(f"{run}/breakdowns.jsonl") as f:
        for line in f:
            b = json.loads(line)
            key = (b["unit"], b["method"])
            if key not in overall:
                continue
            if "contrasts" not in b:
                sys.exit(f"{run}: summaries predate the contrasts; rebuild them first")
            cells = {c["key"]: c for c in b["cells"] if c["kind"] == "tag"}
            contrasts = {c["key"]: c for c in b["contrasts"] if c["kind"] == "tag"}
            tags[key] = (cells, contrasts)
    return overall, tags


def fmt(x, digits=2):
    return "" if x is None else f"{x * 100:+.{digits}f}"


def main():
    run, out = sys.argv[1], sys.argv[2]
    overall, tags = load(run)
    lines = ["# 2026-12-13 theme table re-derived under ST2", "",
             f"Run: `{run}`. Points are percentage points of solve rate. `f-o` = filtered - overall (the "
             "2026-12-13 rule, cells at q < 0.01); `contrast` = the tag against its complement (ST2, flagged at "
             "q <= 0.05 and |contrast| >= 1 pt). Single units only.", ""]
    for method in ("zero", "mean"):
        def ranks(tag):
            """Each unit's rank (1 = most negative) under each rule, among the units it ranks."""
            old, new = [], []
            for (unit, m), (cells, contrasts) in tags.items():
                if m != method or tag not in cells:
                    continue
                cell = cells[tag]
                if cell["q"] is not None and cell["q"] < 0.01:
                    old.append((cell["deltaSolveRate"] - overall[(unit, m)], unit))
                c = contrasts.get(tag)
                if c is not None and c["flagged"]:
                    new.append((c["contrast"], unit))
            return ({u: i + 1 for i, (_, u) in enumerate(sorted(old))}, {u: i + 1 for i, (_, u) in enumerate(sorted(new))},
                    len(old), len(new))

        lines += [f"## {method} ablation", "", "### The four 2026-12-13 rows", "",
                  "| unit | tag | puzzles | lost | gained | cell q | f-o | contrast | contrast q | flagged | rank f-o | rank contrast |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for unit, tag in ROWS:
            entry = tags.get((unit, method))
            if entry is None or tag not in entry[0]:
                lines.append(f"| {unit} | {tag} | (no pass) | | | | | | | |")
                continue
            cell, contrast = entry[0][tag], entry[1].get(tag)
            fo = cell["deltaSolveRate"] - overall[(unit, method)]
            cell_q = "" if cell["q"] is None else f"{cell['q']:.2e}"
            contrast_value = fmt(contrast["contrast"]) if contrast else "n/a"
            contrast_q = f"{contrast['q']:.2e}" if contrast else ""
            flagged = "yes" if contrast and contrast["flagged"] else "no"
            old_rank, new_rank, old_n, new_n = ranks(tag)
            rank_old = f"{old_rank[unit]} of {old_n}" if unit in old_rank else f"- of {old_n}"
            rank_new = f"{new_rank[unit]} of {new_n}" if unit in new_rank else f"- of {new_n}"
            lines.append(f"| {unit} | {tag} | {cell['puzzles']} | {cell['lost']} | {cell['gained']} | {cell_q} | "
                         f"{fmt(fo)} | {contrast_value} | {contrast_q} | {flagged} | {rank_old} | {rank_new} |")
        for _, tag in ROWS:
            old, new = [], []
            for (unit, m), (cells, contrasts) in tags.items():
                if m != method or tag not in cells:
                    continue
                cell = cells[tag]
                if cell["q"] is not None and cell["q"] < 0.01:
                    old.append((cell["deltaSolveRate"] - overall[(unit, m)], unit))
                c = contrasts.get(tag)
                if c is not None and c["flagged"]:
                    new.append((c["contrast"], unit))
            old.sort()
            new.sort()
            old_top, new_top = [u for _, u in old[:TOP]], [u for _, u in new[:TOP]]
            lines += ["", f"### `{tag}`: the {TOP} most negative units by each rule", "",
                      "| rank | f-o (2026-12-13) | contrast (ST2) |", "|---|---|---|"]
            for i in range(TOP):
                a = f"{old[i][1]} ({fmt(old[i][0])})" if i < len(old) else ""
                b = f"{new[i][1]} ({fmt(new[i][0])})" if i < len(new) else ""
                lines.append(f"| {i + 1} | {a} | {b} |")
            only_old = [u for u in old_top if u not in new_top]
            only_new = [u for u in new_top if u not in old_top]
            lines += ["", f"In the old top {TOP} only: {', '.join(only_old) or 'none'}. "
                          f"In the ST2 top {TOP} only: {', '.join(only_new) or 'none'}. "
                          f"Units at cell q < 0.01: {len(old)}; flagged contrasts: {len(new)}."]
        lines.append("")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
