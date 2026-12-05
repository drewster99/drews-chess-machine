#!/usr/bin/env python3
"""HTML report for one `--engram-frequency` output folder.

Usage: engram_frequency_report.py <output folder> [--out <file>]

Reads only the folder's manifest.json and CSVs and writes report.html into the
folder (or --out). Deterministic: no clock, no randomness, inputs read in sorted
order, numbers in fixed formats, charts as inline SVG — the same folder always
gives the same file byte for byte. Plan:
documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md ("Report").
"""
import csv, html, json, math, os, sys

# Set by main() from the manifest: the feature sets this run counted, in output order.
VARIANTS = []
WINDOW_SETS = ["patch3x3", "patch3x3_rank", "patch3x3_file", "patch3x3_square"]
LABELS = {"patch3x3": "3×3 patch", "patch3x3_rank": "3×3 + rank", "patch3x3_file": "3×3 + file",
          "patch3x3_square": "3×3 + square", "pawn_window5x5": "pawn window 5×5", "pawn_files": "pawn files",
          "rays": "rays", "king_zone": "king zone", "material": "material", "knight_squares": "knight squares"}
# Categorical slots 1-4 of the reference palette (light, dark), fixed order by variant.
# Categorical slots 1-8 of the reference palette (light, dark); each chart group starts at slot 1.
SERIES = [("#257de0", "#338ced"), ("#f47230", "#e76624"), ("#00b894", "#00a888"), ("#f2a600", "#d28e05"),
          ("#ee7fac", "#e24d8b"), ("#008a17", "#0aac23"), ("#6a4ce2", "#9887ef"), ("#ec4647", "#eb6263")]


def groups():
    """Chart groups: the 3×3 family, then the other sets (each ≤ 8 series)."""
    window = [v for v in VARIANTS if v in WINDOW_SETS]
    other = [v for v in VARIANTS if v not in WINDOW_SETS]
    return [(name, g) for name, g in (("3×3 family", window), ("Other feature sets", other)) if g]
# Filled glyphs for both sides; side is shown by color (mover light, opponent dark), not glyph outline.
GLYPH = {".": "", "#": "", "-": "", "o": "", "P": "♟", "N": "♞", "B": "♝", "R": "♜", "Q": "♛", "K": "♚",
         "p": "♟", "n": "♞", "b": "♝", "r": "♜", "q": "♛", "k": "♚"}
TOP_SHOWN = 24
LIFT_SHOWN_IMPACT = 48


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def esc(x):
    return html.escape(str(x), quote=True)


def fmt_int(n):
    return f"{int(n):,}"


def fmt_pct(x, digits=2):
    return f"{100 * float(x):.{digits}f}%"


def place_labels(items, top, bottom, gap=15):
    """items: [(y, label, slot)] -> [(y_text, y_anchor, label, slot)], spaced at least `gap` px apart."""
    items = sorted(items)
    ys = []
    for y, _, _ in items:
        ys.append(max(y, ys[-1] + gap) if ys else y)
    overflow = ys[-1] - bottom if ys else 0
    if overflow > 0:
        ys = [y - overflow for y in ys]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + gap)
    ys = [max(y, top) for y in ys]
    return [(ty, y, label, slot) for ty, (y, label, slot) in zip(ys, items)]


def svg_line_chart(series, xs_in, x_labels, y_max, title, y_fmt, x_title, y_title,
                   log_y=False, y_min=None, log_x=False, x_ticks=None):
    """series: [(label, slot, [y or None per x])].

    Categorical x (evenly spaced, `x_labels`) unless `log_x`, where `xs_in` are positive
    numbers placed on a log axis with ticks at `x_ticks`. Series are named in a right-hand
    column at their last point's height, spaced so names never overlap.
    """
    w, h, ml, mr, mt, mb = 700, 300, 84, 150, 16, 44
    pw, ph = w - ml - mr, h - mt - mb
    n = len(xs_in)
    if log_x:
        lo_x, hi_x = math.log10(min(xs_in)), math.log10(max(xs_in))
        tx = lambda v: ml + (math.log10(v) - lo_x) / ((hi_x - lo_x) or 1) * pw
        xs = [tx(v) for v in xs_in]
    else:
        xs = [ml + (pw * i / (n - 1) if n > 1 else pw / 2) for i in range(n)]
    if log_y:
        lo, hi = math.log10(y_min), math.log10(y_max)
        ty = lambda v: mt + ph - (math.log10(v) - lo) / ((hi - lo) or 1) * ph
        yticks = [10 ** e for e in range(int(math.floor(lo)), int(math.ceil(hi)) + 1)]
    else:
        ty = lambda v: mt + ph - v / y_max * ph
        yticks = [y_max * i / 4 for i in range(5)]
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}" class="chart">']
    for t in yticks:
        y = ty(t)
        out.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end" class="tick">{esc(y_fmt(t))}</text>')
    if log_x:
        for t in x_ticks:
            x = tx(t)
            out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{mt}" y2="{mt + ph}" class="grid"/>')
            out.append(f'<text x="{x:.1f}" y="{mt + ph + 18}" text-anchor="middle" class="tick">{esc(f"{t:,}")}</text>')
    else:
        for x, lab in zip(xs, x_labels):
            out.append(f'<text x="{x:.1f}" y="{mt + ph + 18}" text-anchor="middle" class="tick">{esc(lab)}</text>')
    out.append(f'<text x="{ml + pw / 2}" y="{h - 6}" text-anchor="middle" class="axis-title">{esc(x_title)}</text>')
    out.append(f'<text x="14" y="{mt + ph / 2}" text-anchor="middle" class="axis-title" '
               f'transform="rotate(-90 14 {mt + ph / 2})">{esc(y_title)}</text>')
    ends = []
    for label, slot, ys in series:
        pts = [(x, ty(v), v, xl) for x, v, xl in zip(xs, ys, x_labels) if v is not None and (not log_y or v > 0)]
        if not pts:
            continue
        d = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py, _, _) in enumerate(pts))
        out.append(f'<path d="{d}" class="s{slot} line"/>')
        for px, py, v, xl in pts:
            out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" class="s{slot} dot">'
                       f'<title>{esc(label)} · {esc(xl)}: {esc(y_fmt(v))}</title></circle>')
        ends.append((pts[-1][1], label, slot, pts[-1][0]))
    lx = ml + pw + 14
    placed = place_labels([(y, label, slot) for y, label, slot, _ in ends], mt + 4, mt + ph)
    last_x = {label: x for _, label, _, x in ends}
    for ty_text, y_anchor, label, slot in placed:
        out.append(f'<line x1="{last_x[label] + 5:.1f}" y1="{y_anchor:.1f}" x2="{lx - 3}" y2="{ty_text:.1f}" class="s{slot} leader"/>')
        out.append(f'<text x="{lx}" y="{ty_text + 4:.1f}" class="direct">{esc(label)}</text>')
    out.append("</svg>")
    return "".join(out)


def legend(group):
    return '<div class="legend">' + "".join(
        f'<span><i class="sw s{i + 1}"></i>{esc(LABELS[v])}</span>' for i, v in enumerate(group)) + "</div>"


def move_marks(top_move):
    """'(0,0)→(+2,0)' or 'enters (+1,-1)' -> {(row, col): 'from'|'to'} for squares inside the 3×3 window,
    rows counted from the top (rank +1) as `board` draws them."""
    marks = {}
    if not top_move:
        return marks
    def cell(text):
        dr, df = (int(x) for x in text.strip("() ").split(","))
        return (1 - dr, df + 1) if abs(dr) <= 1 and abs(df) <= 1 else None
    if top_move.startswith("enters "):
        c = cell(top_move[len("enters "):])
        if c:
            marks[c] = "to"
    else:
        a, b = top_move.split("→")
        ca, cb = cell(a), cell(b)
        if ca:
            marks[ca] = "from"
        if cb:
            marks[cb] = "to"
    return marks


def board(pattern, marks=None):
    """'#PP/#RN/### rank=0' -> 3×3 grid, top row first. `marks` outlines move squares."""
    marks = marks or {}
    if "/" not in pattern.split(" ")[0]:
        # A one-row key (rays) or plain text (material).
        if " | " in pattern:
            return f'<div class="textkey">{esc(pattern)}</div><div class="coord"></div>'
    rows = pattern.split(" ")[0].split("/")
    suffix = " ".join(pattern.split(" ")[1:])
    cells = []
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            cls = {"#": "off", "-": "none", "o": "centre"}.get(ch, "dark" if (r + c) % 2 else "light")
            side = " mine" if ch.isupper() else (" theirs" if ch.islower() else "")
            mark = f" mark-{marks[(r, c)]}" if (r, c) in marks else ""
            cells.append(f'<div class="cell {cls}{side}{mark}">{GLYPH[ch]}</div>')
    width = max(len(row) for row in rows)
    return (f'<div class="board" style="grid-template-columns:repeat({width},28px)">{"".join(cells)}</div>'
            f'<div class="coord">{esc(suffix)}</div>')


def pattern_grid(rows, caption):
    out = ['<div class="patterns">']
    for r in rows:
        out.append(f'<figure>{board(r["pattern"], move_marks(r.get("top_move")))}<figcaption>{caption(r)}</figcaption></figure>')
    out.append("</div>")
    return "".join(out)


def main():
    args = sys.argv[1:]
    if not args or args[0].startswith("-"):
        sys.exit("usage: engram_frequency_report.py <output folder> [--out <file>]")
    folder = args[0]
    out_path = os.path.join(folder, "report.html")
    if "--out" in args:
        out_path = args[args.index("--out") + 1]
    m = json.load(open(os.path.join(folder, "manifest.json")))
    checkpoints = sorted(m["checkpoints"])
    global VARIANTS
    VARIANTS = [v["name"] for v in m["variants"]]

    data = {}
    for n in checkpoints:
        d = os.path.join(folder, str(n))
        data[n] = {
            "summary": {r["variant"]: r for r in read_csv(os.path.join(d, "summary.csv"))},
            "coverage": {v: read_csv(os.path.join(d, f"{v}-coverage.csv")) for v in VARIANTS},
            "mass": {v: read_csv(os.path.join(d, f"{v}-mass.csv")) for v in VARIANTS},
            "hist": {v: read_csv(os.path.join(d, f"{v}-count-histogram.csv")) for v in VARIANTS},
            "top": {v: read_csv(os.path.join(d, f"{v}-top1000.csv")) for v in VARIANTS},
            "growth": read_csv(os.path.join(d, "growth.csv")) if os.path.exists(os.path.join(d, "growth.csv")) else None,
            "nontrivial": {v: read_csv(os.path.join(d, f"{v}-top1000-nontrivial.csv")) for v in VARIANTS},
            "outcome": {v: read_csv(os.path.join(d, f"{v}-outcome.csv")) for v in VARIANTS},
            "relevance": {r["variant"]: r for r in read_csv(os.path.join(d, "relevance-summary.csv"))},
            "lift": {v: read_csv(os.path.join(d, f"{v}-lift.csv")) for v in VARIANTS
                     if os.path.exists(os.path.join(d, f"{v}-lift.csv"))},
        }

    p = []
    corpus = m["corpus"]
    games = sum(s["games"] for s in corpus["shards"])
    plies = sum(s["plies"] for s in corpus["shards"])
    p.append("<h1>Engram feature-set frequencies: 3×3 family</h1>")
    p.append('<p class="lede">Exact occurrence counts of each 3×3-family key over the positions corpus-replay '
             'training samples. Every position contributes 64 lookups per variant (one per square).</p>')

    # Provenance.
    prov = [
        ("Seed", m["seed"]),
        ("Corpus", f'{corpus["corpus_id"]} · {len(corpus["shards"])} sealed shards · {fmt_int(games)} games · {fmt_int(plies)} positions'),
        ("Parameters", f'{os.path.basename(m["parameters"]["file"])} · snapshot SHA-256 {m["parameters"]["snapshot_sha256"][:16]}…'),
        ("Model (encoding)", f'{os.path.basename(m["model"]["file"])} · {m["model"]["input_encoding"]} · SHA-256 {m["model"]["file_sha256"][:16]}…'),
        ("Build", f'{m["build"]["build_number"]} ({m["build"]["git_hash"]}{", dirty" if m["build"]["git_dirty"] else ""})'),
        ("Feed", f'batch {fmt_int(m["feed"]["batch_size"])} · {fmt_int(m["feed"]["batches_sampled"])} batches · '
                 f'{fmt_int(m["feed"]["games_fed"])} games / {fmt_int(m["feed"]["positions_fed"])} positions fed'),
        ("Checkpoints", " · ".join(fmt_int(n) for n in checkpoints) + " positions"),
    ]
    p.append('<h2>Provenance</h2><table class="kv">' + "".join(
        f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in prov) + "</table>")
    p.append('<p class="note">Command: <code>' + esc(" ".join(m["argv"][1:])) + "</code></p>")

    # Summary per checkpoint.
    p.append("<h2>Summary</h2>")
    for n in checkpoints:
        rows = data[n]["summary"]
        p.append(f"<h3>{fmt_int(n)} positions</h3><table><thead><tr><th>Variant</th><th>Distinct patterns</th>"
                 "<th>Singletons (share of patterns)</th><th>Singleton share of lookups</th>"
                 "<th>Lookups on patterns seen ≥ 100×</th><th>Patterns for 90% of lookups</th></tr></thead><tbody>")
        for v in VARIANTS:
            r = rows[v]
            p.append(f'<tr><td>{esc(LABELS[v])}</td><td class="num">{fmt_int(r["distinct"])}</td>'
                     f'<td class="num">{fmt_int(r["singleton_patterns"])} ({fmt_pct(r["singleton_pattern_share"], 1)})</td>'
                     f'<td class="num">{fmt_pct(r["singleton_occurrence_share"])}</td>'
                     f'<td class="num">{fmt_pct(r["coverage_min100"])}</td>'
                     f'<td class="num">{fmt_int(r["patterns_for_90pct"])}</td></tr>')
        p.append("</tbody></table>")

    # Coverage chart per checkpoint.
    p.append("<h2>Coverage</h2><p class=\"note\">Share of lookups that land on a pattern seen at least k times. "
             "Higher and flatter means more of what training sees is a pattern a table row could learn.</p>")
    for gname, group in groups():
        p.append(f"<h3>{esc(gname)}</h3>" + legend(group))
        for n in checkpoints:
            ks = [r["min_times_seen"] for r in data[n]["coverage"][group[0]]]
            series = [(LABELS[v], i + 1, [float(r["share_of_lookups"]) for r in data[n]["coverage"][v]])
                      for i, v in enumerate(group)]
            p.append(f"<h4>{fmt_int(n)} positions</h4>")
            p.append(svg_line_chart(series, ks, [f"≥ {k}" for k in ks], 1.0, f"Coverage at {n} positions",
                                    lambda t: f"{100 * t:.0f}%", "min times seen (k)", "share of lookups"))
    for n in checkpoints:
        ks = [r["min_times_seen"] for r in data[n]["coverage"][VARIANTS[0]]]
        p.append(f"<h3>{fmt_int(n)} positions</h3>")
        p.append('<table><thead><tr><th>Feature set</th>' + "".join(f"<th>k ≥ {esc(k)}</th>" for k in ks)
                 + "</tr></thead><tbody>" + "".join(
                     f'<tr><td>{esc(LABELS[v])}</td>' + "".join(
                         f'<td class="num">{fmt_pct(r["share_of_lookups"])}</td>' for r in data[n]["coverage"][v]) + "</tr>"
                     for v in VARIANTS) + "</tbody></table>")

    # Table sizing.
    p.append("<h2>Table sizing</h2><p class=\"note\">Most frequent patterns needed to cover a share of lookups, "
             "and the share the top N patterns cover.</p>")
    for n in checkpoints:
        mass0 = data[n]["mass"][VARIANTS[0]]
        need = [r for r in mass0 if r["kind"] == "patterns_for_share"]
        top = [r for r in mass0 if r["kind"] == "top_patterns_share"]
        head = "".join(f"<th>{fmt_pct(r['value'], 0)} needs</th>" for r in need) + "".join(
            f"<th>top {fmt_int(r['value'])}</th>" for r in top)
        p.append(f"<h3>{fmt_int(n)} positions</h3><table><thead><tr><th>Variant</th>{head}</tr></thead><tbody>")
        for v in VARIANTS:
            rows = data[n]["mass"][v]
            cells = "".join(f'<td class="num">{fmt_int(r["result"])}</td>' for r in rows if r["kind"] == "patterns_for_share")
            cells += "".join(f'<td class="num">{fmt_pct(r["result"])}</td>' for r in rows if r["kind"] == "top_patterns_share")
            p.append(f"<tr><td>{esc(LABELS[v])}</td>{cells}</tr>")
        p.append("</tbody></table>")

    # Count-of-counts (log-binned).
    p.append("<h2>How often patterns recur</h2><p class=\"note\">Number of distinct patterns by how many times each "
             "was seen, in power-of-two bins (1, 2–3, 4–7, …). Log scale.</p>")
    for gname, group in groups():
        p.append(f"<h3>{esc(gname)}</h3>" + legend(group))
        for n in checkpoints:
            max_seen = max(int(data[n]["hist"][v][-1]["times_seen"]) for v in group)
            nbins = max_seen.bit_length()
            xs = [1 << b for b in range(nbins)]
            labels = [f"{1 << b}" if b == 0 else f"{1 << b}–{(1 << (b + 1)) - 1}" for b in range(nbins)]
            series, vmax = [], 1
            for i, v in enumerate(group):
                bins = [0] * nbins
                for r in data[n]["hist"][v]:
                    bins[int(r["times_seen"]).bit_length() - 1] += int(r["patterns"])
                vmax = max(vmax, max(bins))
                series.append((LABELS[v], i + 1, [b if b > 0 else None for b in bins]))
            ticks = [10 ** e for e in range(0, len(str(max_seen)))]
            p.append(f"<h4>{fmt_int(n)} positions</h4>")
            p.append(svg_line_chart(series, xs, labels, vmax, f"Patterns by times seen at {n} positions",
                                    lambda t: f"{t:,.0f}", "times seen (bin start, log scale)", "patterns",
                                    log_y=True, y_min=1, log_x=True, x_ticks=ticks))

    # Growth.
    later = [n for n in checkpoints if data[n]["growth"]]
    if later:
        p.append("<h2>Growth between checkpoints</h2><p class=\"note\">Patterns seen at least k times at the later "
                 "checkpoint; how many the earlier one had never seen, and how many it had seen fewer than k times.</p>")
        for n in later:
            rows = data[n]["growth"]
            p.append(f"<h3>{fmt_int(int(rows[0]['positions_before']))} → {fmt_int(n)} positions</h3><table><thead><tr>"
                     "<th>Variant</th><th>Distinct before → now</th><th>k</th><th>Patterns ≥ k now</th>"
                     "<th>Unseen before</th><th>Below k before</th></tr></thead><tbody>")
            for v in VARIANTS:
                vr = [r for r in rows if r["variant"] == v]
                for j, r in enumerate(vr):
                    first = (f'<td rowspan="{len(vr)}">{esc(LABELS[v])}</td><td rowspan="{len(vr)}" class="num">'
                             f'{fmt_int(r["distinct_before"])} → {fmt_int(r["distinct_now"])}</td>') if j == 0 else ""
                    now = int(r["patterns_now"])
                    share = lambda x: f" ({100 * int(x) / now:.1f}%)" if now else ""
                    p.append(f'<tr>{first}<td class="num">{esc(r["min_times_seen"])}</td><td class="num">{fmt_int(now)}</td>'
                             f'<td class="num">{fmt_int(r["unseen_before"])}{share(r["unseen_before"])}</td>'
                             f'<td class="num">{fmt_int(r["below_threshold_before"])}{share(r["below_threshold_before"])}</td></tr>')
            p.append("</tbody></table>")

    last = checkpoints[-1]
    L = data[last]
    frame_note_base = ("Side-to-move frame: white pieces are the mover's, black the opponent's; hatched squares are off "
                       "the board.")

    # Impact and table sizing (last checkpoint, after the move and choice passes).
    imp_path = os.path.join(folder, str(last), "impact-summary.csv")
    if os.path.exists(imp_path):
        isum = {r["variant"]: r for r in read_csv(imp_path)}
        # Impact per lookup = choice + outcome per lookup (signed sums). The CSV's bits_per_lookup is the
        # positive-only total the row counts use, which noise inflates for sets with many negative patterns.
        impact = {v: float(isum[v]["choice_bits_per_lookup"]) + float(isum[v]["outcome_bits_per_lookup"]) for v in isum}
        order = sorted([v for v in VARIANTS if v in isum], key=lambda v: -impact[v])
        p.append(f"<h2>Impact and table sizing ({fmt_int(last)} positions)</h2><p class=\"note\">How much training "
                 "signal each pattern carries over all its occurrences, in bits. <b>Choice bits</b>: how much better the "
                 "pattern predicts the move played near it than a uniform pick among the legal moves touching its squares "
                 "(what strong players choose, beyond what the pattern makes legal). <b>Legality bits</b>: the rest of the "
                 "move information, explained by which moves the pattern allows. <b>Outcome bits</b>: what it says about the "
                 "game result. <b>Impact</b> = choice + outcome, each bias-corrected. <b>Per involved lookup</b> divides by "
                 "the lookups the played move touches, so sets that read more squares are not favoured just for that. "
                 "<b>Rows for x%</b>: the fewest highest-impact patterns holding x% of the set's total impact; the "
                 "table-size estimate (exact rows, before hashing), counting only patterns with positive impact. Patterns seen ≥ 100×.</p>")
        p.append('<table><thead><tr><th>Feature set</th><th>Impact (choice + outcome) / lookup</th><th>Choice / lookup</th>'
                 '<th>Outcome / lookup</th><th>Involvement</th><th>Move bits / involved</th><th>Choice / involved</th>'
                 '<th>Rows 50%</th><th>80%</th><th>90%</th><th>95%</th></tr></thead><tbody>')
        for v in order:
            r = isum[v]
            p.append(f'<tr><td>{esc(LABELS[v])}</td><td class="num">{impact[v]:.4f}</td>'
                     f'<td class="num">{float(r["choice_bits_per_lookup"]):.4f}</td>'
                     f'<td class="num">{float(r["outcome_bits_per_lookup"]):.4f}</td>'
                     f'<td class="num">{fmt_pct(r["involvement_rate"], 1)}</td>'
                     f'<td class="num">{float(r["move_bits_per_involved"]):.3f}</td>'
                     f'<td class="num">{float(r["choice_bits_per_involved"]):.3f}</td>'
                     + "".join(f'<td class="num">{fmt_int(r[f"rows_for_{x}pct"])}</td>' for x in (50, 80, 90, 95)) + "</tr>")
        p.append("</tbody></table>")
        ov_path = os.path.join(folder, str(last), "overlap.csv")
        if os.path.exists(ov_path):
            ov = read_csv(ov_path)
            p.append("<h3>What a set adds on top of the 3×3 patch</h3><p class=\"note\">Per involved lookup of the 3×3 "
                     "window at the same square: the set's move and choice bits minus the patch's. For +rank / +file / "
                     "+square the key contains the patch; for the pawn window and knight squares a joint (patch, set) key "
                     "is counted. Rays, pawn files, king zone and material are not keyed per square, so not measured here.</p>")
            p.append('<table><thead><tr><th>Added to the patch</th><th>How</th><th>Move bits / involved</th>'
                     '<th>Patch</th><th>Added move bits</th><th>Choice / involved</th><th>Patch</th>'
                     '<th>Added choice bits</th></tr></thead><tbody>')
            for r in ov:
                name = r["comparison"].replace("patch3x3+", "")
                p.append(f'<tr><td>{esc(LABELS.get(name, name))}</td><td>{esc(r["method"])}</td>'
                         f'<td class="num">{float(r["move_bits_per_involved"]):.3f}</td>'
                         f'<td class="num">{float(r["patch_move_bits_per_involved"]):.3f}</td>'
                         f'<td class="num">{float(r["added_move_bits_per_involved"]):+.3f}</td>'
                         f'<td class="num">{float(r["choice_bits_per_involved"]):.3f}</td>'
                         f'<td class="num">{float(r["patch_choice_bits_per_involved"]):.3f}</td>'
                         f'<td class="num">{float(r["added_choice_bits_per_involved"]):+.3f}</td></tr>')
            p.append("</tbody></table>")
        ho_path = os.path.join(folder, str(last), "held-out.csv")
        if os.path.exists(ho_path):
            ho = {r["stream"]: r for r in read_csv(ho_path)}
            p.append("<h3>Held-out choice bits</h3><p class=\"note\">Each pattern's move distribution fitted on the "
                     "even-indexed sampled positions and scored on the odd-indexed ones (pseudocount 0.5 per legal "
                     "move), so a pattern cannot score on lookups it was fitted to. Beside it, the in-sample figure "
                     "above.</p>")
            p.append('<table><thead><tr><th>Set</th><th>Scored involved lookups</th><th>Held-out choice / involved</th>'
                     '<th>In-sample choice / involved</th></tr></thead><tbody>')
            for v in order:
                if v not in ho:
                    continue
                r = ho[v]
                p.append(f'<tr><td>{esc(LABELS[v])}</td><td class="num">{fmt_int(r["scored_involved_lookups"])}</td>'
                         f'<td class="num">{float(r["held_out_choice_bits_per_involved"]):.3f}</td>'
                         f'<td class="num">{float(isum[v]["choice_bits_per_involved"]):.3f}</td></tr>')
            p.append("</tbody></table>")
        hov_path = os.path.join(folder, str(last), "held-out-overlap.csv")
        if os.path.exists(hov_path):
            p.append("<h3>What a set adds on top of the 3×3 patch, held out and matched</h3><p class=\"note\">Held-out "
                     "choice bits on exactly the lookups where the set's key is eligible and involved, with the patch "
                     "scored on the same lookups. The last column is the patch over all its own involved lookups; its "
                     "gap to the matched patch figure is how much easier the set's eligible lookups are.</p>")
            p.append('<table><thead><tr><th>Added to the patch</th><th>How</th><th>Matched lookups</th><th>Set</th>'
                     '<th>Patch, same lookups</th><th>Added</th><th>Patch, all its lookups</th></tr></thead><tbody>')
            for r in read_csv(hov_path):
                name = r["comparison"].replace("patch3x3+", "")
                p.append(f'<tr><td>{esc(LABELS.get(name, name))}</td><td>{esc(r["method"])}</td>'
                         f'<td class="num">{fmt_int(r["matched_lookups"])}</td>'
                         f'<td class="num">{float(r["set_bits_per_involved"]):.3f}</td>'
                         f'<td class="num">{float(r["patch_bits_per_involved_matched"]):.3f}</td>'
                         f'<td class="num">{float(r["added_bits_per_involved"]):+.3f}</td>'
                         f'<td class="num">{float(r["patch_bits_per_involved_all"]):.3f}</td></tr>')
            p.append("</tbody></table>")
        hs_path = os.path.join(folder, str(last), "held-out-separate.csv")
        if os.path.exists(hs_path):
            p.append("<h3>Separate tables vs the joint key (held out)</h3><p class=\"note\">On the joint key's matched "
                     "lookups (the move inside the patch's 3×3 window), the patch's and the other set's own held-out "
                     "move distributions over that window, each fitted separately, combined and renormalised over the "
                     "legal move codes: arithmetic mean, geometric mean, product (summed logits), and the best "
                     "p<sub>patch</sub><sup>a</sup>·p<sub>set</sub><sup>b</sup> over a, b ∈ {0, 0.25, …, 2}, picked on "
                     "these same lookups (2 parameters, negligible optimism). Held-out choice bits per involved lookup. "
                     "A combination near the joint key means two separate tables would do; near the patch alone means "
                     "the gain is in the interaction.</p>")
            p.append('<table><thead><tr><th>Other set</th><th>Matched lookups</th><th>Patch alone</th>'
                     '<th>Set alone, 3×3 window</th><th>Arithmetic</th><th>Geometric</th><th>Product</th>'
                     '<th>Best a, b</th><th>Best log-linear</th><th>Joint key</th></tr></thead><tbody>')
            for r in read_csv(hs_path):
                if int(r["matched_lookups"]) == 0:
                    p.append(f'<tr><td>{esc(LABELS.get(r["set"], r["set"]))}</td><td class="num">0</td>'
                             '<td colspan="8">no matched lookups</td></tr>')
                    continue
                p.append(f'<tr><td>{esc(LABELS.get(r["set"], r["set"]))}</td>'
                         f'<td class="num">{fmt_int(r["matched_lookups"])}</td>'
                         f'<td class="num">{float(r["patch_bits_per_involved"]):.3f}</td>'
                         f'<td class="num">{float(r["other_window_bits_per_involved"]):.3f}</td>'
                         f'<td class="num">{float(r["arithmetic_bits_per_involved"]):.3f}</td>'
                         f'<td class="num">{float(r["geometric_bits_per_involved"]):.3f}</td>'
                         f'<td class="num">{float(r["product_bits_per_involved"]):.3f}</td>'
                         f'<td class="num">{esc(r["best_loglinear_a"])}, {esc(r["best_loglinear_b"])}</td>'
                         f'<td class="num">{float(r["best_loglinear_bits_per_involved"]):.3f}</td>'
                         f'<td class="num">{float(r["joint_bits_per_involved"]):.3f}</td></tr>')
            p.append("</tbody></table>")
        cw_path = os.path.join(folder, str(last), "capacity-width.csv")
        if os.path.exists(cw_path):
            p.append("<h3>3×3 + square: table row width (held out)</h3><p class=\"note\">Each eligible pattern's move "
                     "distribution fitted as a low-rank model (pattern vector · move-code vector + code bias, the "
                     "move-code side shared by all patterns) on the fit half, then scored on the held-out half with the "
                     "exact table's formula (its counts replaced by the model's). The gap is what that width loses "
                     "against a full per-pattern table. Convergence: relative fit-loss change over the last 50 "
                     "iterations.</p>")
            p.append('<table><thead><tr><th>Width</th><th>Parameters</th><th>Fit loss (bits)</th><th>Convergence</th>'
                     '<th>Scored lookups</th><th>Held-out choice / involved</th><th>Exact</th><th>Gap</th></tr></thead><tbody>')
            conv_col = [k for k in read_csv(cw_path)[0].keys() if k.startswith("relative_loss_change")][0]
            for r in read_csv(cw_path):
                exact_row = r["width"] == "exact"
                p.append(f'<tr><td>{esc(r["width"])}</td>'
                         f'<td class="num">{"" if exact_row else fmt_int(r["parameters"])}</td>'
                         f'<td class="num">{"" if exact_row else format(float(r["fit_loss_bits_per_involved"]), ".4f")}</td>'
                         f'<td class="num">{"" if exact_row else format(float(r[conv_col]), ".1e")}</td>'
                         f'<td class="num">{fmt_int(r["scored_lookups"])}</td>'
                         f'<td class="num">{float(r["held_out_choice_bits_per_involved"]):.4f}</td>'
                         f'<td class="num">{float(r["exact_bits_per_involved"]):.4f}</td>'
                         f'<td class="num">{float(r["gap_to_exact"]):.4f}</td></tr>')
            p.append("</tbody></table>")
        ch_path = os.path.join(folder, str(last), "capacity-hash.csv")
        if os.path.exists(ch_path):
            p.append("<h3>3×3 + square: hashed rows (held out)</h3><p class=\"note\">Every pattern's fit counts added "
                     "into the rows its key hashes to (one 64-bit mix; head h reads bits h·b to (h+1)·b), each head's "
                     "row scored with the exact formula, heads combined geometrically (mean log-probability, as summed "
                     "embeddings would) or arithmetically. Gap = exact minus hashed on the same lookups; eligible = "
                     "patterns seen at least 100 times.</p>")
            p.append('<table><thead><tr><th>Rows per head</th><th>Heads</th><th>Combination</th><th>Population</th>'
                     '<th>Lookups</th><th>Hashed</th><th>Exact</th><th>Gap</th></tr></thead><tbody>')
            for r in read_csv(ch_path):
                p.append(f'<tr><td>2^{esc(r["row_bits"])}</td><td class="num">{esc(r["heads"])}</td>'
                         f'<td>{esc(r["combination"])}</td><td>{esc(r["population"])}</td>'
                         f'<td class="num">{fmt_int(r["lookups"])}</td>'
                         f'<td class="num">{float(r["hashed_bits_per_involved"]):.4f}</td>'
                         f'<td class="num">{float(r["exact_bits_per_involved"]):.4f}</td>'
                         f'<td class="num">{float(r["gap_to_exact"]):.4f}</td></tr>')
            p.append("</tbody></table>")
        cc_path = os.path.join(folder, str(last), "capacity-collisions.csv")
        if os.path.exists(cc_path):
            p.append("<h3>3×3 + square: row collisions (fit half)</h3><p class=\"note\">Weighted by fit-half involved "
                     "lookups. Clean row: the pattern holds at least 90 % of one of its rows' lookups. Crowded: under "
                     "50 % in every row. Occupied: share of a head's rows holding any pattern.</p>")
            p.append('<table><thead><tr><th>Rows per head</th><th>Heads</th><th>Population</th><th>Lookups</th>'
                     '<th>With a clean row</th><th>Crowded everywhere</th><th>Rows occupied</th></tr></thead><tbody>')
            for r in read_csv(cc_path):
                p.append(f'<tr><td>2^{esc(r["row_bits"])}</td><td class="num">{esc(r["heads"])}</td>'
                         f'<td>{esc(r["population"])}</td><td class="num">{fmt_int(r["fit_involved_lookups"])}</td>'
                         f'<td class="num">{fmt_pct(float(r["share_with_clean_row"]))}</td>'
                         f'<td class="num">{fmt_pct(float(r["share_crowded_everywhere"]))}</td>'
                         f'<td class="num">{fmt_pct(float(r["occupied_row_share"]))}</td></tr>')
            p.append("</tbody></table>")
        for v in order:
            rows = read_csv(os.path.join(folder, str(last), f"{v}-impact.csv"))[:LIFT_SHOWN_IMPACT]
            p.append(f"<h3>{esc(LABELS[v])}: most impactful</h3>")
            p.append(pattern_grid(rows, lambda r: f'{float(r["impact_bits"]):,.0f} b (choice {float(r["choice_bits"]):,.0f} · '
                                                  f'out {float(r["outcome_bits"]):,.0f} · legal {float(r["legality_bits"]):,.0f}) '
                                                  f'· n {fmt_int(r["count"])}'))

    # 1. Non-trivial frequency.
    p.append(f"<h2>Most frequent patterns with at least 2 pieces ({fmt_int(last)} positions)</h2>"
             f"<p class=\"note\">{frame_note_base} Pieces counted per set: every piece for the 3×3 sets, king zone, "
             "knight squares and rays; pawns for the pawn sets; all pieces but kings for material. The four 3×3 sets "
             "share one value (same window). Ranked by count; the raw lists are in each set's <code>-top1000.csv</code>. "
             f"First {TOP_SHOWN} of <code>-top1000-nontrivial.csv</code>.</p>")
    p.append('<table><thead><tr><th>Feature set</th><th>Lookups holding ≥ 2 pieces</th></tr></thead><tbody>'
             + "".join(f'<tr><td>{esc(LABELS[v])}</td><td class="num">{fmt_pct(L["relevance"][v]["nontrivial_lookup_share"])}</td></tr>'
                       for v in VARIANTS) + "</tbody></table>")
    for v in VARIANTS:
        p.append(f"<h3>{esc(LABELS[v])}</h3>")
        p.append(pattern_grid(L["nontrivial"][v][:TOP_SHOWN],
                              lambda r: f'#{esc(r["rank"])} · {fmt_int(r["count"])} ({fmt_pct(r["share_of_lookups"])})'))

    # 2. Outcome signal.
    base = float(L["relevance"][VARIANTS[0]]["baseline_score"])
    p.append("<h2>Outcome signal</h2><p class=\"note\">Mean score for the side to move (win 1, draw ½, loss 0) when the "
             f"pattern is present, against the mean over all sampled positions ({base:.3f}). Ranked by deviation ÷ (σ/√n): "
             "how far the pattern's mean sits from the baseline for its count. Lookups within a game are correlated, so "
             "this ranks rather than tests.</p>")
    p.append('<p class="note"><b>Winning / losing lookups</b>: share of all lookups that land on a pattern whose mean '
             'score is at least 0.05 above / below the baseline. <b>Average gain / loss</b>: on the patterns above / below '
             'the baseline, how much better / worse the side to move scores, weighted by how often each is seen. '
             '<b>Average shift</b>: the same over both, ignoring direction.</p>')
    p.append('<table><thead><tr><th>Variant</th><th>Patterns seen ≥ 100×</th><th>Their share of lookups</th>'
             '<th>Winning lookups (≥ +0.05)</th><th>Losing lookups (≤ −0.05)</th><th>Average gain</th>'
             '<th>Average loss</th><th>Average shift</th></tr></thead><tbody>')
    for n in checkpoints:
        for v in VARIANTS:
            r = data[n]["relevance"][v]
            p.append(f'<tr><td>{esc(LABELS[v])} · {fmt_int(n)}</td><td class="num">{fmt_int(r["eligible_patterns"])}</td>'
                     f'<td class="num">{fmt_pct(r["eligible_lookup_share"])}</td>'
                     f'<td class="num">{fmt_pct(r["winning_lookup_share"])}</td>'
                     f'<td class="num">{fmt_pct(r["losing_lookup_share"])}</td>'
                     f'<td class="num">{float(r["mean_positive_deviation"]):+.4f}</td>'
                     f'<td class="num">{float(r["mean_negative_deviation"]):+.4f}</td>'
                     f'<td class="num">{float(r["weighted_mean_abs_score_deviation"]):.4f}</td></tr>')
    p.append("</tbody></table>")
    cap = lambda r: f'{float(r["mean_score"]):.3f} ({float(r["deviation"]):+.3f}) · n {fmt_int(r["count"])}'
    for v in VARIANTS:
        rows = L["outcome"][v]
        good = [r for r in rows if float(r["deviation"]) > 0][:12]
        bad = [r for r in rows if float(r["deviation"]) < 0][:12]
        p.append(f"<h3>{esc(LABELS[v])}: best for the side to move</h3>" + pattern_grid(good, cap))
        p.append(f"<h3>{esc(LABELS[v])}: worst for the side to move</h3>" + pattern_grid(bad, cap))

    # 3. Move signal (last checkpoint, second pass).
    ms_path = os.path.join(folder, str(last), "move-summary.csv")
    if os.path.exists(ms_path):
        ms = {r["variant"]: r for r in read_csv(ms_path)}
        p.append("<h2>Move signal</h2><p class=\"note\">The played move relative to each window, for patterns seen ≥ 100 "
                 "times. <b>Involved</b>: the move starts or ends in the window. Information = H(move) − H(move | pattern), "
                 "in bits: how much knowing the pattern narrows the involved move. On the boards, an outlined square is "
                 "where the most common move starts (solid) or ends (dashed); a move that leaves the window shows only its start.</p>")
        p.append('<table><thead><tr><th>Variant</th><th>Involvement</th><th>H(move) bits</th><th>H(move | pattern) bits</th>'
                 '<th>Information bits</th></tr></thead><tbody>' + "".join(
                     f'<tr><td>{esc(LABELS[v])}</td><td class="num">{fmt_pct(ms[v]["involvement_rate"])}</td>'
                     f'<td class="num">{float(ms[v]["move_entropy_bits"]):.3f}</td>'
                     f'<td class="num">{float(ms[v]["conditional_entropy_bits"]):.3f}</td>'
                     f'<td class="num">{float(ms[v]["information_bits"]):.3f}</td></tr>' for v in VARIANTS if v in ms)
                 + "</tbody></table>")
        for v in [v for v in VARIANTS if v in ms]:
            rows = read_csv(os.path.join(folder, str(last), f"{v}-move-predictable.csv"))[:TOP_SHOWN]
            p.append(f"<h3>{esc(LABELS[v])}: most predictable move</h3>")
            p.append(pattern_grid(rows, lambda r: f'{esc(r["top_move"])} {fmt_pct(r["top_move_share"], 0)} · '
                                                  f'inv {fmt_int(r["involved"])}'))

    # 4. Co-occurrence lift.
    LIFT_SHOWN = 48
    p.append("<h2>Co-occurrence lift</h2><p class=\"note\">Lift: how many times more often the nine squares hold these "
             "pieces together than if each square held its piece independently, at the frequency that piece has on that "
             "square (summed over every square the variant's window can sit on). Lift alone favours rare, dense windows, "
             "so patterns are ranked by n × log₂(lift), each pattern's contribution to how strongly the squares depend on "
             "one another: common and coherent first. Windows seen ≥ 100× holding ≥ 2 pieces; 3×3 sets only. First "
             f"{LIFT_SHOWN} of each variant's <code>-lift.csv</code>; the pure-lift ranking is in <code>-lift-ratio.csv</code>.</p>")
    for v in [v for v in VARIANTS if v in L["lift"]]:
        p.append(f"<h3>{esc(LABELS[v])}</h3>")
        p.append(pattern_grid(L["lift"][v][:LIFT_SHOWN], lambda r: f'lift {float(r["lift"]):,.1f}× · n {fmt_int(r["count"])}'))

    style_vars_light = "".join(f"--series-{i + 1}:{c[0]};" for i, c in enumerate(SERIES))
    style_vars_dark = "".join(f"--series-{i + 1}:{c[1]};" for i, c in enumerate(SERIES))
    series_rules = "".join(
        f".s{i + 1}.line,.s{i + 1}.leader{{stroke:var(--series-{i + 1})}}.s{i + 1}.dot{{fill:var(--series-{i + 1})}}"
        f".sw.s{i + 1}{{background:var(--series-{i + 1})}}" for i in range(len(SERIES)))
    css = f"""
:root{{color-scheme:light;--surface:#ffffff;--text:#191919;--text2:#666666;--grid:#e6e6e6;--rule:#d0d0d0;
--sq-light:#f0e6d2;--sq-dark:#c8b48c;--sq-off:#bdbdbd;{style_vars_light}}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{color-scheme:dark;--surface:#191919;--text:#efefef;
--text2:#9c9c9c;--grid:#333333;--rule:#444444;--sq-light:#5a5245;--sq-dark:#433b30;--sq-off:#2a2a2a;{style_vars_dark}}}}}
:root[data-theme="dark"]{{color-scheme:dark;--surface:#191919;--text:#efefef;--text2:#9c9c9c;--grid:#333333;
--rule:#444444;--sq-light:#5a5245;--sq-dark:#433b30;--sq-off:#2a2a2a;{style_vars_dark}}}
body{{background:var(--surface);color:var(--text);font-family:"Apple Garamond",Garamond,Georgia,serif;
max-width:1000px;margin:0 auto;padding:24px 16px;line-height:1.45}}
h1{{font-size:1.7rem;margin:0 0 .3rem}}h2{{margin-top:2.2rem;border-bottom:1px solid var(--rule);padding-bottom:.2rem}}
h3{{font-size:1.05rem;color:var(--text2);margin:1.2rem 0 .4rem}}
.lede,.note{{color:var(--text2)}}code{{font-size:.85em;word-break:break-all}}
table{{border-collapse:collapse;width:100%;margin:.4rem 0 1rem;font-size:.92rem;display:block;overflow-x:auto}}
th,td{{padding:4px 10px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}}
th{{font-weight:600;color:var(--text2)}}
.num{{text-align:right;font-family:ui-monospace,Menlo,monospace;font-variant-numeric:tabular-nums;white-space:nowrap}}
table.kv th{{width:11rem}}
.chart{{width:100%;max-width:640px;height:auto;display:block}}
.chart .grid{{stroke:var(--grid);stroke-width:1}}.chart .tick{{fill:var(--text2);font-size:11px;font-family:ui-monospace,Menlo,monospace}}
.chart .axis-title{{fill:var(--text2);font-size:12px}}.chart .direct{{fill:var(--text);font-size:12px}}
.chart .line{{fill:none;stroke-width:2}}.chart .leader{{fill:none;stroke-width:1;opacity:.6}}.chart .dot{{stroke:var(--surface);stroke-width:2}}
{series_rules}
.legend{{display:flex;flex-wrap:wrap;gap:14px;font-size:.9rem;margin:.3rem 0}}
.sw{{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}}
.patterns{{display:flex;flex-wrap:wrap;gap:12px}}figure{{margin:0;text-align:center;width:max-content}}
.board{{display:inline-grid;grid-auto-rows:28px;border:1px solid var(--rule)}}
.cell{{display:flex;align-items:center;justify-content:center;font-size:21px;line-height:1;color:#111}}
.cell.mine{{color:#ffffff;text-shadow:0 0 1px #000,0 0 1px #000,0 0 2px #000}}.cell.theirs{{color:#101010;text-shadow:0 0 1px #fff8}}.cell.light{{background:var(--sq-light)}}.cell.dark{{background:var(--sq-dark)}}
.cell.off{{background:repeating-linear-gradient(45deg,var(--sq-off) 0 3px,transparent 3px 6px)}}
.cell.mark-from{{box-shadow:inset 0 0 0 3px var(--series-2)}}.cell.mark-to{{outline:3px dashed var(--series-2);outline-offset:-3px}}
.cell.none{{background:transparent}}.cell.centre{{background:var(--sq-off);border-radius:50%}}
.textkey{{font-family:ui-monospace,Menlo,monospace;font-size:.8rem;padding:6px 8px;border:1px solid var(--rule);white-space:nowrap}}
h4{{font-size:.95rem;color:var(--text2);margin:.8rem 0 .3rem}}
.coord{{font-size:.75rem;color:var(--text2);font-family:ui-monospace,Menlo,monospace;min-height:1em}}
figcaption{{font-size:.75rem;color:var(--text2);font-family:ui-monospace,Menlo,monospace}}
"""
    doc = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
           '<meta name="viewport" content="width=device-width,initial-scale=1">'
           f"<title>Engram Feature Frequencies</title><style>{css}</style></head><body>"
           + "\n".join(p) + "\n</body></html>\n")
    if os.path.exists(out_path):
        sys.exit(f"refusing to overwrite {out_path}")
    with open(out_path, "x", encoding="utf-8") as f:
        f.write(doc)
    print(out_path)


if __name__ == "__main__":
    main()
