#!/usr/bin/env python3
"""Writes competitors.json: the 15 runs with the best recorded wide-puzzle scores and one checkpoint for each.

A run's score is its best mean wide pElo over 10 checkpoints in a row (runs with fewer than 10 are left out). Its
checkpoint is the saved file from that stretch whose own pElo is closest to the stretch's mean, not the luckiest one.
Files come from the CSV; for v5 from its segments; for the two Ejp0 self-play runs from KeptSelfPlayModels (champions,
scored by the nearest recorded row). If no file of the best stretch is left, the best stretch with one is used.
"""
import csv, json, pathlib, re, statistics

here = pathlib.Path(__file__).resolve().parent
data = here.parents[1] / "documentation/dashboards/data"
support = pathlib.Path.home() / "Library/Application Support/DrewsChessMachine"
WINDOW = 10
V5_SEGMENTS = [(368826, 705436, "20260713-v5cont-resume-replay-step{}.safetensors")]  # the segment holding v5's best stretch


def files_of(run, rows):
    found = {}
    for i, r in enumerate(rows):
        path = support / "Models" / r["frozen_file"] if r.get("frozen_file") else None
        if path and path.is_file():
            found[i] = path
    if run == "v5":
        for i, r in enumerate(rows):
            for base, end, name in V5_SEGMENTS:
                path = support / "Models" / name.format(int(r["cum_step"]) - base)
                if base < int(r["cum_step"]) <= end and path.is_file():
                    found[i] = path
    if run in ("Ejp0", "Ejp0r1"):
        for path in (support / "KeptSelfPlayModels" / run).glob("*.safetensors"):
            step = int(re.search(r"-step(\d+)-", path.name)[1])
            found[min(range(len(rows)), key=lambda i: abs(int(rows[i]["cum_step"]) - step))] = path
    return found


ranking = []
for path in sorted(data.glob("*.csv")):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r.get("pElo") and r.get("cum_step")]
    if len(rows) < WINDOW:
        continue
    rows.sort(key=lambda r: int(r["cum_step"]))
    pelo = [float(r["pElo"]) for r in rows]
    ranking.append((max(statistics.mean(pelo[i:i + WINDOW]) for i in range(len(rows) - WINDOW + 1)), path.stem, rows, pelo))
ranking.sort(key=lambda r: -r[0])
chosen = []
for best, run, rows, pelo in ranking[:15]:
    files = files_of(run, rows)
    stretches = sorted(((statistics.mean(pelo[i:i + WINDOW]), i) for i in range(len(rows) - WINDOW + 1)), reverse=True)
    mean, start = next((m, i) for m, i in stretches if any(j in files for j in range(i, i + WINDOW)))
    pick = min((j for j in range(start, start + WINDOW) if j in files), key=lambda j: abs(pelo[j] - mean))
    chosen.append({"run": run, "best_mean_pelo": best, "stretch": [int(rows[start]["cum_step"]), int(rows[start + WINDOW - 1]["cum_step"])],
                   "stretch_mean_pelo": mean, "step": int(rows[pick]["cum_step"]), "pelo": pelo[pick], "nll": float(rows[pick]["nll"]), "path": str(files[pick])})
(here / "competitors.json").write_text(json.dumps(chosen, indent=1) + "\n")
for i, c in enumerate(chosen, 1):
    print(f"{i:2} {c['run']:<19} best {c['best_mean_pelo']:.1f}  used {c['stretch_mean_pelo']:.1f} {c['stretch']}  step {c['step']} pElo {c['pelo']:.1f} nll {c['nll']:.3f}  {pathlib.Path(c['path']).name}")
print("next:", [(r[1], round(r[0])) for r in ranking[15:19]])
