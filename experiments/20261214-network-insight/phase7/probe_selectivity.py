"""Selectivity of every phase 7 concept probe at every site: the probe's test score minus its control task's (labels
shuffled within fold, square and piece state for square labels; within fold for position labels), for R-mxrv 782,000
and for its untrained step-0 twin. Square labels: AUROC and average precision (AP; for labels this rare AP shows what
AUROC's many easy negatives hide). Position labels: R² (in_check also AUROC). Reads the app's probes.json files only.

Usage: python3 probe_selectivity.py <trained probes.json> <twin probes.json> <out.md>
"""
import json, sys

trained_path, twin_path, out_path = sys.argv[1:4]
T = json.load(open(trained_path))["sites"]
Z = json.load(open(twin_path))["sites"]
if [s["site"] for s in T] != [s["site"] for s in Z]:
    raise SystemExit("the two files probe different sites")


def table(kind, labels, metric):
    rows = [f"| site | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)]
    for t, z in zip(T, Z):
        cells = []
        if kind not in t:  # a site with no board squares (value.fc1) has no square labels
            rows.append(f"| {t['site']} | " + " | ".join("" for _ in labels) + " |")
            continue
        for name in labels:
            a = next(x for x in t[kind] if x["label"] == name)
            b = next(x for x in z[kind] if x["label"] == name)
            cells.append(f"{metric(a):+.3f} / {metric(b):+.3f}")
        rows.append(f"| {t['site']} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


auroc = lambda x: x["test"]["auroc"] - x["control"]["auroc"]
ap = lambda x: x["test"]["average_precision"] - x["control"]["average_precision"]
r2 = lambda x: x["test"]["r2"] - x["control"]["r2"]
square = [x["label"] for x in T[0]["square_labels"] if not x["control_is_label"]]
states = [x["label"] for x in T[0]["square_labels"] if x["control_is_label"]]
position = [x["label"] for x in T[0]["position_labels"]]
out = ["# Concept-probe selectivity, every label and site (R-mxrv 782,000 / untrained step-0 twin)", "",
       "Each cell: trained / twin. Selectivity = test score − control-task score on the test fold (3,876 positions).",
       f"The {len(states)} piece-state labels ({', '.join(states)}) are omitted: the control keeps the piece state, so their selectivity is 0 by construction.",
       "Source: `probe_selectivity.py` over the app's probes.json (concept-probes/DCM-3076-b470d873-782000 and -twin-step0).", ""]
for title, metric in (("Square labels: AUROC selectivity", auroc), ("Square labels: average-precision selectivity", ap)):
    out.append(f"## {title}\n")
    for i in range(0, len(square), 5):
        out += [table("square_labels", square[i:i + 5], metric), ""]
out.append("## Position labels: R² selectivity (in_check: AUROC selectivity in its own table)\n")
out += [table("position_labels", position, r2), "", table("position_labels", ["in_check"], auroc), ""]
open(out_path, "w").write("\n".join(out))
