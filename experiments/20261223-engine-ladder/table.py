#!/usr/bin/env python3
"""Writes the README's ratings table from ratings.csv (Ordo refits every rating when a player is added)."""
import csv
import pathlib

here = pathlib.Path(__file__).resolve().parent
ARMS = ["uniform", "lambda08", "lambda09", "lambda095", "rmxrv"]
HEAD = {"rmxrv": "R-mxrv"}
rows = list(csv.DictReader((here / "ratings.csv").open()))
cell, engines = {}, []
for r in rows:
    name = r["PLAYER"]
    if "@" in name:
        arm, step = name.split("@")
        cell[(arm, int(step))] = f"{float(r['RATING']):+.1f} ± {r['ERROR']}"
    else:
        engines.append(f"{name} {float(r['RATING']):+.1f}")
steps = sorted({s for _, s in cell})
lines = ["| step | " + " | ".join(HEAD.get(a, a) for a in ARMS) + " |", "|---:|" + "---:|" * len(ARMS)]
for s in steps:
    lines.append(f"| {s:,} | " + " | ".join(cell.get((a, s), "") for a in ARMS) + " |")
lines += ["", "Engines: " + "; ".join(engines) + "."]
readme = here / "README.md"
text = readme.read_text()
start, end = "<!-- table -->", "<!-- /table -->"
i, j = text.index(start) + len(start), text.index(end)
readme.write_text(text[:i] + "\n" + "\n".join(lines) + "\n" + text[j:])
