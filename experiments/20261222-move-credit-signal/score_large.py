#!/usr/bin/env python3
"""Scores a move-credit run's 1,000-step checkpoints on the large Lichess puzzle set, as R-mxrv's were.

    score_large.py <run>            score every checkpoint not yet in large_probe-<run>.jsonl, then stop
    score_large.py <run> --follow   the same, repeated until the run's trainer has ended and nothing is left

One line per checkpoint (the app's own summary, one JSON object) is appended to large_probe-<run>.jsonl, in the format of
../20261201-mxrv-5x3x3-elite/large_probe.jsonl. A probe that fails stops the script: a gap must be noticed, not skipped.
"""
import json, pathlib, re, subprocess, sys, tempfile, time

here = pathlib.Path(__file__).resolve().parent
support = pathlib.Path.home() / "Library/Application Support/DrewsChessMachine"
binary = support / "FrozenBuilds" / ((here / "frozen-build.txt").read_text().strip() + ".app") / "Contents/MacOS/DrewsChessMachine"
puzzles = support / "OpsScripts/lichess_probes_large.json"
POLL_SECONDS = 60


def training(run):
    return subprocess.run(["pgrep", "-f", f"DrewsChessMachine --replay-corpus.*20261222-mxrv-{run}-latest"],
                          capture_output=True).returncode == 0


def unscored(run, out):
    done = {json.loads(line)["model"] for line in out.read_text().splitlines()} if out.exists() else set()
    step = re.compile(rf"20261222-mxrv-{re.escape(run)}-latest-step(\d+)\.safetensors")
    found = [(int(m[1]), p) for p in (support / "Models").iterdir() if (m := step.fullmatch(p.name))]
    return [p for s, p in sorted(found) if s % 1000 == 0 and str(p) not in done]


def score(path, out):
    with tempfile.TemporaryDirectory() as folder:
        summary = pathlib.Path(folder) / "summary.jsonl"
        subprocess.run([binary, "--probe-model", path, "--probe-set-file", puzzles, "--probe-out", summary],
                       check=True, stdout=subprocess.DEVNULL, env={"HOME": str(pathlib.Path.home()), "LLVM_PROFILE_FILE": "/dev/null"})
        line = summary.read_text().strip()
    result = json.loads(line)
    if result["model"] != str(path):
        raise SystemExit(f"{path.name}: the summary names {result['model']}")
    with open(out, "a") as f:
        f.write(line + "\n")
    print(f"{path.name}: large-set pElo {result['pElo']:.1f}, NLL {result['nll']:.4f}", flush=True)


run = sys.argv[1]
follow = sys.argv[2:] == ["--follow"]
if sys.argv[2:] and not follow:
    raise SystemExit(__doc__)
out = here / f"large_probe-{run}.jsonl"
while True:
    alive = training(run)  # read before listing, so the last checkpoint of a run that ends meanwhile is still scored
    for path in unscored(run, out):
        score(path, out)
    if not (follow and alive):
        break
    time.sleep(POLL_SECONDS)
