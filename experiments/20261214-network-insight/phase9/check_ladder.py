#!/usr/bin/env python3
"""Whether the gradient network's pilot ladder is clean through one rung (V-pilot), for one build and model file.

Every rung up to and including <chunk> must be: in gpu-runs.txt with exit 0, no fault, slow buffer, watcher stop or
problem, and a positive peak footprint; and its pilot report this build's and this model file's (SHA-256), on the whole
large set, at that chunk, with one timed record (GPU time included) for each of its three submissions per chunk, within
the fp32 bound and the plane-17 check. Used after every rung (run_data.sh grad-ladder) and before the saliency run.
usage: check_ladder.py <gpu-runs.txt> <pilot folder> <build tag DCM-N-git8> <chunk> <model file>   (exit 0 clean)
"""
import hashlib, json, math, os, re, sys

LADDER = [512, 1024, 2048, 4096, 8192]


def main(runs, folder, tag, chunk, model):
    chunk = int(chunk)
    if chunk not in LADDER:
        return f"{chunk} is not a rung"
    build = int(re.match(r"DCM-(\d+)-", tag)[1])
    sha = hashlib.sha256(open(model, "rb").read()).hexdigest()
    ends = {}
    for line in open(runs):
        m = re.search(r" end (grad-pilot-\d+-\S+) ", line)
        if m:
            ends[m[1]] = line
    for c in LADDER[: LADDER.index(chunk) + 1]:
        line = ends.get(f"grad-pilot-{c}-{tag}")
        if line is None:
            return f"rung {c}: no end line"
        if not all(k in line for k in (" exit=0 ", " fault=none ", " slow=none ", " watcher_stop=none ", " problem=none")):
            return f"rung {c}: not clean: {line.strip()}"
        foot = re.search(r"peak_footprint_bytes=(\d+) ", line)
        if not foot or int(foot[1]) <= 0:
            return f"rung {c}: no footprint"
        path = os.path.join(folder, f"pilot-{c}.json")
        if not os.path.exists(path):
            return f"rung {c}: no report"
        r = json.load(open(path))
        if (r["build"], r["model_file_sha256"], r["chunk_positions"], r["set"]) != (build, sha, c, "lichess-large"):
            return f"rung {c}: report is another build, model, chunk or set"
        if r["positions"] + r["puzzles_without_rival"] != r["puzzles"] or r["puzzles"] < c:
            return f"rung {c}: not the whole set or never a full submission"
        subs = r["submissions"]
        if len(subs) != 3 * math.ceil(r["positions"] / c) or any(s["gpu_ms"] is None for s in subs):
            return f"rung {c}: submissions missing or untimed"
        if not r["fp32_within_bound"]:
            return f"rung {c}: fp32 bound exceeded"
        if r["finite_difference_agreement"] < r["finite_difference_tolerance"]["required_agreement"]:
            return f"rung {c}: plane check failed"
    return None


if __name__ == "__main__":
    problem = main(*sys.argv[1:6])
    if problem:
        sys.exit(problem)
