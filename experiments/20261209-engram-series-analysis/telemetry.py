#!/usr/bin/env python3
"""Extracts per-run training telemetry from the session logs into telemetry.json:
  replay[step]  the [REPLAY] step line's fields at every multiple of 1000 trainer steps (loss, pLoss, vLoss, pEnt, pD,
                gNorm, lr, ...), keyed by trainer step;
  engram[step]  the [ENGRAM] step line (gate mean/std/closed/open, contribution ratio, W_V / W_K norms, table gradient
                share, per-head window row use and row-norm p50/p99/max);
  batch_hash[step]  the [BATCH-HASH] line's batch hash, to check that two runs trained on the same batches.
Logs are read in segment order; a later segment's line for a step replaces an earlier one's (a resume re-logs nothing
it already trained, so this only matters for a segment's first line). Usage: telemetry.py
"""
import json, os, re

LOGDIR = os.path.expanduser("~/Library/Logs/DrewsChessMachine")
X = os.path.dirname(os.path.abspath(__file__))
LOGS = {
    "rmxrv": ["dcm_log_20261130-221309.txt", "dcm_log_20261130-222312.txt", "dcm_log_20261201-184016.txt",
              "dcm_log_20261204-081726.txt", "dcm_log_20261205-002505.txt", "dcm_log_20261206-110019.txt", "dcm_log_20261209-223228.txt"],
    "poc-b": ["dcm_log_20261204-173723.txt"], "poc-c": ["dcm_log_20261204-204131.txt"],
    "poc-d": ["dcm_log_20261205-024051.txt"], "poc-e": ["dcm_log_20261205-102134.txt"],
    "poc-f": ["dcm_log_20261205-204352.txt"], "poc-g": ["dcm_log_20261205-213517.txt", "dcm_log_20261206-122722.txt"],
    "poc-h": ["dcm_log_20261206-140405.txt"],
    "rays": ["dcm_log_20261207-195112-2.txt", "dcm_log_20261207-200106.txt"],
    "rays-tall": ["dcm_log_20261208-001650.txt"],
    "early-rays-tall": ["dcm_log_20261209-010813.txt", "dcm_log_20261210-094009.txt"],
    "rays-file": ["dcm_log_20261209-093517.txt", "dcm_log_20261210-093920.txt"],
    "file-every-block": ["dcm_log_20261211-210236-2.txt"],
}
NUM = r"(-?[\d.]+(?:e[-+]?\d+)?)"


def parse_engram(line):
    d = {}
    for k in ("lookups", "contrib", "value_norm", "key_norm"):
        m = re.search(rf"\b{k}={NUM}", line)
        if m:
            d[k] = float(m.group(1))
    m = re.search(rf"gate=mean:{NUM},std:{NUM},lt0\.05:{NUM},gt0\.95:{NUM}", line)
    if m:
        d.update(gate_mean=float(m.group(1)), gate_std=float(m.group(2)), gate_closed=float(m.group(3)),
                 gate_open=float(m.group(4)))
    m = re.search(rf"grad_share=share:{NUM}", line)
    if m:
        d["grad_share"] = float(m.group(1))
    heads = []
    for h in re.finditer(rf"head(\d+)=used:{NUM}/{NUM},distinct:(\d+).*?norm:p50:{NUM}/p99:{NUM}/max:{NUM}", line):
        heads.append(dict(used_window=float(h.group(2)), used_since_start=float(h.group(3)), distinct=int(h.group(4)),
                          norm_p50=float(h.group(5)), norm_p99=float(h.group(6)), norm_max=float(h.group(7))))
    d["heads"] = heads
    return d


def main():
    out = {}
    for run, logs in LOGS.items():
        replay, engram, hashes, branches = {}, {}, {}, {}
        for log in logs:
            for line in open(os.path.join(LOGDIR, log), errors="replace"):
                m = re.search(r"trainerStep=(\d+)", line)
                if not m:
                    continue
                s = int(m.group(1))
                if "[REPLAY] step=" in line and s % 1000 == 0:
                    body = line.split("[REPLAY] ", 1)[1]
                    replay[s] = {k: float(v) for k, v in re.findall(rf"(\w+)={NUM}(?=\s|$)", body)
                                 if k not in ("step", "trainerStep")}
                elif "[ENGRAM] step" in line and s % 1000 == 0:
                    # engram[step] is branch engram0 (every single-branch run's only branch); other branches of a
                    # multi-branch run go to branches[step][name].
                    b = re.search(r"branch=(\w+)", line)
                    name = b.group(1) if b else "engram0"
                    if name == "engram0":
                        engram[s] = parse_engram(line)
                    branches.setdefault(s, {})[name] = parse_engram(line)
                elif "[BATCH-HASH]" in line:
                    h = re.search(r"batchHash=([0-9a-f]+)", line)
                    if h:
                        hashes[s] = h.group(1)
        out[run] = {"logs": logs, "replay": replay, "engram": engram, "batch_hash": hashes,
                    "branches": branches if any(len(v) > 1 for v in branches.values()) else {}}
        print(run, len(replay), "replay", len(engram), "engram", len(hashes), "hashes",
              max(replay) if replay else None)
    with open(os.path.join(X, "telemetry.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
