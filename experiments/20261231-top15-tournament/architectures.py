#!/usr/bin/env python3
"""Reads the network shape of every model in the report from its own file (the app's --describe-model) into
architectures.json: depth, width, kernels, options, and how many parameters each part holds."""
import collections, json, math, os, subprocess
from component_matches import PAIRS, SHAPES, NEAR, binary, checkpoint, here
files = {c["run"]: c["path"] for c in json.loads((here / "competitors.json").read_text())}
for a, b, step in PAIRS:
    for run in (a, b):
        files.setdefault(run, str(checkpoint(run, step)[1]))
for step, runs in SHAPES.items():
    for run in runs:
        files.setdefault(run, str(checkpoint(run, step, NEAR[step])[1]))
out = subprocess.run([binary, "--describe-model", *files.values()], capture_output=True, text=True, env={**os.environ, "LLVM_PROFILE_FILE": "/dev/null"}).stdout
described = [json.loads(l) for l in out.splitlines() if l.startswith("{")]
assert [d["path"] for d in described] == list(files.values()), "a file was not described"
result = {}
for run, d in zip(files, (d["description"] for d in described)):
    a, parts = d["architecture"], collections.Counter()
    for t in d["weight_plan"]:
        head = t["name"].split(".")[0]
        parts["memory" if head.startswith("engram") else {"stem": "stem", "policy": "policy head", "value": "value head"}.get(head, "blocks")] += math.prod(t["shape"])
    assert sum(parts.values()) == d["parameter_count"], run
    groups = a["block_groups"]
    one = lambda k: groups[0][k] if len({g[k] for g in groups}) == 1 else "mixed"
    result[run] = dict(blocks=sum(g["count"] for g in groups), width=one("channels"), kernels=sorted({g[k] for g in groups for k in ("conv1_kernel_size", "conv2_kernel_size")}), stem=a["stem_conv_kernel_size"],
                       se=one("se_style"), rezero=one("use_rezero"), activation=one("activation_function"), planes=a["input_encoding"], precision=a["compute_data_type"], policy_channels=a["policy_pre_conv_channels"],
                       memory_branches=len((a["engram"] or {}).get("branches", [])), parameters=d["parameter_count"], parts=dict(parts))
(here / "architectures.json").write_text(json.dumps(result, indent=1) + "\n")
for run, r in result.items(): print(run, {k: v for k, v in r.items()})
