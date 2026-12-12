#!/usr/bin/env python3
"""Writes an ablated copy of an Engram model file, everything else byte-identical, with the header's content hash
(SHA-256 of the tensor-data region, which the loader verifies; SafetensorsFile.swift) rewritten to match.

Two ablations, both on branch <branch> (tables mode: a comma-separated list of branches, each zeroed by the same spec):
  value-columns <spec>   set columns of W_V (<branch>.value.weight, [C, sum(width), 1, 1]) to zero. "all" is the
                         analyzer's "memory off": v = 0, the network is exactly the plain network.
  tables <spec>          set whole tables <branch>.table<h>.weight to zero (spec = head indices, e.g. 0,1,2). That
                         feature set's slice of e becomes 0 in both v = W_V·e and k = W_K·e, so the direction is
                         absent from the value and from the gate alike.
spec: "all", or comma-separated items; value-columns items are start:end ranges, tables items head indices.

Usage: ablate.py <model> <out> <branch> value-columns|tables <spec>
"""
import array, hashlib, json, shutil, struct, sys, os

src, out, branch, mode, spec = sys.argv[1:6]
if os.path.exists(out):
    sys.exit(f"refusing to overwrite {out}")
assert sys.byteorder == "little"
with open(src, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))

def zero_region(f, name, column_ranges=None):
    t = header[name]
    assert t["dtype"] == "F32", t
    start, end = t["data_offsets"]
    base = 8 + n + start
    f.seek(base)
    w = array.array("f", f.read(end - start))
    if column_ranges is None:
        w = array.array("f", bytes(end - start))
    else:
        c_out, c_in = t["shape"][0], t["shape"][1]
        assert len(w) == c_out * c_in * t["shape"][2] * t["shape"][3]
        for a, b in column_ranges:
            assert 0 <= a < b <= c_in, (a, b)
            for o in range(c_out):
                for i in range(a, b):
                    w[o * c_in + i] = 0.0
    f.seek(base)
    f.write(w.tobytes())

shutil.copyfile(src, out)
with open(out, "r+b") as f:
    branches = branch.split(",")
    if mode == "value-columns":
        assert len(branches) == 1, "value-columns takes one branch"
        c_in = header[f"{branch}.value.weight"]["shape"][1]
        ranges = [(0, c_in)] if spec == "all" else [tuple(map(int, r.split(":"))) for r in spec.split(",")]
        zero_region(f, f"{branch}.value.weight", ranges)
    elif mode == "tables":
        for b in branches:
            heads = sorted(int(k[len(b) + 6:-7]) for k in header if k.startswith(f"{b}.table") and k.endswith(".weight"))
            assert heads, f"no tables for branch {b}"
            chosen = heads if spec == "all" else [int(h) for h in spec.split(",")]
            for h in chosen:
                assert h in heads, h
                zero_region(f, f"{b}.table{h}.weight")
    else:
        sys.exit(f"unknown mode {mode}")
    f.seek(8 + n)
    digest = hashlib.sha256(f.read()).hexdigest()
    old = header["__metadata__"]["content_sha256"]
    f.seek(8)
    raw = f.read(n)
    key = f'"content_sha256":"{old}"'.encode()
    assert raw.count(key) == 1, "content_sha256 key not found exactly once in the raw header"
    f.seek(8)
    f.write(raw.replace(key, f'"content_sha256":"{digest}"'.encode()))
