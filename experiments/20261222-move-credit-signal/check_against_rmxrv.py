"""Phase 2, plumbing check: does a move-credit run at lambda = 1 train as R-mxrv did from the same start file?

    python3 check_against_rmxrv.py <the run's session log> <the run's checkpoint> [<its trainer step>, default 501000]

Reads only. Compares, with R-mxrv's own record:
1. [BATCH-HASH] at every common trainer step: must be identical (same batches in the same order).
2. pLoss / vLoss on the step lines both runs wrote at the same trainer step (the same batch).
3. The checkpoint's weights: how far the two runs are apart, as a share of how far R-mxrv itself moved over the last
   1,000 steps. GPU steps are not bit-repeatable on a shared GPU, so this is small, not zero.
"""
import array, json, pathlib, re, struct, subprocess, sys

repo = pathlib.Path(__file__).resolve().parents[2]
logs = pathlib.Path.home() / "Library/Logs/DrewsChessMachine"
models = pathlib.Path.home() / "Library/Application Support/DrewsChessMachine/Models"
REFERENCE_LOG = logs / "dcm_log_20261205-002505.txt"
STEM = "20261201-mxrv-elite-unlik-latest-step"
LINE = re.compile(r"\[REPLAY\] step=.* pLoss=(\S+) vLoss=(\S+) .*trainerStep=(\d+)")


def losses(path):
    with open(path, errors="replace") as f:
        return {int(m[3]): (float(m[1]), float(m[2])) for m in map(LINE.search, f) if m}


def tensors(path):
    with open(path, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        base = f.tell()
        out = {}
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            start, end = entry["data_offsets"]
            f.seek(base + start)
            raw = f.read(end - start)
            if entry["dtype"] == "BF16":  # the high half of an F32
                wide = bytearray(2 * len(raw))
                wide[2::4], wide[3::4] = raw[0::2], raw[1::2]
                raw = bytes(wide)
            elif entry["dtype"] != "F32":
                continue
            out[name] = array.array("f", raw)
        return out


def distance(a, b):
    if a.keys() != b.keys():
        raise SystemExit(f"the files hold different tensors: {sorted(a.keys() ^ b.keys())[:5]}")
    return sum((x - y) ** 2 for k in a for x, y in zip(a[k], b[k])) ** 0.5


log, checkpoint = sys.argv[1], sys.argv[2]
at = int(sys.argv[3]) if len(sys.argv) > 3 else 501000
hashes = subprocess.run([sys.executable, repo / "scripts/compare_batch_hashes.py", REFERENCE_LOG, log])

mine, reference = losses(log), losses(REFERENCE_LOG)
for step in sorted(mine.keys() & reference.keys()):
    (p, v), (rp, rv) = mine[step], reference[step]
    print(f"trainer step {step}: pLoss {p:.4f} vs {rp:.4f} ({p - rp:+.4f}), vLoss {v:.4f} vs {rv:.4f} ({v - rv:+.4f})")

start, end, run = (tensors(p) for p in (models / f"{STEM}{at - 1000}.safetensors", models / f"{STEM}{at}.safetensors", checkpoint))
moved, apart = distance(start, end), distance(run, end)
print(f"weights at {at:,}: {apart:.4g} apart; R-mxrv moved {moved:.4g} from {at - 1000:,} ({100 * apart / moved:.2f}%)")
sys.exit(hashes.returncode)
