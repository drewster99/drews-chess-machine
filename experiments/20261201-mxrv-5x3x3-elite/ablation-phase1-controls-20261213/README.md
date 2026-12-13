# Ablation map, phase 1 controls (2026-12-13)

Build 2921 (`--ablation-map`, commit 66c240e2). Per-puzzle records stay in
`~/Library/Application Support/DrewsChessMachine/Ablation/<run>/passes/` (out of git); each run's `manifest.json`
and `units.jsonl` are copied here.

| control | run | expected | result |
|---|---|---|---|
| intact pass = production inference | both runs | identical solves | 0 puzzles differ, max abs NLL difference 0 (wide 2,399 = 2,399; large 44,390 = 44,390) |
| channel 13 (block 4 pre-activation, zero), R-mxrv 484,000, large set | `control-ch13-484k-large` | 44,390 -> 44,180, -210, -4.8724 pElo (2026-12-05 hand-edited copy, `health-20261205/`) | 44,390 -> 44,180, -210, -4.8724 pElo: exact |
| value-only unit (`value.fc1.u000`) leaves the policy unchanged | `smoke-782k-wide` | 0 lost, 0 gained, delta NLL 0 | 0 / 0 / 0 (zero and mean) |

Smoke run (R-mxrv 782,000, wide set, 4,435 puzzles; zero and mean, mean over 16,384 corpus positions of
`20260704-215145-op24Gp`):

| unit | zero: delta solved | mean: delta solved |
|---|---:|---:|
| block0.branch (whole) | -1,080 | -1,628 |
| block4.branch (whole) | -1,916 | -2,160 |
| block4.preact.ch013 | -2 | +28 |
| value.fc1.u000 | 0 | 0 |

Timing (beside two trainers): wide set, 9 passes plus means and the production check in 10.2 s; large set, 3 passes
(intact, production, one unit) in 22.1 s, peak 1.53 GB.

## Determinism and resume (phase 2 sites)

- Re-running `block2.state.ch000` and `tower.ch000` (zero and mean) into a new folder gives byte-identical pass
  records (`cmp`), means included.
- `--resume` of `smoke2-782k-wide` with one more unit ran only that unit's passes and rebuilt `units.jsonl`
  (15 lines: 8 units x 2 methods, input plane zero only).
- With the phase 2 sites the intact pass still equals production: 0 puzzles differ, max abs NLL difference 1.2e-5.
