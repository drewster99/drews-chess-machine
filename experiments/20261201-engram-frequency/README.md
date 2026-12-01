# 2026-11-30 — Engram feature-set frequencies, first pass (3×3 family)

**Question:** how often do the 3×3-family Engram keys recur in what training actually sees, and how many distinct patterns carry most of the lookups? Plan and decisions: `documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`. Report: `run-1m-3m/report.html` (artifact https://claude.ai/artifact/RXuNQKqffza3YY7B2JVj92).

## Setup

- Positions: R-mxrv's own training batches (parameters `../20261201-mxrv-5x3x3-elite/parameters.json`, seed 7039237889981393104, model 20261201-3-MxRV for the basic25 encoding), elite corpus op24Gp from game 0. One run, checkpoints at 1,000,000 and 3,000,000 positions (the 3M counts continue the 1M ones).
- **Equivalence:** the run's batch hashes at trainer steps 100–700 equal R-mxrv's `[BATCH-HASH]` lines (`dcm_log_20261130-221309.txt`), so the counted positions are exactly the positions R-mxrv trained on (repeats included: each position is drawn ~2× at replay ratio 0.48).
- Build: frozen DCM-2706-fec5a966. 733 batches; 81,507 games / 6,746,337 positions fed; 90 s, 7.0 GB peak.
- Unit tests `EngramFeatureKeyTests`: 8/8 passed (`xcodebuild -only-testing`, 2026-11-30).

## Results

| variant | positions | distinct | singletons (share of lookups) | lookups on patterns ≥ 100× | patterns for 90 % |
|---|---:|---:|---:|---:|---:|
| 3×3 patch | 1M | 1,087,320 | 0.62 % | 89.2 % | 44,447 |
| | 3M | 1,875,905 | 0.33 % | 93.3 % | 44,378 |
| 3×3 + rank | 1M | 1,610,294 | 0.98 % | 85.6 % | 89,085 |
| | 3M | 2,907,458 | 0.55 % | 90.6 % | 89,649 |
| 3×3 + file | 1M | 1,878,253 | 1.16 % | 83.8 % | 122,131 |
| | 3M | 3,440,951 | 0.66 % | 89.3 % | 123,578 |
| 3×3 + square | 1M | 2,559,096 | 1.66 % | 80.0 % | 228,433 |
| | 3M | 4,888,018 | 1.00 % | 86.1 % | 236,846 |

Growth 1M → 3M, patterns seen ≥ k times at 3M (and how many the 1M count had not seen at all):

| variant | k = 2 | k = 10 | k = 100 |
|---|---:|---:|---:|
| 3×3 patch | 1,239,316 (361,104 new) | 396,789 (7,471 new) | 84,815 (0 new) |
| 3×3 + rank | 1,847,554 (584,999 new) | 524,690 (11,647 new) | 100,841 (0 new) |
| 3×3 + file | 2,169,331 (707,876 new) | 591,931 (14,626 new) | 108,104 (0 new) |
| 3×3 + square | 2,969,423 (1,038,182 new) | 724,130 (20,316 new) | 118,903 (0 new) |

- Every variant passes the plan's starting keep rule (≥ ~50 % of lookups on patterns seen ≥ 100×) by a wide margin, and singletons carry ≤ 1.7 % of lookups (rule: drop above ~30 %).
- The table-sizing curve is stable: the patterns needed for 90 % of lookups barely move from 1M to 3M (44k → 44k for the plain patch, 228k → 237k for + square). Distinct counts keep growing (about 1.7–1.9× for 3× the positions), but the growth is in rare patterns: no pattern seen ≥ 100× at 3M was unseen at 1M.
- Most frequent patterns are edge windows on empty middle ranks (e.g. the a-file and h-file at ranks 3–4), then home-rank pawn structures.

## Reproduce

```
B="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-2706-fec5a966.app/Contents/MacOS/DrewsChessMachine"
"$B" --engram-frequency 20260704-215145-op24Gp \
  --engram-parameters experiments/20261201-mxrv-5x3x3-elite/parameters.json \
  --engram-model "$HOME/Library/Application Support/DrewsChessMachine/Models/20261201-041023-20261201-3-MxRV-manual.safetensors" \
  --engram-seed 7039237889981393104 --engram-positions 1000000,3000000 --engram-out <new folder>
python3 scripts/engram_frequency_report.py <new folder>
```

`run-1m-3m/manifest.json` records the corpus shards (seal SHA-256), the parameter snapshot, the model SHA-256 and the batch hashes to check a rerun against.
