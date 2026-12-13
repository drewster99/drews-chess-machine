# Ablation map 1: R-mxrv 782,000, wide set (2026-12-13)

First map with `--ablation-map` (build 2921, phase 1 sites): every block branch (whole and per channel), every
pre-activation channel and every value fc1 unit, zero and mean (mean over 16,384 corpus positions of
`20260704-215145-op24Gp`), on the wide set (4,435 puzzles; owner decision D7: wide first). 2,826 passes in 15 min
(0.32 s per pass, beside two trainers), peak 1.91 GB. `units.jsonl` holds one line per pass (delta solved, lost,
gained, delta mean NLL, delta pElo); per-puzzle records are in
`~/Library/Application Support/DrewsChessMachine/Ablation/map1-782k-wide/passes/` (out of git). Statistics with
intervals and per-category breakdowns come in phase 3; read these as raw counts (intact: 2,399 solved).

## Whole branches

| block | zero: delta solved / delta pElo | mean: delta solved / delta pElo |
|---|---|---|
| 0 | -1,080 / -556 | -1,628 / -850 |
| 1 | -1,522 / -791 | -1,796 / -948 |
| 2 | -1,665 / -871 | -1,682 / -881 |
| 3 | -1,522 / -791 | -1,660 / -868 |
| 4 | -1,916 / -1,025 | -2,160 / -1,221 |

## Per channel (128 units per site)

| site | method | mean delta solved | worst unit | units costing >= 20 | units gaining >= 20 |
|---|---|---:|---|---:|---:|
| block0.branch | zero | -29.2 | ch103 -1,101 | 46 | 33 |
| block0.branch | mean | -9.9 | ch053 -379 | 21 | 9 |
| block0.preact | zero | -8.2 | ch017 -319 | 32 | 21 |
| block0.preact | mean | -8.5 | ch017 -287 | 23 | 6 |
| block1.branch | zero | -25.9 | ch021 -2,194 | 41 | 26 |
| block1.branch | mean | -10.7 | ch030 -238 | 27 | 8 |
| block1.preact | zero | -7.3 | ch053 -315 | 26 | 19 |
| block1.preact | mean | -12.2 | ch053 -311 | 29 | 4 |
| block2.branch | zero | -12.4 | ch019 -1,017 | 28 | 25 |
| block2.branch | mean | -8.0 | ch051 -340 | 19 | 4 |
| block2.preact | zero | -12.2 | ch030 -160 | 35 | 8 |
| block2.preact | mean | -14.9 | ch030 -203 | 33 | 2 |
| block3.branch | zero | -7.7 | ch010 -132 | 28 | 15 |
| block3.branch | mean | -6.5 | ch010 -137 | 18 | 4 |
| block3.preact | zero | -9.4 | ch051 -283 | 27 | 6 |
| block3.preact | mean | -8.4 | ch051 -288 | 20 | 7 |
| block4.branch | zero | -21.8 | ch067 -259 | 51 | 3 |
| block4.branch | mean | -26.7 | ch067 -255 | 58 | 1 |
| block4.preact | zero | -10.7 | ch094 -267 | 28 | 9 |
| block4.preact | mean | -9.0 | ch094 -269 | 23 | 7 |
| value.fc1 | zero / mean | 0 | none | 0 | 0 |

## First reading

- Zero and mean disagree where a channel carries a large constant offset: block1.branch.ch021 costs 2,194 puzzles
  zeroed (more than removing the whole branch) but gains 23 at its mean; block0.branch.ch103 -1,101 / +33;
  block2.branch.ch019 -1,017 / +2. The network needs those channels' level, not their variation (compare the
  channel-13 study). block4.branch.ch067 costs about the same both ways (-259 / -255): it carries per-position
  information.
- Block 4's branch channels matter most consistently under mean ablation (58 of 128 cost 20 or more; 1 gains).
- Value fc1 units change no puzzle: the puzzle score reads only the policy (a value-only unit leaving the policy
  unchanged is a control; value effects need the phase 3 value statistics).
