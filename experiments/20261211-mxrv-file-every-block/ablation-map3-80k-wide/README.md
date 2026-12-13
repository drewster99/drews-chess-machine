# Ablation map 3: file-every-block 80,000, wide set (2026-12-13)

Every unit of the run (stem, block sites, heads, and the five Engram branches: value channels, gate, heads, the
`ray_file` feature set, coordinates), zero and mean (16,384 corpus positions of `20260704-215145-op24Gp`), wide set
(4,435 puzzles, intact 1,701 solved). 7,667 passes in 76 min beside two trainers; intact = production (0 puzzles
differ, all sites in one graph; build 2930 before per-site networks). Report: `ablation.md`, page
https://claude.ai/artifact/HSPR4Kj7SBzzZMSqyAwKcD.

## What each Engram branch is worth

| branch (after block) | memory off (zero) | mean fill | delta pElo (zero) |
|---|---:|---:|---:|
| engram0 (block 0) | +24 | -16 | +12 |
| engram1 (block 1) | -6 | -17 | -3 |
| engram2 (block 2) | -17 | -21 | -9 |
| engram3 (block 3) | -20 | -39 | -10 |
| engram4 (block 4) | -63 | -65 | -32 |

Branch off = gate closed = feature set removed (each removes all of the branch's memory): equal by construction,
and equal in the records. Block branches for comparison: -962 to -1,451 zeroed. The memory after the last block is
the only one that clearly earns its place; turning the block-0 memory off gains 24 puzzles.
