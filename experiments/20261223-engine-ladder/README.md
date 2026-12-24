# Engine ladder: checkpoints against fixed Stockfish and lc0 opponents (2026-12-24)

Plan: `documentation/plans-active/ENGINE_LADDER_PLAN.md`. Each checkpoint plays 1,000 games (500 held-out elite
openings, colors swapped, first choice) against each engine of `ladder.txt` with `--play-engines` (build
DCM-3256-900fd6fa); Ordo rates every player on one scale (`ratings.txt`), Stockfish depth 1 (full strength) = 0.
`run_ladder.py` plays and rates; `ledger-cb14f4ab.jsonl` holds each match's summary; `games.pgn.gz` the results
Ordo read (headers only). The full match files (with moves) are in
`~/Library/Application Support/DrewsChessMachine/Matches/engines/`.

## Move-credit family (first run, 2026-12-24)

Ordo rating (± is the 95% error relative to the anchor). R-mxrv's step-500,000 file is every arm's start.

<!-- table -->
| step | uniform | lambda08 | lambda09 | lambda095 | R-mxrv |
|---:|---:|---:|---:|---:|---:|
| 500,000 |  |  |  |  | -237.5 ± 12.0 |
| 510,000 | -213.4 ± 11.2 | -282.4 ± 10.9 | -263.7 ± 11.2 | -260.3 ± 10.8 | -247.1 ± 11.2 |
| 520,000 | -212.4 ± 10.9 | -288.8 ± 11.0 |  | -260.6 ± 11.8 | -255.6 ± 10.7 |
| 530,000 | -204.7 ± 10.6 | -266.4 ± 11.0 |  | -264.9 ± 10.2 | -263.6 ± 10.6 |
| 540,000 | -202.2 ± 10.5 | -275.2 ± 10.8 |  | -247.0 ± 11.0 | -259.8 ± 11.1 |
| 550,000 | -187.3 ± 10.9 | -274.3 ± 10.8 |  |  | -247.4 ± 10.9 |

Engines: lc0 nodes 1 +343.6; stockfish depth 1 +0.0; stockfish nodes 1000 Skill Level 4 -28.7; stockfish nodes 1000 Skill Level 2 -207.6; stockfish nodes 100 Skill Level 0 -442.4; stockfish nodes 1000 Skill Level 0 -468.2.
<!-- /table -->

White advantage about 9.5, draw rate about 18.6% (Ordo). The table is written by `table.py` from `ratings.csv`; Ordo
refits all ratings when a player is added, so earlier values move by a point or two.

Reading: the same order as the paired matches (uniform > R-mxrv > lambda08). Uniform gains about 25 from 510,000 to
550,000; R-mxrv and lambda08 do not improve on R-mxrv's own 500,000 file. Skill 0 at 1,000 nodes is weaker than
Skill 0 at 100 nodes (unexplained; both are kept, they are fixed).
