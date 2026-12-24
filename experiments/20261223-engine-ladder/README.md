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
| 500,000 |  |  |  |  | -237.0 ± 10.7 |
| 510,000 | -213.0 ± 10.7 | -281.9 ± 11.0 | -263.3 ± 11.5 | -259.8 ± 11.2 | -246.6 ± 11.2 |
| 520,000 | -211.9 ± 10.7 | -288.3 ± 10.9 |  | -260.1 ± 10.3 | -255.2 ± 10.5 |
| 530,000 | -204.2 ± 10.8 | -265.9 ± 10.6 |  | -264.4 ± 10.8 | -263.2 ± 11.3 |
| 540,000 | -201.8 ± 10.3 | -274.7 ± 11.5 |  | -246.6 ± 10.4 | -259.3 ± 12.2 |
| 550,000 | -186.9 ± 11.2 | -273.8 ± 10.8 |  | -258.3 ± 10.9 | -246.9 ± 10.4 |

Engines: lc0 nodes 1 +343.2; stockfish depth 1 +0.0; stockfish nodes 1000 Skill Level 4 -28.0; stockfish nodes 1000 Skill Level 2 -207.1; stockfish nodes 100 Skill Level 0 -441.6; stockfish nodes 1000 Skill Level 0 -467.8.
<!-- /table -->

White advantage about 9.5, draw rate about 18.6% (Ordo). The table is written by `table.py` from `ratings.csv`; Ordo
refits all ratings when a player is added, so earlier values move by a point or two.

Reading: the same order as the paired matches (uniform > R-mxrv > lambda08). Uniform gains about 25 from 510,000 to
550,000; R-mxrv and lambda08 do not improve on R-mxrv's own 500,000 file. Skill 0 at 1,000 nodes is weaker than
Skill 0 at 100 nodes (unexplained; both are kept, they are fixed).
