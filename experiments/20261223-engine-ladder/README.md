# Engine ladder: checkpoints against fixed Stockfish and lc0 opponents (2026-12-24)

Plan: `documentation/plans-active/ENGINE_LADDER_PLAN.md`. Each checkpoint plays 1,000 games (500 held-out elite
openings, colors swapped, first choice) against each engine of `ladder.txt` with `--play-engines` (build
DCM-3256-900fd6fa); Ordo rates every player on one scale (`ratings.txt`), Stockfish depth 1 (full strength) = 0.
`run_ladder.py` plays and rates; `ledger-cb14f4ab.jsonl` holds each match's summary; `games.pgn.gz` the results
Ordo read (headers only). The full match files (with moves) are in
`~/Library/Application Support/DrewsChessMachine/Matches/engines/`.

## Move-credit family (first run, 2026-12-24)

Ordo rating (± is the 95% error relative to the anchor). R-mxrv's step-500,000 file is every arm's start.

| step | uniform | lambda08 | lambda09 | lambda095 | R-mxrv |
|---:|---:|---:|---:|---:|---:|
| 500,000 | | | | | -238.8 ± 11.2 |
| 510,000 | -214.7 ± 11.9 | -283.8 ± 12.0 | -265.1 ± 11.2 | -261.6 ± 12.4 | -248.5 ± 11.2 |
| 520,000 | -213.7 ± 10.9 | -290.1 ± 9.9 | | -261.9 ± 10.6 | -257.0 ± 10.7 |
| 530,000 | -205.9 ± 10.6 | -267.7 ± 10.4 | | | -265.0 ± 10.4 |
| 540,000 | -203.5 ± 10.3 | -276.5 ± 12.1 | | | -261.2 ± 11.2 |
| 550,000 | -188.6 ± 10.8 | -275.7 ± 10.6 | | | -248.7 ± 11.2 |

Engines: lc0 nodes 1 +341.3; Stockfish depth 1 0; Stockfish 1,000 nodes Skill 4 -29.8, Skill 2 -209.2, Skill 0
-470.2; Stockfish 100 nodes Skill 0 -444.0. White advantage 9.5, draw rate 18.6%.

Reading: the same order as the paired matches (uniform > R-mxrv > lambda08). Uniform gains about 25 from 510,000 to
550,000; R-mxrv and lambda08 do not improve on R-mxrv's own 500,000 file. Skill 0 at 1,000 nodes is weaker than
Skill 0 at 100 nodes (unexplained; both are kept, they are fixed).
