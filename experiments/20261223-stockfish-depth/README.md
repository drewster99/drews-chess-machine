# Is Stockfish depth 14 deep enough to grade every legal move? (2026-12-23)

1,000 held-out elite positions (October 2026 corpus `20261108-100629-lahw9i`, one per game; the first 1,000 of the
move-credit study's 2,000 Stockfish-check positions, `fens.txt`). Every legal move graded in one MultiPV search
(Stockfish dev-20260529, Threads 1, Hash 64, 8 engines) at depth 14 and depth 20, and 8 positions at depth 28.
`grade.py` grades, `compare.py` compares. Loss = best move's score minus the move's (centipawns, mates capped at
±1500); "expected-score drop" uses the Lichess logistic.

**Cost** (all legal moves of a position, one engine): depth 14 5.1 s, depth 20 86 s, depth 28 465 s (8-position sample).
1,000 positions on 8 engines: depth 14 11 min, depth 20 3 h.

**Depth 14 against depth 20** (959 positions with two or more legal moves, 28,458 moves):

| measure | agreement |
|---|---|
| depth 14's best move within 20 cp of depth 20's best | 899 / 959 (93.7%) |
| same best move exactly | 727 / 964 (75.4%; most differences are near-equal moves) |
| median rank correlation of the moves, per position | 0.970 |
| loss difference per move | median 17 cp, 90th percentile 121 cp |
| blunder flag (expected-score drop ≥ 0.20) | agree on 97.1% of moves; 98.0% of depth 14's flags confirmed; depth 14 finds 95.0% of depth 20's |
| loss ≥ 300 cp | agree on 96.3%; 97.9% confirmed; 93.6% found |
| loss ≥ 100 cp | agree on 95.7%; 97.0% confirmed; 96.3% found |

**Depth 20 against depth 28** (8 positions, 157 moves): blunder flags agree on 99.4%; depth 20's flags all confirmed.

Reading: depth 14 is good enough for blunder-level grading (what decides games): its blunder flags are right 98% of
the time and it misses about 5% of the deeper search's. Its small losses are noisy (median 17 cp against depth 20),
so a per-checkpoint measure should weight blunder mass, not the mean centipawn loss. Depth 20 costs 17 times as much.
