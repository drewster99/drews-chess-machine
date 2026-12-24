# Lichess bot failures: R-mxrv at step 1,000,000 (2026-12-23)

Where the bot's network (model 20261210-1628-iEMZ, R-mxrv's final checkpoint) loses value in its 857 Lichess games
since 2026-12-16 (804 against bots, 53 against humans). Every DCM move (34,831) graded by Stockfish at depth 14.
Full tables, examples and method: `report.md`.

Findings, strongest first:
1. Won positions not converted: 566 games reached +3; 265 won, 129 drawn, 172 lost. 107 of those draws are threefold
   repetitions, 65 while still at +3 or better (25 with a forced mate on the board). Nothing in the bot's code avoids a
   repetition.
2. Mates: mate in 1 played at once in 170 of 366 positions.
3. Hanging pieces, mostly in the middlegame: 152 of the 285 decisive errors in lost games.
4. Confident first-choice errors, not sampling: 283 of 285 decisive errors were the top move.
5. In check in endgames: higher blunder rate, but explained by few legal moves, not by check itself.

Files: `evalgames.py` (Stockfish grading), `analyze.py`, `stats.py`, `extra.py`, `rep.py` (tables), `evals.jsonl.gz`
(the Stockfish evaluations). The scripts were run from a scratch folder; their paths point there.
