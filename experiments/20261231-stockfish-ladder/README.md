# CE and R-mxrv at 838,000 against weakened Stockfish (2026-12-31)

Owner request: a more objective idea of how well the two are doing. Stockfish only measures; nothing here feeds training.

| level | games each | CE score | CE Elo against it | R-mxrv score | R-mxrv Elo against it | CE lead |
|---|---|---|---|---|---|---|
| elo1320 | 200 | 86.2% | +319 (+265 to +388) | 73.5% | +177 (+131 to +230) | +142 |
| elo1600 | 200 | 45.8% | −30 (−77 to +17) | 34.0% | −115 (−169 to −67) | +86 |
| elo1900 | 200 | 34.2% | −113 (−164 to −67) | 16.2% | −285 (−356 to −229) | +172 |
| elo2200 | 200 | 21.0% | −230 (−284 to −184) | 8.5% | −413 (−501 to −351) | +183 |
| elo2500 | 200 | 11.8% | −350 (−423 to −295) | 2.2% | −655 (−866 to −560) | +305 |
| nodes1 | 1,000 | 29.6% | −151 (−170 to −132) | 17.4% | −271 (−295 to −248) | +120 |
| nodes10 | 1,000 | 30.1% | −146 (−166 to −128) | 17.5% | −269 (−293 to −248) | +123 |
| nodes30 | 1,000 | 29.1% | −155 (−174 to −137) | 17.1% | −275 (−299 to −253) | +120 |
| nodes100 | 1,000 | 18.2% | −261 (−285 to −239) | 11.4% | −356 (−389 to −328) | +95 |
| nodes300 | 1,000 | 10.8% | −366 (−397 to −339) | 5.1% | −506 (−552 to −469) | +140 |
| nodes1000 | 1,000 | 2.8% | −619 (−681 to −573) | 1.1% | −790 (−897 to −723) | +170 |

- `elo<N>`: Stockfish `UCI_LimitStrength` at `UCI_Elo` N, 0.1 s per move. `nodes<N>`: full-strength Stockfish allowed N positions per move. One thread, 16 MB hash.
- Ranges are 95%, over opening pairs. Every level uses the same first openings (8 plies) of the held-out corpus `20261108-100629-lahw9i`, each with both colors.
- CE is ahead at every level. The levels do not give one rating: against settings 1320 to 2500 CE comes out at 1,639, 1,570, 1,787, 1,970 and 2,150, so `UCI_Elo` is not a calibrated scale at 0.1 s per move. Use the levels as fixed opponents.
- 1, 10 and 30 nodes give the same scores; Stockfish probably finishes a minimum search whatever the limit.
- An earlier ladder with the app's own `--play-engines` is in `../20261223-engine-ladder/`; its engines and scale differ.

## Reproduce

Stockfish dev-20260529-b1053e60 (`~/bin/stockfish`, SHA-256 `a13cb9cd8b52646ef82adb50fa192336e4413fcfef215c54874178ef6ef9b64a`), cutechess-cli 1.5.1 at `23894bf3` (`~/checkouts/cutechess/build`), DCM-3240-f4e179df.

    python3 play_ladder.py --games 1000 --concurrency 4 --levels nodes1 nodes10 nodes30 nodes100 nodes300 nodes1000
    python3 play_ladder.py --games 200 --concurrency 5 --levels elo1320 elo1600 elo1900 elo2200 elo2500

Not bit-repeatable: `elo<N>` picks moves at random and depends on time, and see the engine-mode note in `../20261231-top15-tournament/README.md`. `ladder.jsonl` holds each match; the games are in `~/Library/Application Support/DrewsChessMachine/Matches/`.
