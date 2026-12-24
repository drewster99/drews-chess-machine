# R-mxrv (20261210-1628-iEMZ, step 1,000,000) Lichess bot games: where it loses value

Data: 857 games from index.json with modelIDs == [iEMZ] and generation trainingStep 1,000,000 (804 vs bots, 53 vs humans; 1 human game aborted after 1 ply, score missing). 34,831 DCM moves. Every position evaluated with Stockfish (`go depth 14`, Threads 1, Hash 64).

Method: eval before DCM's move (SF best move) and after it, both from DCM's point of view; centipawns capped at +-1000, mate = +-1000. Expected score ES = 1/(1+exp(-0.00368208*cp)). Loss = max(0, ES_before - ES_after). Inaccuracy >= 0.05, mistake >= 0.10, blunder >= 0.20. Caveat: ES saturates, so moves in positions already <= -3 almost never register as blunders (that is by design: they cannot lose much more game value). Only 8 of 912 blunders are depth-14 noise (DCM played SF's own best move).

Scripts/data: `evalgames.py` (SF, cache `evals.jsonl`), `analyze.py` (features, `moves.jsonl`, `games.jsonl`), `stats.py` (tables below), `extra.py`, `rep.py`, all in /private/tmp/claude-501/s/382961172324/scratchpad/botgames/.

## Ranked failure situations

| # | Situation | Evidence | Strength |
|---|---|---|---|
| 1 | **Not converting won positions.** 566 games reached >= +3; only 265 won, 129 drawn, 172 lost (301 = 53% not converted). >= +5: 466 games, 206 (44%) not converted. Lost-from->=+3 games = 172 points, drawn-from->=+3 = 64.5 points, together 236.5 of the 496 points dropped across all 856 scored games (284 W, 152 D, 420 L) | n=566 games | Strong |
| 1a | ...by **threefold repetition while still winning**: 107 of the 129 draws are threefold; in 65 DCM was >= +3 at each of its last 3-4 moves (41 = DCM repeating checks, 24 = quiet shuffling); 25 of those had a forced mate available. 17 stalemates (16 from >= +3), 5 fifty-move draws. 81 of 129 drawn games ended with DCM still >= +3 | n=129 draws | Strong |
| 1b | ...by **one-move collapses**: 240 of 301 non-converted games had a single DCM move from >= +3 to < +1. Heuristic kind: positional/other 73, missed own forced mate 36, hangs rook 32 / queen 25 / knight 15 / bishop 14, allows mate 13, missed capture 13. Only 12 of the 240 were while in check | n=240 | Strong |
| 2 | **Missing mates / slow mates.** Mate-in-1 positions: 366; mate delivered at once in only 170 (46%); forced mate kept in 333 (91%). All forced-mate-for-us positions: 2,056, mate kept in 1,728 (84%) | n=366 / 2,056 | Strong |
| 3 | **Hanging pieces / tactical blindness, middlegame.** Lost games: 285/420 have a first decisive error (>= -1 to <= -3, or ES drop >= 0.3). 152 of 285 allow capture of a piece (R 44, N 40, Q 38, B 30), 22 allow forced mate, 16 miss a capture. 216/285 occur with non-pawn material >= 35 (opening/middlegame), only 25 with < 20. Middlegame (npm 35-49) has the highest blunder rate: 232/4,864 (4.8%); in level middlegame positions 78/822 (9.5%) vs 99/8,362 (1.2%) in level openings | n=285 decisive, 4,864 moves | Strong |
| 4 | **Confident policy errors, not sampling.** 283/285 decisive errors were DCM's top-1 move; 273 had sampling probability >= 0.9. Non-top-1 moves (875) blunder less (1.1%) than top-1 (2.7%). Raw top-1 policy prob 0.10-0.30 (flat policy): 572/15,263 (3.75%) vs 0.30-0.60: 330/18,382 (1.8%) | n=34,831 | Strong |
| 5 | **Value head misses the tactic too.** When DCM's own value (W+D/2) is >= 0.3 below SF's ES: 63/219 blunders (28.8%); 0.1-0.3 below: 275/2,855 (9.6%); within 0.1: 468/28,960 (1.6%). 338/912 blunders (37%) occur in the 8.8% of positions DCM undervalues by > 0.1, i.e. when there is a shot DCM does not see | n=34,831 | Strong (correlational) |
| 6 | **Greedy captures and pointless checks.** SF best quiet but DCM captured: 189/2,000 (9.4%) vs capture when SF also captured 59/5,413 (1.1%). Non-capture check when best was quiet: 83/1,050 (7.9%). Quiet piece move when best was check: 33/280 (11.8%); when best was capture: 42/638 (6.6%). Queen moves 177/3,649 (4.9%) and rook moves 212/5,546 (3.8%) are worst | n in each cell | Strong |
| 7 | **Complex positions.** 36+ legal moves: 498/12,696 (3.9%) vs 21-35: 284/13,412 (2.1%) | n=26k | Moderate (correlated with middlegame) |
| 8 | **In check / narrow positions in endgames.** Non-losing positions: in check 65/1,052 (6.2%) vs 840/25,583 (3.3%); Mantel-Haenszel OR stratified by phase x eval = 1.5 (game-bootstrap 95% CI 1.06-1.89). Non-losing endgames (npm < 20): 24/315 (7.6%) vs 162/4,018 (4.0%). **But** with legal-move count also stratified, the excess goes away (MH OR 0.39): non-check endgame positions with 4-10 legal moves blunder at 16/161 (9.9%) vs in check 14/202 (6.9%). So it is a "few legal moves, most of them lose" effect, which check positions usually are, not something specific to check. In check was not over-represented among decisive errors (20/285 = 7.0% vs 7.7% of all moves) | n=315 endgame in-check | Moderate, confounded |

Not a factor: time control (blitz 2.8%, bullet 2.5%, rapid 2.5%, classical 2.3% blunders; expected with no search); sampling temperature (only the first moves of the opening use temperature > 0.01, and their blunder rates are ~0%). Human opponents (all rated <= 2400, 51-1-0) cause few errors (0.6%). Losses concentrate vs bots 1600+: score 20.7% vs 1600-1999 (364 games), 12.5% vs 2000-2399 (20), 4.5% vs 2400+ (22).

Calibration: DCM's value roughly matches SF's ES, but actual results are much lower in every bucket (DCM ES 0.947 -> actual score 0.835; 0.54 -> 0.366). Neither eval predicts how often DCM fails to convert.

Repetition context (from code, not games): the input `basic25` includes repetition planes (BoardEncoder.swift: planes 18-19 repetition count, then 4/6/8/10-ply repetition history), so the net can see repetitions. A grep of `LichessBot/` found no repetition-avoidance or forced-mate override, so the played move is the sampled policy move. I did not verify this beyond the grep.

## Extra tables

### Check evasions, non-losing positions (eval > -3), by phase and legal-move count
| npm | legal moves | in check | moves | blunders | % |
|---|---|---|---:|---:|---:|
| <20 | 1-3 | no | 15 | 4 | 26.7 |
| <20 | 1-3 | yes | 113 | 10 | 8.8 |
| <20 | 4-10 | no | 161 | 16 | 9.9 |
| <20 | 4-10 | yes | 202 | 14 | 6.9 |
| <20 | 11+ | no | 3,842 | 142 | 3.7 |
| >=20 | 1-3 | yes | 312 | 23 | 7.4 |
| >=20 | 4-10 | yes | 423 | 18 | 4.3 |
| >=20 | 11+ | no | 21,565 | 678 | 3.1 |

Per phase, Mantel-Haenszel OR (in check vs not, stratified by eval state): npm>=50 1.89 (15 in-check blunders of 319), 35-49 0.72 (9/192), 20-34 1.93 (17/226), 10-19 2.02 (23/264), 1-9 0.39 (1/51).

Worst non-losing endgame evasion errors (examples): ZWVZYb6F ply 127 `5K2/4Q3/3q1k2/8/8/8/8/8 b - - 2 64` Kf5?? (Qxe7+ mates in 2; after Kf5 it is -6.18); kCbLCURI ply 73 `4r3/6p1/1p3k2/8/5R1P/5P2/PP2p1K1/4r3 b - - 3 37` Ke5 (Kg6 +15.4 -> +0.1); GNQKQpC0 ply 102 `8/1KP5/P5k1/5n2/1r4p1/6P1/7P/3R4 w - - 7 52` Kc8 (Kc6 +5.8 -> 0.0); Kpyk6aM5 ply 121 `8/8/5R2/8/8/4Pkpp/6r1/7K b - - 0 61` Kxe3 (Ke2 +7.1 -> -0.5).

### Threefold draws from >= +3: final 4 DCM moves
| pattern | games |
|---|---:|
| DCM giving checks, still winning | 41 |
| quiet shuffling, still winning | 24 |
| quiet shuffling, no longer winning | 20 |
| DCM in check (opponent perpetual), no longer winning | 12 |
| DCM giving checks, no longer winning | 10 |

Examples (still winning): [uejsEe1i](https://lichess.org/uejsEe1i) Qg5+/Qf6+ repeated while Ne5# was available; [2RWvdi0V](https://lichess.org/2RWvdi0V) Bb4+/Ba3+ with a forced mate available; [TW7A9aau](https://lichess.org/TW7A9aau) Rb3+/Ra3+ with a forced mate available; [Sl9sZcrL](https://lichess.org/Sl9sZcrL) Qa5+/Qb5+ at +6.5; [t1fQTJdo](https://lichess.org/t1fQTJdo) Bd2+/Bc3+ at +7; [bzRnl9FZ](https://lichess.org/bzRnl9FZ) Kc5/Kb5 shuffle at +6.

### Forced-mate handling
| mate-for-us in N (SF) | positions | still forced mate after DCM move | dropped below +3 |
|---|---:|---:|---:|
| 1 | 366 | 333 (mated at once: 170) | 7 |
| 2 | 430 | 387 | 13 |
| 3 | 344 | 297 | 8 |
| any | 2,056 | 1,728 | - |

Allowed a forced mate from a non-losing position (> -3): 46 of 26,635 moves (mate in 1: 20, 2: 11, 3: 7, 4+: 8).

---
# Full tables
## Overview

Games analysed: 857; DCM moves analysed: 34831

| opponent | games | W | D | L | score missing | score % |
|---|---:|---:|---:|---:|---:|---:|
| bot | 804 | 233 | 151 | 420 | 0 | 38.4 |
| human | 53 | 51 | 1 | 0 | 1 | 99.0 |

All moves: inaccuracies 1948, mistakes 1079, blunders 912 (2.62%); mean ES loss 0.0239; mean cp loss 41.9

## 1. Phase / material

### By move number

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01-10 | 8443 | 298 | 122 | 61 | 0.72 | 2.17 | 0.0123 | 15.3 | 56.2 |
| 11-20 | 8148 | 695 | 411 | 262 | 3.22 | 8.26 | 0.0315 | 46.0 | 43.8 |
| 21-30 | 7011 | 546 | 310 | 295 | 4.21 | 8.63 | 0.0346 | 64.4 | 40.2 |
| 31-40 | 4794 | 239 | 138 | 154 | 3.21 | 6.09 | 0.0263 | 52.8 | 39.5 |
| 41-60 | 4530 | 141 | 73 | 100 | 2.21 | 3.82 | 0.0175 | 40.6 | 41.3 |
| 61+ | 1905 | 29 | 25 | 40 | 2.10 | 3.41 | 0.0135 | 35.6 | 41.3 |

### By pieces on board (incl. kings & pawns)

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 14-19 | 6474 | 370 | 195 | 224 | 3.46 | 6.47 | 0.0284 | 58.3 | 42.1 |
| 2-7 | 2281 | 43 | 32 | 53 | 2.32 | 3.73 | 0.0141 | 36.2 | 41.5 |
| 20-25 | 6971 | 598 | 366 | 315 | 4.52 | 9.77 | 0.0370 | 61.6 | 41.3 |
| 26-32 | 13767 | 789 | 423 | 216 | 1.57 | 4.64 | 0.0199 | 26.7 | 51.0 |
| 8-13 | 5338 | 148 | 63 | 104 | 1.95 | 3.13 | 0.0162 | 38.0 | 39.6 |

### By non-pawn material on board (both sides; Q9 R5 B3 N3, start = 62)

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a >=50 opening/early mid | 15005 | 957 | 549 | 327 | 2.18 | 5.84 | 0.0235 | 32.7 | 50.0 |
| b 35-49 middlegame | 4864 | 378 | 210 | 232 | 4.77 | 9.09 | 0.0368 | 66.7 | 41.8 |
| c 20-34 late mid | 6124 | 359 | 189 | 165 | 2.69 | 5.78 | 0.0249 | 48.6 | 42.1 |
| d 10-19 endgame | 5630 | 173 | 91 | 138 | 2.45 | 4.07 | 0.0189 | 41.0 | 39.9 |
| e 1-9 light endgame | 3035 | 81 | 38 | 46 | 1.52 | 2.77 | 0.0135 | 36.7 | 41.0 |
| f 0 pawn/K endgame | 173 | 0 | 2 | 4 | 2.31 | 3.47 | 0.0177 | 35.6 | 49.1 |

## 2. In check before moving

### In check vs not (all)

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| in check | 2668 | 84 | 50 | 67 | 2.51 | 4.39 | 0.0189 | 41.5 | 60.3 |
| not in check | 32163 | 1864 | 1029 | 845 | 2.63 | 5.83 | 0.0244 | 42.0 | 43.8 |

### In check x material (blunder rate)
cells: blunders/moves (blunder %)

| | in check | not in check |
|---|---:|---:|
| a >=50 opening/early mid | 15/390 (3.8) | 312/14615 (2.1) |
| b 35-49 middlegame | 10/399 (2.5) | 222/4465 (5.0) |
| c 20-34 late mid | 18/754 (2.4) | 147/5370 (2.7) |
| d 10-19 endgame | 23/854 (2.7) | 115/4776 (2.4) |
| e 1-9 light endgame | 1/270 (0.4) | 45/2765 (1.6) |
| f 0 pawn/K endgame | 0/1 (0.0) | 4/172 (2.3) |

### In check x eval state (blunder rate)
cells: blunders/moves (blunder %)

| | in check | not in check |
|---|---:|---:|
| 1 winning >=+3 | 24/418 (5.7) | 386/9387 (4.1) |
| 2 better +1..+3 | 9/147 (6.1) | 154/4257 (3.6) |
| 3 equal -1..+1 | 24/361 (6.6) | 249/10407 (2.4) |
| 4 worse -3..-1 | 8/126 (6.3) | 51/1532 (3.3) |
| 5 losing <=-3 | 2/1616 (0.1) | 5/6580 (0.1) |

### In check x legal-move count (blunder rate)
cells: blunders/moves (blunder %)

| | in check | not in check |
|---|---:|---:|
| 01-03 | 35/1502 (2.3) | 6/860 (0.7) |
| 04-10 | 32/1164 (2.7) | 16/1614 (1.0) |
| 11-20 | 0/2 (0.0) | 41/3581 (1.1) |
| 21-35 | - | 284/13412 (2.1) |
| 36+ | - | 498/12696 (3.9) |

### In check x material, restricted to roughly-level positions (-3..+3 pawns)
cells: blunders/moves (blunder %)

| | in check | not in check |
|---|---:|---:|
| a >=50 opening/early mid | 11/241 (4.6) | 188/11899 (1.6) |
| b 35-49 middlegame | 5/97 (5.2) | 137/1675 (8.2) |
| c 20-34 late mid | 10/127 (7.9) | 69/1507 (4.6) |
| d 10-19 endgame | 14/142 (9.9) | 40/804 (5.0) |
| e 1-9 light endgame | 1/26 (3.8) | 20/286 (7.0) |
| f 0 pawn/K endgame | 0/1 (0.0) | 0/25 (0.0) |

### In check: king move vs block/capture
Evasions only.

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| king moves | 1918 | 55 | 31 | 40 | 2.09 | 3.70 | 0.0155 | 36.8 | 58.9 |
| non-king (block/capture) | 750 | 29 | 19 | 27 | 3.60 | 6.13 | 0.0275 | 53.4 | 63.9 |

### In check, roughly level (-3..+3): played SF best evasion?

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| not best | 217 | 28 | 20 | 38 | 17.51 | 26.73 | 0.0923 | 136.1 | 0.0 |
| played best | 417 | 1 | 1 | 3 | 0.72 | 0.96 | 0.0064 | 9.8 | 100.0 |

## 3. Position state before move

### By eval before move (DCM perspective)

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 winning >=+3 | 9805 | 436 | 270 | 410 | 4.18 | 6.94 | 0.0292 | 58.0 | 43.5 |
| 2 better +1..+3 | 4404 | 497 | 272 | 163 | 3.70 | 9.88 | 0.0378 | 45.2 | 42.9 |
| 3 equal -1..+1 | 10768 | 436 | 264 | 273 | 2.54 | 4.99 | 0.0203 | 24.9 | 52.5 |
| 4 worse -3..-1 | 1658 | 239 | 159 | 59 | 3.56 | 13.15 | 0.0420 | 63.4 | 38.1 |
| 5 losing <=-3 | 8196 | 340 | 114 | 7 | 0.09 | 1.48 | 0.0113 | 38.9 | 39.6 |

### Eval state x material
cells: blunders/moves (blunder %)

| | a | b | c | d | e | f |
|---|---:|---:|---:|---:|---:|---:|
| 1 winning >=+3 | 127/2575 (4.9) | 88/1986 (4.4) | 84/2195 (3.8) | 83/2127 (3.9) | 24/866 (2.8) | 4/56 (7.1) |
| 2 better +1..+3 | 84/3236 (2.6) | 41/566 (7.2) | 27/399 (6.8) | 7/140 (5.0) | 4/59 (6.8) | 0/4 (0.0) |
| 3 equal -1..+1 | 99/8362 (1.2) | 78/822 (9.5) | 43/814 (5.3) | 42/568 (7.4) | 11/180 (6.1) | 0/22 (0.0) |
| 4 worse -3..-1 | 16/542 (3.0) | 23/384 (6.0) | 9/421 (2.1) | 5/238 (2.1) | 6/73 (8.2) | - |
| 5 losing <=-3 | 1/290 (0.3) | 2/1106 (0.2) | 2/2295 (0.1) | 1/2557 (0.0) | 1/1857 (0.1) | 0/91 (0.0) |

## 4. Move type

### Played move type

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| capture | 7765 | 368 | 282 | 279 | 3.59 | 7.22 | 0.0271 | 47.4 | 60.3 |
| castle | 727 | 44 | 22 | 13 | 1.79 | 4.81 | 0.0204 | 26.8 | 40.7 |
| check (non-capture) | 2865 | 110 | 55 | 134 | 4.68 | 6.60 | 0.0288 | 55.4 | 39.4 |
| king move (quiet) | 4836 | 144 | 60 | 75 | 1.55 | 2.79 | 0.0134 | 32.6 | 43.8 |
| pawn push (quiet) | 6584 | 360 | 175 | 79 | 1.20 | 3.86 | 0.0181 | 28.7 | 45.0 |
| promotion | 205 | 2 | 1 | 7 | 3.41 | 3.90 | 0.0153 | 28.2 | 68.3 |
| quiet piece move | 11849 | 920 | 484 | 325 | 2.74 | 6.83 | 0.0286 | 47.4 | 36.7 |

### SF best move type

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| best=capture | 6618 | 304 | 150 | 143 | 2.16 | 4.43 | 0.0193 | 33.3 | 70.9 |
| best=check | 2523 | 84 | 65 | 109 | 4.32 | 6.90 | 0.0283 | 58.6 | 46.7 |
| best=quiet | 25690 | 1560 | 864 | 660 | 2.57 | 5.93 | 0.0247 | 42.5 | 38.2 |

### Best move type x played type (blunder rate)
cells: blunders/moves (blunder %)

| | capture | castle | check (non-capture) | king move (quiet) | pawn push (quiet) | promotion | quiet piece move |
|---|---:|---:|---:|---:|---:|---:|---:|
| best=capture | 59/5413 (1.1) | 3/30 (10.0) | 17/176 (9.7) | 8/115 (7.0) | 13/226 (5.8) | 1/20 (5.0) | 42/638 (6.6) |
| best=check | 31/352 (8.8) | 0/15 (0.0) | 34/1639 (2.1) | 3/55 (5.5) | 8/122 (6.6) | 0/60 (0.0) | 33/280 (11.8) |
| best=quiet | 189/2000 (9.4) | 10/682 (1.5) | 83/1050 (7.9) | 64/4666 (1.4) | 58/6236 (0.9) | 6/125 (4.8) | 250/10931 (2.3) |

### Played piece

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bishop | 5063 | 374 | 179 | 149 | 2.94 | 6.48 | 0.0273 | 44.4 | 41.5 |
| king | 5954 | 196 | 88 | 96 | 1.61 | 3.09 | 0.0143 | 32.1 | 44.7 |
| knight | 5693 | 339 | 218 | 158 | 2.78 | 6.60 | 0.0256 | 40.1 | 47.5 |
| pawn | 8926 | 463 | 242 | 120 | 1.34 | 4.06 | 0.0179 | 28.8 | 50.6 |
| queen | 3649 | 232 | 142 | 177 | 4.85 | 8.74 | 0.0358 | 62.9 | 42.2 |
| rook | 5546 | 344 | 210 | 212 | 3.82 | 7.61 | 0.0315 | 59.4 | 38.8 |

## 5. Legal moves / DCM decision data

### By legal-move count

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01-03 | 2362 | 45 | 20 | 41 | 1.74 | 2.58 | 0.0115 | 27.6 | 65.2 |
| 04-10 | 2778 | 70 | 48 | 48 | 1.73 | 3.46 | 0.0156 | 39.4 | 40.2 |
| 11-20 | 3583 | 121 | 41 | 41 | 1.14 | 2.29 | 0.0133 | 31.0 | 39.6 |
| 21-35 | 13412 | 689 | 377 | 284 | 2.12 | 4.93 | 0.0219 | 36.8 | 47.3 |
| 36+ | 12696 | 1023 | 593 | 498 | 3.92 | 8.59 | 0.0332 | 53.6 | 41.5 |

### Played DCM's top policy move?

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n/a | 65 | 8 | 3 | 3 | 4.62 | 9.23 | 0.0327 | 67.7 | 52.3 |
| not top-1 | 875 | 40 | 16 | 10 | 1.14 | 2.97 | 0.0161 | 26.8 | 24.5 |
| top-1 | 33891 | 1900 | 1060 | 899 | 2.65 | 5.78 | 0.0241 | 42.3 | 45.5 |

### Sampling probability of chosen move (post-temperature chosenProbability)

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a <0.10 | 127 | 5 | 3 | 1 | 0.79 | 3.15 | 0.0176 | 26.4 | 18.9 |
| b 0.10-0.30 | 278 | 13 | 6 | 3 | 1.08 | 3.24 | 0.0171 | 29.3 | 32.4 |
| c 0.30-0.60 | 969 | 36 | 12 | 14 | 1.44 | 2.68 | 0.0126 | 20.3 | 47.5 |
| d 0.60-0.90 | 1490 | 60 | 33 | 28 | 1.88 | 4.09 | 0.0171 | 29.5 | 36.3 |
| e >=0.90 | 31902 | 1826 | 1022 | 863 | 2.71 | 5.91 | 0.0247 | 43.3 | 45.6 |
| n/a | 65 | 8 | 3 | 3 | 4.62 | 9.23 | 0.0327 | 67.7 | 52.3 |

### DCM's top-1 raw policy probability (policy sharpness)

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a <0.10 | 54 | 3 | 0 | 1 | 1.85 | 1.85 | 0.0262 | 56.9 | 11.1 |
| b 0.10-0.30 | 15263 | 1226 | 666 | 572 | 3.75 | 8.11 | 0.0330 | 57.1 | 27.5 |
| c 0.30-0.60 | 18382 | 703 | 405 | 330 | 1.80 | 4.00 | 0.0176 | 31.0 | 57.2 |
| d 0.60-0.90 | 429 | 7 | 4 | 6 | 1.40 | 2.33 | 0.0099 | 22.0 | 68.1 |
| e >=0.90 | 638 | 1 | 1 | 0 | 0.00 | 0.16 | 0.0012 | 3.2 | 99.7 |
| n/a | 65 | 8 | 3 | 3 | 4.62 | 9.23 | 0.0327 | 67.7 | 52.3 |

### Temperature

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 30519 | 1884 | 1063 | 895 | 2.93 | 6.42 | 0.0263 | 46.6 | 42.9 |
| 0.02000001 | 416 | 8 | 3 | 8 | 1.92 | 2.64 | 0.0135 | 16.0 | 56.2 |
| 0.040000007 | 429 | 13 | 5 | 4 | 0.93 | 2.10 | 0.0101 | 13.2 | 66.9 |
| 0.060000002 | 417 | 9 | 2 | 0 | 0.00 | 0.48 | 0.0078 | 9.1 | 56.4 |
| 0.080000006 | 429 | 8 | 1 | 1 | 0.23 | 0.47 | 0.0070 | 8.3 | 67.6 |
| 0.10000001 | 417 | 5 | 1 | 0 | 0.00 | 0.24 | 0.0076 | 8.5 | 54.4 |
| 0.120000005 | 432 | 5 | 0 | 1 | 0.23 | 0.23 | 0.0057 | 6.5 | 62.7 |
| 0.14 | 416 | 6 | 1 | 0 | 0.00 | 0.24 | 0.0085 | 9.2 | 46.9 |
| 0.16 | 435 | 2 | 0 | 0 | 0.00 | 0.00 | 0.0041 | 4.5 | 87.1 |
| 0.18 | 420 | 0 | 0 | 0 | 0.00 | 0.00 | 0.0029 | 3.2 | 38.8 |
| 0.2 | 436 | 0 | 0 | 0 | 0.00 | 0.00 | 0.0000 | 0.0 | 60.8 |

### Randomish flag

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| False | 34728 | 1939 | 1075 | 909 | 2.62 | 5.71 | 0.0239 | 41.9 | 45.0 |
| True | 38 | 1 | 1 | 0 | 0.00 | 2.63 | 0.0113 | 34.7 | 52.6 |

### DCM value (W+D/2) minus Stockfish ES before move

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a DCM <= SF-0.3 (pessimistic) | 219 | 8 | 4 | 63 | 28.77 | 30.59 | 0.1405 | 226.6 | 55.3 |
| b DCM SF-0.3..-0.1 | 2855 | 248 | 218 | 275 | 9.63 | 17.27 | 0.0576 | 91.0 | 50.5 |
| c within 0.1 | 28960 | 1432 | 689 | 468 | 1.62 | 4.00 | 0.0188 | 33.9 | 45.2 |
| d DCM SF+0.1..+0.3 | 2483 | 220 | 140 | 97 | 3.91 | 9.54 | 0.0339 | 58.8 | 35.9 |
| e DCM >= SF+0.3 (overoptimistic) | 249 | 32 | 25 | 6 | 2.41 | 12.45 | 0.0384 | 81.4 | 35.7 |

### DCM value calibration vs Stockfish ES (before move)

| DCM ES bucket | moves | mean DCM ES | mean SF ES | final score of those games |
|---|---:|---:|---:|---:|
| 0.0-0.1 | 3822 | 0.067 | 0.051 | 0.059 |
| 0.1-0.2 | 3035 | 0.141 | 0.117 | 0.095 |
| 0.2-0.3 | 1423 | 0.247 | 0.239 | 0.171 |
| 0.3-0.4 | 1300 | 0.351 | 0.348 | 0.194 |
| 0.4-0.5 | 4175 | 0.467 | 0.475 | 0.288 |
| 0.5-0.6 | 7629 | 0.540 | 0.555 | 0.366 |
| 0.6-0.7 | 3286 | 0.646 | 0.647 | 0.420 |
| 0.7-0.8 | 2307 | 0.749 | 0.753 | 0.506 |
| 0.8-0.9 | 2805 | 0.856 | 0.871 | 0.650 |
| 0.9-1.0 | 4983 | 0.947 | 0.951 | 0.835 |

## 6. Opponent / time control

### Opponent kind

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bot | 33834 | 1919 | 1068 | 906 | 2.68 | 5.83 | 0.0244 | 42.6 | 44.9 |
| human | 997 | 29 | 11 | 6 | 0.60 | 1.71 | 0.0092 | 18.7 | 48.9 |

### Opponent rating band

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bot 1200-1599 | 14174 | 794 | 441 | 389 | 2.74 | 5.86 | 0.0247 | 43.8 | 44.8 |
| bot 1600-1999 | 15153 | 935 | 514 | 440 | 2.90 | 6.30 | 0.0258 | 43.8 | 45.2 |
| bot 2000-2399 | 897 | 50 | 33 | 8 | 0.89 | 4.57 | 0.0188 | 33.2 | 43.1 |
| bot 2400+ | 1248 | 47 | 18 | 6 | 0.48 | 1.92 | 0.0110 | 22.3 | 44.2 |
| bot <1200 | 2362 | 93 | 62 | 63 | 2.67 | 5.29 | 0.0225 | 41.9 | 44.2 |
| human 1200-1599 | 715 | 23 | 10 | 4 | 0.56 | 1.96 | 0.0095 | 19.8 | 49.2 |
| human 2000-2399 | 57 | 0 | 0 | 0 | 0.00 | 0.00 | 0.0058 | 9.5 | 59.6 |
| human <1200 | 225 | 6 | 1 | 2 | 0.89 | 1.33 | 0.0091 | 17.7 | 45.3 |

### Speed

| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| blitz | 12791 | 691 | 371 | 363 | 2.84 | 5.74 | 0.0245 | 42.8 | 45.1 |
| bullet | 9492 | 578 | 293 | 241 | 2.54 | 5.63 | 0.0241 | 42.1 | 45.6 |
| classical | 4115 | 235 | 132 | 95 | 2.31 | 5.52 | 0.0227 | 39.8 | 44.9 |
| rapid | 8433 | 444 | 283 | 213 | 2.53 | 5.88 | 0.0236 | 41.4 | 44.3 |

### Results by opponent rating band (games)

| band | games | W | D | L | score % |
|---|---:|---:|---:|---:|---:|
| bot 1200-1599 | 328 | 134 | 73 | 121 | 52.0 |
| bot 1600-1999 | 364 | 44 | 63 | 257 | 20.7 |
| bot 2000-2399 | 20 | 1 | 3 | 16 | 12.5 |
| bot 2400+ | 22 | 1 | 0 | 21 | 4.5 |
| bot <1200 | 70 | 53 | 12 | 5 | 84.3 |
| human 1200-1599 | 42 | 40 | 1 | 0 | 98.8 |
| human 2000-2399 | 2 | 2 | 0 | 0 | 100.0 |
| human <1200 | 9 | 9 | 0 | 0 | 100.0 |

## Logistic regression: P(blunder) on joint features

Baseline: equal position (-1..+1), npm>=35, not in check, legal>10, top-1 played, bot opponent, non-capture, non-king.

| feature | odds ratio | 95% CI | z | n with feature |
|---|---:|---:|---:|---:|
| const | 0.02 | 0.02-0.03 | -55.3 | 34831 |
| inCheck | 0.53 | 0.31-0.91 | -2.3 | 2668 |
| npm<20 | 1.11 | 0.91-1.34 | 1.0 | 8838 |
| npm20-34 | 1.23 | 1.02-1.48 | 2.2 | 6124 |
| winning | 1.56 | 1.31-1.84 | 5.1 | 9805 |
| better | 1.45 | 1.19-1.77 | 3.7 | 4404 |
| worse | 1.20 | 0.90-1.61 | 1.2 | 1658 |
| losing | 0.02 | 0.01-0.04 | -10.2 | 8196 |
| legal<=10 | 3.53 | 2.15-5.80 | 5.0 | 5140 |
| not top-1 | 0.53 | 0.23-1.18 | -1.6 | 875 |
| chosenP<0.3 | 0.77 | 0.22-2.75 | -0.4 | 405 |
| human opp | 0.15 | 0.07-0.34 | -4.6 | 997 |
| played capture | 1.33 | 1.15-1.55 | 3.8 | 7783 |
| king move | 0.98 | 0.76-1.27 | -0.2 | 5954 |

## Lost games: first decisive error

Lost games: 420; with an identifiable decisive DCM error: 285; without one (gradual drift or lost from opening / opponent superior throughout): 135

**Phase (non-pawn material):** a >=50 opening/early mid: 128; b 35-49 middlegame: 88; c 20-34 late mid: 44; d 10-19 endgame: 23; f 0 pawn/K endgame: 2

**Move number:** 21-30: 115; 11-20: 111; 31-40: 31; 01-10: 17; 41-60: 10; 61+: 1

**In check:** False: 265; True: 20

**Eval state before:** 3 equal -1..+1: 123; 1 winning >=+3: 95; 2 better +1..+3: 63; 4 worse -3..-1: 4

**Played move type:** capture: 117; quiet piece move: 108; check (non-capture): 25; pawn push (quiet): 18; king move (quiet): 13; castle: 4

**Piece moved:** rook: 72; queen: 57; knight: 56; bishop: 51; pawn: 31; king: 18

**SF best type:** best=quiet: 213; best=capture: 50; best=check: 22

**Error kind (heuristic, from SF best reply):** positional/other: 52; allows capture of rook: 44; allows capture of knight: 40; allows capture of queen: 38; allows capture of bishop: 30; allows forced mate: 22; allows pawn capture: 19; allows check (SF reply): 17; missed a capture (SF best was capture): 16; missed own forced mate: 7

**Played DCM top-1?:** True: 283; False: 1; None: 1

**Chosen sampling prob:** e >=0.90: 273; d 0.60-0.90: 9; c 0.30-0.60: 2; n/a: 1

**Opponent kind:** bot: 285

**Speed:** blitz: 117; bullet: 80; rapid: 57; classical: 31

Share of decisive errors made while in check: 20/285 vs all moves 2668/34831

### Top decisive errors (largest ES drop, from equal-or-better positions)

| # | game | move | FEN (before) | played | SF best | eval before -> after (pawns, DCM POV) | in check | DCM p(chosen) | kind |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [vopNb85E](https://lichess.org/vopNb85E#61) | 31. | `3rkq2/1R2p3/2p1B2p/p1P1Q1p1/1p6/4B3/PPP2PPP/6K1 w - - 1 31` | Qc7 | Rb8 | M3 -> M-1 |  | 1 | allows forced mate |
| 2 | [n96vyjKb](https://lichess.org/n96vyjKb#45) | 23. | `2q1r1k1/rp1b4/1b2p1Pp/p2pP3/Pn3P2/B1PB1Nn1/3N3Q/R3K2R w KQ - 2 23` | Qxh6 | Bxb4 | +8.80 -> M-7 |  | 1.0 | allows forced mate |
| 3 | [gS0hhkW1](https://lichess.org/gS0hhkW1#41) | 21. | `r1bb1rk1/1p3p2/p1n1p2B/5p1Q/3PN3/q7/5PPP/2R1R1K1 w - - 0 21` | Re3 | Rc3 | +7.15 -> M-3 |  | 0.94 | allows forced mate |
| 4 | [ZWVZYb6F](https://lichess.org/ZWVZYb6F#128) | 64... | `5K2/4Q3/3q1k2/8/8/8/8/8 b - - 2 64` | Kf5 | Qxe7+ | M2 -> -6.18 | Y | 1.0 | missed own forced mate |
| 5 | [S1lbAVvO](https://lichess.org/S1lbAVvO#76) | 38... | `6k1/p4p2/7R/1p2B1p1/1b1pP3/5q1P/1P3P2/6K1 b - - 1 38` | d3 | f6 | +5.88 -> M-1 |  | 1 | allows forced mate |
| 6 | [QWEq1zuZ](https://lichess.org/QWEq1zuZ#70) | 35... | `4r1k1/5ppp/8/2p2b2/1n3n2/3P3q/1Q2B2N/R5RK b - - 7 35` | Rxe2 | g6 | +5.76 -> M-1 |  | 1 | allows forced mate |
| 7 | [jhQygeoS](https://lichess.org/jhQygeoS#51) | 26. | `5r1k/pp4pp/4Q3/5P2/6qP/P1P2bP1/5P2/R1B2RK1 w - - 3 26` | Re1 | Kh2 | +5.33 -> M-3 |  | 1 | allows forced mate |
| 8 | [OAae9s3T](https://lichess.org/OAae9s3T#56) | 28... | `8/p1Q2ppk/2p4p/4P3/5P1P/2q5/P1b1B3/2K2R2 b - - 3 28` | Qa1+ | Bd3+ | M3 -> -4.93 |  | 1 | missed own forced mate |
| 9 | [rBGiTk0d](https://lichess.org/rBGiTk0d#45) | 23. | `2r5/pp2Rp1p/1k1p4/5p2/3N4/8/PP3PPP/6K1 w - - 3 23` | Rxf7 | Re1 | +4.50 -> M-1 |  | 1.0 | allows forced mate |
| 10 | [FweNREUS](https://lichess.org/FweNREUS#61) | 31. | `r6Q/pb1pkr2/n1p1p3/1p2Bp2/3P2p1/2PB4/PP3PPP/R5K1 w - - 18 31` | Qb8 | Qh4+ | M12 -> -4.46 |  | 1 | missed own forced mate |
| 11 | [Jmwx2HpE](https://lichess.org/Jmwx2HpE#53) | 27. | `1r6/1p2p1k1/p3Rb1p/q2P1Q2/P1p5/2N4P/1P3PP1/6K1 w - - 0 27` | d6 | Ne4 | +6.45 -> -5.88 |  | 1 | allows capture of queen |
| 12 | [qe7N1MvG](https://lichess.org/qe7N1MvG#80) | 40... | `8/1p5p/6pP/p1kP1p2/P1Pp4/5K2/8/8 b - - 2 40` | Kxc4 | g5 | +6.76 -> -5.42 |  | 1 | positional/other |

## Conversion of winning positions

Games where DCM had >= +3 at some move: 566; won 265, drew 129, lost 172 (not converted: 301, 53.2%)

Games where DCM had >= +5 at some move: 466; won 260, drew 114, lost 92 (not converted: 206, 44.2%)

Final status of non-converted (>= +3) games: (0, 'mate'): 172; (0.5, 'draw'): 112; (0.5, 'stalemate'): 17

Non-converted games with a single move dropping >=+3 to <+1: 240 of 301 (rest: gradual drift / draw by stalemate/repetition with eval not crossing)

**Phase:** a >=50 opening/early mid: 70; c 20-34 late mid: 55; b 35-49 middlegame: 53; d 10-19 endgame: 47; e 1-9 light endgame: 12; f 0 pawn/K endgame: 3

**In check:** False: 228; True: 12

**Move type:** quiet piece move: 85; capture: 61; check (non-capture): 53; pawn push (quiet): 24; king move (quiet): 15; castle: 2

**Kind:** positional/other: 73; missed own forced mate: 36; allows capture of rook: 32; allows capture of queen: 25; allows capture of knight: 15; allows capture of bishop: 14; allows pawn capture: 13; missed a capture (SF best was capture): 13; allows forced mate: 13; allows check (SF reply): 6

**Piece:** rook: 64; queen: 58; knight: 37; pawn: 32; bishop: 30; king: 19

**Top-1:** True: 238; False: 2

DCM moves that stalemated the opponent: 17; of those from eval >= +3: 16

Terminal positions right after a DCM move: checkmate: 228; STALEMATE: 17; INSUFFICIENT_MATERIAL: 1

### Winning (>=+3) positions: blunder rate by material x in check
cells: blunders/moves (blunder %)

| | in check | not in check |
|---|---:|---:|
| a >=50 opening/early mid | 4/78 (5.1) | 123/2497 (4.9) |
| b 35-49 middlegame | 4/95 (4.2) | 84/1891 (4.4) |
| c 20-34 late mid | 7/99 (7.1) | 77/2096 (3.7) |
| d 10-19 endgame | 9/122 (7.4) | 74/2005 (3.7) |
| e 1-9 light endgame | 0/24 (0.0) | 24/842 (2.9) |
| f 0 pawn/K endgame | - | 4/56 (7.1) |

Drawn games that reached >= +5: 114; median DCM moves spent at >= +5 in them: 14.5
