# 2026-12-22 — Which signal says a move was good or bad?

**Status (2026-12-23):** the signal measurement and both training arms are done; the decision is the owner's (see "Both arms
finished"). Follow-up arms: `lambda09`, stopped by the owner at 510,463, and `lambda095`, finished
2026-12-24: ahead of R-mxrv on both measures, by little in games (section "lambda095 finished"). `ce-from-init`, plain cross-entropy from trainer step 0: at 100,000 steps
+96 pElo and +170 Elo against R-mxrv; **running on to 1,000,000 since 2026-12-25 00:17** (last section). Plan: `documentation/plans-active/MOVE_CREDIT_SIGNAL_PLAN.md`.

## Question

The policy loss pushes each played move up or down by `A = z − v`: the game's final result minus the value head's
estimate before the move. A good move in a lost game is pushed down. Does the change in the network's own value estimate
over the next few plies identify bad moves better than the final result does?

## Method

- **Moves:** 6,652 moves from the elite corpus `20260704-215145-op24Gp` (shards 8, 19, 30, 36), one random ply per game,
  games kept in proportion to their length as in the replay buffer.
- **Referee:** Stockfish dev-20260529-b1053e60, 20,000 nodes per search, one thread. A move's loss is the drop in win
  probability from the best move to the played one (`1 / (1 + exp(−0.00368208·cp))`). It measures; it never trains.
- **Signals:** for each network, `v = p_win − p_loss` for the position before the move and the next plies of the game.
- **Networks:** R-mxrv at 990,000 and at 500,000 (the planned fork point); R-k15 at 75,000 scored only on shards 30 and
  36, which it had not trained on.

## Result

| signal | R-mxrv 500,000 | R-mxrv 990,000 | R-k15 75,000, unseen games |
|---|---:|---:|---:|
| **Correlation with move quality** | | | |
| final result (now) | 0.095 | 0.094 | 0.098 |
| blend over 8 plies, λ 0.8 | 0.243 | 0.253 | 0.216 |
| **Push-down weight on real mistakes (loss ≥ 0.05)** | | | |
| final result (now) | 16.2% | 16.1% | 15.7% |
| blend over 8 plies, λ 0.8 | 27.6% | 29.5% | 28.4% |
| share of all moves that are mistakes | 11.8% | 11.8% | 10.8% |

All signals, intervals and weights: `results.md`.

## Limits

- It measures the signal, not whether training on it makes a stronger network.
- Elite-corpus games only: nothing here about self-play games or weaker players.
- About 70% of the push-down weight still lands on moves that lose less than 0.05.
- R-mxrv had already trained on these games; R-k15's column is the unseen check.
- A 20,000-node search is itself imperfect, so small losses are noisy.
- λ 0.5 to 0.9 are not separable from each other here (the intervals overlap).

## Reproduce

Needs Python with `chess` (python-chess), `~/bin/stockfish`, the corpus and the frozen build. About two minutes.

```bash
OUT=$(mktemp -d); M=~/Library/Application\ Support/DrewsChessMachine
python sample_and_referee.py --out $OUT          # 6652 moves, 54986 positions, loss>=.10: 348, >=.05: 783
"$M/FrozenBuilds/DCM-3215-c2df6864.app/Contents/MacOS/DrewsChessMachine" \
  --probe-model "$M/Models/20261201-mxrv-elite-unlik-latest-step500000.safetensors" \
  --probe-set-file $OUT/positions.json --probe-out $OUT/a.sum --probe-positions-out $OUT/a.jsonl
python3 score_signals.py --data $OUT --network "R-mxrv 500,000" $OUT/a.jsonl 8,19,30,36
```

Other networks: `20261201-mxrv-elite-unlik-latest-step990000`, and
`20261220-k15-1x15x15-128-rayfile-step0-latest-step75000` with shards `30,36`.
`moves.json.gz` holds the sampled moves with the referee's scores; `positions.json` is rebuilt by the first script.

## Training check and arms (phases 2 and 3)

The plan and the decision rule fixed in advance: `../../documentation/plans-active/MOVE_CREDIT_SIGNAL_PLAN.md`.
Every run here is an exact resume of R-mxrv's step-500,000 save, on R-mxrv's own batches, so R-mxrv's record is the control.

| run | credit | λ | policy loss weight | steps | result |
|---|---|---|---|---|---|
| `plumb` | value change | 1 | 1 | 500,000 → 501,000 | byte-identical to R-mxrv at 501,000 |
| `calib` | value change | 0.8 | 1 | 500,000 → 500,400 | mean weight per move 0.6749 (R-mxrv 0.8888) |
| `lambda08` | value change | 0.8 | 1.317 | 500,000 → 550,000 | **finished 2026-12-23 02:23:** +165 pElo on puzzles, −21 Elo in games against R-mxrv |
| `uniform` | plain cross-entropy | – | 0.889 | 500,000 → 550,000 | **finished 2026-12-23 14:54:** −21 pElo on puzzles, +55 Elo in games against R-mxrv |
| `lambda09` | value change | 0.9 | 1 (R-mxrv's own) | 500,000 → 550,000 | **stopped by the owner 2026-12-23 18:34 at 510,463** (clean save): +105 pElo on puzzles, −7 Elo (−9 to −6) in games against R-mxrv over its 10 checkpoints, 10,000 games each; `lambda08` over the same steps: +116, −34 |
| `lambda095` | value change | 0.95 | 1 (R-mxrv's own) | 500,000 → 550,000 | **finished 2026-12-24 05:34:** +105 pElo on puzzles, +5 Elo (+4 to +6) in games against R-mxrv, 10,000 games at every checkpoint. Differs from `lambda09` only in λ; over their 10 common checkpoints (501,000–510,000): −28 pElo and about +6 Elo (+3 to +8) against `lambda09` |
| `ce-from-init` | plain cross-entropy | – | 1 (R-mxrv's own) | 0 → 1,000,000 | from R-mxrv's saved untrained model. **100,000 reached 2026-12-25 00:13:** +96 pElo on puzzles, +170 Elo in games against R-mxrv over its 100 checkpoints; **running on to 1,000,000** (last section) |

```bash
X=experiments/20261222-move-credit-signal             # build: frozen-build.txt
DCM_ACCEPT_INEXACT=params $X/launch.sh plumb 1000
python3 $X/check_against_rmxrv.py <its session log> <its step-501000 checkpoint>
DCM_ACCEPT_INEXACT=params,move_credit $X/launch.sh calib 400
$X/run_arms.sh lambda08 uniform                       # both arms, scored on the large set as they go
```

### Early reading at 509,000: better at puzzles, worse at ordinary moves (2026-12-22)

- **Puzzles:** `lambda08` leads R-mxrv at all nine checkpoints, by 111 pElo on average on the large set and 117 on the wide set.
- **Ordinary positions:** 2,000 positions from held-out October 2026 games (`20261108-100629-lahw9i`), each network's first
  choice graded by Stockfish at depth 14, averaged over 501,000, 505,000 and 509,000, 95% interval over positions:

| | R-mxrv | lambda08 | difference |
|---|---|---|---|
| mean loss against Stockfish's best | 67.8 cp | 77.3 cp | +9.5 (4.6 to 14.2) |
| chose Stockfish's best | 45.7% | 44.0% | -1.7 points (-2.8 to -0.6) |
| loses 300 cp or more | 5.4% | 6.6% | +1.2 points (0.7 to 1.7) |
| first choice is a capture (Stockfish's: 20.3%) | 23.5% | 25.1% | +1.6 points (0.9 to 2.3) |

- It finds slightly more of the best moves that are captures (69.9% against 68.5%) and fewer that are quiet (37.4% against 39.9%).
- So puzzle pElo alone cannot decide phase 3: puzzles always have a winning tactic, ordinary positions mostly do not.

```bash
<DCM-3234> --freeze-checkpoint-list <probe lines of the steps> --checkpoint-list-out <list.json>       # one list per network
<DCM-3234> --stockfish-loss --checkpoint-list <list.json> --loss-steps 501000,505000,509000 --stockfish ~/bin/stockfish \
  --stockfish-cache <Insight/stockfish-cache> --loss-out <folder> --loss-corpus 20261108-100629-lahw9i
python3 compare_stockfish_loss.py <R-mxrv folder> <arm folder>      # the rows are kept in stockfish-loss/*.jsonl.gz
```

### Games at every checkpoint: lambda08 loses to R-mxrv through 509,000 (2026-12-22)

- Each checkpoint played 1,000 games against R-mxrv's checkpoint at the same step: 500 openings from held-out elite games,
  each twice with the colors swapped, both networks playing their first choice.
- `lambda08` scored below 50% at all nine checkpoints, 44.8% in all: -36 Elo (95% range -42 to -30, over the openings).
- This agrees with the Stockfish check above and not with the puzzles, where it leads by 111 pElo.
- Both networks play without temperature here, so this says nothing about play with sampled moves.

| step | puzzles: R-mxrv | lambda08 | difference | games: won / drawn / lost | score | Elo | 95% range |
|---|---|---|---|---|---|---|---|
| 501,000 | 1677 | 1785 | +109 | 342 / 222 / 436 | 45.3% | -33 | -53 to -13 |
| 502,000 | 1659 | 1778 | +118 | 354 / 240 / 406 | 47.4% | -18 | -36 to -1 |
| 503,000 | 1661 | 1770 | +109 | 306 / 204 / 490 | 40.8% | -65 | -84 to -45 |
| 504,000 | 1595 | 1758 | +163 | 339 / 243 / 418 | 46.1% | -28 | -46 to -9 |
| 505,000 | 1653 | 1728 | +76 | 339 / 204 / 457 | 44.1% | -41 | -60 to -23 |
| 506,000 | 1615 | 1669 | +54 | 308 / 241 / 451 | 42.9% | -50 | -69 to -31 |
| 507,000 | 1611 | 1709 | +97 | 307 / 213 / 480 | 41.3% | -61 | -80 to -42 |
| 508,000 | 1603 | 1742 | +139 | 379 / 229 / 392 | 49.4% | -5 | -23 to +14 |
| 509,000 | 1629 | 1764 | +135 | 364 / 194 / 442 | 46.1% | -27 | -46 to -8 |
| all 9 | | | +111 | 3038 / 1990 / 3972 | 44.8% | -36 | -42 to -30 |

Checks of the match itself, on the same build and openings:

- R-mxrv 509,000 against itself: 50.0%, 497 of 500 opening pairs exactly even.
- R-mxrv 509,000 against its own 1,000-step checkpoint: won 971, drew 29, lost 0 (98.6%); with the two swapped, 1.5%.
- R-mxrv 100,000 against 500,000: 24.1% (-199 Elo).

```bash
python3 play_matches.py lambda08 uniform --follow      # build: match-build.txt; one line per match in matches-<run>.jsonl
python3 match_table.py lambda08 501000 509000          # the table above
```

### lambda08 finished: far better at puzzles, slightly weaker in games (2026-12-23)

Over the 30 checkpoints that count (521,000 to 550,000), against R-mxrv at the same steps and on the same batches
(`[BATCH-HASH]` identical at every common line from 500,100 through 550,000):

| | R-mxrv | lambda08 | difference |
|---|---|---|---|
| large-set pElo, mean | 1628.9 | 1794.2 | **+165.4** (every checkpoint ahead, +103 to +212) |
| large-set first choice right | | | +7.8 points |
| 30,000 games | | 10,926 won / 6,335 drawn / 12,739 lost | **47.0%, −21 Elo** (95% range −25 to −17) |

- **The two measures disagree.** By the rule fixed in the plan, `lambda08` does not win: it leads on puzzles and loses in
  games, so the decision is the owner's, with `uniform`'s results beside it.
- **The gap in games did not close:** −30 Elo over 501,000–520,000, then −17, −18 and −28 over each following 10,000 steps.
  Its match score was below 50% at 47 of 50 checkpoints.
- **The puzzle lead does not predict the games:** across the 50 checkpoints the two correlate at 0.14.
- **Limits:** both networks play their first choice, from 500 openings of elite games, against one opponent. Nothing here
  about play with sampled moves, about other opponents, or about self-play training.

| step | puzzles: R-mxrv | lambda08 | difference | games: won / drawn / lost | score | Elo | 95% range |
|---|---|---|---|---|---|---|---|
| 521,000 | 1641 | 1829 | +189 | 345 / 248 / 407 | 46.9% | -22 | -40 to -3 |
| 522,000 | 1700 | 1835 | +135 | 387 / 194 / 419 | 48.4% | -11 | -31 to +9 |
| 523,000 | 1662 | 1822 | +160 | 363 / 210 / 427 | 46.8% | -22 | -41 to -3 |
| 524,000 | 1589 | 1758 | +170 | 385 / 181 / 434 | 47.5% | -17 | -37 to +3 |
| 525,000 | 1624 | 1773 | +149 | 350 / 242 / 408 | 47.1% | -20 | -38 to -2 |
| 526,000 | 1600 | 1719 | +120 | 353 / 217 / 430 | 46.2% | -27 | -45 to -8 |
| 527,000 | 1633 | 1757 | +124 | 411 / 165 / 424 | 49.4% | -5 | -24 to +15 |
| 528,000 | 1619 | 1765 | +145 | 372 / 217 / 411 | 48.0% | -14 | -32 to +5 |
| 529,000 | 1621 | 1779 | +158 | 367 / 198 / 435 | 46.6% | -24 | -42 to -5 |
| 530,000 | 1646 | 1816 | +170 | 377 / 224 / 399 | 48.9% | -8 | -27 to +12 |
| 531,000 | 1664 | 1840 | +176 | 393 / 220 / 387 | 50.3% | +2 | -17 to +21 |
| 532,000 | 1669 | 1839 | +170 | 355 / 212 / 433 | 46.1% | -27 | -46 to -8 |
| 533,000 | 1647 | 1823 | +176 | 391 / 231 / 378 | 50.6% | +5 | -15 to +24 |
| 534,000 | 1627 | 1838 | +212 | 387 / 179 / 434 | 47.6% | -16 | -36 to +3 |
| 535,000 | 1592 | 1748 | +157 | 325 / 220 / 455 | 43.5% | -45 | -65 to -26 |
| 536,000 | 1606 | 1767 | +161 | 354 / 236 / 410 | 47.2% | -19 | -38 to -1 |
| 537,000 | 1582 | 1685 | +103 | 379 / 178 / 443 | 46.8% | -22 | -42 to -2 |
| 538,000 | 1627 | 1829 | +202 | 325 / 242 / 433 | 44.6% | -38 | -57 to -18 |
| 539,000 | 1631 | 1796 | +165 | 394 / 200 / 406 | 49.4% | -4 | -23 to +15 |
| 540,000 | 1627 | 1818 | +192 | 382 / 202 / 416 | 48.3% | -12 | -31 to +7 |
| 541,000 | 1662 | 1835 | +174 | 382 / 220 / 398 | 49.2% | -6 | -25 to +14 |
| 542,000 | 1674 | 1846 | +172 | 379 / 200 / 421 | 47.9% | -15 | -33 to +4 |
| 543,000 | 1649 | 1804 | +155 | 398 / 197 / 405 | 49.6% | -2 | -21 to +17 |
| 544,000 | 1600 | 1809 | +209 | 355 / 221 / 424 | 46.6% | -24 | -43 to -5 |
| 545,000 | 1524 | 1736 | +212 | 348 / 193 / 459 | 44.5% | -39 | -58 to -20 |
| 546,000 | 1589 | 1726 | +136 | 320 / 232 / 448 | 43.6% | -45 | -64 to -26 |
| 547,000 | 1616 | 1779 | +163 | 381 / 188 / 431 | 47.5% | -17 | -37 to +2 |
| 548,000 | 1624 | 1824 | +200 | 296 / 196 / 508 | 39.4% | -75 | -94 to -56 |
| 549,000 | 1652 | 1810 | +158 | 343 / 241 / 416 | 46.4% | -25 | -44 to -6 |
| 550,000 | 1673 | 1821 | +149 | 329 / 231 / 440 | 44.5% | -39 | -58 to -19 |
| all 30 | | | +165 | 10926 / 6335 / 12739 | 47.0% | -21 | -25 to -17 |

**Why `uniform` started three hours late:** the battery pause of 2026-12-22 made zsh report status 145 for a trainer that
later finished cleanly, and `run_arms.sh` took it for a failure. It now reads the arm's own results instead.

### Both arms finished: plain cross-entropy is the strongest player, λ the best puzzle solver (2026-12-23)

All three networks start from R-mxrv's 500,000 save and train on the same batches (`uniform`'s batch hashes also equal
R-mxrv's at every 100 steps through 550,000; no GPU fault, no alarm). Judged checkpoints, 521,000 to 550,000:

| | R-mxrv | lambda08 | uniform |
|---|---|---|---|
| large-set pElo, mean of 30 | 1628.9 | 1794.2 (**+165.4**) | 1607.4 (**−21.5**) |
| large-set first choice right | 51.5% | 59.3% | 50.5% |
| large-set right move in the first five | 87.6% | 92.0% | 86.8% |
| large-set policy loss (NLL, lower is better) | 1.698 | 1.410 | 1.645 |
| 30,000 games against R-mxrv | | 47.0%, **−21 Elo** (−25 to −17) | 57.8%, **+55 Elo** (+52 to +58) |
| matches scored above 50% | | 2 of 30 | 30 of 30 |

**Played against each other** (`play_arms.py`, same openings, 30 matches): `uniform` won 14,705, drew 7,653, lost 7,642:
61.8%, **+83 Elo** (+79 to +87), above 50% in all 30.

**10,000 games at 550,000** (5,000 openings, `--match-games 10000`, 14 s each, `matches-step550000-10000games.jsonl`):

| | won / drawn / lost | score | Elo | 95% range |
|---|---|---|---|---|
| lambda08 against R-mxrv | 3,672 / 2,235 / 4,093 | 47.9% | −15 | −21 to −9 |
| uniform against R-mxrv | 4,308 / 3,073 / 2,619 | 58.4% | +59 | +53 to +65 |
| uniform against lambda08 | 4,590 / 2,551 / 2,859 | 58.7% | +61 | +55 to +67 |

**The same matches with sampled moves** (`play_tau_matches.py`, build 3245 with `--match-tau`, `matches-tau-step550000.jsonl`;
10,000 games each, both sides at the same temperature, counted from the end of the opening; Elo with its 95% range):

| temperature | uniform against R-mxrv | lambda08 against R-mxrv | uniform against lambda08 |
|---|---|---|---|
| first choice (table above) | +59 (+53 to +65) | −15 (−21 to −9) | +61 (+55 to +67) |
| 0.11 → 0.01, 0.02 per ply (Lichess bot) | +56 (+50 to +62) | −9 (−15 to −3) | +64 (+58 to +70) |
| 0.2 → 0.02, 0.02 per ply (self-play, without its noise) | +52 (+46 to +57) | −8 (−14 to −2) | +65 (+59 to +71) |
| flat 0.5 | **+203** (+196 to +210) | **+48** (+42 to +55) | **+139** (+132 to +146) |

- At the temperatures the project uses, the order is the same as with first-choice moves.
- At a flat 0.5, `lambda08` moves ahead of R-mxrv and `uniform`'s lead more than triples. A likely reason, not tested: the same
  temperature makes a spread-out policy play more of its weaker moves. Mean policy entropy on the training batches over
  521,000 to 550,000: R-mxrv 2.23, `lambda08` 2.11, `uniform` 1.79 nats, the same order as the gains.
- The first-choice match uniform against R-mxrv, repeated on build 3245, gave the same 4,308 / 3,073 / 2,619.

**Ordinary positions, graded by Stockfish** (`measure_late.sh`: 2,000 held-out positions, depth 14, mean of 525,000, 530,000,
… 550,000; differences from R-mxrv, 95% interval over positions):

| | R-mxrv | lambda08 | uniform |
|---|---|---|---|
| mean loss against Stockfish's best, each capped at 2,000 cp | 69.7 cp | +2.8 (−2.2 to +7.5) | **−10.8** (−15.9 to −6.0) |
| chose Stockfish's best | 45.7% | −1.8 points (−2.9 to −0.7) | +1.0 (+0.2 to +1.8) |
| loses 300 cp or more | 5.4% | +0.6 points (+0.2 to +1.1) | −0.8 (−1.2 to −0.4) |

**2,000 held-out elite games** (205,186 positions, `eval_heldout.jsonl`, same six checkpoints):

| | R-mxrv | lambda08 | uniform |
|---|---|---|---|
| loss on the win/draw/loss result | 0.949 | 0.968 | 0.946 |
| predicts the move played | 45.4% | 43.0% | 47.8% |
| policy loss (NLL) | 1.783 | 1.819 | 1.633 |

- **The plan's rule names no winner.** An arm had to lead on both puzzles (by 10 pElo or more) and games. `lambda08` leads only on
  puzzles, `uniform` only in games, so the owner decides.
- **Games and Stockfish agree with each other and not with the puzzles.** Large-set pElo did not rank these three networks by
  playing strength: the best puzzle solver is the weakest player. A likely reason: a puzzle almost always holds a winning tactic, and an
  ordinary position often does not.
- **Predicting the played move does not count for `uniform`:** that is exactly what it trains on.
- **Policy weight:** the loss weights were set to give equal mean weight per move at the start. `lambda08`'s then averaged
  0.82 over the judged steps against `uniform`'s 0.89, so it trained its policy about 7% more weakly. R-mxrv's build did not
  log its own.
- **Limits:** one seed, one architecture, a fork from a trained network. Games are first-choice moves from 500 elite openings.
  Before this loss becomes the default, the plan asks for one run from step 0. It says nothing about self-play, where plain
  cross-entropy would teach the network to copy itself.

| step | puzzles: R-mxrv | uniform | difference | games: won / drawn / lost | score | Elo | 95% range |
|---|---|---|---|---|---|---|---|
| 521,000 | 1641 | 1599 | -42 | 395 / 315 / 290 | 55.2% | +37 | +18 to +55 |
| 522,000 | 1700 | 1626 | -73 | 390 / 340 / 270 | 56.0% | +42 | +24 to +60 |
| 523,000 | 1662 | 1641 | -20 | 420 / 313 / 267 | 57.6% | +54 | +37 to +71 |
| 524,000 | 1589 | 1606 | +18 | 409 / 332 / 259 | 57.5% | +53 | +35 to +71 |
| 525,000 | 1624 | 1597 | -27 | 430 / 318 / 252 | 58.9% | +63 | +44 to +81 |
| 526,000 | 1600 | 1561 | -39 | 455 / 297 / 248 | 60.4% | +73 | +55 to +91 |
| 527,000 | 1633 | 1596 | -37 | 466 / 288 / 246 | 61.0% | +78 | +59 to +97 |
| 528,000 | 1619 | 1578 | -41 | 399 / 326 / 275 | 56.2% | +43 | +26 to +61 |
| 529,000 | 1621 | 1629 | +8 | 414 / 312 / 274 | 57.0% | +49 | +32 to +67 |
| 530,000 | 1646 | 1613 | -33 | 405 / 332 / 263 | 57.1% | +50 | +32 to +68 |
| 531,000 | 1664 | 1620 | -44 | 396 / 297 / 307 | 54.4% | +31 | +14 to +49 |
| 532,000 | 1669 | 1615 | -54 | 382 / 344 / 274 | 55.4% | +38 | +20 to +55 |
| 533,000 | 1647 | 1622 | -25 | 391 / 354 / 255 | 56.8% | +48 | +30 to +65 |
| 534,000 | 1627 | 1637 | +10 | 471 / 260 / 269 | 60.1% | +71 | +53 to +89 |
| 535,000 | 1592 | 1602 | +10 | 422 / 312 / 266 | 57.8% | +55 | +37 to +72 |
| 536,000 | 1606 | 1571 | -35 | 443 / 325 / 232 | 60.6% | +74 | +57 to +92 |
| 537,000 | 1582 | 1655 | +72 | 454 / 287 / 259 | 59.8% | +69 | +51 to +87 |
| 538,000 | 1627 | 1614 | -12 | 423 / 331 / 246 | 58.9% | +62 | +44 to +80 |
| 539,000 | 1631 | 1600 | -31 | 427 / 291 / 282 | 57.2% | +51 | +32 to +70 |
| 540,000 | 1627 | 1629 | +2 | 404 / 309 / 287 | 55.9% | +41 | +23 to +59 |
| 541,000 | 1662 | 1637 | -25 | 410 / 355 / 235 | 58.8% | +61 | +44 to +79 |
| 542,000 | 1674 | 1622 | -52 | 405 / 322 / 273 | 56.6% | +46 | +28 to +65 |
| 543,000 | 1649 | 1610 | -38 | 386 / 341 / 273 | 55.6% | +39 | +23 to +56 |
| 544,000 | 1600 | 1607 | +7 | 386 / 351 / 263 | 56.1% | +43 | +26 to +61 |
| 545,000 | 1524 | 1532 | +8 | 438 / 312 / 250 | 59.4% | +66 | +48 to +84 |
| 546,000 | 1589 | 1562 | -27 | 456 / 294 / 250 | 60.3% | +73 | +55 to +91 |
| 547,000 | 1616 | 1576 | -40 | 458 / 242 / 300 | 57.9% | +55 | +37 to +74 |
| 548,000 | 1624 | 1625 | +1 | 436 / 313 / 251 | 59.2% | +65 | +47 to +83 |
| 549,000 | 1652 | 1613 | -39 | 422 / 321 / 257 | 58.2% | +58 | +40 to +76 |
| 550,000 | 1673 | 1627 | -45 | 438 / 311 / 251 | 59.4% | +66 | +48 to +84 |
| all 30 | | | -21 | 12631 / 9445 / 7924 | 57.8% | +55 | +52 to +58 |

```bash
$X/run_arms.sh uniform                                 # the arm, scored as it goes
python3 match_table.py uniform 521000 550000           # the table above
python3 play_arms.py                                   # uniform against lambda08, about 4 minutes
./measure_late.sh <new folder> lambda08 uniform        # held-out loss and Stockfish grades, about 3 minutes
```

### lambda095 finished: ahead of R-mxrv on both measures, by little in games (2026-12-24)

λ = 0.95 with R-mxrv's own policy loss weight of 1. Same start and batches as the others (batch hashes equal at every common line
through 550,000); no GPU fault, no alarm. Judged checkpoints, 521,000 to 550,000, all against R-mxrv:

| | R-mxrv | lambda08 | lambda095 | uniform |
|---|---|---|---|---|
| large-set pElo, mean of 30 | 1628.9 | 1794.2 (+165.4) | 1733.9 (**+105.1**) | 1607.4 (−21.5) |
| large-set first choice right | 51.5% | 59.3% | 56.4% | 50.5% |
| large-set right move in the first five | 87.6% | 92.0% | 90.4% | 86.8% |
| large-set policy loss (NLL, lower is better) | 1.698 | 1.410 | 1.527 | 1.645 |
| games against R-mxrv, score | | 47.0% | 50.8% | 57.8% |
| games against R-mxrv, Elo | | −21 (−25 to −17) | **+5** (+4 to +6) | +55 (+52 to +58) |
| games per checkpoint | | 1,000 | 10,000 | 1,000 |
| checkpoints above 50% | | 2 of 30 | 24 of 30 | 30 of 30 |

- **By the plan's rule `lambda095` wins against R-mxrv:** it leads on puzzles by more than 10 pElo and its range in games lies above 0.
  It is the only arm that does.
- **The lead in games is small, and other checks do not show it:** Stockfish's grades are level (below), and so are the outside-engine
  ratings (`../20261223-engine-ladder/`, mean of 530,000, 540,000 and 550,000: −256 against R-mxrv's −256; `uniform` −198).
- **The range is about openings, not about training.** The same 5,000 openings are used at every checkpoint. Taking blocks of five
  checkpoints as the unit instead gives +2 to +9. How much a second training run would differ is not measured.
- **It grew during the run:** −2 Elo over 501,000–510,000, +1, then +6, +5 and +5 over each following 10,000 steps.
- **`uniform` remains the strongest player:** +51 Elo head to head at 550,000 (below).
- **Policy weight:** `lambda095` averaged 0.73 per move over the judged steps, `lambda08` 0.82 and `uniform` 0.89, so part of the
  difference between the λ arms can come from the weight.

**10,000 games at 550,000,** both sides at the same temperature (first choice: build 3240, `matches-step550000-10000games.jsonl`;
the rest: build 3245, `matches-tau-step550000.jsonl`; Elo with its 95% range):

| temperature | lambda095 against R-mxrv | uniform against lambda095 | lambda095 against lambda08 |
|---|---|---|---|
| first choice | +6 (0 to +11) | +51 (+45 to +56) | +12 (+6 to +18) |
| 0.11 → 0.01, 0.02 per ply (Lichess bot) | +10 (+4 to +16) | +50 (+44 to +56) | +16 (+9 to +22) |
| 0.2 → 0.02, 0.02 per ply (self-play, without its noise) | +7 (+1 to +13) | +50 (+44 to +56) | +11 (+5 to +18) |
| flat 0.5 | +36 (+30 to +43) | +156 (+149 to +163) | −7 (−13 to −1) |

**Ordinary positions, graded by Stockfish** (2,000 held-out positions, depth 14, mean of 525,000 … 550,000, 95% over positions):

| | R-mxrv | lambda095, difference |
|---|---|---|
| mean loss against Stockfish's best, each capped at 2,000 cp | 69.7 cp | +1.2 (−1.7 to +4.1) |
| chose Stockfish's best | 45.7% | −0.2 points (−0.9 to +0.5) |
| loses 300 cp or more | 5.4% | +0.3 points (0.0 to +0.6) |

**2,000 held-out elite games,** same six checkpoints: loss on the result 0.945 (R-mxrv 0.949), predicts the move played 44.8%
(45.4%), policy loss 1.784 (1.783). R-mxrv's repeat gave the same rows as on 2026-12-23.

| step | puzzles: R-mxrv | lambda095 | difference | games: won / drawn / lost | score | Elo | 95% range |
|---|---|---|---|---|---|---|---|
| 521,000 | 1641 | 1747 | +106 | 3905 / 2355 / 3740 | 50.8% | +6 | -0 to +12 |
| 522,000 | 1700 | 1788 | +88 | 4058 / 2216 / 3726 | 51.7% | +12 | +6 to +18 |
| 523,000 | 1662 | 1758 | +96 | 3963 / 2260 / 3777 | 50.9% | +6 | +1 to +12 |
| 524,000 | 1589 | 1700 | +111 | 4053 / 2201 / 3746 | 51.5% | +11 | +5 to +17 |
| 525,000 | 1624 | 1717 | +93 | 3765 / 2495 / 3740 | 50.1% | +1 | -5 to +7 |
| 526,000 | 1600 | 1694 | +95 | 3866 / 1978 / 4156 | 48.5% | -10 | -16 to -4 |
| 527,000 | 1633 | 1728 | +96 | 4231 / 1617 / 4152 | 50.4% | +3 | -3 to +9 |
| 528,000 | 1619 | 1710 | +91 | 4005 / 2271 / 3724 | 51.4% | +10 | +4 to +16 |
| 529,000 | 1621 | 1717 | +96 | 3963 / 2358 / 3679 | 51.4% | +10 | +4 to +16 |
| 530,000 | 1646 | 1752 | +106 | 4039 / 2213 / 3748 | 51.5% | +10 | +4 to +16 |
| 531,000 | 1664 | 1781 | +117 | 4086 / 2180 / 3734 | 51.8% | +12 | +6 to +18 |
| 532,000 | 1669 | 1772 | +103 | 3956 / 2270 / 3774 | 50.9% | +6 | +0 to +12 |
| 533,000 | 1647 | 1741 | +95 | 3925 / 2535 / 3540 | 51.9% | +13 | +8 to +19 |
| 534,000 | 1627 | 1770 | +143 | 4132 / 2029 / 3839 | 51.5% | +10 | +4 to +16 |
| 535,000 | 1592 | 1655 | +63 | 3894 / 2378 / 3728 | 50.8% | +6 | -0 to +12 |
| 536,000 | 1606 | 1747 | +142 | 3595 / 2477 / 3928 | 48.3% | -12 | -18 to -6 |
| 537,000 | 1582 | 1659 | +77 | 4184 / 1909 / 3907 | 51.4% | +10 | +4 to +16 |
| 538,000 | 1627 | 1731 | +105 | 3844 / 2198 / 3958 | 49.4% | -4 | -10 to +2 |
| 539,000 | 1631 | 1726 | +95 | 3974 / 2225 / 3801 | 50.9% | +6 | +0 to +12 |
| 540,000 | 1627 | 1753 | +126 | 3961 / 2255 / 3784 | 50.9% | +6 | +0 to +12 |
| 541,000 | 1662 | 1776 | +114 | 3977 / 2267 / 3756 | 51.1% | +8 | +2 to +14 |
| 542,000 | 1674 | 1782 | +109 | 3913 / 2154 / 3933 | 49.9% | -1 | -7 to +5 |
| 543,000 | 1649 | 1748 | +100 | 3857 / 2377 / 3766 | 50.5% | +3 | -3 to +9 |
| 544,000 | 1600 | 1727 | +126 | 3852 / 2532 / 3616 | 51.2% | +8 | +2 to +14 |
| 545,000 | 1524 | 1681 | +157 | 4034 / 2350 / 3616 | 52.1% | +15 | +9 to +20 |
| 546,000 | 1589 | 1670 | +81 | 4019 / 1994 / 3987 | 50.2% | +1 | -5 to +7 |
| 547,000 | 1616 | 1718 | +102 | 4106 / 2052 / 3842 | 51.3% | +9 | +3 to +15 |
| 548,000 | 1624 | 1736 | +112 | 3853 / 2208 / 3939 | 49.6% | -3 | -9 to +3 |
| 549,000 | 1652 | 1754 | +102 | 3905 / 2190 / 3905 | 50.0% | -0 | -6 to +6 |
| 550,000 | 1673 | 1777 | +104 | 3895 / 2369 / 3736 | 50.8% | +6 | -0 to +11 |
| all 30 | | | +105 | 118810 / 66913 / 114277 | 50.8% | +5 | +4 to +6 |

```bash
$X/run_arms.sh lambda095                               # the arm, scored as it goes
python3 play_matches.py --games 10000 lambda095 --follow
python3 match_table.py lambda095 521000 550000         # the table above
./measure_late.sh <new folder> lambda095
python3 play_tau_matches.py DCM-3245-87a823ab --pairs lambda095-vs-rmxrv,uniform-vs-lambda095,lambda095-vs-lambda08 \
  --levels flat0.5,bot0.11,selfplay0.2
```

### Plain cross-entropy from R-mxrv's untrained start (100,000 reached 2026-12-25, running on to 1,000,000)

- **Question:** does plain cross-entropy also beat R-mxrv's loss when it trains from step 0? The arms above all started from a trained network. The plan (section 7) asks for this before a loss becomes the default for corpus replay.
- **Owner, 2026-12-24:** "yes but start from mxrv's init".
- **Start:** the saved untrained model R-mxrv started from, `20261201-041023-20261201-3-MxRV-manual.safetensors` (weights hash `b9aa0b9816a2`, the one in R-mxrv's own log).
- **Same as R-mxrv:** run seed (7039237889981393104), corpus, learning-rate cycle and every parameter except `policy_move_credit` = 2. The `[BATCH-HASH]` lines equal R-mxrv's at all 1,000 logged steps through 100,000.
- **Policy loss weight 1, not the 0.889 of `uniform`:** 0.889 matched R-mxrv's mean weight at step 501,000 and says nothing about step 0, and the owner asked for no such factor on 2026-12-23. The policy loss may therefore weigh somewhat more than in R-mxrv; R-mxrv's early mean weight was not logged.
- **Control:** R-mxrv's own checkpoints at 1,000 to 100,000, all scored on the large puzzle set (1,404.9 pElo at 100,000).
- **Judged:** puzzles at every checkpoint, and games against R-mxrv at the same step.
- **Build:** DCM-3234 (R-mxrv: DCM-2701). Build 3234 reproduced R-mxrv's 499,000 and 500,000 checkpoints when resumed from 498,000.

```bash
python3 make_parameters.py ce-from-init 2 0.8 1.0
nohup ./run_ce_from_init.sh </dev/null > run_ce_from_init.log 2>&1 &          # 0 to 100,000
python3 play_matches.py ce-from-init                                          # 1,000 games per checkpoint
python3 match_table.py ce-from-init 1000 100000                               # the table below
nohup ./run_ce_from_init_seg1.sh </dev/null > run_ce_from_init_seg1.log 2>&1 &  # 100,000 to 1,000,000
```

**Result at 100,000 steps** (finished 2026-12-25 00:13, `step_limit_reached`, no GPU faults, no health alarms). Plain cross-entropy is ahead
of R-mxrv on puzzles and in games at every one of the 100 checkpoints:

| steps | pElo: R-mxrv | ce-from-init | difference | NLL: R-mxrv | ce-from-init | difference | games: won / drawn / lost | score | Elo | 95% range |
|---|---|---|---|---|---|---|---|---|---|---|
| 1,000–20,000 | 1,028.1 | 1,105.7 | +77.6 | 2.932 | 2.747 | -0.186 | 8833 / 9852 / 1315 | 68.8% | +137 | +134 to +141 |
| 21,000–40,000 | 1,202.6 | 1,290.3 | +87.8 | 2.416 | 2.270 | -0.147 | 11729 / 6589 / 1682 | 75.1% | +192 | +188 to +196 |
| 41,000–60,000 | 1,285.1 | 1,387.9 | +102.8 | 2.250 | 2.062 | -0.188 | 11875 / 5982 / 2143 | 74.3% | +185 | +181 to +189 |
| 61,000–80,000 | 1,326.3 | 1,434.4 | +108.2 | 2.167 | 1.978 | -0.188 | 11695 / 5911 / 2394 | 73.3% | +175 | +171 to +179 |
| 81,000–100,000 | 1,369.6 | 1,475.0 | +105.4 | 2.093 | 1.898 | -0.195 | 11403 / 5958 / 2639 | 71.9% | +163 | +159 to +168 |
| 1,000–100,000 | 1,242.3 | 1,338.7 | +96.4 | 2.372 | 2.191 | -0.181 | 55535 / 34292 / 10173 | 72.7% | +170 | +168 to +172 |

- **Both measures agree here.** In the fork from 500,000 (`uniform`), plain cross-entropy was 21 pElo behind on puzzles and 55 Elo ahead in games.
- **The lead in games was largest at 21,000–40,000 and has shrunk since,** from +192 to +163 Elo. Whether it goes on shrinking is what the rest of
  the run shows. The puzzle lead has not shrunk.
- **10,000 games at 75,000** (5,000 openings, same build) agree with the 1,000-game match there: 74.2% (6,060 / 2,713 / 1,227), +183 Elo
  (+177 to +189), against 73.6% and +178.
- **Against R-mxrv's last checkpoint, 1,000,000:** the 99,000 checkpoint scored 37.7% over 1,000 games (214 / 325 / 461), −88 Elo (−106 to −70).
- **No judged window was fixed in advance,** so all 100 checkpoints are reported. The 95% range is over the 500 openings, not over training runs:
  one seed, one architecture.
- **Not only the loss may differ:** the policy loss can weigh somewhat more than in R-mxrv (above), and the build is newer.

**Continued (owner, 2026-12-25: "keep this training run going to 1 million"):** segment 1 is an exact resume of the 100,000 save, started
2026-12-25 00:17. R-mxrv's own record to 1,000,000 is the control.

| step | puzzles: R-mxrv | ce-from-init | difference | games: won / drawn / lost | score | Elo | 95% range |
|---|---|---|---|---|---|---|---|
| 1,000 | 663 | 762 | +99 | 154 / 841 / 5 | 57.5% | +52 | +44 to +60 |
| 2,000 | 768 | 881 | +113 | 312 / 667 / 21 | 64.5% | +104 | +92 to +116 |
| 3,000 | 846 | 931 | +86 | 368 / 615 / 17 | 67.5% | +127 | +115 to +140 |
| 4,000 | 910 | 972 | +62 | 344 / 609 / 47 | 64.8% | +106 | +93 to +120 |
| 5,000 | 935 | 1000 | +65 | 414 / 525 / 61 | 67.7% | +128 | +114 to +143 |
| 6,000 | 1002 | 1073 | +71 | 309 / 624 / 67 | 62.1% | +86 | +73 to +99 |
| 7,000 | 1008 | 1105 | +97 | 436 / 509 / 55 | 69.0% | +139 | +125 to +154 |
| 8,000 | 1072 | 1140 | +67 | 414 / 505 / 81 | 66.6% | +120 | +105 to +136 |
| 9,000 | 1079 | 1147 | +68 | 429 / 488 / 83 | 67.3% | +125 | +111 to +141 |
| 10,000 | 1084 | 1173 | +89 | 492 / 420 / 88 | 70.2% | +149 | +133 to +165 |
| 11,000 | 1095 | 1173 | +78 | 453 / 466 / 81 | 68.6% | +136 | +120 to +152 |
| 12,000 | 1094 | 1172 | +78 | 450 / 458 / 92 | 67.9% | +130 | +114 to +147 |
| 13,000 | 1108 | 1169 | +61 | 472 / 474 / 54 | 70.9% | +155 | +140 to +170 |
| 14,000 | 1074 | 1133 | +59 | 464 / 463 / 73 | 69.5% | +143 | +128 to +160 |
| 15,000 | 1055 | 1172 | +117 | 505 / 417 / 78 | 71.4% | +159 | +142 to +176 |
| 16,000 | 1146 | 1176 | +30 | 576 / 364 / 60 | 75.8% | +198 | +181 to +217 |
| 17,000 | 1130 | 1203 | +74 | 567 / 349 / 84 | 74.2% | +183 | +165 to +202 |
| 18,000 | 1169 | 1250 | +81 | 551 / 350 / 99 | 72.6% | +169 | +152 to +188 |
| 19,000 | 1163 | 1239 | +76 | 570 / 353 / 77 | 74.7% | +188 | +170 to +206 |
| 20,000 | 1161 | 1243 | +82 | 553 / 355 / 92 | 73.0% | +173 | +156 to +192 |
| 21,000 | 1185 | 1252 | +67 | 548 / 367 / 85 | 73.2% | +174 | +157 to +192 |
| 22,000 | 1198 | 1270 | +71 | 550 / 363 / 87 | 73.2% | +174 | +157 to +192 |
| 23,000 | 1181 | 1256 | +76 | 528 / 378 / 94 | 71.7% | +161 | +145 to +179 |
| 24,000 | 1145 | 1239 | +94 | 611 / 326 / 63 | 77.4% | +214 | +196 to +233 |
| 25,000 | 1214 | 1238 | +24 | 616 / 312 / 72 | 77.2% | +212 | +193 to +231 |
| 26,000 | 1178 | 1179 | +1 | 567 / 346 / 87 | 74.0% | +182 | +164 to +200 |
| 27,000 | 1135 | 1243 | +108 | 574 / 350 / 76 | 74.9% | +190 | +172 to +209 |
| 28,000 | 1193 | 1295 | +102 | 577 / 341 / 82 | 74.8% | +189 | +170 to +208 |
| 29,000 | 1177 | 1303 | +126 | 597 / 322 / 81 | 75.8% | +198 | +180 to +218 |
| 30,000 | 1198 | 1316 | +118 | 561 / 363 / 76 | 74.2% | +184 | +167 to +202 |
| 31,000 | 1227 | 1314 | +87 | 557 / 338 / 105 | 72.6% | +169 | +150 to +189 |
| 32,000 | 1218 | 1320 | +102 | 616 / 298 / 86 | 76.5% | +205 | +186 to +225 |
| 33,000 | 1240 | 1340 | +100 | 599 / 334 / 67 | 76.6% | +206 | +188 to +225 |
| 34,000 | 1215 | 1288 | +73 | 585 / 337 / 78 | 75.3% | +194 | +176 to +214 |
| 35,000 | 1213 | 1315 | +102 | 600 / 320 / 80 | 76.0% | +200 | +182 to +219 |
| 36,000 | 1158 | 1284 | +126 | 628 / 303 / 69 | 78.0% | +219 | +200 to +240 |
| 37,000 | 1215 | 1324 | +110 | 600 / 319 / 81 | 75.9% | +200 | +182 to +218 |
| 38,000 | 1225 | 1333 | +108 | 601 / 297 / 102 | 75.0% | +190 | +171 to +211 |
| 39,000 | 1262 | 1354 | +92 | 616 / 278 / 106 | 75.5% | +196 | +176 to +216 |
| 40,000 | 1275 | 1344 | +70 | 598 / 297 / 105 | 74.7% | +188 | +169 to +207 |
| 41,000 | 1279 | 1368 | +89 | 590 / 336 / 74 | 75.8% | +198 | +180 to +218 |
| 42,000 | 1270 | 1360 | +90 | 589 / 314 / 97 | 74.6% | +187 | +168 to +207 |
| 43,000 | 1276 | 1381 | +105 | 567 / 335 / 98 | 73.5% | +177 | +159 to +195 |
| 44,000 | 1226 | 1312 | +86 | 622 / 290 / 88 | 76.7% | +207 | +188 to +227 |
| 45,000 | 1246 | 1391 | +144 | 601 / 286 / 113 | 74.4% | +185 | +166 to +205 |
| 46,000 | 1182 | 1328 | +146 | 581 / 323 / 96 | 74.2% | +184 | +165 to +204 |
| 47,000 | 1266 | 1324 | +58 | 572 / 319 / 109 | 73.2% | +174 | +156 to +193 |
| 48,000 | 1291 | 1413 | +122 | 609 / 279 / 112 | 74.9% | +189 | +171 to +209 |
| 49,000 | 1293 | 1398 | +105 | 603 / 287 / 110 | 74.7% | +188 | +169 to +207 |
| 50,000 | 1265 | 1384 | +119 | 602 / 279 / 119 | 74.2% | +183 | +165 to +203 |
| 51,000 | 1303 | 1404 | +102 | 601 / 308 / 91 | 75.5% | +196 | +177 to +215 |
| 52,000 | 1302 | 1394 | +92 | 590 / 296 / 114 | 73.8% | +180 | +161 to +200 |
| 53,000 | 1322 | 1401 | +79 | 599 / 298 / 103 | 74.8% | +189 | +170 to +209 |
| 54,000 | 1320 | 1404 | +84 | 595 / 287 / 118 | 73.9% | +180 | +162 to +199 |
| 55,000 | 1265 | 1396 | +131 | 567 / 321 / 112 | 72.8% | +171 | +152 to +190 |
| 56,000 | 1318 | 1426 | +107 | 588 / 315 / 97 | 74.6% | +187 | +169 to +206 |
| 57,000 | 1293 | 1361 | +67 | 623 / 275 / 102 | 76.0% | +201 | +181 to +222 |
| 58,000 | 1331 | 1468 | +137 | 611 / 266 / 123 | 74.4% | +185 | +166 to +206 |
| 59,000 | 1316 | 1422 | +106 | 567 / 286 / 147 | 71.0% | +156 | +137 to +175 |
| 60,000 | 1338 | 1423 | +85 | 598 / 282 / 120 | 73.9% | +181 | +162 to +200 |
| 61,000 | 1312 | 1442 | +130 | 585 / 289 / 126 | 73.0% | +172 | +154 to +192 |
| 62,000 | 1339 | 1432 | +94 | 587 / 302 / 111 | 73.8% | +180 | +162 to +199 |
| 63,000 | 1350 | 1471 | +121 | 562 / 318 / 120 | 72.1% | +165 | +147 to +183 |
| 64,000 | 1327 | 1409 | +82 | 585 / 291 / 124 | 73.0% | +173 | +154 to +193 |
| 65,000 | 1262 | 1405 | +143 | 603 / 295 / 102 | 75.0% | +191 | +173 to +211 |
| 66,000 | 1253 | 1354 | +102 | 630 / 277 / 93 | 76.8% | +208 | +190 to +228 |
| 67,000 | 1349 | 1358 | +8 | 630 / 252 / 118 | 75.6% | +196 | +176 to +218 |
| 68,000 | 1314 | 1443 | +129 | 580 / 331 / 89 | 74.6% | +187 | +169 to +205 |
| 69,000 | 1329 | 1443 | +114 | 563 / 297 / 140 | 71.2% | +157 | +138 to +176 |
| 70,000 | 1359 | 1442 | +83 | 591 / 285 / 124 | 73.4% | +176 | +158 to +195 |
| 71,000 | 1333 | 1450 | +117 | 559 / 301 / 140 | 71.0% | +155 | +137 to +174 |
| 72,000 | 1340 | 1456 | +115 | 585 / 291 / 124 | 73.0% | +173 | +155 to +192 |
| 73,000 | 1352 | 1486 | +134 | 583 / 299 / 118 | 73.2% | +175 | +156 to +195 |
| 74,000 | 1301 | 1444 | +144 | 565 / 327 / 108 | 72.9% | +171 | +153 to +190 |
| 75,000 | 1293 | 1429 | +135 | 597 / 277 / 126 | 73.6% | +178 | +159 to +198 |
| 76,000 | 1317 | 1431 | +114 | 576 / 308 / 116 | 73.0% | +173 | +154 to +192 |
| 77,000 | 1309 | 1390 | +81 | 602 / 285 / 113 | 74.5% | +186 | +168 to +205 |
| 78,000 | 1355 | 1464 | +110 | 547 / 317 / 136 | 70.5% | +152 | +133 to +171 |
| 79,000 | 1366 | 1463 | +97 | 585 / 290 / 125 | 73.0% | +173 | +154 to +192 |
| 80,000 | 1366 | 1477 | +111 | 580 / 279 / 141 | 72.0% | +164 | +145 to +184 |
| 81,000 | 1372 | 1459 | +87 | 525 / 318 / 157 | 68.4% | +134 | +116 to +153 |
| 82,000 | 1369 | 1474 | +105 | 561 / 298 / 141 | 71.0% | +156 | +137 to +175 |
| 83,000 | 1367 | 1477 | +110 | 593 / 284 / 123 | 73.5% | +177 | +158 to +197 |
| 84,000 | 1393 | 1452 | +59 | 587 / 313 / 100 | 74.4% | +185 | +167 to +204 |
| 85,000 | 1309 | 1414 | +106 | 623 / 250 / 127 | 74.8% | +189 | +170 to +210 |
| 86,000 | 1345 | 1466 | +121 | 551 / 354 / 95 | 72.8% | +171 | +154 to +189 |
| 87,000 | 1305 | 1428 | +123 | 569 / 273 / 158 | 70.5% | +152 | +132 to +173 |
| 88,000 | 1317 | 1448 | +132 | 564 / 296 / 140 | 71.2% | +157 | +138 to +177 |
| 89,000 | 1381 | 1488 | +107 | 582 / 301 / 117 | 73.2% | +175 | +155 to +196 |
| 90,000 | 1407 | 1466 | +60 | 566 / 291 / 143 | 71.2% | +157 | +139 to +176 |
| 91,000 | 1396 | 1473 | +77 | 562 / 287 / 151 | 70.5% | +152 | +133 to +172 |
| 92,000 | 1410 | 1498 | +88 | 563 / 313 / 124 | 72.0% | +164 | +146 to +183 |
| 93,000 | 1411 | 1505 | +94 | 575 / 275 / 150 | 71.2% | +158 | +139 to +178 |
| 94,000 | 1367 | 1514 | +147 | 562 / 309 / 129 | 71.7% | +161 | +142 to +181 |
| 95,000 | 1383 | 1491 | +108 | 560 / 288 / 152 | 70.4% | +151 | +132 to +170 |
| 96,000 | 1385 | 1470 | +84 | 613 / 272 / 115 | 74.9% | +190 | +170 to +211 |
| 97,000 | 1254 | 1473 | +220 | 591 / 301 / 108 | 74.2% | +183 | +165 to +202 |
| 98,000 | 1429 | 1506 | +77 | 574 / 292 / 134 | 72.0% | +164 | +144 to +185 |
| 99,000 | 1389 | 1477 | +88 | 539 / 325 / 136 | 70.2% | +148 | +131 to +167 |
| 100,000 | 1405 | 1521 | +116 | 543 / 318 / 139 | 70.2% | +149 | +131 to +167 |
| all 100 | | | +96 | 55535 / 34292 / 10173 | 72.7% | +170 | +168 to +172 |
