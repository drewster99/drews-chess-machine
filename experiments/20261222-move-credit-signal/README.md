# 2026-12-22 — Which signal says a move was good or bad?

**Status (2026-12-23):** the signal measurement and both training arms are done; the decision is the owner's (see "Both arms
finished"). Follow-up arms: `lambda09`, stopped by the owner at 510,463, and `lambda095`, finished
2026-12-24: ahead of R-mxrv on both measures, by little in games (section "lambda095 finished"). `ce-from-init`, plain cross-entropy from trainer step 0: at 100,000 steps
+96 pElo and +170 Elo against R-mxrv; **finished at 1,000,000 on 2027-01-02 00:46 EST**: +93 Elo over the last 100,000 steps, level on puzzle rating, better on NLL (last section). Plan: `documentation/plans-active/MOVE_CREDIT_SIGNAL_PLAN.md`.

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

### Plain cross-entropy from R-mxrv's untrained start (100,000 reached 2026-12-25, 1,000,000 on 2027-01-02)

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
python3 match_table.py ce-from-init 1000 100000                               # the 1,000-game table below
python3 play_matches.py --games 10000 --apart ce-from-init                    # 10,000 games per checkpoint, own ledger
python3 match_table.py ce-from-init 1000 202000 --games 10000                 # the 10,000-game table at the end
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
  the run shows. The puzzle lead had not shrunk by 100,000; after that it did (10,000-game matches, below).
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

**10,000 games per checkpoint, steps 1,000–202,000** (owner, 2026-12-25; 5,000 held-out openings, each twice with colors swapped, same match
build and settings as the 1,000-game matches; ledger `matches-ce-from-init-10000games.jsonl`). Plain cross-entropy wins at all 202 checkpoints,
and its lead is shrinking on both measures:

| steps | pElo: R-mxrv | ce-from-init | difference | NLL: R-mxrv | ce-from-init | difference | games: won / drawn / lost | score | Elo | 95% range |
|---|---|---|---|---|---|---|---|---|---|---|
| 1,000–20,000 | 1,028.1 | 1,105.7 | +77.6 | 2.932 | 2.747 | -0.186 | 87733 / 99275 / 12992 | 68.7% | +136 | +135 to +138 |
| 21,000–40,000 | 1,202.6 | 1,290.3 | +87.8 | 2.416 | 2.270 | -0.147 | 116753 / 66546 / 16701 | 75.0% | +191 | +190 to +192 |
| 41,000–60,000 | 1,285.1 | 1,387.9 | +102.8 | 2.250 | 2.062 | -0.188 | 119080 / 59373 / 21547 | 74.4% | +185 | +184 to +187 |
| 61,000–80,000 | 1,326.3 | 1,434.4 | +108.2 | 2.167 | 1.978 | -0.188 | 117689 / 58237 / 24074 | 73.4% | +176 | +175 to +178 |
| 81,000–100,000 | 1,369.6 | 1,475.0 | +105.4 | 2.093 | 1.898 | -0.195 | 115720 / 57972 / 26308 | 72.4% | +167 | +166 to +169 |
| 101,000–120,000 | 1,413.7 | 1,507.0 | +93.3 | 2.023 | 1.841 | -0.181 | 114581 / 56744 / 28675 | 71.5% | +160 | +158 to +161 |
| 121,000–140,000 | 1,443.6 | 1,510.7 | +67.1 | 1.974 | 1.833 | -0.140 | 112630 / 57544 / 29826 | 70.7% | +153 | +152 to +154 |
| 141,000–160,000 | 1,470.5 | 1,531.7 | +61.2 | 1.932 | 1.791 | -0.142 | 111246 / 57299 / 31455 | 69.9% | +147 | +145 to +148 |
| 161,000–180,000 | 1,499.5 | 1,556.6 | +57.1 | 1.881 | 1.737 | -0.143 | 108921 / 56921 / 34158 | 68.7% | +136 | +135 to +138 |
| 181,000–200,000 | 1,513.7 | 1,552.3 | +38.6 | 1.858 | 1.750 | -0.109 | 108883 / 56647 / 34470 | 68.6% | +136 | +134 to +137 |
| 201,000–202,000 | 1,552.9 | 1,587.6 | +34.7 | 1.799 | 1.684 | -0.116 | 10392 / 5719 / 3889 | 66.3% | +117 | +113 to +121 |
| 1,000–202,000 | 1,357.2 | 1,436.7 | +79.5 | 2.149 | 1.988 | -0.161 | 1123628 / 632277 / 264095 | 71.3% | +158 | +157 to +158 |

- **Range over single checkpoints:** lowest +52 Elo (1,000), highest +221 (36,000); from 101,000 on, lowest +114 (201,000), highest +198 (117,000).
- **Puzzles:** cross-entropy is behind at three of the 202 checkpoints, by at most 9 pElo (136,000, 185,000, 198,000), and won the games there too.
- **The 1,000-game matches were not misleading:** over the 100 checkpoints played at both lengths the 10,000-game Elo differs by +0.7 on average,
  with a standard deviation of 8.4.
- **The ranges are over openings, not training runs,** as above: one seed, one architecture.
- **Later checkpoints** are played as they are saved, into the same ledger.

| step | puzzles: R-mxrv | ce-from-init | difference | games: won / drawn / lost | score | Elo | 95% range |
|---|---|---|---|---|---|---|---|
| 1,000 | 663 | 762 | +99 | 1578 / 8316 / 106 | 57.4% | +52 | +49 to +54 |
| 2,000 | 768 | 881 | +113 | 3100 / 6754 / 146 | 64.8% | +106 | +102 to +109 |
| 3,000 | 846 | 931 | +86 | 3336 / 6460 / 204 | 65.7% | +113 | +109 to +116 |
| 4,000 | 910 | 972 | +62 | 3463 / 6068 / 469 | 65.0% | +107 | +103 to +111 |
| 5,000 | 935 | 1000 | +65 | 4143 / 5235 / 622 | 67.6% | +128 | +123 to +132 |
| 6,000 | 1002 | 1073 | +71 | 3058 / 6320 / 622 | 62.2% | +86 | +82 to +90 |
| 7,000 | 1008 | 1105 | +97 | 4146 / 5191 / 663 | 67.4% | +126 | +122 to +131 |
| 8,000 | 1072 | 1140 | +67 | 4280 / 4919 / 801 | 67.4% | +126 | +121 to +131 |
| 9,000 | 1079 | 1147 | +68 | 4435 / 4802 / 763 | 68.4% | +134 | +129 to +139 |
| 10,000 | 1084 | 1173 | +89 | 4685 / 4410 / 905 | 68.9% | +138 | +133 to +143 |
| 11,000 | 1095 | 1173 | +78 | 4606 / 4620 / 774 | 69.2% | +140 | +135 to +145 |
| 12,000 | 1094 | 1172 | +78 | 4499 / 4686 / 815 | 68.4% | +134 | +129 to +139 |
| 13,000 | 1108 | 1169 | +61 | 4766 / 4582 / 652 | 70.6% | +152 | +147 to +157 |
| 14,000 | 1074 | 1133 | +59 | 4735 / 4550 / 715 | 70.1% | +148 | +143 to +153 |
| 15,000 | 1055 | 1172 | +117 | 5187 / 4159 / 654 | 72.7% | +170 | +165 to +175 |
| 16,000 | 1146 | 1176 | +30 | 5540 / 3737 / 723 | 74.1% | +182 | +177 to +188 |
| 17,000 | 1130 | 1203 | +74 | 5540 / 3658 / 802 | 73.7% | +179 | +173 to +185 |
| 18,000 | 1169 | 1250 | +81 | 5463 / 3703 / 834 | 73.1% | +174 | +169 to +180 |
| 19,000 | 1163 | 1239 | +76 | 5741 / 3429 / 830 | 74.6% | +187 | +181 to +193 |
| 20,000 | 1161 | 1243 | +82 | 5432 / 3676 / 892 | 72.7% | +170 | +165 to +176 |
| 21,000 | 1185 | 1252 | +67 | 5539 / 3594 / 867 | 73.4% | +176 | +170 to +182 |
| 22,000 | 1198 | 1270 | +71 | 5411 / 3762 / 827 | 72.9% | +172 | +167 to +178 |
| 23,000 | 1181 | 1256 | +76 | 5311 / 3738 / 951 | 71.8% | +162 | +157 to +168 |
| 24,000 | 1145 | 1239 | +94 | 5909 / 3355 / 736 | 75.9% | +199 | +193 to +205 |
| 25,000 | 1214 | 1238 | +24 | 6036 / 3271 / 693 | 76.7% | +207 | +201 to +213 |
| 26,000 | 1178 | 1179 | +1 | 5759 / 3450 / 791 | 74.8% | +189 | +184 to +195 |
| 27,000 | 1135 | 1243 | +108 | 5739 / 3509 / 752 | 74.9% | +190 | +185 to +196 |
| 28,000 | 1193 | 1295 | +102 | 5738 / 3398 / 864 | 74.4% | +185 | +179 to +191 |
| 29,000 | 1177 | 1303 | +126 | 5980 / 3224 / 796 | 75.9% | +199 | +194 to +206 |
| 30,000 | 1198 | 1316 | +118 | 5641 / 3521 / 838 | 74.0% | +182 | +176 to +188 |
| 31,000 | 1227 | 1314 | +87 | 5743 / 3299 / 958 | 73.9% | +181 | +175 to +187 |
| 32,000 | 1218 | 1320 | +102 | 5986 / 3199 / 815 | 75.9% | +199 | +193 to +205 |
| 33,000 | 1240 | 1340 | +100 | 5962 / 3223 / 815 | 75.7% | +198 | +192 to +204 |
| 34,000 | 1215 | 1288 | +73 | 5705 / 3476 / 819 | 74.4% | +186 | +180 to +191 |
| 35,000 | 1213 | 1315 | +102 | 6051 / 3262 / 687 | 76.8% | +208 | +202 to +214 |
| 36,000 | 1158 | 1284 | +126 | 6334 / 2956 / 710 | 78.1% | +221 | +215 to +227 |
| 37,000 | 1215 | 1324 | +110 | 6052 / 3140 / 808 | 76.2% | +202 | +196 to +208 |
| 38,000 | 1225 | 1333 | +108 | 5912 / 3143 / 945 | 74.8% | +189 | +183 to +195 |
| 39,000 | 1262 | 1354 | +92 | 6011 / 2952 / 1037 | 74.9% | +190 | +184 to +196 |
| 40,000 | 1275 | 1344 | +70 | 5934 / 3074 / 992 | 74.7% | +188 | +182 to +194 |
| 41,000 | 1279 | 1368 | +89 | 5921 / 3146 / 933 | 74.9% | +190 | +184 to +196 |
| 42,000 | 1270 | 1360 | +90 | 6124 / 2925 / 951 | 75.9% | +199 | +193 to +205 |
| 43,000 | 1276 | 1381 | +105 | 5981 / 3078 / 941 | 75.2% | +193 | +187 to +199 |
| 44,000 | 1226 | 1312 | +86 | 5918 / 3119 / 963 | 74.8% | +189 | +183 to +195 |
| 45,000 | 1246 | 1391 | +144 | 5965 / 2996 / 1039 | 74.6% | +187 | +181 to +194 |
| 46,000 | 1182 | 1328 | +146 | 5977 / 3153 / 870 | 75.5% | +196 | +190 to +202 |
| 47,000 | 1266 | 1324 | +58 | 5818 / 3152 / 1030 | 73.9% | +181 | +175 to +187 |
| 48,000 | 1291 | 1413 | +122 | 5975 / 2974 / 1051 | 74.6% | +187 | +181 to +193 |
| 49,000 | 1293 | 1398 | +105 | 5877 / 3025 / 1098 | 73.9% | +181 | +175 to +187 |
| 50,000 | 1265 | 1384 | +119 | 6221 / 2690 / 1089 | 75.7% | +197 | +191 to +203 |
| 51,000 | 1303 | 1404 | +102 | 5876 / 3025 / 1099 | 73.9% | +181 | +175 to +187 |
| 52,000 | 1302 | 1394 | +92 | 5822 / 3035 / 1143 | 73.4% | +176 | +170 to +182 |
| 53,000 | 1322 | 1401 | +79 | 6064 / 2859 / 1077 | 74.9% | +190 | +184 to +196 |
| 54,000 | 1320 | 1404 | +84 | 5888 / 2944 / 1168 | 73.6% | +178 | +172 to +184 |
| 55,000 | 1265 | 1396 | +131 | 5797 / 3023 / 1180 | 73.1% | +174 | +168 to +180 |
| 56,000 | 1318 | 1426 | +107 | 5838 / 3121 / 1041 | 74.0% | +182 | +176 to +188 |
| 57,000 | 1293 | 1361 | +67 | 6260 / 2594 / 1146 | 75.6% | +196 | +190 to +203 |
| 58,000 | 1331 | 1468 | +137 | 5899 / 2870 / 1231 | 73.3% | +176 | +170 to +182 |
| 59,000 | 1316 | 1422 | +106 | 5848 / 2818 / 1334 | 72.6% | +169 | +163 to +175 |
| 60,000 | 1338 | 1423 | +85 | 6011 / 2826 / 1163 | 74.2% | +184 | +178 to +190 |
| 61,000 | 1312 | 1442 | +130 | 5812 / 2953 / 1235 | 72.9% | +172 | +166 to +178 |
| 62,000 | 1339 | 1432 | +94 | 5972 / 2840 / 1188 | 73.9% | +181 | +175 to +187 |
| 63,000 | 1350 | 1471 | +121 | 5779 / 3067 / 1154 | 73.1% | +174 | +168 to +180 |
| 64,000 | 1327 | 1409 | +82 | 5837 / 2920 / 1243 | 73.0% | +173 | +166 to +179 |
| 65,000 | 1262 | 1405 | +143 | 5930 / 2932 / 1138 | 74.0% | +181 | +175 to +187 |
| 66,000 | 1253 | 1354 | +102 | 6115 / 2819 / 1066 | 75.2% | +193 | +187 to +199 |
| 67,000 | 1349 | 1358 | +8 | 6288 / 2563 / 1149 | 75.7% | +197 | +191 to +204 |
| 68,000 | 1314 | 1443 | +129 | 5995 / 2900 / 1105 | 74.5% | +186 | +180 to +192 |
| 69,000 | 1329 | 1443 | +114 | 5685 / 3089 / 1226 | 72.3% | +167 | +161 to +173 |
| 70,000 | 1359 | 1442 | +83 | 5775 / 3004 / 1221 | 72.8% | +171 | +165 to +177 |
| 71,000 | 1333 | 1450 | +117 | 5789 / 2935 / 1276 | 72.6% | +169 | +163 to +175 |
| 72,000 | 1340 | 1456 | +115 | 5818 / 2860 / 1322 | 72.5% | +168 | +162 to +174 |
| 73,000 | 1352 | 1486 | +134 | 5728 / 2986 / 1286 | 72.2% | +166 | +160 to +172 |
| 74,000 | 1301 | 1444 | +144 | 5736 / 3174 / 1090 | 73.2% | +175 | +169 to +181 |
| 75,000 | 1293 | 1429 | +135 | 6060 / 2713 / 1227 | 74.2% | +183 | +177 to +189 |
| 76,000 | 1317 | 1431 | +114 | 5893 / 3029 / 1078 | 74.1% | +182 | +176 to +188 |
| 77,000 | 1309 | 1390 | +81 | 6049 / 2826 / 1125 | 74.6% | +187 | +181 to +194 |
| 78,000 | 1355 | 1464 | +110 | 5822 / 2930 / 1248 | 72.9% | +172 | +166 to +178 |
| 79,000 | 1366 | 1463 | +97 | 5865 / 2868 / 1267 | 73.0% | +173 | +167 to +179 |
| 80,000 | 1366 | 1477 | +111 | 5741 / 2829 / 1430 | 71.6% | +160 | +154 to +166 |
| 81,000 | 1372 | 1459 | +87 | 5716 / 2891 / 1393 | 71.6% | +161 | +155 to +167 |
| 82,000 | 1369 | 1474 | +105 | 5668 / 2998 / 1334 | 71.7% | +161 | +155 to +167 |
| 83,000 | 1367 | 1477 | +110 | 5871 / 2877 / 1252 | 73.1% | +174 | +168 to +180 |
| 84,000 | 1393 | 1452 | +59 | 6079 / 2754 / 1167 | 74.6% | +187 | +181 to +193 |
| 85,000 | 1309 | 1414 | +106 | 5988 / 2758 / 1254 | 73.7% | +179 | +173 to +185 |
| 86,000 | 1345 | 1466 | +121 | 5716 / 3304 / 980 | 73.7% | +179 | +173 to +185 |
| 87,000 | 1305 | 1428 | +123 | 5753 / 2801 / 1446 | 71.5% | +160 | +154 to +166 |
| 88,000 | 1317 | 1448 | +132 | 5793 / 2936 / 1271 | 72.6% | +169 | +163 to +175 |
| 89,000 | 1381 | 1488 | +107 | 5774 / 2847 / 1379 | 72.0% | +164 | +158 to +170 |
| 90,000 | 1407 | 1466 | +60 | 5620 / 2979 / 1401 | 71.1% | +156 | +150 to +162 |
| 91,000 | 1396 | 1473 | +77 | 5666 / 2856 / 1478 | 70.9% | +155 | +149 to +161 |
| 92,000 | 1410 | 1498 | +88 | 5559 / 3061 / 1380 | 70.9% | +155 | +149 to +161 |
| 93,000 | 1411 | 1505 | +94 | 5672 / 2904 / 1424 | 71.2% | +158 | +152 to +164 |
| 94,000 | 1367 | 1514 | +147 | 5728 / 2820 / 1452 | 71.4% | +159 | +153 to +165 |
| 95,000 | 1383 | 1491 | +108 | 5624 / 3042 / 1334 | 71.5% | +159 | +153 to +165 |
| 96,000 | 1385 | 1470 | +84 | 6093 / 2714 / 1193 | 74.5% | +186 | +180 to +193 |
| 97,000 | 1254 | 1473 | +220 | 6213 / 2736 / 1051 | 75.8% | +198 | +192 to +205 |
| 98,000 | 1429 | 1506 | +77 | 5924 / 2726 / 1350 | 72.9% | +172 | +165 to +178 |
| 99,000 | 1389 | 1477 | +88 | 5660 / 2985 / 1355 | 71.5% | +160 | +154 to +166 |
| 100,000 | 1405 | 1521 | +116 | 5603 / 2983 / 1414 | 70.9% | +155 | +149 to +161 |
| 101,000 | 1417 | 1512 | +95 | 5702 / 3012 / 1286 | 72.1% | +165 | +159 to +171 |
| 102,000 | 1403 | 1516 | +113 | 5479 / 3183 / 1338 | 70.7% | +153 | +147 to +159 |
| 103,000 | 1391 | 1501 | +111 | 5758 / 2851 / 1391 | 71.8% | +163 | +157 to +169 |
| 104,000 | 1391 | 1517 | +126 | 5386 / 3199 / 1415 | 69.9% | +146 | +140 to +152 |
| 105,000 | 1355 | 1444 | +89 | 6273 / 2461 / 1266 | 75.0% | +191 | +185 to +198 |
| 106,000 | 1414 | 1498 | +85 | 6147 / 2459 / 1394 | 73.8% | +180 | +173 to +186 |
| 107,000 | 1416 | 1474 | +58 | 6092 / 2534 / 1374 | 73.6% | +178 | +172 to +184 |
| 108,000 | 1370 | 1543 | +174 | 5403 / 3223 / 1374 | 70.1% | +148 | +143 to +154 |
| 109,000 | 1431 | 1495 | +64 | 5395 / 3110 / 1495 | 69.5% | +143 | +137 to +149 |
| 110,000 | 1452 | 1506 | +54 | 5661 / 2762 / 1577 | 70.4% | +151 | +145 to +157 |
| 111,000 | 1437 | 1511 | +74 | 5659 / 2803 / 1538 | 70.6% | +152 | +146 to +158 |
| 112,000 | 1446 | 1522 | +75 | 5666 / 2823 / 1511 | 70.8% | +154 | +148 to +160 |
| 113,000 | 1414 | 1497 | +82 | 5603 / 3112 / 1285 | 71.6% | +161 | +155 to +167 |
| 114,000 | 1428 | 1533 | +105 | 5644 / 2846 / 1510 | 70.7% | +153 | +147 to +159 |
| 115,000 | 1368 | 1470 | +102 | 5544 / 3040 / 1416 | 70.6% | +153 | +147 to +158 |
| 116,000 | 1359 | 1538 | +179 | 6027 / 2560 / 1413 | 73.1% | +173 | +167 to +180 |
| 117,000 | 1472 | 1474 | +2 | 6377 / 2395 / 1228 | 75.7% | +198 | +191 to +204 |
| 118,000 | 1408 | 1526 | +118 | 5707 / 2670 / 1623 | 70.4% | +151 | +145 to +157 |
| 119,000 | 1441 | 1529 | +88 | 5646 / 2679 / 1675 | 69.9% | +146 | +140 to +152 |
| 120,000 | 1461 | 1534 | +73 | 5412 / 3022 / 1566 | 69.2% | +141 | +135 to +147 |
| 121,000 | 1460 | 1515 | +56 | 5522 / 2893 / 1585 | 69.7% | +145 | +139 to +151 |
| 122,000 | 1461 | 1524 | +63 | 5569 / 2965 / 1466 | 70.5% | +151 | +145 to +158 |
| 123,000 | 1422 | 1511 | +89 | 5490 / 3115 / 1395 | 70.5% | +151 | +145 to +157 |
| 124,000 | 1449 | 1519 | +70 | 5792 / 2621 / 1587 | 71.0% | +156 | +150 to +162 |
| 125,000 | 1375 | 1509 | +134 | 5561 / 3085 / 1354 | 71.0% | +156 | +150 to +162 |
| 126,000 | 1413 | 1426 | +13 | 5946 / 2545 / 1509 | 72.2% | +166 | +159 to +172 |
| 127,000 | 1414 | 1455 | +41 | 5731 / 2789 / 1480 | 71.3% | +158 | +152 to +164 |
| 128,000 | 1425 | 1527 | +102 | 5551 / 2975 / 1474 | 70.4% | +150 | +144 to +156 |
| 129,000 | 1456 | 1544 | +88 | 5632 / 2779 / 1589 | 70.2% | +149 | +143 to +155 |
| 130,000 | 1447 | 1522 | +75 | 5526 / 3004 / 1470 | 70.3% | +150 | +144 to +156 |
| 131,000 | 1462 | 1527 | +64 | 5533 / 2859 / 1608 | 69.6% | +144 | +138 to +150 |
| 132,000 | 1480 | 1543 | +63 | 5543 / 2862 / 1595 | 69.7% | +145 | +139 to +151 |
| 133,000 | 1458 | 1521 | +63 | 5684 / 2711 / 1605 | 70.4% | +150 | +144 to +157 |
| 134,000 | 1458 | 1539 | +80 | 5478 / 2900 / 1622 | 69.3% | +141 | +135 to +147 |
| 135,000 | 1439 | 1506 | +67 | 5786 / 2751 / 1463 | 71.6% | +161 | +155 to +167 |
| 136,000 | 1502 | 1500 | -2 | 5704 / 3053 / 1243 | 72.3% | +167 | +161 to +173 |
| 137,000 | 1436 | 1459 | +23 | 5991 / 2630 / 1379 | 73.1% | +173 | +167 to +180 |
| 138,000 | 1430 | 1506 | +76 | 5676 / 3018 / 1306 | 71.9% | +163 | +157 to +169 |
| 139,000 | 1432 | 1523 | +91 | 5421 / 3007 / 1572 | 69.2% | +141 | +135 to +147 |
| 140,000 | 1451 | 1538 | +87 | 5494 / 2982 / 1524 | 69.8% | +146 | +140 to +152 |
| 141,000 | 1516 | 1584 | +68 | 5542 / 2873 / 1585 | 69.8% | +145 | +139 to +152 |
| 142,000 | 1449 | 1553 | +104 | 5499 / 2888 / 1613 | 69.4% | +143 | +137 to +148 |
| 143,000 | 1446 | 1522 | +76 | 5494 / 3079 / 1427 | 70.3% | +150 | +144 to +156 |
| 144,000 | 1454 | 1512 | +58 | 5734 / 2635 / 1631 | 70.5% | +151 | +145 to +158 |
| 145,000 | 1436 | 1479 | +44 | 5942 / 2607 / 1451 | 72.5% | +168 | +162 to +174 |
| 146,000 | 1481 | 1504 | +23 | 5678 / 2992 / 1330 | 71.7% | +162 | +156 to +168 |
| 147,000 | 1421 | 1532 | +111 | 5736 / 2863 / 1401 | 71.7% | +161 | +155 to +167 |
| 148,000 | 1480 | 1516 | +36 | 5643 / 2906 / 1451 | 71.0% | +155 | +149 to +161 |
| 149,000 | 1490 | 1545 | +55 | 5300 / 3255 / 1445 | 69.3% | +141 | +135 to +147 |
| 150,000 | 1491 | 1551 | +60 | 5461 / 2806 / 1733 | 68.6% | +136 | +130 to +142 |
| 151,000 | 1480 | 1555 | +75 | 5442 / 2882 / 1676 | 68.8% | +138 | +132 to +144 |
| 152,000 | 1496 | 1576 | +80 | 5291 / 3125 / 1584 | 68.5% | +135 | +129 to +141 |
| 153,000 | 1507 | 1557 | +50 | 5397 / 2939 / 1664 | 68.7% | +136 | +130 to +142 |
| 154,000 | 1460 | 1515 | +55 | 5544 / 2881 / 1575 | 69.8% | +146 | +140 to +152 |
| 155,000 | 1403 | 1458 | +55 | 5740 / 2751 / 1509 | 71.2% | +157 | +151 to +163 |
| 156,000 | 1437 | 1465 | +28 | 5696 / 2701 / 1603 | 70.5% | +151 | +145 to +157 |
| 157,000 | 1473 | 1532 | +59 | 5690 / 2706 / 1604 | 70.4% | +151 | +145 to +157 |
| 158,000 | 1489 | 1556 | +67 | 5571 / 2706 / 1723 | 69.2% | +141 | +135 to +147 |
| 159,000 | 1502 | 1561 | +58 | 5470 / 2901 / 1629 | 69.2% | +141 | +135 to +147 |
| 160,000 | 1497 | 1561 | +64 | 5376 / 2803 / 1821 | 67.8% | +129 | +123 to +135 |
| 161,000 | 1498 | 1552 | +54 | 5425 / 2723 / 1852 | 67.9% | +130 | +124 to +136 |
| 162,000 | 1520 | 1553 | +33 | 5437 / 2801 / 1762 | 68.4% | +134 | +128 to +140 |
| 163,000 | 1511 | 1560 | +49 | 5284 / 2976 / 1740 | 67.7% | +129 | +123 to +135 |
| 164,000 | 1480 | 1539 | +58 | 5498 / 2744 / 1758 | 68.7% | +137 | +131 to +143 |
| 165,000 | 1418 | 1488 | +70 | 5560 / 2871 / 1569 | 70.0% | +147 | +141 to +153 |
| 166,000 | 1374 | 1591 | +217 | 5241 / 3403 / 1356 | 69.4% | +142 | +137 to +148 |
| 167,000 | 1418 | 1569 | +151 | 5637 / 2716 / 1647 | 70.0% | +147 | +141 to +153 |
| 168,000 | 1531 | 1576 | +45 | 5402 / 2920 / 1678 | 68.6% | +136 | +130 to +142 |
| 169,000 | 1532 | 1544 | +12 | 5337 / 2838 / 1825 | 67.6% | +127 | +122 to +133 |
| 170,000 | 1546 | 1585 | +39 | 5364 / 2764 / 1872 | 67.5% | +127 | +121 to +133 |
| 171,000 | 1546 | 1548 | +2 | 5363 / 3007 / 1630 | 68.7% | +136 | +130 to +142 |
| 172,000 | 1523 | 1568 | +46 | 5536 / 2718 / 1746 | 69.0% | +139 | +133 to +145 |
| 173,000 | 1517 | 1570 | +53 | 5343 / 2732 / 1925 | 67.1% | +124 | +118 to +130 |
| 174,000 | 1511 | 1539 | +28 | 5364 / 2922 / 1714 | 68.2% | +133 | +127 to +139 |
| 175,000 | 1501 | 1553 | +52 | 5706 / 2633 / 1661 | 70.2% | +149 | +143 to +155 |
| 176,000 | 1487 | 1552 | +65 | 5758 / 2823 / 1419 | 71.7% | +161 | +155 to +168 |
| 177,000 | 1494 | 1565 | +72 | 5313 / 3013 / 1674 | 68.2% | +133 | +127 to +138 |
| 178,000 | 1527 | 1547 | +20 | 5617 / 2651 / 1732 | 69.4% | +142 | +136 to +149 |
| 179,000 | 1520 | 1542 | +22 | 5498 / 2668 / 1834 | 68.3% | +134 | +127 to +140 |
| 180,000 | 1537 | 1591 | +54 | 5238 / 2998 / 1764 | 67.4% | +126 | +120 to +132 |
| 181,000 | 1505 | 1562 | +57 | 5503 / 2729 / 1768 | 68.7% | +136 | +130 to +142 |
| 182,000 | 1539 | 1554 | +15 | 5330 / 2826 / 1844 | 67.4% | +126 | +121 to +132 |
| 183,000 | 1494 | 1567 | +73 | 5413 / 2893 / 1694 | 68.6% | +136 | +130 to +142 |
| 184,000 | 1547 | 1548 | +1 | 5278 / 3100 / 1622 | 68.3% | +133 | +127 to +139 |
| 185,000 | 1480 | 1470 | -9 | 5469 / 2829 / 1702 | 68.8% | +138 | +132 to +144 |
| 186,000 | 1484 | 1568 | +84 | 5730 / 2863 / 1407 | 71.6% | +161 | +155 to +167 |
| 187,000 | 1485 | 1526 | +41 | 5651 / 2834 / 1515 | 70.7% | +153 | +147 to +159 |
| 188,000 | 1504 | 1531 | +27 | 5505 / 2678 / 1817 | 68.4% | +134 | +129 to +141 |
| 189,000 | 1520 | 1590 | +70 | 5377 / 2930 / 1693 | 68.4% | +134 | +128 to +140 |
| 190,000 | 1537 | 1575 | +38 | 5399 / 2814 / 1787 | 68.1% | +131 | +125 to +138 |
| 191,000 | 1527 | 1571 | +43 | 5283 / 2958 / 1759 | 67.6% | +128 | +122 to +134 |
| 192,000 | 1518 | 1590 | +72 | 5157 / 3005 / 1838 | 66.6% | +120 | +114 to +126 |
| 193,000 | 1544 | 1571 | +27 | 5231 / 2960 / 1809 | 67.1% | +124 | +118 to +130 |
| 194,000 | 1494 | 1539 | +45 | 5418 / 2832 / 1750 | 68.3% | +134 | +128 to +140 |
| 195,000 | 1475 | 1492 | +16 | 5740 / 2571 / 1689 | 70.3% | +149 | +143 to +156 |
| 196,000 | 1506 | 1511 | +4 | 5713 / 2716 / 1571 | 70.7% | +153 | +147 to +159 |
| 197,000 | 1486 | 1567 | +82 | 5438 / 2866 / 1696 | 68.7% | +137 | +131 to +143 |
| 198,000 | 1548 | 1541 | -7 | 5547 / 2696 / 1757 | 69.0% | +139 | +133 to +145 |
| 199,000 | 1524 | 1583 | +59 | 5214 / 2870 / 1916 | 66.5% | +119 | +113 to +125 |
| 200,000 | 1557 | 1591 | +33 | 5487 / 2677 / 1836 | 68.3% | +133 | +127 to +139 |
| 201,000 | 1544 | 1585 | +41 | 5081 / 3000 / 1919 | 65.8% | +114 | +108 to +120 |
| 202,000 | 1562 | 1590 | +28 | 5311 / 2719 / 1970 | 66.7% | +121 | +115 to +127 |
| all 202 | | | +79 | 1123628 / 632277 / 264095 | 71.3% | +158 | +157 to +158 |

**Steps 1,000–704,000, 10,000 games per checkpoint** (updated 2026-12-30; every checkpoint played and scored; per-checkpoint rows:
`python3 match_table.py ce-from-init --games 10000`):

| steps | pElo: R-mxrv | ce-from-init | difference | NLL: R-mxrv | ce-from-init | difference | games: won / drawn / lost | score | Elo | 95% range |
|---|---|---|---|---|---|---|---|---|---|---|
| 1,000–50,000 | 1,144.1 | 1,231.6 | +87.5 | 2.599 | 2.427 | -0.172 | 264263 / 196079 / 39658 | 72.5% | +168 | +167 to +169 |
| 51,000–100,000 | 1,340.5 | 1,445.8 | +105.3 | 2.144 | 1.954 | -0.190 | 292712 / 145324 / 61964 | 73.1% | +173 | +173 to +174 |
| 101,000–150,000 | 1,436.2 | 1,513.0 | +76.8 | 1.986 | 1.829 | -0.157 | 283240 / 143192 / 73568 | 71.0% | +155 | +154 to +156 |
| 151,000–200,000 | 1,500.2 | 1,550.2 | +50.1 | 1.881 | 1.751 | -0.129 | 273021 / 141963 / 85016 | 68.8% | +137 | +136 to +138 |
| 201,000–250,000 | 1,529.9 | 1,573.0 | +43.1 | 1.837 | 1.711 | -0.126 | 266641 / 144569 / 88790 | 67.8% | +129 | +128 to +130 |
| 251,000–300,000 | 1,559.6 | 1,588.8 | +29.2 | 1.793 | 1.686 | -0.107 | 264448 / 143017 / 92535 | 67.2% | +125 | +124 to +125 |
| 301,000–350,000 | 1,592.6 | 1,611.3 | +18.7 | 1.740 | 1.642 | -0.098 | 258826 / 141804 / 99370 | 65.9% | +115 | +114 to +116 |
| 351,000–400,000 | 1,605.0 | 1,619.5 | +14.5 | 1.724 | 1.630 | -0.093 | 254700 / 145917 / 99383 | 65.5% | +112 | +111 to +113 |
| 401,000–450,000 | 1,613.0 | 1,629.4 | +16.4 | 1.714 | 1.618 | -0.097 | 252646 / 147071 / 100283 | 65.2% | +109 | +108 to +110 |
| 451,000–500,000 | 1,636.5 | 1,643.2 | +6.7 | 1.680 | 1.587 | -0.093 | 251939 / 144698 / 103363 | 64.9% | +106 | +106 to +107 |
| 501,000–550,000 | 1,631.1 | 1,646.9 | +15.8 | 1.692 | 1.582 | -0.110 | 250326 / 145245 / 104429 | 64.6% | +104 | +103 to +105 |
| 551,000–600,000 | 1,651.2 | 1,653.6 | +2.4 | 1.663 | 1.574 | -0.089 | 247809 / 147911 / 104280 | 64.4% | +103 | +102 to +104 |
| 601,000–650,000 | 1,664.4 | 1,659.6 | -4.8 | 1.640 | 1.558 | -0.082 | 244191 / 146680 / 109129 | 63.5% | +96 | +95 to +97 |
| 651,000–700,000 | 1,662.2 | 1,662.0 | -0.2 | 1.646 | 1.556 | -0.090 | 244663 / 149224 / 106113 | 63.9% | +99 | +98 to +100 |
| 701,000–704,000 | 1,680.4 | 1,674.0 | -6.5 | 1.620 | 1.534 | -0.085 | 19002 / 12169 / 8829 | 62.7% | +90 | +87 to +93 |
| 1,000–704,000 | 1,541.3 | 1,574.0 | +32.7 | 1.837 | 1.721 | -0.116 | 3668427 / 2094863 / 1276710 | 67.0% | +123 | +123 to +123 |

- **Games:** cross-entropy wins at every checkpoint. The lead fell fastest between 100,000 and 200,000 and has changed little since 350,000.
- **Puzzles:** the pElo lead is gone since about 550,000; the lead on NLL is still there.
- **Interruption:** the Mac went to battery on 2026-12-29 07:33 EST; the trainer was frozen at step 704,520 and ended with the macOS update's
  restart on 2026-12-30 01:32 EST. The last save is step 704,000, so 520 steps are trained again. Segment 2 (`run_ce_from_init_seg2.sh`), an exact
  resume of that save, started 2026-12-30 11:47 EST on macOS 27.3.1; its first batch hash (704,100) equals R-mxrv's.

#### Finished at 1,000,000 (2027-01-02 00:46 EST)

The run ended at its step limit with no health alarm, no GPU fault and no failed save. Its batches equal R-mxrv's at all 10,000 logged
steps (`scripts/compare_batch_hashes.py`). All 1,000 checkpoints were scored on the large puzzle set and played 10,000 games against
R-mxrv at the same step (ten million games).

| steps | pElo: R-mxrv | ce-from-init | difference | checkpoints where CE is ahead on pElo | NLL: R-mxrv | ce-from-init | difference | games: won / drawn / lost | score | Elo | 95% range |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,000–100,000 | 1,242.3 | 1,338.7 | +96.4 | 100 of 100 | 2.372 | 2.191 | -0.181 | 556975 / 341403 / 101622 | 72.8% | +171 | +170 to +171 |
| 101,000–200,000 | 1,468.2 | 1,531.6 | +63.4 | 97 of 100 | 1.934 | 1.790 | -0.143 | 556261 / 285155 / 158584 | 69.9% | +146 | +146 to +147 |
| 201,000–300,000 | 1,544.8 | 1,580.9 | +36.1 | 90 of 100 | 1.815 | 1.698 | -0.116 | 531089 / 287586 / 181325 | 67.5% | +127 | +126 to +128 |
| 301,000–400,000 | 1,598.8 | 1,615.4 | +16.6 | 76 of 100 | 1.732 | 1.636 | -0.096 | 513526 / 287721 / 198753 | 65.7% | +113 | +112 to +114 |
| 401,000–500,000 | 1,624.8 | 1,636.3 | +11.6 | 60 of 100 | 1.697 | 1.602 | -0.095 | 504585 / 291769 / 203646 | 65.0% | +108 | +107 to +109 |
| 501,000–600,000 | 1,641.1 | 1,650.3 | +9.1 | 50 of 100 | 1.678 | 1.578 | -0.099 | 498135 / 293156 / 208709 | 64.5% | +104 | +103 to +104 |
| 601,000–700,000 | 1,663.3 | 1,660.8 | -2.5 | 42 of 100 | 1.643 | 1.557 | -0.086 | 488854 / 295904 / 215242 | 63.7% | +98 | +97 to +98 |
| 701,000–800,000 | 1,668.7 | 1,666.4 | -2.3 | 37 of 100 | 1.636 | 1.548 | -0.088 | 485513 / 296991 / 217496 | 63.4% | +95 | +95 to +96 |
| 801,000–900,000 | 1,680.4 | 1,672.8 | -7.6 | 28 of 100 | 1.624 | 1.540 | -0.084 | 484383 / 299659 / 215958 | 63.4% | +96 | +95 to +96 |
| 901,000–1,000,000 | 1,688.3 | 1,684.6 | -3.7 | 34 of 100 | 1.613 | 1.518 | -0.096 | 480963 / 298885 / 220152 | 63.0% | +93 | +92 to +93 |
| 1,000–1,000,000 | 1,582.1 | 1,603.8 | +21.7 | 614 of 1,000 | 1.774 | 1.666 | -0.108 | 5100284 / 2978229 / 1921487 | 65.9% | +114 | +114 to +115 |

The 95% ranges are over the 5,000 openings, each opening's score averaged over the block's matches first.

- **Games:** plain cross-entropy wins all 1,000 matches. The lead shrinks from +171 Elo in the first 100,000 steps to +98 in the
  seventh, and is +95, +96 and +93 in the last three. At 1,000,000: 62.3%, +87 Elo (+82 to +93).
- **Puzzle rating:** level from about 600,000 on; R-mxrv is ahead by 2 to 8 pElo per block. At 1,000,000: 1,693.5 against 1,703.0.
- **NLL:** better than R-mxrv's in every block, and at 973 of the 1,000 checkpoints. At 1,000,000: 1.498 against 1.605.
- **What it means:** with this network and corpus, copying every move makes the stronger player, and the puzzle rating does not show it.
- **Limits:** one seed, one architecture, one corpus of strong human games. The ranges do not cover how much a second training run would
  differ. It says nothing about self-play, where plain cross-entropy would teach the network to copy itself.
- **Time:** the last 6,000 steps shared the GPU with `20270101-1blk128-matched`, so their step times are not comparable.
- **25,000 games at 1,000,000** (owner, 2027-01-02; 12,500 openings, each twice with colors swapped; `matches-step1000000-25000games.jsonl`):
  11,692 won, 7,547 drawn, 5,761 lost, 61.9%, +84 Elo (+80 to +88).
- **Every checkpoint on one page:** `documentation/artifacts/cross-entropy-vs-mxrv.html` (written by `python3 results_page.py`; artifact https://claude.ai/artifact/6vXKf7MSAxswKVEiLG6PDB).
- **Raw records:** the three complete session logs are in `logs/` (Git LFS), the trainer's own rows in `results-ce-from-init*.json` and `train-ce-from-init*.stdout`; every
  game's moves are in the match files in `~/Library/Application Support/DrewsChessMachine/Matches/` (this Mac only). Segment 1 has no results file: the restart ended it.
