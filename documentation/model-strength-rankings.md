# Model strength rankings (2026-12-31)

**Plain cross-entropy nearly matches networks 4.6 times larger.** Fifteen of our best networks played each other and Stockfish: 42,000 games among themselves and 39,000 against Stockfish. How a network was trained mattered almost as much as how big it was, and puzzle scores hid that.

The same report as a page: `documentation/artifacts/model-strength-rankings.html`. Both are written by `experiments/20261231-top15-tournament/strength_report.py`; edit that, not this file.

![All 15 models ranked by games. Dots are Elo against the group's average; lines are 95% ranges. CE, the run now training, is highlighted.](model-strength-rankings/ranking.svg)

*All 15 models ranked by games. Dots are Elo against the group's average; lines are 95% ranges. CE, the run now training, is highlighted.*

## What surprised us

- **A small network almost caught the big ones.** CE has 1.79M parameters and is 32 Elo behind the best 8.27M network. The same small network trained with our usual loss (R-mxrv) is 93 Elo behind CE.
- **The second-best puzzle solver is a middling player.** Lambda 0.8 is 2nd on puzzles and 10th in games. CE is the reverse: 12th on puzzles, 5th in games.
- **Self-play made our network worse.** After 66 promotions, each after beating the previous champion in our arena, the final self-play champion loses to the network it started from by 91 Elo. An early champion from the same run is only level with it.
- **The memory tables added nothing in games.** At the same training step, the network with Engram memory scores exactly 50.0% against the plain one. Its low place in the ranking comes from having trained for less time.
- **An old large network loses to a new small one.** v5 has 8.45M parameters and scores 26% against CE and 39% against R-mxrv.
- **No rock-paper-scissors.** One Elo number per model predicts all 105 pairings about as well as chance allows. No model has a style that specially beats another.

## What each change was worth

The ranking mixes many differences at once. This chart isolates them: each row is a direct match in which one main thing changed. The size comparison is the exception, because those two runs also differ in learning rate and loss details.

![Elo gained by each change, with 95% ranges over openings. A range does not say how much a second training run would differ.](model-strength-rankings/changes.svg)

*Elo gained by each change, with 95% ranges over openings. A range does not say how much a second training run would differ.*

| Change | Match | Games | Score | Elo | 95% range | Puzzle pElo change |
|---|---|---:|---:|---:|---:|---:|
| 4.6× larger network | relitecyc 760k vs R-mxrv 954k | 400 | 66.5% | +119 | +90 to +150 | +97 |
| Plain cross-entropy loss, from step 0 | CE vs R-mxrv, both at 855k | 10,000 | 64.4% | +103 | +97 to +109 | −2 |
| 446,000 more training steps, small network | R-mxrv 954k vs 508k | 2,000 | 59.7% | +68 | +55 to +82 | +54 |
| Plain cross-entropy loss, last 50,000 steps only | fork at 550k vs R-mxrv 550k | 10,000 | 58.4% | +59 | +54 to +65 | −32 |
| 350,000 more training steps, large network | relitecyc 760k vs 410k | 2,000 | 54.3% | +30 | +17 to +43 | +37 |
| Judge moves about 20 plies ahead (lambda 0.95) | fork at 550k vs R-mxrv 550k | 10,000 | 50.8% | +6 | 0 to +11 | +111 |
| Self-play, run 2, early champion | Ejp0 after 20k steps vs its start | 2,000 | 50.4% | +3 | −10 to +15 | +16 |
| Engram memory tables | file_every_block 508k vs R-mxrv 508k | 2,000 | 50.0% | 0 | −13 to +13 | +16 |
| Judge moves about 5 plies ahead (lambda 0.8) | fork at 550k vs R-mxrv 550k | 10,000 | 47.9% | −15 | −21 to −9 | +176 |
| Self-play, run 1 | Ejp0r1 after 105k steps vs its start | 2,000 | 42.5% | −53 | −66 to −39 | −1 |
| Self-play, run 2, final champion | Ejp0 after 1.18M steps, 66 promotions, vs its start | 2,000 | 37.1% | −91 | −105 to −78 | −132 |

## What we can learn

- **Copying strong players' moves works better than judging them by the result.** Our usual loss trusts a move less if its player lost. In games between strong players, most moves by the loser are still good, so that throws away useful examples. CE copies them all. This explanation fits the data but is not proven: we have not tried it on weaker players' games, where it could fail.
- **Choosing between losses needs games, not puzzles.** Every puzzle has a winning tactic; most positions in a game do not. In our earlier test on ordinary positions, the lambda 0.8 network captured more often and made more serious mistakes than R-mxrv, while the cross-entropy fork made fewer.
- **Puzzles are still a fair progress meter within one run.** When only training time changed, puzzle score and game strength mostly moved together, including the decline in self-play run 2. Self-play run 1 is an exception: its puzzles held steady while it lost 53 Elo.
- **Promotion needs a fixed yardstick.** Beating the previous champion 66 times did not add up to progress. A self-play run should also play a frozen reference, such as its own starting network, before a promotion counts.
- **More training still pays, but slowly.** The small network gained 68 Elo from 446,000 more steps; the large one gained 30 from 350,000.
- **Training data may matter more than size.** The four models that descend from ordinary Lichess games hold the last four places. They are also older designs, so we cannot yet separate the data from the design.

## Puzzles against games

**Puzzle rank** is a model's place among these 15 by puzzle score alone, 1 being best. The score is pElo on 4,435 Lichess puzzles, averaged over the model's best 10 checkpoints in a row. No games count toward it.

![Rank on puzzles (left) against rank in games (right). Faint lines moved fewer than four places.](model-strength-rankings/puzzle-rank.svg)

*Rank on puzzles (left) against rank in games (right). Faint lines moved fewer than four places.*

Across the 15, rank agreement with the game results is 0.95 for Stockfish scores, 0.68 for puzzle pElo and 0.38 for puzzle loss (NLL), where 1 means the same order.

![When only training time changes, puzzles and games mostly agree. When the loss changes, they do not: the lambda networks gained the most on puzzles and almost nothing in games.](model-strength-rankings/trust.svg)

*When only training time changes, puzzles and games mostly agree. When the loss changes, they do not: the lambda networks gained the most on puzzles and almost nothing in games.*

## Size against strength

![Network size against Elo. The smallest networks span 167 Elo, so size alone predicts little here.](model-strength-rankings/size.svg)

*Network size against Elo. The smallest networks span 167 Elo, so size alone predicts little here.*

## Against Stockfish

Stockfish played at three of its Elo settings with 0.1 seconds per move (200 games each), and at full strength but limited to 1 or 100 positions per move (1,000 games each). It only measures our networks; it never trains them.

![Score against each Stockfish level, in percent. 50 is equal; higher is better.](model-strength-rankings/stockfish.svg)

*Score against each Stockfish level, in percent. 50 is equal; higher is better.*

| Model | 1320 Elo | 1600 Elo | 1900 Elo | 1 position | 100 positions |
|---|---:|---:|---:|---:|---:|
| relitecyc | 79.5% | 54.5% | 35.2% | 32.2% | 23.4% |
| relitecyc_unlik | 83.8% | 54.5% | 37.8% | 31.7% | 23.2% |
| relitecyc_fp32fix | 80.5% | 53.2% | 43.5% | 29.8% | 24.0% |
| relitecyc_anneal | 82.8% | 55.0% | 36.0% | 30.1% | 20.6% |
| CE | 81.8% | 49.5% | 34.0% | 27.3% | 19.5% |
| relitecyc_hilr | 85.8% | 51.0% | 39.8% | 28.1% | 20.7% |
| R-mxrv | 75.2% | 42.0% | 27.0% | 22.0% | 13.9% |
| lambda 0.95 | 69.8% | 32.8% | 23.2% | 20.4% | 11.2% |
| file_every_block | 70.0% | 29.2% | 18.8% | 15.1% | 9.2% |
| lambda 0.8 | 69.2% | 32.2% | 13.0% | 16.4% | 9.2% |
| lambda 0.9 | 64.0% | 29.8% | 19.2% | 14.8% | 10.5% |
| v5 | 65.5% | 31.2% | 16.2% | 14.1% | 8.8% |
| Ejp0 | 60.8% | 21.8% | 16.2% | 11.0% | 7.3% |
| qeu8 | 51.2% | 20.2% | 7.0% | 9.4% | 5.1% |
| Ejp0r1 | 59.5% | 13.8% | 6.8% | 9.7% | 4.2% |

Treat these levels as fixed opponents, not true ratings. CE's results against the Elo settings imply anything from about 1,570 to 2,150.

## CE and R-mxrv against 11 levels

These two are the same network trained on the same data in the same order. Only the loss differs. Both played at step 838,000.

![CE scores higher at every level, and its lead does not shrink against stronger opponents. 1, 10 and 30 positions are effectively one opponent.](model-strength-rankings/ladder.svg)

*CE scores higher at every level, and its lead does not shrink against stronger opponents. 1, 10 and 30 positions are effectively one opponent.*

| Stockfish level | Games each | CE | R-mxrv | CE's lead in Elo |
|---|---:|---:|---:|---:|
| 1320 Elo | 200 | 86.2% | 73.5% | +142 |
| 1600 Elo | 200 | 45.8% | 34.0% | +86 |
| 1900 Elo | 200 | 34.2% | 16.2% | +172 |
| 2200 Elo | 200 | 21.0% | 8.5% | +183 |
| 2500 Elo | 200 | 11.8% | 2.2% | +305 |
| 1 position | 1,000 | 29.6% | 17.4% | +120 |
| 10 positions | 1,000 | 30.1% | 17.5% | +123 |
| 30 positions | 1,000 | 29.1% | 17.1% | +120 |
| 100 positions | 1,000 | 18.2% | 11.4% | +95 |
| 300 positions | 1,000 | 10.8% | 5.1% | +140 |
| 1,000 positions | 1,000 | 2.8% | 1.1% | +170 |

## CE's lead during training

![CE's Elo lead over R-mxrv at the same step: 10,000 games at every 1,000 steps from 1,000 to 855,000. The line is the mean of each 10 checkpoints; faint dots are single matches.](model-strength-rankings/lead.svg)

*CE's Elo lead over R-mxrv at the same step: 10,000 games at every 1,000 steps from 1,000 to 855,000. The line is the mean of each 10 checkpoints; faint dots are single matches.*

The lead averaged +172 Elo over the first 100,000 steps, shrank as R-mxrv caught up, and has held near +95 since about step 600,000. CE learns faster and has stayed ahead so far. The run continues to 1,000,000.

| Steps | Matches | CE's mean lead in Elo |
|---|---:|---:|
| 1,000–100,000 | 100 | +172 |
| 101,000–200,000 | 100 | +146 |
| 201,000–300,000 | 100 | +127 |
| 301,000–400,000 | 100 | +113 |
| 401,000–500,000 | 100 | +108 |
| 501,000–600,000 | 100 | +104 |
| 601,000–700,000 | 100 | +98 |
| 701,000–800,000 | 100 | +96 |
| 801,000–855,000 | 55 | +95 |

## Every pairing

Each cell is the row's score in percent over 400 games. Columns follow the same ranking.

| Row's score, % | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 relitecyc | – | 55 | 53 | 54 | 54 | 54 | 66 | 70 | 74 | 76 | 78 | 74 | 79 | 88 | 87 |
| 2 relitecyc_unlik | 45 | – | 51 | 51 | 57 | 56 | 65 | 67 | 73 | 74 | 74 | 81 | 79 | 84 | 88 |
| 3 relitecyc_fp32fix | 47 | 49 | – | 51 | 54 | 55 | 68 | 66 | 70 | 75 | 75 | 77 | 81 | 85 | 85 |
| 4 relitecyc_anneal | 46 | 49 | 49 | – | 50 | 51 | 60 | 67 | 74 | 72 | 73 | 75 | 77 | 83 | 84 |
| 5 CE | 46 | 43 | 46 | 50 | – | 53 | 64 | 63 | 70 | 73 | 72 | 74 | 80 | 81 | 86 |
| 6 relitecyc_hilr | 46 | 44 | 45 | 49 | 47 | – | 60 | 63 | 70 | 68 | 67 | 71 | 80 | 82 | 82 |
| 7 R-mxrv | 34 | 35 | 31 | 40 | 36 | 40 | – | 53 | 58 | 60 | 60 | 61 | 69 | 72 | 75 |
| 8 lambda 0.95 | 30 | 33 | 34 | 33 | 37 | 37 | 47 | – | 55 | 54 | 64 | 60 | 65 | 68 | 77 |
| 9 file_every_block | 26 | 27 | 30 | 26 | 30 | 30 | 42 | 45 | – | 50 | 48 | 56 | 62 | 68 | 71 |
| 10 lambda 0.8 | 24 | 26 | 25 | 28 | 27 | 32 | 40 | 46 | 50 | – | 50 | 51 | 60 | 66 | 65 |
| 11 lambda 0.9 | 22 | 26 | 25 | 27 | 28 | 33 | 40 | 36 | 52 | 50 | – | 51 | 60 | 62 | 70 |
| 12 v5 | 26 | 19 | 23 | 25 | 26 | 29 | 39 | 40 | 44 | 49 | 49 | – | 53 | 64 | 65 |
| 13 Ejp0 | 21 | 21 | 19 | 23 | 20 | 20 | 31 | 35 | 38 | 40 | 40 | 47 | – | 57 | 56 |
| 14 qeu8 | 12 | 16 | 15 | 17 | 19 | 18 | 28 | 32 | 32 | 34 | 38 | 36 | 43 | – | 54 |
| 15 Ejp0r1 | 13 | 12 | 15 | 16 | 14 | 18 | 25 | 23 | 29 | 35 | 30 | 35 | 44 | 46 | – |

## What to try next

1. **Plain cross-entropy on the large network.** Fork relitecyc with the cross-entropy loss for 50,000 steps. The same change gave the small network 59 Elo in 50,000 steps, so this is the cheapest test with the largest likely gain.
2. **Test the "strong games" explanation.** Train the cross-entropy loss on ordinary Lichess games against our usual loss. If the explanation is right, its lead should shrink or vanish.
3. **Add a fixed opponent to the arena** before any new self-play run, so that promotions cannot drift downhill.
4. **Pick checkpoints and losses by games.** 10,000 games between two of our networks take under a minute on an idle Mac.

None of these has been started. The first two need the owner's go-ahead.

## Full ranking table

| # | Model | Elo | 95% range | Score | Size | Puzzle rank | Best puzzle pElo | Checkpoint pElo | Checkpoint NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | relitecyc | +138 | +131 to +146 | 68.6% | 8.27M | 3 | 1,813 | 1,812 | 1.831 |
| 2 | relitecyc_unlik | +130 | +121 to +138 | 67.6% | 8.27M | 1 | 1,832 | 1,833 | 1.520 |
| 3 | relitecyc_fp32fix | +125 | +117 to +132 | 67.0% | 8.27M | 4 | 1,801 | 1,799 | 1.843 |
| 4 | relitecyc_anneal | +109 | +101 to +117 | 65.0% | 8.27M | 5 | 1,789 | 1,790 | 1.864 |
| 5 | CE | +106 | +99 to +115 | 64.5% | 1.79M | 12 | 1,709 | 1,707 | 1.601 |
| 6 | relitecyc_hilr | +91 | +83 to +99 | 62.5% | 8.27M | 6 | 1,783 | 1,783 | 1.871 |
| 7 | R-mxrv | +13 | +6 to +21 | 51.8% | 1.79M | 11 | 1,717 | 1,714 | 1.618 |
| 8 | lambda 0.95 | −3 | −11 to +6 | 49.5% | 1.79M | 8 | 1,760 | 1,756 | 1.551 |
| 9 | file_every_block | −44 | −51 to −35 | 43.7% | 2.31M | 15 | 1,676 | 1,671 | 1.696 |
| 10 | lambda 0.8 | −55 | −63 to −48 | 42.2% | 1.79M | 2 | 1,819 | 1,798 | 1.488 |
| 11 | lambda 0.9 | −61 | −69 to −53 | 41.4% | 1.79M | 7 | 1,766 | 1,766 | 1.509 |
| 12 | v5 | −76 | −83 to −68 | 39.3% | 8.45M | 10 | 1,743 | 1,741 | 1.913 |
| 13 | Ejp0 | −120 | −127 to −111 | 33.5% | 3.93M | 9 | 1,754 | 1,748 | 1.868 |
| 14 | qeu8 | −164 | −174 to −156 | 28.1% | 3.93M | 14 | 1,676 | 1,679 | 2.029 |
| 15 | Ejp0r1 | −189 | −198 to −181 | 25.2% | 3.93M | 13 | 1,706 | 1,705 | 1.944 |

## Reading the numbers

- **Elo** measures game strength. Only differences matter; here the average of the 15 models is 0.
- **Score** counts a win as 1 and a draw as half.
- **pElo** is the puzzle rating at which a model would find the right first move half the time. Higher is better.
- **NLL** is how surprised the model is by the right puzzle move. Lower is better.
- **Size** is the number of parameters, the values that training adjusts.
- **Lambda** sets how far ahead the value-change loss looks when it judges a move.

| Elo lead | Expected score |
|---|---:|
| 0 | 50% |
| +25 | 54% |
| +50 | 57% |
| +100 | 64% |
| +200 | 76% |
| +400 | 91% |

## How the models were chosen

We ranked every recorded run by its best mean puzzle score over 10 checkpoints in a row, and took the top 15. Each is represented by the saved checkpoint closest to that mean, not the luckiest one. Runs with fewer than 10 scored checkpoints were left out. For the two self-play runs, the checkpoint is a promoted champion.

| Model | What it is | Checkpoint step | File |
|---|---|---|---|
| relitecyc | Main large network; learning rate cycled, then decayed | 760,000 | `20261011-zlra-elitecyc-latest-step760000.safetensors` |
| relitecyc_unlik | relitecyc from step 384,964 with a different penalty for moves in lost games (unlikelihood) | 803,000 | `20261123-zlra-elitecyc-unlik-latest-step803000.safetensors` |
| relitecyc_fp32fix | relitecyc from step 384,964 in 32-bit precision | 451,000 | `20261114-zlra-elitecyc-fp32fix-latest-step451000.safetensors` |
| relitecyc_anneal | relitecyc from step 384,964 with a quick learning-rate drop; steps count from the branch | 29,000 | `20261025-zlra-elitecyc-anneal-latest-step29000.safetensors` |
| CE | R-mxrv's network and data from step 0, trained with plain cross-entropy: copy every move alike | 769,000 | `20261222-mxrv-ce-from-init-latest-step769000.safetensors` |
| relitecyc_hilr | relitecyc from step 384,964 keeping the high learning-rate cycle | 479,000 | `20261109-zlra-elitecyc-hilr-latest-step479000.safetensors` |
| R-mxrv | Small baseline network; moves weighted by the game's result | 954,000 | `20261201-mxrv-elite-unlik-latest-step954000.safetensors` |
| lambda 0.95 | R-mxrv from step 500,000; a move is judged by how the position's value changes, about 20 plies ahead | 533,000 | `20261222-mxrv-lambda095-latest-step533000.safetensors` |
| file_every_block | R-mxrv's network and data plus Engram memory tables after every block | 508,000 | `20261211-mxrv-file-every-block-step0-latest-step508000.safetensors` |
| lambda 0.8 | As lambda 0.95, but judged over about 5 plies | 528,000 | `20261222-mxrv-lambda08-latest-step528000.safetensors` |
| lambda 0.9 | As lambda 0.95, but judged over about 10 plies; stopped at 510,463 | 508,000 | `20261222-mxrv-lambda09-latest-step508000.safetensors` |
| v5 | Older large network, trained on ordinary Lichess games | 645,826 | `20260713-v5cont-resume-replay-step277000.safetensors` |
| Ejp0 | Self-play run 2, started from a later qeu8 checkpoint; an early champion | 19,974 | `20260727-1-Ejp0-1-step20241-promote-20260809-021726.safetensors` |
| qeu8 | Older mid-size network, trained on ordinary Lichess games | 725,915 | `20260702-Qeu8-resume3-replay-step550000.safetensors` |
| Ejp0r1 | Self-play run 1, same start as Ejp0 | 105,033 | `20260727-1-Ejp0-4-step104903-promote-20260808-051503.safetensors` |

## Limits

- One checkpoint stands for each run. The ranges cover games and openings, not how much another checkpoint or a second training run would differ.
- The top three are too close to separate, and so are 4th and 5th.
- The runs differ in training length, data, size and loss, so a place in the ranking does not say which of these caused it.
- All our networks play their first choice with no search. Openings are the first 8 plies of held-out strong games, each played with both colors.
- Models with different board encodings met through an outside match program (cutechess). In a 200-game check, the two programs gave the same pair 63.5% and 60.0%.

## Reproduce

```bash
cd experiments/20261231-top15-tournament
python3 choose_competitors.py      # the 15 checkpoints
python3 round_robin.py 400         # every pairing
python3 equal_footing.py           # the same-step and before/after matches
python3 report.py > report.txt     # ratings
python3 strength_report.py         # this report
```

Our build: DCM-3240-f4e179df. Stockfish: dev-20260529-b1053e60. The Stockfish commands and every match record are in `experiments/20261231-top15-tournament/` and `experiments/20261231-stockfish-ladder/`; the loss experiments are in `experiments/20261222-move-credit-signal/`.
