# The 15 best recorded runs against each other and Stockfish (2026-12-31)

Owner request: take the 15 highest-performing models in the master dashboard data, one representative checkpoint each, and play them all against each other and against Stockfish levels. Stockfish only measures.

## Result

| # | run | Elo | 95% range | score | parameters | wide pElo | pElo rank | NLL | SF 1320 | SF 1600 | SF 1900 | SF 1 node | SF 100 nodes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | relitecyc | +138 | +131 to +146 | 68.6% | 8,271,279 | 1,811.8 | 3 | 1.831 | 79.5% | 54.5% | 35.2% | 32.2% | 23.4% |
| 2 | relitecyc_unlik | +130 | +121 to +138 | 67.6% | 8,271,279 | 1,833.0 | 1 | 1.520 | 83.8% | 54.5% | 37.8% | 31.7% | 23.2% |
| 3 | relitecyc_fp32fix | +125 | +117 to +132 | 67.0% | 8,271,279 | 1,799.4 | 4 | 1.843 | 80.5% | 53.2% | 43.5% | 29.8% | 24.0% |
| 4 | relitecyc_anneal | +109 | +101 to +117 | 65.0% | 8,271,279 | 1,789.6 | 5 | 1.864 | 82.8% | 55.0% | 36.0% | 30.1% | 20.6% |
| 5 | mxrv_ce_from_init | +106 | +99 to +115 | 64.5% | 1,788,975 | 1,706.5 | 12 | 1.601 | 81.8% | 49.5% | 34.0% | 27.3% | 19.5% |
| 6 | relitecyc_hilr | +91 | +83 to +99 | 62.5% | 8,271,279 | 1,783.4 | 6 | 1.871 | 85.8% | 51.0% | 39.8% | 28.1% | 20.7% |
| 7 | rmxrv | +13 | +6 to +21 | 51.8% | 1,788,975 | 1,714.3 | 11 | 1.618 | 75.2% | 42.0% | 27.0% | 22.0% | 13.9% |
| 8 | mxrv_lambda095 | −3 | −11 to +6 | 49.5% | 1,788,975 | 1,756.0 | 8 | 1.551 | 69.8% | 32.8% | 23.2% | 20.4% | 11.2% |
| 9 | file_every_block | −44 | −51 to −35 | 43.7% | 2,311,215 | 1,671.0 | 15 | 1.696 | 70.0% | 29.2% | 18.8% | 15.1% | 9.2% |
| 10 | mxrv_lambda08 | −55 | −63 to −48 | 42.2% | 1,788,975 | 1,797.8 | 2 | 1.488 | 69.2% | 32.2% | 13.0% | 16.4% | 9.2% |
| 11 | mxrv_lambda09 | −61 | −69 to −53 | 41.4% | 1,788,975 | 1,765.8 | 7 | 1.509 | 64.0% | 29.8% | 19.2% | 14.8% | 10.5% |
| 12 | v5 | −76 | −83 to −68 | 39.3% | 8,447,028 | 1,741.0 | 10 | 1.913 | 65.5% | 31.2% | 16.2% | 14.1% | 8.8% |
| 13 | Ejp0 | −120 | −127 to −111 | 33.5% | 3,929,393 | 1,748.0 | 9 | 1.868 | 60.8% | 21.8% | 16.2% | 11.0% | 7.3% |
| 14 | qeu8 | −164 | −174 to −156 | 28.1% | 3,929,393 | 1,678.7 | 14 | 2.029 | 51.2% | 20.2% | 7.0% | 9.4% | 5.1% |
| 15 | Ejp0r1 | −189 | −198 to −181 | 25.2% | 3,929,393 | 1,705.0 | 13 | 1.944 | 59.5% | 13.8% | 6.8% | 9.7% | 4.2% |

Elo comes only from the round robin (105 pairs, 400 games each, 5,600 games per run); the average of the 15 is 0. SF columns are scores against Stockfish: `UCI_Elo` settings at 0.1 s per move (200 games), node limits at full strength (1,000 games).

- Rank agreement with the round robin (Spearman, 15 runs): Stockfish scores 0.95, wide pElo 0.68, NLL 0.38.
- `mxrv_ce_from_init` (plain cross-entropy) is fifth with 1.79M parameters, beside the 8.27M relitecyc runs. It was 12th on pElo.
- `mxrv_lambda08` was second on pElo and is tenth in games, below `rmxrv`.
- These are single checkpoints. The ranges cover the games and openings, not how much another checkpoint of the same run would differ. The runs also differ in corpus, length, size and loss, so the table does not isolate any one of them.

## Same-step and before/after matches (`equal_footing.py`, 2,000 games each)

The round robin's checkpoints sit at different training steps. These matches change one thing at a time:

| match | score | Elo | 95% range |
|---|---|---|---|
| memory-vs-baseline-508k | 50.0% | +0 | -13 to +13 |
| rmxrv-954k-vs-508k | 59.7% | +68 | +55 to +82 |
| relitecyc-760k-vs-410k | 54.3% | +30 | +17 to +43 |
| selfplay-Ejp0-vs-seed | 50.4% | +3 | -10 to +15 |
| selfplay-Ejp0r1-vs-seed | 42.5% | -53 | -66 to -39 |
| selfplay-final-champion-vs-seed | 37.1% | -91 | -105 to -78 |

- The Engram network is level with R-mxrv at the same step; its place in the ranking is training time.
- The final champion of self-play run 2 (66 promotions) loses to the network the run started from.

The full report with charts, surprises and lessons: `documentation/model-strength-rankings.md` (written by `strength_report.py`).

## One part at a time, and network shapes (`component_matches.py`, 99,000 games)

24 matches of 2,000 games between checkpoints at the same step whose recipes differ in one named part, and two round robins of older network shapes (20,000 and about 120,000 steps, 1,000 games a pair). All results, with parameters and puzzle changes, are in `documentation/model-strength-rankings.md`; network shapes are read from the files (`architectures.py`). Main findings:

- Depth: three blocks beat one wide block at equal parameters (+109 Elo); two 64-wide blocks (3.93M) beat one 128-wide block (7.75M) by 83 at 120,000 steps.
- Learning rate: the 0.001 to 1 cycle beat a fixed 0.01 by 75.
- Squeeze-and-excitation and ReZero gained nothing; ReZero starting at 0 lost 49.
- Strong players' games gave a new network no advantage: +8 at 40,000 steps, -40 at 80,000 (one pair of runs).
- Unlikelihood and complement penalties are level in games (-9, range -21 to +4) although unlikelihood is 21 pElo higher on puzzles.
- The same recipe from two random starts differed by 11 Elo, so single results under about 25 are unproven.

## Choice of runs and checkpoints

`choose_competitors.py`: a run's score is its best mean wide pElo over 10 recorded checkpoints in a row; its checkpoint is the saved one from that stretch closest to the stretch's mean, not the luckiest. Runs with fewer than 10 recorded checkpoints were left out. Next in line were `relitefresh`, `ejp0hf`, `relite` and `mxrv_uniform`. The Ejp0 and Ejp0r1 entries are promoted champions kept from the self-play runs, scored by the nearest recorded trainer row.

| run | checkpoint (run step) | stretch averaged | file |
|---|---|---|---|
| relitecyc_unlik | 803,000 | 798,000–807,000 | `20261123-zlra-elitecyc-unlik-latest-step803000.safetensors` |
| mxrv_lambda08 | 528,000 | 527,000–536,000 | `20261222-mxrv-lambda08-latest-step528000.safetensors` |
| relitecyc | 760,000 | 753,000–762,000 | `20261011-zlra-elitecyc-latest-step760000.safetensors` |
| relitecyc_fp32fix | 451,000 | 447,000–456,000 | `20261114-zlra-elitecyc-fp32fix-latest-step451000.safetensors` |
| relitecyc_anneal | 29,000 | 20,000–29,000 | `20261025-zlra-elitecyc-anneal-latest-step29000.safetensors` |
| relitecyc_hilr | 479,000 | 476,000–485,000 | `20261109-zlra-elitecyc-hilr-latest-step479000.safetensors` |
| mxrv_lambda09 | 508,000 | 501,000–510,000 | `20261222-mxrv-lambda09-latest-step508000.safetensors` |
| mxrv_lambda095 | 533,000 | 525,000–534,000 | `20261222-mxrv-lambda095-latest-step533000.safetensors` |
| Ejp0 | 19,974 | 16,001–24,954 | `20260727-1-Ejp0-1-step20241-promote-20260809-021726.safetensors` |
| v5 | 645,826 | 645,826–654,826 | `20260713-v5cont-resume-replay-step277000.safetensors` |
| rmxrv | 954,000 | 954,000–963,000 | `20261201-mxrv-elite-unlik-latest-step954000.safetensors` |
| mxrv_ce_from_init | 769,000 | 765,000–774,000 | `20261222-mxrv-ce-from-init-latest-step769000.safetensors` |
| Ejp0r1 | 105,033 | 105,033–113,994 | `20260727-1-Ejp0-4-step104903-promote-20260808-051503.safetensors` |
| qeu8 | 725,915 | 721,915–730,915 | `20260702-Qeu8-resume3-replay-step550000.safetensors` |
| file_every_block | 508,000 | 499,000–508,000 | `20261211-mxrv-file-every-block-step0-latest-step508000.safetensors` |

## Two match programs

Pairs with the same board encoding played through `--play-match`. It refuses different encodings (the 15 use basic24, basic25 and basic30), so those pairs, and all Stockfish matches, played through cutechess-cli with the same openings. Check: 200 games of CE against R-mxrv at 838,000 through both gave 63.5% (cutechess) and 60.0% (app); 145 games had the same result and 102 the same length. The likely cause is that DCM's engine mode plays at temperature 0.01, not exactly its first choice, so near-ties can go either way. That was not traced further.

## Every pair (row's score, %, same order as the table)

```
relitecyc           --   54.6  52.9  54.1  53.6  54.0  66.5  69.8  74.0  75.6  78.1  74.2  78.6  87.8  87.1
relitecyc_unlik    45.4   --   51.2  50.6  56.6  55.6  65.4  67.0  72.8  74.5  74.4  81.2  79.4  84.4  87.5
relitecyc_fp32fix  47.1  48.8   --   51.2  54.2  54.8  68.5  65.8  69.6  74.8  75.1  77.2  80.6  84.6  85.1
relitecyc_anneal   45.9  49.4  48.8   --   50.1  51.1  59.6  67.2  74.0  71.6  72.8  74.6  77.2  82.8  84.5
mxrv_ce_from_init  46.4  43.4  45.8  49.9   --   53.1  64.1  63.1  69.9  73.1  72.5  74.4  79.9  81.2  86.5
relitecyc_hilr     46.0  44.4  45.2  48.9  46.9   --   60.4  63.0  69.8  67.9  67.1  71.0  79.5  82.5  82.4
rmxrv              33.5  34.6  31.5  40.4  35.9  39.6   --   53.0  58.1  60.1  60.5  61.3  68.8  72.4  75.4
mxrv_lambda095     30.2  33.0  34.2  32.8  36.9  37.0  47.0   --   54.8  53.9  64.2  60.2  64.6  67.5  77.2
file_every_block   26.0  27.2  30.4  26.0  30.1  30.2  41.9  45.2   --   49.6  48.4  56.4  62.1  67.6  71.1
mxrv_lambda08      24.4  25.5  25.2  28.4  26.9  32.1  39.9  46.1  50.4   --   49.9  51.2  59.5  66.5  64.9
mxrv_lambda09      21.9  25.6  24.9  27.2  27.5  32.9  39.5  35.8  51.6  50.1   --   50.7  60.4  61.9  70.0
v5                 25.7  18.8  22.8  25.4  25.6  29.0  38.8  39.8  43.6  48.8  49.3   --   53.1  64.5  65.4
Ejp0               21.4  20.6  19.4  22.8  20.1  20.5  31.2  35.4  37.9  40.5  39.6  46.9   --   56.9  56.5
qeu8               12.3  15.6  15.4  17.2  18.8  17.5  27.6  32.5  32.4  33.5  38.1  35.5  43.1   --   53.9
Ejp0r1             12.9  12.5  14.9  15.5  13.5  17.6  24.6  22.8  28.9  35.1  30.0  34.6  43.5  46.1   -- 
```

## Reproduce

Programs and versions as in `../20261231-stockfish-ladder/README.md`.

    python3 choose_competitors.py
    python3 round_robin.py 400
    python3 ../20261231-stockfish-ladder/play_ladder.py --competitors competitors.json --ledger stockfish.jsonl --games 200 --concurrency 8 --levels elo1600 elo1320 elo1900
    python3 ../20261231-stockfish-ladder/play_ladder.py --competitors competitors.json --ledger stockfish.jsonl --games 1000 --concurrency 4 --levels nodes1 nodes100
    python3 report.py > report.txt
    python3 equal_footing.py
    python3 component_matches.py
    python3 architectures.py
    python3 strength_report.py

The games are in `~/Library/Application Support/DrewsChessMachine/Matches/` (`top15-*`, `stockfish-*`).
