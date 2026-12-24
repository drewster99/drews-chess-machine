# Puzzle pElo at sampling temperatures (2026-12-23)

pElo when the network samples at tau instead of playing its first choice: each puzzle counts the probability of the
right move at tau (from `--probe-positions-out`: top 5 moves and the right move; the rest of the legal mass gives a
low-high range), rated by the project's rule (`LichessProbeHistory.mlePuzzleElo`). At tau 0.0001 it reproduces the
probe's own pElo exactly. Build DCM-3249-a36c4f85. `tau_pelo.py`, `run.sh`, results `tau-<arm>-<step>-<set>.json`.

Large set (90,378 puzzles), step 550,000 (lambda09 at 510,000):

| network | first choice | tau 0.2 | tau 0.5 | tau 1.0 |
|---|---:|---:|---:|---:|
| lambda08 | 1821 | 1798-1799 | 1667-1689 | 1337-1339 |
| lambda09 (510,000) | 1801 | 1771-1772 | 1609-1638 | 1262-1263 |
| R-mxrv | 1673 | 1633-1635 | 1452-1486 | 1139-1140 |
| uniform | 1627 | 1614-1615 | 1532-1547 | 1308-1309 |

Sampling costs uniform the least and R-mxrv the most, as in games (`../20261222-move-credit-signal/matches-tau-*.jsonl`),
but puzzles still rank lambda08 first, which games do not at any temperature.
