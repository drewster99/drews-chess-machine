# Ablation map 2: R-mxrv 782,000, wide set (2026-12-13)

The sites map 1 did not cover (build 2926, phase 2 sites): input planes (zero only), stem, every block's mid (conv2
input) and residual state, tower, policy intermediate and value conv channels; zero and mean (16,384 corpus
positions of `20260704-215145-op24Gp`); wide set (4,435 puzzles, intact 2,399 solved). 3,401 passes in 19.4 min,
peak 2.71 GB; intact = production (0 puzzles differ). Report: `ablation.md`, page
https://claude.ai/artifact/St12jpWiC76dVKhbkugwg4.

First reading:
- The residual stream carries a few constant-offset channels: block1.state.ch015 / ch021 / ch042 each cost about
  2,300 puzzles zeroed and about nothing at their mean (-2 / +25 / -15). The same channel numbers recur across
  blocks (ch015, ch021, ch030, ch042, ch103), the stream's skip path carrying them forward.
- Input plane 24, the constant board-edge plane (`basic25`), costs 1,969 puzzles zeroed: the network leans on it
  as a per-square bias. Plane 11 (the opponent's king) costs 989.
