# Ablation map 4: R-mxrv 782,000, large set, every site (2026-12-13)

Every site of R-mxrv (build 2943, one network per site, each with its own intact pass): input planes (zero only),
stem, each block's pre-activation, mid, branch and residual state, tower, policy intermediate, value conv and value
fc1, every channel, zero and mean (16,384 corpus positions of `20260704-215145-op24Gp`); large set (90,378
puzzles, intact 50,113 solved). 6,217 passes in 6.0 h beside both trainers, peak 2.3 GB; every site's intact pass
= production (0 puzzles differ). Report: `ablation.md`, page
https://claude.ai/artifact/QxAcfeXf8a5yyVFFpu7w9c.

First reading (confirms maps 1-2 on 20x the puzzles):
- The same constant-offset residual channels: block1.state ch015 / ch021 / ch042 each cost about 48,000 of 50,113
  solved puzzles zeroed and nothing at their mean (+57 / +225 / ...).
- Input plane 24 (constant board edge) costs 40,757 zeroed; plane 11 (the opponent's king) 20,747.
- Channels that carry information (mean ablation hurts): block4.state ch002 (-11,433), block1.mid ch049 (-10,086),
  policy.pre ch052 (-8,865), the ch049 / ch053 family in blocks 0-1, tower ch002 (-7,736).
- Some units hurt: zeroing block1.branch ch011 gains 4,686 net puzzles, block0.mid ch113 4,264, block1.state
  ch034 / ch118 3,860 each. Worth a look before reading them as dead weight: a gain under zero ablation can be a
  channel whose offset the rest of the network over-compensates.

Reproduce: `DrewsChessMachine --ablation-map <models>/20261201-mxrv-elite-unlik-latest-step782000.safetensors
--ablation-out <new folder> --ablation-set large --ablation-method both --ablation-reference-corpus
20260704-215145-op24Gp --ablation-units "inputs,stem,blocks,heads"` (build 2943, git a62df97e), then
`scripts/dcm_ablation_report.py <folder> --out <folder>`.
