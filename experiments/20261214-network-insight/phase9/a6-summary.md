Puzzles: 1000 of 40,265 missed puzzles with a margin; build 3126 (477fb254); 100 s.

**Checks**

| Check | Value | Passed |
|---|---|---|
| Trained vs random weights, median Spearman, edits (1000 puzzles) | 0 (≤ 0.5) | True |
| Trained vs random weights, median Spearman, gradient_x_input (1000 puzzles) | 0.001 (≤ 0.5) | True |
| Trained vs random weights, median Spearman, occlusion (1000 puzzles) | -0.003 (≤ 0.5) | True |
| Plane-17 gradient vs central difference | 995 agree (99.5 %), relative error median 0.0009, p99 0.0757 | True |
| fp32 network vs production | 8 solve differences (8 frozen-margin sign differences, max \|Δ margin\| 0.168) | True |

**Method agreement (trained, median per-puzzle Spearman)**

| Pair | Median Spearman | Puzzles |
|---|---:|---:|
| edits_vs_gradient_x_input | 0.706 | 1000 |
| edits_vs_occlusion | 1 | 1000 |
| occlusion_vs_gradient_x_input | 0.635 | 1000 |

**Edit statuses (all squares of all puzzles)**

| Status | Squares |
|---|---:|
| empty | 45,223 |
| measured | 14,669 |
| king | 2,000 |
| move_removed | 1,858 |
| illegal_position | 250 |

**Share of |saliency| by square (mean over puzzles)**

| Theme | Puzzles | Method | Solution from | Solution to | Rival from | Rival to | Whole-board share (gradient) |
|---|---:|---|---:|---:|---:|---:|---:|
| all | 1000 | edits | — (0) | 0.191 (269) | — (0) | 0.338 (290) |  |
| all | 1000 | occlusion | 0.301 (1000) | 0.028 (1000) | 0.318 (1000) | 0.052 (1000) |  |
| all | 1000 | gradient_x_input | 0.154 (1000) | 0.037 (1000) | 0.119 (1000) | 0.038 (1000) | 0.151 |
| middlegame | 462 | edits | — (0) | 0.169 (155) | — (0) | 0.314 (152) |  |
| middlegame | 462 | occlusion | 0.301 (462) | 0.027 (462) | 0.319 (462) | 0.056 (462) |  |
| middlegame | 462 | gradient_x_input | 0.134 (462) | 0.040 (462) | 0.095 (462) | 0.043 (462) | 0.122 |
| endgame | 459 | edits | — (0) | 0.235 (80) | — (0) | 0.375 (113) |  |
| endgame | 459 | occlusion | 0.299 (459) | 0.027 (459) | 0.317 (459) | 0.047 (459) |  |
| endgame | 459 | gradient_x_input | 0.183 (459) | 0.033 (459) | 0.148 (459) | 0.031 (459) | 0.186 |
| short | 451 | edits | — (0) | 0.211 (126) | — (0) | 0.357 (132) |  |
| short | 451 | occlusion | 0.301 (451) | 0.028 (451) | 0.318 (451) | 0.054 (451) |  |
| short | 451 | gradient_x_input | 0.152 (451) | 0.040 (451) | 0.116 (451) | 0.039 (451) | 0.149 |
| crushing | 380 | edits | — (0) | 0.219 (95) | — (0) | 0.356 (88) |  |
| crushing | 380 | occlusion | 0.301 (380) | 0.039 (380) | 0.318 (380) | 0.044 (380) |  |
| crushing | 380 | gradient_x_input | 0.169 (380) | 0.039 (380) | 0.139 (380) | 0.031 (380) | 0.168 |
| advantage | 335 | edits | — (0) | 0.207 (125) | — (0) | 0.321 (111) |  |
| advantage | 335 | occlusion | 0.312 (335) | 0.028 (335) | 0.331 (335) | 0.055 (335) |  |
| advantage | 335 | gradient_x_input | 0.130 (335) | 0.047 (335) | 0.106 (335) | 0.044 (335) | 0.137 |
| long | 318 | edits | — (0) | 0.182 (98) | — (0) | 0.300 (94) |  |
| long | 318 | occlusion | 0.306 (318) | 0.030 (318) | 0.327 (318) | 0.045 (318) |  |
| long | 318 | gradient_x_input | 0.151 (318) | 0.040 (318) | 0.113 (318) | 0.033 (318) | 0.148 |
| mate | 280 | edits | — (0) | 0.096 (48) | — (0) | 0.340 (87) |  |
| mate | 280 | occlusion | 0.288 (280) | 0.016 (280) | 0.304 (280) | 0.057 (280) |  |
| mate | 280 | gradient_x_input | 0.162 (280) | 0.023 (280) | 0.105 (280) | 0.038 (280) | 0.146 |
| sacrifice | 206 | edits | — (0) | 0.139 (74) | — (0) | 0.294 (54) |  |
| sacrifice | 206 | occlusion | 0.301 (206) | 0.024 (206) | 0.328 (206) | 0.038 (206) |  |
| sacrifice | 206 | gradient_x_input | 0.175 (206) | 0.042 (206) | 0.096 (206) | 0.028 (206) | 0.132 |
| master | 147 | edits | — (0) | 0.190 (42) | — (0) | 0.347 (42) |  |
| master | 147 | occlusion | 0.288 (147) | 0.027 (147) | 0.303 (147) | 0.063 (147) |  |
| master | 147 | gradient_x_input | 0.152 (147) | 0.042 (147) | 0.132 (147) | 0.034 (147) | 0.158 |
| discoveredAttack | 143 | edits | — (0) | 0.107 (39) | — (0) | 0.299 (31) |  |
| discoveredAttack | 143 | occlusion | 0.279 (143) | 0.025 (143) | 0.302 (143) | 0.041 (143) |  |
| discoveredAttack | 143 | gradient_x_input | 0.117 (143) | 0.027 (143) | 0.095 (143) | 0.021 (143) | 0.130 |
| mateIn2 | 138 | edits | — (0) | — (19) | — (0) | 0.354 (42) |  |
| mateIn2 | 138 | occlusion | 0.302 (138) | 0.012 (138) | 0.319 (138) | 0.052 (138) |  |
| mateIn2 | 138 | gradient_x_input | 0.155 (138) | 0.022 (138) | 0.099 (138) | 0.038 (138) | 0.148 |
| veryLong | 138 | edits | — (0) | 0.191 (32) | — (0) | — (29) |  |
| veryLong | 138 | occlusion | 0.313 (138) | 0.038 (138) | 0.327 (138) | 0.044 (138) |  |
| veryLong | 138 | gradient_x_input | 0.163 (138) | 0.036 (138) | 0.137 (138) | 0.036 (138) | 0.168 |
| deflection | 117 | edits | — (0) | — (22) | — (0) | 0.349 (39) |  |
| deflection | 117 | occlusion | 0.311 (117) | 0.012 (117) | 0.332 (117) | 0.042 (117) |  |
| deflection | 117 | gradient_x_input | 0.147 (117) | 0.018 (117) | 0.123 (117) | 0.034 (117) | 0.140 |
| advancedPawn | 102 | edits | — (0) | — (17) | — (0) | — (16) |  |
| advancedPawn | 102 | occlusion | 0.350 (102) | 0.066 (102) | 0.368 (102) | 0.046 (102) |  |
| advancedPawn | 102 | gradient_x_input | 0.216 (102) | 0.045 (102) | 0.178 (102) | 0.032 (102) | 0.228 |
| kingsideAttack | 99 | edits | — (0) | 0.134 (42) | — (0) | 0.284 (31) |  |
| kingsideAttack | 99 | occlusion | 0.289 (99) | 0.027 (99) | 0.315 (99) | 0.055 (99) |  |
| kingsideAttack | 99 | gradient_x_input | 0.140 (99) | 0.041 (99) | 0.077 (99) | 0.034 (99) | 0.100 |

Gradient × input: gradient × input credits only squares with per-square input (a piece, or the en-passant target): an empty square gets 0 and cannot credit a missing blocker; broadcast and constant planes are the whole-board number (trunk only: False).

**All puzzles, edits: mean saliency by offset from the solution's from-square (mover's frame, row −1 = one rank forward; centre = the from-square)**

| row \ col | -3 | -2 | -1 | +0 | +1 | +2 | +3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| -3 | -0.091 | -0.463 | -0.271 | -0.579 | -0.025 | -0.436 | -0.253 |
| -2 | -0.181 | -0.158 | -0.150 | -0.217 | -0.193 | -0.252 | -0.207 |
| -1 | -0.254 | -0.324 | -0.323 | -0.414 | 0.023 | -0.128 | -0.196 |
| +0 | -0.255 | -0.221 | -0.366 | — | -0.029 | -0.243 | -0.145 |
| +1 | -0.179 | -0.271 | -0.434 | -0.100 | -0.442 | -0.376 | -0.242 |
| +2 | -0.159 | -0.145 | -0.339 | -0.142 | -0.294 | -0.244 | -0.206 |
| +3 | -0.192 | -0.246 | -0.236 | -0.232 | -0.248 | -0.208 | -0.431 |

**All puzzles, occlusion: mean saliency by offset from the solution's from-square (mover's frame, row −1 = one rank forward; centre = the from-square)**

| row \ col | -3 | -2 | -1 | +0 | +1 | +2 | +3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| -3 | -0.143 | -0.326 | -0.182 | -0.264 | -0.190 | -0.482 | -0.162 |
| -2 | -0.189 | -0.176 | -0.241 | -0.142 | -0.257 | -0.298 | -0.374 |
| -1 | -0.124 | -0.421 | -0.121 | -0.275 | -0.169 | -0.435 | -0.269 |
| +0 | -0.427 | -0.444 | -0.532 | 11.255 | -0.285 | -0.328 | -0.244 |
| +1 | -0.411 | -0.225 | -0.459 | -0.309 | -0.394 | -0.336 | -0.444 |
| +2 | -0.306 | -0.376 | -0.423 | -0.220 | -0.573 | -0.345 | -0.439 |
| +3 | -0.111 | -0.395 | -0.278 | -0.432 | -0.349 | -0.316 | -0.410 |

**All puzzles, gradient_x_input: mean saliency by offset from the solution's from-square (mover's frame, row −1 = one rank forward; centre = the from-square)**

| row \ col | -3 | -2 | -1 | +0 | +1 | +2 | +3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| -3 | 0.024 | 0.010 | 0.026 | -0.038 | 0.136 | 0.003 | 0.052 |
| -2 | 0.000 | 0.015 | 0.056 | 0.019 | 0.025 | -0.008 | 0.004 |
| -1 | -0.000 | -0.002 | 0.074 | -0.023 | 0.063 | 0.005 | -0.003 |
| +0 | -0.018 | 0.004 | -0.047 | 1.284 | -0.049 | -0.003 | -0.004 |
| +1 | 0.006 | 0.003 | -0.045 | 0.037 | -0.029 | -0.047 | -0.000 |
| +2 | 0.002 | 0.005 | -0.001 | 0.056 | -0.036 | 0.025 | 0.009 |
| +3 | 0.013 | -0.037 | 0.001 | 0.043 | -0.011 | -0.006 | -0.038 |
