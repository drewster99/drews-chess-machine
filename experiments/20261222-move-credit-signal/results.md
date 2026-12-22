# Results: every signal, three networks

Output of `score_signals.py` (see README.md). "blend, lambda 1.0" is the value after 8 plies: this measurement stops at 8 plies. The planned implementation runs to the end of the game, where lambda 1.0 is exactly the final result.

### R-mxrv 990,000, all shards

6652 moves; 5.2% lose >= .10, 11.8% lose >= .05

| signal | AUC | correlation | push-down on mistakes | RMS | mean weight up | mean weight down |
|---|---:|---:|---:|---:|---:|---:|
| final result (now) | 0.613 [0.582, 0.642] | 0.094 | 16.1% | 0.830 | 0.437 | 0.431 |
| value after 1 plies | 0.591 [0.552, 0.627] | 0.164 | 25.0% | 0.160 | 0.317 | 0.212 |
| value after 2 plies | 0.654 [0.621, 0.692] | 0.257 | 28.7% | 0.166 | 0.247 | 0.262 |
| value after 4 plies | 0.706 [0.672, 0.740] | 0.223 | 27.6% | 0.225 | 0.311 | 0.311 |
| value after 8 plies | 0.675 [0.643, 0.707] | 0.200 | 25.6% | 0.297 | 0.324 | 0.330 |
| blend, lambda 0.5 | 0.663 [0.626, 0.700] | 0.244 | 29.1% | 0.147 | 0.270 | 0.201 |
| blend, lambda 0.8 | 0.697 [0.660, 0.731] | 0.253 | 29.5% | 0.181 | 0.314 | 0.265 |
| blend, lambda 0.9 | 0.691 [0.654, 0.719] | 0.234 | 27.9% | 0.220 | 0.335 | 0.309 |
| blend, lambda 1.0 | 0.675 [0.643, 0.707] | 0.200 | 25.6% | 0.297 | 0.324 | 0.330 |
| network's own probability of the move | 0.709 | 0.280 | | | | |

### R-k15 75,000, shards it had not trained on

3393 moves; 4.6% lose >= .10, 10.8% lose >= .05

| signal | AUC | correlation | push-down on mistakes | RMS | mean weight up | mean weight down |
|---|---:|---:|---:|---:|---:|---:|
| final result (now) | 0.605 [0.567, 0.655] | 0.098 | 15.7% | 0.838 | 0.482 | 0.389 |
| value after 1 plies | 0.559 [0.503, 0.611] | 0.088 | 18.3% | 0.244 | 0.651 | 0.084 |
| value after 2 plies | 0.646 [0.587, 0.685] | 0.263 | 25.7% | 0.192 | 0.272 | 0.292 |
| value after 4 plies | 0.630 [0.586, 0.676] | 0.195 | 24.1% | 0.240 | 0.309 | 0.319 |
| value after 8 plies | 0.675 [0.618, 0.720] | 0.185 | 22.3% | 0.310 | 0.317 | 0.344 |
| blend, lambda 0.5 | 0.620 [0.563, 0.666] | 0.183 | 27.9% | 0.196 | 0.572 | 0.116 |
| blend, lambda 0.8 | 0.657 [0.604, 0.692] | 0.216 | 28.4% | 0.208 | 0.479 | 0.184 |
| blend, lambda 0.9 | 0.675 [0.622, 0.712] | 0.209 | 25.9% | 0.237 | 0.402 | 0.247 |
| blend, lambda 1.0 | 0.675 [0.618, 0.720] | 0.185 | 22.3% | 0.310 | 0.317 | 0.344 |
| network's own probability of the move | 0.686 | 0.240 | | | | |

### R-mxrv 500,000 (the proposed fork point), all shards

6652 moves; 5.2% lose >= .10, 11.8% lose >= .05

| signal | AUC | correlation | push-down on mistakes | RMS | mean weight up | mean weight down |
|---|---:|---:|---:|---:|---:|---:|
| final result (now) | 0.618 [0.585, 0.646] | 0.095 | 16.2% | 0.846 | 0.445 | 0.425 |
| value after 1 plies | 0.612 [0.576, 0.646] | 0.180 | 24.5% | 0.182 | 0.458 | 0.201 |
| value after 2 plies | 0.650 [0.619, 0.685] | 0.252 | 25.8% | 0.181 | 0.292 | 0.304 |
| value after 4 plies | 0.700 [0.659, 0.735] | 0.217 | 25.3% | 0.242 | 0.341 | 0.333 |
| value after 8 plies | 0.673 [0.632, 0.705] | 0.189 | 23.7% | 0.317 | 0.347 | 0.347 |
| blend, lambda 0.5 | 0.665 [0.631, 0.703] | 0.245 | 28.3% | 0.164 | 0.369 | 0.201 |
| blend, lambda 0.8 | 0.701 [0.664, 0.738] | 0.243 | 27.6% | 0.198 | 0.398 | 0.282 |
| blend, lambda 0.9 | 0.692 [0.655, 0.726] | 0.222 | 25.9% | 0.238 | 0.376 | 0.312 |
| blend, lambda 1.0 | 0.673 [0.632, 0.705] | 0.189 | 23.7% | 0.317 | 0.347 | 0.347 |
| network's own probability of the move | 0.704 | 0.263 | | | | |
