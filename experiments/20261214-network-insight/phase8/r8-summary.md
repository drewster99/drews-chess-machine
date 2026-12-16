sample 1024 puzzles; build 3111

| Ablated site | Passes | Downstream sites | Network vs production | Null-pass floor | Median relative L2 at the next site (zero / mean) | Resolved at the next site | Largest relative L2 at the tower (unit) |
|---|---:|---:|---|---:|---|---:|---|
| block0.branch | 258 | 21 | 11 of 1024 (allowed) | 0.0118 | block0.state: 0.039 / 0.018 | 84 % | tower: 0.799 (block0.branch.zero) |
| block0.mid | 256 | 22 | 8 of 1024 (allowed) | 0.0119 | block0.branch: 0.027 / 0.022 | 100 % | tower: 0.124 (block0.mid.ch113.zero) |
| block0.preact | 256 | 23 | 8 of 1024 (allowed) | 0.0119 | block0.mid: 0.062 / 0.051 | 100 % | tower: 0.128 (block0.preact.ch116.zero) |
| block0.state | 256 | 20 | 6 of 1024 (allowed) | 0.0106 | block1.preact: 0.113 / 0.079 | 1 % | tower: 0.983 (block0.state.ch103.zero) |
| block1.branch | 258 | 17 | 8 of 1024 (allowed) | 0.0106 | block1.state: 0.025 / 0.018 | 77 % | tower: 1.033 (block1.branch.ch021.zero) |
| block1.mid | 256 | 18 | 6 of 1024 (allowed) | 0.0106 | block1.branch: 0.041 / 0.037 | 100 % | tower: 0.228 (block1.mid.ch049.zero) |
| block1.preact | 256 | 19 | 6 of 1024 (allowed) | 0.0106 | block1.mid: 0.073 / 0.066 | 100 % | tower: 0.116 (block1.preact.ch096.zero) |
| block1.state | 256 | 16 | 9 of 1024 (allowed) | 0.00703 | block2.preact: 0.121 / 0.083 | 1 % | tower: 1.488 (block1.state.ch015.zero) |
| block2.branch | 258 | 13 | 8 of 1024 (allowed) | 0.00705 | block2.state: 0.025 / 0.018 | 79 % | tower: 0.658 (block2.branch.zero) |
| block2.mid | 256 | 14 | 8 of 1024 (allowed) | 0.00703 | block2.branch: 0.044 / 0.040 | 100 % | tower: 0.097 (block2.mid.ch107.zero) |
| block2.preact | 256 | 15 | 8 of 1024 (allowed) | 0.00703 | block2.mid: 0.074 / 0.069 | 100 % | tower: 0.110 (block2.preact.ch021.mean) |
| block2.state | 256 | 12 | 7 of 1024 (allowed) | 0.00675 | block3.preact: 0.114 / 0.084 | 1 % | tower: 1.075 (block2.state.ch019.zero) |
| block3.branch | 258 | 9 | 8 of 1024 (allowed) | 0.00678 | block3.state: 0.032 / 0.026 | 79 % | tower: 0.723 (block3.branch.zero) |
| block3.mid | 256 | 10 | 6 of 1024 (allowed) | 0.00676 | block3.branch: 0.054 / 0.048 | 100 % | tower: 0.123 (block3.mid.ch022.zero) |
| block3.preact | 256 | 11 | 6 of 1024 (allowed) | 0.00676 | block3.mid: 0.072 / 0.067 | 100 % | tower: 0.148 (block3.preact.ch019.zero) |
| block3.state | 256 | 8 | 10 of 1024 (allowed) | 0.00611 | block4.preact: 0.109 / 0.079 | 1 % | tower: 0.725 (block3.state.ch069.zero) |
| block4.branch | 258 | 5 | 4 of 1024 (allowed) | 0.00608 | block4.state: 0.049 / 0.039 | 94 % | tower: 1.042 (block4.branch.zero) |
| block4.mid | 256 | 6 | 7 of 1024 (allowed) | 0.00608 | block4.branch: 0.047 / 0.039 | 100 % | tower: 0.103 (block4.mid.ch107.zero) |
| block4.preact | 256 | 7 | 7 of 1024 (allowed) | 0.00608 | block4.mid: 0.068 / 0.060 | 100 % | tower: 0.284 (block4.preact.ch090.mean) |
| block4.state | 256 | 4 | 4 of 1024 (allowed) | 0.00262 | tower: 0.090 / 0.069 | 1 % | tower: 0.278 (block4.state.ch002.zero) |
| input | 25 | 25 | 12 of 1024 (allowed) | 0.0126 | stem: 0.161 / — | 72 % | tower: 0.977 (input.plane024.zero) |
| policy.pre | 256 | 0 | not run | — | — | — | — |
| stem | 256 | 24 | 8 of 1024 (allowed) | 0.0118 | block0.preact: 0.091 / 0.074 | 1 % | tower: 0.188 (stem.ch116.zero) |
| tower | 256 | 3 | 0 of 1024 | 0.00114 | policy.pre: 0.095 / 0.077 | 100 % | value.fc1: 0.535 (tower.ch037.zero) |
| value.conv | 48 | 1 | 0 of 1024 | 0 | value.fc1: 0.167 / 0.134 | 100 % | value.fc1: 0.440 (value.conv.ch002.zero) |
| value.fc1 | 256 | 0 | not run | — | — | — | — |
