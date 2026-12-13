# R-mxrv 782k Ablation Map

Model 20261210-1628-iEMZ (`20261201-mxrv-elite-unlik-latest-step782000.safetensors`), set wide (4,435 puzzles), intact 2,399 solved, build 2921. Intact pass vs production: 0 puzzles differ.

## Whole sites

| unit | method | delta solved | delta pElo (95% interval) | McNemar p |
|---|---|---:|---|---:|
| block0.branch | zero | -1,080 | -556 (-597 to -518) | 4.1e-137 |
| block0.branch | mean | -1,628 | -850 (-885 to -809) | <1e-300 |
| block1.branch | zero | -1,522 | -791 (-834 to -752) | 3.5e-302 |
| block1.branch | mean | -1,796 | -948 (-989 to -900) | <1e-300 |
| block2.branch | zero | -1,665 | -871 (-918 to -830) | <1e-300 |
| block2.branch | mean | -1,682 | -881 (-920 to -840) | <1e-300 |
| block3.branch | zero | -1,522 | -791 (-829 to -754) | 4.8e-303 |
| block3.branch | mean | -1,660 | -868 (-909 to -822) | <1e-300 |
| block4.branch | zero | -1,916 | -1025 (-1066 to -983) | <1e-300 |
| block4.branch | mean | -2,160 | -1221 (-1259 to -1175) | <1e-300 |

## Most costly units (top 30 by delta solved)

| unit | method | delta solved | lost | gained | delta pElo (95% interval) | McNemar p |
|---|---|---:|---:|---:|---|---:|
| block1.branch.ch021 | zero | -2,194 | 2,246 | 52 | -1258 (-1313 to -1219) | <1e-300 |
| block0.branch.ch103 | zero | -1,101 | 1,297 | 196 | -567 (-609 to -533) | 3.4e-199 |
| block2.branch.ch019 | zero | -1,017 | 1,179 | 162 | -523 (-556 to -489) | 6.8e-191 |
| block0.branch.ch011 | zero | -464 | 810 | 346 | -238 (-271 to -204) | 2.2e-43 |
| block0.branch.ch042 | zero | -408 | 711 | 303 | -210 (-241 to -177) | 2e-38 |
| block0.branch.ch053 | mean | -379 | 463 | 84 | -195 (-219 to -172) | 1.9e-64 |
| block1.branch.ch042 | zero | -349 | 744 | 395 | -179 (-215 to -144) | 2.6e-25 |
| block0.branch.ch014 | zero | -341 | 466 | 125 | -175 (-199 to -149) | 3.6e-47 |
| block2.branch.ch051 | mean | -340 | 445 | 105 | -175 (-197 to -151) | 8.7e-51 |
| block0.branch.ch015 | zero | -334 | 851 | 517 | -172 (-207 to -133) | 1.5e-19 |
| block2.branch.ch051 | zero | -324 | 445 | 121 | -167 (-190 to -139) | 1.7e-44 |
| block0.preact.ch017 | zero | -319 | 387 | 68 | -164 (-184 to -141) | 3e-55 |
| block1.preact.ch053 | zero | -315 | 406 | 91 | -162 (-186 to -138) | 1.7e-48 |
| block1.preact.ch053 | mean | -311 | 404 | 93 | -160 (-180 to -140) | 3.2e-47 |
| block3.preact.ch051 | mean | -288 | 414 | 126 | -148 (-173 to -127) | 8.3e-37 |
| block0.preact.ch017 | mean | -287 | 360 | 73 | -148 (-170 to -127) | 1.2e-46 |
| block3.preact.ch051 | zero | -283 | 407 | 124 | -146 (-169 to -124) | 3.6e-36 |
| block4.preact.ch094 | mean | -269 | 388 | 119 | -138 (-155 to -118) | 2.8e-34 |
| block4.preact.ch094 | zero | -267 | 381 | 114 | -137 (-162 to -117) | 1.2e-34 |
| block1.branch.ch018 | zero | -260 | 342 | 82 | -134 (-155 to -113) | 8.1e-39 |
| block0.branch.ch073 | zero | -259 | 557 | 298 | -133 (-160 to -102) | 6e-19 |
| block4.branch.ch067 | zero | -259 | 355 | 96 | -133 (-155 to -113) | 5.5e-36 |
| block4.branch.ch067 | mean | -255 | 354 | 99 | -131 (-158 to -108) | 1.1e-34 |
| block1.branch.ch030 | mean | -238 | 330 | 92 | -122 (-147 to -101) | 1.5e-32 |
| block1.branch.ch030 | zero | -232 | 322 | 90 | -119 (-142 to -96) | 1e-31 |
| block1.branch.ch034 | mean | -229 | 310 | 81 | -118 (-138 to -100) | 1.1e-32 |
| block0.branch.ch069 | zero | -217 | 440 | 223 | -112 (-132 to -84) | 2.6e-17 |
| block2.preact.ch030 | mean | -203 | 286 | 83 | -104 (-122 to -85) | 3.1e-27 |
| block2.branch.ch000 | zero | -193 | 279 | 86 | -99 (-119 to -82) | 6.6e-25 |
| block0.branch.ch019 | zero | -192 | 393 | 201 | -99 (-125 to -73) | 2.7e-15 |

## Constant-offset units (zero costs 100+, mean costs under a quarter of that)

| unit | zero: delta solved | mean: delta solved |
|---|---:|---:|
| block1.branch.ch021 | -2,194 | +23 |
| block0.branch.ch103 | -1,101 | +33 |
| block2.branch.ch019 | -1,017 | +2 |
| block0.branch.ch011 | -464 | +15 |
| block0.branch.ch042 | -408 | +17 |
| block1.branch.ch042 | -349 | +7 |
| block0.branch.ch014 | -341 | +5 |
| block0.branch.ch015 | -334 | +6 |
| block1.branch.ch018 | -260 | +28 |
| block0.branch.ch073 | -259 | -35 |
| block0.branch.ch069 | -217 | -5 |
| block0.branch.ch019 | -192 | -5 |
| block0.branch.ch118 | -190 | +6 |
| block0.branch.ch031 | -155 | +9 |
| block0.branch.ch062 | -126 | -17 |
| block0.branch.ch025 | -119 | -11 |
| block0.branch.ch122 | -112 | +9 |
