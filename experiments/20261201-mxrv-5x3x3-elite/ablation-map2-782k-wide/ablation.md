# R-mxrv 782k Ablation Map 2

Model 20261210-1628-iEMZ (`20261201-mxrv-elite-unlik-latest-step782000.safetensors`), set wide (4,435 puzzles), intact 2,399 solved, build 2926. Intact pass vs production: 0 puzzles differ.

## Whole sites

| unit | method | delta solved | delta pElo (95% interval) | McNemar p |
|---|---|---:|---|---:|

## Most costly units (top 30 by delta solved)

| unit | method | delta solved | lost | gained | delta pElo (95% interval) | McNemar p |
|---|---|---:|---:|---:|---|---:|
| block1.state.ch015 | zero | -2,306 | 2,343 | 37 | -1427 (-1485 to -1375) | <1e-300 |
| block1.state.ch021 | zero | -2,305 | 2,344 | 39 | -1425 (-1481 to -1371) | <1e-300 |
| block1.state.ch042 | zero | -2,259 | 2,297 | 38 | -1342 (-1392 to -1300) | <1e-300 |
| block1.state.ch072 | zero | -2,199 | 2,254 | 55 | -1263 (-1311 to -1214) | <1e-300 |
| block1.state.ch030 | zero | -2,142 | 2,216 | 74 | -1203 (-1247 to -1163) | <1e-300 |
| block0.state.ch103 | zero | -2,132 | 2,205 | 73 | -1194 (-1239 to -1156) | <1e-300 |
| block2.state.ch019 | zero | -2,122 | 2,171 | 49 | -1184 (-1224 to -1142) | <1e-300 |
| input.plane024 | zero | -1,969 | 2,114 | 145 | -1062 (-1110 to -1022) | <1e-300 |
| block1.state.ch018 | zero | -1,523 | 1,686 | 163 | -791 (-828 to -754) | 5.7e-319 |
| block2.state.ch069 | zero | -1,468 | 1,627 | 159 | -761 (-800 to -725) | 1.4e-306 |
| block0.state.ch015 | zero | -1,113 | 1,471 | 358 | -573 (-620 to -534) | 8.9e-160 |
| input.plane011 | zero | -989 | 1,180 | 191 | -509 (-539 to -472) | 3.5e-174 |
| block2.state.ch068 | zero | -954 | 1,294 | 340 | -491 (-532 to -447) | 7e-131 |
| block0.state.ch030 | zero | -924 | 1,246 | 322 | -475 (-511 to -432) | 3.7e-128 |
| block2.state.ch015 | zero | -785 | 1,029 | 244 | -403 (-437 to -369) | 6.4e-115 |
| input.plane004 | zero | -703 | 900 | 197 | -361 (-393 to -334) | 9e-108 |
| block1.state.ch053 | zero | -654 | 991 | 337 | -336 (-373 to -299) | 6.3e-75 |
| block0.state.ch011 | zero | -609 | 995 | 386 | -313 (-344 to -270) | 3.3e-62 |
| block2.state.ch042 | zero | -605 | 999 | 394 | -311 (-345 to -272) | 7.8e-61 |
| input.plane003 | zero | -573 | 887 | 314 | -294 (-327 to -258) | 1.1e-63 |
| block0.state.ch042 | zero | -573 | 902 | 329 | -294 (-327 to -262) | 4.9e-62 |
| block4.state.ch002 | mean | -539 | 783 | 244 | -277 (-308 to -242) | 2.1e-66 |
| input.plane006 | zero | -538 | 858 | 320 | -276 (-304 to -243) | 3.4e-57 |
| block2.state.ch018 | zero | -508 | 852 | 344 | -261 (-299 to -225) | 3.6e-50 |
| block3.state.ch069 | zero | -502 | 822 | 320 | -258 (-289 to -222) | 2.2e-51 |
| input.plane000 | zero | -497 | 888 | 391 | -255 (-290 to -219) | 7.5e-45 |
| block2.state.ch049 | zero | -493 | 717 | 224 | -253 (-279 to -223) | 9.2e-61 |
| block0.state.ch014 | zero | -491 | 616 | 125 | -252 (-279 to -224) | 9.3e-79 |
| block2.state.ch021 | zero | -487 | 797 | 310 | -250 (-285 to -216) | 6.1e-50 |
| block0.state.ch073 | zero | -481 | 836 | 355 | -247 (-283 to -216) | 3.4e-45 |

## Constant-offset units (zero costs 100+, mean costs under a quarter of that)

| unit | zero: delta solved | mean: delta solved |
|---|---:|---:|
| block1.state.ch015 | -2,306 | -2 |
| block1.state.ch021 | -2,305 | +25 |
| block1.state.ch042 | -2,259 | -15 |
| block1.state.ch072 | -2,199 | +3 |
| block1.state.ch030 | -2,142 | -241 |
| block0.state.ch103 | -2,132 | +7 |
| block2.state.ch019 | -2,122 | -4 |
| block1.state.ch018 | -1,523 | +40 |
| block2.state.ch069 | -1,468 | +2 |
| block0.state.ch015 | -1,113 | -40 |
| block2.state.ch068 | -954 | +37 |
| block0.state.ch030 | -924 | -157 |
| block2.state.ch015 | -785 | +76 |
| block1.state.ch053 | -654 | -24 |
| block0.state.ch011 | -609 | -25 |
| block2.state.ch042 | -605 | -35 |
| block0.state.ch042 | -573 | +16 |
| block2.state.ch018 | -508 | -73 |
| block3.state.ch069 | -502 | -7 |
| block0.state.ch014 | -491 | +10 |
| block2.state.ch021 | -487 | -10 |
| block0.state.ch073 | -481 | -34 |
| block1.state.ch059 | -479 | -41 |
| block0.state.ch069 | -416 | -16 |
| block1.state.ch043 | -394 | +11 |
| block0.state.ch021 | -391 | -15 |
| block2.state.ch103 | -381 | +12 |
| block0.state.ch072 | -376 | +25 |
| block2.state.ch014 | -370 | -4 |
| block1.state.ch011 | -316 | -35 |
| block1.state.ch019 | -264 | -16 |
| block1.state.ch076 | -261 | +17 |
| block0.state.ch031 | -259 | -7 |
| block0.state.ch118 | -259 | -3 |
| block0.state.ch122 | -259 | +7 |
| block0.state.ch019 | -253 | +11 |
| block1.state.ch121 | -245 | +4 |
| block3.state.ch043 | -243 | -10 |
| block1.state.ch069 | -242 | -11 |
| block1.state.ch091 | -195 | -44 |
| block3.state.ch049 | -185 | -37 |
| block1.state.ch103 | -184 | +4 |
| block1.state.ch068 | -181 | -10 |
| block1.state.ch122 | -179 | -8 |
| block2.state.ch082 | -175 | +2 |
| block3.state.ch019 | -163 | +1 |
| block1.state.ch064 | -160 | +29 |
| block0.state.ch068 | -151 | +1 |
| block2.state.ch046 | -150 | +2 |
| block0.state.ch046 | -146 | -15 |
| block2.state.ch031 | -144 | -8 |
| block2.state.ch001 | -143 | -2 |
| block2.state.ch098 | -143 | +19 |
| block3.state.ch023 | -142 | -5 |
| block0.state.ch067 | -133 | -16 |
| block1.state.ch110 | -129 | +28 |
| block1.state.ch031 | -126 | +13 |
| block1.state.ch014 | -123 | +0 |
| block0.state.ch086 | -122 | +3 |
| block1.state.ch041 | -117 | -16 |
| block2.state.ch108 | -108 | -3 |
| block0.state.ch054 | -107 | +16 |
| block1.state.ch108 | -107 | +9 |
| block1.state.ch098 | -106 | -3 |
| block3.state.ch113 | -104 | -4 |
| block0.state.ch020 | -102 | +13 |
