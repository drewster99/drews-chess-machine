# File-every-block 80k Ablation Map

Model 20261212-1089-jjij (`20261211-mxrv-file-every-block-step0-latest-step80000.safetensors`), set wide (4,435 puzzles), intact 1,701 solved, build 2936. Intact pass vs production: 0 puzzles differ.

## Whole sites

| unit | method | delta solved | delta pElo (95% interval) | McNemar p |
|---|---|---:|---|---:|
| block0.branch | zero | -962 | -509 (-551 to -468) | 3.4e-145 |
| block0.branch | mean | -1,023 | -545 (-580 to -512) | 2.7e-173 |
| engram.engram0.rows.head0 | zero | -3 | -2 (-11 to +7) | 0.824 |
| engram.engram0.rows.head1 | zero | +8 | +4 (-5 to +15) | 0.428 |
| engram.engram0.rows.head2 | zero | +17 | +9 (+1 to +20) | 0.107 |
| engram.engram0.rows.set.ray_file | zero | +24 | +12 (+2 to +25) | 0.060 |
| engram.engram0 | zero | +24 | +12 (+1 to +25) | 0.060 |
| engram.engram0 | mean | -16 | -8 (-20 to +4) | 0.236 |
| engram.engram0.gate | zero | +24 | +12 (-1 to +24) | 0.060 |
| engram.engram0.gate | mean | +8 | +4 (-5 to +12) | 0.403 |
| block1.branch | zero | -1,451 | -852 (-892 to -817) | <1e-300 |
| block1.branch | mean | -1,311 | -733 (-780 to -693) | 1.9e-277 |
| engram.engram1.rows.head0 | zero | -8 | -4 (-12 to +5) | 0.403 |
| engram.engram1.rows.head1 | zero | -11 | -6 (-13 to +5) | 0.260 |
| engram.engram1.rows.head2 | zero | +8 | +4 (-5 to +14) | 0.434 |
| engram.engram1.rows.set.ray_file | zero | -6 | -3 (-13 to +8) | 0.621 |
| engram.engram1 | zero | -6 | -3 (-13 to +10) | 0.621 |
| engram.engram1 | mean | -17 | -9 (-19 to +2) | 0.149 |
| engram.engram1.gate | zero | -6 | -3 (-13 to +8) | 0.621 |
| engram.engram1.gate | mean | -9 | -5 (-11 to +3) | 0.262 |
| block2.branch | zero | -1,140 | -616 (-653 to -579) | 3.7e-220 |
| block2.branch | mean | -1,315 | -736 (-771 to -696) | 1.7e-278 |
| engram.engram2.rows.head0 | zero | +2 | +1 (-6 to +9) | 0.899 |
| engram.engram2.rows.head1 | zero | -5 | -3 (-9 to +5) | 0.583 |
| engram.engram2.rows.head2 | zero | -16 | -8 (-16 to -2) | 0.036 |
| engram.engram2.rows.set.ray_file | zero | -17 | -9 (-19 to +0) | 0.093 |
| engram.engram2 | zero | -17 | -9 (-18 to +1) | 0.093 |
| engram.engram2 | mean | -21 | -11 (-20 to -3) | 0.033 |
| engram.engram2.gate | zero | -17 | -9 (-20 to +1) | 0.093 |
| engram.engram2.gate | mean | +3 | +2 (-6 to +8) | 0.775 |
| block3.branch | zero | -1,245 | -685 (-724 to -648) | 3.5e-260 |
| block3.branch | mean | -1,430 | -831 (-879 to -791) | <1e-300 |
| engram.engram3.rows.head0 | zero | -7 | -4 (-10 to +3) | 0.401 |
| engram.engram3.rows.head1 | zero | -10 | -5 (-11 to +2) | 0.237 |
| engram.engram3.rows.head2 | zero | -18 | -9 (-16 to -2) | 0.025 |
| engram.engram3.rows.set.ray_file | zero | -20 | -10 (-21 to +2) | 0.054 |
| engram.engram3 | zero | -20 | -10 (-20 to -2) | 0.054 |
| engram.engram3 | mean | -39 | -20 (-30 to -10) | 0.00015 |
| engram.engram3.gate | zero | -20 | -10 (-20 to -0) | 0.054 |
| engram.engram3.gate | mean | -19 | -10 (-17 to -3) | 0.011 |
| block4.branch | zero | -1,133 | -612 (-649 to -570) | 6.7e-207 |
| block4.branch | mean | -1,501 | -905 (-940 to -855) | <1e-300 |
| engram.engram4.rows.head0 | zero | -46 | -24 (-37 to -13) | 5.1e-05 |
| engram.engram4.rows.head1 | zero | -9 | -5 (-12 to +4) | 0.356 |
| engram.engram4.rows.head2 | zero | -43 | -22 (-31 to -11) | 5.5e-05 |
| engram.engram4.rows.set.ray_file | zero | -63 | -32 (-44 to -19) | 1e-06 |
| engram.engram4 | zero | -63 | -32 (-45 to -20) | 1e-06 |
| engram.engram4 | mean | -65 | -33 (-47 to -21) | 8.6e-07 |
| engram.engram4.gate | zero | -63 | -32 (-48 to -20) | 1e-06 |
| engram.engram4.gate | mean | -50 | -26 (-36 to -16) | 1.3e-06 |

## Most costly units (top 30 by delta solved)

| unit | method | delta solved | lost | gained | delta pElo (95% interval) | McNemar p |
|---|---|---:|---:|---:|---|---:|
| block1.state.ch021 | zero | -1,572 | 1,617 | 45 | -1001 (-1054 to -944) | <1e-300 |
| block1.branch.ch021 | zero | -1,512 | 1,578 | 66 | -918 (-963 to -877) | <1e-300 |
| input.plane024 | zero | -1,265 | 1,432 | 167 | -699 (-737 to -660) | 9.3e-251 |
| block2.state.ch019 | zero | -1,021 | 1,143 | 122 | -544 (-577 to -511) | 2.4e-208 |
| block1.state.ch042 | zero | -630 | 920 | 290 | -327 (-361 to -295) | 1.1e-76 |
| block0.state.ch043 | zero | -505 | 739 | 234 | -262 (-295 to -228) | 1.4e-61 |
| block2.state.ch021 | zero | -470 | 684 | 214 | -243 (-271 to -217) | 6.1e-58 |
| block2.state.ch043 | zero | -468 | 704 | 236 | -242 (-270 to -216) | 1.1e-54 |
| block0.branch.ch043 | zero | -461 | 669 | 208 | -239 (-265 to -213) | 4e-57 |
| input.plane011 | zero | -453 | 660 | 207 | -234 (-262 to -207) | 8.5e-56 |
| block2.branch.ch019 | zero | -433 | 537 | 104 | -224 (-249 to -201) | 3.1e-71 |
| input.plane004 | zero | -410 | 554 | 144 | -212 (-236 to -188) | 1.5e-57 |
| tower.ch120 | zero | -379 | 552 | 173 | -196 (-229 to -170) | 5.9e-47 |
| input.plane003 | zero | -376 | 580 | 204 | -194 (-222 to -160) | 1.5e-42 |
| block3.state.ch043 | zero | -345 | 479 | 134 | -178 (-204 to -151) | 2e-46 |
| block4.state.ch120 | mean | -338 | 507 | 169 | -174 (-203 to -151) | 4.2e-40 |
| block2.state.ch042 | zero | -334 | 580 | 246 | -172 (-205 to -139) | 6.9e-32 |
| tower.ch067 | zero | -329 | 473 | 144 | -170 (-194 to -149) | 7.8e-42 |
| tower.ch120 | mean | -327 | 485 | 158 | -169 (-193 to -147) | 1.5e-39 |
| block1.state.ch034 | mean | -312 | 438 | 126 | -161 (-181 to -141) | 2.4e-41 |
| input.plane000 | zero | -300 | 655 | 355 | -155 (-184 to -118) | 2.6e-21 |
| block4.state.ch067 | mean | -297 | 438 | 141 | -153 (-177 to -127) | 2.2e-36 |
| block2.state.ch015 | zero | -291 | 430 | 139 | -150 (-178 to -123) | 1.5e-35 |
| block4.state.ch068 | mean | -290 | 474 | 184 | -150 (-171 to -123) | 2.1e-30 |
| tower.ch011 | zero | -290 | 445 | 155 | -150 (-176 to -127) | 2e-33 |
| tower.ch068 | zero | -289 | 476 | 187 | -149 (-178 to -123) | 5.7e-30 |
| policy.pre.ch004 | zero | -288 | 449 | 161 | -149 (-168 to -127) | 2.1e-32 |
| block4.state.ch120 | zero | -287 | 428 | 141 | -148 (-171 to -125) | 1.4e-34 |
| block1.branch.ch034 | mean | -284 | 408 | 124 | -146 (-166 to -126) | 2.4e-36 |
| block4.branch.ch120 | mean | -282 | 414 | 132 | -145 (-171 to -122) | 7.2e-35 |

## Constant-offset units (zero costs 100+, mean costs under a quarter of that)

| unit | zero: delta solved | mean: delta solved |
|---|---:|---:|
| block1.state.ch021 | -1,572 | +25 |
| block1.branch.ch021 | -1,512 | +21 |
| block2.state.ch019 | -1,021 | +8 |
| block1.state.ch042 | -630 | +16 |
| block0.state.ch043 | -505 | -11 |
| block2.state.ch021 | -470 | +4 |
| block2.state.ch043 | -468 | -18 |
| block0.branch.ch043 | -461 | -64 |
| block2.branch.ch019 | -433 | -22 |
| block3.state.ch043 | -345 | -61 |
| block2.state.ch042 | -334 | -11 |
| block2.state.ch015 | -291 | +28 |
| block1.state.ch043 | -251 | -45 |
| block3.state.ch015 | -213 | +45 |
| block1.state.ch019 | -211 | +7 |
| block3.state.ch019 | -197 | +11 |
| block0.state.ch020 | -191 | +9 |
| block1.state.ch104 | -165 | -24 |
| block0.branch.ch020 | -154 | +2 |
| block2.state.ch082 | -147 | -13 |
| block1.preact.ch059 | -145 | +12 |
| block1.state.ch103 | -145 | +6 |
| block1.state.ch072 | -143 | -18 |
| block0.branch.ch103 | -131 | +15 |
| block1.state.ch122 | -129 | +16 |
| block2.state.ch001 | -124 | -20 |
| block1.state.ch045 | -122 | -29 |
| block2.branch.ch043 | -121 | -12 |
| block2.state.ch045 | -119 | -29 |
| block2.state.ch059 | -119 | -17 |
| block2.state.ch063 | -119 | -17 |
| block3.state.ch045 | -113 | -18 |
| block3.state.ch113 | -113 | -24 |
| block0.state.ch042 | -110 | +16 |
| block0.state.ch099 | -109 | -7 |
| block0.state.ch069 | -106 | -5 |
| block1.mid.ch069 | -106 | -25 |
| block0.state.ch021 | -104 | -4 |
| block1.state.ch065 | -104 | -19 |
