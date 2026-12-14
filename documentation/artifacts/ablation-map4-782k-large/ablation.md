# R-mxrv 782k Ablation Map 4 (every site, large set)

Model 20261210-1628-iEMZ (`20261201-mxrv-elite-unlik-latest-step782000.safetensors`), set lichess-large (90,378 puzzles), intact 50,113 solved, build 2943. Intact pass vs production: 0 puzzles differ.

## Whole sites

| unit | method | delta solved | delta pElo (95% interval) | McNemar p |
|---|---|---:|---|---:|
| block0.branch | zero | -23,074 | -537 (-546 to -528) | <1e-300 |
| block0.branch | mean | -34,741 | -826 (-835 to -816) | <1e-300 |
| block1.branch | zero | -31,593 | -744 (-752 to -735) | <1e-300 |
| block1.branch | mean | -37,341 | -898 (-907 to -889) | <1e-300 |
| block2.branch | zero | -34,840 | -828 (-838 to -819) | <1e-300 |
| block2.branch | mean | -34,621 | -822 (-831 to -814) | <1e-300 |
| block3.branch | zero | -32,054 | -756 (-764 to -747) | <1e-300 |
| block3.branch | mean | -34,678 | -824 (-832 to -816) | <1e-300 |
| block4.branch | zero | -39,815 | -972 (-980 to -961) | <1e-300 |
| block4.branch | mean | -45,404 | -1189 (-1198 to -1180) | <1e-300 |

## Most costly units (top 30 by delta solved)

| unit | method | delta solved | lost | gained | delta pElo (95% interval) | McNemar p |
|---|---|---:|---:|---:|---|---:|
| block1.state.ch015 | zero | -48,407 | 48,986 | 579 | -1408 (-1420 to -1398) | <1e-300 |
| block1.state.ch021 | zero | -48,199 | 48,901 | 702 | -1385 (-1397 to -1374) | <1e-300 |
| block1.state.ch042 | zero | -47,234 | 48,103 | 869 | -1301 (-1310 to -1290) | <1e-300 |
| block1.state.ch072 | zero | -45,766 | 46,938 | 1,172 | -1208 (-1217 to -1196) | <1e-300 |
| block1.branch.ch021 | zero | -45,652 | 46,681 | 1,029 | -1202 (-1211 to -1191) | <1e-300 |
| block1.state.ch030 | zero | -44,931 | 46,850 | 1,919 | -1166 (-1175 to -1156) | <1e-300 |
| block0.state.ch103 | zero | -44,732 | 46,242 | 1,510 | -1156 (-1164 to -1147) | <1e-300 |
| block2.state.ch019 | zero | -43,739 | 44,951 | 1,212 | -1112 (-1122 to -1102) | <1e-300 |
| input.plane024 | zero | -40,757 | 43,708 | 2,951 | -1002 (-1012 to -993) | <1e-300 |
| block1.state.ch018 | zero | -32,410 | 35,546 | 3,136 | -765 (-775 to -757) | <1e-300 |
| block2.state.ch069 | zero | -30,793 | 34,048 | 3,255 | -724 (-731 to -716) | <1e-300 |
| block0.state.ch015 | zero | -23,357 | 30,695 | 7,338 | -544 (-553 to -536) | <1e-300 |
| block0.branch.ch103 | zero | -23,305 | 27,107 | 3,802 | -543 (-550 to -536) | <1e-300 |
| input.plane011 | zero | -20,747 | 24,543 | 3,796 | -482 (-489 to -475) | <1e-300 |
| block2.branch.ch019 | zero | -20,680 | 24,193 | 3,513 | -481 (-489 to -474) | <1e-300 |
| block2.state.ch068 | zero | -19,919 | 27,543 | 7,624 | -463 (-472 to -455) | <1e-300 |
| block0.state.ch030 | zero | -18,608 | 25,308 | 6,700 | -432 (-439 to -423) | <1e-300 |
| block2.state.ch015 | zero | -16,916 | 21,920 | 5,004 | -393 (-401 to -385) | <1e-300 |
| input.plane004 | zero | -15,632 | 19,557 | 3,925 | -363 (-370 to -356) | <1e-300 |
| block1.state.ch053 | zero | -13,915 | 20,855 | 6,940 | -323 (-330 to -316) | <1e-300 |
| block0.state.ch042 | zero | -13,175 | 19,823 | 6,648 | -306 (-313 to -299) | <1e-300 |
| block0.state.ch011 | zero | -13,044 | 21,188 | 8,144 | -303 (-310 to -295) | <1e-300 |
| block2.state.ch042 | zero | -12,691 | 20,752 | 8,061 | -295 (-302 to -288) | <1e-300 |
| input.plane003 | zero | -11,819 | 17,737 | 5,918 | -275 (-281 to -268) | <1e-300 |
| input.plane006 | zero | -11,818 | 18,325 | 6,507 | -275 (-282 to -268) | <1e-300 |
| block2.state.ch018 | zero | -11,561 | 18,483 | 6,922 | -269 (-275 to -260) | <1e-300 |
| block4.state.ch002 | mean | -11,433 | 16,309 | 4,876 | -266 (-272 to -260) | <1e-300 |
| block2.state.ch021 | zero | -11,120 | 17,343 | 6,223 | -258 (-266 to -251) | <1e-300 |
| input.plane000 | zero | -10,780 | 18,467 | 7,687 | -250 (-256 to -244) | <1e-300 |
| block3.state.ch069 | zero | -10,734 | 17,183 | 6,449 | -249 (-257 to -243) | <1e-300 |

## Constant-offset units (zero costs 100+, mean costs under a quarter of that)

| unit | zero: delta solved | mean: delta solved |
|---|---:|---:|
| block1.state.ch015 | -48,407 | +57 |
| block1.state.ch021 | -48,199 | +225 |
| block1.state.ch042 | -47,234 | -343 |
| block1.state.ch072 | -45,766 | -36 |
| block1.branch.ch021 | -45,652 | +286 |
| block1.state.ch030 | -44,931 | -4,333 |
| block0.state.ch103 | -44,732 | +287 |
| block2.state.ch019 | -43,739 | -93 |
| block1.state.ch018 | -32,410 | +491 |
| block2.state.ch069 | -30,793 | +3 |
| block0.state.ch015 | -23,357 | -919 |
| block0.branch.ch103 | -23,305 | +471 |
| block2.branch.ch019 | -20,680 | -273 |
| block2.state.ch068 | -19,919 | +523 |
| block0.state.ch030 | -18,608 | -3,580 |
| block2.state.ch015 | -16,916 | +1,138 |
| block1.state.ch053 | -13,915 | -626 |
| block0.state.ch042 | -13,175 | +358 |
| block0.state.ch011 | -13,044 | -975 |
| block2.state.ch042 | -12,691 | -764 |
| block2.state.ch018 | -11,561 | -1,647 |
| block2.state.ch021 | -11,120 | -94 |
| block3.state.ch069 | -10,734 | -204 |
| block0.state.ch014 | -10,139 | +218 |
| block0.state.ch073 | -10,113 | -670 |
| block0.branch.ch011 | -9,972 | -206 |
| block1.state.ch059 | -9,858 | -1,006 |
| block0.branch.ch042 | -9,357 | +423 |
| block0.state.ch069 | -8,902 | -220 |
| block0.state.ch072 | -8,456 | +260 |
| block1.state.ch043 | -8,430 | +223 |
| block0.state.ch021 | -8,284 | -622 |
| block1.branch.ch042 | -8,234 | -91 |
| block2.state.ch103 | -8,078 | -8 |
| block2.state.ch014 | -7,994 | +20 |
| block0.branch.ch015 | -7,935 | -95 |
| block1.state.ch011 | -7,550 | -730 |
| block0.branch.ch014 | -7,375 | +157 |
| block1.state.ch076 | -5,887 | +315 |
| block0.state.ch122 | -5,873 | +251 |
| block1.state.ch019 | -5,842 | -487 |
| block0.state.ch118 | -5,720 | -176 |
| block0.state.ch019 | -5,600 | +34 |
| block1.state.ch121 | -5,495 | +191 |
| block0.branch.ch073 | -5,491 | -575 |
| block1.state.ch069 | -5,358 | -408 |
| block0.state.ch031 | -5,298 | +143 |
| block0.branch.ch069 | -5,094 | -40 |
| block3.state.ch043 | -4,907 | -405 |
| block1.branch.ch018 | -4,820 | +380 |
| block1.state.ch122 | -4,261 | -111 |
| block1.state.ch068 | -4,222 | -11 |
| block2.state.ch082 | -4,149 | -3 |
| block0.branch.ch118 | -3,988 | -28 |
| block0.branch.ch019 | -3,929 | -44 |
| block0.branch.ch072 | -3,786 | +182 |
| block3.state.ch019 | -3,688 | -9 |
| block2.state.ch031 | -3,616 | -133 |
| block0.branch.ch031 | -3,436 | +88 |
| block0.state.ch046 | -3,378 | -344 |
| block1.state.ch103 | -3,332 | +41 |
| block1.state.ch064 | -3,331 | +620 |
| block0.state.ch068 | -3,294 | +108 |
| block2.state.ch098 | -3,156 | +118 |
| block2.state.ch046 | -3,086 | -31 |
| block1.state.ch031 | -3,036 | +166 |
| block0.state.ch067 | -2,838 | -163 |
| block3.state.ch023 | -2,740 | -51 |
| block2.state.ch001 | -2,705 | -120 |
| block0.branch.ch062 | -2,618 | -476 |
| block0.state.ch054 | -2,580 | +155 |
| block2.state.ch108 | -2,571 | -285 |
| block1.state.ch110 | -2,537 | +358 |
| block0.branch.ch122 | -2,489 | +202 |
| block0.state.ch086 | -2,472 | -69 |
| block0.branch.ch025 | -2,463 | -317 |
| block3.state.ch113 | -2,367 | -589 |
| block1.state.ch098 | -2,289 | -80 |
| block0.branch.ch068 | -2,281 | +81 |
| block1.state.ch108 | -2,242 | -28 |
| block0.state.ch020 | -2,224 | +109 |
| block3.state.ch021 | -2,128 | +164 |
| block2.branch.ch014 | -2,117 | -137 |
| block1.state.ch041 | -2,102 | -424 |
| block1.branch.ch072 | -2,101 | -125 |
| block0.state.ch043 | -2,063 | -211 |
| block1.state.ch014 | -2,015 | -24 |
| block2.state.ch101 | -1,984 | -6 |
| block2.state.ch067 | -1,925 | +64 |
| block0.branch.ch027 | -1,916 | -289 |
| block3.state.ch063 | -1,908 | -321 |
| block2.branch.ch069 | -1,901 | -16 |
| block2.branch.ch015 | -1,895 | +181 |
| block2.state.ch080 | -1,895 | +17 |
| block1.state.ch061 | -1,874 | -70 |
| block0.branch.ch063 | -1,783 | -267 |
| block3.state.ch014 | -1,756 | +90 |
| block1.preact.ch071 | -1,682 | -168 |
| block0.mid.ch094 | -1,681 | -400 |
| block2.branch.ch031 | -1,657 | -256 |
| block1.branch.ch025 | -1,606 | -236 |
| block0.state.ch022 | -1,574 | -311 |
| block0.branch.ch086 | -1,557 | -20 |
| block1.branch.ch061 | -1,543 | -101 |
| block0.branch.ch109 | -1,540 | -87 |
| block0.branch.ch020 | -1,530 | +59 |
| block1.state.ch088 | -1,530 | -173 |
| block1.branch.ch076 | -1,493 | +264 |
| block0.branch.ch046 | -1,459 | -217 |
| block1.state.ch070 | -1,441 | +16 |
| block1.state.ch086 | -1,436 | -44 |
| block1.state.ch082 | -1,332 | -303 |
| block0.preact.ch040 | -1,305 | -102 |
| block0.branch.ch045 | -1,230 | -101 |
| block0.mid.ch000 | -1,203 | +26 |
| block0.branch.ch022 | -1,197 | -219 |
| block0.branch.ch067 | -1,193 | -176 |
| block2.state.ch043 | -1,160 | +167 |
| block0.preact.ch092 | -1,132 | -156 |
| block0.branch.ch006 | -1,115 | -208 |
| block0.state.ch121 | -1,112 | -17 |
| block1.state.ch023 | -1,106 | -88 |
| block0.branch.ch090 | -1,073 | -183 |
| block3.state.ch082 | -1,069 | +125 |
| block3.branch.ch096 | -1,067 | -67 |
| block1.branch.ch014 | -1,063 | -123 |
| block1.state.ch036 | -1,062 | -69 |
| block2.branch.ch001 | -1,053 | -153 |
| block2.branch.ch101 | -1,053 | -171 |
| block3.state.ch018 | -1,045 | -15 |
| block2.branch.ch082 | -1,007 | -44 |
| block0.state.ch045 | -996 | +94 |
| block3.branch.ch023 | -994 | -169 |
| block0.state.ch070 | -987 | -218 |
| block3.state.ch032 | -942 | -207 |
| block0.branch.ch070 | -920 | -142 |
| block4.state.ch019 | -909 | -128 |
| block0.branch.ch087 | -885 | -69 |
| block0.state.ch076 | -883 | -182 |
| block1.branch.ch036 | -864 | -55 |
| block2.state.ch109 | -845 | +97 |
| block3.state.ch096 | -841 | -88 |
| block1.branch.ch098 | -827 | -29 |
| block0.state.ch109 | -818 | +57 |
| block2.state.ch099 | -801 | -110 |
| block2.preact.ch018 | -782 | +180 |
| block1.mid.ch062 | -770 | +2 |
| block0.preact.ch109 | -749 | -179 |
| block1.branch.ch121 | -736 | +70 |
| block4.preact.ch061 | -731 | -111 |
| block1.preact.ch061 | -726 | +122 |
| block0.state.ch023 | -724 | -172 |
| block1.branch.ch103 | -724 | -10 |
| block3.state.ch001 | -723 | -3 |
| block2.branch.ch046 | -722 | -37 |
| block1.branch.ch068 | -720 | +9 |
| block0.preact.ch066 | -710 | -112 |
| block2.branch.ch067 | -707 | -20 |
| block0.preact.ch126 | -687 | +23 |
| block0.mid.ch020 | -659 | -135 |
| block1.branch.ch063 | -654 | +74 |
| block0.preact.ch123 | -637 | +21 |
| block1.branch.ch027 | -611 | -29 |
| block0.state.ch117 | -607 | +22 |
| block1.branch.ch070 | -604 | -28 |
| block3.mid.ch098 | -597 | -63 |
| block3.state.ch088 | -576 | +113 |
| block0.branch.ch111 | -571 | -73 |
| block1.preact.ch036 | -555 | -28 |
| block1.branch.ch049 | -554 | -117 |
| block4.preact.ch032 | -552 | -36 |
| stem.ch117 | -547 | -74 |
| block3.branch.ch032 | -543 | -69 |
| block1.preact.ch066 | -533 | -130 |
| block1.mid.ch098 | -532 | -54 |
| block0.mid.ch070 | -526 | -84 |
| block3.state.ch047 | -526 | -63 |
| block0.preact.ch083 | -513 | -51 |
| block1.mid.ch080 | -510 | +98 |
| block1.branch.ch108 | -494 | -36 |
| block2.branch.ch049 | -485 | -80 |
| block1.mid.ch017 | -480 | -112 |
| block1.mid.ch064 | -474 | -109 |
| block4.branch.ch065 | -465 | -110 |
| block0.mid.ch056 | -462 | +0 |
| block2.state.ch027 | -450 | -79 |
| block0.state.ch061 | -444 | +40 |
| block0.mid.ch050 | -425 | +62 |
| block0.mid.ch119 | -425 | -69 |
| block2.preact.ch054 | -423 | -25 |
| block3.state.ch106 | -416 | -83 |
| block3.mid.ch048 | -415 | -12 |
| block3.preact.ch095 | -403 | -58 |
| block1.preact.ch076 | -393 | +83 |
| block4.mid.ch080 | -393 | -58 |
| block1.branch.ch023 | -374 | -57 |
| block3.mid.ch005 | -370 | +59 |
| block1.preact.ch006 | -369 | -7 |
| block2.state.ch085 | -358 | +37 |
| block4.preact.ch064 | -358 | +10 |
| block3.state.ch031 | -354 | +12 |
| block0.mid.ch092 | -344 | -79 |
| block0.branch.ch121 | -340 | -13 |
| block3.mid.ch097 | -324 | +67 |
| block3.state.ch007 | -312 | -75 |
| block3.branch.ch106 | -305 | -71 |
| block0.mid.ch042 | -294 | -28 |
| block3.preact.ch047 | -289 | -57 |
| block0.branch.ch065 | -285 | -61 |
| block2.state.ch062 | -273 | -9 |
| block3.mid.ch080 | -271 | -29 |
| block3.state.ch000 | -267 | +52 |
| stem.ch007 | -264 | -38 |
| block2.mid.ch012 | -262 | +30 |
| block3.preact.ch127 | -256 | +35 |
| block1.preact.ch002 | -251 | +61 |
| block3.state.ch078 | -251 | -58 |
| block4.preact.ch103 | -251 | -25 |
| block3.branch.ch113 | -247 | -13 |
| block2.mid.ch058 | -244 | -47 |
| block1.mid.ch081 | -240 | -21 |
| block1.preact.ch090 | -238 | +23 |
| stem.ch121 | -237 | +28 |
| block0.preact.ch007 | -236 | +9 |
| block0.preact.ch065 | -225 | +36 |
| block2.preact.ch100 | -225 | -55 |
| block3.branch.ch001 | -224 | -29 |
| stem.ch085 | -223 | +5 |
| block3.branch.ch064 | -221 | -32 |
| block2.branch.ch080 | -220 | +3 |
| block0.branch.ch078 | -219 | +14 |
| block3.mid.ch064 | -211 | +40 |
| block0.mid.ch100 | -210 | +20 |
| block3.mid.ch114 | -210 | -16 |
| block2.preact.ch056 | -208 | -48 |
| block3.mid.ch123 | -207 | -1 |
| tower.ch007 | -207 | +49 |
| block1.mid.ch054 | -204 | -23 |
| block0.mid.ch090 | -202 | -16 |
| block3.branch.ch018 | -202 | -50 |
| block2.state.ch060 | -190 | -5 |
| block2.branch.ch058 | -189 | -43 |
| block2.branch.ch088 | -189 | +31 |
| block1.preact.ch034 | -188 | -27 |
| block4.state.ch091 | -188 | +4 |
| block3.preact.ch036 | -186 | -26 |
| block3.mid.ch042 | -184 | -13 |
| block2.state.ch088 | -177 | +1 |
| block1.branch.ch119 | -174 | +39 |
| block3.preact.ch107 | -173 | +25 |
| block0.branch.ch038 | -172 | -22 |
| block1.preact.ch074 | -167 | -30 |
| block3.state.ch037 | -166 | -21 |
| block4.preact.ch106 | -161 | +31 |
| block0.preact.ch010 | -160 | -31 |
| block1.mid.ch093 | -158 | -13 |
| stem.ch098 | -157 | -27 |
| block2.branch.ch041 | -157 | -36 |
| block4.mid.ch062 | -155 | -29 |
| block1.preact.ch038 | -153 | -13 |
| block0.mid.ch057 | -152 | -23 |
| block1.mid.ch032 | -151 | +14 |
| block1.mid.ch092 | -151 | -17 |
| block4.preact.ch054 | -139 | -13 |
| block0.mid.ch049 | -135 | -9 |
| block3.branch.ch078 | -135 | +19 |
| block3.state.ch027 | -131 | +23 |
| block3.state.ch034 | -131 | +0 |
| stem.ch072 | -130 | -21 |
| block1.mid.ch013 | -128 | -30 |
| block3.branch.ch034 | -124 | -19 |
| block4.preact.ch013 | -124 | +14 |
| block0.preact.ch121 | -123 | +0 |
| stem.ch016 | -115 | -24 |
| block2.branch.ch107 | -111 | -15 |
| block0.branch.ch117 | -106 | -11 |
| block4.preact.ch031 | -105 | -5 |
| block1.preact.ch055 | -101 | -11 |
| block4.state.ch093 | -101 | +0 |
| block1.mid.ch083 | -100 | +2 |
| block2.state.ch107 | -100 | -15 |
