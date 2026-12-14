# 2026-12-13 theme table re-derived under ST2

Run: `/Users/andrew/Library/Application Support/DrewsChessMachine/Ablation/map4-782k-large`. Points are percentage points of solve rate. `f-o` = filtered - overall (the 2026-12-13 rule, cells at q < 0.01); `contrast` = the tag against its complement (ST2, flagged at q <= 0.05 and |contrast| >= 1 pt). Single units only.

## zero ablation

### The four 2026-12-13 rows

| unit | tag | puzzles | lost | gained | cell q | f-o | contrast | contrast q | flagged | rank f-o | rank contrast |
|---|---|---|---|---|---|---|---|---|---|---|---|
| block2.state.ch011 | promotion | 7788 | 1019 | 460 | 8.75e-47 | -6.75 | -7.38 | 4.47e-45 | yes | 42 of 622 | 42 of 550 |
| block0.state.ch035 | zugzwang | 504 | 122 | 37 | 4.66e-10 | -17.27 | -17.37 | 8.45e-11 | yes | 15 of 107 | 15 of 382 |
| block0.state.ch018 | mate | 26016 | 2858 | 1787 | 2.34e-53 | -3.57 | -5.01 | 2.90e-57 | yes | 28 of 1585 | 28 of 442 |
| block2.state.ch073 | hangingPiece | 6788 | 698 | 239 | 6.18e-51 | -7.84 | -8.47 | 5.61e-71 | yes | 41 of 775 | 41 of 615 |

### `promotion`: the 10 most negative units by each rule

| rank | f-o (2026-12-13) | contrast (ST2) |
|---|---|---|
| 1 | input.plane000 (-37.13) | input.plane000 (-40.64) |
| 2 | block1.state.ch043 (-26.02) | block1.state.ch043 (-28.48) |
| 3 | policy.pre.ch052 (-25.78) | policy.pre.ch052 (-28.21) |
| 4 | policy.pre.ch004 (-25.74) | policy.pre.ch004 (-28.16) |
| 5 | block1.state.ch059 (-24.17) | block1.state.ch059 (-26.45) |
| 6 | policy.pre.ch112 (-22.12) | policy.pre.ch112 (-24.21) |
| 7 | block0.state.ch021 (-17.86) | block0.state.ch021 (-19.55) |
| 8 | block4.state.ch024 (-17.47) | block4.state.ch024 (-19.11) |
| 9 | tower.ch024 (-16.85) | tower.ch024 (-18.44) |
| 10 | block0.state.ch011 (-16.70) | block0.state.ch011 (-18.28) |

In the old top 10 only: none. In the ST2 top 10 only: none. Units at cell q < 0.01: 622; flagged contrasts: 550.

### `zugzwang`: the 10 most negative units by each rule

| rank | f-o (2026-12-13) | contrast (ST2) |
|---|---|---|
| 1 | input.plane005 (-39.37) | input.plane005 (-39.59) |
| 2 | block2.state.ch103 (-25.19) | block2.state.ch103 (-25.33) |
| 3 | block1.state.ch011 (-22.60) | block1.state.ch011 (-22.73) |
| 4 | policy.pre.ch116 (-21.60) | policy.pre.ch116 (-21.72) |
| 5 | block0.state.ch030 (-21.28) | block0.state.ch030 (-21.40) |
| 6 | input.plane000 (-21.21) | input.plane000 (-21.33) |
| 7 | policy.pre.ch052 (-21.11) | policy.pre.ch052 (-21.23) |
| 8 | block0.state.ch042 (-20.14) | block0.state.ch042 (-20.26) |
| 9 | block0.state.ch011 (-19.69) | block0.state.ch011 (-19.80) |
| 10 | block0.branch.ch011 (-19.32) | block0.branch.ch011 (-19.43) |

In the old top 10 only: none. In the ST2 top 10 only: none. Units at cell q < 0.01: 107; flagged contrasts: 382.

### `mate`: the 10 most negative units by each rule

| rank | f-o (2026-12-13) | contrast (ST2) |
|---|---|---|
| 1 | input.plane011 (-15.59) | input.plane011 (-21.90) |
| 2 | input.plane004 (-12.29) | input.plane004 (-17.26) |
| 3 | block2.state.ch051 (-6.64) | block2.state.ch051 (-9.32) |
| 4 | block2.branch.ch051 (-6.43) | block2.branch.ch051 (-9.02) |
| 5 | stem.ch017 (-6.40) | stem.ch017 (-8.99) |
| 6 | block1.preact.ch053 (-6.36) | block1.preact.ch053 (-8.93) |
| 7 | block3.preact.ch051 (-6.21) | block3.preact.ch051 (-8.73) |
| 8 | block0.preact.ch017 (-5.78) | block0.preact.ch017 (-8.12) |
| 9 | input.plane003 (-5.44) | input.plane003 (-7.64) |
| 10 | block0.mid.ch059 (-5.16) | block0.mid.ch059 (-7.24) |

In the old top 10 only: none. In the ST2 top 10 only: none. Units at cell q < 0.01: 1585; flagged contrasts: 442.

### `hangingPiece`: the 10 most negative units by each rule

| rank | f-o (2026-12-13) | contrast (ST2) |
|---|---|---|
| 1 | block1.state.ch030 (-25.45) | block1.state.ch030 (-27.51) |
| 2 | block0.state.ch103 (-20.89) | block0.state.ch103 (-22.59) |
| 3 | block1.state.ch015 (-20.64) | block1.state.ch015 (-22.32) |
| 4 | block0.state.ch030 (-18.58) | block0.state.ch030 (-20.09) |
| 5 | block2.state.ch068 (-18.25) | block2.state.ch068 (-19.73) |
| 6 | block1.state.ch021 (-17.94) | block1.state.ch021 (-19.40) |
| 7 | block1.state.ch042 (-17.48) | block1.state.ch042 (-18.90) |
| 8 | block1.state.ch072 (-16.02) | block1.state.ch072 (-17.32) |
| 9 | input.plane009 (-15.41) | input.plane009 (-16.66) |
| 10 | input.plane008 (-14.03) | input.plane008 (-15.17) |

In the old top 10 only: none. In the ST2 top 10 only: none. Units at cell q < 0.01: 775; flagged contrasts: 615.

## mean ablation

### The four 2026-12-13 rows

| unit | tag | puzzles | lost | gained | cell q | f-o | contrast | contrast q | flagged | rank f-o | rank contrast |
|---|---|---|---|---|---|---|---|---|---|---|---|
| block2.state.ch011 | promotion | 7788 | 75 | 74 | 1.00e+00 | +0.19 | +0.21 | 1.00e+00 | no | - of 408 | - of 392 |
| block0.state.ch035 | zugzwang | 504 | 6 | 5 | 1.00e+00 | -0.12 | -0.12 | 1.00e+00 | no | - of 44 | - of 296 |
| block0.state.ch018 | mate | 26016 | 1068 | 1018 | 1.00e+00 | +0.60 | +0.84 | 1.91e-03 | no | - of 1294 | - of 331 |
| block2.state.ch073 | hangingPiece | 6788 | 603 | 121 | 4.22e-75 | -6.57 | -7.10 | 2.69e-68 | yes | 13 of 633 | 13 of 431 |

### `promotion`: the 10 most negative units by each rule

| rank | f-o (2026-12-13) | contrast (ST2) |
|---|---|---|
| 1 | policy.pre.ch052 (-25.80) | policy.pre.ch052 (-28.23) |
| 2 | policy.pre.ch004 (-25.74) | policy.pre.ch004 (-28.17) |
| 3 | policy.pre.ch112 (-22.02) | policy.pre.ch112 (-24.09) |
| 4 | block4.state.ch024 (-17.37) | block4.state.ch024 (-19.01) |
| 5 | tower.ch024 (-14.82) | tower.ch024 (-16.21) |
| 6 | policy.pre.ch081 (-13.28) | policy.pre.ch081 (-14.54) |
| 7 | block3.state.ch024 (-12.55) | block3.state.ch024 (-13.73) |
| 8 | policy.pre.ch077 (-10.27) | policy.pre.ch077 (-11.24) |
| 9 | policy.pre.ch100 (-8.67) | policy.pre.ch100 (-9.48) |
| 10 | block1.state.ch055 (-8.20) | block1.state.ch055 (-8.97) |

In the old top 10 only: none. In the ST2 top 10 only: none. Units at cell q < 0.01: 408; flagged contrasts: 392.

### `zugzwang`: the 10 most negative units by each rule

| rank | f-o (2026-12-13) | contrast (ST2) |
|---|---|---|
| 1 | policy.pre.ch116 (-19.97) | policy.pre.ch116 (-20.08) |
| 2 | policy.pre.ch052 (-16.38) | policy.pre.ch052 (-16.47) |
| 3 | policy.pre.ch110 (-15.53) | policy.pre.ch110 (-15.62) |
| 4 | policy.pre.ch004 (-11.37) | policy.pre.ch004 (-11.43) |
| 5 | policy.pre.ch103 (-10.22) | policy.pre.ch103 (-10.28) |
| 6 | block4.mid.ch075 (-9.89) | block4.mid.ch075 (-9.95) |
| 7 | block3.state.ch091 (-9.09) | block3.state.ch091 (-9.14) |
| 8 | block4.state.ch107 (-8.95) | block4.state.ch107 (-9.00) |
| 9 | tower.ch107 (-8.63) | tower.ch107 (-8.68) |
| 10 | block4.preact.ch091 (-8.50) | block4.preact.ch091 (-8.55) |

In the old top 10 only: none. In the ST2 top 10 only: none. Units at cell q < 0.01: 44; flagged contrasts: 296.

### `mate`: the 10 most negative units by each rule

| rank | f-o (2026-12-13) | contrast (ST2) |
|---|---|---|
| 1 | block1.mid.ch049 (-7.55) | block1.mid.ch049 (-10.60) |
| 2 | block0.state.ch053 (-6.89) | block0.state.ch053 (-9.68) |
| 3 | block0.branch.ch053 (-6.68) | block0.branch.ch053 (-9.38) |
| 4 | block2.branch.ch051 (-6.58) | block2.branch.ch051 (-9.24) |
| 5 | block3.preact.ch051 (-6.48) | block3.preact.ch051 (-9.10) |
| 6 | stem.ch017 (-6.40) | stem.ch017 (-8.99) |
| 7 | block1.preact.ch053 (-6.36) | block1.preact.ch053 (-8.93) |
| 8 | block2.state.ch051 (-6.23) | block2.state.ch051 (-8.75) |
| 9 | block0.preact.ch017 (-5.64) | block0.preact.ch017 (-7.91) |
| 10 | block0.mid.ch059 (-5.02) | block0.mid.ch059 (-7.06) |

In the old top 10 only: none. In the ST2 top 10 only: none. Units at cell q < 0.01: 1294; flagged contrasts: 331.

### `hangingPiece`: the 10 most negative units by each rule

| rank | f-o (2026-12-13) | contrast (ST2) |
|---|---|---|
| 1 | block1.state.ch092 (-15.73) | block1.state.ch092 (-17.01) |
| 2 | block0.state.ch092 (-15.11) | block0.state.ch092 (-16.33) |
| 3 | block2.state.ch092 (-14.15) | block2.state.ch092 (-15.30) |
| 4 | policy.pre.ch116 (-11.98) | policy.pre.ch116 (-12.96) |
| 5 | policy.pre.ch110 (-9.81) | policy.pre.ch110 (-10.61) |
| 6 | block3.preact.ch092 (-8.67) | block3.preact.ch092 (-9.37) |
| 7 | block0.state.ch073 (-7.99) | block0.state.ch073 (-8.64) |
| 8 | block4.state.ch020 (-7.80) | block4.state.ch020 (-8.43) |
| 9 | tower.ch020 (-7.75) | tower.ch020 (-8.38) |
| 10 | policy.pre.ch094 (-7.69) | policy.pre.ch094 (-8.32) |

In the old top 10 only: none. In the ST2 top 10 only: none. Units at cell q < 0.01: 633; flagged contrasts: 431.

