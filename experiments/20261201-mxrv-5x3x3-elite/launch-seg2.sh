#!/bin/zsh
# R-mxrv segment 2: exact resume of segment 1's final save at trainer step 106,140 (stopped on battery 2026-12-01 16:21,
# owner standing order), same frozen build, parameters and target (trainer step 1,000,000).
set -u
X=${0:A:h}
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-2701-e5e79ab2.app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
START_STEP=106140
TARGET_STEP=1000000
ACCEPT=()
[[ -n "${DCM_ACCEPT_INEXACT:-}" ]] && ACCEPT=(--accept-inexact "$DCM_ACCEPT_INEXACT")
exec caffeinate -i "$BIN" --replay-corpus 20260704-215145-op24Gp --start-model "$M/20261201-mxrv-elite-unlik-latest-step${START_STEP}.safetensors" \
  --resume-exact "${ACCEPT[@]}" \
  --parameters $X/parameters.json \
  --out-model "$M/20261201-mxrv-elite-unlik-latest.safetensors" \
  --epochs 7 --training-step-limit $(( TARGET_STEP - START_STEP )) \
  --enumerate-checkpoints --output $X/results-seg2.json \
  > $X/train-seg2.stdout 2>&1
