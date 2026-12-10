#!/bin/zsh
# R-mxrv segment 6: exact resume of the step-609,000 save (segment 5 was stopped by a GPU fault 2026-12-07 19:06,
# after that save at 19:00; owner 2026-12-09: continue), same frozen build, parameters and target (trainer step 1,000,000).
set -u
X=${0:A:h}
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-2701-e5e79ab2.app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
START_STEP=609000
TARGET_STEP=1000000
ACCEPT=()
[[ -n "${DCM_ACCEPT_INEXACT:-}" ]] && ACCEPT=(--accept-inexact "$DCM_ACCEPT_INEXACT")
exec caffeinate -i "$BIN" --replay-corpus 20260704-215145-op24Gp --start-model "$M/20261201-mxrv-elite-unlik-latest-step${START_STEP}.safetensors" \
  --resume-exact "${ACCEPT[@]}" \
  --parameters $X/parameters.json \
  --out-model "$M/20261201-mxrv-elite-unlik-latest.safetensors" \
  --epochs 7 --training-step-limit $(( TARGET_STEP - START_STEP )) \
  --enumerate-checkpoints --output $X/results-seg6.json \
  > $X/train-seg6.stdout 2>&1
