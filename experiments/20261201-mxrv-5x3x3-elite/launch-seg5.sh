#!/bin/zsh
# R-mxrv segment 5: exact resume of segment 4's stop save at trainer step 502,757 (stopped 2026-12-05 by the owner for Engram POC-F/G;
# restarted when POC-F reached 40k, owner 2026-12-06), same frozen build, parameters and target (trainer step 1,000,000).
set -u
X=${0:A:h}
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-2701-e5e79ab2.app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
START_STEP=502757
TARGET_STEP=1000000
ACCEPT=()
[[ -n "${DCM_ACCEPT_INEXACT:-}" ]] && ACCEPT=(--accept-inexact "$DCM_ACCEPT_INEXACT")
exec caffeinate -i "$BIN" --replay-corpus 20260704-215145-op24Gp --start-model "$M/20261201-mxrv-elite-unlik-latest-step${START_STEP}.safetensors" \
  --resume-exact "${ACCEPT[@]}" \
  --parameters $X/parameters.json \
  --out-model "$M/20261201-mxrv-elite-unlik-latest.safetensors" \
  --epochs 7 --training-step-limit $(( TARGET_STEP - START_STEP )) \
  --enumerate-checkpoints --output $X/results-seg5.json \
  > $X/train-seg5.stdout 2>&1
