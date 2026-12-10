#!/bin/zsh
# Segment 1: exact resume of the owner stop at trainer step 90624 (2026-12-10 09:39) with engram_table_lr_multiplier
# 250 (owner 2026-12-10; was 1.0), on build DCM-2898 (DCM-2896 plus the multiplier's raised range 0…1000).
# Same corpus, seed, parameters otherwise and target (trainer step 1,000,000).
set -u
X=${0:A:h}
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-2898-4886bc9d.app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
START_STEP=90624
TARGET_STEP=1000000
ACCEPT=()
[[ -n "${DCM_ACCEPT_INEXACT:-}" ]] && ACCEPT=(--accept-inexact "$DCM_ACCEPT_INEXACT")
[[ ! -e $X/results-seg1.json && ! -e $X/train-seg1.log ]] || exit 1
export LLVM_PROFILE_FILE=/dev/null
exec caffeinate -i "$BIN" --replay-corpus 20260704-215145-op24Gp --start-model "$M/20261209-mxrv-early-rays-tall-step0-all-latest-step${START_STEP}.safetensors" \
  --resume-exact "${ACCEPT[@]}" \
  --parameters $X/parameters-lr250.json \
  --out-model "$M/20261209-mxrv-early-rays-tall-step0-all-latest.safetensors" \
  --epochs 7 --training-step-limit $(( TARGET_STEP - START_STEP )) \
  --enumerate-checkpoints --output $X/results-seg1.json \
  > $X/train-seg1.log 2>&1
