#!/bin/zsh
# POC-G segment 1 (owner 2026-12-06: "allow G to continue up to 1 million steps"): exact resume of segment 0's
# step-40,000 save on the same frozen build and parameters, to trainer step 1,000,000.
set -u
X=${0:A:h}
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-2870-82f210cb.app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
START_STEP=40000
TARGET_STEP=1000000
exec caffeinate -i "$BIN" --replay-corpus 20260704-215145-op24Gp --start-model "$M/20261204-engram-poc-g-latest-step${START_STEP}.safetensors" \
  --resume-exact --parameters $X/parameters-f.json \
  --out-model "$M/20261204-engram-poc-g-latest.safetensors" \
  --epochs 7 --training-step-limit $(( TARGET_STEP - START_STEP )) \
  --enumerate-checkpoints --output $X/results-g-seg1.json > $X/train-g-seg1.stdout 2>&1
