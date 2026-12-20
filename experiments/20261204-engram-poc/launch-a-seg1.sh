#!/bin/zsh
# POC-A segment 1 (owner 2026-12-19: run it to at least 425,000): exact resume of POC-A's step-420,828 checkpoint
# with its own build and parameters, to trainer step 430,000 (one full LR cycle past 420,000).
X=${0:A:h}
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-2833-4af774d5.app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
exec caffeinate -i "$BIN" --replay-corpus 20260704-215145-op24Gp \
  --start-model "$M/20261204-engram-poc-a-latest-step420828.safetensors" --resume-exact \
  --parameters $X/../20261201-mxrv-5x3x3-elite/parameters.json \
  --out-model "$M/20261204-engram-poc-a-latest.safetensors" --epochs 7 --training-step-limit 9172 \
  --enumerate-checkpoints --output $X/results-a-seg1.json > $X/train-a-seg1.stdout 2>&1
