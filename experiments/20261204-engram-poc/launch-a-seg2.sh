#!/bin/zsh
# POC-A segment 2 (owner 2026-12-19: stopped at 421,775; continue after file-every-block reaches 1,000,000): exact resume of the abort save at 421,775 (copied to ...-abort-step421775: a start model may not be the rolling out-model)
# with its own build and parameters, to trainer step 430,000 (one full LR cycle past 420,000).
X=${0:A:h}
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-2833-4af774d5.app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
exec caffeinate -i "$BIN" --replay-corpus 20260704-215145-op24Gp \
  --start-model "$M/20261204-engram-poc-a-abort-step421775.safetensors" --resume-exact \
  --parameters $X/../20261201-mxrv-5x3x3-elite/parameters.json \
  --out-model "$M/20261204-engram-poc-a-latest.safetensors" --epochs 7 --training-step-limit 8225 \
  --enumerate-checkpoints --output $X/results-a-seg2.json > $X/train-a-seg2.stdout 2>&1
