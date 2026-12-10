#!/bin/zsh
# R-mxrv-b1024 (owner 2026-12-09): R-mxrv from step 0 with every setting the same except training_batch_size 1024
# (R-mxrv: 4096). Same start model (20261201-3-MxRV), frozen build DCM-2701-e5e79ab2, corpus, epochs, step limit and
# run seed (R-mxrv's drawn seed, passed with --seed).
set -eu
set -C
X=${0:A:h}
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-2701-e5e79ab2.app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
[[ ! -e "$M/20261209-mxrv-b1024-latest.safetensors" && ! -e "$X/results-seg0.json" ]] || exit 1
export LLVM_PROFILE_FILE=/dev/null
exec caffeinate -i "$BIN" --replay-corpus 20260704-215145-op24Gp \
  --start-model "$M/20261201-041023-20261201-3-MxRV-manual.safetensors" \
  --seed 7039237889981393104 \
  --parameters $X/parameters.json \
  --out-model "$M/20261209-mxrv-b1024-latest.safetensors" \
  --epochs 7 --training-step-limit 1000000 \
  --enumerate-checkpoints --output $X/results-seg0.json \
  > $X/train-seg0.stdout 2>&1
