#!/bin/zsh
# R-mxrv (owner 2026-11-30): fresh corpus-replay run from the owner's new model 20261201-3-MxRV (preset v5_mini_3x3:
# 5 blocks 3x3, 128 ch, basic25, SiLU, clean_add, 1,788,975 params) on the elite corpus. Schedule (owner: "our larger
# size LR schedule that doesn't go down to the very small sizes"): R-elitecyc's 0.002<->0.02 cosine cycle, 10k period,
# momentum 0.9, held to the end (no decay keyframes); negative-advantage loss unlikelihood. Target trainer step 1,000,000.
set -u
X=${0:A:h}
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-2701-e5e79ab2.app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
exec caffeinate -i "$BIN" --replay-corpus 20260704-215145-op24Gp \
  --start-model "$M/20261201-041023-20261201-3-MxRV-manual.safetensors" \
  --parameters $X/parameters.json \
  --out-model "$M/20261201-mxrv-elite-unlik-latest.safetensors" \
  --epochs 7 --training-step-limit 1000000 \
  --enumerate-checkpoints --output $X/results-seg0.json \
  > $X/train-seg0.stdout 2>&1
