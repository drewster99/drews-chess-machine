#!/bin/zsh
# R-k15 segment 1: exact resume of the step-79,000 checkpoint after segment 0 died at trainer step 79,520 on
# 2026-12-22 02:38 (the disk filled up; standing owner order: train to 1,000,000). Same build, parameters, corpus and
# target. Its batches from 79,001 on must match segment 0's [BATCH-HASH] lines (79,100 c7f5d9c69e04207a).
set -eu
set -C
run=${0:A:h}
support="$HOME/Library/Application Support/DrewsChessMachine"
bin="$support/FrozenBuilds/DCM-3215-c2df6864.app/Contents/MacOS/DrewsChessMachine"
stem="$support/Models/20261220-k15-1x15x15-128-rayfile-step0"
START_STEP=79000
TARGET_STEP=1000000
export LLVM_PROFILE_FILE=/dev/null
exec caffeinate -i "$bin" --replay-corpus 20260704-215145-op24Gp \
    --start-model "$stem-latest-step${START_STEP}.safetensors" --resume-exact \
    --parameters "$run/parameters-lr250.json" \
    --out-model "$stem-latest.safetensors" --enumerate-checkpoints --epochs 7 \
    --training-step-limit $(( TARGET_STEP - START_STEP )) \
    --output "$run/results-seg1.json" > "$run/train-seg1.log" 2>&1
