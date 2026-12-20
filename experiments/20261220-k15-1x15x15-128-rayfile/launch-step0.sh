#!/bin/zsh
# R-k15 (owner 2026-12-20): one 15x15 block at 128 channels (stem 5x5, R-mxrv's heads, basic25, bf16, fp32 policy tail)
# with ray_file Engram branches before and after the block (3 heads x 8192 rows x 128 each); model 20261220-3737-RC8X,
# minted from R-mxrv's run seed. Trained from 0 on the elite corpus under R-mxrv's seed and the Engram series'
# parameters (parameters-lr250.json, table LR 250x), so its batches match R-mxrv's, to trainer step 1,000,000.
set -eu
set -C
run=${0:A:h}
support="$HOME/Library/Application Support/DrewsChessMachine"
bin="$support/FrozenBuilds/DCM-3215-c2df6864.app/Contents/MacOS/DrewsChessMachine"
start="$support/Models/20261220-k15-1x15x15-128-rayfile-init.safetensors"
stem="$support/Models/20261220-k15-1x15x15-128-rayfile-step0"
seed=7039237889981393104
[[ ! -e "$stem-latest.safetensors" && ! -e "$run/results.json" ]] || { print -u2 "outputs exist"; exit 1; }
export LLVM_PROFILE_FILE=/dev/null
exec caffeinate -i "$bin" --replay-corpus 20260704-215145-op24Gp --start-model "$start" \
    --seed "$seed" --parameters "$run/parameters-lr250.json" \
    --out-model "$stem-latest.safetensors" --enumerate-checkpoints --epochs 7 --training-step-limit 1000000 \
    --output "$run/results.json" > "$run/train.log" 2>&1
