#!/bin/zsh
# R-iyct3 (owner 2026-12-20): the owner's IYcT net with 3x3 block convolutions (16 blocks x 16 channels, 3x3 kernels, same init seed;
# basic25, bf16, fp32_from_pre_bn tail; one ray_file Engram branch after the last block, 5 heads: 256x64, 1024x32,
# 4096x16, 16384x8, 16x256), trained from its own initial weights on the elite corpus under R-mxrv's run seed and
# parameters (so its batches match R-mxrv's and file-every-block's) with engram_table_lr_multiplier 250
# (parameters-lr250.json, file-every-block's), to trainer step 1,000,000.
set -eu
set -C
run=${0:A:h}
support="$HOME/Library/Application Support/DrewsChessMachine"
bin="$support/FrozenBuilds/DCM-3215-c2df6864.app/Contents/MacOS/DrewsChessMachine"
start="$support/Models/20261220-iyct3-16x16-3x3-rayfile-init.safetensors"
stem="$support/Models/20261220-iyct3-16x16-3x3-rayfile-step0"
seed=7039237889981393104
[[ ! -e "$stem-latest.safetensors" && ! -e "$run/results.json" ]] || { print -u2 "outputs exist"; exit 1; }
export LLVM_PROFILE_FILE=/dev/null
exec caffeinate -i "$bin" --replay-corpus 20260704-215145-op24Gp --start-model "$start" \
    --seed "$seed" --parameters "$run/parameters-lr250.json" \
    --out-model "$stem-latest.safetensors" --enumerate-checkpoints --epochs 7 --training-step-limit 1000000 \
    --output "$run/results.json" > "$run/train.log" 2>&1
