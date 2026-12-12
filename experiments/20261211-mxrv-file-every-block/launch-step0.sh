#!/bin/zsh
# File-every-block: R-mxrv's step-0 model grafted with five ray_file Engram branches (3 heads x 4096 rows x 8 each),
# one after each of the 5 residual blocks; trained on R-mxrv's batches (same corpus, seed, parameters, LR cycle) with
# engram_table_lr_multiplier 250 from step 0 (parameters-lr250.json = R-mxrv's parameters.json + that key).
set -eu
set -C
run=${0:A:h}
support="$HOME/Library/Application Support/DrewsChessMachine"
bin="$support/FrozenBuilds/DCM-2898-4886bc9d.app/Contents/MacOS/DrewsChessMachine"
stem="$support/Models/20261211-mxrv-file-every-block-step0"
parent="$support/Models/20261201-041023-20261201-3-MxRV-manual.safetensors"
seed=7039237889981393104
[[ ! -e "$stem-graft.safetensors" && ! -e "$stem-latest.safetensors" && ! -e "$run/results.json" ]] || { print -u2 "outputs exist"; exit 1; }
export LLVM_PROFILE_FILE=/dev/null
"$bin" --derive-model --from "$parent" --graft-to "$run/architecture.json" --seed "$seed" --out "$stem-graft.safetensors" > "$run/graft.log" 2>&1
exec caffeinate -i "$bin" --replay-corpus 20260704-215145-op24Gp --start-model "$stem-graft.safetensors" \
    --seed "$seed" --parameters "$run/parameters-lr250.json" \
    --out-model "$stem-latest.safetensors" --enumerate-checkpoints --epochs 7 --training-step-limit 1000000 \
    --output "$run/results.json" > "$run/train.log" 2>&1
