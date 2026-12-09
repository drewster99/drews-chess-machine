#!/bin/zsh
set -eu
set -C
run=${0:A:h}
support="$HOME/Library/Application Support/DrewsChessMachine"
bin="$support/FrozenBuilds/DCM-2896-036c2a81.app/Contents/MacOS/DrewsChessMachine"
stem="$support/Models/20261209-mxrv-early-rays-tall-step0-all"
[[ -f "$stem-graft.safetensors" && ! -e "$stem-latest.safetensors" && ! -e "$run/results.json" ]] || exit 1
export LLVM_PROFILE_FILE=/dev/null
exec caffeinate -i "$bin" --replay-corpus 20260704-215145-op24Gp --start-model "$stem-graft.safetensors" \
    --seed 7039237889981393104 --parameters "$run/../20261201-mxrv-5x3x3-elite/parameters.json" \
    --out-model "$stem-latest.safetensors" --enumerate-checkpoints --epochs 7 --training-step-limit 1000000 \
    --output "$run/results.json" > "$run/train.log" 2>&1
