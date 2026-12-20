#!/bin/zsh
# R-iyct3 segment 1 (owner 2026-12-20: stopped at 2,553 for R-k15, queued to continue later): exact resume of the
# abort save (copied to ...-abort-step2553, since a start model may not be the rolling out-model), same build and
# parameters, on to trainer step 1,000,000.
set -eu
run=${0:A:h}
support="$HOME/Library/Application Support/DrewsChessMachine"
bin="$support/FrozenBuilds/DCM-3215-c2df6864.app/Contents/MacOS/DrewsChessMachine"
stem="$support/Models/20261220-iyct3-16x16-3x3-rayfile-step0"
export LLVM_PROFILE_FILE=/dev/null
exec caffeinate -i "$bin" --replay-corpus 20260704-215145-op24Gp \
    --start-model "$support/Models/20261220-iyct3-16x16-3x3-rayfile-abort-step2553.safetensors" --resume-exact \
    --parameters "$run/parameters-lr250.json" \
    --out-model "$stem-latest.safetensors" --enumerate-checkpoints --epochs 7 --training-step-limit 997447 \
    --output "$run/results-seg1.json" > "$run/train-seg1.log" 2>&1
