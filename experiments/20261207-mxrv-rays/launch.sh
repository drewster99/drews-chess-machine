#!/bin/zsh
# The numbered parent fixes both the trained weights and the corpus cursor.
set -eu
experiment=${0:A:h}
support="$HOME/Library/Application Support/DrewsChessMachine"
bin="$support/FrozenBuilds/${FROZEN:?Set FROZEN to the verified release build name}.app/Contents/MacOS/DrewsChessMachine"
models="$support/Models"
parent="$models/20261201-mxrv-elite-unlik-latest-step609000.safetensors"
graft="$models/20261207-mxrv-rays-graft.safetensors"
latest="$models/20261207-mxrv-rays-latest.safetensors"
case "${1:-}" in
  graft)
    [[ ! -e "$graft" ]] || { print -u2 "Graft already exists: $graft"; exit 1; }
    exec "$bin" --derive-model --from "$parent" --graft-to "$experiment/architecture.json" \
      --seed 7039237889981393104 --out "$graft"
    ;;
  train)
    [[ ! -e "$latest" ]] || { print -u2 "Training checkpoint already exists: $latest"; exit 1; }
    exec caffeinate -i "$bin" --replay-corpus 20260704-215145-op24Gp --start-model "$graft" \
      --resume-exact --accept-inexact graft --parameters "$experiment/../20261201-mxrv-5x3x3-elite/parameters.json" \
      --out-model "$latest" --epochs 7 --training-step-limit 391000 --output "$experiment/results.json"
    ;;
  *) print -u2 "usage: FROZEN=<release build name> launch.sh graft|train"; exit 2 ;;
esac
