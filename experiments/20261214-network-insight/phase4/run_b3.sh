#!/bin/zsh
# Phase 4 B3 (GPU): the dose-response of b3-settings.json on the large set at three LR-cycle-aligned
# checkpoints (762,000, 772,000, 782,000), each an --ablation-affine run under the GPU watcher, then
# held-out corpus losses through the same affine networks (--eval-corpus --eval-affine, 1,000 games).
# usage: run_b3.sh <frozen app> <chunk positions>
set -u
app=$1; chunk=$2
build=${app:t:r}
out=${0:A:h}
models="$HOME/Library/Application Support/DrewsChessMachine/Models"
insight="$HOME/Library/Application Support/DrewsChessMachine/Insight/b3-affine/$build"
mkdir -p "$insight"
mkdir -p "$out/b3"
units=(block1.branch.ch011 block0.mid.ch113 block1.state.ch034 block1.state.ch118)
for step in 762000 772000 782000; do
  model="$models/20261201-mxrv-elite-unlik-latest-step$step.safetensors"
  run="$insight/step$step"
  "$out/run_gpu.sh" b3-affine-$build-$step "$app" --ablation-affine "$model" --ablation-affine-settings "$out/b3-settings.json" \
    --ablation-out "$run" --ablation-reference-corpus 20260704-215145-op24Gp --ablation-chunk-positions $chunk || exit $?
  args=()
  for u in $units; do
    for gb in $(python3 -c "import json;[print(f\"{s['g']},{s['b']}\") for s in json.load(open('$out/b3-settings.json'))['settings']]"); do
      args+=(--eval-affine $u ${gb%,*} ${gb#*,})
    done
  done
  "$out/run_gpu.sh" b3-eval-$build-$step "$app" --eval-corpus 20261108-100629-lahw9i --eval-model "$model" --eval-games 1000 \
    --eval-out "$out/b3/eval-$build-step$step.jsonl" --eval-affine-means "$run" $args || exit $?
done
