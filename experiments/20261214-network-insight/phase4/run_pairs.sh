#!/bin/zsh
# Phase 4 A10 (GPU): the chosen pairs, nulls and curves of pairs.json on the large set, one --ablation-pairs
# run under the GPU watcher (resumable: rerun with --resume after a stop).
# usage: run_pairs.sh <frozen app> <chunk positions> [--resume]
set -u
app=$1; chunk=$2; shift 2
out=${0:A:h}
"$out/run_gpu.sh" pairs-full "$app" --ablation-pairs "$out/pairs.json" \
  --ablation-out "$HOME/Library/Application Support/DrewsChessMachine/Insight/pairs-map4" \
  --ablation-reference-corpus 20260704-215145-op24Gp --ablation-chunk-positions $chunk "$@"
