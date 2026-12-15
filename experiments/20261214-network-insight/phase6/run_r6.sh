#!/bin/zsh
# Phase 6 data commands (NETWORK_INSIGHT_PLAN.md phase 6, R6), one GPU command at a time under run_gpu.sh,
# from one frozen build, at the chunk its pilot ladder approved (approved-chunk-<build>.txt; refused
# without one): a wide-set spatial map of block2.state (80 units x zero + mean = 160 passes), then the
# large-set spatial map of R-mxrv 782,000 (every rank, file and square unit of the 24 spatial sites x both
# methods, and the input site's 80 units zero only: 3,920 passes). Means over map 4's reference recipe
# (corpus 20260704-215145-op24Gp, 16,384 positions). A rerun after an interruption resumes the map.
# usage: run_r6.sh <frozen app> [wide|large|both]
set -u
app=$1; which=${2:-both}
out=${0:A:h}
approved_file=$out/approved-chunk-${app:t:r}.txt
[[ -f $approved_file ]] || { echo "no approved chunk for ${app:t:r}: run run_pilot.sh first" >&2; exit 2; }
chunk=$(awk '{print $1}' "$approved_file")
A="$HOME/Library/Application Support/DrewsChessMachine/Ablation"
model="$HOME/Library/Application Support/DrewsChessMachine/Models/20261201-mxrv-elite-unlik-latest-step782000.safetensors"
run_map() {
  local name=$1 folder=$2; shift 2
  local resume=()
  [[ -d $folder ]] && resume=(--resume)
  "$out/run_gpu.sh" $name "$app" --ablation-map "$model" --ablation-out "$folder" "$@" --ablation-method both \
    --ablation-reference-corpus 20260704-215145-op24Gp --ablation-chunk-positions $chunk $resume
}
if [[ $which == wide || $which == both ]]; then
  run_map r6-wide-block2-state-${app:t:r} "$A/map5-782k-spatial-block2-wide" \
    --ablation-units 'block2.state.rank*,block2.state.file*,block2.state.sq*' --ablation-set wide || exit 1
fi
if [[ $which == large || $which == both ]]; then
  run_map r6-large-spatial-${app:t:r} "$A/map6-782k-spatial-large" --ablation-units spatial --ablation-set large || exit 1
fi
