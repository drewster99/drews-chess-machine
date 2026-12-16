#!/bin/zsh
# Phase 9 data pipeline (NETWORK_INSIGHT_PLAN.md phase 9), every command through run_gpu.sh (watched, one at a time),
# stopping at the first failure. usage: run_data.sh <frozen app> <stage...>
#   stages: grad-ladder  saliency  heads  reliability
set -u
app=$1; shift
here=${0:A:h}
tag=${${app:t}%.app}
models="$HOME/Library/Application Support/DrewsChessMachine/Models"
model="$models/20261201-mxrv-elite-unlik-latest-step782000.safetensors"
final="$models/20261201-mxrv-elite-unlik-latest-step1000000.safetensors"
insight="$HOME/Library/Application Support/DrewsChessMachine/Insight"
step() { "$here/run_gpu.sh" "$@" || { echo "stopped at $1 (exit $?)"; exit 1; } }
for stage in "$@"; do
  case $stage in
    grad-ladder)
      # Each rung runs only after every smaller one is clean (check_ladder.py).
      for c in 512 1024 2048 4096 8192; do
        step "grad-pilot-$c-$tag" "$app" --saliency "$model" --saliency-out "$insight/saliency-pilot-$tag" --saliency-pilot \
          --ablation-chunk-positions $c
        "$here/check_ladder.py" "$here/gpu-runs.txt" "$insight/saliency-pilot-$tag" "$tag" $c "$model" \
          || { echo "the ladder stops at $c"; exit 1; }
      done ;;
    saliency)
      # The chunk comes from this build's ladder on this checkpoint (check_ladder.py: every rung through it clean).
      chunk=${SALIENCY_CHUNK:?set SALIENCY_CHUNK to the largest clean rung of this build}
      "$here/check_ladder.py" "$here/gpu-runs.txt" "$insight/saliency-pilot-$tag" "$tag" $chunk "$model" \
        || { echo "the ladder does not clear chunk $chunk"; exit 1; }
      step "saliency-782000-$tag" "$app" --saliency "$model" --saliency-out "$insight/saliency-782000-$tag" \
        --ablation-chunk-positions $chunk ;;
    heads) step "heads-782000-$tag" "$app" --head-agreement "$model" --head-agreement-out "$insight/heads-782000-$tag" ;;
    reliability) export LOG_WAIT=900; step "reliability-50k-$tag" "$app" --eval-corpus 20261108-100629-lahw9i --eval-model "$model" --eval-model "$final" \
      --eval-games 50000 --eval-reliability --eval-out "$here/reliability-50k-$tag.jsonl" ;;
    *) echo "unknown stage $stage"; exit 2 ;;
  esac
done
echo "done: $*"
