#!/bin/zsh
# Phase 4 pilot ladder (NETWORK_INSIGHT_PLAN.md "Cost and contention"): one command per rung
# (512, 1,024, 2,048, 4,096, 8,192 positions per submission) on the large set, each under the GPU
# watcher (run_gpu.sh); a rung runs only after the previous finished clean (exit 0, no [GPU-SLOW]
# or fault line in its session log).
# usage: run_pilot.sh <kind: affine|pairs> <frozen app> <input file>
set -u
kind=$1; app=$2; input=$3
out=${0:A:h}
pilots="$HOME/Library/Application Support/DrewsChessMachine/Insight/pilots-p4/${app:t:r}"
mkdir -p "$pilots"
model="$HOME/Library/Application Support/DrewsChessMachine/Models/20261201-mxrv-elite-unlik-latest-step782000.safetensors"
for chunk in 512 1024 2048 4096 8192; do
  name="pilot-${app:t:r}-$kind-$chunk"
  folder="$pilots/$kind-$chunk"
  if [[ $kind == affine ]]; then
    "$out/run_gpu.sh" $name "$app" --ablation-affine "$model" --ablation-affine-settings "$input" --ablation-out "$folder" \
      --ablation-reference-corpus 20260704-215145-op24Gp --ablation-chunk-positions $chunk
  else
    "$out/run_gpu.sh" $name "$app" --ablation-pairs "$input" --ablation-out "$folder" \
      --ablation-reference-corpus 20260704-215145-op24Gp --ablation-chunk-positions $chunk
  fi
  code=$?
  log=$(grep "end $name " "$out/gpu-runs.txt" | tail -1 | sed 's/.*session_log=//')
  slow=$(grep -E '\[GPU-SLOW\]|\[GPU-ERR\]|\[GPU-SYSLOG\]|\[GPU-INFLIGHT\]' "$log" | grep -v 'monitoring\|monitor start\|unavailable' | head -1)
  echo "$(date '+%F %T') ${app:t:r} rung $kind $chunk exit=$code slow_or_fault=${slow:-none}" >> "$out/pilot-ladder.txt"
  if (( code != 0 )) || [[ -n $slow ]]; then echo "${app:t:r} ladder $kind stopped at $chunk" >> "$out/pilot-ladder.txt"; exit 1; fi
done
echo "${app:t:r} ladder $kind clean through 8192" >> "$out/pilot-ladder.txt"
