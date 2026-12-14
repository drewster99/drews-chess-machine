#!/bin/zsh
# Phase 3 B2: checkpoint averages around the LR trough at 881,000 (cycle step 880,000, phase 0) and across one
# whole cycle, each probed on the wide and large sets, plus the source checkpoints on the wide set, all under the
# GPU watcher, one at a time, from the frozen build.
# usage: run_averages.sh <frozen app>
set -u
app=$1
here=${0:A:h}
S="$HOME/Library/Application Support/DrewsChessMachine"
list=$here/../../20261201-mxrv-5x3x3-elite/insight/checkpoints.json
large="$S/OpsScripts/lichess_probes_large.json"
out="$S/Insight/averages"
run() { "$here/run_gpu.sh" "$@" || echo "FAILED $2" >> "$here/gpu-runs.txt"; }
run average-trough-k5 "$app" --average-checkpoints --checkpoint-list "$list" --average-steps 879000,880000,881000,882000,883000 \
  --calibration-corpus 20261108-100629-lahw9i --average-out "$out/rmxrv-avg-trough-k5-879000-883000.safetensors"
run average-cycle-k10 "$app" --average-checkpoints --checkpoint-list "$list" \
  --average-steps 872000,873000,874000,875000,876000,877000,878000,879000,880000,881000 \
  --calibration-corpus 20261108-100629-lahw9i --average-out "$out/rmxrv-avg-cycle-k10-872000-881000.safetensors"
for f in "$out"/rmxrv-avg-*.safetensors; do
  n=${f:t:r}
  run probe-wide-$n "$app" --probe-model "$f" --probe-set wide --probe-out "$here/probe-wide-$n.jsonl"
  run probe-large-$n "$app" --probe-model "$f" --probe-set-file "$large" --probe-out "$here/probe-large-$n.jsonl"
done
run probe-wide-sources "$app" --probe-model "$here/average-sources-list.json" --probe-set wide --probe-out "$here/probe-wide-sources.jsonl"
echo ALL-DONE >> "$here/gpu-runs.txt"
