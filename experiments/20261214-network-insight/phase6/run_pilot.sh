#!/bin/zsh
# Phase 6 pilot ladder for the spatial keep (NETWORK_INSIGHT_PLAN.md "Cost and contention"): one spatial
# map per rung (512, 1,024, 2,048, 4,096, 8,192 positions per submission; the means' site-sum submissions
# are capped at the rung) on the large set, of two spatial networks (the input site's and block2.state's),
# with both methods where they apply (input.rank1 zero; block2.state.rank1 zero and mean, so the mean
# collector's readback on the spatial network runs too), each under run_gpu.sh; a rung runs only after the
# previous finished clean (exit 0, no [GPU-SLOW], fault, watcher stop or other problem).
# Approval (approved-chunk-<build>.txt, which run_r6.sh requires): any earlier approval is removed first; a
# new one is published only after a clean ladder, or when the ladder stopped on a [GPU-SLOW] line alone
# (no fault, no other failure) above a clean rung, which is then approved. Every other failure approves
# nothing and fails.
# usage: run_pilot.sh <frozen app>
set -u
app=$1
out=${0:A:h}
approved_file=$out/approved-chunk-${app:t:r}.txt
rm -f "$approved_file"
pilots="$HOME/Library/Application Support/DrewsChessMachine/Insight/pilots-p6/${app:t:r}"
mkdir -p "$pilots"
model="$HOME/Library/Application Support/DrewsChessMachine/Models/20261201-mxrv-elite-unlik-latest-step782000.safetensors"
approved=""
reason="clean through 8192"
for chunk in 512 1024 2048 4096 8192; do
  name="pilot-${app:t:r}-spatial-$chunk"
  "$out/run_gpu.sh" $name "$app" --ablation-map "$model" --ablation-out "$pilots/spatial-$chunk" \
    --ablation-units input.rank1,block2.state.rank1 --ablation-method both --ablation-set large \
    --ablation-reference-corpus 20260704-215145-op24Gp --ablation-chunk-positions $chunk
  code=$?
  end=$(grep "end $name " "$out/gpu-runs.txt" | tail -1)
  echo "$(date '+%F %T') ${app:t:r} rung spatial $chunk exit=$code | $end" >> "$out/pilot-ladder.txt"
  if (( code == 0 )) && [[ $end == *"slow=none"* ]]; then approved=$chunk; continue; fi
  # Only a slow buffer alone may end the ladder with an approval below it.
  if [[ $end == *"fault=none"* && $end == *"problem=none"* && $end != *"slow=none"* && -n $approved ]]; then
    reason="stopped at $chunk on a slow buffer"
  else
    echo "${app:t:r} ladder spatial failed at $chunk (exit $code): nothing approved" >> "$out/pilot-ladder.txt"
    exit 1
  fi
  break
done
echo "${app:t:r} ladder spatial $reason; approved chunk $approved" >> "$out/pilot-ladder.txt"
echo "$approved $reason" > "$approved_file.tmp" && mv "$approved_file.tmp" "$approved_file"
