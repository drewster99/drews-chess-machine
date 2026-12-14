#!/bin/zsh
# Phase 1 data: index maps 1-4 (CPU and disk only) from the frozen build.
# usage: run_index.sh <frozen app path>
set -u
app=$1
bin="$app/Contents/MacOS/DrewsChessMachine"
root="$HOME/Library/Application Support/DrewsChessMachine/Ablation"
out=${0:A:h}
for spec in "map1-782k-wide wide" "map2-782k-wide wide" "map3-feb-80k-wide wide" "map4-782k-large large"; do
  run=${spec% *}; set=${spec#* }
  start=$(date +%s)
  "$bin" --ablation-index "$root/$run" --ablation-set $set > "$out/index-$run.log" 2>&1
  code=$?
  echo "$run exit=$code seconds=$(( $(date +%s) - start ))" | tee -a "$out/index-summary.txt"
done
