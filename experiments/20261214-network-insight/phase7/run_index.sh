#!/bin/zsh
# Phase 7 housekeeping: index maps 5 and 6 (CPU and disk only, left open by phase 6) from a frozen build.
# usage: run_index.sh <frozen app path>
set -u
app=$1
bin="$app/Contents/MacOS/DrewsChessMachine"
root="$HOME/Library/Application Support/DrewsChessMachine/Ablation"
out=${0:A:h}
for spec in "map5-782k-spatial-block2-wide wide" "map6-782k-spatial-large large"; do
  run=${spec% *}; set=${spec#* }
  start=$(date +%s)
  /usr/bin/time -l "$bin" --ablation-index "$root/$run" --ablation-set $set > "$out/index-$run.log" 2>&1
  code=$?
  echo "$run exit=$code seconds=$(( $(date +%s) - start ))" | tee -a "$out/index-summary.txt"
done
