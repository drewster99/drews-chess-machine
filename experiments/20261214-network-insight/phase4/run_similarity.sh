#!/bin/zsh
# Phase 4 R2 on map 4 (CPU and disk only): every puzzle, then A10's selection half, both methods.
# usage: run_similarity.sh <frozen app>
set -u
bin="$1/Contents/MacOS/DrewsChessMachine"
build=${1:t:r}
out=${0:A:h}
map="$HOME/Library/Application Support/DrewsChessMachine/Ablation/map4-782k-large"
export LLVM_PROFILE_FILE=/dev/null
for subset in all selection; do
  echo "$(date '+%F %T') start similarity $subset ($build)" >> "$out/cpu-runs.txt"
  /usr/bin/time -l "$bin" --ablation-similarity "$map" --ablation-method both --ablation-puzzle-subset $subset \
    > "$out/similarity-$subset-$build.log" 2>&1
  code=$?
  rss=$(grep "maximum resident set size" "$out/similarity-$subset-$build.log" | awk '{print $1}')
  footprint=$(grep "peak memory footprint" "$out/similarity-$subset-$build.log" | awk '{print $1}')
  echo "$(date '+%F %T') end similarity $subset ($build) exit=$code peak_rss_bytes=$rss peak_footprint_bytes=$footprint" >> "$out/cpu-runs.txt"
  (( code == 0 )) || exit $code
done
