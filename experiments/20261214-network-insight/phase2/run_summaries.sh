#!/bin/zsh
# Phase 2 data: rebuild maps 1-4's summaries (units.jsonl, breakdowns.jsonl) with the
# tag and rating-band contrasts, from the frozen build (CPU and disk only).
# Before a map's summaries are replaced, both files are copied to
# Insight/phase2-summaries-backup/<map>/ and the copies compared byte for byte with the
# originals; a map whose backup fails or differs is not rebuilt. An existing backup is
# trusted only if it equals the current file (a rerun before the rebuild) or the map's
# summaries already carry contrasts (a rerun after it).
# usage: run_summaries.sh <frozen app path>; exit status nonzero if any step failed.
set -u
app=$1
bin="$app/Contents/MacOS/DrewsChessMachine"
root="$HOME/Library/Application Support/DrewsChessMachine/Ablation"
backup="$HOME/Library/Application Support/DrewsChessMachine/Insight/phase2-summaries-backup"
out=${0:A:h}
failed=0
for spec in "map1-782k-wide wide" "map2-782k-wide wide" "map3-feb-80k-wide wide" "map4-782k-large large"; do
  run=${spec% *}; set=${spec#* }
  model=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['model_path'])" "$root/$run/manifest.json") || {
    echo "$run: manifest unreadable" | tee -a "$out/summaries-summary.txt"; failed=1; continue; }
  mkdir -p "$backup/$run" || { echo "$run: backup folder failed" | tee -a "$out/summaries-summary.txt"; failed=1; continue; }
  ok=1
  for f in units.jsonl breakdowns.jsonl; do
    if [[ -e "$backup/$run/$f" ]]; then
      if ! cmp -s "$backup/$run/$f" "$root/$run/$f" && ! head -c 2000000 "$root/$run/breakdowns.jsonl" | head -1 | grep -q '"contrasts"'; then
        echo "$run: backup $f exists, differs from the current file and the summaries carry no contrasts" | tee -a "$out/summaries-summary.txt"
        ok=0
      fi
    else
      ditto "$root/$run/$f" "$backup/$run/$f" && cmp -s "$backup/$run/$f" "$root/$run/$f" || {
        echo "$run: backup of $f failed" | tee -a "$out/summaries-summary.txt"; ok=0; }
    fi
  done
  if (( ! ok )); then failed=1; continue; fi
  start=$(date +%s)
  "$bin" --ablation-map "$model" --ablation-out "$root/$run" --resume --ablation-summaries-only --ablation-set $set \
    > "$out/summaries-$run.log" 2>&1
  code=$?
  echo "$run exit=$code seconds=$(( $(date +%s) - start ))" | tee -a "$out/summaries-summary.txt"
  (( code == 0 )) || failed=1
done
exit $failed
