#!/bin/zsh
# Phase 1 data: the F0b replay check on map 4's stem site (one intact pass and
# three stored zero passes, 4 GPU passes of 90,378 puzzles), under the GPU
# watcher, from the frozen build.
# usage: run_replay.sh <frozen app path>
set -u
app=$1
bin="$app/Contents/MacOS/DrewsChessMachine"
run="$HOME/Library/Application Support/DrewsChessMachine/Ablation/map4-782k-large"
out=${0:A:h}
notes=$out/gpu-watch-notes.txt
export TRAINER_PIDS="45874 70508"
export TRAINER_LOGS="$HOME/Library/Logs/DrewsChessMachine/dcm_log_20261209-223228.txt $HOME/Library/Logs/DrewsChessMachine/dcm_log_20261211-210236-2.txt"
start=$(date +%s)
/usr/bin/time -l "$bin" --ablation-analysis "$run" --ablation-product replay --ablation-sites stem --ablation-set large \
  > "$out/replay-stem.log" 2>&1 &
pid=$!
# The command's own session log: the newest log file it holds open.
# /usr/bin/time's child is the command; the watcher signals it, not time.
cmd_log=""; child=""
for i in {1..60}; do
  child=$(pgrep -P $pid)
  [[ -n $child ]] && cmd_log=$(lsof -p $child 2>/dev/null | grep -o "/Users/.*dcm_log_[0-9-]*\.txt" | head -1)
  [[ -n $cmd_log ]] && break
  sleep 1
done
echo "command pid $child, session log: $cmd_log" >> "$out/replay-stem.meta"
"${0:A:h}/../gpu_watch.sh" $child "$cmd_log" "$notes" &
watch=$!
wait $pid
code=$?
kill $watch 2>/dev/null
echo "replay stem exit=$code seconds=$(( $(date +%s) - start ))" | tee -a "$out/replay-summary.txt"
