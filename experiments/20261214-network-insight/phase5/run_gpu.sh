#!/bin/zsh
# Phase 5 GPU data command runner: runs one frozen-build command under the GPU
# watcher (../gpu_watch.sh) beside both live trainers, with /usr/bin/time -l
# for its peak footprint. Never signals a trainer.
# usage: run_gpu.sh <name> <frozen app> <args...>   (log: <name>.log, summary line in gpu-runs.txt)
set -u
name=$1; app=$2; shift 2
bin="$app/Contents/MacOS/DrewsChessMachine"
out=${0:A:h}
notes=$out/gpu-watch-notes.txt
export TRAINER_PIDS="45874 70508"
export TRAINER_LOGS="$HOME/Library/Logs/DrewsChessMachine/dcm_log_20261209-223228.txt $HOME/Library/Logs/DrewsChessMachine/dcm_log_20261211-210236-2.txt"
export LLVM_PROFILE_FILE=/dev/null
start=$(date +%s)
echo "$(date '+%F %T') start $name: $*" >> "$out/gpu-runs.txt"
/usr/bin/time -l "$bin" "$@" > "$out/$name.log" 2>&1 &
pid=$!
cmd_log=""; child=""
for i in {1..120}; do
  child=$(pgrep -P $pid)
  [[ -n $child ]] && cmd_log=$(lsof -p $child 2>/dev/null | grep -o "/Users/.*dcm_log_[0-9-]*\.txt" | head -1)
  [[ -n $cmd_log ]] && break
  sleep 1
done
echo "  $name: pid $child, session log $cmd_log" >> "$out/gpu-runs.txt"
"$out/../gpu_watch.sh" $child "$cmd_log" "$notes" &
watch=$!
wait $pid
code=$?
kill $watch 2>/dev/null
rss=$(grep "maximum resident set size" "$out/$name.log" | awk '{print $1}')
echo "$(date '+%F %T') end $name exit=$code seconds=$(( $(date +%s) - start )) peak_rss_bytes=$rss session_log=$cmd_log" >> "$out/gpu-runs.txt"
exit $code
