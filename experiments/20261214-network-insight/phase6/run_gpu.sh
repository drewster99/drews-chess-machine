#!/bin/zsh
# Phase 6 GPU data command runner: runs one frozen-build command under the GPU watcher (../gpu_watch.sh)
# beside both live trainers, with /usr/bin/time -l for its peak footprint. Never signals a trainer.
#
# The command never runs unwatched: if its session log is not found within 120 s, or the watcher ends while
# the command still runs, the command is interrupted (SIGINT, then SIGTERM) and this fails. Fault tags in
# either trainer's log written since just before launch are checked once the watcher is attached (covering
# the attach window, which the watcher, reading from its own start, does not see) and again at the end.
# A fault writes gpu-fault-active, which refuses every later launch until removed by hand
# (NETWORK_INSIGHT_PLAN.md "Cost and contention": a GPU fault ends analysis GPU work for the night).
# Fault tags: [GPU-ERR], [GPU-INFLIGHT], and [GPU-SYSLOG] entries other than the monitor's own status lines
# (monitoring / monitor start / unavailable / available again / poll requested), which report no fault.
# Exit: the command's status; 96 fault, lost watcher, unreadable log or no session log; 97 refused (marker).
# usage: run_gpu.sh <name> <frozen app> <args...>   (log: <name>.log, summary line in gpu-runs.txt)
set -u
name=$1; app=$2; shift 2
bin="$app/Contents/MacOS/DrewsChessMachine"
out=${0:A:h}
notes=$out/gpu-watch-notes.txt
fault_flag=$out/gpu-fault-active
if [[ -e $fault_flag ]]; then echo "$(date '+%F %T') refused $name: $(cat $fault_flag)" >> "$out/gpu-runs.txt"; exit 97; fi
export TRAINER_PIDS="45874 70508"
export TRAINER_LOGS="$HOME/Library/Logs/DrewsChessMachine/dcm_log_20261209-223228.txt $HOME/Library/Logs/DrewsChessMachine/dcm_log_20261211-210236-2.txt"
export LLVM_PROFILE_FILE=/dev/null
typeset -A before
for f in ${=TRAINER_LOGS}; do
  before[$f]=$(stat -f %z "$f") || { echo "$(date '+%F %T') refused $name: trainer log $f unreadable" >> "$out/gpu-runs.txt"; exit 96; }
done
notes_before=$(stat -f %z "$notes" 2>/dev/null || echo 0)
fault=""; problem=""
# One fault classifier for every scan.
faults_in() { grep -E '\[GPU-ERR\]|\[GPU-SYSLOG\]|\[GPU-INFLIGHT\]' | grep -v "monitoring\|monitor start\|unavailable\|available again\|poll requested" | head -1; }
scan_trainers() {
  local f hit
  for f in ${=TRAINER_LOGS}; do
    [[ -r $f ]] || { problem="trainer log ${f:t} unreadable"; continue; }
    hit=$(tail -c +$(( before[$f] + 1 )) "$f" | faults_in)
    [[ -n $hit ]] && fault="trainer log ${f:t}: $hit"
  done
}
interrupt() {
  local child=$1
  kill -INT $child 2>/dev/null
  for i in {1..10}; do kill -0 $child 2>/dev/null || return; sleep 1; done
  kill -TERM $child 2>/dev/null
}
start=$(date +%s)
echo "$(date '+%F %T') start $name: $*" >> "$out/gpu-runs.txt"
/usr/bin/time -l "$bin" "$@" > "$out/$name.log" 2>&1 &
pid=$!
cmd_log=""; child=""
for i in {1..120}; do
  child=$(pgrep -P $pid)
  [[ -n $child ]] && cmd_log=$(lsof -p $child 2>/dev/null | grep -o "/Users/.*dcm_log_[0-9-]*\.txt" | head -1)
  [[ -n $cmd_log ]] && break
  kill -0 $pid 2>/dev/null || break
  sleep 1
done
if [[ -n $cmd_log ]]; then
  echo "  $name: pid $child, session log $cmd_log" >> "$out/gpu-runs.txt"
  "$out/../gpu_watch.sh" $child "$cmd_log" "$notes" &
  watch=$!
  scan_trainers
  [[ -n $fault ]] && interrupt $child
  # Supervise: the command runs only while its watcher does.
  while kill -0 $pid 2>/dev/null; do
    if ! kill -0 $watch 2>/dev/null && kill -0 $child 2>/dev/null; then
      problem="watcher ended while the command ran"; interrupt $child; break
    fi
    sleep 5
  done
  wait $pid
  code=$?
  kill $watch 2>/dev/null
elif kill -0 $pid 2>/dev/null; then
  problem="no session log found in 120 s (never run unwatched)"
  [[ -n $child ]] && interrupt $child
  wait $pid
  code=$?
else
  wait $pid
  code=$?
  problem="the command ended before its session log was found"
fi
rss=$(grep "maximum resident set size" "$out/$name.log" | awk '{print $1}')
scan_trainers
slow=""
if [[ -n $cmd_log ]]; then
  if [[ -r $cmd_log ]]; then
    hit=$(faults_in < "$cmd_log")
    [[ -n $hit ]] && fault="command log: $hit"
    slow=$(grep -F "[GPU-SLOW]" "$cmd_log" | head -1)
  else
    problem="${problem:-command log unreadable}"
  fi
fi
for p in ${=TRAINER_PIDS}; do kill -0 $p 2>/dev/null || fault="${fault:-trainer pid $p exited}"; done
stopped=$(tail -c +$(( notes_before + 1 )) "$notes" 2>/dev/null | grep "STOP RULE" | head -1)
[[ -n $fault ]] && echo "$(date '+%F %T') $name: $fault" > "$fault_flag"
echo "$(date '+%F %T') end $name exit=$code seconds=$(( $(date +%s) - start )) peak_rss_bytes=$rss session_log=$cmd_log fault=${fault:-none} slow=${slow:-none} watcher_stop=${stopped:-none} problem=${problem:-none}" >> "$out/gpu-runs.txt"
if [[ -n $fault || -n $problem || -n $stopped ]]; then exit 96; fi
exit $code
