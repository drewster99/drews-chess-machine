#!/bin/zsh
# Phase 9 GPU data command runner (phase 8's, with phase 9's review fixes): runs one frozen-build command under the GPU
# watcher (../gpu_watch.sh) beside the live trainer, with /usr/bin/time -l for its peak footprint. Never signals a trainer:
# every signal goes only to a process still running the frozen binary and not a trainer's PID. One analysis command at a
# time: a lock folder (../analysis-gpu.lock, made atomically by mkdir) refuses a second runner. A log that already exists
# is refused (a retry never truncates the evidence).
#
# The command never runs unwatched: if its session log is not found within 120 s, or the watcher ends while
# the command still runs, the command is interrupted (SIGINT, then SIGTERM) and this fails. Fault tags in
# either trainer's log written since just before launch are checked once the watcher is attached (covering
# the attach window, which the watcher, reading from its own start, does not see) and again at the end.
# The watcher reads the trainers' logs from the same pre-launch offsets (TRAINER_OFFSETS), so no window is
# unwatched. A fault writes gpu-fault-active, which refuses every later launch until removed by hand
# (NETWORK_INSIGHT_PLAN.md "Cost and contention": a GPU fault ends analysis GPU work for the night).
# Faults are classified by ../gpu_faults.sh, the watcher's own classifier.
# Exit: the command's status (0 clean); 95 a [GPU-SLOW] line and nothing else wrong (the command finished,
# or the watcher stopped it for that line alone); 96 fault, lost watcher, unreadable log, no session log or
# any other stop; 97 refused (marker).
# usage: run_gpu.sh <name> <frozen app> <args...>   (log: <name>.log, summary line in gpu-runs.txt)
set -u
setopt pipefail
source ${0:A:h}/../gpu_faults.sh || { echo "run_gpu: gpu_faults.sh missing" >&2; exit 2; }
name=$1; app=$2; shift 2
bin="$app/Contents/MacOS/DrewsChessMachine"
out=${0:A:h}
notes=$out/gpu-watch-notes.txt
fault_flag=$out/gpu-fault-active
refuse() { echo "$(date '+%F %T') refused $name: $1" >> "$out/gpu-runs.txt"; exit ${2:-97}; }
# The lock first: every later check holds for the launch that follows it.
lock=$out/../analysis-gpu.lock
mkdir "$lock" 2>/dev/null || refuse "another analysis command holds $lock"
trap 'rmdir "$lock" 2>/dev/null' EXIT
[[ -e $fault_flag ]] && refuse "$(cat $fault_flag)"
frozen="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds"
[[ ${bin:A} == $frozen/DCM-*.app/Contents/MacOS/DrewsChessMachine && -x ${bin:A} ]] || refuse "$app is not a frozen build"
bin=${bin:A}
# Only this phase's analysis commands.
[[ $1 == (--saliency|--head-agreement|--eval-corpus) ]] || refuse "$1 is not a phase-9 analysis command"
# R-mxrv (pid 45874, dcm_log_20261209-223228.txt) finished its 1,000,000 steps overnight 2026-12-15/16 and exited;
# from then on only file-every-block is watched (a finished trainer's PID would read as a trainer that exited).
export TRAINER_PIDS="70508"
export TRAINER_LOGS="$HOME/Library/Logs/DrewsChessMachine/dcm_log_20261211-210236-2.txt"
export LLVM_PROFILE_FILE=/dev/null
# The watched trainer is the one these values name: its PID runs file-every-block's frozen build (exact executable)
# and holds its log open (exact path; the whole listing is read, so pipefail sees no closed pipe).
[[ "$(ps -p ${=TRAINER_PIDS} -o command= 2>/dev/null)" == "$frozen/DCM-2898-4886bc9d.app/Contents/MacOS/DrewsChessMachine --replay-corpus "* ]] \
  || refuse "trainer pid $TRAINER_PIDS is not file-every-block's" 96
(( $(lsof -p ${=TRAINER_PIDS} -Fn 2>/dev/null | grep -cxF "n$TRAINER_LOGS") >= 1 )) \
  || refuse "trainer pid $TRAINER_PIDS does not hold $TRAINER_LOGS" 96
# The log is reserved after the preflight, exclusively: a retry never truncates the evidence.
setopt noclobber
: > "$out/$name.log" 2>/dev/null || refuse "$out/$name.log exists"
unsetopt noclobber
typeset -A before
offsets=()
for f in ${=TRAINER_LOGS}; do
  before[$f]=$(stat -f %z "$f") || { echo "$(date '+%F %T') refused $name: trainer log $f unreadable" >> "$out/gpu-runs.txt"; exit 96; }
  offsets+=(${before[$f]})
done
export TRAINER_OFFSETS="${offsets[*]}"
notes_before=$(stat -f %z "$notes" 2>/dev/null || echo 0)
fault=""; problem=""
scan_trainers() {
  local f hit
  for f in ${=TRAINER_LOGS}; do
    [[ -r $f ]] || { problem="trainer log ${f:t} unreadable"; continue; }
    (( $(stat -f %z "$f") >= before[$f] )) || { problem="trainer log ${f:t} shorter than at launch"; continue; }
    new=$(tail -c +$(( before[$f] + 1 )) "$f") || { problem="trainer log ${f:t}: read failed"; continue; }
    hit=$(print -r -- "$new" | gpu_fault_line)
    [[ -n $hit ]] && fault="trainer log ${f:t}: $hit"
  done
}
# A process is ours to signal only while it is the time wrapper's child, runs the frozen binary and is no trainer.
ours() {
  local p=$1 t
  [[ -n ${pid:-} ]] || return 1
  for t in ${=TRAINER_PIDS}; do (( p == t )) && return 1; done
  [[ "$(ps -p $p -o ppid= 2>/dev/null | tr -d ' ')" == "$pid" ]] || return 1
  [[ "$(ps -p $p -o command= 2>/dev/null)" == "$bin"* ]]
}
interrupt() {
  local child=$1
  ours $child && kill -INT $child 2>/dev/null
  for i in {1..10}; do ours $child || return; sleep 1; done
  ours $child && kill -TERM $child 2>/dev/null
}
start=$(date +%s)
echo "$(date '+%F %T') start $name: $*" >> "$out/gpu-runs.txt"
/usr/bin/time -l "$bin" "$@" >> "$out/$name.log" 2>&1 &
pid=$!
cmd_log=""; child=""
# Interrupting the runner stops the command first (the lock is released by the EXIT trap after it).
trap '[[ -n $child ]] && interrupt $child; exit 96' INT TERM
# LOG_WAIT: seconds to wait for the session log (default 120). A command whose first log line comes late (a long
# corpus read before any GPU work, --eval-corpus) gets longer; nothing runs on the GPU before its log exists.
for i in {1..${LOG_WAIT:-120}}; do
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
  [[ -n $fault || -n $problem ]] && interrupt $child
  # Supervise: the command runs only while its watcher does.
  while kill -0 $pid 2>/dev/null; do
    if ! kill -0 $watch 2>/dev/null && kill -0 $child 2>/dev/null; then
      problem="watcher ended while the command ran"; interrupt $child; break
    fi
    sleep 5
  done
  wait $pid
  code=$?
  [[ "$(ps -p $watch -o command= 2>/dev/null)" == *gpu_watch.sh* ]] && kill $watch 2>/dev/null
elif kill -0 $pid 2>/dev/null; then
  problem="no session log found in ${LOG_WAIT:-120} s (never run unwatched)"
  # The command is the time wrapper's child; look again before giving up on it.
  for i in {1..30}; do [[ -n $child ]] && break; child=$(pgrep -P $pid); sleep 1; done
  [[ -n $child ]] && interrupt $child
  wait $pid
  code=$?
else
  wait $pid
  code=$?
  problem="the command ended before its session log was found"
fi
rss=$(grep "maximum resident set size" "$out/$name.log" | awk '{print $1}')
footprint=$(grep "peak memory footprint" "$out/$name.log" | awk '{print $1}')
scan_trainers
slow=""
if [[ -n $cmd_log ]]; then
  if [[ -r $cmd_log ]]; then
    hit=$(gpu_fault_line < "$cmd_log")
    [[ -n $hit ]] && fault="command log: $hit"
    slow=$(grep -F "[GPU-SLOW]" "$cmd_log" | head -1)
  else
    problem="${problem:-command log unreadable}"
  fi
fi
for p in ${=TRAINER_PIDS}; do kill -0 $p 2>/dev/null || fault="${fault:-trainer pid $p exited}"; done
stopped=$(tail -c +$(( notes_before + 1 )) "$notes" 2>/dev/null | grep "STOP RULE" | head -1)
[[ -n $fault ]] && echo "$(date '+%F %T') $name: $fault" > "$fault_flag"
echo "$(date '+%F %T') end $name exit=$code seconds=$(( $(date +%s) - start )) peak_rss_bytes=$rss peak_footprint_bytes=$footprint session_log=$cmd_log fault=${fault:-none} slow=${slow:-none} watcher_stop=${stopped:-none} problem=${problem:-none}" >> "$out/gpu-runs.txt"
[[ -n $fault || -n $problem ]] && exit 96
# A slow buffer alone: the command finished cleanly with a [GPU-SLOW] line, or the watcher stopped it for one
# and it ended by that signal (SIGINT 130, SIGTERM 143); any other status is an ordinary failure.
if [[ -n $slow ]] && { (( code == 0 )) && [[ -z $stopped ]] || { [[ $stopped == *"[GPU-SLOW]"* ]] && (( code == 130 || code == 143 )); }; }; then
  exit 95
fi
[[ -n $stopped ]] && exit 96
# 95-97 are this runner's own outcomes: a command's own status there is reported as a failure.
(( code >= 95 && code <= 97 )) && exit 96
exit $code
