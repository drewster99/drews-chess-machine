#!/bin/zsh
# Watches one analysis GPU command beside the two live trainers
# (NETWORK_INSIGHT_PLAN.md, "Cost and contention"): every 5 s it scans the
# lines added since it started to the command's own session log for
# [GPU-SLOW] / [GPU-ERR] / [GPU-SYSLOG] / [GPU-INFLIGHT], and the trainers'
# session logs for the fault tags; every 30 s it checks both trainer PIDs.
# On a stop rule it appends one line to the notes file and sends SIGINT to
# the analysis command only (never to a trainer), then exits. It exits by
# itself when the command ends.
#
# usage: gpu_watch.sh <command pid> <command session log> <notes file>
#        (trainer PIDs and logs come from TRAINER_PIDS / TRAINER_LOGS)
set -u
cmd_pid=$1; cmd_log=$2; notes=$3
trainer_pids=(${=TRAINER_PIDS})
trainer_logs=(${=TRAINER_LOGS})
# Never signal anything but the analysis command: a PID of 0 or 1 (a process
# group, launchd) or a trainer's PID is refused before anything is watched.
if [[ ! $cmd_pid == <-> ]] || (( cmd_pid <= 1 )); then echo "gpu_watch: bad command pid '$cmd_pid'" >&2; exit 2; fi
for p in $trainer_pids; do
  if (( p == cmd_pid )); then echo "gpu_watch: command pid $cmd_pid is a trainer's" >&2; exit 2; fi
done
# The command's identity: a signal goes only to a process with this PID that
# still runs this command line (a PID reused after the command ended is
# never signalled).
cmd_line=$(ps -p $cmd_pid -o command= 2>/dev/null)
[[ -n $cmd_line ]] || exit 0
same_command() { [[ "$(ps -p $cmd_pid -o command= 2>/dev/null)" == "$cmd_line" ]]; }
typeset -A offset
# The command's own log is new: read it from its first byte (a fault logged
# before the watcher started is still seen). The trainers' logs from now.
offset[$cmd_log]=0
for f in $trainer_logs; do offset[$f]=$(stat -f %z "$f" 2>/dev/null || echo 0); done
tick=0
stop() {
  echo "$(date '+%Y-%m-%d %H:%M:%S') STOP RULE: $1 — SIGINT to $cmd_pid (SIGTERM after 10 s if still running)" >> "$notes"
  same_command && kill -INT $cmd_pid 2>/dev/null
  # Commands without a SIGINT handler of their own (--probe-model) keep
  # running on SIGINT; the analysis command is ours to end.
  for i in {1..10}; do same_command || exit 1; sleep 1; done
  same_command && kill -TERM $cmd_pid 2>/dev/null
  exit 1
}
while same_command; do
  for f in $cmd_log $trainer_logs; do
    [[ -f $f ]] || continue
    size=$(stat -f %z "$f")
    if (( size > offset[$f] )); then
      new=$(tail -c +$(( offset[$f] + 1 )) "$f" | head -c $(( size - offset[$f] )))
      offset[$f]=$size
      pattern='\[GPU-ERR\]|\[GPU-SYSLOG\]|\[GPU-INFLIGHT\]'
      [[ $f == $cmd_log ]] && pattern="$pattern|\\[GPU-SLOW\\]"
      hit=$(print -r -- "$new" | grep -E "$pattern" | grep -v "monitoring\|monitor start\|unavailable" | head -1)
      [[ -n $hit ]] && stop "$(basename $f): $hit"
    fi
  done
  if (( tick % 6 == 0 )); then
    for p in $trainer_pids; do kill -0 $p 2>/dev/null || stop "trainer pid $p exited"; done
  fi
  tick=$(( tick + 1 ))
  sleep 5
done
exit 0
