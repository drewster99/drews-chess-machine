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
typeset -A offset
for f in $cmd_log $trainer_logs; do offset[$f]=$(stat -f %z "$f" 2>/dev/null || echo 0); done
tick=0
stop() {
  echo "$(date '+%Y-%m-%d %H:%M:%S') STOP RULE: $1 — SIGINT to $cmd_pid (SIGTERM after 10 s if still running)" >> "$notes"
  kill -INT $cmd_pid 2>/dev/null
  # Commands without a SIGINT handler of their own (--probe-model) keep
  # running on SIGINT; the analysis command is ours to end.
  for i in {1..10}; do kill -0 $cmd_pid 2>/dev/null || exit 1; sleep 1; done
  kill -TERM $cmd_pid 2>/dev/null
  exit 1
}
while kill -0 $cmd_pid 2>/dev/null; do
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
