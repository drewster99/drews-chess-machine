#!/bin/zsh
# Owner 2026-11-30 07:29: "stop training. restart it at 2:00pm". Sleeps until 14:00 local, then waits for AC power
# (owner 2026-11-26: no training on battery) and launches segment 4. Detached so it outlives the session; a reboot kills it.
X=/Users/andrew/cursor/drews-chess-machine/experiments/20261123-unlikelihood-fork
LOG=$X/start_seg4_at_1400.log
T=$(date -j -f "%Y-%m-%d %H:%M:%S" "$(date +%Y-%m-%d) 14:00:00" +%s)
echo "$(date) waiting until $(date -r $T)" >> $LOG
while (( $(date +%s) < T )); do sleep 30; done
until pmset -g batt | grep -q "AC Power"; do echo "$(date) on battery, waiting" >> $LOG; sleep 60; done
if pgrep -f "MacOS/DrewsChessMachine --replay-corpus" >/dev/null; then echo "$(date) a replay run is already running; not launching" >> $LOG; exit 1; fi
nohup $X/launch-seg4.sh >/dev/null 2>&1 &!
echo "$(date) launched segment 4" >> $LOG
