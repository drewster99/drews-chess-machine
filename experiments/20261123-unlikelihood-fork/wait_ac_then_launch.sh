#!/bin/zsh
# Owner 2026-11-26: stop training on battery, resume on AC. Waits for AC power, then starts segment $1 (launch-seg$1.sh)
# unless a corpus-replay run is already training.
N=$1; X=${0:A:h}
[[ -x $X/launch-seg$N.sh ]] || { echo "no launch-seg$N.sh"; exit 2; }
until pmset -g batt | grep -q "AC Power"; do sleep 60; done
if pgrep -f 'MacOS/DrewsChessMachine --replay-corpus' >/dev/null; then echo "$(date) replay run already running; not launching"; exit 1; fi
nohup $X/launch-seg$N.sh >/dev/null 2>&1 &
echo "$(date) AC; launched segment $N"
