#!/bin/zsh
# run_all.sh : the whole experiment. Waits for any running corpus replay to end, trains 4x64, then 1x128, and plays the
# matches as 1x128's checkpoints appear. Start it detached:  nohup ./run_all.sh > run_all.log 2>&1 &
set -eu
X=${0:A:h}
free=$(df -g "$HOME" | awk 'NR==2 {print $4}')
(( free >= 60 )) || { print -u2 "only $free GB free; 60 wanted for 600 checkpoints and 300 match files"; exit 1; }
print "$(date '+%F %T') waiting for running corpus replays to end"
while pgrep -f -- '--replay-corpus' > /dev/null; do sleep 60; done
print "$(date '+%F %T') 4x64: start"
$X/run.sh 4x64
print "$(date '+%F %T') 4x64: ended; 1x128: start"
$X/run.sh 1x128 &
trainer=$!
python3 $X/matches.py --follow &
matches=$!
result=0
wait $trainer || result=$?
print "$(date '+%F %T') 1x128: ended (exit $result)"
(( result == 0 )) || { kill $matches 2>/dev/null || true; exit $result; }
wait $matches
print "$(date '+%F %T') all done"
