#!/bin/zsh
# run_all.sh : the whole experiment. Trains 4x64 and 1x128 at the same time (owner order 2027-01-02) and plays each match once
# both have saved that step. Start it detached:  nohup ./run_all.sh > run_all.log 2>&1 &
set -eu
X=${0:A:h}
free=$(df -g "$HOME" | awk 'NR==2 {print $4}')
(( free >= 20 )) || { print -u2 "only $free GB free; 20 wanted (about 10 for 600 checkpoints and 300 match files)"; exit 1; }
if pgrep -f -- '--replay-corpus' > /dev/null; then print -u2 "another corpus replay is running; not started"; exit 1; fi
print "$(date '+%F %T') 4x64 and 1x128: start"
$X/run.sh 4x64 & deep=$!
$X/run.sh 1x128 & wide=$!
python3 $X/disk_guard.py & guard=$!
python3 $X/matches.py --follow $deep $wide & matches=$!
failed=0
wait $deep || { failed=$?; print "$(date '+%F %T') 4x64: exit $failed"; }
wait $wide || { failed=$?; print "$(date '+%F %T') 1x128: exit $failed"; }
print "$(date '+%F %T') both trainers ended"
kill $guard 2>/dev/null || true
wait $matches || { failed=$?; print "$(date '+%F %T') matches: exit $failed"; }
print "$(date '+%F %T') ended ($failed)"
exit $failed
