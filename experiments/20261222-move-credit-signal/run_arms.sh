#!/bin/zsh
# run_arms.sh <run> [<run> ...] : phase 3, the arms one after another, each 500,000 -> 550,000 (launch.sh), with its
# checkpoints scored on the large set as they appear (score_large.py --follow). The next arm starts only when the
# previous one ended with exit 0: a health stop, GPU fault or failed save needs a person first.
set -u
X=${0:A:h}
STEPS=50000
for run in "$@"; do
  [[ ! -e $X/results-$run.json && ! -e $X/train-$run.stdout ]] || { print "$(date '+%F %T') $run: outputs exist, not started"; exit 1; }
  accept=params
  [[ $run == lambda* ]] && accept=params,move_credit
  print "$(date '+%F %T') $run: start"
  DCM_ACCEPT_INEXACT=$accept $X/launch.sh $run $STEPS &
  trainer=$!
  sleep 120
  python3 $X/score_large.py $run --follow || print "$(date '+%F %T') $run: scoring stopped, the trainer goes on"
  wait $trainer; code=$?
  print "$(date '+%F %T') $run: trainer exit $code"
  (( code == 0 )) || exit $code
done
