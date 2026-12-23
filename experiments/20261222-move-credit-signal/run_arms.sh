#!/bin/zsh
# run_arms.sh <run> [<run> ...] : phase 3, the arms one after another, each 500,000 -> 550,000 (launch.sh), with its
# checkpoints scored on the large set as they appear (score_large.py --follow). The next arm starts only when the
# previous one trained every step and saved the last: a health stop, GPU fault or failed save needs a person first.
# That is read from what the arm wrote, not from its exit status: zsh's wait reports 145 for a trainer that was ever
# paused (pause_training_on_battery.py), however it ended.
set -u
X=${0:A:h}
STEPS=50000
finished() {
  grep -q "^\[REPLAY\] done: steps=$STEPS " $X/train-$1.stdout \
    && [[ -e "$HOME/Library/Application Support/DrewsChessMachine/Models/20261222-mxrv-$1-latest-step$((500000 + STEPS)).safetensors" ]] \
    && python3 -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["termination_reason"] != "step_limit_reached")' $X/results-$1.json
}
for run in "$@"; do
  [[ ! -e $X/results-$run.json && ! -e $X/train-$run.stdout ]] || { print "$(date '+%F %T') $run: outputs exist, not started"; exit 1; }
  accept=params
  [[ $run == lambda* ]] && accept=params,move_credit
  print "$(date '+%F %T') $run: start"
  DCM_ACCEPT_INEXACT=$accept $X/launch.sh $run $STEPS &
  trainer=$!
  sleep 120
  python3 $X/score_large.py $run --follow || print "$(date '+%F %T') $run: scoring stopped, the trainer goes on"
  while kill -0 $trainer 2>/dev/null; do sleep 10; done
  finished $run || { print "$(date '+%F %T') $run: trainer ended early, stopping here"; exit 1; }
  print "$(date '+%F %T') $run: trainer finished"
done
