#!/bin/zsh
# run_ce_from_init.sh : plain cross-entropy from trainer step 0 to 100,000 (owner 2026-12-24: "yes but start from mxrv's
# init"). Starts from the saved untrained model R-mxrv started from, with R-mxrv's run seed, so [BATCH-HASH] lines must
# equal R-mxrv's; the one changed parameter is policy_move_credit. R-mxrv's own first 100,000 steps are the control.
# Checkpoints are scored on the large set as they appear (score_large.py --follow).
set -u
X=${0:A:h}
RUN=ce-from-init
STEPS=100000
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/$(<$X/frozen-build.txt).app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
[[ ! -e $X/results-$RUN.json && ! -e $X/train-$RUN.stdout ]] || { print "$(date '+%F %T') $RUN: outputs exist, not started"; exit 1; }
print "$(date '+%F %T') $RUN: start"
caffeinate -i "$BIN" --replay-corpus 20260704-215145-op24Gp \
  --start-model "$M/20261201-041023-20261201-3-MxRV-manual.safetensors" \
  --seed 7039237889981393104 \
  --parameters $X/parameters-$RUN.json \
  --out-model "$M/20261222-mxrv-$RUN-latest.safetensors" \
  --epochs 7 --training-step-limit $STEPS \
  --enumerate-checkpoints --output $X/results-$RUN.json \
  > $X/train-$RUN.stdout 2>&1 &
trainer=$!
sleep 120
python3 $X/score_large.py $RUN --follow || print "$(date '+%F %T') $RUN: scoring stopped, the trainer goes on"
while kill -0 $trainer 2>/dev/null; do sleep 10; done
if grep -q "^\[REPLAY\] done: steps=$STEPS " $X/train-$RUN.stdout \
  && python3 -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["termination_reason"] != "step_limit_reached")' $X/results-$RUN.json; then
  print "$(date '+%F %T') $RUN: trainer finished"
else
  print "$(date '+%F %T') $RUN: trainer ended early"; exit 1
fi
