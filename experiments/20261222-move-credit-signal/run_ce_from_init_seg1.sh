#!/bin/zsh
# run_ce_from_init_seg1.sh : segment 1 of ce-from-init, trainer step 100,000 to 1,000,000 (owner 2026-12-25: "keep this
# training run going to 1 million"). Exact resume of the step-100,000 save with the same frozen build, parameters and
# epoch budget, so [BATCH-HASH] lines must go on equal to R-mxrv's; R-mxrv's own record to 1,000,000 is the control.
# No --accept-inexact: a resume that is not exact is refused.
# Checkpoints are scored on the large set as they appear (score_large.py --follow).
set -u
X=${0:A:h}
RUN=ce-from-init
OUT=$RUN-seg1
START_STEP=100000
TARGET_STEP=1000000
STEPS=$(( TARGET_STEP - START_STEP ))
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/$(<$X/frozen-build.txt).app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
[[ ! -e $X/results-$OUT.json && ! -e $X/train-$OUT.stdout ]] || { print "$(date '+%F %T') $OUT: outputs exist, not started"; exit 1; }
print "$(date '+%F %T') $OUT: start"
caffeinate -i "$BIN" --replay-corpus 20260704-215145-op24Gp \
  --start-model "$M/20261222-mxrv-$RUN-latest-step${START_STEP}.safetensors" \
  --resume-exact \
  --parameters $X/parameters-$RUN.json \
  --out-model "$M/20261222-mxrv-$RUN-latest.safetensors" \
  --epochs 7 --training-step-limit $STEPS \
  --enumerate-checkpoints --output $X/results-$OUT.json \
  > $X/train-$OUT.stdout 2>&1 &
trainer=$!
sleep 120
python3 $X/score_large.py $RUN --follow || print "$(date '+%F %T') $OUT: scoring stopped, the trainer goes on"
while kill -0 $trainer 2>/dev/null; do sleep 10; done
if python3 -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["termination_reason"] != "step_limit_reached")' $X/results-$OUT.json; then
  print "$(date '+%F %T') $OUT: trainer finished"
else
  print "$(date '+%F %T') $OUT: trainer ended early"; exit 1
fi
