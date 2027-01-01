#!/bin/zsh
# launch.sh : the 1x128 network trained again with the 2x64 run's settings (owner 2027-01-01: "pick one of them and rerun
# it with identical hyper params"). Waits for the ce-from-init trainer to reach its step limit, so the two never share the
# GPU; if ce-from-init ends any other way this run is not started, because the cause has to be looked at first.
set -u
X=${0:A:h}
CE=$X/../20261222-move-credit-signal
CE_RUNNER=7752
STEPS=120000
STEM=20270101-1blk128-matched
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/$(<$X/frozen-build.txt).app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
say_line() { print "$(date '+%F %T') 1blk128-matched: $1" }
[[ ! -e $X/results.json && ! -e $X/train.stdout ]] || { say_line "outputs exist, not started"; exit 1; }
say_line "waiting for ce-from-init"
while ps -p $CE_RUNNER -o command= | grep -q run_ce_from_init_seg2; do sleep 20; done
if ! /usr/bin/python3 -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["termination_reason"] != "step_limit_reached")' $CE/results-ce-from-init-seg2.json; then
  say_line "ce-from-init did not finish normally, not started"; exit 1
fi
say_line "start"
caffeinate -i "$BIN" --replay-corpus 20260624-192615-w3aA5b \
  --start-model "$M/20260711-qeu8-1blk128-fresh.safetensors" \
  --seed 20270101 \
  --parameters $X/parameters.json \
  --out-model "$M/$STEM-latest.safetensors" \
  --epochs 12 --training-step-limit $STEPS \
  --enumerate-checkpoints --output $X/results.json \
  > $X/train.stdout 2>&1
say_line "trainer ended, exit $?"
