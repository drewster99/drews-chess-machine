#!/bin/zsh
# launch.sh : the 1x128 network trained again with the 2x64 run's settings (owner 2027-01-01: "pick one of them and rerun
# it with identical hyper params"). Trains beside ce-from-init (owner 2027-01-01: "Start it now. don't wait"), so its
# step times are not comparable with a run alone on the GPU.
set -u
X=${0:A:h}
STEPS=120000
STEM=20270101-1blk128-matched
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/$(<$X/frozen-build.txt).app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
say_line() { print "$(date '+%F %T') 1blk128-matched: $1" }
[[ ! -e $X/results.json && ! -e $X/train.stdout ]] || { say_line "outputs exist, not started"; exit 1; }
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
