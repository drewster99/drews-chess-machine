#!/bin/zsh
# Wait for POC arm $1's step-$2 checkpoint, then print its table row (probing it) and commit the probe record.
ARM=$1; S=$2; X=${0:A:h}; R=/Users/andrew/cursor/drews-chess-machine
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
until [[ -e "$M/20261204-engram-poc-$ARM-latest-step$S.safetensors" ]]; do
  pgrep -f "engram-poc-$ARM-latest" >/dev/null || { echo "TRAINING EXITED $(date)"; exit 0; }
  sleep 30
done
sleep 20   # the step line is logged after the save
python3 $X/table.py $ARM $S $S | tail -1
cd $R && git add experiments/20261204-engram-poc/large_probe-$ARM.jsonl && \
  git commit -qm "Engram POC-$ARM $S: large-set probe" -- experiments/20261204-engram-poc/large_probe-$ARM.jsonl && git push -q
git log --oneline -1
