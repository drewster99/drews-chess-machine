#!/bin/zsh
# rerun_from_498000.sh : does R-mxrv, trained again from before the split, give what it gave the first time?
# (owner request 2026-12-22.) Resumes R-mxrv's own save at 498,000 with R-mxrv's own parameters on the arms' build for
# 2,000 steps: the replay buffer is rebuilt from the corpus and the last two checkpoints before the split, 499,000 and
# 500,000 (the arms' start file), are made again. Then compares batches, losses and both checkpoints' weights with
# R-mxrv's record and scores them on the large set.
# The owner allowed this run on battery, beside no other trainer.
set -u
X=${0:A:h}
SUPPORT="$HOME/Library/Application Support/DrewsChessMachine"
BIN="$SUPPORT/FrozenBuilds/$(<$X/frozen-build.txt).app/Contents/MacOS/DrewsChessMachine"
STEM="$SUPPORT/Models/20261222-mxrv-recheck498-latest"
LOGS="$HOME/Library/Logs/DrewsChessMachine"
[[ ! -e $X/results-recheck498.json && ! -e $STEM.safetensors ]] || { print "outputs exist, not started"; exit 1; }
print "$(date '+%F %T') start"
caffeinate -i "$BIN" --replay-corpus 20260704-215145-op24Gp \
  --start-model "$SUPPORT/Models/20261201-mxrv-elite-unlik-latest-step498000.safetensors" --resume-exact \
  --parameters $X/../20261201-mxrv-5x3x3-elite/parameters.json --out-model "$STEM.safetensors" \
  --epochs 7 --training-step-limit 2000 --enumerate-checkpoints --output $X/results-recheck498.json \
  > $X/train-recheck498.stdout 2>&1
code=$?
print "$(date '+%F %T') trainer exit $code"
(( code == 0 )) || exit $code
LOG=$(grep -l "20261222-mxrv-recheck498-latest" $LOGS/dcm_log_*.txt | tail -1)
print "session log $LOG"; grep -hE "\[RESUME\] (EXACT|NOT EXACT)" $LOG
for step in 499000 500000; do python3 $X/check_against_rmxrv.py $LOG $STEM-step$step.safetensors $step; done
python3 $X/score_large.py recheck498
python3 - $X <<'PY'
import json, pathlib, re, sys
x = pathlib.Path(sys.argv[1])
read = lambda p: {int(re.search(r"step(\d+)\.", d["model"])[1]): d for d in map(json.loads, open(p)) if re.search(r"step(\d+)\.", d["model"])}
mine, logged = read(x / "large_probe-recheck498.jsonl"), read(x / "../20261201-mxrv-5x3x3-elite/large_probe.jsonl")
for step in sorted(mine):
    print(f"step {step}: large-set pElo {mine[step]['pElo']:.3f} now, {logged[step]['pElo']:.3f} logged")
PY
