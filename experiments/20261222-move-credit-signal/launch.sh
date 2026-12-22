#!/bin/zsh
# launch.sh <run> <steps> : one move-credit run, an exact resume of R-mxrv's save at trainer step 500,000 with the
# parameters in parameters-<run>.json. Same corpus position, sampler and learning-rate schedule as R-mxrv, so
# [BATCH-HASH] lines at the same trainer steps must equal R-mxrv's; R-mxrv's own record is the control.
# DCM_ACCEPT_INEXACT names the accepted gaps (`params` is the credit change itself; `move_credit` for lambda < 1).
set -u
X=${0:A:h}
RUN=$1
STEPS=$2
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/$(<$X/frozen-build.txt).app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
ACCEPT=()
[[ -n "${DCM_ACCEPT_INEXACT:-}" ]] && ACCEPT=(--accept-inexact "$DCM_ACCEPT_INEXACT")
exec caffeinate -i "$BIN" --replay-corpus 20260704-215145-op24Gp \
  --start-model "$M/20261201-mxrv-elite-unlik-latest-step500000.safetensors" \
  --resume-exact "${ACCEPT[@]}" \
  --parameters $X/parameters-$RUN.json \
  --out-model "$M/20261222-mxrv-$RUN-latest.safetensors" \
  --epochs 7 --training-step-limit $STEPS \
  --enumerate-checkpoints --output $X/results-$RUN.json \
  > $X/train-$RUN.stdout 2>&1
