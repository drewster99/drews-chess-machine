#!/bin/zsh
# Engram proof of concept (owner 2026-12-04): R-mxrv's architecture plus one Engram branch after block 0,
# 3 heads x 2^20 rows x 4 (table std 0.5), on R-mxrv's corpus, parameters and run seed, alongside R-mxrv.
#   a: graft of R-mxrv's step-420,000 trainer checkpoint, value_init zero, continued as an exact resume (gap: graft)
#   b: graft of R-mxrv's step-0 model (20261201-3-MxRV), value_init standard (memory engages from step 1)
# Usage: launch.sh a|b (env FROZEN=<frozen build name>; a: DCM-2833-4af774d5, b: DCM-2826-4a5af699). Makes the graft (refuses to overwrite), then trains 40,000 steps with enumerated checkpoints.
set -eu
ARM=$1; [[ $ARM == a || $ARM == b ]] || { echo "usage: launch.sh a|b"; exit 2; }
X=${0:A:h}
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/${FROZEN:?set FROZEN=DCM-<build>-<git8>}.app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
SEED=7039237889981393104   # R-mxrv's run seed (drawn, recorded in its lineage)
if [[ $ARM == a ]]; then SRC="$M/20261201-mxrv-elite-unlik-latest-step420000.safetensors"
else SRC="$M/20261201-041023-20261201-3-MxRV-manual.safetensors"; fi
G="$M/20261204-engram-poc-$ARM-graft.safetensors"
OUT="$M/20261204-engram-poc-$ARM-latest.safetensors"
[[ -e $G ]] || "$BIN" --derive-model --from "$SRC" --graft-to $X/arch-poc-$ARM.json --seed $SEED --out "$G" \
  > $X/graft-$ARM.stdout 2>&1
# a continues R-mxrv's trainer state from 420,000 (clock, schedule, momentum, corpus position, RNG streams):
# an exact resume whose only gap is the graft. b is a new run from the step-0 model under R-mxrv's seed.
if [[ $ARM == a ]]; then START=(--resume-exact --accept-inexact graft); else START=(--seed $SEED); fi
exec caffeinate -i "$BIN" --replay-corpus 20260704-215145-op24Gp --start-model "$G" "${START[@]}" \
  --parameters $X/../20261201-mxrv-5x3x3-elite/parameters.json \
  --out-model "$OUT" --epochs 7 --training-step-limit 40000 \
  --enumerate-checkpoints --output $X/results-$ARM-seg0.json > $X/train-$ARM-seg0.stdout 2>&1
