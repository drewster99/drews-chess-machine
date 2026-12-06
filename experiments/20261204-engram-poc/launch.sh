#!/bin/zsh
# Engram proof of concept (owner 2026-12-04): R-mxrv's architecture plus one Engram branch after block 0,
# 3 heads x 2^20 rows x 4 (table std 0.5), on R-mxrv's corpus, parameters and run seed, alongside R-mxrv.
#   a: graft of R-mxrv's step-420,000 trainer checkpoint, value_init zero, continued as an exact resume (gap: graft)
#   b: graft of R-mxrv's step-0 model (20261201-3-MxRV), value_init standard (memory engages from step 1)
#   c: b's graft file and run, with engram_table_lr_multiplier 100 (parameters-c.json; owner 2026-12-04)
#   d: graft of R-mxrv's step-0 model with value_init normal(std 0.02) (arch-poc-d.json); touched_rows table updates,
#      no table momentum, multiplier 100 (parameters-d.json; owner 2026-12-05)
#   e: d's graft file (W_V normal 0.02) with dense table updates, table momentum 0.9, multiplier 100 (parameters-e.json)
#   f: graft with value_init normal(std 0.1) (arch-poc-f.json); e's table settings plus no weight decay on W_V (parameters-f.json; owner 2026-12-05)
#   h: g with the branch after the LAST block (block 4) instead of block 0 (arch-poc-h.json), parameters-f.json, to 1,000,000 (owner 2026-12-06)
#   g: f with one branch reading three feature sets (patch3x3_square + the pawn-window and knight joint keys, 3 heads each; arch-poc-g.json, format v14), parameters-f.json (owner 2026-12-05)
# Usage: launch.sh a|b (env FROZEN=<frozen build name>; a: DCM-2833-4af774d5, b: DCM-2826-4a5af699). Makes the graft (refuses to overwrite), then trains 40,000 steps with enumerated checkpoints.
set -eu
ARM=$1; [[ $ARM == a || $ARM == b || $ARM == c || $ARM == d || $ARM == e || $ARM == f || $ARM == g || $ARM == h ]] || { echo "usage: launch.sh a|b|c|d|e|f|g|h"; exit 2; }
X=${0:A:h}
BIN="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/${FROZEN:?set FROZEN=DCM-<build>-<git8>}.app/Contents/MacOS/DrewsChessMachine"
M="$HOME/Library/Application Support/DrewsChessMachine/Models"
SEED=7039237889981393104   # R-mxrv's run seed (drawn, recorded in its lineage)
if [[ $ARM == a ]]; then SRC="$M/20261201-mxrv-elite-unlik-latest-step420000.safetensors"
else SRC="$M/20261201-041023-20261201-3-MxRV-manual.safetensors"; fi
GRAFT_ARM=$ARM; [[ $ARM == c ]] && GRAFT_ARM=b; [[ $ARM == e ]] && GRAFT_ARM=d   # c and e reuse b's / d's graft file (identical init)
G="$M/20261204-engram-poc-$GRAFT_ARM-graft.safetensors"
OUT="$M/20261204-engram-poc-$ARM-latest.safetensors"
[[ -e $G ]] || "$BIN" --derive-model --from "$SRC" --graft-to $X/arch-poc-$GRAFT_ARM.json --seed $SEED --out "$G" \
  > $X/graft-$ARM.stdout 2>&1
# a continues R-mxrv's trainer state from 420,000 (clock, schedule, momentum, corpus position, RNG streams):
# an exact resume whose only gap is the graft. b is a new run from the step-0 model under R-mxrv's seed.
PARAMS=$X/../20261201-mxrv-5x3x3-elite/parameters.json; [[ $ARM == c ]] && PARAMS=$X/parameters-c.json; [[ $ARM == d ]] && PARAMS=$X/parameters-d.json; [[ $ARM == e ]] && PARAMS=$X/parameters-e.json; [[ $ARM == f || $ARM == g || $ARM == h ]] && PARAMS=$X/parameters-f.json
LIMIT=40000; [[ $ARM == h ]] && LIMIT=1000000
if [[ $ARM == a ]]; then START=(--resume-exact --accept-inexact graft); else START=(--seed $SEED); fi   # b through g: new run under R-mxrv's seed
exec caffeinate -i "$BIN" --replay-corpus 20260704-215145-op24Gp --start-model "$G" "${START[@]}" \
  --parameters "$PARAMS" \
  --out-model "$OUT" --epochs 7 --training-step-limit $LIMIT \
  --enumerate-checkpoints --output $X/results-$ARM-seg0.json > $X/train-$ARM-seg0.stdout 2>&1
