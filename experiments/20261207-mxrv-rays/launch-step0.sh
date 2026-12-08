#!/bin/zsh
# Each selection gets its own immutable start model, rolling checkpoint and logs.
set -eu
selection=${1:?usage: launch-step0.sh all|rank|file|diagonal|antidiagonal}
case "$selection" in all|rank|file|diagonal|antidiagonal) ;; *) print -u2 "Unknown ray selection: $selection"; exit 2 ;; esac
experiment=${0:A:h}
support="$HOME/Library/Application Support/DrewsChessMachine"
models="$support/Models"
bin="$support/FrozenBuilds/DCM-2896-036c2a81.app/Contents/MacOS/DrewsChessMachine"
stem="20261207-mxrv-rays-step0-$selection"
graft="$models/$stem-graft.safetensors"
latest="$models/$stem-latest.safetensors"
parent="$models/20261201-041023-20261201-3-MxRV-manual.safetensors"
run="$experiment/step0-$selection"
[[ ! -e "$graft" && ! -e "$latest" ]] || { print -u2 "Model output already exists for $stem"; exit 1; }
mkdir "$run"
arch="$experiment/architecture.json"
if [[ $selection != all ]]; then
    python3 - "$arch" "$selection" "$run/architecture.json" <<'PY'
import json, sys
with open(sys.argv[1]) as source:
    arch = json.load(source)
key = "ray_" + sys.argv[2]
branch, = arch["architecture"]["engram"]["branches"]
feature, = (entry for entry in branch["feature_sets"] if entry["feature_set"] == key)
branch["feature_sets"] = [feature]
arch["label"] = "MxRV + " + key
with open(sys.argv[3], "x") as output:
    json.dump(arch, output, indent=2)
    output.write("\n")
PY
    arch="$run/architecture.json"
fi
seed=7039237889981393104
"$bin" --derive-model --from "$parent" --graft-to "$arch" --seed "$seed" --out "$graft" > "$run/graft.log" 2>&1
exec caffeinate -i "$bin" --replay-corpus 20260704-215145-op24Gp --start-model "$graft" \
    --seed "$seed" --parameters "$experiment/../20261201-mxrv-5x3x3-elite/parameters.json" \
    --out-model "$latest" --enumerate-checkpoints --epochs 7 --training-step-limit 1000000 --output "$run/results.json" > "$run/train.log" 2>&1
