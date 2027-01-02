#!/bin/zsh
# run.sh <4x64|1x128> : mint one arm's untrained model, then train it from step 0 to trainer step 120,000.
# Both arms use the same parameters, corpus and run seed, so their [BATCH-HASH] lines must be equal. Only the shape differs.
# Run one arm at a time: step times are part of the result. Plan and expected numbers: README.md.
set -eu
set -C
X=${0:A:h}
arm=${1:-}
case $arm in
  4x64) params=1708495 ;;
  1x128) params=1731343 ;;
  *) print -u2 "usage: run.sh 4x64|1x128"; exit 2 ;;
esac
if pgrep -f -- '--replay-corpus' > /dev/null; then print -u2 "another corpus replay is running; not started"; exit 1; fi
support="$HOME/Library/Application Support/DrewsChessMachine"
bin="$support/FrozenBuilds/DCM-3234-1fde4239.app/Contents/MacOS/DrewsChessMachine"
name=${X:t}-$arm
init="$support/Models/$name-init.safetensors"
latest="$support/Models/$name-latest.safetensors"
seed=7039237889981393104
for f in "$latest" $X/results-$arm.json $X/train-$arm.stdout; do
  [[ ! -e $f ]] || { print -u2 "$f exists; not started"; exit 1; }
done
export LLVM_PROFILE_FILE=/dev/null
if [[ ! -e $init ]]; then
  "$bin" --new-model --architecture $X/architecture-$arm.json --out-model "$init" \
    --name "depth-width 7x7 $arm" --seed $seed > $X/new-model-$arm.log 2>&1
fi
grep -q "($params params)" $X/new-model-$arm.log || { print -u2 "parameter count is not $params; see new-model-$arm.log"; exit 1; }
exec caffeinate -i "$bin" --replay-corpus 20260704-215145-op24Gp --start-model "$init" --seed $seed \
  --parameters $X/parameters.json --out-model "$latest" --enumerate-checkpoints \
  --epochs 7 --training-step-limit 120000 --output $X/results-$arm.json > $X/train-$arm.stdout 2>&1
