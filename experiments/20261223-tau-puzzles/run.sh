#!/bin/zsh
set -u
B="/Users/andrew/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-3249-a36c4f85.app/Contents/MacOS/DrewsChessMachine"
M="/Users/andrew/Library/Application Support/DrewsChessMachine/Models"
export LLVM_PROFILE_FILE=/dev/null
LARGE="/Users/andrew/Library/Application Support/DrewsChessMachine/OpsScripts/lichess_probes_large.json"
typeset -A stem=(rmxrv 20261201-mxrv-elite-unlik uniform 20261222-mxrv-uniform lambda08 20261222-mxrv-lambda08 lambda09 20261222-mxrv-lambda09)
for step in 550000 510000; do
  for arm in rmxrv uniform lambda08 lambda09; do
    f="$M/${stem[$arm]}-latest-step$step.safetensors"; [[ -e $f ]] || continue
    for set in wide large; do
      out=pos-$arm-$step-$set.jsonl
      if [[ $set == large ]]; then setargs=(--probe-set-file "$LARGE"); else setargs=(--probe-set wide); fi
      [[ -s $out ]] || "$B" --probe-model "$f" $setargs --probe-out sum-$arm-$step-$set.json --probe-positions-out $out > log-$arm-$step-$set.txt 2>&1 || { echo "probe failed $arm $step $set"; exit 1; }
      /usr/bin/python3 tau_pelo.py $out 1.0 0.5 0.2 0.0001 > tau-$arm-$step-$set.json || exit 1
    done
  done
done
echo done
