#!/bin/zsh
# Wait for the fork's step-$1 checkpoint, then run its tick. Exits early (and says so) if the Mac goes on battery
# (owner 2026-11-26: stop training on battery, resume on AC) or the trainer exits.
S=$1; X=${0:A:h}; M="$HOME/Library/Application Support/DrewsChessMachine/Models"
until [[ -e "$M/20261123-zlra-elitecyc-unlik-latest-step$S.safetensors" ]]; do
  pmset -g batt | grep -q 'Battery Power' && { echo "ON BATTERY $(date)"; exit 0; }
  pgrep -f elitecyc-unlik-latest >/dev/null || { echo "TRAINING EXITED $(date)"; exit 0; }
  sleep 30
done
# R-elitecyc's own large-set record ends at 800,000; probe its matching 10k checkpoint (same set, same build) so the
# comparison continues. Appended once to its probe log, which table.py reads.
if (( S % 10000 == 0 )); then
  H=$X/../20261108-elitecyc-heldout/large_probe.jsonl
  C="$M/20261011-zlra-elitecyc-latest-step$S.safetensors"
  if [[ -e "$C" ]] && ! grep -q "elitecyc-latest-step$S.safetensors" $H; then
    B="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-2701-e5e79ab2.app/Contents/MacOS/DrewsChessMachine"
    T=$X/.cyc_probe_$S.jsonl
    "$B" --probe-model "$C" --probe-set-file "$HOME/Library/Application Support/DrewsChessMachine/OpsScripts/lichess_probes_large.json" --probe-out $T >/dev/null 2>&1 \
      && head -1 $T >> $H && rm $T || echo "R-elitecyc probe at $S FAILED"
  fi
fi
$X/tick.sh $S 2>&1 | tail -3 | cut -c1-250
