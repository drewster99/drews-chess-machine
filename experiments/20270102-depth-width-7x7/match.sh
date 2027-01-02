#!/bin/zsh
# match.sh : 4x64 against 1x128 at the same trainer steps, 2,000 games each (1,000 held-out openings, both colors, first choice).
set -eu
X=${0:A:h}
support="$HOME/Library/Application Support/DrewsChessMachine"
bin="$support/FrozenBuilds/DCM-3240-f4e179df.app/Contents/MacOS/DrewsChessMachine"
export LLVM_PROFILE_FILE=/dev/null
for step in 20000 60000 120000; do
  out="$support/Matches/${X:t}-$step.json"
  [[ -e $out ]] || "$bin" --play-match "$support/Models/${X:t}-4x64-latest-step$step.safetensors" \
    --match-against "$support/Models/${X:t}-1x128-latest-step$step.safetensors" \
    --match-openings-corpus 20261108-100629-lahw9i --match-games 2000 --match-out "$out"
  python3 -c 'import json, sys; m = json.load(open(sys.argv[1])); print("%s: 4x64 %+.0f Elo (%+.0f to %+.0f)" % (sys.argv[2], m["elo"], m["elo_low"], m["elo_high"]))' "$out" $step
done
