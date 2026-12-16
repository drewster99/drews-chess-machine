#!/bin/zsh
# Phase 7 data (NETWORK_INSIGHT_PLAN.md phase 7): A4 lens ladder and lenses, A3 probes on R-mxrv 782,000 and on its
# untrained start model, the paired passes for A8 (and the tuned lens of 772,000), and B6. Every GPU command runs one
# at a time under run_gpu.sh (the watcher and stop rules). A non-zero runner exit stops the script.
# usage: run_p7.sh <frozen app> <stage...>   stages: ladder lenses probes twin pairs negadv
set -u
app=$1; shift
X=${0:A:h}
AS="$HOME/Library/Application Support/DrewsChessMachine"
M="$AS/Models"
I="$AS/Insight"
build=${app:t:r}
stats782="$I/activation-stats/DCM-3045-fef5d724-782000"
sample="$I/activation-stats/heldout-2026-10-sample-20000.json"
twin="$M/20261201-041023-20261201-3-MxRV-manual.safetensors"
ck() { print -r -- "$M/20261201-mxrv-elite-unlik-latest-step$1.safetensors"; }
run() { "$X/run_gpu.sh" "$@" || { echo "stopped: $1 (runner exit $?)"; exit 1; } }
mkdir -p "$I/logit-lens" "$I/concept-probes" "$I/pair-stats" "$I/negadv-audit"
for stage in "$@"; do
  case $stage in
  ladder)
    # The lens networks are a new graph: 512 → 8,192 on the large set, raw and tuned. The 8,192 rung is the
    # 782,000 result.
    for c in 512 1024 2048 4096 8192; do
      run "lens-782000-$c-$build" "$app" --logit-lens "$(ck 782000)" --lens-out "$I/logit-lens/$build-782000-chunk$c" \
        --activation-stats-folder "$stats782" --lens-chunk-positions $c
    done ;;
  lenses)
    # 782,000 with its F3 statistics (the ladder's graph, approved at 8,192 on DCM-3065: the lens network is
    # unchanged since), then 6 earlier checkpoints; 772,000's tuned lens from its paired pass.
    run "lens-782000-$build" "$app" --logit-lens "$(ck 782000)" --lens-out "$I/logit-lens/$build-782000" \
      --activation-stats-folder "$stats782"
    for s in 100000 250000 400000 550000 700000; do
      run "lens-$s-$build" "$app" --logit-lens "$(ck $s)" --lens-out "$I/logit-lens/$build-$s"
    done
    run "lens-772000-$build" "$app" --logit-lens "$(ck 772000)" --lens-out "$I/logit-lens/$build-772000" \
      --activation-stats-folder "$I/pair-stats/$build-772000-782000" ;;
  probes)
    run "probes-782000-$build" "$app" --concept-probes "$(ck 782000)" --activation-sample-file "$sample" \
      --activation-stats-folder "$stats782" --concept-seed 7 --concept-out "$I/concept-probes/$build-782000" ;;
  twin)
    run "stats-twin-$build" "$app" --activation-stats "$twin" --activation-sample-file "$sample" \
      --activation-out "$I/activation-stats/$build-twin-step0" ${=TWIN_ALLOW:-}
    run "probes-twin-$build" "$app" --concept-probes "$twin" --activation-sample-file "$sample" \
      --activation-stats-folder "$I/activation-stats/$build-twin-step0" --concept-seed 7 \
      --concept-out "$I/concept-probes/$build-twin-step0" ;;
  pairs)
    sites=stem,block0.state,block1.state,block2.state,block3.state,block4.state,tower,value.fc1
    for pair in "732000 742000" "742000 752000" "752000 762000" "762000 772000" "772000 782000"; do
      a=${pair% *}; b=${pair#* }
      run "pair-$a-$b-$build" "$app" --activation-pair-stats "$(ck $a)" --activation-pair-with "$(ck $b)" \
        --activation-sample-file "$sample" --activation-sites "$sites:$sites" --activation-out "$I/pair-stats/$build-$a-$b"
    done
    run "pair-782000-twin-$build" "$app" --activation-pair-stats "$(ck 782000)" --activation-pair-with "$twin" \
      --activation-sample-file "$sample" --activation-sites "$sites:$sites" --activation-out "$I/pair-stats/$build-782000-twin" \
      ${=TWIN_PAIR_ALLOW:-} ;;
  negadv)
    run "negadv-pilot-$build" "$app" --negadv-audit "$(ck 782000)" --negadv-corpus 20260704-215145-op24Gp --negadv-seed 7 \
      --negadv-batches 1 --negadv-out "$I/negadv-audit/$build-pilot-782000"
    later=$(ck 800000),$(ck 850000),$(ck 900000),$(ck 950000),$(ck 980000)
    run "negadv-782000-$build" "$app" --negadv-audit "$(ck 782000)" --negadv-corpus 20260704-215145-op24Gp --negadv-seed 7 \
      --negadv-batches 4 --negadv-later "$later" --stockfish /Users/andrew/bin/stockfish \
      --stockfish-cache "$I/stockfish-cache" --negadv-out "$I/negadv-audit/$build-782000" ;;
  *) echo "unknown stage $stage"; exit 2 ;;
  esac
done
