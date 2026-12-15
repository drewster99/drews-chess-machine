#!/bin/zsh
# Phase 5 data commands (NETWORK_INSIGHT_PLAN.md phase 5), one GPU command at a time under the watcher
# (run_gpu.sh), from one frozen build: F3 statistics of R-mxrv 782,000 over the held-out sample, map 4's
# R7 statistics product (replay check of all 26 sites first), and A5 quiet matches for block0.state and
# block2.state into map 4. The five block branches are allowed to differ (notes decision 3).
# usage: run_phase5.sh <frozen app>
set -u
app=$1
out=${0:A:h}
I="$HOME/Library/Application Support/DrewsChessMachine/Insight/activation-stats"
M="$HOME/Library/Application Support/DrewsChessMachine/Models/20261201-mxrv-elite-unlik-latest-step782000.safetensors"
MAP="$HOME/Library/Application Support/DrewsChessMachine/Ablation/map4-782k-large"
SAMPLE="$I/heldout-2026-10-sample-20000.json"
STATS="$I/${app:t:r}-782000"
B=block0.branch,block1.branch,block2.branch,block3.branch,block4.branch
SITES=$(python3 -c "import json;print(','.join(s['id'] for s in json.load(open('$MAP/manifest.json'))['sites']))")
"$out/run_gpu.sh" stats-${app:t:r}-782000 "$app" --activation-stats "$M" --activation-sample-file "$SAMPLE" \
  --activation-out "$STATS" --activation-allow-readback-difference $B || exit 1
"$out/run_gpu.sh" map4-stats-${app:t:r} "$app" --ablation-analysis "$MAP" --ablation-product stats --ablation-sites "$SITES" \
  --ablation-set large --ablation-allow-readback-difference $B || exit 1
for site in block0.state block2.state; do
  "$out/run_gpu.sh" quiet-$site-${app:t:r} "$app" --activation-stats "$M" --activation-sample-file "$SAMPLE" \
    --quiet-matches $site --activation-stats-folder "$STATS" --ablation-run "$MAP" || exit 1
done
