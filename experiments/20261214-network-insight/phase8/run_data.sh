#!/bin/zsh
# Phase 8 data pipeline (NETWORK_INSIGHT_PLAN.md phase 8), every command through run_gpu.sh (watched, one at a time),
# stopping at the first failure. usage: run_data.sh <frozen app> <stage...>
#   stages: patch-ladder  means  prop-ladder  prop  patch
set -u
app=$1; shift
here=${0:A:h}
tag=${${app:t}%.app}
map="$HOME/Library/Application Support/DrewsChessMachine/Ablation/map4-782k-large"
model="$HOME/Library/Application Support/DrewsChessMachine/Models/20261201-mxrv-elite-unlik-latest-step782000.safetensors"
insight="$HOME/Library/Application Support/DrewsChessMachine/Insight"
all="input,stem,block0.preact,block0.mid,block0.branch,block0.state,block1.preact,block1.mid,block1.branch,block1.state,block2.preact,block2.mid,block2.branch,block2.state,block3.preact,block3.mid,block3.branch,block3.state,block4.preact,block4.mid,block4.branch,block4.state,tower,policy.pre,value.conv,value.fc1"
meanable=${all#input,}
step() { "$here/run_gpu.sh" "$@" || { echo "stopped at $1 (exit $?)"; exit 1; } }
for stage in "$@"; do
  case $stage in
    patch-ladder)
      for c in 512 1024 2048 4096 8192; do
        step "patch-pilot-$c-$tag" "$app" --activation-patching "$model" --patching-out "$insight/patching-pilot-$tag" \
          --patching-pilot --ablation-chunk-positions $c
      done ;;
    means) step "means-map4-$tag" "$app" --ablation-analysis "$map" --ablation-set large --ablation-product means --ablation-sites "$meanable" ;;
    prop-ladder)
      for c in 512 1024; do
        step "prop-pilot-stem-$c-$tag" "$app" --ablation-analysis "$map" --ablation-set large --ablation-product propagation --ablation-sites stem \
          --ablation-allow-readback-difference stem --ablation-chunk-positions $c
      done ;;
    prop) step "prop-map4-$tag" "$app" --ablation-analysis "$map" --ablation-set large --ablation-product propagation --ablation-sites "$all" \
      --ablation-allow-readback-difference "$all" ;;
    patch) step "patch-782000-$tag" "$app" --activation-patching "$model" --patching-out "$insight/patching-782000-$tag" ;;
    *) echo "unknown stage $stage"; exit 2 ;;
  esac
done
echo "done: $*"
