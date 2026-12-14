#!/bin/zsh
# Phase 3: checkpoint history, failure atlas and dynamics of R-mxrv (CPU only), from the frozen build.
# usage: run_history.sh <frozen app>
set -u
app=$1
S="$HOME/Library/Application Support/DrewsChessMachine"
L="$HOME/Library/Logs/DrewsChessMachine"
X=${0:A:h}/../../20261201-mxrv-5x3x3-elite
logs="$L/dcm_log_20261130-221309.txt,$L/dcm_log_20261130-222312.txt,$L/dcm_log_20261201-184016.txt,$L/dcm_log_20261204-081726.txt,$L/dcm_log_20261205-002505.txt,$L/dcm_log_20261206-110019.txt,$L/dcm_log_20261209-223228.txt"
LLVM_PROFILE_FILE=/dev/null /usr/bin/time -l "$app/Contents/MacOS/DrewsChessMachine" --checkpoint-history \
  --checkpoint-list "$X/insight/checkpoints.json" --probe-records "$S/Insight/probe-records" \
  --probe-set-file "$S/OpsScripts/lichess_probes_large.json" --parameters "$X/parameters.json" \
  --history-out "$S/Insight/history-rmxrv" --history-logs "$logs"
