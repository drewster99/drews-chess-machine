#!/bin/zsh
# Probes the live Engram runs' new checkpoints (probe_all.py is idempotent) until every stem given as
# <stem>:<step> has its checkpoint at that step probed, then exits so the caller is notified.
set -u
cd "${0:A:h}"
models="$HOME/Library/Application Support/DrewsChessMachine/Models"
while true; do
    pending=0   # checked before probing, so a target that exists is always probed before the exit
    for t in "$@"; do
        [[ -f "$models/${t%%:*}-step${t##*:}.safetensors" ]] || pending=1
    done
    python3 probe_all.py --workers 4 || exit $?
    (( pending )) || exit 0
    sleep 900
done
