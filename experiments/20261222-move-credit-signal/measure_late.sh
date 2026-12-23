#!/bin/zsh
# measure_late.sh <new folder> : R-mxrv, lambda08 and uniform at six judged checkpoints: loss on 2,000 held-out elite games,
# and Stockfish's grade of each network's first choice on 2,000 held-out positions (it measures, it never trains).
set -u
X=${0:A:h}; out=$1; S="$HOME/Library/Application Support/DrewsChessMachine"; export LLVM_PROFILE_FILE=/dev/null
B="$S/FrozenBuilds/$(<$X/frozen-build.txt).app/Contents/MacOS/DrewsChessMachine"
heldout=20261108-100629-lahw9i
steps=(525000 530000 535000 540000 545000 550000)
typeset -A probes=(rmxrv $X/../20261201-mxrv-5x3x3-elite/large_probe.jsonl lambda08 $X/large_probe-lambda08.jsonl uniform $X/large_probe-uniform.jsonl)
typeset -A stem=(rmxrv 20261201-mxrv-elite-unlik lambda08 20261222-mxrv-lambda08 uniform 20261222-mxrv-uniform)
fail() { print "$1 failed:"; tail -3 $2; exit 1; }
mkdir $out || exit 1
models=()
for r in rmxrv lambda08 uniform; do
  for s in $steps; do
    models+=(--eval-model "$S/Models/${stem[$r]}-latest-step$s.safetensors")
    grep -F "${stem[$r]}-latest-step$s.safetensors" ${probes[$r]} | tail -1
  done > $out/$r.jsonl
  "$B" --freeze-checkpoint-list $out/$r.jsonl --checkpoint-list-out $out/$r.json > $out/list-$r.log 2>&1 || fail "list $r" $out/list-$r.log
done
"$B" --eval-corpus $heldout $models --eval-games 2000 --eval-out $out/eval_heldout.jsonl > $out/eval.log 2>&1 || fail "held-out loss" $out/eval.log
for r in rmxrv lambda08 uniform; do
  "$B" --stockfish-loss --checkpoint-list $out/$r.json --loss-steps ${(j:,:)steps} --stockfish ~/bin/stockfish --stockfish-cache "$S/Insight/stockfish-cache" \
    --loss-out $out/stockfish-$r --loss-corpus $heldout > $out/stockfish-$r.log 2>&1 || fail "Stockfish $r" $out/stockfish-$r.log
done
for r in lambda08 uniform; do
  print "== $r"; python3 -B $X/compare_stockfish_loss.py $out/stockfish-rmxrv $out/stockfish-$r || { print "comparing $r failed"; exit 1; }
done
