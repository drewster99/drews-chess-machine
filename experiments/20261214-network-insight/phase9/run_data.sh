#!/bin/zsh
# Phase 9 data pipeline (NETWORK_INSIGHT_PLAN.md phase 9), every command through run_gpu.sh (watched, one at a time),
# stopping at the first failure. usage: run_data.sh <frozen app> <stage...>
#   stages: grad-ladder  saliency  heads  reliability
set -u
app=$1; shift
here=${0:A:h}
tag=${${app:t}%.app}
models="$HOME/Library/Application Support/DrewsChessMachine/Models"
model="$models/20261201-mxrv-elite-unlik-latest-step782000.safetensors"
final="$models/20261201-mxrv-elite-unlik-latest-step1000000.safetensors"
insight="$HOME/Library/Application Support/DrewsChessMachine/Insight"
step() { "$here/run_gpu.sh" "$@" || { echo "stopped at $1 (exit $?)"; exit 1; } }
for stage in "$@"; do
  case $stage in
    grad-ladder)
      for c in 512 1024 2048 4096 8192; do
        step "grad-pilot-$c-$tag" "$app" --saliency "$model" --saliency-out "$insight/saliency-pilot-$tag" --saliency-pilot \
          --ablation-chunk-positions $c
      done ;;
    saliency)
      # The chunk comes from this build's ladder on this checkpoint: one of the five rungs, every rung up to and including
      # it clean (exit 0 and no fault, slow buffer, watcher stop or problem in gpu-runs.txt, a recorded footprint), its
      # pilot report this build's and this model file's, within the fp32 bound and the plane check, every submission timed.
      chunk=${SALIENCY_CHUNK:?set SALIENCY_CHUNK to the largest clean rung of this build}
      python3 - "$here/gpu-runs.txt" "$insight/saliency-pilot-$tag" "$tag" "$chunk" "$model" <<'PY' || { echo "the ladder does not clear chunk $chunk"; exit 1; }
import hashlib, json, os, re, sys
runs, folder, tag, chunk, model = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
ladder = [512, 1024, 2048, 4096, 8192]
if chunk not in ladder:
    sys.exit(f"{chunk} is not a rung")
build = int(re.match(r"DCM-(\d+)-", tag)[1])
sha = hashlib.sha256(open(model, "rb").read()).hexdigest()
ends = {m[1]: m[0] for m in (re.search(r"end (grad-pilot-\d+-\S+) .*", l) for l in open(runs)) if m}
for c in ladder[: ladder.index(chunk) + 1]:
    line = ends.get(f"grad-pilot-{c}-{tag}", "")
    clean = all(k in line for k in (" exit=0 ", "fault=none", "slow=none", "watcher_stop=none", "problem=none"))
    clean = clean and re.search(r"peak_footprint_bytes=\d+ ", line) is not None
    r = json.load(open(os.path.join(folder, f"pilot-{c}.json")))
    clean = clean and r["build"] == build and r["model_file_sha256"] == sha and r["chunk_positions"] == c
    clean = clean and r["fp32_within_bound"] and r["submission_timing"]["gpu_ms_missing"] == 0
    clean = clean and r["finite_difference_agreement"] >= r["finite_difference_tolerance"]["required_agreement"]
    if not clean:
        sys.exit(f"rung {c}: not clean")
PY
      step "saliency-782000-$tag" "$app" --saliency "$model" --saliency-out "$insight/saliency-782000-$tag" \
        --ablation-chunk-positions $chunk ;;
    heads) step "heads-782000-$tag" "$app" --head-agreement "$model" --head-agreement-out "$insight/heads-782000-$tag" ;;
    reliability) step "reliability-$tag" "$app" --eval-corpus 20261108-100629-lahw9i --eval-model "$model" --eval-model "$final" \
      --eval-games 50000 --eval-reliability --eval-out "$here/reliability-$tag.jsonl" ;;
    *) echo "unknown stage $stage"; exit 2 ;;
  esac
done
echo "done: $*"
