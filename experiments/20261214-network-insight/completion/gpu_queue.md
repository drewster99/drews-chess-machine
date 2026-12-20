# C2 / C3 GPU queue (run after the C1 agent's GPU work finishes)

Everything here needs the GPU (or reads the frozen build's networks) and was not run while C1's commands and the live
trainer (file-every-block, pid 70508) shared the GPU. Run one at a time through the completion runner
(`run_gpu.sh <name> <app> <args…>`: GPU watcher, disk guard, lock, fault marker), never beside another analysis GPU
command. A GPU fault ends GPU work for the night (plan "Cost and contention").

```zsh
cd /Users/andrew/cursor/drews-chess-machine/experiments/20261214-network-insight/completion
APP="$HOME/Library/Application Support/DrewsChessMachine/FrozenBuilds/DCM-3215-c2df6864.app"
BIN="$APP/Contents/MacOS/DrewsChessMachine"
AS="$HOME/Library/Application Support/DrewsChessMachine"; M="$AS/Models"; I="$AS/Insight"; AB="$AS/Ablation"
SAMPLE="$I/activation-stats/heldout-2026-10-sample-20000.json"
RM="$M/20261201-mxrv-elite-unlik-latest-step"          # R-mxrv: ${RM}782000.safetensors
FEB="$M/20261211-mxrv-file-every-block-step0-latest-step" # file-every-block: ${FEB}500000.safetensors
BRANCHES=block0.branch,block1.branch,block2.branch,block3.branch,block4.branch
X=/Users/andrew/cursor/drews-chess-machine/experiments/20261214-network-insight/completion/c2
mkdir -p "$X"
```

Order: tests first (short, catch a broken build before hours of data), then by value.

## 1. GPU test classes (one class per invocation, from `$DD` of build 3215)

Build 3215's test bundle is in `DD=/private/tmp/claude-501/s/382961172324/scratchpad/dd-completion` (rebuild with the
plan's recipe if it was trashed). Run each with
`xcodebuild test-without-building -project DrewsChessMachine/DrewsChessMachine.xcodeproj -scheme DrewsChessMachine -destination 'platform=macOS,arch=arm64' -derivedDataPath "$DD" -only-testing:DrewsChessMachineTests/<Class>`:

| Class | Why it needs the GPU |
|---|---|
| `AblationBranchCopyReadbackTests` | new: the materialized branch copy against direct readback and production |
| `EvalCorpusReliabilityFixtureTests` | new: `--eval-reliability` end to end on an app-written corpus and model (phase 9 review T) |
| `ConceptProbeCommandTests` | new: `--concept-probes` end to end, incl. the replay-check refusal |
| `NegativeAdvantageAuditCommandTests/testTheAuditReportsEveryBatchOfTheSnapshot` | new: `--negadv-audit` end to end (the 3 refusal methods ran on CPU, passed) |
| `AblationUnitSelectionTests/testTheUnitsOfARealNetwork` | existing, builds a network (the other 7 methods ran, passed) |
| `ActivationStatisticsTests` | existing; F3 writer/readers changed (schema 2, children by digest) |
| `AblationSitesTests`, `AblationSpatialUnitTests`, `AblationInterventionTests`, `AblationAffineTests` | existing `Ablation*` classes that run networks; `ChessNetwork` / `AblationSites` changed (branch copy) |
| `AblationCardTests`, `AblationAnalysisProductTests`, `AblationLivePassTests` | existing; card/product readers changed (saliency lookups) |
| `CheckpointAverageTests`, `NegativeAdvantageAuditTests`, `LogitLensTests`, `HeadAgreementTests` | existing; their CLIs were refactored |

## 2. C3 measurements

```zsh
# 2a. Readback agreements of phase 5's 782,000 statistics re-checked at their own chunk (512), with both branch readings
#     (direct and the duplicate-conv2 copy). Expected: 21 non-branch sites 0 puzzles; branch direct ~309-591; copy 0
#     (if not 0, MPSGraph merged the copy). ~5-10 min. The copy network is a new graph: it runs at 512, the plan's only
#     readback rung within 512 MB (phase 5).
./run_gpu.sh agreements-782000 "$APP" --activation-check-agreements "$I/activation-stats/DCM-3045-fef5d724-782000" \
  --activation-check-branch-copy --activation-check-out "$X/agreement-check-DCM-3045-782000.json"

# 2b. Zero-ablation file/rank asymmetry at block0.state: CPU over map 6's records (no GPU submission, but it builds the
#     site catalog's network and reads ~9.5 GB), a few minutes. Not in run_gpu.sh (no session-log GPU work); run directly.
"$BIN" --ablation-spatial-diagnostic "$AB/map6-782k-spatial-large" --json-out "$X/spatial-diagnostic-map6.json" \
  > "$X/spatial-diagnostic-map6.txt" 2> "$X/spatial-diagnostic-map6.log"

# 2c. Sharpness with the new convergence rule, top algebraic eigenvalue, tables in and out (file-every-block), and
#     R-mxrv at the same steps; ~400 s per checkpoint each.
SH=(--sharpness-corpus 20260704-215145-op24Gp --sharpness-batch-size 256 --sharpness-batches 16 --sharpness-top-algebraic)
./run_gpu.sh sharpness-feb-notables "$APP" --sharpness --sharpness-model "${FEB}100000.safetensors" \
  --sharpness-model "${FEB}300000.safetensors" --sharpness-model "${FEB}500000.safetensors" "${SH[@]}" \
  --sharpness-exclude-engram-tables --sharpness-out "$X/sharpness-feb-notables.jsonl"
./run_gpu.sh sharpness-feb-all "$APP" --sharpness --sharpness-model "${FEB}100000.safetensors" \
  --sharpness-model "${FEB}300000.safetensors" --sharpness-model "${FEB}500000.safetensors" "${SH[@]}" \
  --sharpness-out "$X/sharpness-feb-all.jsonl"
./run_gpu.sh sharpness-rmxrv "$APP" --sharpness --sharpness-model "${RM}100000.safetensors" \
  --sharpness-model "${RM}300000.safetensors" --sharpness-model "${RM}500000.safetensors" "${SH[@]}" \
  --sharpness-out "$X/sharpness-rmxrv.jsonl"
# 2d. epsilon sweep (the decisive linearity test) on 500,000 of each model.
for eps in 1e-4 1e-5; do
  ./run_gpu.sh sharpness-feb-eps$eps "$APP" --sharpness --sharpness-model "${FEB}500000.safetensors" "${SH[@]}" \
    --sharpness-exclude-engram-tables --sharpness-epsilon $eps --sharpness-out "$X/sharpness-feb-eps$eps.jsonl"
  ./run_gpu.sh sharpness-rmxrv-eps$eps "$APP" --sharpness --sharpness-model "${RM}500000.safetensors" "${SH[@]}" \
    --sharpness-epsilon $eps --sharpness-out "$X/sharpness-rmxrv-eps$eps.jsonl"
done
```

## 3. Tuned lenses before 772,000 (F3 statistics per checkpoint, then the lens)

Each statistics run ~15 min (859 s at 782,000), each lens ~4 min.

```zsh
for s in 100000 250000 400000 550000 700000; do
  ./run_gpu.sh stats-$s "$APP" --activation-stats "${RM}$s.safetensors" --activation-sample-file "$SAMPLE" \
    --activation-out "$I/activation-stats/DCM-3215-c2df6864-$s" --activation-allow-readback-difference $BRANCHES
  ./run_gpu.sh lens-$s "$APP" --logit-lens "${RM}$s.safetensors" --lens-out "$I/logit-lens/DCM-3215-c2df6864-$s-tuned" \
    --activation-stats-folder "$I/activation-stats/DCM-3215-c2df6864-$s"
done
```

## 4. A6 / A7 at other checkpoints, A6 on solved puzzles

```zsh
./run_gpu.sh saliency-solved-782000 "$APP" --saliency "${RM}782000.safetensors" --saliency-select solved \
  --saliency-out "$I/saliency-solved-782000-DCM-3215-c2df6864" --ablation-chunk-positions 8192
./run_gpu.sh saliency-solved-feb-500000 "$APP" --saliency "${FEB}500000.safetensors" --saliency-select solved \
  --saliency-out "$I/saliency-solved-feb-500000-DCM-3215-c2df6864" --ablation-chunk-positions 8192
for s in 100000 400000 1000000; do
  ./run_gpu.sh saliency-$s "$APP" --saliency "${RM}$s.safetensors" \
    --saliency-out "$I/saliency-$s-DCM-3215-c2df6864" --ablation-chunk-positions 8192
  ./run_gpu.sh heads-$s "$APP" --head-agreement "${RM}$s.safetensors" --head-agreement-out "$I/heads-$s-DCM-3215-c2df6864"
done
```

## 5. Statistics products (raw dump, R7 on the puzzle set)

```zsh
./run_gpu.sh rawdump-782000 "$APP" --activation-stats "${RM}782000.safetensors" --activation-sample-file "$SAMPLE" \
  --activation-raw-dump 2000 --activation-out "$I/raw-dump-782000-DCM-3215-c2df6864"
./run_gpu.sh rawdump-feb-500000 "$APP" --activation-stats "${FEB}500000.safetensors" --activation-sample-file "$SAMPLE" \
  --activation-raw-dump 2000 --activation-out "$I/raw-dump-feb-500000-DCM-3215-c2df6864"
# R7 over map 4's own puzzle set (replays 104 passes first; ~40-60 min, ~3.3 GB).
sites_of() { python3 -c "import json,sys;print(','.join(s['id'] for s in json.load(open(sys.argv[1]+'/manifest.json'))['sites']))" "$1"; }
./run_gpu.sh map4-puzzle-stats "$APP" --ablation-analysis "$AB/map4-782k-large" --ablation-product puzzle-stats \
  --ablation-set large --ablation-sites "$(sites_of "$AB/map4-782k-large")" --ablation-allow-readback-difference $BRANCHES
# Same for C1's map once it is complete:  --ablation-analysis "$AB/map8-feb-500k-large" … (its own branch allowance).
```

## 6. B2 with averaged running statistics (seconds each, then probed)

```zsh
L=/Users/andrew/cursor/drews-chess-machine/experiments/20261201-mxrv-5x3x3-elite/insight/checkpoints.json
O="$I/averages"
for spec in "k1 881000" "k3 880000,881000,882000" "k5 879000,880000,881000,882000,883000" \
            "k10 872000,873000,874000,875000,876000,877000,878000,879000,880000,881000"; do
  k=${spec%% *}; steps=${spec#* }
  ./run_gpu.sh avg-bnavg-$k "$APP" --average-checkpoints --checkpoint-list "$L" --average-steps "$steps" \
    --average-checkpoints-bn average --average-out "$O/rmxrv-avg-trough-$k-bnavg-DCM-3215.safetensors"
  for set in "--probe-set wide" "--probe-set-file $AS/OpsScripts/lichess_probes_large.json"; do
    ./run_gpu.sh probe-avg-bnavg-$k-${set##* } "$APP" --probe-model "$O/rmxrv-avg-trough-$k-bnavg-DCM-3215.safetensors" \
      ${=set} --probe-out "$X/probe-avg-bnavg-$k-$(basename ${set##* } .json).jsonl"
  done
done
# Check: the k1 average must give the source's predictions (same weights, its own running statistics).
```

The step lists are phase 3's (`../phase3/run_averages.sh`: `rmxrv-avg-trough-k3/k5`, `rmxrv-avg-cycle-k10`,
`rmxrv-recalibrated-k1`), so the two running-statistics rules compare one for one.

## 7. A10 cost-matched null (map 4) — the longest, last

```zsh
# CPU, seconds (holds map 4's .lock):
"$BIN" --ablation-choose-pairs "$AB/map4-782k-large" --ablation-pairs-out "$I/pairs-map4-costmatched.json" \
  --ablation-cost-tolerance 0.25 --ablation-cost-matched-nulls 3 > "$X/choose-pairs-costmatched.log" 2>&1
# GPU, ~2,000-2,200 arms, ~5.5-6 h, ~3.5 GB:
./run_gpu.sh pairs-map4-costmatched "$APP" --ablation-pairs "$I/pairs-map4-costmatched.json" \
  --ablation-out "$I/pairs-map4-costmatched" --ablation-reference-corpus 20260704-215145-op24Gp --ablation-chunk-positions 8192
```
`experiments/20261214-network-insight/phase4/summarize.py` treats every kind other than `null` as chosen; it must skip
`cost_matched_null` before it reads this run.

## 8. Channel × rank / file units (optional, ~1.5-1.7 h)

```zsh
./run_gpu.sh map11-channelcuts "$APP" --ablation-map "${RM}782000.safetensors" \
  --ablation-out "$AB/map11-782k-channelcuts-block0state-large" --ablation-units block0.state.channelcuts16 \
  --ablation-cut-cost-map "$AB/map4-782k-large" --ablation-cut-cost-method zero --ablation-method both --ablation-set large \
  --ablation-reference-corpus 20260704-215145-op24Gp --ablation-reference-positions 16384 --ablation-chunk-positions 8192
```
Ranked by zero cost, which bears on the zero asymmetry; `mean` ranks by mean cost.

## Not GPU, done

- The 8 phase-7 similarity reports were copied (not moved) into `$I/representation-similarity/`, where the unit cards
  look for A8 reports.
