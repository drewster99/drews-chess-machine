# Lineage: record every start fact that is known for certain

Owner request 2026-12-13: when a run starts from weights whose origin is known for certain (R-mxrv branched from a
model minted in the GUI at step 0), the files should carry that fact, and any other fact of that kind. Status:
**approved by the owner 2026-12-13** (items 1-4, the Swift totals reader included); implemented 2026-12-13 as lineage
schema 8 (build and test suite pending). See "Implemented as" at the end.

## What is recorded today

| fact | where it is recorded | read by | gap |
|---|---|---|---|
| Init seed and scheme of the weights' draw | the drawing run's `rng.initialization`; for a run that branched, `ancestry.runs[].initialization` | `WeightsInitialization` (analyzers, Engram analyzer) since build 2917 | none for analysis; before 2917 every reader looked only at the run's own field |
| Where the init seed came from (`init_seed_source`: configured / command line / drawn / entered, schema 7) | the drawing run's `rng.init_seed_source` | `--describe-model` | **dropped at a branch**: `ancestry.runs[].initialization` keeps seed and scheme only, so R-mxrv's files no longer say how its seed was chosen |
| How the BN running statistics started | nowhere | — | **not recorded**: a GUI build calibrates them on a warmup game drawn from the init seed (`ChessMPSNetwork.calibratedFreshNetwork`); a CLI `--new-model` / fresh trainer / graft starts them at mean 0, variance 1. So no analyzer can give running statistics an init figure (`AnalysisInitReference` type doc) |
| Model name and starting preset | `model_naming`, carried through branches and resumes | title bar, `--describe-model` | none |
| Totals behind the weights (steps, games, time over every run) | each run's totals plus `ancestry.runs[].totals_at_departure` | `scripts/dcm_lineage.py` `weights_totals` | none (Swift has no reader; Python computes it) |

## Why not copy the seed into the branched run's own `rng.initialization`

That field means "this run drew its weights": resume logic reads a null there as "this run started from a file"
(`AncestorRun.initialization(of:)`), and a copy would be a second source of the same fact. The resolver
(`WeightsInitialization`) reads the one source; it is the place "the seed the weights started from" is answered.

## Proposed changes

1. **Keep `init_seed_source` in ancestry.** `AncestorRun.Initialization` gains `init_seed_source` (the drawing run's
   `Recorded<ModelInitSeedSource>`); records written before carry it as unrecorded. Lineage schema 8.
2. **Record how BN running statistics started.** `ModelInitRecord` (and ancestry's copy) gains
   `running_statistics_start`: `calibrated_warmup` (the warmup game's stream and ply count, so the calibration can be
   replayed) or `unit` (mean 0, variance 1). Every fresh build path sets it. The init reference then gives running
   statistics an init figure, flagged inexact for `calibrated_warmup` (a GPU result, not bit-reproducible across
   chips and OS builds) and exact for `unit`.
3. **Record the precision the weights were minted in** (`ModelInitRecord.compute_data_type`, and ancestry's copy).
   A bf16 or fp16 build draws its weights in fp32 and rounds them into its working variables; the fp32 masters
   are seeded from those rounded values, so the rounded values are the model's real starting weights (no
   unrounded copy ever exists). The init reference must rebuild the start in that precision: built in fp32 it
   shows false drift for an untrained bf16 model, worst after Load as Float32 (analyzer coverage plan fix 12,
   owner 2026-12-13). Records before schema 8 carry it unrecorded, and the reference then marks rounded tensors
   inexact instead of exact.
4. **A Swift `weightsTotals`** beside `WeightsInitialization`, so the app (title bar, `--describe-model`) reports the
   totals behind the weights without the Python wrapper. Optional.

## Validation

- A branch of a fresh GUI-built model: its record's ancestry names the seed's source; `--describe-model` shows it.
- A fresh CLI model and a fresh GUI model record `unit` and `calibrated_warmup`; `--analyze-network` on each gives
  running statistics init figures (exact / flagged).
- Records of schema 7 and older still decode, with the new facts unrecorded.

## Implemented as (2026-12-13)

- **Keys.** `rng.init_running_statistics_start` and `rng.init_compute_data_type` beside `init_seed` (both `Recorded`,
  JSON null exactly when `init_seed` is); `ancestry.runs[].initialization` carries `init_seed_source`,
  `init_running_statistics_start` and `init_compute_data_type` beside `init_seed` / `init_scheme` (the drawing run's
  whole `ModelInitRecord`). The `init_` prefix follows the keys already beside them. Schema 7 and older records decode
  with the facts unrecorded and are refused if they carry one; a schema-8 record missing one is refused.
- **`running_statistics_start`**: `{"kind":"unit"}` or `{"kind":"calibrated_warmup","warmup_stream":"init.bn_calibration",
  "warmup_plies":64,"stream_derivation":"v1"}` (`RunningStatisticsStart`). **Correction to the table above:**
  `--new-model` builds `ChessMPSNetwork(.randomWeights)`, which calibrates, so it records `calibrated_warmup` like
  GUI Build Network; `unit` is recorded by fresh corpus-replay and train-vs-UCI runs (their files hold the fresh
  trainer's weights). Paths name the build they run (`ModelInitSeedChoice.calibratedBuildInitRecord` /
  `freshTrainerStart`, which also gives the runners the trainer's weight initialization). A graft writes no `ModelInitRecord` (its fresh tensors are described by its derivation
  record, and a derive leaves the weights' initialization unresolved), so it records neither fact.
- **Init reference** (analyzer coverage plan fix 12): built in the recorded mint precision; with it unrecorded, built
  in fp32 and exact only where no rounding to fp32 / bf16 / fp16 changes a tensor. Running statistics: `unit` exact,
  `calibrated_warmup` replayed (only this build's calibration, only under the model's own seed) and flagged inexact,
  otherwise no figure. Analysis export schema 8.
- **Totals**: `WeightsTotals` (Persistence/WeightsInitialization.swift), the same rule and summing order as
  `scripts/dcm_lineage.py` `weights_totals`; `--describe-model` states it as `weights_totals`. The Python function stays
  (its tests feed it hand-built records); the two must agree. Title-bar nameplate not changed.
- **Engram analyzer** (`EngramInitialValues`): tables are rebuilt in the recorded mint precision (it wins over a
  trainer-state derive's source architecture); with it unrecorded, a `model_compute_dtype` table in an fp32 file is
  reported unrecorded (it may be a narrower mint loaded as fp32), while narrow files and `fp32`-stored tables rebuild as
  before.
- **Hardening (review)**: `WeightsTotals` adds with overflow checks (an overflow or a non-finite time sum is unrecorded
  with the reason); a calibrated start can only be built through a validating init shared by encode and decode; the
  init reference treats `fp32`-stored Engram tables as unrounded under an unrecorded precision.
