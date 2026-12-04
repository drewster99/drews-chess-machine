# Training health alarms

Every training path checks itself while it trains and says so in the log: GUI Play-and-Train (including GUI `--train`), `--replay-corpus` and `--train-vs-uci`. One evaluator does the checking for all of them, and `--replay-health-log` runs the same evaluator over saved logs. By default every rule only logs. Any rule can be set to stop the run.

Design, evidence and decisions: `documentation/plans-active/TRAINING_HEALTH_ALARMS_PLAN.md`; rule 14: `documentation/plans-active/BN_RUNNING_VARIANCE_CHANGE_ALARM_PLAN.md`.

## What is checked, and when

| Check | Every path |
|---|---|
| Record the step (loss, illegal-move mass, pre-clip gradient norm, step time; the policy logit mean on diagnostic steps) | every SGD step |
| Live evaluation: a live `[LAYER-HEALTH]` read (BN state, ReZero α) plus rules 1, 2, 4–14 | every 50 trainer steps, on overall trainer-step multiples, independent of the step lines. On the CLI, one read serves both when a step line falls on the same step |
| Checkpoint evaluation: the save's full-tensor `[LAYER-HEALTH]` pass plus rules 1, 2, 3, 8 | every save (CLI rolling and final saves, train-vs-UCI session folders and enumerated checkpoints, every GUI session save) |
| Rule 3's value-FC1 velocity | at most 1,000 trainer steps apart. A save's pass covers it where there is one (corpus replay's 1,000-step saves; train-vs-UCI with `--enumerate-checkpoints`); otherwise one dedicated read of `value.fc1.weight`'s velocity on the trainer queue, logged as `[LAYER-HEALTH] value-fc1 …` |
| Engram evaluation (Engram models only): the step line's `[ENGRAM] step` observation plus rules 15–19 | every step line (the shared step-line cadence; `Training/TrainingStepLineSchedule.swift`) |
| `[HEALTH] check` line and `active` reminders | at each multiple of `training_health_check_interval_steps` (default 1,000) |

The monitor only observes. It makes no random draws and changes no trainer, optimizer or replay-buffer state. Its GPU reads beyond the paths' own are the value-FC1 velocity read (one variable, no operation, between SGD steps) and, on an Engram model's step lines, the Engram table read (each table's per-row norms and the projections' norms; reductions no training step targets, between SGD steps). Its whole cost is reported on every `[HEALTH] check` line (`cost_ms=` against `train_ms=`).

## The rules

"Window" means the steps since the previous live evaluation. "Reference" means the records of the 1,000 trainer steps before the window; a reference counts only with at least 5 records spanning at least 200 steps.

| # | Rule | Raise | Clear |
|---|---|---|---|
| 1 | `non_finite` | critical: any NaN or Inf in BN state, ReZero α, a checkpointed tensor, or a recorded step value | never (non-finite weights do not heal) |
| 2 | `dead_channels` | parked BN channels (dead for relu / leaky_relu; the pass-through equivalent for silu / gelu). Warning: any. Critical: ≥ 5% of all such channels, or ≥ 20% of one site's. Every line names every affected site | none parked on 2 evaluations ≥ 1 step apart |
| 3 | `value_fc1_zero_velocity` | value FC1 units whose velocity is exactly zero. Warning ≥ 5%, critical ≥ 50%. Judged only after this process trained ≥ 200 steps; applies only to a ReLU value hidden layer | < 2.5% |
| 4 | `illegal_mass` | critical: a regression (the run's minimum window median was < 0.5 and the median is now ≥ 0.8; or the median is ≥ 0.3 and ≥ 10× that minimum), or not learned (median ≥ 0.5 past `lr_warmup_steps + training_health_learning_grace_steps`) | < 0.15 on 2 evaluations ≥ 50 steps apart |
| 5 | `gradient_collapse` | critical: window median gradient norm < 0.1 (2 evaluations, ≥ 50 steps) | ≥ 0.2 on 2 evaluations |
| 6 | `loss_spike` | warning: window median ≥ 1.5× or window max ≥ 3× the reference median | median < 1.2× |
| 7 | `policy_offset_drift` | warning: window median \|policy logit mean\| ≥ 3 (2 evaluations, ≥ 50 steps) | < 2 on 2 evaluations |
| 8 | `bn_running_variance_runaway` | warning: largest BN running-variance max/median ≥ 1,000 | < 300 on 2 evaluations ≥ 1 step apart |
| 9 | `gradient_spike` | warning: window max gradient norm ≥ 5× the reference median | < 2.5× |
| 10 | `divergence` | window medians of policy entropy and gradient norm. Critical: entropy < 0.5 or gNorm > 500. Warning: entropy < 1.0 and gNorm > 50 (2 evaluations, ≥ 50 steps) | neither, on 2 evaluations |
| 11 | `value_saturation` | window median of the value head's mean \|p_win − p_loss\|: warning ≥ 0.97, critical ≥ 0.995 (2 evaluations) | below 0.97 on 2 evaluations |
| 12 | `value_draw_saturation` | window median of the value head's mean p_draw: warning ≥ 0.92, critical ≥ 0.97 (a fresh head starts at 0.75) | below 0.92 on 2 evaluations |
| 13 | `legal_mass_stall` | critical: window median illegal mass above `legal_mass_collapse_threshold` (0.99) on `legal_mass_collapse_no_improvement_probes` (8) consecutive evaluations with no improvement, past warmup + learning grace | at or below the threshold on 2 evaluations |
| 14 | `bn_running_variance_jump` | a BN channel's ratio (running variance ÷ its site's median) against the live reads of the previous 1,000 trainer steps. Jump: a channel at ≥ 10× that is also ≥ 10× its own lowest ratio in that lookback — warning, **critical when the channel is at ≥ 100×**. Outlier count: the channels at ≥ 10× over every site reached ≥ max(2 × their lowest count in the lookback, that count + 5) — warning. Immediate; judged from `lr_warmup_steps + training_health_learning_grace_steps` on, once the process has trained 100 steps; live reads only | neither arm on 2 evaluations ≥ 1 step apart — about one lookback after the last jump, once the pre-jump reads have left the lookback |

### Rules 15–19: Engram branches (provisional)

These apply only to a model with Engram memory branches (`documentation/plans-active/ENGRAM_MEMORY_PLAN.md`, "Warning signs"). Their one input is the step line's Engram observation — the trainer's accumulation since the previous step line (rows each table's lookups touched, gate statistics on diagnostics steps, the tables' share of each step's squared gradient norm) and the step line's read of the tables (per-head row-norm p50 / p99 / max and non-finite rows; the value and key projections' norms). A model without Engram never produces one, so these rules never have data, are never counted under `nodata=`, and never fire there. **Every threshold is provisional**: set from the design's reasoning, not measured; the Engram smoke run (plan phase 8) measures normal values before any is trusted or given a stop action. Engram evaluations are counted under `checkpoint=` on the check line (every evaluation that is not a live window).

| # | Rule | Raise | Clear |
|---|---|---|---|
| 15 | `engram_memory_ignored` | warning: past `lr_warmup_steps + training_health_learning_grace_steps`, a branch's window gate mean < 0.02, or its value projection's Frobenius norm < 1e-4 (the memory never engaged; 2 evaluations ≥ 50 steps) | every branch at gate ≥ 0.04 and value norm ≥ 2e-4 on 2 evaluations |
| 16 | `engram_memory_dominant` | warning: a branch's window mean of ‖α·v‖ / ‖h‖ > 1.0 (the memory louder than the trunk) on 3 evaluations spanning ≥ 100 steps | < 0.7 on 2 evaluations |
| 17 | `engram_table_runaway` | warning: a table's largest row norm ≥ 50× its starting scale (std·√width of a `normal` table init; a `zero` init has none, so only the next arm judges it). Critical: any non-finite row norm (a table value that is NaN or Inf, or whose squares overflow), naming the head with the most non-finite rows. Immediate | every value finite and every ratio < 25× |
| 18 | `engram_gradient_dominance` | warning: the tables' share of the squared global gradient norm (Σ over table tensors of ‖g‖² ÷ Σ over every trainable, all branches together, at the line's sampled `[DYNAMICS]` step — before 2026-12-04 the window mean; a line with no sample has no data) > 0.5 on 3 evaluations spanning ≥ 100 steps — the global clip then throttles the trunk | < 0.35 on 2 evaluations |
| 19 | `engram_index_anomaly` | per head, over the window's lookups. Critical: any index outside the table, or distinct rows touched < ½ × min(64, rows) — every position gives a head 64 distinct keys (the square is part of every `patch3x3_square` key), so a working hash cannot land a window on fewer rows. Warning: distinct rows < 1% of min(rows, 64 × the window's distinct positions) — indices confined to a small part of the table (a mask, a shift, a constant word). The bound is the distinct keys the window could offer (a position gives at most 64; positions are told apart by piece placement, counted up to ⌈largest head's rows / 64⌉), not its raw lookups, so repeated positions are no defect. A critical raise names the head that met it (the most out-of-table lookups, else the lowest below the key floor). Immediate | neither, on the next evaluation |

Rules 10–13 are the conditions of the GUI's training-alarm banner detectors and its legal-mass probe (owner decision OD-9). One set of functions, `TrainingHealthDetectorConditions`, decides their levels for both: the banner applies them to its heartbeat's rolling means with its own streaks (unchanged), the evaluator to the step window's medians, so the command-line paths judge them too. In the app both report: the banner as before, the alarm list as a rule. Their inputs are diagnostic-step fields; `[VS-UCI]` rows carry no `vAbs` / `pD`, so offline rules 11–12 have no data for train-vs-UCI logs.

Rule 9's reference median is the same function the relative gradient cap uses (`TrainingHealthReference.make(_:windowStart:policy:)`; the rules call it with `TrailingReferencePolicy.spikeRules`, the cap with its own window N and warm-up W; `documentation/plans-active/RELATIVE_GRADIENT_CAP_PLAN.md`). The data is not shared: the monitor keeps its own observer history, the trainer keeps the cap's per-step history as training state, and both are fed pre-clip norms, so a clip never hides a spike from rules 5 and 9. Every clip is logged as `[GRAD-CLIP]`, and each step line carries `gNormMax=` / `clips=` / `gCap=` for the steps since the previous line.

Rule 14 is the change counterpart of rule 8's level. B-silu's channel 76 at `blocks.2.bn1` went from 0.02× its site median to 154× within 800 trainer steps (critical at 19,800 in the app, 800 steps before the 20,599–20,609 blowup), while rule 8 raised only at 20,600. Slow growth (clip1's channel 31 to 154×, AgG3's channel 88 to 48×) never rises 10× within 1,000 steps, so it never fires. The jump arm also warns on healthy runs (clip1, B-leaky, B-leakyall: decayed channels reactivating at LR peaks, to 35–47×); only B-silu and the clip2 / clip5 survivors reached the 100× critical level. The lookback is emptied by every trainer-clock rewind and at every process start. Reads made before the process (a CLI run, resume or segment, a GUI Play-and-Train start) has trained 100 steps only build the baseline (`TrainingHealthThresholds.batchNormRunningVarianceJumpSettleSteps`; held as `settling=<trained>/100`), and after a rewind the first read is a baseline only. A read names its channels as `site[channel]`; one residual-stream channel seen at several sites counts once per site.

Thresholds are declared constants (`TrainingHealthThresholds`), not parameters. Each was measured against the incident runs (arms B and C of the 2026-10-05 LR-schedule A/B, B-silu) and the healthy baselines (arm A, R7, R8, a long GUI run); rule 14's against B-silu, its cap-1/2/5 resumes, B-leaky, B-leakyall, B, A and AgG3 (the rule's plan, Part E).

A rule whose input has no data in a window holds its state: it neither raises nor clears, and the check line counts it under `nodata=`. LR-cycle peaks are not suppressed, because every incident began at a rising LR. A GUI promotion rewinds the trainer clock; the monitor then discards its windows and references but keeps active alarms, which clear only by recovery.

## Actions and what a stop does

One parameter per rule, `training_health_action_<rule>`: `0` log (the default), `1` stop while active at critical, `2` stop while active at any severity. Rules 6–9 have no critical level, so `1` never stops them.

For unattended runs, the plan recommends `1` for `non_finite`, `illegal_mass`, `gradient_collapse`, `dead_channels` and `bn_running_variance_jump` (documented, not applied). With `1`, rule 14 would also have stopped the clip2 and clip5 resumes, which survived (BN_RUNNING_VARIANCE_CHANGE_ALARM_PLAN Q-1).

| Path | Stop |
|---|---|
| `--replay-corpus` | stops before the next step; final save with reason `health-stop`; `results.json` `termination_reason: "training_health_alarm"`; **exit status 35** |
| `--train-vs-uci` | the same, with a `vsuci-health-stop` session folder; exit 35 |
| GUI, interactive | training is **suspended**, not torn down. The trainer worker parks but still acknowledges pause requests, so saves complete. Self-play and the periodic autosave continue. Arenas and Train ▸ Promote Trainee Now are refused. Stop, then Start clears it; to keep training a damaged trainer, set the rule to Log first |
| GUI `--train` | ends through `AutoTrainTermination` with `training_health_alarm`, no session save, exit 0 (as the legal-mass collapse does) |

A stop requested by a CLI run's final save changes neither the termination reason nor the exit status, because the run was already ending. In the GUI the stop decision uses the actions in force when each evaluation arrives, so a change on the Health tab applies at the next evaluation.

### GPU faults are not health alarms

A GPU fault (a failed GPU submission, or macOS reporting a GPU hang / discarded command buffer in the process) is handled outside these rules and always stops training, whatever the actions above: the weights may be wrong in ways no rule can see. There is **no save after it** (a health stop saves first, because its weights are finite). Corpus replay and train-vs-UCI write `results.json` with `termination_reason: "gpu_fault"` and `gpu_faults`, and **exit 36**; the GUI suspends training as a divergence (autosave skipped); GUI `--train` ends through `AutoTrainTermination` with `gpu_fault`. A crash dump is written in every case. Details: CLAUDE.md "GPU faults", `documentation/plans-active/GPU_FAULT_FORENSICS_PLAN.md`.

## Parameters (Health category, all live-tunable)

| id | default | range |
|---|---:|---|
| `training_health_alarms_enabled` | `true` | — |
| `training_health_check_interval_steps` | 1000 | 50…100000 |
| `training_health_learning_grace_steps` | 1000 | 0…100000 |
| `training_health_action_<rule>` × 19 | 0 | 0…2 |

- **Command-line paths:** read once from the run-start snapshot.
- **GUI:** the config is resolved at every live evaluation, and the stop decision reads the actions when the result arrives.
- **Sessions:** the settings are saved in `session.json`, with actions by name; a resume restores them.
- **Older sessions:** a session without them keeps the current settings.

## Log formats

```
[HEALTH] config enabled=true interval=1000 grace=1000 warmup=1000 momentum=0.85 path=replay actions=non_finite:log,… value_fc1_zero_velocity=applies
[HEALTH] check trainerStep=2000 generation=0 evaluations=21 live=20 checkpoint=1 stale=0 truncated=0 cost_ms=3.1 train_ms=651400.0 liveReadFailed=0 lossMaxRatio=1.14 lossMedianRatio=1.02 gradMaxRatio=1.10 rvRiseMax=1.30 rvOutliers=3/3 nodata=none active=dead_channels:critical dead_channels_sites=value.bn(6/16)
[ALARM] health raise rule=dead_channels severity=critical trainerStep=300 value=dead=5/1040 sites=value.bn(5/16) threshold=site>=0.2 action=log lr=0.3 mom=0.85
[ALARM] health raise rule=bn_running_variance_jump severity=critical trainerStep=19800 value=jumped=1 outliers=6/5 channels=blocks.2.bn1[76]:0.02->154.0 threshold=jump>=10xmin&ratio>=100 action=log lr=0.384 mom=0.85
[ALARM] health raise rule=engram_index_anomaly severity=critical trainerStep=1000 value=distinct=12 lookups=13107200 rows=1048576 oob=0 table=engram0.table1 threshold=oob>0|distinct<0.5xmin(keysPerPosition,rows) action=log lr=0.002 mom=0.9
[ALARM] health clear rule=loss_spike severity=warning since=300 trainerStep=500 value=median/ref=1.14 max/ref=1.14 ref=7.5471
[ALARM] health stop rule=illegal_mass severity=critical trainerStep=350 action=stop_on_critical
[LAYER-HEALTH] value-fc1 trainerStep=3000 trained=2500 valueFC1ZeroVel=2/128 lowVel=9 readMs=1.23 summaryMs=0.50
[REPLAY] training health alarm illegal_mass requested a stop — stopping at step 350
[HEALTH] training suspended: rule=dead_channels severity=critical trainerStep=514 …   (GUI)
```

- **Grep:** `grep '\[ALARM\] health'` selects exactly the event lines.
- **Event kinds:** `raise`, `escalate` (warning → critical), `worsen` (the count rose while active; at most one per check interval), `active` (a reminder each check interval), `clear`, `stop`.
- **stderr:** on the command-line paths, raise, escalate and stop lines also go to stderr.
- **results.json:** `alarms` holds every event in log order and `alarm_config` the resolved settings. GUI `--train` records both too. Each `layer_health` record carries `running_variance_outlier_count`, in total and per BN site.
- **Rule 8's fields:** `value=rvMaxOverMedian=<ratio>`; the detail `site=<site> channel=<c> var=<largest running variance> median=<site median>` (4 significant digits), so a line shows whether the largest channel grew or the median shrank. Offline the detail is `site=<site>` alone: a `[LAYER-HEALTH]` line carries only the ratio.
- **Rule 14's fields:** `value=jumped=<n> outliers=<count>/<lookback minimum>` (`--` for an unknown part); the detail `channels=` names up to 8 jumped channels, ratio descending, as `site[c]:<baseline>-><ratio>` (`<=` before a baseline that is only an upper bound, offline), then `more=<n>`; `threshold=` joins the arms that hold with `|` (`jump>=10xmin&ratio>=100`, `jump>=10xmin&ratio>=10`, `outliers>=2xmin&+5`). On the check line, `rvRiseMax=` is the largest rise (ratio ÷ lookback minimum) of any channel at ≥ 10× over the interval (`inf` for a zero minimum, `--` for none) and `rvOutliers=` the latest live read's count over its lookback minimum. `[LAYER-HEALTH]` lines carry `rvOver10xMedian=<n>` after `rvMaxOverMedian=`, and the checkpoint table an `rv≥10x` column.

## In the app

- **Alarm list:** active health alarms show in a list under the training-alarm banner. Each row shows the severity symbol, the rule, the measured value, the step it was raised at, and whether its current action stops the run.
- **Suspension header:** when a health stop has suspended training, a header row names the rule.
- **Sound:** a critical health alarm beeps even when the banner shows nothing; warnings never beep. The list has its own Silence button.
- **Health tab:** the training settings popover's Health tab holds the 22 settings (19 rule rows). Each edit is logged as a `[PARAM]` line.

## Offline replay

```
DrewsChessMachine --replay-health-log <log> [<log> …] [--learning-grace-steps N] [--lr-warmup-steps N] [--segment-step-as-trainer-step]
```

This runs the real monitor and evaluator over saved session logs. It reads only: no GUI, no GPU, no writes. The settings are the declared defaults, never your saved ones, and every action is `log`. Pass the run's own warmup and grace to judge its not-learned gate.

**Output:**
- a header (lines starting with `# `) listing what the logs cannot show;
- every line the monitor would have written;
- a per-rule summary (raises, first raise, highest severity, clears, active at the end).

**Exit status:** 0, or 2 on an unreadable or malformed log.

**How offline differs from the app (sparse semantics):**
- Each `[REPLAY]` / `[VS-UCI]` row is one evaluation whose window is that row.
- Spike references are the rows in the previous 1,000 trainer steps.
- Rule 3's gate uses the row's `step=` (segment steps) and the value-fc1 lines' `trained=`.
- `[VS-UCI]` rows carry no `pIllM`, so rule 4 has no data for train-vs-UCI logs.
- GUI logs (no step rows) get the layer-health rules only.
- Rules 15–19 read the `[ENGRAM] step` lines, judged by the latest run start's `[ENGRAM] config (run start …)` lines (feature set, heads, table init; network-build config lines are ignored). One trainer step's lines for every branch those config lines name are one evaluation, made when the last of them is read — lines other loggers wrote between them change nothing, and the order relative to the live layer-health line is the app's. A step whose group misses a branch's line (a truncated log) is not evaluated; the header names it. Numbers come back exactly: counts are printed as integers and measured values at round-trip precision; the `used:` fractions are display only and must be finite, within 0…1 and agree with the counts beside them. A step line for a branch with no run-start config line before it, or a malformed field, is refused with the file and line. Logs without `[ENGRAM]` lines (models without Engram, builds before phase 6) give these rules no data. The header counts the step lines per log.
- Rule 14's 100-step settle window counts a row's `step=`; a log without step rows counts from its first live line, taken as 50 steps after the start.
- Rule 14 sees only each live line's largest channel (`rvMaxOverMedian=…@site[channel]`), each past line bounding every other channel by its largest ratio, so its jump arm is a lower bound on the app's: it never raises where the app would not, and may raise later or not at all (B-silu: 19,900 offline, 19,800 in the app; clip1, clip2, clip5, B-leaky, B-leakyall: nothing offline). Its outlier-count arm reads `rvOver10xMedian=` and has no data on lines written before that field. The header says so.
- Logs passed together are one continuing evaluator; each later `[RUN]` within a log starts a fresh one.
- Rows without `trainerStep=` (older builds) need `--segment-step-as-trainer-step`.

**Validation (2026-10-06):** run over the full evidence logs, it reproduces every incident in the plan's Evidence table. Arms A, R7 and R8 raise nothing. The detail is in the plan's "Implementation notes (P2)".
