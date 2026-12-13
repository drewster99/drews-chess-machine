# Published artifacts

Verbatim copies of every DCM page published as a claude.ai artifact (snapshot 2026-11-16), so the repo holds each one
even where the page was written outside the repo. Each row: the artifact, its file here, and where its source or
generator lives when there is one. Republishing an artifact means updating its copy here in the same commit.

| artifact | link | file | source / generator |
|---|---|---|---|
| File-every-block 80k Ablation Map (every unit incl. 5 Engram branches, heads and gates; wide set, zero and mean) | https://claude.ai/artifact/HSPR4Kj7SBzzZMSqyAwKcD | `ablation-map3-feb-80k-wide/index.html` + `data.json` | `scripts/dcm_ablation_report.py ~/Library/Application\ Support/DrewsChessMachine/Ablation/map3-feb-80k-wide --out <folder>` |
| R-mxrv 782k Ablation Map 2 (input planes, stem, block mid and residual-stream channels, tower, policy, value conv; wide set, zero and mean) | https://claude.ai/artifact/St12jpWiC76dVKhbkugwg4 | `ablation-map2-782k-wide/index.html` + `data.json` | `scripts/dcm_ablation_report.py ~/Library/Application\ Support/DrewsChessMachine/Ablation/map2-782k-wide --out <folder>` |
| R-mxrv 782k Ablation Map (ablation map 1: branch / pre-activation / value fc1 units, wide set, zero and mean, per-category heat strips) | https://claude.ai/artifact/EEbqBhPnYuHpZGLHp687fo | `ablation-map1-782k-wide/index.html` + `data.json` | `scripts/dcm_ablation_report.py ~/Library/Application\ Support/DrewsChessMachine/Ablation/map1-782k-wide --out <folder>` |
| Leela Network 42850 (lc0 architecture analysis, comparison with DCM, ideas to borrow) | https://claude.ai/artifact/7jz9LioXaz6xvqmJGCRgD1 | `lc0-network-42850.html` | written by hand; this copy is the source |
| Engram Feature Frequencies (ten feature sets, 16M positions of R-mxrv's batches) | https://claude.ai/artifact/RXuNQKqffza3YY7B2JVj92 | `engram-feature-frequencies.html` | `scripts/engram_frequency_report.py experiments/20261201-engram-frequency/run-16m-heldout` |
| Engram Table Capacity (3×3 + square width and hashed rows, 64M positions) | https://claude.ai/artifact/N2jfaS2Le4m6CTiMG1BZjB | `engram-table-capacity.html` | `scripts/engram_frequency_report.py experiments/20261201-engram-frequency/run-64m-capacity` |
| Engram Table Sizing (write-up of the width and hashed-row tests) | https://claude.ai/artifact/AKBn3qvWX6ZVyUQfwoZQpQ | `engram-table-sizing.html` | hand-written from `run-16m-capacity/` and `run-64m-capacity/` |
| Training FP32 and BF16 Engram Tables (phase 0 info sheet: gather-gradient accuracy, repeatability, cost) | https://claude.ai/artifact/Sua6KAXVWipFKzEb2rq3JQ | `engram-fp32-bf16-tables.html` | hand-written from `EngramGatherGradientFeasibilityTests` runs (2026-12-03) |
| DCM Training Step Tables | https://claude.ai/artifact/JBDkj3xWshHd6RARZ1HwLe | `dcm-training-step-tables.html` | `experiments/20261008-zlra-selfplay-lr/tables/` (`tables_html.py` → `training_tables.html`) |
| ReLU Inputs and Logits | https://claude.ai/artifact/PcjJrobNKwsmVoEBxwrscb | `relu-inputs-and-logits.html` | `experiments/20261004-head-logits-relu-inputs/report.html` (artifact is the later version) |
| SE Style A/B/C | https://claude.ai/artifact/XNcSMDgAPX9wyTeXq4nX1w | `se-style-abc.html` | `experiments/20260929-se-style-ab/` (`report-30k.html`, `report-final.html`) |
| DCM Master Dashboard | https://claude.ai/artifact/LfMS23HF3QEVo1r2N4GYaU | `dcm-master-dashboard.html` | `documentation/dashboards/refresh_dashboard.py` (updates the run CSVs, renders `master.py`, writes this copy; plan `documentation/plans-active/MASTER_DASHBOARD_ALL_RUNS_PLAN.md`) |
| v5 strength telemetry | https://claude.ai/artifact/3GrFRsEhL2gLXXhb2rsyv2 | `v5-strength-telemetry.html` | `documentation/dashboards/data/v5-source/bundle-provenance/v5-strength.html` |
| Engram POCs vs R-mxrv (large-set pElo by trainer step, every step-0 POC arm) | https://claude.ai/artifact/KJYBfqjXzt7BVeXd5bRPNC | `engram-poc-vs-mxrv.html` | `python3 experiments/20261204-engram-poc/chart.py` (refreshed at each POC tick) |
| Engram Series Report (ten Engram runs vs R-mxrv on identical batches; memory-off and per-feature-set ablations at every checkpoint) | https://claude.ai/artifact/AaMq6FqoZbU9JHQgPE5hMX | `engram-series-report.html` | `experiments/20261209-engram-series-analysis/report.py` (after `probe_all.py`, `telemetry.py`, `analyze.py`) |
| Ray Memory at 90k (R-mxrv vs the four ray runs at trainer step 90,000; paired differences, trajectories, ray ablations, rating bins) | https://claude.ai/artifact/4bPTBnSdHUkFsW4tuLfVrJ | `engram-rays-90k.html` | `experiments/20261209-engram-series-analysis/step90k_page.py` (after `step90k.py`) |
