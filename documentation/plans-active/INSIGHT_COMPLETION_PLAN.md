# Network insight: completion (full ablation of file-every-block, every leftover)

Owner order 2026-12-19: "do the full ablation everything. finish building all the suggested and recommended."
Follows `NETWORK_INSIGHT_PLAN.md` (phases 1-11 done 2026-12-16) and its notes (`insight-plan-notes.md`, "Left for the
owner" in every phase). Same rules as that plan's "Running unattended" and "Cost and contention", with these changes:

- One trainer runs now: file-every-block (pid 70508, build 2898, log `dcm_log_20261211-210236-2.txt`). R-mxrv
  (build 2701) finished at 1,000,000. Never touch the trainer or the Lichess bot (pid 21988).
- Disk: 38 GB free after thinning local snapshots (owner-approved 2026-12-19). Every long data command runs beside a
  disk guard that pauses it (SIGSTOP; SIGCONT above the resume line) when free space falls below 8 GB, so the
  trainer's checkpoint saves never fail. Nothing is deleted.
- Comparison rule: tables of file-every-block results show R-mxrv's value at the same trainer step beside it.

## Phases

| # | Phase | What |
|---|---|---|
| C1 | Full ablation of file-every-block 500,000 | The whole insight pipeline on `20261211-mxrv-file-every-block-step0-latest-step500000.safetensors`, Engram included: ablation map on the wide set then the large set (every unit, zero and mean), run-folder index, HTML report + artifact, spatial map (R6), F3 statistics + R7, similarity (R2), pairs (A10), concept probes + untrained twin (A3), raw and tuned lens (A4), CKA (A8), propagation (R8), patching (A9), saliency (A6), head agreement and calibration (A7), value reliability. R-mxrv at 500,000 on the same large-set map for the side-by-side, when disk allows |
| C2 | Leftover code | Every "Left for the owner" item that is code: cost-matched A10 null; tuned lenses before 772k (F3 statistics per checkpoint); A6 on solved puzzles and other checkpoints, A7 at other checkpoints; `--ablation-index` of maps 5-6 and map 6's report; evaluator-level `--eval-reliability` fixture test; end-to-end fixture tests of `--concept-probes` / `--negadv-audit`; `StockfishLossCLI.evaluate` publishing cache parts off the task group; browser views (cards) of probe, lens and similarity outputs; the mean-file freshness rule against the writer's record list (closing review 2 and 3); F3's second pass, raw dump and R7 on the puzzle set; R7's σ by a numerically stable formula; B2 with averaged running statistics; channel × rank / file spatial units; re-checking phase 5's readback agreements at the readback chunk; content-digest names for R7 children |
| C3 | Open questions answered by measurement | The zero-ablation file / rank asymmetry at block0.state; the `block<i>.branch` readback allowance (keep or read from a materialized copy); sharpness not converging on file-every-block |
| C4 | On-screen checks | Every view the plan left unchecked (glossary, report tip, puzzle types, Checkpoints, Similarity, unit statistics, feature card, Board, cards, 3D), with screenshots in `experiments/20261214-network-insight/screens/`; the GUI's resume countdown cancelled before it can start training |
| C5 | Tests | Each phase's named classes as code lands; the full suite once at the end |
| C6 | Write-up | One findings report (R-mxrv 782,000 and file-every-block 500,000 side by side), an E-number page, published as an artifact with a README row |

Each phase: work, recheck, independent review (Codex), commit, push. Decisions and blockers go in
`insight-plan-notes.md` under "Completion".
