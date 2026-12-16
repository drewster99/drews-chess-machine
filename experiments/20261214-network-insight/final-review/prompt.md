You are reviewing, read-only, the complete implementation of documentation/plans-active/NETWORK_INSIGHT_PLAN.md (revision 3, phases 1-11) in the repository at /Users/andrew/cursor/drews-chess-machine: git range 7b6ff5e0..2f3b308c (ignore commits titled "Refresh:" and generated dashboard/artifact files). About 42k lines in DrewsChessMachine/ (Swift app + tests) and scripts/. Each phase was already reviewed on its own; your job is the WHOLE: problems that only show across phases.

Read the repo's CLAUDE.md, the plan, documentation/plans-active/insight-plan-notes.md and experiments/20261214-network-insight/README.md first.

Report, ranked most severe first, each with file:line and a concrete failure scenario:
1. Correctness bugs (wrong numbers, wrong frames/square mappings, off-by-one, unit mismatches, silently wrong results), especially at the seams where one phase's output is read by another (Insight/ and Ablation/ products, readers vs writers, schema/provenance checks).
2. Duplicated logic: two definitions of the same rule/label/metric/frame mapping/file format (the project requires one source of truth); readers that re-derive numbers a producer already wrote.
3. Inconsistencies between phases: same concept named or computed differently, different allowances/tolerances for the same thing, exit-code collisions between commands, CLI help/dispatch gaps.
4. Concurrency/GPU-safety violations of CLAUDE.md rules (GPU submissions not through GPUSubmission, long sync work in Tasks, locks), and file writes not through FileSafety where required.
5. Dead code, test-only hooks, tests that cannot fail, stale docs/README claims contradicted by the code.
6. Anything stupid: needless complexity, wrong abstractions, sidecars/side channels.
Do not report style nits or things the notes already record as deliberate decisions unless the decision is wrong. Be concrete; no speculation without a scenario.
