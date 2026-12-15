# Network insight plan: implementation notes

One section per phase of `NETWORK_INSIGHT_PLAN.md`: decisions taken while implementing unattended, deviations from
the plan and their reasons, and what was left for the owner.

## Phase 1 — Basics and run-folder index (F0, F0b, R3, R5, R10)

### Decisions

1. **Files split for size.** The plan lists the index, product and replay code in `App/AblationRunFolder.swift`
   and `--ablation-index` in `App/AblationMapCLI.swift` (already 1,233 lines). They went to new files instead, each
   still one source: `App/AblationRunIndex.swift` (`puzzles.json`, `index/solved.bits`), `App/AblationAnalysisProduct.swift`
   (the `analysis/` products, replay comparison, reference recipe, legacy means), `App/AblationIndexCLI.swift`
   (`--ablation-index`, `--ablation-analysis`), and `Network/AblationSiteGlossary.swift` (the glossary). The dataflow
   (`AblationSiteDataflow`: `downstreamSites(of:)`, `downstreamInputPaths(afterBlock:)`) is in `Network/AblationSites.swift`
   as planned.
2. **`index/solved.bits` is one self-describing file.** A JSON header (record file names and their SHA-256 trailers,
   puzzle count, set fingerprint, notes, build) precedes the rows, and a SHA-256 trailer closes the file. One file
   published with one rename, so a reader can never see rows without the header that names them. Rows are in record
   file-name order; puzzle i is byte i / 8, bit i % 8 (least significant first). The rows alone are exactly
   ⌈puzzles / 8⌉ × records bytes (map 4: 70,646,394 B), as the plan sized them.
3. **The set source is recorded.** New runs' manifests carry `set.bundled` or `set.path` (exactly one non-null).
   `--ablation-index` and `--ablation-analysis` default to it; maps 1-4 recorded none, so they need
   `--ablation-set` / `--probe-set-file` (refused otherwise, never guessed from the set id).
4. **The F0b command is `--ablation-analysis <run> --ablation-product replay|means --ablation-sites …`.** The plan
   named no flag. `replay` writes `analysis/replay/manifest.json` (per site: build, git, every compared record's
   solve differences and max |ΔNLL|; a site's acceptance holds only for the build that replayed it). `means` runs
   the replay check first, then regenerates the sites' means from the run's recorded recipe into
   `analysis/means/means.<site>.json` (`SiteMeans`) and records the comparison with the legacy arrays.
5. **The recipe's seed is read, never assumed.** `EngramAnalysisPositions.corpus(directory:requested:sampleSeed:)` was
   added; the existing call keeps the fixed constant. A recipe naming another stream, stream derivation, more than one
   position per game, or a short sample is refused.
6. **Replay units:** the first, middle and last of the site's stored zero records by unit name, whole-site units
   included (they are units of the site).
7. **The map's resume build guard moved into `StoredRun.requireResumableBuild`** (unchanged rule), so a test can
   show a product accepted where a resume is refused.
8. **Run lock:** `AblationRunFolder.lockExistingRun` (no wait; a held lock and a folder without `.lock` are refused).
9. **The glossary is computed from the architecture, never from a built network.** `AblationSiteGlossary.sites(of:)`
   and each entry's shape are worked out independently, and `AblationSiteGlossaryTests` holds them to the sites
   `ChessNetwork` records for five fixtures (plain, SE + width staircase, Engram, feature skip, scalar value head).
   `ArchitectureDescription.Section` gained `blocks` (the block range a group part or projection marker covers) so a
   block site finds its section without parsing titles.
10. **Dataflow is checked against the built graph.** Removing every unit of a site must change exactly the intact
    tensors of the sites `downstreamSites(of:)` names (a whole-SE site's recorded sum is a constant, so it is not
    observed). Mutating one edge (a block's mid feeding its skip projection) fails the test.
11. **The browser reads its glossary from the run's model file** (header architecture, identity checked with
    `requireSameModel`), off the main actor, after the run loads. A moved or changed model file shows the reason
    instead of a glossary.
12. **The plane table is built once per encoding** (static tables): `planeCount` reads it on every encoded position.
13. **`AblationOverlayState` has no consumer yet.** The plan adds it in phase 1 for the overlays phases 2 and 10 add
    (R4 popover, R11 preview, A11 cards); it is complete and tested now. The report's `#tip` follows the same four
    rules: hover previews; a click pins, and a pinned tip closes on Escape, an outside click, its × button, or a click
    on another cell (the next click pins that one, as `AblationOverlayState.cellSelected` closes); an unpinned preview
    hides on leaving the canvas and on scroll.
14. **Single-intact maps (1-3) replay on their own mask set**: every site the run lists
    (`AblationIndexCLI.instrumentedSites`), since their one intact pass ran on one network with all masks; per-site
    runs replay on the site alone.
15. **Pilot ladder not climbed for the replay check.** The replay runs the same per-site ablation network map 4 ran
    for 6,227 passes at 8,192 positions on this Mac beside both trainers; no graph code changed in this phase, so
    there is no new graph to pilot. The watcher (`experiments/20261214-network-insight/gpu_watch.sh`) still guards
    the run.

### Independent review (Codex, `codex exec -s read-only`; every finding checked against the code)

| # | Finding | Verdict | Resolution |
|---|---|---|---|
| 1 | Replay accepted a site with only its intact pass (no zero records) | valid | `SiteReplay.accepted` requires at least one ablation pass; test |
| 2 | Maps 1-3 recipes record `used: true`; reader required the count | valid (checked map 1's manifest) | legacy Bool accepted, count otherwise; test |
| 3 | Recipe dropped `corpus_path`, `encoding`, `positions_sha256`; digest never checked | valid | corpus by id, else recorded path with its id checked; recorded encoding and digest enforced when present |
| 4 | Means files overwritten before the manifest; per-site build lost | valid | all means computed first; files named per build and sample digest; manifest last; per-site build/git recorded |
| 5 | Model hashed and loaded in two reads | valid | `AblationRunFolder.loadModel` hashes and decodes one read (CLI and browser) |
| 6 | Single-intact maps replayed on a one-site network | valid | decision 14; test |
| 7 | `previousIdentity: nil` let `replaceRegularFile` overwrite a file that appeared later | valid | `FileSafety.publishOrReplace` (publish-new when nothing was inspected); test |
| 8 | Warm rebuild did not check replaced records' class count | valid | class count kept in the index header and enforced; test. A record body changed with its old trailer is not detected without a full read: records are published once and never rewritten in place, so this is accepted |
| 9 | Browser showed neither the index's schema-1 note nor failed means reproductions | valid | glossary sidebar shows the run notes read by the index and product readers. The HTML report does not read them yet (phase 2, when it reads the index) |
| 10 | Report: clicking another cell re-pinned instead of closing | valid | closes, as the overlay model does |
| 11 | Final-block skip listed as a `.featureSkip` destination | valid | its own `InputPath.finalBlockSkip` (no site reaches it); test |
| 12 | Pre-activation zero text wrong at a width change | valid | text follows the builder's width-change rule. The "one registry" objection is declined: the glossary's independent derivation is what lets its test check the builder |
| 13 | No pilot ladder; data not yet produced | ladder: declined (decision 15); data: run after the commit |
| 14 | A seeded sample serialized the fixed seed | valid | `EngramAnalysisPositions.sampleSeed` stored and serialized |
| 15 | Warm reuse scanned the header twice per record | valid | one dictionary lookup |

### Left for the owner

- V-R3's hand check of the published report's tip (four paths) and the browser's glossary on screen: the GUI was not
  launched unattended (its resume countdown could start training beside the live trainers).
- The full test suite (not run unattended, per the plan).

## Phase 2 — Puzzle types (R1, R4, R11, R12, S1, S2, live pass)

### Decisions

1. **Contrasts are stored for every tested group, specialists for the flagged ones.** `AblationSummary.Result` gains
   `contrasts` (every category, rating band and tag with ≥ 30 puzzles inside and outside it, ST4), one BY family per
   unit, method and kind (ST1). `breakdowns.jsonl` carries them beside every cell; `units.jsonl` keeps only the
   specialists (flagged contrasts), as it keeps only flagged cells. The theme profile and the theme-first lookup read
   the stored contrasts; the browser never recomputes them.
2. **A rating band's complement is every other puzzle, unrated ones included.** ST2 defines a group against its
   complement; the filter's complement is "everything the filter drops", so the stored band contrast uses the same
   complement and a band preset's filter and stored contrast describe the same split.
3. **`Specialist` is `{kind, key}`.** Summaries written before this phase recorded `{category}` (category specialists
   only); the decoder reads that as a category specialist, so old `units.jsonl` files still load. One existing test
   line (`AblationSummaryTests.testSummarizeCountsCellsAndFlags`, `$0.category == "fork"`) was changed to
   `$0.kind == "category" && $0.key == "fork"`: forced by the plan's change of the specialist's shape; it checks the
   same thing. `scripts/dcm_ablation_report.py` reads both forms.
4. **McNemar has one implementation with a log-factorial table.** `mcnemarExactP(lost:gained:logFactorials:)`; the
   table is summed in order, so a whole-set table and a per-cell table give bit-identical p (tested). Stored p values
   change in the last bits from the old incremental form; every map's summaries are rebuilt in this phase.
5. **Theme grid columns.** Tags in the plan's groups (tactics, mates, phases, endgame kinds, lengths) plus rating
   bands; Lichess's outcome and source tags (crushing, advantage, equality, master, masterVsMaster, superGM) get their
   own group "Outcome and source" rather than being counted as tactics. Categories are not columns (each is one of
   the tags already; the site map shows them). Grouping by Lichess's tag names: `AblationThemeGroup`.
6. **Theme labels.** A category reads "category fork", a tag "fork", a band "rating 1200-1599", so a category and the
   tag of the same name are never confused.
7. **The filter's index is checked for staleness at load** (`AblationRunIndex.staleRecords`, every record's
   trailer): a stale index is refused with the record names. Map 4's warm load including that check is measured.
8. **The rating range's "two handles" are two sliders in a range editor** (a popover with Apply), beside "Full
   range" and the band presets in one menu. A custom two-thumb control would need a `GeometryReader`; the two sliders
   set exactly the same `RatingRange`.
9. **Hover previews and pinned popovers share `AblationOverlayState`.** Added `hoverBegan` / `hoverEnded` (dismissal
   `.hoverEnded`): a hover never replaces a pinned popover, and the map's preview exists exactly while a hover-preview
   overlay is open. Escape is a hidden `.cancelAction` button active only while a popover is pinned.
10. **The heat strips' filter row.** Under an active filter (or a theme's hover preview) each site strip gets a first,
    taller row: every unit's Δ solve rate on the filtered puzzles; the ranked pass rows gain a filtered-Δ column.
11. **Compare's lineage rule.** Two runs pair unit passes when they mapped the same model (same recorded hash), or
    when both model files are still the runs' own and share a lineage run ID (exact resumes inherit it). Otherwise
    only whole-network outcomes (the two intact passes) are compared, with the reason shown.
12. **The live pass** rebuilds the puzzle from `puzzles.json` (tested equal to the set parser's probe), refuses a model
    file that is not the run's (tested), and for mean ablation reads only means this build can verify: a schema-2
    run's own means or the F0b means product (a schema-1 run's legacy arrays are never read, so its mean live pass
    needs `--ablation-analysis --ablation-product means` for the site). It notes a different build and a live intact
    row that differs from the stored one. It runs only on an explicit button press (GPU beside the trainers).
13. **The unit feed is built in one place**, `AblationMapCLI.feed(for:method:site:means:)`, used by the map and the
    live pass (it also checks a means array's length against the site's fill).
14. **No new graph was piloted.** Phase 2 adds no GPU data command: the live pass runs a batch of one in the GUI on
    request, and the summaries rebuild is CPU only. The pilot ladder applies from phase 3.
15. **Type-check-duration warnings** (`-warn-long-expression-type-checking`) vary between identical builds on this
    loaded machine (files this phase did not touch appear and disappear); only diagnostic warnings were compared, and
    there are no new ones (the two in `EngramTrainingTests.swift` are older).

### Independent review (Codex, `codex exec -s read-only`; every finding checked against the code)

| # | Finding | Verdict | Resolution |
|---|---|---|---|
| 1 | Live pass built a one-site network for a schema-1 single-intact run (maps 1-3 ran every pass on one network with all masks) | valid | built with `AblationIndexCLI.instrumentedSites`; another build without an accepted F0b replay of the site is named in the result |
| 2 | "+" on a rating band in the profile inserted it as a theme (matches nothing) | valid | one `toggle` in the filter model turns a band into the rating range; used by profile, lookup and grid |
| 3 | The range editor at both extremes wrote a bounded range (drops unrated puzzles) | valid | both handles at the extremes is `.full` (ST6); sliders continuous, rounded |
| 4 | `puzzles.json` checked only against the set fingerprint, not the breakdown | valid | the filter's load runs `StoredRun.requireSameSet` with the breakdown fingerprint of `puzzles.json`; test with retagged puzzles |
| 5 | Small groups still showed rates (map row, preview, grid, exports) | valid | ST4 applied in the map row, previews, grid shares, breakdown row and every export |
| 6 | A filter row could open puzzles of a filter edited since; stale result kept on failure | valid | rows list the published result's filter and are disabled while computing; a failed recompute clears the result; a method change clears the list |
| 7 | Overlay dismissal wired only to the grid's scroll view; Escape disabled for a preview | valid | tab, method and site changes close the overlay; a window-level Escape shortcut closes any open overlay |
| 8 | Whole-network compare took both intact files from run A's site | valid | a site both runs mapped (the unit's first), each run's own layout |
| 9 | Compare published results after its form changed | valid | a result is published only if the form still asks for it |
| 10 | Puzzle lists cut at 100 rows | valid | "Show all" |
| 11 | Export could replace a file created after the save panel closed | partly valid | a destination absent at inspection is published exclusively (`publishOrReplace` with no identity); the panel gives no identity, so the window between its confirmation and the inspection right after it remains (accepted) |
| 12 | `run_summaries.sh` continued after a failed backup, exit status lost | valid | backups verified with `cmp`, a map whose backup fails is skipped, nonzero exit on any failure |
| 13 | CSV exports differed from the views (sort order, filtered column, overall stats) | valid | the filter export follows the chosen order; the pass export adds the filtered column; the overall statistics export |
| 14 | A CRLF inside a field was written unquoted (`"\r\n"` is one Swift Character) | valid; shown with a scratch script (Character scan false, scalar scan true) | scalar scan; the CSV test holds a CRLF field |
| — | Acceptance data (summaries, re-derived table, timings, screenshots) not yet present | valid at review time | data run after the frozen build (README phase 2); screenshots: below |

### Data run

16. **The first rebuild was stopped and the bisection sped up.** From `DCM-2980-5a98b1a1`, map 1 was still running
    after 31 minutes; a sample showed `puzzleElo(ratings:solved:totals:)`'s generic `indices` iteration taking most
    of it in the unoptimized build. The loop now sums over raw buffers in the same order (commit `5af5d5e2`, same
    results by construction; `AblationSummaryTests` unchanged and passing), frozen as `DCM-2982-5af5d5e2`. Nothing had
    been replaced (the summaries are written at the end of a rebuild). Maps 1-4 then took 851 s, 1,016 s, 2,330 s and
    15,456 s; the bootstrap's own loop still dominates map 4 and is left as is (CPU only; optimizing it would have
    meant a third frozen build and restarting map 4).
17. **Map 3 lost five summary lines**, its gated Engram branches' whole-branch mean passes, left out by the existing
    rule in `AblationRunFolder.recordedPasses` (named in the log); not a change of this phase.
18. **The 100 ms recompute target** is met at lower load (52.7 ms) and missed beside both trainers at higher load
    (93-131 ms) in the unoptimized build. Recorded as measured (the plan holds it as a measurement, not a pass/fail).

### Left for the owner

- Screenshots of each new view (`experiments/20261214-network-insight/screens/`): not taken, as in phase 1 (opening
  the GUI starts its resume countdown, which would resume training beside the live trainers). With them, the hand
  checks of the overlay rules in the browser (V-R3) and of the live pass on a real puzzle.
- The full test suite (not run unattended).

## Phase 3 — Checkpoint history (F1, F2, A1, A2, B1, B2, B4, B5)

### Decisions

1. **Files.** As planned, plus: `App/CheckpointList.swift` (the frozen list, one reader/writer), `App/ProbeRecordStore.swift`
   (F2 probe records and companions), `App/CheckpointHistory.swift` (A1 rules, `LRCyclePhase`), `App/FailureAtlas.swift`
   (A2: Gower, k-medoids, silhouette, ARI), `App/TrainingDynamicsFold.swift` (B5), `App/StockfishLoss.swift` (B1 rules,
   cache), `App/EngramGeometryCLI.swift` (B4, `--engram-geometry`; the plan named no file or flag for B4),
   `App/InsightCLIArguments.swift` (one strict parser for the new commands). The list is frozen by its own flag,
   `--freeze-checkpoint-list` (the plan says "frozen first" without a command).
2. **`--probe-model <checkpoints.json>`** probes a frozen list in its order, checking each file's SHA-256, model ID and
   trainer step against the list (read once: the hash is of the bytes decoded) and encoding the set once per encoding for
   the whole sweep. It is the same command, not a second one ("Backfill is running `--probe-model`").
3. **Probe records always carry the top-moves block** (the plan sizes them at 60 B a row) and are their own margin
   reference (frozen = own margin). A complete record of the same file, set, build and list is kept; with no other
   output asked for, that checkpoint is not probed again (an interrupted sweep resumes); a record whose companion's write
   was interrupted is completed when the re-probe's bytes are the same, anything else under its names is refused.
4. **`ProbeResult.legalMoveLogits`** holds every legal move's raw logit (empty for a result no scorer produced, whose
   margin is then NaN). `AblationPassRecord.schema` is now 2; schema 1 still reads (margin and moves nil). Equality is
   bitwise so a NaN margin equals itself on a round trip.
5. **Forced test edit.** `AblationRunIndexTests.testAWarmRebuildRefusesARecordOfAnotherClassCount` wrote a hand-made
   record with `put(AblationPassRecord.schema)` and the schema-1 row layout; with the constant now 2 the decoder read a
   blocks word that is not there. The line now writes `UInt32(1)` (the layout it builds); the test checks the same thing.
6. **B5 telemetry placement.** A step line labelled trainer step N reports the update fed at clock N − 1, so it is
   folded at N − 1. A later log supersedes everything an earlier log recorded at or after its first step (the abandoned
   tail of a segment that trained past its last save), not only identical steps.
7. **A2 stability** skips (records as "too small") a split whose half has fewer than k puzzles instead of fitting a
   smaller k. Fits run on a seeded sample of at most 2,000 (a full distance matrix over tens of thousands of puzzles is
   gigabytes); every puzzle is assigned to its nearest medoid.
8. **B1** reads the played move from the probe records' top 1; terminal children (mate, stalemate) are scored without
   the engine; each search starts with `ucinewgame` so a cached value never depends on hash state. Ordinary-play mode
   draws one held-out position per game with its own seed and runs the network on the GPU (small: one batch).
9. **B2** averages only an unbroken run of the frozen list (off-grid steps allowed); BN statistics are recalibrated
   layer by layer from each batch norm's input tap (sums about the first value, Float64), which equals training-mode
   statistics over the whole sample without that batch on the GPU; the trainables are checked unchanged against what
   the network holds after loading (a bf16 model rounds the Float averages on load). The file's lineage is a
   derivation of the highest-step source (`average-checkpoints` operation naming every source, its SHA-256 and step,
   and the calibration sample's digest).
10. **F1 move kinds come from `SANFormatter`** (capture, check, promotion, castling) plus en passant; king-ring
    attackers are kept as piece squares. **Bug found by V-F1's Stockfish comparison:** the first attacker scan removed
    the attacker's own other pieces from the board, so a rook behind its own pawn read as a checker — 97 of 10,000
    held-out positions disagreed with Stockfish's `d` (run log kept in the scratch test log). Fixed (other pieces of the
    attacking colour stay on the board as non-attacking blockers); the Stockfish test and a new hand test
    (`testAttackersAreBlockedByTheirOwnPieces`, written after the fix) pass.
11. **B4 geometry levels**: open files, solution piece, file move, move distance and free ray to the first blocker
    (sliders), rook / queen open or blocked line to the opponent king, nearest piece on the king's file, pawn push or
    capture left / right (mover's view), destination file open / half-open / closed. Each spec entry must name the
    `<step>-<variant>-` records of its own step; a run-step listed twice is refused.
12. **Raster**: every checkpoint gets at least one pixel column plus its share of 1,000 by trainer step (the last and
    the 765-step interval included); hovering names the puzzle, its classes and the checkpoint's rank. Opening a puzzle
    card waits for A11 (phase 10).
13. **Atlas "right move"** is the first accepted legal move by UCI order (a multi-answer puzzle has several).

### Independent review (Codex, `codex exec -s read-only`; every finding checked against the code)

| # | Finding | Verdict | Resolution |
|---|---|---|---|
| 1 | B2 trainable check compared bf16-rounded exports with Float averages | valid | compared with the network's own export after load |
| 2 | B2 accepted non-consecutive steps | valid | must be one unbroken run of the list |
| 3 | List identity checked only when writing records | valid | checked for every list target, on the bytes decoded |
| 4 | Existing records suppressed summary / positions output | valid | skip only when records are the only output |
| 5 | A partly present multi-set probe could not resume | valid | present batteries tracked per set, only missing ones written |
| 6 | Interrupted record write needed manual removal | valid | a record with the expected checksum is completed with its companion |
| 7 | Records reused across lists; schema / blocks not checked on read | valid | list SHA-256 compared; schema, margin and top-moves blocks, row count checked |
| 8 | A puzzle with no legal answer aborts a pass; empty-R frozen rival not "removed" | partly | first declined (an illegal answer already fails a pass, the map's rule; the large set has none); second fixed |
| 9 | Live pass and replay used the arm's own rival; resume diff skipped frozen margin / moves | valid | intact record passed as reference; diff compares every block |
| 10 | Raster never drew the last checkpoint; short intervals could vanish | valid | per-checkpoint columns (decision 12), test |
| 11 | Stale async loads could publish over a newer history | valid | load generation on all three tasks |
| 12 | History reader accepted inconsistent dimensions | valid | schema, positive counts, increasing steps, checked product |
| 13 | Raster cannot identify a puzzle | valid | hover names puzzle and checkpoint; puzzle card is phase 10 |
| 14 | Missing records should be gaps, not a refusal | declined | the plan refuses records missing from the frozen list |
| 15 | Atlas crashed on tiny populations / halves | valid | empty atlas under two candidates; small halves recorded as unavailable |
| 16 | Products lacked the list digest; puzzles.jsonl unbound to the raster | valid | list SHA-256 on atlas and dynamics; raster header names puzzles.jsonl's SHA-256, checked |
| 17 | B5 placed updates one step late | valid | folded at N − 1 (decision 6), test changed with it |
| 18 | B5 kept the abandoned tail's other steps | valid | decision 6 |
| 19 | B5 dropped layer-level dynamics; trapped / encoded non-finite values | valid | every layer parsed with checked access; non-finite values counted and skipped |
| 20 | B4 trusted spec steps and duplicates | valid | decision 11 |
| 21 | B4 labels measured other quantities than named | valid | decision 11 |
| 22 | B4 continuity correction squared a negative; singletons uncounted | valid | clamped at 0; counts before the n > 1 test; fixture |
| 23 | B1 loss groups copied arrays (quadratic); median of even groups | valid | in-place mutation; median of the two middle values |
| 24 | B1 repeated best-move children already searched | valid | first-pass results reused |
| 25 | B1 workers ignored cancellation; cache load outside engine cleanup | valid | `Task.checkCancellation()` per job; engines shut down on a bad cache |
| 26 | F1 re-derived move kinds instead of `SANFormatter`; no king-ring attacker identities | valid | decision 10 |
| 27 | Tests that could not fail for their regression | valid | three-move fixture, multi-chunk calibration, production job router and Hash in the cache key, pinned list count, raster columns; the three-checkpoint raster-vs-positions check is a data check (`phase3/check_records.py`) |
| 28 | Live loop not updated; list not frozen; 892 ≠ 866 | partly | loop gains `PROBE_RECORDS_OUT` (default binary switched only between runs, decision below); the list is frozen in the data step from all 892 lines (decision 14) |

15. **The probe's CPU fold runs in parallel.** The pilot (one large-set checkpoint on DCM-2993) took 176 s, 173 s of it
    the serial `TacticalProbeRunner.foldBatch` (softmax over 4,864 logits per position in the unoptimized build); at
    that rate 895 checkpoints are 44 h. The fold now runs each position on its own (`concurrentPerform`, collected in
    order; the same per-position arithmetic, so results are unchanged) — commit after `3325e982`, frozen anew.

14. **The frozen list holds 895 checkpoints, not 866.** `large_probe.jsonl` had grown to 895 distinct files (steps 765 …
    890,000; R-mxrv keeps training) when the list was frozen (snapshot kept beside it:
    `experiments/20261201-mxrv-5x3x3-elite/insight/large_probe-snapshot-20261214.jsonl`). Every one is a listed R-mxrv
    checkpoint with the same seven model IDs and five off-grid steps, so the list is the plan's population plus 29
    newer checkpoints; nothing was dropped to reach 866. List SHA-256
    `136c3cd7947cdc189728b6f57b20b757afcd6260062d37702a8f490a03329727`.

### Data run

16. **Speed-only builds.** The first sweeps ran 40-176 s a checkpoint, almost all CPU in the unoptimized build (the
    serial fold, then range iterators in the softmax, then the atlas's distance matrices). Each fix keeps the
    arithmetic and its order (bit-identity test for the softmax; every pilot record byte-identical to the first), and
    each was frozen anew: DCM-2993 → 2997 → 2999 → 3001 (probe records) → 3004 → 3007 (history, averages, losses).
    Stopped sweeps' records were discarded (they would have mixed builds in one history).
17. **`--probe-model` ignores SIGINT** (no handler in that path); the first stop needed SIGTERM. `gpu_watch.sh` now
    sends SIGTERM 10 s after SIGINT. Not a code change: the plan's stop rule is about the analysis command, which is
    ours to end.
18. **B1 checkpoints**: 100,000, 500,000 and 890,000 (early, middle, last), puzzles and 2,000 held-out positions. Depth
    14 took 3 h 37 min for the first checkpoint's 134,482 children beside the probe sweep (the plan guessed 20 min);
    the cache made each later checkpoint 9-19 k evaluations.
19. **B2 control added**: recalibrating the batch norms on held-out positions changes a network by itself (−12.2
    large / −18.5 wide pElo on step 881,000 alone), so a k = 1 "average" was probed beside the k = 3, 5, 10 ones; the
    averages are read against it.
20. **B4 inputs**: every run-step with intact, memory-off and same-build (DCM-2896) R-mxrv records, 461 in all, copied
    into `Insight/engram-geometry/records/` (byte-checked) before the analysis, so it does not depend on the folder the
    records were rebuilt in.
21. **A1 phase fold**: intervals sit at their end step's bin of 500 cycle steps, so the 1,000-step grid fills the even
    bins only (and the off-grid segment ends bins 3 and 19). Left as is: finer bins only expose the grid.
22. **Killed by me by mistake:** while clearing my own waiting loops (`pkill -f "while pgrep -f regen_positions"`) I
    also ended the launching agent's own waiter on `regen_positions.py` (it only reported counts once the job ended;
    the job itself had already finished, 712 / 712 ok).

### Review of the speed-only commits (Codex, `codex exec -s read-only`, 2026-12-14; every finding checked)

`e524a2d3`, `fe3d6c73`, `36b7df1e`, `5c83b44b`, `e01df9be` were committed without review; reviewed before phase 4.
No changed results were found (parallel loops publish by original index; sums and medoid tie-breaks keep their order).

| # | Finding | Verdict | Resolution |
|---|---|---|---|
| 1 | `gpu_watch.sh` could signal a reused PID during the SIGTERM grace, and accepted PID 0 or a trainer's PID | valid (unlikely, cheap to close) | refuses PID ≤ 1 and the trainers' PIDs; signals only while the PID still runs the command line seen at start |
| 2 | The watcher started at the end of the command's own log, missing a fault logged before it started | valid | the command's log is read from byte 0 (shown with a pre-written `[GPU-ERR]` line) |
| 3 | The frozen-list test skipped without its fixture and could not see a changed checkpoint hash | valid (fixture now committed) | no skip; the list's SHA-256 is pinned |
| 4 | The atlas matrix fixture could not tell summation orders apart | valid | a 7-column fixture whose reversed sum rounds differently; entries compared by bit pattern |
| 5 | `logits.max() ?? 0` in the softmax test | valid | `XCTUnwrap` |

### Left for the owner

- Screenshots and on-screen checks of the Checkpoints tab (GUI not launched unattended).
- The full test suite (not run unattended).
- Whether to try B2 with averaged running statistics instead of recalibration (decision 19).

## Phase 4 — Similarity and interventions (F4a, R2, A10, B3)

### Decisions

1. **Files.** As planned (`Network/AblationSites.swift`, `Network/ChessNetwork.swift`, `App/AblationSimilarity.swift`, the two
   browser views, `EvalCorpusCLI`), plus: `App/AblationSimilarityCLI.swift` (`--ablation-similarity`, the plan named no
   command for R2), `App/AblationPairs.swift` (halves, site sets, the pairs file, the choice, the interaction arithmetic,
   the arm planner), `App/AblationPairsCLI.swift` (`--ablation-choose-pairs`, `--ablation-pairs`), `App/AblationAffineCLI.swift`
   (`--ablation-affine`) and `App/AblationInterventionRun.swift` (what the pair and affine runs share). `AblationMapCLI.swift`
   (already 1,474 lines) gained only the multi-unit feed and a chunk parameter, so `--ablation-pairs` / `--ablation-affine`
   are their own commands rather than map flags.
2. **One network per intervention kind.** `AblationIntervention` (`channel_select`, `spatial_select`, `affine`, `inject`)
   is chosen when a network is built; its sites' keep / fill placeholders then mean keep / fill, per-square keep, or
   gain / offset. The existing channel-select graph is unchanged byte for byte (same ops, names and feeds), so map
   records still replay. A site that refuses the kind is named and the whole network refused (never built without it).
   `inject` has its refusals declared (V-F4a) but no graph until phase 8: building one is refused.
3. **Affine on a weight-masked Engram contribution** scales the output channel's projection weights (the plan's g
   only); a non-zero offset feed is refused at submission. Spatial cuts of broadcast / constant input planes are refused
   at submission too, not only by the query helper.
4. **B3's b is a multiple of μ.** `--ablation-affine` settings and `--eval-affine <unit> <g> <b>` take β with
   b = β·μ (μ the unit's reference mean per square): toward the mean is (g, 1 − g), remove the offset is (1, −h). The
   plan's literal `<g> <b>` cannot name a per-square mean on the command line. A setting whose `%g` label does not read
   back as its exact values is refused (two settings could otherwise share a record).
5. **R2 first component.** Power iteration on the unit × unit Gram matrix of the standardized rank vectors, not centred
   across units (the shared "fragility" direction is the mean direction), from a seeded random start; residual
   correlations come from the Gram matrix (G_ij − p_i p_j), with no second pass over the vectors. Convergence is recorded
   in the file. Gram blocks are Float64 (`vDSP_mmulD`) over a Float32 scratch file in the system temporary folder
   (removed at the end); peak memory two 256-unit blocks.
6. **Clusters** use residualized r (raw r mostly ranks effect size); the order is stored in the file's header so the
   browser and any report share it. **The cheap profile** beside each neighbour is the Pearson correlation of the two
   units' stored tag cells (Δ solve rate, cells of ≥ 30 puzzles).
7. **Halves:** first byte of SHA-256(puzzle ID, else set name) even = selection (`AblationPuzzleHalf.rule`, recorded in
   every product).
8. **Pair choice per method:** the 64 costliest pairable units on the selection half (lost − gained; single channels of
   select sites, policy space), then 34 most correlated, 33 most anticorrelated and 33 least correlated pairs by
   residualized r (100 per method, 200 in all: the plan's "≈ 200 chosen pairs"), one null per chosen pair from the
   same site set and method, a top-8 curve and 9 random-8 curves (each position drawn from the top unit's site, never a
   top unit). A short choice is refused, never published.
9. **Damage signs:** Δ NLL = arm − intact, Δ margin = intact margin − arm frozen margin, so larger is worse on both and
   redundant units interact positively on both. **NLL at the probe's floor** (1e-8) is clipped, so a puzzle where any
   arm sits at the floor is left out of the NLL interaction (counted, `nll_floor_excluded`); the margin keeps it.
10. **Pair results are made network by network** from records read back as needed (a network's arms are never all
    resident; ≈ 3 MB a record on the large set).
11. **`--ablation-chunk-positions`** (pairs and affine runs; production and every pass alike) exists for the pilot
    ladder; it is part of a run's resume identity.
12. **B3 settings** add (g 0, b 0), zero ablation, to the plan's 11 so each checkpoint carries the zero-record check.

### Data run

13. **A pass took 72 s on DCM-3017** (one affine pilot arm at chunk 512 beside the similarity run), against the map's
    3.5 s: a sample put most of the per-position fold in the generic `max()` and `allSatisfy` over 4,864 logits and
    the per-position slice copy (unoptimized build). Replaced by `while` loops over buffers with the same arithmetic
    and order (`5a0bf362`, DCM-3019; pilot records byte-identical to DCM-3017's; a softmax edge test pins signed zeros
    and NaN). Still 31 s: the main thread's `Array(boards.joined())` flattened 145 M values per pass through a generic
    iterator; copied board by board instead (`d400ac6f`, DCM-3021; test against `joined()`): ~10 s a pass.
14. **The first corpus evaluation (B3) ran 23 positions/s** with 48 affine arms: each arm re-scored every batch through
    a per-logit range loop. A `while` loop (`27318c28`, DCM-3023). The run was stopped and restarted; B3 ran on DCM-3023.
15. **Similarity held 15.2 GB at its peak** (DCM-3017): `FileHandle.read` returns autoreleased storage and a
    command-line run's main thread never drains its pool, so all 46,592 scratch-row reads stayed alive. Each read is
    now in its own pool, as are the pair results' record reads (`27318c28`): 1.00 GB.
16. **Similarity's peak is 1.00 GB, not the plan's 512 MB.** The vectors stay at two 256-unit blocks as planned; the
    rest is the two n × n Float32 result matrices, the Float64 Gram matrix, the encoded file and its read-back check
    before replacement. Recorded, not reduced (CPU only, one process).
17. **Provenance across builds.** The pairs were chosen from DCM-3017's selection-half files (kept byte for byte in
    `Insight/pairs-map4-inputs/`, their SHA-256 named in `pairs.json`); DCM-3023 recomputed the similarity files in
    place for the memory check, matrices bit-identical (only `build` and `git` differ in the header). The pair run ran
    on DCM-3021 (started before decision 14; its code path is unchanged by DCM-3023), B3 on DCM-3023.
18. **Nulls are matched by site set and method, as the plan says, not by effect size.** Random units of a site are
    mostly weak (median single damage 0.003-0.008 nats against 0.20-0.52 for the chosen costliest units), so nearly
    every chosen pair falls outside its nulls whatever its kind. The README reads the three chosen kinds against each
    other (matched in cost) and reports the null comparison as stored. A cost-matched null would need a new choice and
    run; left for the owner.

### Independent review (Codex, `codex exec -s read-only`; every finding checked against the code)

| # | Finding | Verdict | Resolution |
|---|---|---|---|
| 1 | Curve IDs became path components unchecked; duplicate IDs could reuse arms | valid | IDs must be letters, digits, `-`, `_`, unique; arms of one name on one network with other units refused; checked before the folder is created |
| 2 | Resume replaced whatever sat at a product path; site folders could be links | valid | products replaced only when they decode as the run's own; existing folders must be directories |
| 3 | A reused record was accepted beside any companion | valid | the companion must describe exactly this arm (units, setting, site set, intervention, build); an orphan companion is replaced only when it does. Binding the record's digest is declined (records are published once, never rewritten; phase 1 #8) |
| 4 | The chooser checked only the set fingerprint of the selection file | valid | subset, method, model SHA-256, row count and row digest checked; the bytes hashed are the bytes decoded |
| 5 | Power iteration from all-ones can be orthogonal to the leading eigenvector | valid; regression test shown failing first (eigenvalue 0 instead of 2, residuals −1 instead of undefined) | seeded random start; convergence recorded |
| 6 | Spatial input-plane rule only a query; plan units' methods unchecked | valid | enforced at feed submission; the plan's units and methods validated against the model |
| 7 | All of a site set's records resident (≥ 525 MB for 210 arms) | valid | records read back per pair |
| 8 | `%g` labels can collide | valid | exact-label check |
| 9 | Too few nulls / curves published silently | valid | refused |
| 10 | Interactions used the floored NLL | valid | floored rows left out of the NLL interaction and counted (decision 9) |
| 11 | Eval read means of a site that failed its intact check | valid | means are reduced only on a passing network; `--eval-affine` requires the site's passing agreement on the run's build |
| 12 | Chunk not plumbed (snapshot) | valid at review time | `--ablation-chunk-positions` |
| 13 | No union of completed arms | partly | `summary.json` records arms planned and measured; results are rebuilt from records on every run |
| 14 | Four fixtures could not fail for their claims | valid | fractional gain against scaled weights; A+B against both singles; a linkage fixture that orders differently under single, complete and average; the half test drives the production split from real puzzle IDs |
| 15 | Undefined unit looked like an empty list | valid | the header names it undefined |
| 16 | Center view body over 20 lines | valid | each tab's modifiers on one line |

Also reviewed first: phase 3's speed-only commits (Phase 3, "Review of the speed-only commits").

### Review of the follow-up commits (Codex, `codex exec -s read-only`; `5a0bf362`, `d400ac6f`, `27318c28`)

No changed results found (the loop maximum, `allFinite`, the board copy within its summed capacity, the pools'
values copied before they drain, the scorer's loop stopping at the same first non-finite value).

| # | Finding | Verdict | Resolution |
|---|---|---|---|
| 1 | The softmax edge test claimed to catch keeping the last of equal maxima, which `expf` makes unobservable for signed zeros | valid | the test states what it can see (leading / later NaN, one element) |
| 2 | `allFinite` was inserted between `buildProbeResult`'s documentation and its declaration | valid | moved above it; each keeps its own comment |

### Left for the owner

- Screenshots and on-screen checks of the neighbours list and the Similarity tab's cluster heat map (GUI not launched
  unattended, as in phases 1-3).
- A cost-matched null for A10 (decision 18).
- The full test suite (not run unattended). Run this phase: its four new classes, every `Ablation*` class,
  `CorpusEvaluationMetricsTests`, and for the fold changes `ChessRunnerSoftmaxTests`, `ProbeModelCLINonFiniteTests`,
  `ProbeModelCLIOutputTests`, `ProbePositionRecordTests`.

