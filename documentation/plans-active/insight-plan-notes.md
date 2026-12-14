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
