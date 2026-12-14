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
