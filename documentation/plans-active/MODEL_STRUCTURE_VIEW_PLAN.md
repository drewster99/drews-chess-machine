# Model structure view plan: one layout for the GUI diagram, the text description and a self-contained HTML page; a GUI Engram editor

Status (2026-12-06): implemented, all six phases (commits `f3bf1c10`, `39ed8546`, `60aaa252` (phases 3–4), `580dfe64`, and the docs commit). Owner said "get it done": open questions were decided as listed under Decisions and reported. Tests written per phase, not yet run (the owner runs them).

Paths are relative to `DrewsChessMachine/DrewsChessMachine/` unless they start with `DrewsChessMachine/`, `DrewsChessMachineTests/`, `documentation/` or `scripts/`.

## Owner requests (2026-12-05/06)

1. Build New Model lets the user add and configure Engram branches: insertion point, several feature sets per branch each with its heads (rows × width), hash algorithm and seed (stated or derived from the init seed), table init, value init (zero / standard / normal std), key init, gate, storage; checked by the existing `NetworkArchitecture.validate()`.
2. `ArchitectureDiagramView` draws Engram branches: insertion point, feature sets, heads / tables, W_V / W_K, gate, the add into the trunk.
3. A CLI command prints a full human-readable structure description of a model file, an architecture JSON or a preset: tower, block groups, heads, Engram detail, parameter counts per component, format version, lineage summary. It reads model files through the existing header reader (`ModelDescription.describe(fileAt:)` → `SafetensorsModelIO.inspect`), no second parser.
4. A CLI command writes ONE self-contained `.html` file (no sidecar CSS / JS / images) that describes and draws the structure. The GUI diagram and the HTML come from one shared layout model. The output goes through `FileSafety` and is never overwritten without a flag.

## Today

- `App/UpperContentView/ArchitectureDiagramView.swift` (251 lines): a SwiftUI `VStack` of cells (input → stem → one cell per block group → 1×1 projection capsules → tower-end BN → feature-skip capsule → policy | value → Σ line). Text, widths (`90 + channels / max × 230`) and colors are decided inside the view (helper functions returning `some View`, legacy). It does not draw Engram; its Σ line includes Engram parameters (`parameterCountBreakdown.total`). Two call sites: the Build New Model diagram pane (420 pt wide) and the About popover.
- `App/UpperContentView/BuildNewModelModel.swift`: `@Observable` draft; `engram` is `private(set)`, carried unchanged from a loaded architecture ("no Engram editor yet"). Block groups are identity-addressed drafts (`BlockGroupDraft`) because index-captured bindings trap or write the neighbour after a delete. `architecture` composes every field; `validationError` = `validate()` + size refusal + fp32 conv plan; Build and Save-as-Preset are disabled while it is non-nil. GUI Build resolves `derivedFromModelInitSeed` seeds (`SessionController` → `resolvingEngramHashSeeds(initSeed:)`); a preset saves seeds as the architecture file rule allows (`NamedArchitecture.encode`, `.mayDeriveFromInitSeed`).
- `Network/EngramConfiguration.swift`: `EngramBranch` (name, `featureSets: [EngramFeatureSetHash]`, insertion, placement, table / value / key init, gate, storage); `EngramHash` (algorithm, `EngramHashSeed` `.stated` / `.derivedFromModelInitSeed`, heads). Format v14.
- `Network/NetworkArchitecture.swift`: `checkedParameterCountBreakdown()` (one formula: stem, per group, tower-end BN, feature skip, policy, value, Engram aggregate), `checkedEngramParameterCount()` (aggregate over branches), `engramTrunkChannels(at:)`, `architectureSummary` / `engramClause`, `groupSummary`, `rezeroDescription`, `groupInitMarker`, `seActivationMarker`.
- `Network/InferenceGraphExport.swift`: `ModelDescription` — the one reader of a model file for tools (`--describe-model`, JSON).
- `Persistence/ArchitecturePresetStore.swift`: `resolveArchitecture(nameOrPath:)` — preset name (built-in or user) or a `NamedArchitecture` JSON path, validated.
- `App/InferenceGraphExportCLI.swift`: the describe / export commands' pattern (pre-flight in `DrewsChessMachineApp`, strict argument parse, usage errors exit 2, refused file exit 1).
- `Utils/FileSafety.swift`: `publishNewFile` (exclusive, staged) and `replaceRegularFile(_:at:expectedIdentity:)` (regular files only).

## Design

### One source: description → layout → renderers

```
NetworkArchitecture (validated)
        │  ArchitectureDescription.make(for:)        Network/ArchitectureDescription.swift
        ▼
ArchitectureDescription  — semantic: ordered trunk sections, head sections, Engram branch sections,
        │                   every line of text, every parameter count, each section's role
        ├──► ModelStructureText (CLI text)          App/ModelStructureText.swift
        │  ArchitectureLayout.make(for:)             Network/ArchitectureLayout.swift
        ▼
ArchitectureLayout       — geometry: boxes (frame, role, lines), connectors (points, role, arrow),
        │                   canvas size; no SwiftUI, no HTML
        ├──► ArchitectureDiagramView (SwiftUI)      App/UpperContentView/ArchitectureDiagram*.swift
        └──► ModelStructureHTML (inline SVG)        App/ModelStructureHTML.swift
```

- **`ArchitectureDescription`** (pure, `Sendable`, `Equatable`): built from a validated architecture (`make(for:)` runs `validate()` and throws its error). Holds:
  - `trunk: [Section]` in flow order: input, stem, Engram add points, 1×1 projection markers, block-group parts, tower-end BN, feature skip.
  - `heads: [Section]` (policy, value).
  - `engramBranches: [EngramBranchDescription]`: the branch's section (lines and parameter count) plus its per-component counts (tables, W_V, W_K), per-head rows (feature set, global head index, rows, width, hash word / bit field from `EngramHash.layout()`, table elements) and the trunk index of its add point.
  - `totalLine` (`Σ N params · dtype policy-tail …`) and `total`.
  - `Section`: `id` (stable, e.g. `group1.part0`, `engram.engram0`), `role` (`SectionRole`: `.plain`, `.blockGroup`, `.projection`, `.featureSkip`, `.engramBranch`, `.engramAdd`, `.head`), `title`, `lines: [Line]` (`Line.style`: `.body`, `.nonStandardInit`), `parameterCount: Int?`, `channels: Int?` (drives width).
  - The text is the diagram's text today (moved, not rewritten), so the diagram reads as before for every non-Engram model.
- **Group parts.** A branch inserted after block k inside a group (not its last block) splits the group's box at k: each part is titled with its block range (`×2 · @128ch · blocks 0–1`). Each part's count comes from a new `NetworkArchitecture.checkedGroupBlocksParameterCount(groupIndex:localBlocks:)`, which `checkedParameterCountBreakdown()` now uses for `perGroup` — one formula; a test pins Σ parts = group count. Every group box states its block range (an Engram editor needs the indices).
- **Per-branch Engram counts.** `checkedEngramParameterCount(branch:)` returns one branch's `EngramParameterCount`; the aggregate sums it (one formula).
- **`ArchitectureLayout`** (pure, `CGRect` / `CGPoint` geometry, `Sendable`, `Equatable`): fixed metrics (`Metrics`: line height 13, padding, connector gap, trunk box width `90 + channels / scale × 230` as today, head boxes 175 wide, Engram column 300 wide, 48 gutter). Trunk boxes centred on the trunk column; Engram add points are circle boxes on the trunk; each branch box sits in a right-hand column, vertically centred on its add point but never overlapping the previous branch (pushed down), with an elbow `.engramValue` connector (arrow) into its add point and, when the gate reads a key, a dashed `.engramGateInput` connector from the trunk just above the add point into the branch ("α reads h"). Heads: an elbow from the last trunk box to each head. `size` covers everything.
- **Renderers** only map roles to colors / fonts and draw what the layout says:
  - SwiftUI: `ArchitectureDiagramView(architecture:)` keeps its API (both call sites unchanged); it builds the layout once in `init`, then a `ZStack` of `ArchitectureDiagramConnectorsView` (one `Canvas`) and `ArchitectureDiagramBoxView`s placed at their frames, then the Σ line. Colors and fonts per role in `ArchitectureDiagramStyle` (one central place; system colors adapt to light / dark). An invalid architecture shows the `validate()` error (Build New Model already shows the diagram only when valid).
  - HTML: `ModelStructureHTML.document(for:)` writes `<svg>` boxes (`rect`, `text`/`tspan`), connectors (`polyline`, one inline `<marker>` arrow), with CSS variables for light / dark (`prefers-color-scheme`), plus tables: model facts, every section's lines and parameter count, per-head Engram table. Everything inline: one `<style>`, no `<script>`, no external URL. All text escaped.
- **Text** (`ModelStructureText.render(report:)`): model-file facts (when the source is a model file), then each section (title, indented lines, `params N`), then the Engram head table, then the total. Plain ASCII-safe layout with Unicode `×` / `→` as the diagram uses.

### Model-file facts (`ModelStructureReport`)

`App/ModelStructureReport.swift`: `source` (`.modelFile(ModelDescription)` / `.architecture(NamedArchitecture, sourceName:, presetName:)`) + the `ArchitectureDescription`. Model-file facts come only from `ModelDescription` (no second parser): model ID, creator, format version, legacy resolutions, step reading (basis, trainer / segment step), optimizer velocity present, lineage summary (run ID, segment index, how the segment began, parent model ID, `cum_trainer_step`, naming via `ModelNaming.compactText`), test-set summary (`ModelTestSetSummary(…).line`). An architecture JSON / preset reports its label, the preset name when it is one, and a hash seed left out as `from-init-seed` (resolved when a model is made from it).

### CLI

Pre-flight like `--describe-model` (no GUI, no GPU), dispatched right after `InferenceGraphExportCLI.handleIfRequested` (`App/ModelStructureCLI.swift`):

- `--model-structure <source>` — text to stdout.
- `--model-structure-html <source> --out <file.html> [--overwrite]` — one self-contained HTML file; prints its path.
- `<source>`: an existing file whose extension is not `.json` is a model file (`.safetensors`, legacy `.dcmmodel`, read by `ModelDescription.describe(fileAt:)`); anything else goes to `ArchitecturePresetStore.resolveArchitecture(nameOrPath:)` (built-in / user preset name, or a `NamedArchitecture` JSON path).
- Argument rules: each flag once, one source, `--out` required for HTML and refused for text, `--overwrite` only with HTML, `--out` must end `.html` (a typo must not land on a model file), any other token refused.
- Exit codes (the describe family's): 0 written / printed; 1 the source was refused (unreadable model file, unknown preset, invalid architecture); 2 usage error; 3 the output file was not written (exists without `--overwrite`, not a regular file, write failed).
- Write: `FileSafety.publishNewFile` (exclusive; refuses anything at the path) without `--overwrite`; with it, `FileSafety.replaceRegularFile(_:at:expectedIdentity:)` with the identity read just before (a regular file only; a folder or link is refused; a file swapped in meanwhile is refused).
- `--help` lists both (`App/CommandLineHelp.swift`).

### GUI Engram editor

- Drafts (identity-addressed, like `BlockGroupDraft`, so a binding kept past a delete can neither trap nor edit a neighbour): `EngramBranchDraft` (name, insertion, table init, value init, key init, gate, storage, `featureSets: [EngramFeatureSetDraft]`), `EngramFeatureSetDraft` (feature set, algorithm, seed mode + seed text, `heads: [EngramHeadDraft]`), `EngramHeadDraft` (rows exponent, width) — `App/UpperContentView/EngramBranchDraft.swift`.
- Seed: a mode picker (`derived from init seed` / `stated`) and a text field. The draft keeps the text and its reading (`EngramHashSeedEntry`: `.derived`, `.stated(UInt64)`, `.invalid(reason)`); `BuildNewModelModel.validationError` names an invalid entry first, so Build / Save stay disabled while it is invalid. The architecture is composed only while every entry is valid; while one is invalid the model's `architecture` carries the last valid reading — never shown or built, because `isValid` gates both.
- Rows: picker of powers of two 2¹ … 2³¹ (the algorithm's own `minimumRows` / `maximumRows`, every choice valid); width: integer field (validate refuses < 1).
- Table / value init: style picker + std field; value init `zero` / `standard` / `normal(std)`.
- Insertion: picker of `after stem` and `after block k` for every block of the current tower (labelled with its group); a stored insertion the tower no longer has stays selected and listed as `(out of range)` — never moved silently; `validate()` names it.
- New branch: the documented first-experiment branch (`documentation/engram.md` Configuration example: `patch3x3_square`, 3 × 2²⁰ × 32, table normal std 1/√32, value zero, key standard, gate `key_value_dot`, storage `model_compute_dtype`, seed derived), inserted after the first free block, named `engram<k>` (first unused). All fields visible, nothing implied.
- Buttons: add / remove branch, add / remove feature set (a branch keeps ≥ 1; `validate()` also refuses 0), add / remove head (a set keeps ≥ 1).
- `BuildNewModelModel`: `engram` becomes computed from the drafts (nil when there are none); `load(_:)` / `init` build drafts from an architecture (full round trip, pinned by test); every existing path (Save as Preset, Build, preset matching) reads `architecture` as before.
- Views (one per file, bodies ≤ 20 lines, no `some View` helpers): `EngramBranchListView` (the Engram sections + Add button in the form), `EngramBranchSectionView`, `EngramBranchHeaderView`, `EngramInsertionPicker`, `EngramFeatureSetEditorView`, `EngramHeadRowView`, `EngramHashSeedField`, `EngramInitFieldsView`, `EngramTokenPicker` (generic enum picker).
- Diagram pane: scrolls both ways (an Engram column widens it).

## Decisions (made under "get it done"; owner may revisit)

- **D1** Two commands, `--model-structure` (text) and `--model-structure-html` (HTML); `--describe-model` stays JSON for tools.
- **D2** Exit codes 0 / 1 source refused / 2 usage / 3 output not written; `--overwrite` (not `--force`) because `--force` elsewhere means "replace regular files only" and so does this — named for what it does.
- **D3** `--out` must end `.html`.
- **D4** A non-`.json` existing file is a model file; a `.dcmsession` folder is not accepted (pass its `.safetensors`). `architecture.json` inside a session folder is a `VersionedArchitectureFile`, not a preset file: not accepted in this pass.
- **D5** Group boxes split at a mid-group Engram insertion; each part carries its own exact parameter count (new shared per-block-range formula).
- **D6** The layout uses fixed metrics (monospaced text, 13 pt lines); SwiftUI text shrinks to fit (`minimumScaleFactor`) as today, SVG text uses `textLength` only when an estimated line is wider than its box.
- **D7** Colors are semantic roles mapped once per renderer (`ArchitectureDiagramStyle` for SwiftUI, CSS variables for HTML); HTML body text in Apple Garamond (owner's preferred font, serif fallback), figures tabular.
- **D8** A new GUI branch starts from the engram.md first-experiment configuration with a derived seed.
- **D9** An invalid seed text keeps the last valid reading inside `architecture` while `validationError` disables Build and Save and hides the diagram.
- **D10** No change to file formats, `--describe-model` JSON, or any summary string (`architectureSummary` goldens unchanged).
- **D11** Group numbers in captions and the diagram's Engram title are 1-based, as the form's group headers; block indices stay 0-based (the file's `block_index`). (Codex review, phase 5.)
- **D12** Add Engram branch is disabled when no insertion point is free (every block and the stem taken), instead of adding a branch that could only share a point. (Codex review, phase 5.)
- **D13** The editor's numeric fields (head width, block index, stds) behave like every other number field on the screen (`TextField(value:format:)`): an unparseable edit keeps the last parsed value. Not changed in this pass; the screen-wide behavior is one decision for the owner.
- **D14** The insertion point is a point picker plus a block-index field (not a list of every block), so a deep tower never builds a huge picker.
- **D15** Phases 3 and 4 were committed together: one argument parser serves both commands.

## Review notes (Codex, per phase)

- Phase 1: projection markers ignored the final-block feature skip (fixed: per-block input widths, group split before a widened last block); Engram connectors could share a vertical segment (fixed: one lane per branch).
- Phase 2: long lines truncated without the full text (fixed: hover help on every line); refusal label colors and connector drawing moved to the style / layout (arrowheads now computed in the layout, shared with the SVG).
- Phase 3: a FIFO at the source path could block (fixed: only a regular file is a model file, anything else but a folder is refused); dispatch moved before the other pre-flights (a stray flag is this command's usage error); empty source refused; multi-line fact values keep their column.
- Phase 4: escaping now per Unicode scalar; `--overwrite` with nothing at the path uses the exclusive publish; the total line's padding is one shared metric. Not changed: `FileSafety.replaceRegularFile`'s documented race window between its last check and the rename (shared by every caller); a source swapped to a FIFO between the check and `ModelDescription`'s open.
- Phase 5: D11, D12, D13 above; render tests now check which head remains and that a removed draft's writes change nothing.

## Non-goals

- No new architecture fields, no format change, no change to what Engram can express.
- No editing of a model file's weights; no session-folder input.
- No JavaScript in the HTML (static page; nothing interactive).
- No layout engine beyond the fixed column scheme (no automatic graph layout).

## Phases (each builds and commits on its own)

### Phase 1 — Description and layout model (pure logic) — done

- `NetworkArchitecture`: `checkedGroupBlocksParameterCount(groupIndex:localBlocks:)` (used by `checkedParameterCountBreakdown`), `checkedEngramParameterCount(branch:)` (used by the aggregate), `groupBlockRanges` (expanded-block range per group).
- `Network/ArchitectureDescription.swift`, `Network/ArchitectureLayout.swift`.
- Tests (`DrewsChessMachineTests/ArchitectureDescriptionTests.swift`, `ArchitectureLayoutTests.swift`):
  - every preset: description total = `parameterCount`; Σ section counts = total; group lines equal today's diagram text (golden lines for `v4_5block_7x7`).
  - Engram: branch section after stem / after the last block of a group / mid-group (group split, Σ part counts = group count, part titles with block ranges); several feature sets (head rows with global head indices and bit fields equal `EngramHash.layout()`); gate `none` (no W_K line, no gate-input connector); derived seed shown `from-init-seed`; per-branch counts sum to `breakdown.engram`.
  - layout: no two boxes overlap; every connector endpoint lies on a box edge or add point; branch boxes in the right column, ordered, non-overlapping even when two add points are adjacent; size contains every frame; no Engram → width = trunk column width.
  - invalid architecture → `make(for:)` throws `validate()`'s error.
- Validation: build clean (no new warnings).

### Phase 2 — SwiftUI diagram from the layout — done

- Rewrite `ArchitectureDiagramView` over the layout; new `ArchitectureDiagramBoxView`, `ArchitectureDiagramConnectorsView`, `ArchitectureDiagramStyle`. Build New Model's diagram pane scrolls horizontally too.
- Tests (`ArchitectureDiagramRenderTests`): hosts the view for a plain preset and a two-branch Engram architecture; the hosted fitting size equals the layout size plus the Σ line; renders without trap.
- Validation: build; manual — About popover and Build New Model diagram for a preset look as before; an Engram preset shows the branch lane.

### Phase 3 — Text CLI `--model-structure` — done (one commit with phase 4: the argument parser serves both commands)

- `App/ModelStructureReport.swift`, `App/ModelStructureText.swift`, `App/ModelStructureCLI.swift` (argument parse shared with phase 4), dispatch in `DrewsChessMachineApp`, help text.
- Tests (`ModelStructureTextTests`, `ModelStructureArgumentsTests`): text for a preset (sections in order, counts, total line); Engram architecture (branch detail, head table); model-file facts from a `ModelDescription` of a real file the app writes (`SafetensorsModelIO.encode` via `ModelTestSetFixtures`); argument refusals (missing source, two sources, unknown token, `--out` with text, `--overwrite` without HTML, non-`.html` out, repeated flag); source resolution (model file vs preset vs JSON path).
- Validation: build; manual `--model-structure v4_5block_7x7`, `--model-structure <an Engram POC .safetensors>`.

### Phase 4 — HTML CLI `--model-structure-html` — done

- `App/ModelStructureHTML.swift` + the write path in `ModelStructureCLI`.
- Tests (`ModelStructureHTMLTests`, `ModelStructureHTMLWriteTests`): self-contained (no `src=`, no `<link`, no `<script`, no `http`), one `<svg>` with one `<rect>` per box and one `<polyline>` per connector, every section title present and escaped (`<`, `&`, `"`), light and dark variables present; write: new file created; existing file refused without `--overwrite` (exit-code mapping 3) and untouched; replaced with it; a folder at the path refused even with it.
- Validation: build; manual — open the page in Safari in light and dark mode.

### Phase 5 — GUI Engram editor — done

- Drafts, model wiring, views as in Design.
- Tests (`BuildNewModelEngramDraftTests`, `BuildNewModelEngramRenderTests`): load → architecture round trip for one- and multi-set branches (stated and derived seeds); add branch gives the documented configuration, unique name, valid; remove last branch → `engram == nil`; invalid seed text → `validationError` names it, `buildRequest == nil`; out-of-range insertion after removing a group is kept and named by `validationError`; add / remove feature set and head; render test hosting the screen with two branches, removing one (no trap, retained bindings write the orphan draft only).
- Validation: build; manual — build an Engram model in the GUI, `[ARCH]` line shows the resolved seed; save as preset, reload, same architecture.

### Phase 6 — Docs — done

- CLAUDE.md (Engram GUI editor; the two commands), `documentation/engram.md` (GUI, commands), CHANGELOG, this plan's status.

## Risks

- **Group split arithmetic.** A wrong part count would mislabel the diagram; mitigated by the one shared formula and the Σ-parts test on every preset and on width-staircase towers with the final-block feature skip.
- **SwiftUI layout drift.** Absolute placement relies on fixed metrics; text that does not fit shrinks rather than overflowing (same as today).
- **Draft binding lifetime.** Nested drafts (branch → set → head) repeat `BlockGroupDraft`'s rule; the render test removes rows under the live screen.
- **Large `BuildNewModelView` body.** Only one `EngramBranchListView` line is added to it.

## Validation (all phases)

- Every phase builds through drews-xcode-mcp with no new warnings.
- Tests are written per phase; the owner runs them (`DrewsChessMachine/EngramTests.xctestplan` gains the new classes).
- `architectureSummary` goldens and `--describe-model` output unchanged (no test edits needed).
