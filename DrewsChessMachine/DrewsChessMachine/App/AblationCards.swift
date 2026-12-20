import Foundation

/// A11's cards (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, phase
/// 10): one place for every lens on a unit or a puzzle.
///
/// Every field names its producer and shows either the producer's numbers or
/// "not available: <reason>" — never a blank, a zero or a guess. The numbers
/// come from the readers and functions the browser's own views use
/// (`AblationOverallStatsView.rows`, `AblationThemeTables.profile`,
/// `AblationUnitStatisticsModel.rows`, `AblationSimilarityModel.selection`,
/// `AblationPropagationModel.rows`, `AblationFilterIndex.changes`) and from
/// the insight products as their commands wrote them
/// (`AblationInsightProducts`), so a card summarizes a view and can never
/// disagree with it.
enum AblationCardField: Sendable, Equatable {
    case rows([AblationStatRow])
    /// The producer's file is still being read.
    case loading
    /// No producer output for this unit or puzzle, and why.
    case notAvailable(String)

    /// What a field without rows shows.
    var placeholder: String? {
        switch self {
        case .rows: return nil
        case .loading: return "reading…"
        case .notAvailable(let reason): return Self.notAvailableText(reason)
        }
    }

    static func notAvailableText(_ reason: String) -> String { "not available: \(reason)" }
}

/// One titled field of a card and the producer it comes from.
struct AblationCardSection: Sendable, Equatable, Identifiable {
    let title: String
    let producer: String
    let field: AblationCardField

    var id: String { title }

    /// The section as CSV rows (section, label, value), for export.
    var tableRows: [[String]] {
        switch field {
        case .rows(let rows): return rows.map { [title, $0.label, $0.value] }
        case .loading, .notAvailable: return [[title, "", field.placeholder ?? ""]]
        }
    }
}

/// What the cards read beyond the browser's own models: the run's model
/// (its identity places it in a lineage and names its products), the insight
/// products of that model and set, the lineage's other maps and their
/// indexes. Read once per browser, the first time a card opens.
struct AblationCardSources: Sendable {
    /// A source's value, or why there is none.
    enum Part<Value: Sendable>: Sendable {
        case value(Value)
        case notAvailable(String)

        var value: Value? {
            if case .value(let value) = self { return value }
            return nil
        }

        var reason: String? {
            if case .notAvailable(let reason) = self { return reason }
            return nil
        }
    }

    /// Another map's index of the same model and set (its passes break and fix
    /// the same puzzles), or why it could not be read.
    struct MemberIndex: Sendable {
        let member: AblationRunLineage.Member
        let index: Part<AblationFilterIndex>
    }

    let model: Part<AblationRunModel>
    let products: Part<AblationInsightProducts>
    let lineage: Part<AblationRunLineage>
    /// The run's puzzles (`puzzles.json`), readable without the solved bits.
    let puzzles: Part<[AblationRunFolder.IndexedPuzzle]>
    /// The run's index (puzzles and solved bits): the breaking units.
    let index: Part<AblationFilterIndex>
    let memberIndexes: [MemberIndex]
    /// The run's puzzles by the position the network reads
    /// (`PositionMatch`): the microscope's way back to a puzzle's card. A
    /// puzzle whose FEN does not parse is left out; two puzzles of one
    /// position are both listed.
    let puzzlesByPosition: [PositionMatch: [Int]]

    /// What the encoder reads of a position (board, side, castling, en
    /// passant, and the halfmove clock, plane 17): two puzzles equal here are
    /// one input to the network.
    struct PositionMatch: Hashable, Sendable {
        let position: PositionKey
        let halfmoveClock: Int

        init(_ state: GameState) {
            position = PositionKey(from: state)
            halfmoveClock = state.halfmoveClock
        }
    }

    /// The puzzle at `index`, or nil outside the run.
    func puzzle(_ index: Int) -> AblationRunFolder.IndexedPuzzle? {
        guard let puzzles = puzzles.value, puzzles.indices.contains(index), puzzles[index].index == index else { return nil }
        return puzzles[index]
    }

    /// Reads every source of `run`. `index` is the browser's already-loaded
    /// index when there is one (read here otherwise). Synchronous file work:
    /// call off the main actor.
    static func load(run: AblationRun, index loadedIndex: AblationFilterIndex?, insightRoot: URL) -> AblationCardSources {
        let index: Part<AblationFilterIndex>
        if let loadedIndex {
            index = .value(loadedIndex)
        } else {
            do {
                index = .value(try AblationFilterIndex.load(runFolder: run.folder))
            } catch {
                index = .notAvailable(error.localizedDescription)
            }
        }
        let puzzles = readPuzzles(run: run, index: index)
        var byPosition: [PositionMatch: [Int]] = [:]
        for puzzle in puzzles.value ?? [] {
            do {
                byPosition[PositionMatch(try FENParser.parse(puzzle.fen)), default: []].append(puzzle.index)
            } catch {
                continue
            }
        }
        let modelRead: Part<AblationRunModel>
        do {
            modelRead = .value(try AblationRunModel.read(runFolder: run.folder))
        } catch {
            modelRead = .notAvailable("the run's model cannot be identified (\(error.localizedDescription))")
        }
        let products = discoverProducts(run: run, model: modelRead, insightRoot: insightRoot)
        guard let model = modelRead.value else {
            return AblationCardSources(model: modelRead, products: products, lineage: .notAvailable(modelRead.reason ?? ""),
                                       puzzles: puzzles, index: index, memberIndexes: [], puzzlesByPosition: byPosition)
        }
        guard model.lineageRunID != nil else {
            return AblationCardSources(model: modelRead, products: products,
                                       lineage: .notAvailable("the run's model file records no lineage"), puzzles: puzzles,
                                       index: index, memberIndexes: [], puzzlesByPosition: byPosition)
        }
        let lineage = AblationRunLineage.load(runFolder: run.folder, model: model)
        let members = run.manifest.set.fingerprintSHA256.map { lineage.sameModel(setFingerprintSHA256: $0) } ?? []
        let memberIndexes = members.map { member in
            do {
                return MemberIndex(member: member, index: .value(try AblationFilterIndex.load(runFolder: member.folder)))
            } catch {
                return MemberIndex(member: member, index: .notAvailable(error.localizedDescription))
            }
        }
        return AblationCardSources(model: modelRead, products: products, lineage: .value(lineage), puzzles: puzzles, index: index,
                                   memberIndexes: memberIndexes, puzzlesByPosition: byPosition)
    }

    /// The run's puzzles: the index's when it loaded, else `puzzles.json`
    /// itself (a run without solved bits still has its puzzles), refused
    /// unless it is the run's set (`StoredRun.requireSameSet`: id, set and
    /// breakdown fingerprints, count), as the index loader refuses it — a
    /// card must never put another set's puzzle beside this set's rows.
    private static func readPuzzles(run: AblationRun, index: Part<AblationFilterIndex>) -> Part<[AblationRunFolder.IndexedPuzzle]> {
        if let index = index.value { return .value(index.puzzles) }
        do {
            let puzzles = try AblationRunFolder.PuzzleIndex.read(at: AblationRunFolder.puzzlesURL(run.folder))
            let stored = try AblationRunFolder.readStoredRun(run.folder)
            // The breakdown fingerprint of the rows read, as the index loader
            // computes it (`AblationFilterIndex.load`), never the file's own
            // claim: rows of another breakdown under this header are refused.
            let breakdown = puzzles.puzzles.map { AblationSummary.Puzzle(category: $0.category, rating: $0.rating, tags: $0.tags) }
            _ = try stored.requireSameSet(AblationRunFolder.SetIdentity(
                id: puzzles.setID, fingerprintSHA256: puzzles.setFingerprintSHA256, puzzles: puzzles.puzzles.count,
                breakdownFingerprintSHA256: AblationRunFolder.breakdownFingerprint(breakdown)))
            return .value(puzzles.puzzles)
        } catch {
            return .notAvailable("the run's puzzles cannot be read (\(error.localizedDescription))")
        }
    }

    /// The run's products: named by the model file's SHA-256 — the file's
    /// own when it is identified, else the one a schema-2 manifest records
    /// (the products can still be found; the trainer step, which names the
    /// probe record, is then unknown).
    private static func discoverProducts(run: AblationRun, model: Part<AblationRunModel>,
                                         insightRoot: URL) -> Part<AblationInsightProducts> {
        guard let fingerprint = run.manifest.set.fingerprintSHA256 else {
            return .notAvailable("the run's manifest records no set fingerprint")
        }
        let fileSHA256: String
        let trainerStep: Int?
        if let model = model.value {
            fileSHA256 = model.fileSHA256
            trainerStep = model.trainerStep
        } else if let recorded = run.manifest.modelFileSHA256 {
            fileSHA256 = recorded
            trainerStep = nil
        } else {
            return .notAvailable(model.reason ?? "the run's model cannot be identified")
        }
        let subject = AblationInsightProducts.Subject(
            modelFileSHA256: fileSHA256, modelID: run.manifest.modelID, trainerStep: trainerStep,
            setID: run.manifest.set.id, setFingerprintSHA256: fingerprint, puzzles: run.manifest.set.puzzles)
        return .value(AblationInsightProducts.discover(root: insightRoot, subject: subject))
    }
}

// MARK: - Shared formatting

enum AblationCardFormat {
    static func wdl(_ values: ArraySlice<Float>) -> String {
        guard values.count == 3 else { return "—" }
        let v = Array(values)
        return String(format: "W %.3f · D %.3f · L %.3f", v[0], v[1], v[2])
    }

    static func wdl(_ values: [Double]) -> String {
        guard values.count == 3 else { return "—" }
        return String(format: "W %.3f · D %.3f · L %.3f", values[0], values[1], values[2])
    }

    static func step(_ step: Int?) -> String {
        guard let step else { return "unrecorded step" }
        return "step " + step.formatted(.number.grouping(.automatic))
    }

    /// A policy index of `state`'s side to move as UCI, or the raw index
    /// when no legal move has it.
    static func move(policyIndex: Int, in state: GameState) -> String {
        PolicyEncoding.decode(channel: policyIndex / 64, row: policyIndex % 64 / 8, col: policyIndex % 8, state: state)?.uci
            ?? "policy cell \(policyIndex) (no legal move)"
    }
}

// MARK: - Unit card

/// The unit card: what removing the unit does (both methods, R1), what it
/// is (R7, A5, A3), what it is like (R2), what it changes downstream (R8)
/// and its cost at the lineage's other checkpoints.
struct AblationUnitCard: Sendable, Equatable {
    /// What the browser's models hold for the unit's site and method when the
    /// card is built.
    enum SimilarityInput: Sendable {
        case loading
        /// The file and the detail view's mode (residualized or raw r).
        case loaded(AblationSimilarity.File, residualized: Bool)
        case failed(String)
    }

    let title: String
    let sections: [AblationCardSection]
    /// The heading of `siteSections`.
    let siteTitle: String
    /// What the unit's site is as a representation, beside what the unit
    /// does: the lens at its block (A4) and its similarity to other sites and
    /// checkpoints (A8). A group of its own because these describe the site
    /// (and the channel's partner in another model), not the unit's removal
    /// or its readout weights.
    let siteSections: [AblationCardSection]

    /// Every field, for the card's exports (S2).
    var exportContent: AblationCardExportContent {
        AblationCardExportContent(title: title, sections: sections + siteSections)
    }

    /// Neighbours shown on the card (the detail lists `neighbourCount`).
    static let neighbourCount = 5
    /// Downstream sites shown, largest relative change first.
    static let propagationCount = 6
    /// Probes shown, most selective first.
    static let probeCount = 6

    static func make(run: AblationRun, pass: AblationRun.Pass,
                     statistics: AblationUnitStatisticsModel.SiteFile<AblationSiteStatistics>,
                     quiet: AblationUnitStatisticsModel.SiteFile<ActivationQuietMatches.File>,
                     similarity: SimilarityInput, propagation: AblationPropagationModel.State,
                     sources: AblationCardSources?) -> AblationUnitCard {
        let probes: AblationCardField
        let history: AblationCardField
        let lens: AblationCardField
        let representation: AblationCardField
        if let sources {
            probes = probesField(pass: pass, products: sources.products)
            history = historyField(pass: pass, lineage: sources.lineage)
            lens = lensAtBlockField(site: pass.site, products: sources.products)
            representation = representationSimilarityField(site: pass.site, channel: pass.index, products: sources.products)
        } else {
            probes = .loading
            history = .loading
            lens = .loading
            representation = .loading
        }
        return AblationUnitCard(title: "\(pass.unit) · unit card", sections: [
            AblationCardSection(title: "Ablation", producer: "units.jsonl (--ablation-map)", field: ablationField(run: run, pass: pass)),
            AblationCardSection(title: "Themes (R1)", producer: "breakdowns.jsonl", field: themesField(run: run, pass: pass)),
            AblationCardSection(title: "Statistics (R7)", producer: "analysis/stats", field: statisticsField(statistics, pass: pass)),
            AblationCardSection(title: "Feature card (A5)", producer: "analysis/stats quiet matches", field: featureField(quiet, pass: pass)),
            AblationCardSection(title: "Similar units (R2)", producer: "similarity/<method>.bin",
                                field: similarityField(similarity, run: run, pass: pass)),
            AblationCardSection(title: "Propagation (R8)", producer: "analysis/propagation",
                                field: propagationField(propagation, pass: pass)),
            AblationCardSection(title: "Concept probes (A3)", producer: "Insight/concept-probes", field: probes),
            AblationCardSection(title: "Cost at other checkpoints", producer: "maps of the same lineage", field: history),
        ], siteTitle: "\(pass.site) as a representation", siteSections: [
            AblationCardSection(title: "Lens at its block (A4)", producer: "Insight logit lens", field: lens),
            AblationCardSection(title: "Representation similarity (A8)",
                                producer: "Insight/\(RepresentationSimilarityReports.folderName)", field: representation),
        ])
    }

    /// The card of a pass the run does not hold.
    static func missing(passID: String) -> AblationUnitCard {
        AblationUnitCard(title: "\(passID) · unit card", sections: [AblationCardSection(
            title: "Ablation", producer: "units.jsonl", field: .notAvailable("the run has no pass \(passID)"))],
            siteTitle: "", siteSections: [])
    }

    /// The card of `pass` while the browser's unit models still describe
    /// another selection: their fields read as loading.
    static func awaitingSelection(run: AblationRun, pass: AblationRun.Pass, sources: AblationCardSources?) -> AblationUnitCard {
        make(run: run, pass: pass, statistics: .loading, quiet: .loading, similarity: .loading, propagation: .loading,
             sources: sources)
    }

    /// Both methods' overall rows (`AblationOverallStatsView.rows`), the
    /// selected method first.
    static func ablationField(run: AblationRun, pass: AblationRun.Pass) -> AblationCardField {
        var rows: [AblationStatRow] = []
        for method in [pass.method] + run.manifest.methods.filter({ $0 != pass.method }) {
            guard let other = run.passes.first(where: { $0.unit == pass.unit && $0.method == method }) else {
                rows.append(AblationStatRow(label: method, value: AblationCardField.notAvailableText("the run has no \(method) pass of \(pass.unit)")))
                continue
            }
            rows += AblationOverallStatsView.rows(other).map { AblationStatRow(label: "\(method) · \($0.label)", value: $0.value) }
        }
        return .rows(rows)
    }

    /// The pass's specialist themes from its theme profile
    /// (`AblationThemeTables.profile`), largest contrast first.
    static func themesField(run: AblationRun, pass: AblationRun.Pass) -> AblationCardField {
        guard let breakdown = run.breakdowns[pass.id] else {
            return .notAvailable("breakdowns.jsonl holds no breakdown of \(pass.id)")
        }
        guard let contrasts = breakdown.contrasts else {
            return .notAvailable("the run's summaries predate theme contrasts (rebuild them with --resume --ablation-summaries-only)")
        }
        let profile = AblationThemeTables.profile(cells: breakdown.cells, contrasts: contrasts)
        let specialists = profile.filter(\.isSpecialist)
            .sorted { abs($0.contrast?.contrast ?? 0) > abs($1.contrast?.contrast ?? 0) }
        var rows = [AblationStatRow(label: "Themes profiled", value: "\(profile.count) with at least \(AblationSummary.minimumCellPuzzles) puzzles; \(specialists.count) specialist")]
        rows += specialists.map { row in
            AblationStatRow(label: row.theme.label, value: "lost \(row.lost) / gained \(row.gained) of \(row.puzzles); contrast "
                + "\(AblationBrowserFormat.points(row.contrast?.contrast ?? 0)) pts, q \(row.contrast.map { AblationBrowserFormat.p($0.q) } ?? "—")")
        }
        return .rows(rows)
    }

    static func statisticsField(_ statistics: AblationUnitStatisticsModel.SiteFile<AblationSiteStatistics>,
                                pass: AblationRun.Pass) -> AblationCardField {
        switch statistics {
        case .loading: return .loading
        case .absent(let reason), .failed(let reason): return .notAvailable(reason)
        case .loaded(let file):
            // The browser's unit models still hold the previous selection's
            // site until they read this one's: never its numbers.
            guard file.site == pass.site else { return .loading }
            guard let unit = pass.index, file.summaries.indices.contains(unit) else {
                return .notAvailable("\(pass.unit) is a whole site, a group or a spatial cut: statistics are per unit")
            }
            return .rows(AblationUnitStatisticsModel.rows(file, unit: unit))
        }
    }

    static func featureField(_ quiet: AblationUnitStatisticsModel.SiteFile<ActivationQuietMatches.File>,
                             pass: AblationRun.Pass) -> AblationCardField {
        switch quiet {
        case .loading: return .loading
        case .absent(let reason), .failed(let reason): return .notAvailable(reason)
        case .loaded(let file):
            guard file.site == pass.site else { return .loading }
            guard let unit = pass.index else { return .notAvailable("\(pass.unit) is not a single channel: cards are per channel") }
            let cards = AblationUnitStatisticsModel.cards(in: file, unit: unit)
            guard let first = cards.first else { return .notAvailable("the site's quiet-match file holds no card of channel \(unit)") }
            return .rows([
                AblationStatRow(label: "Top boards", value: "\(cards.count) (the detail's feature card steps through them)"),
                AblationStatRow(label: "Strongest", value: String(format: "%@ activation %+.3f, game %@", first.top.algebraic,
                                                                  first.top.activation, first.top.game)),
                AblationStatRow(label: "Its quiet match", value: AblationUnitStatisticsModel.matchNote(first)),
            ])
        }
    }

    static func similarityField(_ similarity: SimilarityInput, run: AblationRun, pass: AblationRun.Pass) -> AblationCardField {
        switch similarity {
        case .loading: return .loading
        case .failed(let reason): return .notAvailable(reason)
        case .loaded(let file, let residualized):
            let selection = AblationSimilarityModel.selection(unit: pass.unit, in: file, method: pass.method, run: run,
                                                              residualized: residualized, limit: neighbourCount)
            guard !selection.neighbours.isEmpty else {
                return .notAvailable(selection.note ?? "\(pass.unit) has no defined neighbour")
            }
            // `percentile` is already 0…100 (`AblationSimilarity.percentile`),
            // shown as the detail view shows it.
            var rows = selection.neighbours.map { row in
                AblationStatRow(label: row.unit, value: String(format: "%@ r %+.3f, percentile %.1f%%", residualized ? "residualized" : "raw",
                                                               row.r, row.percentile)
                    + (row.profileR.map { String(format: ", tag-profile r %+.2f", $0) } ?? ""))
            }
            if let note = selection.note { rows.insert(AblationStatRow(label: "Note", value: note), at: 0) }
            return .rows(rows)
        }
    }

    /// The downstream sites the pass changes most (relative L2), with how many
    /// of each site's units changed above twice their floor
    /// (`AblationPropagationModel.rows`, the heat map's rows).
    static func propagationField(_ propagation: AblationPropagationModel.State, pass: AblationRun.Pass) -> AblationCardField {
        switch propagation {
        case .loading: return .loading
        case .absent(let reason), .failed(let reason): return .notAvailable(reason)
        case .loaded(let files):
            guard let file = files[pass.site],
                  let index = file.header.passes.firstIndex(where: { $0.unit == pass.unit && $0.method == pass.method }) else {
                return .notAvailable("no propagation recorded for \(pass.unit) · \(pass.method)")
            }
            let heat = AblationPropagationModel.rows(file, pass: index)
            guard !heat.isEmpty else { return .notAvailable("nothing is downstream of \(pass.site)") }
            let ranked = heat.indices.sorted {
                (file.relativeL2(pass: index, tap: $0) ?? -1) > (file.relativeL2(pass: index, tap: $1) ?? -1)
            }
            return .rows(ranked.prefix(propagationCount).map { tap in
                let row = heat[tap]
                let changed = row.magnitudes.filter { $0 > 0 }.count
                return AblationStatRow(label: row.site, value: "\(row.label.dropFirst(row.site.count + 2)); \(changed) of "
                    + "\(row.magnitudes.count) units changed above twice their floor")
            })
        }
    }

    /// The site's most selective probes and this unit's weight in each
    /// (a weight in a fitted readout, not "the unit that carries the
    /// concept").
    static func probesField(pass: AblationRun.Pass, products: AblationCardSources.Part<AblationInsightProducts>) -> AblationCardField {
        guard let products = products.value else { return .notAvailable(products.reason ?? "") }
        guard let located = products.conceptProbes.located else {
            if case .notAvailable(let reason) = products.conceptProbes { return .notAvailable(reason) }
            return .notAvailable("")
        }
        guard let site = located.value.site(pass.site) else {
            return .notAvailable("the probes (\(located.provenance)) cover no site \(pass.site)")
        }
        guard let unit = pass.index, (0..<site.units).contains(unit) else {
            return .notAvailable("probe weights are per unit; \(pass.unit) is a whole site, a group or a spatial cut")
        }
        let probes = site.probes.sorted {
            ($0.selectivity ?? -.infinity, $1.label) > ($1.selectivity ?? -.infinity, $0.label)
        }
        var rows = [AblationStatRow(label: "Source", value: located.provenance + "; " + probeReadingNote)]
        if located.value.manifest.readbackDifferenceAllowed.contains(pass.site) {
            rows.append(AblationStatRow(label: "Readback", value: "\(pass.site)'s F3 readback network differed from production beyond "
                + "the tolerance (allowed by name): the probes read the site as computed, while that network's outputs moved"))
        }
        let inputSite = AblationSiteID.inputPlanes.description
        let inputProbes = pass.site == inputSite ? nil : located.value.site(inputSite)
        rows += probes.prefix(probeCount).map { probe in
            let magnitude = abs(probe.weights[unit])
            let rank = probe.weights.filter { abs($0) > magnitude }.count + 1
            let metric = probe.binary ? "AUROC" : "R²"
            let control = (probe.binary ? probe.control.auroc : probe.control.r2).map { String(format: "%.3f", $0) } ?? "undefined"
            let selectivity = probe.selectivity.map { String(format: "%+.3f", $0) + (probe.controlIsLabel ? ", 0 by construction" : "") }
                ?? "undefined (a metric of the label or its control is undefined on the test fold)"
            let scores = probeScores(probe.test, binary: probe.binary)
            let inputOnly = inputOnlyScore(label: probe.label, site: pass.site, inputProbes: inputProbes)
            let weight = String(format: "%+.4g", probe.weights[unit])
            return AblationStatRow(label: probe.label, value: "test \(scores) (control \(metric) \(control), selectivity "
                + "\(selectivity); \(inputOnly)); weight of \(pass.unit) \(weight), rank \(rank) of \(site.units) by |w|")
        }
        return .rows(rows)
    }

    /// How the probe rows read: the controls the plan reports beside every
    /// probe (A3) and the one the card cannot place.
    static let probeReadingNote = "test-fold metrics of a ridge readout; control = the same probe on the control task "
        + "(labels shuffled within their groups), selectivity = score − control; input-only = the same label probed "
        + "from the input planes (a site that merely matches it adds nothing). The random-network control is the "
        + "untrained twin's own --concept-probes run, a product of another model file that no file records as this "
        + "model's twin, so the card does not show it"

    /// A probe's test-fold metrics: AUROC and average precision with the
    /// label's prevalence (binary), R² and mean absolute error (continuous);
    /// an undefined metric says so.
    static func probeScores(_ metrics: ConceptProbe.Metrics, binary: Bool) -> String {
        func format(_ value: Double?) -> String { value.map { String(format: "%.3f", $0) } ?? "undefined" }
        guard binary else { return "R² \(format(metrics.r2)), MAE \(String(format: "%.3f", metrics.meanAbsoluteError))" }
        return "AUROC \(format(metrics.auroc)), AP \(format(metrics.averagePrecision)) at prevalence \(format(metrics.prevalence))"
    }

    /// The input-only probe's headline score for `label` (the plan's
    /// input-only control), or why there is none.
    static func inputOnlyScore(label: String, site: String, inputProbes: ConceptProbeProduct.Site?) -> String {
        guard site != AblationSiteID.inputPlanes.description else { return "this site is the input-only probe" }
        guard let inputProbes else { return "input-only: the probes hold no input site" }
        guard let probe = inputProbes.probes.first(where: { $0.label == label }) else {
            return "input-only: the input site has no \(label) probe"
        }
        return "input-only \(probe.binary ? "AUROC" : "R²") " + (probe.score.map { String(format: "%.3f", $0) } ?? "undefined")
    }

    /// The same unit's pass of the same method in the lineage's maps at other
    /// checkpoints.
    static func historyField(pass: AblationRun.Pass, lineage: AblationCardSources.Part<AblationRunLineage>) -> AblationCardField {
        guard let lineage = lineage.value else { return .notAvailable(lineage.reason ?? "") }
        let others = lineage.otherCheckpoints
        guard !others.isEmpty else {
            let same = lineage.members.map { "\($0.folder.lastPathComponent) (\(AblationCardFormat.step($0.model.trainerStep)))" }
            return .notAvailable("no map of lineage \(lineage.model.lineageRunID ?? "?") at another checkpoint"
                + (same.isEmpty ? "" : "; maps at this checkpoint: \(same.joined(separator: ", "))"))
        }
        var rows = others.map { member in
            let label = "\(AblationCardFormat.step(member.model.trainerStep)) · \(member.setID) (\(member.puzzles)) · \(member.folder.lastPathComponent)"
            guard let other = member.pass(unit: pass.unit, method: pass.method) else {
                return AblationStatRow(label: label, value: AblationCardField.notAvailableText("the map has no \(pass.unit) \(pass.method) pass"))
            }
            return AblationStatRow(label: label, value: "Δ solved \(AblationBrowserFormat.signed(other.deltaSolved)) (lost \(other.lost) / "
                + "gained \(other.gained), McNemar p \(AblationBrowserFormat.p(other.mcnemarP))), Δ mean NLL "
                + String(format: "%+.4f", other.meanDeltaNLL))
        }
        if !lineage.notes.isEmpty {
            rows.append(AblationStatRow(label: "Folders not placed", value: "\(lineage.notes.count) beside the run (first: \(lineage.notes[0]))"))
        }
        return .rows(rows)
    }
}

// MARK: - Puzzle card

/// The puzzle card: the puzzle, the model's moves on it (F2), its saliency
/// (A6), the lens by depth (A4), the units whose removal breaks or fixes it
/// (every loaded map of the model on the set), its checkpoint history (A1)
/// and the value head's view (A7).
struct AblationPuzzleCard: Sendable, Equatable {
    /// One saliency method's map by board square (`GameState.board` order).
    struct SaliencyMap: Sendable, Equatable, Identifiable {
        let method: String
        let values: [Double?]
        var id: String { method }
    }

    let title: String
    /// The puzzle's FEN (the microscope starts from it), or nil when the run
    /// has no such puzzle.
    let fen: String?
    /// The puzzle's position, or nil with the reason in `sections`.
    let board: [Piece?]?
    let saliency: [SaliencyMap]
    /// The right move's rank at every checkpoint of the history (255 = 255 or
    /// worse), and their trainer steps.
    let historyRanks: [UInt8]
    let historySteps: [Int]
    let sections: [AblationCardSection]

    /// Breaking units named per map and method before "…".
    static let unitsListed = 12

    static func make(run: AblationRun, puzzle: Int, sources: AblationCardSources) -> AblationPuzzleCard {
        guard let entry = sources.puzzle(puzzle) else {
            let reason = sources.puzzles.reason ?? "the run has no puzzle \(puzzle)"
            return AblationPuzzleCard(title: "Puzzle \(puzzle) · puzzle card", fen: nil, board: nil, saliency: [], historyRanks: [],
                                      historySteps: [], sections: [AblationCardSection(title: "Puzzle", producer: "puzzles.json",
                                                                                       field: .notAvailable(reason))])
        }
        let state: GameState?
        let stateFailure: String?
        do {
            state = try FENParser.parse(entry.fen)
            stateFailure = nil
        } catch {
            state = nil
            stateFailure = "FEN \(entry.fen) does not parse: \(error.localizedDescription)"
        }
        let products = sources.products
        let saliency = saliencyMaps(puzzle: puzzle, products: products)
        let history = historyLine(entry: entry, products: products)
        return AblationPuzzleCard(
            title: "\(entry.name) · puzzle card", fen: entry.fen, board: state?.board, saliency: saliency.maps,
            historyRanks: history.ranks, historySteps: history.steps,
            sections: [
                AblationCardSection(title: "Puzzle", producer: "puzzles.json", field: puzzleField(entry, failure: stateFailure)),
                AblationCardSection(title: "Moves (F2)", producer: "Insight probe record",
                                    field: movesField(puzzle: puzzle, state: state, products: products)),
                AblationCardSection(title: "Saliency (A6)", producer: "Insight saliency", field: saliency.field),
                AblationCardSection(title: "Lens by depth (A4)", producer: "Insight logit lens",
                                    field: lensField(puzzle: puzzle, products: products)),
                AblationCardSection(title: "Units whose removal breaks it", producer: "index/solved.bits of every loaded map",
                                    field: breakingField(puzzle: puzzle, run: run, sources: sources)),
                AblationCardSection(title: "Checkpoint history (A1)", producer: "Insight checkpoint history", field: history.field),
                AblationCardSection(title: "Value head (A7)", producer: "Insight head agreement",
                                    field: valueHeadField(puzzle: puzzle, products: products)),
            ])
    }

    static func puzzleField(_ entry: AblationRunFolder.IndexedPuzzle, failure: String?) -> AblationCardField {
        var rows = [
            AblationStatRow(label: "Puzzle", value: "\(entry.id.map { "lichess \($0)" } ?? "no Lichess id") · index \(entry.index)"),
            AblationStatRow(label: "Category · rating", value: "\(AblationBrowserModel.categoryLabel(entry.category)) · "
                + (entry.rating.map(String.init) ?? "unrated")),
            AblationStatRow(label: "Tags", value: entry.tags.isEmpty ? "none" : entry.tags.joined(separator: ", ")),
            AblationStatRow(label: "Right move(s)", value: entry.accepted.joined(separator: " ")),
            AblationStatRow(label: "FEN", value: entry.fen),
        ]
        if let failure { rows.append(AblationStatRow(label: "Board", value: AblationCardField.notAvailableText(failure))) }
        return .rows(rows)
    }

    static func movesField(puzzle: Int, state: GameState?,
                           products: AblationCardSources.Part<AblationInsightProducts>) -> AblationCardField {
        guard let products = products.value else { return .notAvailable(products.reason ?? "") }
        guard let located = products.probeRecord.located else {
            if case .notAvailable(let reason) = products.probeRecord {
                return .notAvailable(reason + "; the puzzle board's live pass gives the top moves")
            }
            return .notAvailable("")
        }
        let record = located.value.record
        guard record.rank.indices.contains(puzzle), let top = record.topMoves?[puzzle] else {
            return .notAvailable("the record (\(located.provenance)) has no row \(puzzle)")
        }
        guard let state else { return .notAvailable("the puzzle's FEN does not parse, so its moves cannot be named") }
        let moves = zip(top.policyIndices, top.probabilities).map { index, probability in
            "\(AblationCardFormat.move(policyIndex: Int(index), in: state)) \(String(format: "%.1f%%", probability * 100))"
        }
        var rows = [
            AblationStatRow(label: "Source", value: located.provenance),
            AblationStatRow(label: "Right move's rank", value: "\(record.rank[puzzle])\(record.solved[puzzle] == 1 ? " (solved)" : "")"
                + String(format: ", NLL %.3f", record.nll[puzzle])),
            AblationStatRow(label: "Played (top 1)", value: moves.first ?? "—"),
            AblationStatRow(label: "Top 5", value: moves.joined(separator: ", ")),
            AblationStatRow(label: "Value (side to move)",
                            value: AblationCardFormat.wdl(record.value[(puzzle * record.classes)..<((puzzle + 1) * record.classes)])),
        ]
        if let rivals = record.rival, let margins = record.margin {
            let rival = rivals[puzzle] == AblationPassRecord.noPolicyIndex ? "none"
                : AblationCardFormat.move(policyIndex: Int(rivals[puzzle]), in: state)
            rows.append(AblationStatRow(label: "Margin vs rival", value: margins[puzzle].isNaN
                ? "undefined (every legal move accepted, or none legal)" : String(format: "%+.3f against %@", margins[puzzle], rival)))
        }
        return .rows(rows)
    }

    /// The saliency run's maps of the puzzle and its summary rows: from the
    /// missed-puzzle run or the solved-puzzle run, whichever measured it
    /// (their puzzles are disjoint, so at most one does).
    static func saliencyMaps(puzzle: Int, products: AblationCardSources.Part<AblationInsightProducts>)
        -> (maps: [SaliencyMap], field: AblationCardField) {
        guard let products = products.value else { return ([], .notAvailable(products.reason ?? "")) }
        var reasons: [String] = []
        var found: (located: AblationInsightProducts.Located<SaliencyProduct>, line: SaliencyProduct.Line)?
        for lookup in [products.saliency, products.solvedSaliency] {
            switch lookup {
            case .found(let located):
                if let line = located.value.lines[puzzle] {
                    found = (located, line)
                } else {
                    reasons.append("the saliency run (\(located.provenance)) measured \(located.value.manifest.puzzles) "
                        + "\(located.value.manifest.selection.rawValue) puzzles with a margin, drawn by seed; not this one")
                }
            case .notAvailable(let reason):
                reasons.append(reason)
            }
            if found != nil { break }
        }
        guard let (located, line) = found else { return ([], .notAvailable(reasons.joined(separator: "; "))) }
        let maps = line.trained
        let statuses = Dictionary(grouping: maps.editStatus, by: \.rawValue).mapValues(\.count)
        let rows = [
            AblationStatRow(label: "Source", value: located.provenance),
            AblationStatRow(label: "Target", value: "frozen margin logsumexp(z) over every legal accepted move against the rival "
                + "\(line.rival) (production " + String(format: "%+.3f)", line.productionFrozenMargin)),
            AblationStatRow(label: "Solution move", value: line.solution.map { "\($0) (the accepted move with the largest logit; the maps' alignment)" }
                ?? "not recorded"),
            AblationStatRow(label: "Baselines", value: String(format: "edits %+.3f, occlusion %+.3f", maps.editBaseline, maps.occlusionBaseline)),
            AblationStatRow(label: "Edit statuses", value: statuses.keys.sorted().map { "\($0) \(statuses[$0] ?? 0)" }.joined(separator: ", ")),
            AblationStatRow(label: "Whole-board planes", value: String(format: "%+.4f (gradient × input on broadcast and constant planes)", maps.wholeBoard)
                + (located.value.manifest.trunkOnly ? "; trunk only (Engram path not differentiated)" : "")),
            AblationStatRow(label: "Reading", value: "positive = the square supports the solution against the rival"),
        ]
        return ([SaliencyMap(method: "edits", values: maps.edits), SaliencyMap(method: "occlusion", values: maps.occlusion),
                 SaliencyMap(method: "gradient × input", values: maps.gradientTimesInput)], .rows(rows))
    }

    static func lensField(puzzle: Int, products: AblationCardSources.Part<AblationInsightProducts>) -> AblationCardField {
        guard let products = products.value else { return .notAvailable(products.reason ?? "") }
        guard let located = products.logitLens.located else {
            if case .notAvailable(let reason) = products.logitLens { return .notAvailable(reason) }
            return .notAvailable("")
        }
        guard let depths = located.value.depths(puzzle: puzzle) else {
            return .notAvailable("the lens records (\(located.provenance)) have no row \(puzzle)")
        }
        var rows = [AblationStatRow(label: "Source", value: located.provenance + "; rank of the right move, 1 = the lens plays it")]
        rows += depths.blocks.map { depth in
            AblationStatRow(label: "block \(depth.block)", value: "raw \(depth.rawRank.map(String.init) ?? "not built") · tuned "
                + (depth.tunedRank.map(String.init) ?? "not built"))
        }
        rows.append(AblationStatRow(label: "Production", value: "\(depths.production)"))
        return .rows(rows)
    }

    /// Per loaded map of the model on the set and per method: the units whose
    /// removal loses the puzzle, then those whose removal solves it.
    static func breakingField(puzzle: Int, run: AblationRun, sources: AblationCardSources) -> AblationCardField {
        // Each map's index stands alone: the open map's missing bits never
        // hide a readable sibling's rows.
        var maps: [(name: String, passes: [AblationRun.Pass], index: AblationCardSources.Part<AblationFilterIndex>)] = [
            (run.folder.lastPathComponent, run.passes, sources.index)]
        maps += sources.memberIndexes.map { ($0.member.folder.lastPathComponent, $0.member.passes, $0.index) }
        var rows: [AblationStatRow] = []
        for map in maps {
            guard let mapIndex = map.index.value else {
                rows.append(AblationStatRow(label: map.name, value: AblationCardField.notAvailableText(map.index.reason ?? "")))
                continue
            }
            for method in Set(map.passes.map(\.method)).sorted() {
                do {
                    let changes = try mapIndex.changes(puzzle: puzzle, passes: AblationRun.filterPasses(map.passes, method: method))
                    rows.append(AblationStatRow(label: "\(map.name) · \(method)", value: "breaks: \(list(changes.lost)); fixes: \(list(changes.gained))"))
                } catch {
                    rows.append(AblationStatRow(label: "\(map.name) · \(method)", value: AblationCardField.notAvailableText(error.localizedDescription)))
                }
            }
        }
        if let lineageReason = sources.lineage.reason {
            rows.append(AblationStatRow(label: "Other maps", value: AblationCardField.notAvailableText(lineageReason)))
        }
        return .rows(rows)
    }

    private static func list(_ passes: [AblationFilterPass]) -> String {
        guard !passes.isEmpty else { return "none" }
        let named = passes.prefix(unitsListed).map(\.unit).joined(separator: ", ")
        return "\(passes.count) (\(named)\(passes.count > unitsListed ? ", …" : ""))"
    }

    static func historyLine(entry: AblationRunFolder.IndexedPuzzle, products: AblationCardSources.Part<AblationInsightProducts>)
        -> (ranks: [UInt8], steps: [Int], field: AblationCardField) {
        guard let products = products.value else { return ([], [], .notAvailable(products.reason ?? "")) }
        guard let located = products.history.located else {
            if case .notAvailable(let reason) = products.history { return ([], [], .notAvailable(reason)) }
            return ([], [], .notAvailable(""))
        }
        let history = located.value
        guard let row = history.puzzle(entry) else {
            return ([], [], .notAvailable("the history's row \(entry.index) is not puzzle \(HistoryProduct.rowID(of: entry))"))
        }
        let ranks = history.ranks(puzzle: entry.index)
        let own = history.data.steps.firstIndex(of: history.subjectStep).map { Int(ranks[$0]) }
        let rows = [
            AblationStatRow(label: "Source", value: "\(located.provenance); \(history.data.steps.count) checkpoints"),
            AblationStatRow(label: "Classes", value: row.classes.names.isEmpty ? "none" : row.classes.names.joined(separator: ", ")),
            AblationStatRow(label: "First / last solved", value: "\(row.firstSolvedStep.map { AblationCardFormat.step($0) } ?? "never") / "
                + (row.lastSolvedStep.map { AblationCardFormat.step($0) } ?? "never")),
            AblationStatRow(label: "Flips", value: "\(row.flips)"),
            AblationStatRow(label: "At this model", value: "\(AblationCardFormat.step(history.subjectStep)): rank "
                + (own.map { $0 == 255 ? "255 or worse" : String($0) } ?? "not in the history")),
        ]
        return (ranks, history.data.steps, .rows(rows))
    }

    static func valueHeadField(puzzle: Int, products: AblationCardSources.Part<AblationInsightProducts>) -> AblationCardField {
        guard let products = products.value else { return .notAvailable(products.reason ?? "") }
        guard let located = products.headAgreement.located else {
            if case .notAvailable(let reason) = products.headAgreement { return .notAvailable(reason) }
            return .notAvailable("")
        }
        guard let line = located.value.lines[puzzle] else {
            return .notAvailable("the head-agreement run (\(located.provenance)) covers missed puzzles only; it has no line for this one")
        }
        func child(_ move: String, _ type: String, _ terminal: String?, _ wdl: [Double]) -> String {
            "\(move) (\(type)\(terminal.map { ", \($0) by the rule" } ?? "")): \(AblationCardFormat.wdl(wdl))"
        }
        return .rows([
            AblationStatRow(label: "Source", value: located.provenance + "; W/D/L from the puzzle mover's view"),
            AblationStatRow(label: "Right child", value: child(line.right, line.rightType, line.rightTerminal, line.rightWDL)),
            AblationStatRow(label: "Played child", value: child(line.played, line.playedType, line.playedTerminal, line.playedWDL)),
            AblationStatRow(label: "Parent", value: AblationCardFormat.wdl(line.parentWDL)),
            AblationStatRow(label: "Value head prefers", value: line.preference),
        ])
    }
}

/// Everything a card shows, for its exports (S2): the fields, and for a
/// puzzle card or the microscope the position, saliency maps and history.
struct AblationCardExportContent: Sendable {
    let title: String
    let sections: [AblationCardSection]
    var pieces: [Piece?]?
    var saliency: [AblationPuzzleCard.SaliencyMap] = []
    var historyRanks: [UInt8] = []
    var historySteps: [Int] = []

    /// One drawn board of the export.
    struct Board: Identifiable {
        let pieces: [Piece?]
        let map: AblationPuzzleCard.SaliencyMap?
        var id: String { map?.method ?? "position" }
    }

    /// The boards the export draws: the position under each saliency map,
    /// or once without a map; the maps over an empty board when the position
    /// did not parse (as the card shows them); none for a card without either
    /// (the unit card).
    var boards: [Board] {
        guard let pieces else {
            let empty = [Piece?](repeating: nil, count: 64)
            return saliency.map { Board(pieces: empty, map: $0) }
        }
        return saliency.isEmpty ? [Board(pieces: pieces, map: nil)] : saliency.map { Board(pieces: pieces, map: $0) }
    }

    /// Every field as CSV rows (section, label, value).
    var table: AblationExport.Table {
        AblationExport.Table(header: ["section", "label", "value"], rows: sections.flatMap(\.tableRows))
    }
}
