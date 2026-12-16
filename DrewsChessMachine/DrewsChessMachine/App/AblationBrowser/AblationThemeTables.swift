import Foundation

/// The rows the browser's theme views and tables show, built once from the
/// run's stored cells and contrasts (`AblationSummary`, never recomputed),
/// and each table's CSV form from the same rows (S2).
enum AblationThemeTables {
    /// One theme of a unit's profile (R1): its stored cell and contrast.
    struct ProfileRow: Equatable, Sendable, Identifiable {
        let theme: AblationTheme
        let puzzles: Int
        let lost: Int
        let gained: Int
        let deltaSolveRate: Double
        /// The cell's q in the unit's breakdown family.
        let cellQ: Double?
        let cellFlagged: Bool
        /// The stored contrast, or nil when the theme had no complement of
        /// `minimumCellPuzzles` (ST4).
        let contrast: AblationSummary.Contrast?

        var id: AblationTheme { theme }
        var net: Int { gained - lost }
        var isSpecialist: Bool { contrast?.flagged ?? false }
    }

    /// The profile of one pass: every theme (category, side to move, tag,
    /// rating band) with at least `minimumCellPuzzles` puzzles: categories,
    /// then the sides to move, then tags and bands in the grid's group order.
    /// Every kind the summaries store and flag is listed, so a specialist
    /// shown elsewhere (`Pass.specialists`) is never missing here.
    static func profile(cells: [AblationSummary.Cell], contrasts: [AblationSummary.Contrast]) -> [ProfileRow] {
        let contrastOf = Dictionary(contrasts.map { (AblationTheme(kind: $0.kind, key: $0.key), $0) }) { first, _ in first }
        let rows = cells.filter { !$0.small }.map { cell -> ProfileRow in
            let theme = AblationTheme(kind: cell.kind, key: cell.key)
            return ProfileRow(theme: theme, puzzles: cell.puzzles, lost: cell.lost, gained: cell.gained,
                              deltaSolveRate: cell.deltaSolveRate, cellQ: cell.q, cellFlagged: cell.flagged,
                              contrast: contrastOf[theme])
        }
        let categories = rows.filter { $0.theme.kind == AblationSummary.Kind.category }.sorted { $0.theme < $1.theme }
        let sides = rows.filter { $0.theme.kind == AblationSummary.Kind.sideToMove }.sorted { $0.theme < $1.theme }
        let ordered = AblationThemeGroup.columns(rows.map(\.theme)).flatMap(\.themes)
        let byTheme = Dictionary(uniqueKeysWithValues: rows.map { ($0.theme, $0) })
        return categories + sides + ordered.compactMap { byTheme[$0] }
    }

    static func profileTable(_ rows: [ProfileRow]) -> AblationExport.Table {
        AblationExport.Table(
            header: ["theme", "kind", "puzzles", "lost", "gained", "net", "delta_solve_rate", "cell_q", "contrast",
                     "contrast_q", "specialist"],
            rows: rows.map { row in
                [row.theme.label, row.theme.kind, "\(row.puzzles)", "\(row.lost)", "\(row.gained)", "\(row.net)",
                 number(row.deltaSolveRate), row.cellQ.map(number) ?? "", row.contrast.map { number($0.contrast) } ?? "n/a",
                 row.contrast.map { number($0.q) } ?? "", row.isSpecialist ? "yes" : "no"]
            })
    }

    /// One unit of a theme-first lookup (R1): the unit's stored contrast for
    /// the theme and its cell.
    struct LookupRow: Equatable, Sendable, Identifiable {
        let passID: String
        let unit: String
        let contrast: AblationSummary.Contrast
        let deltaSolveRate: Double
        let lost: Int
        let gained: Int

        var id: String { passID }
    }

    /// The units of `passes` with a stored contrast for `theme`, ranked by
    /// contrast (most negative first: the units whose removal costs the
    /// theme most relative to the rest), ties by name (ST2).
    static func lookup(theme: AblationTheme, passes: [AblationRun.Pass],
                       breakdowns: [String: AblationRun.PassBreakdown]) -> [LookupRow] {
        passes.compactMap { pass -> LookupRow? in
            guard let breakdown = breakdowns[pass.id],
                  let contrast = breakdown.contrasts?.first(where: { $0.kind == theme.kind && $0.key == theme.key }),
                  let cell = breakdown.cells.first(where: { $0.kind == theme.kind && $0.key == theme.key }) else { return nil }
            return LookupRow(passID: pass.id, unit: pass.unit, contrast: contrast, deltaSolveRate: cell.deltaSolveRate,
                             lost: cell.lost, gained: cell.gained)
        }
        .sorted { $0.contrast.contrast != $1.contrast.contrast ? $0.contrast.contrast < $1.contrast.contrast : $0.unit < $1.unit }
    }

    static func lookupTable(_ rows: [LookupRow]) -> AblationExport.Table {
        AblationExport.Table(
            header: ["unit", "contrast", "contrast_p", "contrast_q", "specialist", "delta_solve_rate", "lost", "gained"],
            rows: rows.map { row in
                [row.unit, number(row.contrast.contrast), number(row.contrast.p), number(row.contrast.q),
                 row.contrast.flagged ? "yes" : "no", number(row.deltaSolveRate), "\(row.lost)", "\(row.gained)"]
            })
    }

    /// A filter's table (R11). The view shows the filter and ST3's
    /// exploratory label above it; the exported file's name carries them.
    static func filterTable(_ result: AblationFilterResult, order: AblationFilterOrder) -> AblationExport.Table {
        AblationExport.Table(
            header: ["unit", "puzzles", "intact_solved", "solved", "delta_solved", "lost", "gained", "delta_solve_rate",
                     "mcnemar_p", "q", "contrast", "contrast_p", "contrast_q", "overall_delta_solve_rate"],
            rows: order.sorted(result.units).map { unit in
                let contrast: [String]
                switch unit.specificity {
                case .smallGroup: contrast = ["n/a (small group)", "", ""]
                case .noComplement: contrast = ["n/a (no complement)", "", ""]
                case .tested(let value, let p, let q, _): contrast = [number(value), number(p), number(q)]
                }
                // ST4: a small filter's rows are counts only.
                let stats = unit.small ? nil : unit.statistics
                return [unit.unit, "\(unit.puzzles)", "\(unit.intactSolved)", "\(unit.solved)", "\(unit.deltaSolved)",
                        "\(unit.lost)", "\(unit.gained)", stats.map { number($0.deltaSolveRate) } ?? "",
                        stats.map { number($0.mcnemarP) } ?? "", unit.q.map(number) ?? ""]
                    + contrast + [number(unit.overallDeltaRate)]
            })
    }

    static func breakdownTable(_ cells: [AblationSummary.Cell]) -> AblationExport.Table {
        AblationExport.Table(
            header: ["kind", "key", "puzzles", "intact_solved", "solved", "lost", "gained", "delta_solve_rate", "mcnemar_p",
                     "mean_delta_nll", "small", "q", "flagged"],
            rows: cells.map { cell in
                [cell.kind, cell.key, "\(cell.puzzles)", "\(cell.intactSolved)", "\(cell.solved)", "\(cell.lost)",
                 "\(cell.gained)", cell.small ? "" : number(cell.deltaSolveRate), cell.small ? "" : number(cell.mcnemarP),
                 cell.small ? "" : number(cell.meanDeltaNLL),
                 cell.small ? "yes" : "no", cell.q.map(number) ?? "", cell.flagged ? "yes" : "no"]
            })
    }

    /// Passes as the ranked lists and the overall statistics show them;
    /// `filteredDeltas` (the map's filter or preview column) adds a column.
    static func passesTable(_ passes: [AblationRun.Pass], filteredDeltas: [String: Double]?) -> AblationExport.Table {
        var header = ["unit", "method", "puzzles", "intact_solved", "solved", "delta_solved", "lost", "gained", "mcnemar_p",
                      "delta_pelo", "delta_pelo_low", "delta_pelo_high", "mean_delta_nll", "mean_delta_nll_low",
                      "mean_delta_nll_high", "value_mean_delta", "value_mean_abs_delta", "value_wilcoxon_p", "specialists"]
        if filteredDeltas != nil { header.append("filtered_delta_solve_rate") }
        return AblationExport.Table(
            header: header,
            rows: passes.map { pass in
                var row = passRow(pass)
                if let filteredDeltas { row.append(filteredDeltas[pass.id].map(number) ?? "") }
                return row
            })
    }

    /// One pass's columns of `passesTable` (built in parts: one literal of
    /// every column type-checks for seconds).
    private static func passRow(_ pass: AblationRun.Pass) -> [String] {
        let counts: [String] = [pass.unit, pass.method, "\(pass.puzzles)", "\(pass.intactSolved)", "\(pass.solved)",
                                "\(pass.deltaSolved)", "\(pass.lost)", "\(pass.gained)", number(pass.mcnemarP)]
        let pElo: [String] = [pass.deltaPElo.map(number) ?? "", pass.deltaPEloInterval.map { number($0.low) } ?? "",
                              pass.deltaPEloInterval.map { number($0.high) } ?? ""]
        let nll: [String] = [number(pass.meanDeltaNLL), number(pass.meanDeltaNLLInterval.low), number(pass.meanDeltaNLLInterval.high)]
        let value: [String] = [number(pass.value.meanDelta), number(pass.value.meanAbsoluteDelta), number(pass.value.wilcoxonP)]
        let specialists = pass.specialists.map { "\($0.kind) \($0.key) \(number($0.contrast))" }.joined(separator: "; ")
        return counts + pElo + nll + value + [specialists]
    }

    static func compareTable(_ result: AblationCompare.Result, puzzles: [AblationRunFolder.IndexedPuzzle]?) -> AblationExport.Table {
        AblationExport.Table(
            header: ["puzzle", "puzzle_id", "solve_difference", "nll_difference"],
            rows: result.largest.map { difference in
                let id = puzzles.flatMap { $0.indices.contains(difference.puzzle) ? $0[difference.puzzle].id : nil }
                return ["\(difference.puzzle)", id ?? "", "\(difference.solveDifference)", number(difference.nllDifference)]
            })
    }

    /// The theme grids of R4: rows are units of the chosen sites, columns
    /// tags and rating bands in group order; each cell holds the stored
    /// cell's lost and gained puzzles over the theme's size (nil: the unit's
    /// pass has no puzzle of that theme).
    struct Grid: Equatable, Sendable {
        let passes: [AblationRun.Pass]
        let groups: [(group: AblationThemeGroup, count: Int)]
        let themes: [AblationTheme]
        /// [row][column]
        let cells: [[AblationSummary.Cell?]]

        static func == (a: Grid, b: Grid) -> Bool {
            a.passes.map(\.id) == b.passes.map(\.id) && a.themes == b.themes && a.cells == b.cells
        }

        /// The share of the theme's puzzles lost; nil without puzzles and
        /// for a small cell (ST4: counts only).
        func lostShare(row: Int, column: Int) -> Double? {
            cells[row][column].flatMap { $0.small ? nil : Double($0.lost) / Double($0.puzzles) }
        }

        /// The share gained, as `lostShare`.
        func gainedShare(row: Int, column: Int) -> Double? {
            cells[row][column].flatMap { $0.small ? nil : Double($0.gained) / Double($0.puzzles) }
        }
    }

    /// The grid of `sites`' single units for `method`.
    static func grid(run: AblationRun, sites: [String], method: String) -> Grid {
        let passes = sites.flatMap { run.unitPasses(site: $0, method: method) }
        let columns = AblationThemeGroup.columns(run.themes)
        let themes = columns.flatMap(\.themes)
        let cells = passes.map { pass -> [AblationSummary.Cell?] in
            let byTheme = Dictionary((run.breakdowns[pass.id]?.cells ?? []).map { (AblationTheme(kind: $0.kind, key: $0.key), $0) }) {
                first, _ in first
            }
            return themes.map { byTheme[$0] }
        }
        return Grid(passes: passes, groups: columns.map { ($0.group, $0.themes.count) }, themes: themes, cells: cells)
    }

    /// A grid as CSV: one row per unit and theme with a cell.
    static func gridTable(_ grid: Grid) -> AblationExport.Table {
        var rows: [[String]] = []
        for (r, pass) in grid.passes.enumerated() {
            for (c, theme) in grid.themes.enumerated() {
                guard let cell = grid.cells[r][c] else { continue }
                rows.append([pass.unit, theme.label, "\(cell.puzzles)", "\(cell.lost)", "\(cell.gained)",
                             grid.lostShare(row: r, column: c).map(number) ?? "", grid.gainedShare(row: r, column: c).map(number) ?? "",
                             cell.q.map(number) ?? "", cell.flagged ? "yes" : "no"])
            }
        }
        return AblationExport.Table(header: ["unit", "theme", "puzzles", "lost", "gained", "lost_share", "gained_share",
                                             "cell_q", "flagged"], rows: rows)
    }

    /// A puzzle list (a unit's lost and gained puzzles under a filter).
    static func puzzleListTable(_ list: AblationBrowserModel.PuzzleList,
                                puzzles: [AblationRunFolder.IndexedPuzzle]) -> AblationExport.Table {
        func row(_ index: Int, _ change: String) -> [String] {
            let puzzle = puzzles.indices.contains(index) ? puzzles[index] : nil
            return ["\(index)", puzzle?.id ?? "", change, puzzle?.rating.map(String.init) ?? "", puzzle?.category ?? "",
                    puzzle?.tags.joined(separator: " ") ?? "", puzzle?.fen ?? "", puzzle?.accepted.joined(separator: " ") ?? ""]
        }
        return AblationExport.Table(header: ["puzzle", "puzzle_id", "change", "rating", "category", "tags", "fen", "accepted"],
                                    rows: list.lost.map { row($0, "lost") } + list.gained.map { row($0, "gained") })
    }

    /// A pass's recorded exemplars.
    static func exemplarsTable(_ lists: AblationExemplar.Lists) -> AblationExport.Table {
        func row(_ e: AblationExemplar, _ list: String) -> [String] {
            [list, "\(e.puzzleIndex)", e.puzzleID ?? "", e.rating.map(String.init) ?? "", e.category, e.rightMove,
             "\(e.intactRank)", "\(e.ablatedRank)", number(Double(e.intactNLL)), number(Double(e.ablatedNLL)),
             e.intactTop.map { "\($0.uci) \($0.prob)" }.joined(separator: "; "),
             e.ablatedTop.map { "\($0.uci) \($0.prob)" }.joined(separator: "; ")]
        }
        return AblationExport.Table(
            header: ["list", "puzzle", "puzzle_id", "rating", "category", "right_move", "intact_rank", "ablated_rank", "intact_nll",
                     "ablated_nll", "intact_top", "ablated_top"],
            rows: lists.costed.map { row($0, "costed") } + lists.gained.map { row($0, "gained") })
    }

    /// Numbers in exports: full precision, so a re-read file equals the
    /// values shown (the views round only for display).
    static func number(_ value: Double) -> String { "\(value)" }
}
