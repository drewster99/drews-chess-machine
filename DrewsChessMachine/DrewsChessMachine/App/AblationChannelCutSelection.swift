import Foundation

/// R6's channel × rank / file units at scale
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, R6 and the cost
/// table's "R6 channel × rank / file" row): which channels of a site get
/// their 16 cuts (`<site>.ch042.rank1-8`, `.filea-h`).
///
/// Every channel's cuts of a 128-channel site are 2,048 units, 4,096 passes
/// with both methods: about 12 hours of GPU per site on the large set at the
/// 10-12 s a large-set spatial pass took in map 6 (the plan's estimate of
/// four hours assumed 3.5 s). Where a channel that matters reads its board is
/// the question worth that GPU, so channels are chosen by what removing them
/// whole cost. Two items of the `--ablation-units` grammar name channel cuts
/// by site:
///
/// - `<site>.channelcuts`: every channel's cuts (`AblationSpatialUnits`
///   resolves it like any other spatial item);
/// - `<site>.channelcuts<k>`: the cuts of the site's k costliest channels by a
///   finished channel map of the same model file and puzzle set
///   (`--ablation-cut-cost-map <run folder>`), costed by one method
///   (`--ablation-cut-cost-method zero|mean`, no default: zero and mean rank
///   state-site channels differently, and R6 reads mean).
///
/// A channel's cost is its pass's net solve change against its site's intact
/// pass (solves gained minus solves lost, read from the records); the
/// costliest channel has the most negative change, ties broken by the lower
/// channel index. `channelcuts<k>` items are expanded into each chosen
/// channel's `rank*` / `file*` patterns before the selection grammar runs, so
/// the run's manifest records plain unit names (its resume identity, as for
/// every selection) and the choice itself (`channel_cut_selections`, with
/// each chosen channel's cost and the source map).
enum AblationChannelCutSelection {
    static let costMapFlag = "--ablation-cut-cost-map"
    static let costMethodFlag = "--ablation-cut-cost-method"
    /// The manifest key listing each `channelcuts<k>` choice.
    static let manifestKey = "channel_cut_selections"

    enum SelectionError: Error, LocalizedError, Equatable {
        case invalid(String)
        var errorDescription: String? {
            switch self {
            case .invalid(let detail): return "channel cuts: \(detail)"
            }
        }
    }

    /// A `<site>.channelcuts<k>` item: the site and how many of its costliest
    /// channels to cut.
    struct CostliestItem: Equatable, Sendable {
        let site: String
        let channelCount: Int
    }

    /// The `<site>.channelcuts<k>` reading of `item` (without its `-`), or
    /// nil when it is not of that form (`<site>.channelcuts` alone, with no
    /// count, is every channel's cuts and is not a costliest item).
    static func costliestItem(_ item: String) -> CostliestItem? {
        guard let dot = item.lastIndex(of: ".") else { return nil }
        let last = item[item.index(after: dot)...]
        let keyword = AblationSpatialUnits.channelCutsKeyword
        guard last.hasPrefix(keyword) else { return nil }
        let digits = last.dropFirst(keyword.count)
        guard !digits.isEmpty, digits.allSatisfy({ $0.isASCII && $0.isNumber }), let count = Int(digits) else { return nil }
        let site = String(item[..<dot])
        guard !site.isEmpty else { return nil }
        return CostliestItem(site: site, channelCount: count)
    }

    /// One channel's cost in the source map.
    struct ChannelCost: Equatable, Sendable {
        let channel: Int
        /// The channel unit's name (`block0.state.ch042`): the prefix of its
        /// cuts' names.
        let unit: String
        let lost: Int
        let gained: Int
        /// Solves gained minus solves lost.
        var netSolveChange: Int { gained - lost }
    }

    /// Where the costs came from, and each costed site's channels.
    struct CostSource: Sendable {
        let folder: URL
        let method: AblationMapCLI.Method
        let costsBySite: [String: [ChannelCost]]
    }

    /// One `channelcuts<k>` choice, as the manifest records it.
    struct Choice: Equatable, Sendable {
        let item: String
        let site: String
        let sourceFolder: String
        let method: AblationMapCLI.Method
        let chosen: [ChannelCost]

        var jsonObject: [String: Any] {
            [
                "item": item,
                "site": site,
                "source_map": sourceFolder,
                "cost_method": method.rawValue,
                "channels": chosen.map {
                    ["unit": $0.unit, "channel": $0.channel, "lost": $0.lost, "gained": $0.gained,
                     "net_solve_change": $0.netSolveChange] as [String: Any]
                },
            ]
        }
    }

    /// The manifest's `channel_cut_selections` with `choices` appended: a
    /// resume that widens the selection adds its choices to the run's. A
    /// value that is not a list of objects is refused, never replaced.
    static func manifestValue(appending choices: [Choice], to existing: Any?) throws -> [[String: Any]] {
        let recorded: [[String: Any]]
        switch existing {
        case nil: recorded = []
        case let list as [[String: Any]]: recorded = list
        case let other?: throw SelectionError.invalid("the manifest's \(manifestKey) is \(other), not a list of objects")
        }
        return recorded + choices.map(\.jsonObject)
    }

    /// The `count` costliest of `costs`: the most negative net solve change
    /// first, ties by the lower channel index. Refuses a count outside
    /// 1…(the site's channels).
    static func costliest(_ costs: [ChannelCost], count: Int, site: String) throws -> [ChannelCost] {
        guard (1...max(1, costs.count)).contains(count), !costs.isEmpty else {
            throw SelectionError.invalid("\(site).\(AblationSpatialUnits.channelCutsKeyword)\(count): \(site) has "
                + "\(costs.count) costed channels; the count must be 1-\(costs.count)")
        }
        let ordered = costs.sorted { a, b in
            a.netSolveChange != b.netSolveChange ? a.netSolveChange < b.netSolveChange : a.channel < b.channel
        }
        return Array(ordered.prefix(count))
    }

    /// The selection items with every `<site>.channelcuts<k>` replaced by
    /// the chosen channels' `<unit>.rank*` and `<unit>.file*` patterns (a
    /// leading `-` carried onto each), and the choices made. Every other item
    /// passes through unchanged. A costliest item without `source`, or for a
    /// site `source` did not cost, is refused.
    static func expand(_ items: [String], source: CostSource?) throws -> (items: [String], choices: [Choice]) {
        var expanded: [String] = []
        var choices: [Choice] = []
        for rawItem in items {
            let removing = rawItem.hasPrefix("-")
            let item = removing ? String(rawItem.dropFirst()) : rawItem
            guard let costliest = costliestItem(item) else {
                expanded.append(rawItem)
                continue
            }
            guard let source else {
                throw SelectionError.invalid("'\(item)' chooses channels by cost: give \(costMapFlag) <channel map> "
                    + "and \(costMethodFlag) zero|mean")
            }
            guard let costs = source.costsBySite[costliest.site] else {
                throw SelectionError.invalid("'\(item)': the cost map's site \(costliest.site) was not read")
            }
            let chosen = try Self.costliest(costs, count: costliest.channelCount, site: costliest.site)
            let prefix = removing ? "-" : ""
            for channel in chosen {
                expanded.append("\(prefix)\(channel.unit).rank*")
                expanded.append("\(prefix)\(channel.unit).file*")
            }
            choices.append(Choice(item: rawItem, site: costliest.site, sourceFolder: source.folder.path,
                                  method: source.method, chosen: chosen))
        }
        return (expanded, choices)
    }

    /// The sites the costliest items of `items` name, in order of first use.
    static func costedSites(_ items: [String]) -> [String] {
        var sites: [String] = []
        for rawItem in items {
            let item = rawItem.hasPrefix("-") ? String(rawItem.dropFirst()) : rawItem
            guard let costliest = costliestItem(item), !sites.contains(costliest.site) else { continue }
            sites.append(costliest.site)
        }
        return sites
    }

    /// Each of `sites`' channel costs in the channel map at `folder`: a
    /// finished channel-select map of `model` on `set`, holding `method`, the
    /// intact pass and every channel unit's record of each site. Holds the
    /// map's `.lock` while reading (never beside a map writing it). `all` is
    /// this model's every unit (`AblationMapCLI.everyUnit(of:)`).
    static func readCosts(folder: URL, method: AblationMapCLI.Method, sites: [String],
                          model: AblationRunFolder.ModelIdentity, set: AblationRunFolder.SetIdentity,
                          all: [AblationMapCLI.Unit], classes: Int) throws -> (source: CostSource, notes: [String]) {
        let lock = try AblationRunFolder.lockExistingRun(folder)
        let result = try withExtendedLifetime(lock) { () throws -> (source: CostSource, notes: [String]) in
            let stored = try AblationRunFolder.readStoredRun(folder)
            guard stored.intervention == .channelSelect else {
                throw SelectionError.invalid("\(folder.path) is a \(stored.intervention.rawValue) map; channel costs come from a "
                    + "channel map")
            }
            try stored.requireSameModel(model)
            let notes = try stored.requireSameSet(set)
            guard stored.methods.contains(method) else {
                throw SelectionError.invalid("\(folder.path) holds \(stored.methods.map(\.rawValue).joined(separator: "+")), "
                    + "not \(method.rawValue)")
            }
            let passesURL = folder.appendingPathComponent("passes")
            let recorded = try AblationRunFolder.recordedPasses(of: stored, all: all, passesURL: passesURL,
                                                                rows: set.puzzles, classes: classes)
            var costsBySite: [String: [ChannelCost]] = [:]
            for site in sites {
                let channelUnits = all.filter {
                    !$0.isSpatial && $0.index != nil && $0.site.description == site && $0.site.unitPrefix == "ch"
                        && $0.site != .inputPlanes
                }
                guard let siteID = channelUnits.first?.site else {
                    throw SelectionError.invalid("\(site) is not a channel site of this model")
                }
                guard let intact = recorded.intactBySite[siteID] else {
                    throw SelectionError.invalid("\(folder.path) holds no intact pass of \(site) (not mapped, or skipped)")
                }
                let mapped = Set(recorded.units.map(\.name))
                let unmapped = channelUnits.filter { !mapped.contains($0.name) }
                guard unmapped.isEmpty else {
                    throw SelectionError.invalid("\(folder.path) mapped \(channelUnits.count - unmapped.count) of \(site)'s "
                        + "\(channelUnits.count) channels (missing \(unmapped.prefix(3).map(\.name).joined(separator: ", "))"
                        + (unmapped.count > 3 ? ", …" : "") + "); a ranking needs every channel")
                }
                var costs: [ChannelCost] = []
                for unit in channelUnits {
                    guard let channel = unit.index, unit.methods(stored.methods).contains(method) else {
                        throw SelectionError.invalid("\(unit.name) has no \(method.rawValue) pass (\(unit.meanRefusal ?? "refused"))")
                    }
                    let record = try AblationPassRecord.read(
                        at: AblationRunFolder.recordURL(passesURL, unit: unit.name, method: method), rows: set.puzzles,
                        classes: classes)
                    var lost = 0
                    var gained = 0
                    for row in 0..<set.puzzles where record.solved[row] != intact.solved[row] {
                        if intact.solved[row] != 0 { lost += 1 } else { gained += 1 }
                    }
                    costs.append(ChannelCost(channel: channel, unit: unit.name, lost: lost, gained: gained))
                }
                costsBySite[site] = costs
            }
            return (CostSource(folder: folder, method: method, costsBySite: costsBySite), notes)
        }
        try lock.close()
        return result
    }
}
