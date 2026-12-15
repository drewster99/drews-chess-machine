import Foundation

/// One breakdown group a puzzle can belong to: a category (the set's primary
/// theme), a Lichess tag, or a 400-point rating band (`AblationSummary.Kind`
/// names the kind; the key is the breakdown cell's key).
struct AblationTheme: Hashable, Sendable, Comparable {
    let kind: String
    let key: String

    static func < (a: AblationTheme, b: AblationTheme) -> Bool {
        (a.kind, a.key) < (b.kind, b.key)
    }

    /// What the browser and exports call the group: "category fork" (a
    /// category by its Lichess theme, so it is not read as the tag of the
    /// same name), a tag by its name, a band as "rating 1200-1599".
    var label: String {
        switch kind {
        case AblationSummary.Kind.category: return "category " + (ProbeCategory(rawValue: key)?.lichessThemeID ?? key)
        case AblationSummary.Kind.rating: return "rating \(key)"
        case AblationSummary.Kind.sideToMove: return "\(key) to move"
        default: return key
        }
    }
}

/// The column groups of the theme grids and the order themes are listed in
/// (`NETWORK_INSIGHT_PLAN.md` R4: tactics, mates, phases, endgame kinds,
/// lengths, rating bands).
///
/// Tags are Lichess's own (`all_themes` in the set file), so they are grouped
/// by Lichess's naming: the phase and length tags by name, the mate patterns
/// by their `mate` / `mateIn<n>` / `<name>Mate` names, the endgame kinds by
/// their `<piece>Endgame` names. The evaluation and source tags (crushing,
/// advantage, equality, master, masterVsMaster, superGM) say how a puzzle
/// ends or where it came from, not a motif, so they get their own group
/// rather than being counted as tactics. Every other tag is a tactic. The
/// categories are not columns: each is one of the set's tags already (a
/// category's puzzles all carry its tag), and the site map shows them.
enum AblationThemeGroup: String, CaseIterable, Sendable {
    case tactics
    case mates
    case phases
    case endgameKinds
    case lengths
    case outcomes
    case ratingBands

    var title: String {
        switch self {
        case .tactics: return "Tactics"
        case .mates: return "Mates"
        case .phases: return "Phases"
        case .endgameKinds: return "Endgame kinds"
        case .lengths: return "Lengths"
        case .outcomes: return "Outcome and source"
        case .ratingBands: return "Rating bands"
        }
    }

    private static let phaseTags: [String] = ["opening", "middlegame", "endgame"]
    private static let lengthTags: [String] = ["oneMove", "short", "long", "veryLong"]
    private static let outcomeTags: Set<String> = ["crushing", "advantage", "equality", "master", "masterVsMaster", "superGM"]

    /// The group of a theme that is a column (a tag or a rating band); nil
    /// for a category.
    static func group(of theme: AblationTheme) -> AblationThemeGroup? {
        switch theme.kind {
        case AblationSummary.Kind.rating: return .ratingBands
        case AblationSummary.Kind.tag: return group(ofTag: theme.key)
        default: return nil
        }
    }

    static func group(ofTag tag: String) -> AblationThemeGroup {
        if phaseTags.contains(tag) { return .phases }
        if lengthTags.contains(tag) { return .lengths }
        if outcomeTags.contains(tag) { return .outcomes }
        if tag == "mate" || tag.hasPrefix("mateIn") || tag.hasSuffix("Mate") { return .mates }
        if tag.hasSuffix("Endgame") { return .endgameKinds }
        return .tactics
    }

    /// `themes` as grid columns: grouped in `allCases` order; phases and
    /// lengths in their natural order, rating bands by rating, the rest by
    /// name. Categories are left out.
    static func columns(_ themes: some Sequence<AblationTheme>) -> [(group: AblationThemeGroup, themes: [AblationTheme])] {
        var byGroup: [AblationThemeGroup: [AblationTheme]] = [:]
        for theme in themes {
            guard let group = group(of: theme) else { continue }
            byGroup[group, default: []].append(theme)
        }
        return allCases.compactMap { group in
            guard let members = byGroup[group], !members.isEmpty else { return nil }
            return (group, members.sorted { order($0, in: group) < order($1, in: group) })
        }
    }

    /// A sort key within a group.
    private static func order(_ theme: AblationTheme, in group: AblationThemeGroup) -> String {
        switch group {
        case .phases: return String(format: "%02d", phaseTags.firstIndex(of: theme.key) ?? phaseTags.count) + theme.key
        case .lengths: return String(format: "%02d", lengthTags.firstIndex(of: theme.key) ?? lengthTags.count) + theme.key
        case .ratingBands:
            // A key that is not a band (a hand-edited file) sorts after the bands, by its text.
            return AblationSummary.ratingBandBounds(theme.key).map { String(format: "%010d", $0.lowerBound) } ?? "~" + theme.key
        default: return theme.key
        }
    }
}
