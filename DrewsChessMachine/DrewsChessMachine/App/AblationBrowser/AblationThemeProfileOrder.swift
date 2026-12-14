import Foundation

/// The orders the theme profile sorts by.
enum AblationThemeProfileOrder: String, CaseIterable, Identifiable {
    case group = "Group"
    case lost = "Lost"
    case gained = "Gained"
    case net = "Net"
    case contrast = "Contrast"

    var id: String { rawValue }

    /// `rows` in this order (ties keep the group order).
    func sorted(_ rows: [AblationThemeTables.ProfileRow]) -> [AblationThemeTables.ProfileRow] {
        let indexed = Array(rows.enumerated())
        func key(_ row: AblationThemeTables.ProfileRow) -> Double {
            switch self {
            case .group: return 0
            case .lost: return -Double(row.lost)
            case .gained: return -Double(row.gained)
            case .net: return Double(row.net)
            // Untested themes (no complement) after every tested one.
            case .contrast: return row.contrast?.contrast ?? .infinity
            }
        }
        return indexed.sorted { a, b in
            key(a.element) != key(b.element) ? key(a.element) < key(b.element) : a.offset < b.offset
        }.map(\.element)
    }
}
