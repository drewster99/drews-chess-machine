import Foundation

/// The orders the filter table sorts by.
enum AblationFilterOrder: String, CaseIterable, Identifiable {
    case deltaSolved = "Δ solved"
    case lost = "Lost"
    case gained = "Gained"
    case q = "q"
    case contrast = "Contrast"

    var id: String { rawValue }

    /// `units` in this order, ties by unit name.
    func sorted(_ units: [AblationFilterUnitResult]) -> [AblationFilterUnitResult] {
        func key(_ unit: AblationFilterUnitResult) -> Double {
            switch self {
            case .deltaSolved: return Double(unit.deltaSolved)
            case .lost: return -Double(unit.lost)
            case .gained: return -Double(unit.gained)
            // A small group has no q: after every unit with one.
            case .q: return unit.q ?? .infinity
            case .contrast:
                if case .tested(let contrast, _, _, _) = unit.specificity { return contrast }
                return .infinity
            }
        }
        return units.sorted { key($0) != key($1) ? key($0) < key($1) : $0.unit < $1.unit }
    }
}
