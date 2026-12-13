import Foundation

/// Number formatting shared by the Ablation Browser's views.
enum AblationBrowserFormat {
    static func signed(_ value: Int) -> String { value > 0 ? "+\(value)" : "\(value)" }

    static func pelo(_ value: Double?) -> String {
        guard let value else { return "n/a" }
        return String(format: "%+.0f", value)
    }

    static func points(_ rate: Double) -> String { String(format: "%+.1f", rate * 100) }

    static func p(_ value: Double) -> String {
        value == 0 ? "<1e-300" : (value < 0.001 ? String(format: "%.1e", value) : String(format: "%.3f", value))
    }

    static func interval(_ interval: AblationSummary.Interval?, digits: Int = 0) -> String {
        guard let interval else { return "n/a" }
        return String(format: "%+.\(digits)f to %+.\(digits)f", interval.low, interval.high)
    }
}
