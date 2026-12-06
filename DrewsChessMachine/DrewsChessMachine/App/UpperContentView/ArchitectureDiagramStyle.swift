//
//  ArchitectureDiagramStyle.swift
//  DrewsChessMachine
//
//  The structure diagram's colors and fonts, by role — the one place the
//  SwiftUI renderer of `ArchitectureLayout` decides how anything looks
//  (`MODEL_STRUCTURE_VIEW_PLAN.md` decision D7). System and accent colors
//  with opacity, so light and dark mode both follow the system. The HTML
//  page maps the same roles in its own stylesheet (`ModelStructureHTML`).
//

import SwiftUI

enum ArchitectureDiagramStyle {

    /// The hue a box role is drawn in.
    static func tint(_ role: ArchitectureLayout.BoxRole) -> Color {
        switch role {
        case .blockGroup: return .accentColor
        case .projection: return .orange
        case .featureSkip: return .purple
        case .engramAdd, .engramBranch: return .teal
        case .plain, .head, .total: return .primary
        }
    }

    static func fill(_ role: ArchitectureLayout.BoxRole) -> Color {
        switch role {
        case .plain, .head: return tint(role).opacity(0.05)
        case .blockGroup, .engramBranch: return tint(role).opacity(0.10)
        case .projection, .featureSkip, .engramAdd: return tint(role).opacity(0.18)
        case .total: return .clear
        }
    }

    static func stroke(_ role: ArchitectureLayout.BoxRole) -> Color {
        switch role {
        case .plain, .head: return tint(role).opacity(0.18)
        case .blockGroup, .engramBranch, .projection, .featureSkip, .engramAdd: return tint(role).opacity(0.5)
        case .total: return .clear
        }
    }

    static func font(_ style: ArchitectureDescription.Line.Style, role: ArchitectureLayout.BoxRole) -> Font {
        if role == .total {
            return .system(.caption, design: .monospaced).weight(.semibold)
        }
        switch style {
        case .title, .nonStandardInit: return .system(.caption2, design: .monospaced).weight(.semibold)
        case .body, .parameters: return .system(.caption2, design: .monospaced)
        }
    }

    static func textColor(_ style: ArchitectureDescription.Line.Style) -> Color {
        switch style {
        case .title, .body: return .primary
        case .nonStandardInit: return .accentColor
        case .parameters: return .secondary
        }
    }

    static func connectorColor(_ role: ArchitectureLayout.ConnectorRole) -> Color {
        switch role {
        case .trunk, .head: return Color.primary.opacity(0.3)
        case .engramValue, .engramGateInput: return Color.teal.opacity(0.8)
        }
    }

    /// Engram branch lines are indented by hand (feature set → hash →
    /// tables), so they read left-aligned; every other box centres its text.
    static func lineAlignment(_ role: ArchitectureLayout.BoxRole) -> Alignment {
        role == .engramBranch ? .leading : .center
    }

    /// A marker's ends are round (a capsule: half its one-line height);
    /// every other box has slightly rounded corners.
    static func cornerRadius(_ role: ArchitectureLayout.BoxRole) -> CGFloat {
        typealias M = ArchitectureLayout.Metrics
        return role.isMarker ? M.markerCornerRadius : M.boxCornerRadius
    }

    /// Solid, or dashed for a connector role that says so.
    static func connectorStroke(_ role: ArchitectureLayout.ConnectorRole) -> StrokeStyle {
        StrokeStyle(lineWidth: 1, dash: role.isDashed ? [3, 3] : [])
    }

    /// A line's hover text: the whole line (a long one shrinks or truncates
    /// in its box), and why a diamond line is marked.
    static func helpText(_ line: ArchitectureDescription.Line) -> String {
        line.style == .nonStandardInit ? "\(line.text) — differs from the standard init" : line.text
    }

    /// The diagram's place when `validate()` refuses the architecture.
    static let refusalFont: Font = .callout
    static let refusalColor: Color = .orange
}
