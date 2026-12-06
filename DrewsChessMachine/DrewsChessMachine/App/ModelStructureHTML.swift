//
//  ModelStructureHTML.swift
//  DrewsChessMachine
//
//  The `--model-structure-html` page (`MODEL_STRUCTURE_VIEW_PLAN.md`): one
//  self-contained HTML file — one inline stylesheet, an inline SVG, no
//  script, no external URL — that draws the same `ArchitectureLayout` the
//  GUI diagram draws (same boxes, lines, connectors and arrowheads) and
//  tabulates the report: the source's facts, every section with its count,
//  the Engram head table, the total. Colors are the diagram's roles as CSS
//  variables, light and dark (decision D7).
//

import CoreGraphics
import Foundation

enum ModelStructureHTML {

    /// The whole page for `report`.
    static func document(for report: ModelStructureReport) -> String {
        let description = report.description
        let layout = ArchitectureLayout.make(for: description)
        var body: [String] = [
            "<header><h1>Model structure</h1><p class=\"source\">\(escape(report.sourceName))</p></header>",
            "<section><h2>Source</h2>\(factsTable(report.facts))</section>",
            "<section><h2>Diagram</h2><div class=\"diagram\">\(svg(layout))</div></section>",
            "<section><h2>Sections</h2>\(sectionsTable(description))</section>",
        ]
        if !description.engramBranches.isEmpty {
            body.append("<section><h2>Engram tables</h2>\(engramTable(description.engramBranches))</section>")
        }
        body.append("<p class=\"total\">\(escape(description.totalLine))</p>")
        return """
        <!doctype html>
        <html lang="en">
        <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>Model structure · \(escape(report.sourceName))</title>
        <style>
        \(stylesheet)
        </style>
        </head>
        <body>
        \(body.joined(separator: "\n"))
        </body>
        </html>

        """
    }

    /// Writes `html` to `url` through `FileSafety`: a new file only
    /// (`publishNewFile`, which refuses anything at the path), or with
    /// `overwrite` a regular file replaced in place (`replaceRegularFile`,
    /// which refuses a folder, a link or a file swapped in after the check).
    static func write(_ html: String, to url: URL, overwrite: Bool) throws {
        let data = Data(html.utf8)
        // Only an item found at the path is replaced, and only while it is
        // still that item; when nothing is there the write is the
        // exclusive publish, so a file appearing meanwhile is refused.
        if overwrite, let existing = try FileSafety.existingItem(at: url) {
            try FileSafety.replaceRegularFile(data, at: url, expectedIdentity: existing.identity)
        } else {
            try FileSafety.publishNewFile(data, to: url)
        }
    }

    // MARK: Text

    /// `text` safe inside an element or a double- or single-quoted
    /// attribute. Scalar by scalar: a `Character` can join a delimiter to a
    /// neighbouring scalar (a prepended mark before `<` is one grapheme),
    /// which a character-wise match would pass through raw.
    static func escape(_ text: String) -> String {
        var out = String.UnicodeScalarView()
        for scalar in text.unicodeScalars {
            switch scalar {
            case "&": out.append(contentsOf: "&amp;".unicodeScalars)
            case "<": out.append(contentsOf: "&lt;".unicodeScalars)
            case ">": out.append(contentsOf: "&gt;".unicodeScalars)
            case "\"": out.append(contentsOf: "&quot;".unicodeScalars)
            case "'": out.append(contentsOf: "&#39;".unicodeScalars)
            default: out.append(scalar)
            }
        }
        return String(out)
    }

    /// A coordinate as SVG writes it: fixed two decimals, `.` separator.
    private static func number(_ value: CGFloat) -> String {
        String(format: "%.2f", Double(value))
    }

    // MARK: Tables

    private static func factsTable(_ facts: [ModelStructureReport.Fact]) -> String {
        let rows = facts.map { "<tr><th>\(escape($0.label))</th><td>\(escape($0.value))</td></tr>" }
        return "<table class=\"facts\">\(rows.joined())</table>"
    }

    private static func sectionsTable(_ description: ArchitectureDescription) -> String {
        let header = "<tr><th>Section</th><th>Detail</th><th class=\"num\">Parameters</th></tr>"
        let rows = description.allSections.map { section -> String in
            let detail = section.lines.dropFirst().filter { $0.style != .parameters }.map { escape($0.text) }
            let count = section.parameterCount.map { $0.formatted(.number) } ?? ""
            return "<tr class=\"\(roleClass(ArchitectureLayout.BoxRole(section.role)))\"><td>\(escape(section.title))</td>"
                + "<td class=\"detail\">\(detail.joined(separator: "<br>"))</td><td class=\"num\">\(count)</td></tr>"
        }
        let total = "<tr class=\"sum\"><td>Total</td><td></td><td class=\"num\">\(description.total.formatted(.number))</td></tr>"
        return "<table class=\"sections\">\(header)\(rows.joined())\(total)</table>"
    }

    private static func engramTable(_ branches: [ArchitectureDescription.EngramBranchDescription]) -> String {
        let header = "<tr><th>Branch</th><th class=\"num\">Set</th><th>Feature set</th><th>Table</th>"
            + "<th class=\"num\">Rows</th><th class=\"num\">Width</th><th class=\"num\">Elements</th>"
            + "<th class=\"num\">Hash word</th><th>Bits</th></tr>"
        var rows: [String] = []
        for branch in branches {
            for head in branch.heads {
                let cells = [
                    "<td>\(escape(branch.name))</td>", "<td class=\"num\">\(head.featureSetIndex)</td>",
                    "<td>\(escape(head.featureSet.rawValue))</td>", "<td>table\(head.globalHead)</td>",
                    "<td class=\"num\">\(head.rows.formatted(.number))</td>", "<td class=\"num\">\(head.width)</td>",
                    "<td class=\"num\">\(head.tableElements.formatted(.number))</td>",
                    "<td class=\"num\">\(head.hashWord)</td>",
                    "<td>\(head.bitOffset)..&lt;\(head.bitOffset + head.bitCount)</td>",
                ]
                rows.append("<tr>\(cells.joined())</tr>")
            }
        }
        return "<table class=\"engram\">\(header)\(rows.joined())</table>"
    }

    // MARK: SVG

    /// The layout as one `<svg>`: connectors first (under the boxes), then
    /// each box as a `<g>` with its full text as a hover title, its outline
    /// and its lines.
    static func svg(_ layout: ArchitectureLayout) -> String {
        var parts: [String] = []
        // No namespace attribute: an SVG inside HTML needs none, and the
        // page holds no URL at all.
        parts.append("<svg role=\"img\" width=\"\(number(layout.size.width))\" "
                     + "height=\"\(number(layout.size.height))\" viewBox=\"0 0 \(number(layout.size.width)) "
                     + "\(number(layout.size.height))\">")
        for connector in layout.connectors {
            let points = connector.points.map { "\(number($0.x)),\(number($0.y))" }.joined(separator: " ")
            parts.append("<polyline class=\"conn \(connectorClass(connector.role))\" points=\"\(points)\"/>")
            if !connector.arrowhead.isEmpty {
                let corners = connector.arrowhead.map { "\(number($0.x)),\(number($0.y))" }.joined(separator: " ")
                parts.append("<polygon class=\"arrow \(connectorClass(connector.role))\" points=\"\(corners)\"/>")
            }
        }
        for box in layout.boxes {
            parts.append(boxGroup(box))
        }
        parts.append("</svg>")
        return parts.joined(separator: "\n")
    }

    private static func boxGroup(_ box: ArchitectureLayout.Box) -> String {
        typealias M = ArchitectureLayout.Metrics
        let frame = box.frame
        let radius = box.role.isMarker ? M.markerCornerRadius : M.boxCornerRadius
        let hover = box.lines.map(\.text).joined(separator: "\n")
        var parts = ["<g class=\"box \(roleClass(box.role))\"><title>\(escape(hover))</title>"]
        if box.role != .total {
            parts.append("<rect x=\"\(number(frame.minX))\" y=\"\(number(frame.minY))\" width=\"\(number(frame.width))\" "
                         + "height=\"\(number(frame.height))\" rx=\"\(number(radius))\"/>")
        }
        let padding = M.verticalPadding(for: box.role)
        let leading = box.role == .engramBranch
        let x = leading ? frame.minX + M.horizontalPadding : frame.midX
        let available = frame.width - 2 * M.horizontalPadding
        for (index, line) in box.lines.enumerated() {
            let y = frame.minY + padding + M.lineHeight * (CGFloat(index) + 0.5)
            // Compressed to its box only when it would not fit (decision D6).
            let fit = ArchitectureLayout.estimatedWidth(of: line.text) > available
                ? " textLength=\"\(number(available))\" lengthAdjust=\"spacingAndGlyphs\"" : ""
            // Leading spaces are the branch lines' indent: kept.
            parts.append("<text x=\"\(number(x))\" y=\"\(number(y))\" class=\"\(lineClass(line.style))\" "
                         + "text-anchor=\"\(leading ? "start" : "middle")\" xml:space=\"preserve\"\(fit)>"
                         + "\(escape(line.text))</text>")
        }
        parts.append("</g>")
        return parts.joined()
    }

    static func roleClass(_ role: ArchitectureLayout.BoxRole) -> String {
        switch role {
        case .plain: return "role-plain"
        case .blockGroup: return "role-group"
        case .projection: return "role-projection"
        case .featureSkip: return "role-skip"
        case .engramAdd: return "role-engram-add"
        case .engramBranch: return "role-engram"
        case .head: return "role-head"
        case .total: return "role-total"
        }
    }

    private static func connectorClass(_ role: ArchitectureLayout.ConnectorRole) -> String {
        switch role {
        case .trunk: return "conn-trunk"
        case .head: return "conn-head"
        case .engramValue: return "conn-engram"
        case .engramGateInput: return "conn-engram conn-gate"
        }
    }

    private static func lineClass(_ style: ArchitectureDescription.Line.Style) -> String {
        switch style {
        case .title: return "line-title"
        case .body: return "line-body"
        case .nonStandardInit: return "line-init"
        case .parameters: return "line-params"
        }
    }

    // MARK: Stylesheet

    /// The page's one stylesheet. The diagram's roles as variables (the
    /// SwiftUI diagram's `ArchitectureDiagramStyle` hues and opacities), for
    /// light and dark; body text in Apple Garamond, figures tabular.
    static let stylesheet = """
    :root {
      color-scheme: light dark;
      --bg: #ffffff; --fg: #1d1d1f; --muted: #6e6e73; --rule: #d2d2d7;
      --accent: #0a64d6; --orange: #c75c00; --purple: #8e3fbf; --teal: #0a8a8a;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #1c1c1e; --fg: #f2f2f7; --muted: #a1a1a6; --rule: #3a3a3c;
        --accent: #4c9bff; --orange: #ff9f40; --purple: #c38cf0; --teal: #4fd1c5;
      }
    }
    html { background: var(--bg); color: var(--fg); }
    body { margin: 24px auto; max-width: 1100px; padding: 0 16px;
           font-family: "Apple Garamond", "AppleGaramond", Garamond, Georgia, serif; font-size: 17px; }
    h1 { font-size: 30px; margin: 0; }
    h2 { font-size: 21px; border-bottom: 1px solid var(--rule); padding-bottom: 4px; margin-top: 32px; }
    .source { color: var(--muted); margin: 4px 0 0; }
    table { border-collapse: collapse; width: 100%; }
    th, td { text-align: left; vertical-align: top; padding: 4px 10px 4px 0; border-bottom: 1px solid var(--rule); }
    th { font-weight: 600; }
    .facts th { width: 11em; white-space: nowrap; }
    .facts td, .detail, .engram td, .sections td:first-child, .total {
      font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 13px; }
    .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
    .sum td { font-weight: 600; }
    .diagram { overflow-x: auto; }
    .total { font-weight: 600; margin-top: 24px; }
    svg text { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 10.5px; fill: var(--fg);
               dominant-baseline: central; font-variant-numeric: tabular-nums; }
    svg .line-title { font-weight: 600; }
    svg .line-init { font-weight: 600; fill: var(--accent); }
    svg .line-params { fill: var(--muted); }
    svg .role-total text { font-size: 12px; font-weight: 600; }
    svg rect { stroke-width: 1; }
    .role-plain rect, .role-head rect { fill: var(--fg); fill-opacity: 0.05; stroke: var(--fg); stroke-opacity: 0.18; }
    .role-group rect { fill: var(--accent); fill-opacity: 0.10; stroke: var(--accent); stroke-opacity: 0.5; }
    .role-projection rect { fill: var(--orange); fill-opacity: 0.18; stroke: var(--orange); stroke-opacity: 0.5; }
    .role-skip rect { fill: var(--purple); fill-opacity: 0.18; stroke: var(--purple); stroke-opacity: 0.5; }
    .role-engram-add rect { fill: var(--teal); fill-opacity: 0.18; stroke: var(--teal); stroke-opacity: 0.5; }
    .role-engram rect { fill: var(--teal); fill-opacity: 0.10; stroke: var(--teal); stroke-opacity: 0.5; }
    .conn { fill: none; stroke-width: 1; }
    .conn-trunk, .conn-head { stroke: var(--fg); stroke-opacity: 0.3; }
    .conn-engram { stroke: var(--teal); stroke-opacity: 0.8; }
    .conn-gate { stroke-dasharray: 3 3; }
    .arrow { stroke: none; fill: var(--teal); fill-opacity: 0.8; }
    tr.role-group td:first-child { color: var(--accent); }
    tr.role-engram td:first-child, tr.role-engram-add td:first-child { color: var(--teal); }
    """
}
