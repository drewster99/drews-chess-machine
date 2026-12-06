//
//  ModelStructureText.swift
//  DrewsChessMachine
//
//  The `--model-structure` text (`MODEL_STRUCTURE_VIEW_PLAN.md`): a
//  `ModelStructureReport` as plain text — the source's facts, then every
//  section of the `ArchitectureDescription` the diagram draws (same lines,
//  same counts), the Engram head table, and the total.
//

import Foundation

enum ModelStructureText {

    /// Indent of a section's title; its other lines go one level deeper.
    private static let titleIndent = "  "
    private static let lineIndent = "      "

    static func render(_ report: ModelStructureReport) -> String {
        let description = report.description
        var out: [String] = ["Model structure: \(report.sourceName)", ""]
        out.append(contentsOf: factLines(report.facts))
        out.append("")
        out.append("Trunk")
        out.append(contentsOf: description.trunk.flatMap(sectionLines))
        out.append("")
        out.append("Heads")
        out.append(contentsOf: description.heads.flatMap(sectionLines))
        if !description.engramBranches.isEmpty {
            out.append("")
            out.append("Engram branches")
            out.append(contentsOf: description.engramBranches.map(\.section).flatMap(sectionLines))
            out.append("")
            out.append("Engram tables")
            out.append(contentsOf: engramTableLines(description.engramBranches))
        }
        out.append("")
        out.append(description.totalLine)
        return out.joined(separator: "\n") + "\n"
    }

    /// `label  value`, labels padded to one column; a value of several
    /// lines (a label typed with a line break) keeps the value column.
    static func factLines(_ facts: [ModelStructureReport.Fact]) -> [String] {
        let width = facts.map(\.label.count).max() ?? 0
        let continuation = "\n" + titleIndent + String(repeating: " ", count: width + 2)
        return facts.map { fact in
            let value = fact.value.split(separator: "\n", omittingEmptySubsequences: false).joined(separator: continuation)
            return titleIndent + fact.label.padding(toLength: width, withPad: " ", startingAt: 0) + "  " + value
        }
    }

    /// The title, then every other line one level deeper.
    static func sectionLines(_ section: ArchitectureDescription.Section) -> [String] {
        section.lines.enumerated().map { index, line in
            (index == 0 ? titleIndent : lineIndent) + line.text
        }
    }

    /// One row per head of every branch, columns aligned, numbers right
    /// aligned.
    static func engramTableLines(_ branches: [ArchitectureDescription.EngramBranchDescription]) -> [String] {
        let header = ["branch", "set", "feature set", "table", "rows", "width", "elements", "word", "bits"]
        var rows: [[String]] = []
        for branch in branches {
            for head in branch.heads {
                rows.append([
                    branch.name, "\(head.featureSetIndex)", head.featureSet.rawValue, "table\(head.globalHead)",
                    head.rows.formatted(.number), "\(head.width)", head.tableElements.formatted(.number),
                    "\(head.hashWord)", "\(head.bitOffset)..<\(head.bitOffset + head.bitCount)",
                ])
            }
        }
        let rightAligned: Set<Int> = [1, 4, 5, 6, 7]
        let widths = header.indices.map { column in
            ([header] + rows).map { $0[column].count }.max() ?? 0
        }
        func line(_ cells: [String]) -> String {
            titleIndent + cells.enumerated().map { column, cell in
                // The last column is not padded, so no line ends in spaces.
                let pad = column == header.count - 1 && !rightAligned.contains(column)
                    ? "" : String(repeating: " ", count: widths[column] - cell.count)
                return rightAligned.contains(column) ? pad + cell : cell + pad
            }.joined(separator: "  ")
        }
        return [line(header)] + rows.map(line)
    }
}
