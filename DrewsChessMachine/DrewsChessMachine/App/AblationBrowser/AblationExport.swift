import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// Export (`NETWORK_INSIGHT_PLAN.md` S2): every browser table as CSV and
/// every map and grid as PNG. A table view builds its `Table` from the same
/// rows it shows, so the file holds what is on screen; a map or grid is
/// rendered by `ImageRenderer` from the view itself.
enum AblationExport {
    /// A table as text: a header and rows of the same width.
    struct Table: Equatable, Sendable {
        let header: [String]
        let rows: [[String]]
    }

    enum ExportError: Error, LocalizedError {
        case ragged(row: Int, columns: Int, header: Int)
        case render

        var errorDescription: String? {
            switch self {
            case .ragged(let row, let columns, let header): return "table row \(row) has \(columns) columns, the header \(header)"
            case .render: return "the view did not render"
            }
        }
    }

    /// RFC 4180 CSV: comma-separated, CRLF line ends, a field quoted when it
    /// holds a comma, quote, CR or LF, quotes doubled.
    static func csv(_ table: Table) throws -> Data {
        for (index, row) in table.rows.enumerated() where row.count != table.header.count {
            throw ExportError.ragged(row: index, columns: row.count, header: table.header.count)
        }
        func field(_ text: String) -> String {
            // Scalars, not Characters: "\r\n" is one Character, equal to neither "\r" nor "\n".
            guard text.unicodeScalars.contains(where: { $0 == "," || $0 == "\"" || $0 == "\r" || $0 == "\n" }) else { return text }
            return "\"" + text.replacingOccurrences(of: "\"", with: "\"\"") + "\""
        }
        let lines = ([table.header] + table.rows).map { $0.map(field).joined(separator: ",") }
        return Data((lines.joined(separator: "\r\n") + "\r\n").utf8)
    }

    /// `view` rendered at `scale` as PNG data.
    @MainActor
    static func png<Content: View>(_ view: Content, scale: CGFloat = 2) throws -> Data {
        let renderer = ImageRenderer(content: view)
        renderer.scale = scale
        guard let image = renderer.cgImage else { throw ExportError.render }
        let bitmap = NSBitmapImageRep(cgImage: image)
        guard let data = bitmap.representation(using: .png, properties: [:]) else { throw ExportError.render }
        return data
    }

    /// Asks where to save `data` (an existing file is replaced only after
    /// the save panel's own confirmation, and only if it is still the file
    /// the panel named) and writes it through `FileSafety`.
    @MainActor
    static func save(_ data: Data, suggestedName: String, type: UTType) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedName
        panel.allowedContentTypes = [type]
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let existing = try FileSafety.existingItem(at: url)
            try FileSafety.publishOrReplace(data, at: url, inspectedIdentity: existing?.identity)
        } catch {
            let alert = NSAlert()
            alert.messageText = "Export failed"
            alert.informativeText = "\(url.path): \(error.localizedDescription)"
            alert.runModal()
        }
    }

    /// Saves `table` as CSV (a malformed table shows why instead).
    @MainActor
    static func saveCSV(_ table: Table, suggestedName: String) {
        do {
            save(try csv(table), suggestedName: suggestedName, type: .commaSeparatedText)
        } catch {
            report(error)
        }
    }

    /// Saves `view` as PNG.
    @MainActor
    static func savePNG<Content: View>(_ view: Content, suggestedName: String) {
        do {
            save(try png(view), suggestedName: suggestedName, type: .png)
        } catch {
            report(error)
        }
    }

    @MainActor
    private static func report(_ error: Error) {
        let alert = NSAlert()
        alert.messageText = "Export failed"
        alert.informativeText = error.localizedDescription
        alert.runModal()
    }
}
