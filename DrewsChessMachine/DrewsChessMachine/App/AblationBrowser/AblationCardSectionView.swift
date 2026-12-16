import SwiftUI

/// One A11 card field: its title and producer, then its rows, or the field's
/// placeholder ("not available: <reason>", "reading…").
struct AblationCardSectionView: View {
    let section: AblationCardSection

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline) {
                Text(section.title).font(AblationBrowserStyle.sectionTitle)
                Text(section.producer).font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
            }
            Text(section.field.placeholder ?? "")
                .font(AblationBrowserStyle.caption)
                .foregroundStyle(AblationBrowserStyle.unavailable)
                .textSelection(.enabled)
                .frame(height: section.field.placeholder == nil ? 0 : nil)
                .opacity(section.field.placeholder == nil ? 0 : 1)
            AblationCardRowsView(rows: Self.rows(section.field))
        }
    }

    static func rows(_ field: AblationCardField) -> [AblationStatRow] {
        if case .rows(let rows) = field { return rows }
        return []
    }
}
