import SwiftUI

/// One unit beside the selected one: its name (selects its pass), r, the
/// baseline percentile and the tag-profile correlation, digits aligned.
struct AblationNeighbourRowView: View {
    let row: AblationSimilarityModel.Row
    let model: AblationBrowserModel
    let method: String?

    var body: some View {
        HStack(spacing: 8) {
            Button(row.unit) { if let method { model.selectedPassID = "\(row.unit).\(method)" } }
                .buttonStyle(.link)
                .frame(width: 190, alignment: .leading)
            Text(String(format: "%+.3f", row.r))
                .foregroundStyle(row.r >= 0 ? AblationBrowserStyle.similar : AblationBrowserStyle.dissimilar)
                .frame(width: 60, alignment: .trailing)
            Text(String(format: "%5.1f%%", row.percentile)).frame(width: 60, alignment: .trailing)
            Text(row.profileR.map { String(format: "%+.2f", $0) } ?? "n/a").frame(width: 50, alignment: .trailing)
        }
        .font(AblationBrowserStyle.numbers)
    }
}
