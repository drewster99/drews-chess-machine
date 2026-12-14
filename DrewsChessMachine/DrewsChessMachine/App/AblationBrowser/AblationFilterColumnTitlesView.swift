import SwiftUI

/// The filter table's column titles, aligned with `AblationFilterRowView`.
struct AblationFilterColumnTitlesView: View {
    var body: some View {
        HStack {
            Text("Unit").frame(maxWidth: .infinity, alignment: .leading)
            Text("Δ solved").frame(width: 64, alignment: .trailing)
            Text("Lost / gained").frame(width: 96, alignment: .trailing)
            Text("Δ pts").frame(width: 52, alignment: .trailing)
            Text("q").frame(width: 64, alignment: .trailing)
            Text("Contrast (q)").frame(width: 130, alignment: .trailing)
            Text("Overall").frame(width: 56, alignment: .trailing)
        }
        .font(AblationBrowserStyle.caption)
        .foregroundStyle(.secondary)
    }
}
