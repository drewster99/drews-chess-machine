import SwiftUI

/// A board's file letters under its last rank (after the rank labels' column).
struct AblationBoardHeatFileLabelsView: View {
    let labels: [String]

    var body: some View {
        GridRow {
            Text("")
            ForEach(labels, id: \.self) { label in
                Text(label).font(AblationBrowserStyle.caption).frame(width: 18)
            }
        }
    }
}
