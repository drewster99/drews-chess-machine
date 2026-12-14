import SwiftUI

/// The model's input planes: index, name, how the plane fills the board, and
/// its group's meaning (`InputEncoding.planes`). Empty for every site but the
/// input planes.
struct AblationInputPlaneTableView: View {
    let planes: [InputPlane]

    var body: some View {
        Grid(alignment: .topLeading, horizontalSpacing: 8, verticalSpacing: 2) {
            ForEach(Array(planes.enumerated()), id: \.offset) { index, plane in
                GridRow {
                    Text(String(format: "%3d", index)).font(AblationBrowserStyle.numbers)
                    Text(plane.name)
                    Text(plane.fill.rawValue).foregroundStyle(.secondary)
                    Text(plane.meaning).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .font(AblationBrowserStyle.caption)
    }
}
