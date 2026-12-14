import SwiftUI

/// The column groups over a theme grid (tactics, mates, …), each as wide as
/// its columns.
struct AblationThemeGridGroupsView: View {
    let grid: AblationThemeTables.Grid?

    var body: some View {
        HStack(spacing: 0) {
            ForEach(grid?.groups ?? [], id: \.group) { group in
                Text(group.group.title)
                    .font(AblationBrowserStyle.caption)
                    .lineLimit(1)
                    .frame(width: CGFloat(group.count) * AblationThemeGridCanvasView.cellWidth, alignment: .leading)
                    .help(group.group.title)
                    .overlay(alignment: .leading) { Rectangle().fill(AblationBrowserStyle.neutral).frame(width: 1) }
            }
        }
        .frame(height: AblationThemeGridCanvasView.headerHeight)
    }
}
