import SwiftUI

/// Every group's boards for a PNG export: the boards the tab shows, without
/// the window's scroll views and selection.
struct AblationBoardHeatExportView: View {
    let heat: AblationBoardHeat

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("\(heat.frame.rawValue), \(heat.method)").font(AblationBrowserStyle.sectionTitle)
            ForEach(heat.groups, id: \.id) { group in
                AblationBoardHeatExportGroupView(group: group, heat: heat)
            }
        }
    }
}
