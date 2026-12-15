import SwiftUI

/// One group's boards in a PNG export: side by side at full width, with no
/// scroll view (`ImageRenderer` draws a scroll view's content clipped) and
/// nothing to select.
struct AblationBoardHeatExportGroupView: View {
    let group: AblationBoardHeat.Group
    let heat: AblationBoardHeat

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(group.id).font(AblationBrowserStyle.sectionTitle)
            HStack(alignment: .top, spacing: 18) {
                ForEach(group.boards, id: \.id) { board in
                    AblationBoardHeatView(model: nil, board: board, heat: heat)
                }
            }
        }
    }
}
