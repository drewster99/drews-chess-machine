import SwiftUI

/// One site's (or one channel's) boards: each rank's, each file's and each
/// square's pass, side by side, scrolling sideways when the column is
/// narrower than the three.
struct AblationBoardHeatSiteView: View {
    let model: AblationBrowserModel
    let group: AblationBoardHeat.Group
    let heat: AblationBoardHeat

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(group.id).font(AblationBrowserStyle.sectionTitle)
            ScrollView(.horizontal) {
                HStack(alignment: .top, spacing: 18) {
                    ForEach(group.boards, id: \.id) { board in
                        AblationBoardHeatView(model: model, board: board, heat: heat)
                    }
                }
            }
        }
    }
}
