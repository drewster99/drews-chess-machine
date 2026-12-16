import SwiftUI

/// The 3D tab's slice: everything, one channel of every site, or one square
/// of every site with squares (named in the mover's frame as R6 names them).
struct Network3DSliceControlsView: View {
    let tab: Network3DTabModel

    var body: some View {
        HStack(spacing: 12) {
            Network3DSliceKindPickerView(tab: tab)
            Network3DChannelStepperView(tab: tab)
            Network3DSquarePickerView(tab: tab)
            Spacer()
        }
        .font(AblationBrowserStyle.caption)
    }
}
