import SwiftUI

/// The unit index a channel slice shows (enabled for a channel slice once
/// the scene is laid out).
struct Network3DChannelStepperView: View {
    @Bindable var tab: Network3DTabModel

    var body: some View {
        Stepper("Channel \(tab.sliceChannel)", value: $tab.sliceChannel, in: tab.channelSliceRange)
            .disabled(!tab.channelSliceEnabled)
    }
}
