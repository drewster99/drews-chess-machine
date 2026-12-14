import SwiftUI

/// The Checkpoints tab's controls: choose a history, order the rows, filter by
/// class, page through the rows.
struct AblationCheckpointsToolbarView: View {
    @Bindable var model: AblationCheckpointHistoryModel

    var body: some View {
        HStack(spacing: 12) {
            Button("Open history…") { model.chooseFolder() }
            Picker("Order", selection: $model.order) {
                ForEach(AblationCheckpointHistoryModel.Order.allCases, id: \.id) { order in
                    Text(order.rawValue).tag(order)
                }
            }
            .frame(width: 180)
            ForEach(CheckpointHistory.Classes.all, id: \.1) { entry in
                Toggle(entry.1, isOn: Binding(get: { model.classFilter.contains(entry.0) },
                                              set: { _ in model.toggle(entry.0) }))
                    .toggleStyle(.checkbox)
            }
            Stepper("Page \(model.page + 1) of \(model.pageCount)", value: $model.page, in: 0...(model.pageCount - 1))
                .font(AblationBrowserStyle.numbers)
        }
    }
}
