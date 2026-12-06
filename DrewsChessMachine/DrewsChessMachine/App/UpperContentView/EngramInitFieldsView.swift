import SwiftUI

/// A branch's initial values: its tables (normal with a std, or zero), its
/// value projection W_V (zero, standard He, or normal with a std) and its
/// key projection W_K (used only by a gate that reads a key). A std field
/// stays on screen, disabled, for a style without one.
struct EngramInitFieldsView: View {
    let draft: EngramBranchDraft

    var body: some View {
        @Bindable var draft = draft
        Group {
            EngramTokenPicker(title: "Table init", selection: $draft.tableInitStyle)
            TextField("Table std", value: $draft.tableInitStd, format: .number)
                .monospacedDigit()
                .disabled(draft.tableInitStyle != .normal)
            EngramTokenPicker(title: "Value init (W_V)", selection: $draft.valueInitKind)
            TextField("Value std", value: $draft.valueInitStd, format: .number)
                .monospacedDigit()
                .disabled(draft.valueInitKind != .normal)
            EngramTokenPicker(title: "Key init (W_K)", selection: $draft.keyInit)
                .disabled(!draft.gate.hasKeyProjection)
        }
    }
}
