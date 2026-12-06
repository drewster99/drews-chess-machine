import SwiftUI

/// One hash head: its table's rows (the powers of two its algorithm can
/// index) and width, and its remove button.
struct EngramHeadRowView: View {
    let featureSet: EngramFeatureSetDraft
    let head: EngramHeadDraft

    var body: some View {
        @Bindable var head = head
        HStack {
            Picker("Rows", selection: $head.rows) {
                ForEach(EngramHeadDraft.rowChoices(for: featureSet.algorithm, including: head.rows), id: \.self) { rows in
                    Text(EngramHeadDraft.rowsLabel(rows)).tag(rows)
                }
            }
            TextField("Width", value: $head.width, format: .number)
                .monospacedDigit()
                .frame(width: EngramEditorStyle.headWidthFieldWidth)
            Button("Remove head", systemImage: "minus.circle") { featureSet.removeHead(head) }
                .labelStyle(.iconOnly)
                .buttonStyle(.borderless)
                .disabled(featureSet.heads.count <= 1)
        }
    }
}
