import SwiftUI

/// One feature set of a branch: which pattern it keys on, its hash
/// algorithm and seed, and its heads (tables). A branch keeps at least one
/// set and a set at least one head (the remove buttons are disabled there).
struct EngramFeatureSetEditorView: View {
    let branch: EngramBranchDraft
    let featureSet: EngramFeatureSetDraft

    var body: some View {
        @Bindable var featureSet = featureSet
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                EngramTokenPicker(title: "Feature set", selection: $featureSet.featureSet)
                Button("Remove feature set", systemImage: "minus.circle") { branch.removeFeatureSet(featureSet) }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
                    .disabled(branch.featureSets.count <= 1)
            }
            EngramTokenPicker(title: "Hash", selection: $featureSet.algorithm)
            EngramHashSeedField(featureSet: featureSet)
            ForEach(featureSet.heads, id: \.id) { head in
                EngramHeadRowView(featureSet: featureSet, head: head)
            }
            Button("Add head", systemImage: "plus") { featureSet.appendHead() }
        }
        .padding(.vertical, 4)
    }
}
