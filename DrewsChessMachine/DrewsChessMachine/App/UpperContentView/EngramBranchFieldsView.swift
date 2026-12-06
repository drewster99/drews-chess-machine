import SwiftUI

/// One Engram branch's fields: name, insertion point, placement, each
/// feature set with its hash and heads, the inits, gate and storage. Every
/// value is checked by `NetworkArchitecture.validate()` through the model's
/// `validationError`; nothing here repairs a value.
struct EngramBranchFieldsView: View {
    let model: BuildNewModelModel
    let draft: EngramBranchDraft

    var body: some View {
        @Bindable var draft = draft
        Group {
            TextField("Name", text: $draft.name)
            EngramInsertionField(model: model, draft: draft)
            LabeledContent("Placement", value: draft.placement.rawValue)
            ForEach(draft.featureSets, id: \.id) { featureSet in
                EngramFeatureSetEditorView(branch: draft, featureSet: featureSet)
            }
            Button("Add feature set", systemImage: "plus") { draft.appendFeatureSet() }
                .disabled(draft.unusedFeatureSets.isEmpty)
            EngramInitFieldsView(draft: draft)
            EngramTokenPicker(title: "Gate", selection: $draft.gate)
            EngramTokenPicker(title: "Storage", selection: $draft.storage)
        }
    }
}
