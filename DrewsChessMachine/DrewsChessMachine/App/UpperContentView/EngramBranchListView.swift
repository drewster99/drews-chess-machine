import SwiftUI

/// The Engram sections of the Build-New-Model form: one section per branch
/// (header with its remove button, then its fields), then the Add button.
/// Rows are keyed by draft identity (see `BlockGroupDraft`).
struct EngramBranchListView: View {
    let model: BuildNewModelModel

    var body: some View {
        Group {
            ForEach(model.engramBranchDrafts, id: \.id) { draft in
                Section(content: {
                    EngramBranchFieldsView(model: model, draft: draft)
                }, header: {
                    EngramBranchHeaderView(model: model, draft: draft)
                })
            }
            Section("Engram memory") {
                Button("Add Engram branch", systemImage: "plus") { model.appendEngramBranch() }
                    .disabled(model.freeEngramInsertion == nil)
                Text("A branch hashes each square's pattern into learned tables and adds their gated projection "
                     + "to the trunk at its insertion point (documentation/engram.md).")
                    .font(EngramEditorStyle.captionFont)
                    .foregroundStyle(EngramEditorStyle.captionColor)
            }
        }
    }
}
