import SwiftUI

/// The header of one Engram branch's section: its name and its remove
/// button, acting on the branch's draft by identity.
struct EngramBranchHeaderView: View {
    let model: BuildNewModelModel
    let draft: EngramBranchDraft

    var body: some View {
        HStack {
            Text("Engram branch \(draft.name)")
            Spacer()
            Button("Remove branch", systemImage: "trash") { model.removeEngramBranch(draft) }
                .labelStyle(.iconOnly)
                .buttonStyle(.borderless)
                .help("Remove this Engram branch")
        }
    }
}
