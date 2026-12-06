import SwiftUI

/// Where a branch joins the trunk: after the stem, or after a block (its
/// index into the expanded tower), with a caption naming the block's group
/// or why the index is not in the tower. The block field stays on screen,
/// disabled, for `after_stem`, and keeps its value for switching back.
struct EngramInsertionField: View {
    let model: BuildNewModelModel
    let draft: EngramBranchDraft

    var body: some View {
        @Bindable var draft = draft
        Group {
            EngramTokenPicker(title: "Insertion", selection: $draft.insertionPoint)
            TextField("After block", value: $draft.insertionBlockIndex, format: .number)
                .monospacedDigit()
                .disabled(draft.insertionPoint == .afterStem)
            Text(model.engramInsertionCaption(draft.insertion))
                .font(EngramEditorStyle.captionFont)
                .foregroundStyle(EngramEditorStyle.captionColor)
        }
    }
}
