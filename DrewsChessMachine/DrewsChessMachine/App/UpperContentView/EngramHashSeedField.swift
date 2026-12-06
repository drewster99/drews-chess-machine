import SwiftUI

/// A feature set's hash seed: derived from the model's init seed when the
/// model is built, or stated (a decimal UInt64). The text field stays on
/// screen, disabled while derived; the caption says what the seed will be
/// or why the text is refused.
struct EngramHashSeedField: View {
    let featureSet: EngramFeatureSetDraft

    var body: some View {
        @Bindable var featureSet = featureSet
        let entry = featureSet.seedEntry
        Group {
            EngramTokenPicker(title: "Hash seed", selection: $featureSet.seedMode)
            TextField("Seed", text: $featureSet.seedText, prompt: Text("decimal, 0 to \(UInt64.max)"))
                .monospacedDigit()
                .disabled(featureSet.seedMode == .derivedFromInitSeed)
            Text(Self.caption(entry))
                .font(EngramEditorStyle.captionFont)
                .foregroundStyle(entry.isInvalid ? EngramEditorStyle.errorColor : EngramEditorStyle.captionColor)
        }
    }

    static func caption(_ entry: EngramHashSeedEntry) -> String {
        switch entry {
        case .derivedFromInitSeed: return "Derived from the model's init seed at Build (shown in the [ARCH] line)"
        case .stated(let seed): return "Seed \(seed)"
        case .invalid(let reason): return reason
        }
    }
}

extension EngramHashSeedEntry {
    var isInvalid: Bool {
        if case .invalid = self { return true }
        return false
    }
}
