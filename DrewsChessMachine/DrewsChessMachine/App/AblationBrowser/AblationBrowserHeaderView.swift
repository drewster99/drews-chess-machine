import SwiftUI

/// The run's identity and the zero / mean toggle.
struct AblationBrowserHeaderView: View {
    let run: AblationRun
    @Binding var method: String

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 16) {
            Text(run.manifest.modelID).font(AblationBrowserStyle.title)
            Text("set \(run.manifest.set.id) · \(run.manifest.set.puzzles) puzzles · \(run.passes.count) passes · build \(run.manifest.build)")
                .font(AblationBrowserStyle.caption)
                .foregroundStyle(.secondary)
            Spacer()
            Picker("Method", selection: $method) {
                ForEach(run.manifest.methods, id: \.self) { Text($0.capitalized).tag($0) }
            }
            .pickerStyle(.segmented)
            .frame(width: 180)
        }
    }
}
