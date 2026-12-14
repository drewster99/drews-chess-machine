import SwiftUI

/// What Compare compares: the mode, the unit names, the method, and the
/// other checkpoint's run folder.
struct AblationCompareFormView: View {
    @Bindable var compare: AblationCompareModel
    let run: AblationRun

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Picker("Compare", selection: $compare.mode) {
                ForEach(AblationCompareModel.Mode.allCases) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)
            TextField(compare.mode == .twoUnits ? "Unit A (e.g. block2.state.ch011)" : "Unit (e.g. block2.state.ch011)",
                      text: $compare.unitA)
            TextField("Unit B", text: $compare.unitB)
                .disabled(compare.mode != .twoUnits)
                .opacity(compare.mode == .twoUnits ? 1 : 0.4)
            Picker("Method", selection: $compare.method) {
                ForEach(run.manifest.methods, id: \.self) { Text($0).tag($0) }
            }
            .disabled(compare.mode == .twoMethods)
            AblationCompareOtherRunView(compare: compare)
            Button(compare.computing ? "Comparing…" : "Compare") { compare.compare(run: run) }
                .disabled(compare.computing || compare.unitA.isEmpty)
        }
        .frame(maxWidth: 520, alignment: .leading)
    }
}
