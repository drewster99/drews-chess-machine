import SwiftUI

/// Which slice the 3D view shows.
struct Network3DSliceKindPickerView: View {
    @Bindable var tab: Network3DTabModel

    var body: some View {
        Picker("Slice", selection: $tab.sliceKind) {
            ForEach(Network3DTabModel.SliceKind.allCases, id: \.id) { (kind: Network3DTabModel.SliceKind) in
                Text(kind.rawValue).tag(kind)
            }
        }
        .pickerStyle(.segmented)
        .frame(maxWidth: 300)
    }
}
