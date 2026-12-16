import SwiftUI

/// The quantity the 3D view's colour and size come from (the run's
/// available ones, `Network3DQuantity.available`).
struct Network3DQuantityPickerView: View {
    @Bindable var tab: Network3DTabModel

    var body: some View {
        Picker("Colour by", selection: $tab.quantity) {
            ForEach(tab.quantities, id: \.id) { (quantity: Network3DQuantity) in
                Text(quantity.title).tag(quantity)
            }
        }
        .frame(maxWidth: 360)
    }
}
