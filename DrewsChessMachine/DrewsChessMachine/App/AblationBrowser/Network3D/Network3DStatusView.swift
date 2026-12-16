import SwiftUI

/// What the 3D tab shows over the scene until it is drawn (reading, laying
/// out, or why it is unavailable); invisible once there is no status.
struct Network3DStatusView: View {
    let status: String?

    var body: some View {
        Text(status ?? "")
            .foregroundStyle(.secondary)
            .opacity(status == nil ? 0 : 1)
    }
}
