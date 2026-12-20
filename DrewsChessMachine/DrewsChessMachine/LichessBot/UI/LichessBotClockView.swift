import SwiftUI

/// One player's clock. While it is that player's turn in a live game it
/// counts down locally from the server's last reading; the next server
/// update corrects it.
struct LichessBotClockView: View {
    let milliseconds: Int?
    let receivedAt: Date?
    let isRunning: Bool
    let isOurs: Bool

    /// Inset of the time within its running highlight.
    static let horizontalPadding: CGFloat = 8

    var body: some View {
        // Drawn and ticked by AppKit (`LichessBotClockFaceNSView`): a SwiftUI
        // redraw re-lays out the whole bot window. A clock never wraps: its
        // layout gives up space elsewhere.
        LichessBotClockFace(schedule: LichessBotClockSchedule(milliseconds: milliseconds, receivedAt: receivedAt, isRunning: isRunning))
            .fixedSize()
            .accessibilityElement()
            .accessibilityAddTraits(.isStaticText)
            .accessibilityLabel(isOurs ? "DCM clock" : "Opponent clock")
            .accessibilityValue(Self.format(milliseconds))
    }

    static func format(_ milliseconds: Int?) -> String {
        guard let milliseconds else { return "–:––" }
        let totalSeconds = milliseconds / 1000
        if totalSeconds < 10 {
            return String(format: "0:%02d.%d", totalSeconds, (milliseconds % 1000) / 100)
        }
        if totalSeconds >= 3600 {
            return String(format: "%d:%02d:%02d", totalSeconds / 3600, (totalSeconds / 60) % 60, totalSeconds % 60)
        }
        return String(format: "%d:%02d", totalSeconds / 60, totalSeconds % 60)
    }
}
