import SwiftUI

/// The AppKit clock face (`LichessBotClockFaceNSView`) in SwiftUI. Its
/// ticks never reach SwiftUI: only a new reading (a move, a stop) updates
/// it from here.
struct LichessBotClockFace: NSViewRepresentable {
    let schedule: LichessBotClockSchedule

    func makeNSView(context: Context) -> LichessBotClockFaceNSView {
        LichessBotClockFaceNSView(schedule: schedule)
    }

    func updateNSView(_ clockFace: LichessBotClockFaceNSView, context: Context) {
        clockFace.schedule = schedule
    }
}
