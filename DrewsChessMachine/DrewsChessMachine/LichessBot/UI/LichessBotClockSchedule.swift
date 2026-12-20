import Foundation
import SwiftUI

/// When a player's clock (`LichessBotClockFaceNSView`) must redraw: at the
/// start, then exactly when its text changes — each second while it shows
/// whole seconds, each tenth below ten seconds — and never once it reads
/// zero or while it is stopped.
///
/// Why not a fixed period: the clock ticked every 0.1 s for the whole of
/// every game, and while it was a SwiftUI view each tick updated and re-laid
/// out the whole Lichess Bot window (every section stays mounted so its
/// state survives switching), so the bot sat at ~95% CPU of main-thread
/// layout while a game was in progress, the window lagged, and a clock at
/// zero kept ticking until the server's next word. Nine of every ten of
/// those ticks drew the same text. The clock face is now drawn by AppKit,
/// which redraws only itself, and this schedule keeps it to the redraws
/// that change what it shows.
///
/// The one definition of the clock's countdown: the face reads the time it
/// shows through `remaining(at:)`, so a redraw date and the text drawn at it
/// can't disagree. It stays a `TimelineSchedule`, whose `entries` the tests
/// walk.
struct LichessBotClockSchedule: TimelineSchedule, Sendable, Equatable {
    /// The server's last reading of the clock.
    let milliseconds: Int?
    /// When that reading arrived.
    let receivedAt: Date?
    /// Whether this clock is counting down now.
    let isRunning: Bool

    /// Below this the clock shows tenths (`LichessBotClockView.format`).
    static let tenthsBelowMilliseconds = 10_000

    /// Tolerance, in milliseconds, when counting the whole milliseconds
    /// elapsed. A redraw date lands exactly on the moment its text changes,
    /// but a `Date` around now holds about 0.1 µs of precision, so the
    /// elapsed time read back at that date can fall a hair short of the
    /// whole millisecond it was computed from; truncating it would draw the
    /// old text and leave it up for a whole second (or tenth). One
    /// microsecond covers that error and moves the display imperceptibly.
    private static let elapsedToleranceMilliseconds: Double = 0.001

    /// The clock's time at `date`: the reading counted down by the whole
    /// milliseconds elapsed since its arrival while running, never below
    /// zero and never above the reading; nil when there is no reading.
    func remaining(at date: Date) -> Int? {
        guard let milliseconds else { return nil }
        guard isRunning, let receivedAt else { return milliseconds }
        let elapsedMilliseconds = max(0, Int((date.timeIntervalSince(receivedAt) * 1000 + Self.elapsedToleranceMilliseconds).rounded(.down)))
        return max(0, milliseconds - elapsedMilliseconds)
    }

    /// The first moment after `date` at which the displayed text changes;
    /// nil when it never changes again on its own (stopped, no reading, or
    /// already showing its last value).
    func nextDisplayChange(after date: Date) -> Date? {
        guard isRunning, let milliseconds, let receivedAt, let remaining = remaining(at: date) else { return nil }
        // The largest remaining time below `remaining` that shows different
        // text: one millisecond under the current second (or tenth).
        let unit = remaining >= Self.tenthsBelowMilliseconds ? 1000 : 100
        let target = (remaining / unit) * unit - 1
        guard target >= 0 else { return nil }
        // `remaining(at:)` reaches `target` once the whole milliseconds
        // elapsed reach `milliseconds - target`.
        return receivedAt.addingTimeInterval(Double(milliseconds - target) / 1000)
    }

    func entries(from startDate: Date, mode: TimelineScheduleMode) -> Entries {
        Entries(schedule: self, upcoming: startDate)
    }

    /// The start date, then each display change; finite once the clock
    /// stops changing.
    struct Entries: Sequence, IteratorProtocol, Sendable {
        let schedule: LichessBotClockSchedule
        var upcoming: Date?

        mutating func next() -> Date? {
            guard let current = upcoming else { return nil }
            upcoming = schedule.nextDisplayChange(after: current)
            return current
        }
    }
}
