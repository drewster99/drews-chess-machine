import SwiftUI
import XCTest
@testable import DrewsChessMachine

/// A live game's clock redraws exactly when its text changes: once a second
/// above ten seconds, every tenth below, never after it reaches zero or
/// while it is stopped. Each redraw re-renders and re-lays out the whole
/// Lichess Bot window (every section stays mounted), so a clock ticking ten
/// times a second for a whole game kept the bot at ~95% CPU.
final class LichessBotClockScheduleTests: XCTestCase {

    private let receivedAt = Date(timeIntervalSinceReferenceDate: 800_000_000)

    /// The schedule's dates from `start`, at most `limit` of them (a
    /// schedule that never ends shows as `limit`).
    private func dates(_ schedule: LichessBotClockSchedule, from start: Date, limit: Int = 100_000) -> [Date] {
        Array(schedule.entries(from: start, mode: .normal).prefix(limit))
    }

    private func text(_ schedule: LichessBotClockSchedule, at date: Date) -> String {
        LichessBotClockView.format(schedule.remaining(at: date))
    }

    /// Protects: the redraw rate of a running clock above ten seconds.
    /// Fails if: the clock ticks on a fixed short period (it ticked every
    /// 0.1 s, 100 redraws in 10 s) instead of on its text's changes.
    func testRunningClockAboveTenSecondsRedrawsOncePerSecond() {
        let schedule = LichessBotClockSchedule(milliseconds: 300_000, receivedAt: receivedAt, isRunning: true)
        let end = receivedAt.addingTimeInterval(10)
        let inSpan = dates(schedule, from: receivedAt, limit: 1_000).filter { $0 <= end }
        // The start, then 4:59 … 4:50.
        XCTAssertEqual(inSpan.count, 11)
    }

    /// Protects: below ten seconds the clock shows tenths and redraws for each.
    /// Fails if: the tenths stop updating, or redraw more often than they change.
    func testRunningClockBelowTenSecondsRedrawsEveryTenth() {
        let schedule = LichessBotClockSchedule(milliseconds: 5_000, receivedAt: receivedAt, isRunning: true)
        let end = receivedAt.addingTimeInterval(1)
        let inSpan = dates(schedule, from: receivedAt).filter { $0 <= end }
        // The start, then 0:04.9 … 0:04.0.
        XCTAssertEqual(inSpan.count, 11)
    }

    /// Protects: the display is never stale — at every moment it shows what
    /// the clock reads, across the second-to-tenths switch, down to zero.
    /// Fails if: a redraw lands before its change (float truncation in the
    /// remaining time) or a change has no redraw.
    func testEveryChangeOfTheDisplayedTimeIsRedrawn() {
        // Odd milliseconds put the changes off the start's phase.
        for milliseconds in [12_345, 10_000, 3_601_234, 999] {
            let schedule = LichessBotClockSchedule(milliseconds: milliseconds, receivedAt: receivedAt, isRunning: true)
            let start = receivedAt.addingTimeInterval(0.0123)
            let redraws = dates(schedule, from: start)
            var index = 0
            let span = min(milliseconds + 2_000, 20_000)
            for step in 0...span {
                let date = start.addingTimeInterval(Double(step) / 1000)
                while index + 1 < redraws.count && redraws[index + 1] <= date {
                    index += 1
                }
                let shown = text(schedule, at: redraws[index])
                XCTAssertEqual(shown, text(schedule, at: date), "\(milliseconds) ms clock stale \(step) ms after start")
                if shown != text(schedule, at: date) { break }
            }
        }
    }

    /// Protects: a clock at zero stops redrawing.
    /// Fails if: the schedule keeps ticking at 0:00.0 until the server's
    /// next update (an abandoned game's clock waits for the stuck-game grace).
    func testRunningClockStopsRedrawingAtZero() {
        let schedule = LichessBotClockSchedule(milliseconds: 1_000, receivedAt: receivedAt, isRunning: true)
        let all = dates(schedule, from: receivedAt)
        // The start, then 0:00.9 … 0:00.0.
        XCTAssertEqual(all.count, 11)
        XCTAssertEqual(text(schedule, at: all[all.count - 1]), "0:00.0")
    }

    /// Protects: a stopped or unknown clock never redraws on its own.
    /// Fails if: a stopped clock keeps a periodic tick.
    func testStoppedOrUnknownClockRedrawsOnlyOnce() {
        let cases: [(String, LichessBotClockSchedule)] = [
            ("stopped", LichessBotClockSchedule(milliseconds: 300_000, receivedAt: receivedAt, isRunning: false)),
            ("no reading", LichessBotClockSchedule(milliseconds: nil, receivedAt: nil, isRunning: true)),
            ("no receipt time", LichessBotClockSchedule(milliseconds: 300_000, receivedAt: nil, isRunning: true)),
            ("already zero", LichessBotClockSchedule(milliseconds: 0, receivedAt: receivedAt, isRunning: true)),
        ]
        for (name, schedule) in cases {
            XCTAssertEqual(dates(schedule, from: receivedAt, limit: 10).count, 1, name)
        }
    }
}
