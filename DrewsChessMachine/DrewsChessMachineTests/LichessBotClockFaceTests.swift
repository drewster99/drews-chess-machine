import AppKit
import XCTest
@testable import DrewsChessMachine

/// The AppKit clock face redraws itself at each tick without a layout pass;
/// it asks for layout only when its text's size changes, which a tick of the
/// same text length must never do (a size change on every tick would re-lay
/// out the whole bot window again, the cost the face exists to avoid).
@MainActor
final class LichessBotClockFaceTests: XCTestCase {

    private func face(milliseconds: Int?, elapsedSeconds: TimeInterval = 0, isRunning: Bool = true) -> LichessBotClockFaceNSView {
        LichessBotClockFaceNSView(schedule: schedule(milliseconds: milliseconds, elapsedSeconds: elapsedSeconds, isRunning: isRunning))
    }

    private func schedule(milliseconds: Int?, elapsedSeconds: TimeInterval, isRunning: Bool = true) -> LichessBotClockSchedule {
        LichessBotClockSchedule(milliseconds: milliseconds, receivedAt: Date().addingTimeInterval(-elapsedSeconds), isRunning: isRunning)
    }

    /// Protects: a running clock keeps its size while its text keeps its
    /// length (4:59 … 4:50, 0:09.9 … 0:00.0), so ticks need no layout.
    /// Fails if: the face's size follows the digits drawn (a proportional
    /// font, or a size measured from anything but the text's length).
    func testSizeIsStableWhileTheTextKeepsItsLength() {
        let clock = face(milliseconds: 300_000)
        let minutes = clock.intrinsicContentSize
        for elapsed in [1.5, 3.2, 7.7, 9.1] {
            clock.schedule = schedule(milliseconds: 300_000, elapsedSeconds: elapsed)
            XCTAssertEqual(clock.intrinsicContentSize, minutes, "after \(elapsed) s")
        }
        clock.schedule = schedule(milliseconds: 9_900, elapsedSeconds: 0)
        let tenths = clock.intrinsicContentSize
        for elapsed in [0.15, 2.35, 9.85] {
            clock.schedule = schedule(milliseconds: 9_900, elapsedSeconds: elapsed)
            XCTAssertEqual(clock.intrinsicContentSize, tenths, "after \(elapsed) s")
        }
    }

    /// Protects: the face grows and shrinks with its text's length (5:00 →
    /// 0:09.9 → 1:06:40 → no reading), so a longer text is never clipped.
    /// Fails if: the size is fixed at the first text's.
    func testSizeFollowsTheTextLength() {
        let clock = face(milliseconds: 300_000)
        let minutes = clock.intrinsicContentSize
        clock.schedule = schedule(milliseconds: 9_900, elapsedSeconds: 0)
        let tenths = clock.intrinsicContentSize
        XCTAssertGreaterThan(tenths.width, minutes.width, "0:09.9 is two characters longer than 5:00")
        clock.schedule = schedule(milliseconds: 4_000_000, elapsedSeconds: 0)
        XCTAssertGreaterThan(clock.intrinsicContentSize.width, tenths.width, "1:06:40 is longer than 0:09.9")
        XCTAssertEqual(clock.intrinsicContentSize.height, minutes.height)
        clock.schedule = schedule(milliseconds: nil, elapsedSeconds: 0, isRunning: false)
        XCTAssertLessThan(clock.intrinsicContentSize.width, tenths.width, "–:–– is shorter than 0:09.9")
    }
}
