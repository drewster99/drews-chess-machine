//
//  GPUFaultWatchWindowTests.swift
//  DrewsChessMachineTests
//
//  A run's GPU fault watch counts a fault by when it happened, not only by
//  when the ledger recorded it. 2026-12-13: a corpus-replay test run stopped
//  on a "GPU fault" (no save, the run's output never written) because the
//  process's monitor, already polling, recorded during that run a system-log
//  entry another test had written 2.4 minutes before the run started.
//

import XCTest
@testable import DrewsChessMachine

final class GPUFaultWatchWindowTests: XCTestCase {

    /// Protects: a fault the ledger records during a run but that happened
    /// before the run's window (`GPUFaultMonitor.startLookBackSeconds` before
    /// its start) is not the run's: it neither stops it nor appears in its
    /// report.
    /// Fails if: the watch counts every fault recorded after its baseline
    /// sequence regardless of the fault's time (the 2026-12-13 test stop).
    func testAFaultFromBeforeTheRunsWindowRecordedDuringTheRunIsNotTheRuns() {
        let ledger = GPUFaultLedger()
        let watch = GPUFaultWatch(ledger: ledger, monitor: GPUFaultMonitor(ledger: ledger))
        let beforeWindow = watch.windowStart.addingTimeInterval(-84)
        ledger.record(.systemLog(message: "kIOGPUCommandBufferCallbackErrorHang (an earlier incident)"), at: beforeWindow)
        XCTAssertNil(watch.firstFault)
        XCTAssertEqual(watch.faultsSinceStart, [])
        XCTAssertEqual(watch.report(stoppedAtTrainerStep: nil, crashDumps: []).faults, [])
    }

    /// Protects: a fault inside the window (during the load just before the
    /// start, or during the run) is the run's.
    /// Fails if: the window starts at the run's start instead of the look-back
    /// before it, or the filter drops faults during the run.
    func testFaultsInsideTheWindowAreTheRuns() {
        let ledger = GPUFaultLedger()
        let watch = GPUFaultWatch(ledger: ledger, monitor: GPUFaultMonitor(ledger: ledger))
        let duringTheLoad = ledger.record(.systemLog(message: "kIOGPUCommandBufferCallbackErrorHang (during the load)"),
                                          at: watch.windowStart.addingTimeInterval(1))
        let duringTheRun = ledger.record(.submission(stage: "training step", detail: "first=error"))
        XCTAssertEqual(watch.firstFault, duringTheLoad)
        XCTAssertEqual(watch.faultsSinceStart, [duringTheLoad, duringTheRun])
    }

    /// Protects: the watch's window is the monitor's start window, one
    /// look-back for both.
    /// Fails if: the two drift apart (a fault the monitor counts that the
    /// run ignores, or the reverse).
    func testTheWindowStartsOneMonitorLookBackBeforeTheRunsStart() {
        let ledger = GPUFaultLedger()
        let before = Date()
        let watch = GPUFaultWatch(ledger: ledger, monitor: GPUFaultMonitor(ledger: ledger))
        let after = Date()
        XCTAssertGreaterThanOrEqual(watch.windowStart, before.addingTimeInterval(-GPUFaultMonitor.startLookBackSeconds))
        XCTAssertLessThanOrEqual(watch.windowStart, after.addingTimeInterval(-GPUFaultMonitor.startLookBackSeconds))
    }
}
