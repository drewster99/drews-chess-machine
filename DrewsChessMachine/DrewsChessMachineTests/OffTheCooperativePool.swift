//
//  OffTheCooperativePool.swift
//  DrewsChessMachineTests
//
//  Long synchronous work called from an async test — building a Metal
//  network or trainer, decoding a checkpoint, a blocking GPU readback — run
//  on a GCD queue, the way the app runs it.
//

import Foundation

/// Runs `work` on a global dispatch queue and resumes the calling task with
/// its result or error.
///
/// Why: Swift concurrency's cooperative pool has one thread per core and
/// expects every job on it to keep making progress. Building an MPSGraph,
/// compiling it, or waiting on a command buffer can hold a thread for
/// seconds; inside an async test that starves every other task of the test
/// process (and hides the same mistake in the code under test, which the
/// project forbids: CLAUDE.md "No long synchronous work inside a `Task`").
func runOffTheCooperativePool<T: Sendable>(_ work: @escaping @Sendable () throws -> T) async throws -> T {
    try await withCheckedThrowingContinuation { continuation in
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                continuation.resume(returning: try work())
            } catch {
                continuation.resume(throwing: error)
            }
        }
    }
}
