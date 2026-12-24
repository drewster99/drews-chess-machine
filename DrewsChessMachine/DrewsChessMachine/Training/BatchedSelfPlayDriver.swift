import Foundation
import os

// MARK: - Batched Self-Play Driver (tick-based)

/// Single-task self-play driver that advances K concurrent games in
/// lockstep, one ply per "tick".
///
/// **Topology.** One Swift task runs the outer loop. Each tick, the
/// driver encodes K active games' board positions into a shared
/// per-tick scratch (parallel across P CPU workers), issues a single
/// batched `network.evaluateBatched(...)` call, samples + applies one
/// move per game (parallel across P), and runs a serial game-end
/// pass that flushes completed games to the replay buffer and resets
/// the slot. Per-game state lives on an `ActiveGame`. No actor
/// barrier, no per-game Tasks, no `expectedSlotCount` coordination
/// dance.
///
/// **History.** Replaced an earlier "one unstructured `Task` per
/// concurrent game + `BatchedMoveEvaluationSource` actor barrier"
/// design that pre-allocated per-`MPSChessPlayer` board-history
/// scratch per slot (sizes that grew prohibitive at high K) and
/// required a delicate ordering protocol around
/// `setExpectedSlotCount` on every Stepper-driven grow/shrink. The
/// tick model collapses both costs.
///
/// **The tick loop.** One iteration of `runOneTick`:
///
/// 1. Parallel-encode the current position of each of K games into
///    the driver-owned `tickScratch` buffer, distributed across P
///    worker tasks via `withTaskGroup`. P defaults to
///    `ProcessInfo.processInfo.activeProcessorCount`.
/// 2. Issue one batched `network.evaluateBatched(...)` call. The
///    consume closure memcpy's the full K-position policy slice into
///    the driver's `policyResultScratch` and the K value scalars into
///    `valueResultScratch`, reads each slot's pDraw from the W/D/L
///    softmax (the closure's third arg) inline to update the
///    per-game draw-watch streak counter on `ActiveGame`, then
///    returns. (Doing the policy sample inside `consume` would
///    serialize the K samples on the network's executionQueue;
///    copying policy/value out and resuming the driver task lets the
///    next step parallelize. The draw-watch read is O(1) per slot
///    so it's cheap to do inline here, where the WDL buffer aliases
///    the network's scratch and isn't valid past the closure.)
/// 3. Parallel sample + apply: P worker tasks each handle a strided
///    slice of K games. For each game: call
///    `MoveSampler.sampleMove(...)` on its policy slice (with its
///    own slice of `samplerProbsScratch` / `samplerEtaScratch`),
///    record the ply on the `ActiveGame`, apply the move via
///    `engine.applyMoveAndAdvance(_:)`. K samples done concurrently.
/// 4. Game-end pass: serial walk over `games[0..<K]`. For each
///    game that terminated (engine.result != nil) or hit max-plies:
///    record stats, apply draw-keep filter, flush to the replay
///    buffer, reset the slot with a freshly-read
///    `TrainingParameters.shared.selfPlayMaxPliesPerGame` cap and
///    the current `scheduleBox.selfPlay`.
/// 5. Optional replay-ratio throttle (proportional to how many
///    games finished this tick — preserves the integrated rate of
///    the legacy per-game sleep).
/// 6. Inform the controller of the tick: `recordSelfPlayBarrierTick(...)`.
///
/// **Live-display path.** When K == 1, after sampling each move the
/// driver also calls `gameWatcher?.onMoveApplied(...)` and at game-end
/// `gameWatcher?.onGameEnded(...)` — same shape the legacy delegate
/// path emitted, just without the `ChessMachine` indirection. K > 1
/// suppresses these calls (matches the legacy driver's
/// `liveDisplay = countBox.count == 1` check).
///
/// **Live K change.** `games.count` is the live worker count. Grow:
/// `append` new `ActiveGame`s (and grow scratch if K exceeds the
/// current capacity). Shrink: `removeLast` the tail games (in-flight
/// partial plies are dropped — matches the legacy driver's
/// cancellation-mid-game behavior). No `expectedSlotCount` to
/// coordinate, no Task cancellations, no deadlock window.
///
/// **Arena pause.** Polled at top of every loop iteration. On request:
/// drop all in-flight games (no flush), `pauseGate.markWaiting()`,
/// spin until `!pauseGate.isRequestedToPause`, `pauseGate.markRunning()`.
/// Mirrors the legacy driver's pause semantics exactly.
///
/// **Self-play vs arena.** This driver is self-play-only: all
/// `ActiveGame`s get both their `whiteNetwork` and `blackNetwork`
/// set to the same champion `network`, so the K-position batch
/// collapses to a single `evaluateBatched` call per tick. The
/// arena equivalent (`TickTournamentDriver`) carries different
/// networks per side and partitions K games by current-side network
/// into per-network sub-batches.
/// The self-play games a pause dropped: how many were in progress and the
/// plies they had played. Every pause — an arena, a session save — drops the
/// games in progress without flushing them, so none of their positions reach
/// the replay buffer and a save taken during the pause holds none of them
/// (determinism plan C1 #11). Their serials were already drawn, so the games
/// started after the pause take new streams, in a resumed run as in the
/// uninterrupted one.
struct DroppedInFlightGames: Sendable, Equatable {
    let games: Int
    let plies: Int
}

final class BatchedSelfPlayDriver: @unchecked Sendable {

    // MARK: - Dependencies

    let network: ChessMPSNetwork
    let buffer: ReplayBuffer
    let statsBox: ParallelWorkerStatsBox
    let diversityTracker: GameDiversityTracker
    let countBox: WorkerCountBox
    let pauseGate: WorkerPauseGate
    let gameWatcher: GameWatcher?
    let scheduleBox: SamplingScheduleBox
    /// What the most recent pause dropped (`DroppedInFlightGames`), written
    /// by the driver when it pauses and read by the pauser — the session
    /// save path logs it. Nil until the first pause.
    let pauseDrops: SyncBox<DroppedInFlightGames?>
    let replayRatioController: ReplayRatioController?
    /// Stealth-mode per-game `pDraw` monitor. Optional so a session
    /// can be wired without one (the no-monitor path is a cheap nil
    /// check per ply inside the consume closure). Set by
    /// `SessionController` at session start. See
    /// `Training/DrawWatchTracker.swift` + `DRAW_WATCH_PLAN.md`.
    let drawWatchTracker: DrawWatchTracker?

    /// Optional self-play game recorder. When set (by `SessionController` at
    /// run start, gated on `recordSelfPlayGames`), every kept post-filter game
    /// is tee'd into the corpus. nil ⇒ recording off (a cheap nil check).
    let corpusRecorder: CorpusRecorder?

    /// The run's named streams. Each game draws from
    /// `selfplay.game.<serial>`, with serials from `gameSerials` handed out in
    /// slot order on the driver task (grow path and game-end pass), never in
    /// the parallel sample pass — so a game's moves do not depend on K, on
    /// its slot, or on task completion order.
    let randomStreams: DCMRandomStreams
    let gameSerials: GameSerialCounter

    // MARK: - Private state (driver-task-owned, no lock needed)

    private var games: [ActiveGame] = []
    private var nextWorkerId: UInt16 = 0

    /// Live-tunable self-play params, refreshed off the hot path by
    /// `run()`'s refresh task and read lock-free by `runOneTick` /
    /// `handleGameEnds` / the grow path. The initial value here is a
    /// never-triggers placeholder (draw-watch off, no ply cap); `run()`
    /// overwrites it with `SelfPlayLiveParams.current()` before the first
    /// tick, so the placeholder is never used for production. See
    /// `SelfPlayLiveParams`.
    private let liveParamsBox = SyncBox<SelfPlayLiveParams>(
        SelfPlayLiveParams(
            maxPlies: 1000,
            drawWatchThreshold: 1.0,
            drawWatchTerminate: false,
            drawWatchStreakLen: .max,
            drawKeepFraction: 1.0
        )
    )

    /// Pre-allocated per-tick board-encoding scratch. Sized to
    /// `tickScratchCapK × BoardEncoder.tensorLength` floats. Grows on
    /// the first tick that needs more capacity; never shrinks within
    /// a session (avoid thrash on Stepper toggles).
    private var tickScratch: UnsafeMutablePointer<Float>?
    private var tickScratchCapK: Int = 0

    /// Per-tick policy readback: `tickScratchCapK × ChessNetwork.policySize`
    /// floats. The network's consume closure memcpy's into here so the
    /// subsequent parallel-sample pass can read without crossing the
    /// network's executionQueue. Same growth policy as `tickScratch`.
    private var policyResultScratch: UnsafeMutablePointer<Float>?

    /// Per-tick value readback: `tickScratchCapK` floats. Currently
    /// unused by the sampler (the W/D/L value head's scalar is for the
    /// trainer's policy-gradient baseline, computed off the replay
    /// buffer — not consumed at sample time). Sized symmetrically so a
    /// future use can lift directly out of it without re-plumbing.
    private var valueResultScratch: UnsafeMutablePointer<Float>?

    /// Per-tick sampler scratches (one slice per game per pass).
    /// Sized `tickScratchCapK × MoveSampler.scratchCapacity` floats
    /// each. Game `i`'s sample uses floats
    /// `i*scratchCapacity..<(i+1)*scratchCapacity` —
    /// distinct per game so parallel sampling has no aliasing.
    private var samplerProbsScratch: UnsafeMutablePointer<Float>?
    private var samplerEtaScratch: UnsafeMutablePointer<Float>?

    // MARK: - Init

    init(
        network: ChessMPSNetwork,
        buffer: ReplayBuffer,
        statsBox: ParallelWorkerStatsBox,
        diversityTracker: GameDiversityTracker,
        countBox: WorkerCountBox,
        pauseGate: WorkerPauseGate,
        gameWatcher: GameWatcher?,
        scheduleBox: SamplingScheduleBox,
        replayRatioController: ReplayRatioController? = nil,
        drawWatchTracker: DrawWatchTracker? = nil,
        corpusRecorder: CorpusRecorder? = nil,
        randomStreams: DCMRandomStreams,
        gameSerials: GameSerialCounter,
        pauseDrops: SyncBox<DroppedInFlightGames?>
    ) {
        self.pauseDrops = pauseDrops
        self.randomStreams = randomStreams
        self.gameSerials = gameSerials
        self.network = network
        self.buffer = buffer
        self.statsBox = statsBox
        self.diversityTracker = diversityTracker
        self.countBox = countBox
        self.pauseGate = pauseGate
        self.gameWatcher = gameWatcher
        self.scheduleBox = scheduleBox
        self.replayRatioController = replayRatioController
        self.drawWatchTracker = drawWatchTracker
        self.corpusRecorder = corpusRecorder
    }

    deinit {
        let boardFloats = BoardEncoder.tensorLength(for: network.inputEncoding)
        if let p = tickScratch {
            p.deinitialize(count: tickScratchCapK * boardFloats); p.deallocate()
        }
        if let p = policyResultScratch {
            p.deinitialize(count: tickScratchCapK * ChessNetwork.policySize); p.deallocate()
        }
        if let p = valueResultScratch {
            p.deinitialize(count: tickScratchCapK); p.deallocate()
        }
        if let p = samplerProbsScratch {
            p.deinitialize(count: tickScratchCapK * MoveSampler.scratchCapacity); p.deallocate()
        }
        if let p = samplerEtaScratch {
            p.deinitialize(count: tickScratchCapK * MoveSampler.scratchCapacity); p.deallocate()
        }
    }

    // MARK: - Driver Loop

    func run() async {
        let P = max(1, ProcessInfo.processInfo.activeProcessorCount)
        SessionLogger.shared.log("[SP-TICK] driver starting, P=\(P)")

        // Seed the live-params box once before the loop so the first tick
        // reads real values, never the placeholder. Then spawn an
        // off-hot-path refresh task that keeps the box current with a
        // single MainActor hop per interval. The hot path (`runOneTick` /
        // `handleGameEnds` / the grow path) reads the box lock-free and
        // never hops to the MainActor — so a UI hang can delay a live edit
        // by at most one interval but can never stall game production.
        liveParamsBox.value = await MainActor.run { SelfPlayLiveParams.current() }
        let paramsBox = self.liveParamsBox
        let refreshTask = Task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(250))
                if Task.isCancelled { break }
                paramsBox.value = await MainActor.run { SelfPlayLiveParams.current() }
            }
        }
        defer { refreshTask.cancel() }

        // GPU faults recorded before this point are not this driver's.
        var seenFaultSequence = GPUFaultLedger.shared.latestSequence
        // The newest fault time games were last abandoned for. One GPU reset
        // is reported several times (a failed submission, then macOS's
        // message per discarded buffer, across one or two monitor polls),
        // all within seconds of the reset: games are abandoned once for it.
        var lastAbandonedFaultTime: Date? = nil

        while !Task.isCancelled {
            // 0. A GPU fault recorded since the last tick, by anyone in this
            // process (GPU fault forensics plan, A5). A GPU reset discards
            // command buffers across the process, including ones the app
            // can't check, and macOS reports those seconds late — by which
            // time moves may have been sampled from garbage evaluations. So
            // every game in progress is abandoned (not flushed to the
            // buffer). This driver's own failed evaluation is also recorded
            // (its tick was skipped before any sampling); its games go too.
            // Games that ended between the fault and its report are already
            // in the buffer.
            let latestFault = GPUFaultLedger.shared.latestSequence
            if latestFault > seenFaultSequence {
                let newFaults = GPUFaultLedger.shared.faults(after: seenFaultSequence)
                seenFaultSequence = latestFault
                let newest = newFaults.map(\.time).max()
                let sameReset = newest.flatMap { newest in
                    lastAbandonedFaultTime.map { newest.timeIntervalSince($0) < Self.sameResetWindowSeconds }
                } ?? false
                if !sameReset {
                    lastAbandonedFaultTime = newest
                    let abandoned = games.count
                    let plies = games.reduce(0) { $0 + $1.totalPliesPlayed }
                    SessionLogger.shared.log("[SP-TICK] GPU fault reported: abandoned \(abandoned) in-progress games "
                        + "(\(plies) plies); games that ended since the fault are already in the replay buffer")
                    games.removeAll(keepingCapacity: true)
                    gameWatcher?.markPlaying(false)
                    continue
                }
            }

            // 1. Arena pause check.
            if pauseGate.isRequestedToPause {
                // Drop in-flight games (no flush — matches legacy
                // behavior on arena pause). The next iteration after
                // resume will re-create games to match countBox.count
                // and re-arm the watcher's stopwatch. Recorded before the
                // gate reports the pause, so the pauser reads this pause's
                // drop.
                let dropped = DroppedInFlightGames(
                    games: games.count,
                    plies: games.reduce(0) { $0 + $1.totalPliesPlayed })
                pauseDrops.value = dropped
                SessionLogger.shared.log("[SP-TICK] paused: dropped \(dropped.games) in-flight games (\(dropped.plies) plies)")
                games.removeAll(keepingCapacity: true)
                gameWatcher?.markPlaying(false)
                pauseGate.markWaiting()
                while pauseGate.isRequestedToPause && !Task.isCancelled {
                    try? await Task.sleep(for: .milliseconds(5))
                }
                pauseGate.markRunning()
                continue
            }

            // 2. Reconcile K to the live target.
            let targetK = countBox.count
            if games.count < targetK {
                let priorCount = games.count
                ensureScratchCapacity(targetK)
                let cap = liveParamsBox.value.maxPlies
                let liveSchedule = scheduleBox.selfPlay
                while games.count < targetK {
                    let gameRandom = nextGameRandom()
                    let g = ActiveGame(
                        workerId: nextWorkerId,
                        whiteNetwork: network,
                        blackNetwork: network,
                        capPlies: cap,
                        schedule: liveSchedule,
                        random: gameRandom
                    )
                    nextWorkerId &+= 1
                    // resetForNewGame bumps `intraWorkerGameIndex` from
                    // 0 → 1 so the first game on a fresh slot stamps as
                    // game #1 (the design — see `ActiveGame` docstring).
                    // It starts the same game `init` set up, so it gets
                    // the same stream.
                    g.resetForNewGame(maxPliesCap: cap, schedule: liveSchedule, random: gameRandom)
                    games.append(g)
                }
                // Live-display: the watcher's session-wide active-play
                // stopwatch needs to be running whenever ANY game is in
                // flight. Per-game `onMoveApplied` / `onGameEnded` emits
                // are still gated on K==1 (see `runOneTick` / handleGameEnds)
                // because rendering 1000+ boards per tick would saturate
                // the UI, but the stopwatch is a single bool — start it
                // any time we go from "no games" to "some games".
                // `resetCurrentGame` only matters when K==1 (it clears
                // the displayed board state), so still gate that one.
                if priorCount == 0 {
                    if games.count == 1 {
                        gameWatcher?.resetCurrentGame()
                    }
                    gameWatcher?.markPlaying(true)
                }
            } else if games.count > targetK {
                games.removeLast(games.count - targetK)
                // Live-display: stop the watcher's stopwatch if the
                // shrink emptied the game vector. Mirrors the grow
                // path's `markPlaying(true)` on 0→N.
                if games.isEmpty {
                    gameWatcher?.markPlaying(false)
                }
            }

            // 3. Idle when target is zero.
            if games.isEmpty {
                try? await Task.sleep(for: .milliseconds(50))
                continue
            }

            // 4. The tick.
            await runOneTick(P: P)
        }

        SessionLogger.shared.log("[SP-TICK] driver exiting")
        games.removeAll(keepingCapacity: true)
    }

    /// Faults within this many seconds of the last one games were abandoned
    /// for are taken as the same GPU reset.
    static let sameResetWindowSeconds: TimeInterval = 30

    /// The stream of the next game to start. Called only on the driver task,
    /// in slot order (see `randomStreams`).
    private func nextGameRandom() -> DCMRandom {
        randomStreams.generator(.selfPlayGame(serial: gameSerials.next()))
    }

    // MARK: - Per-tick body

    private func runOneTick(P: Int) async {
        let K = games.count
        // Encoding the champion network expects (per architecture). Hoisted
        // into a Sendable local so the parallel encode closure below captures
        // it without reaching for `self`.
        let encoding = network.inputEncoding
        let boardFloats = BoardEncoder.tensorLength(for: encoding)
        guard let scratch = tickScratch,
              let policyOut = policyResultScratch,
              let valueOut = valueResultScratch,
              let probsBase = samplerProbsScratch,
              let etaBase = samplerEtaScratch
        else {
            // `ensureScratchCapacity` runs whenever games.count grows,
            // so this can only fire if K became > 0 without a grow
            // pass — defensive: skip the tick.
            return
        }

        // For the K==1 live-display gate at step (c.5) — captured
        // BEFORE the parallel sample/apply pass so we can prove a move
        // was actually applied this tick (vs. the slot being skipped
        // because it was already in a terminal state). moveHistory only
        // grows; if it grew across the parallel pass, a move was played.
        let priorMoveCountForLiveDisplay = (K == 1) ? (games.first?.engine.moveHistory.count ?? 0) : 0

        // (a) Parallel encode. Each strided-slice task writes K_local
        //     boards into its slice of `scratch`. Pointers and
        //     `[ActiveGame]` are wrapped/snapshotted into Sendable
        //     locals so the closure captures Sendable-only state and
        //     the compiler doesn't have to reason about `self`.
        let scratchCarrier = MutablePointerCarrier(pointer: scratch)
        let gameRefs = games
        await withTaskGroup(of: Void.self) { group in
            for p in 0..<P {
                group.addTask {
                    var i = p
                    while i < K {
                        let g = gameRefs[i]
                        let dst = scratchCarrier.pointer + i * boardFloats
                        BoardEncoder.encode(
                            g.engine.state,
                            history: g.engine.recentStates,
                            into: UnsafeMutableBufferPointer(start: dst, count: boardFloats),
                            encoding: encoding
                        )
                        i += P
                    }
                }
            }
        }

        // (b) One batched GPU forward. consume copies the full K-position
        //     policy + values into our scratch and returns. The pointer
        //     targets are wrapped in `MutablePointerCarrier` (an
        //     `@unchecked Sendable` shim, mirroring `PolicyDestination`)
        //     so they can cross into the `@Sendable` consume closure
        //     without the compiler refusing to capture
        //     `UnsafeMutablePointer<Float>` directly.
        //
        //     The third closure argument carries the W/D/L softmax
        //     (`K * 3` floats, slot order `[win, draw, loss]`). The
        //     draw-watch monitor reads `pDraw = wdl[i*3 + 1]` for each
        //     slot inline here, updates the per-game streak counter on
        //     the slot's `ActiveGame`, and (the first time the streak
        //     completes the trigger length) latches the ply at which
        //     it happened into `game.drawWatchFirstFlagPlyIndex` for
        //     the tracker to bucket at game-end. The tracker itself
        //     is not touched per-fire (per-game observations land at
        //     game-end in `handleGameEnds`).
        //
        //     `drawWatchThreshold`, `drawWatchTerminate`, and
        //     `drawWatchStreakLength` are read once per tick from
        //     `TrainingParameters.shared` so a live UI edit takes
        //     effect on the next tick. The cost is one MainActor
        //     hop per tick, matching the pattern `handleGameEnds`
        //     uses for `drawKeepFraction` / `nextMaxPlies`. When
        //     `drawWatchTerminate` is true, the consume closure sets
        //     `game.drawWatchTerminationRequested = true` the instant
        //     the streak first completes; sample-and-apply skips
        //     that slot's move and `handleGameEnds` drops the game
        //     on the same drop path the ply cap uses.
        let lp = liveParamsBox.value
        let drawWatchThreshold = lp.drawWatchThreshold
        let drawWatchTerminate = lp.drawWatchTerminate
        let drawWatchStreakLen = lp.drawWatchStreakLen
        // Draw-watch reads a per-position DRAW probability, which only exists
        // for the W/D/L softmax head. For a scalar-tanh champion the value
        // probs buffer is `count × 1` (just the tanh scalar), so the 3-wide
        // `wdlBase[i*3 + 1]` indexing below would read off the end of the
        // buffer. Hoisted as a Sendable Bool so the consume closure can skip
        // the whole draw-watch block without reaching for `self`.
        let drawWatchActive = network.arch.valueHeadStyle == .wdlSoftmax
        let floatCount = K * boardFloats
        let policyTarget = MutablePointerCarrier(pointer: policyOut)
        let valueTarget = MutablePointerCarrier(pointer: valueOut)
        let policySize = ChessNetwork.policySize
        let gamesSnapshot = games
        do {
            try await network.evaluateBatched(
                batchBoardsPointer: UnsafePointer(scratch),
                floatCount: floatCount,
                count: K
            ) { policyBuf, valueBuf, wdlBuf in
                guard let pBase = policyBuf.baseAddress, let vBase = valueBuf.baseAddress else {
                    return
                }
                policyTarget.pointer.update(from: pBase, count: K * policySize)
                valueTarget.pointer.update(from: vBase, count: K)

                // Inline draw-watch streak update. Per-slot — game `i`'s
                // pDraw is wdlBuf[i*3 + 1]. Each slot's `ActiveGame` is
                // touched by exactly this thread for the duration of
                // consume, so no aliasing across slots; per-slot
                // mutation is single-task-owned. Skipped entirely for a
                // non-W/D/L head (no draw probability; `wdlBuf` is only
                // `K × 1` floats there) — this block is the last thing in
                // the closure, so the early return just ends consume after
                // the policy/value copies above.
                guard drawWatchActive, let wdlBase = wdlBuf.baseAddress else { return }
                let triggerLen = drawWatchStreakLen
                for i in 0..<K {
                    let game = gamesSnapshot[i]
                    // Skip games already in a terminal state — those
                    // get cleaned up in the game-end pass after this
                    // tick. Their pDraw read would describe a
                    // terminal position that won't be played from.
                    if game.engine.result != nil { continue }
                    let pDraw = wdlBase[i * 3 + 1]
                    if pDraw >= drawWatchThreshold {
                        let newStreak = game.drawWatchConsecutivePliesAboveThreshold &+ 1
                        game.drawWatchConsecutivePliesAboveThreshold = newStreak
                        if Int(newStreak) == triggerLen && game.drawWatchFirstFlagPlyIndex == nil {
                            // Latch the ply at which the streak first
                            // completed. The plyIdx is the 0-indexed
                            // total-plies count BEFORE this move is
                            // recorded (recordPly fires after sample +
                            // apply downstream). Subsequent streaks
                            // within the same game do NOT overwrite
                            // this — we only care about WHERE the
                            // network's confident-draw signal first
                            // appeared, per the user's spec.
                            let plyIdx = UInt16(min(game.totalPliesPlayed, Int(UInt16.max)))
                            game.drawWatchFirstFlagPlyIndex = plyIdx
                            if drawWatchTerminate {
                                // Toggle is ON: drop this game on the
                                // spot in the next handleGameEnds pass.
                                // sample-and-apply checks the same flag
                                // and will skip the slot's about-to-be-
                                // played move so the game ends right at
                                // this ply rather than one ply later.
                                game.drawWatchTerminationRequested = true
                            }
                        }
                    } else if game.drawWatchConsecutivePliesAboveThreshold > 0 {
                        // Streak breaks. Reset the counter so a new
                        // streak can form later in the game. (We do
                        // not track sub-threshold streak lengths in
                        // this v2 design — the per-game first-flag
                        // ply is the only thing the chart needs.)
                        game.drawWatchConsecutivePliesAboveThreshold = 0
                    }
                }
            }
        } catch {
            // A failed GPU submission throws here, before any move is sampled
            // from its outputs, so skipping the tick is enough for these
            // games (a failed `GPUSubmission` also logged `[GPU-ERR]` and
            // recorded the fault, which stops training).
            SessionLogger.shared.log("[SP-TICK] network error: \(error); skipping tick")
            return
        }

        // (c) Parallel sample + apply. Per game `i`:
        //       - slice policyOut at [i*policySize ..< (i+1)*policySize]
        //       - call MoveSampler.sampleMove with that game's slice
        //         of probs/eta scratches
        //       - capture the side-to-move BEFORE applying so recordPly
        //         attributes the ply to the correct color
        //       - apply the move on the engine
        //       - if K == 1, capture the move to emit to GameWatcher
        //         after this pass (single-game live display path)
        //     Sampling state mutations (game.recordPly, game.engine
        //     advance) are confined to slot `i`
        //     across all tasks — no aliasing between tasks because the
        //     stride is `P` and each slot's `ActiveGame` is touched by
        //     exactly one task.
        let policyCarrier = MutablePointerCarrier(pointer: policyOut)
        let probsCarrier = MutablePointerCarrier(pointer: probsBase)
        let etaCarrier = MutablePointerCarrier(pointer: etaBase)
        // scratchCarrier already declared above (encode pass) — reuse.
        await withTaskGroup(of: Void.self) { group in
            for p in 0..<P {
                group.addTask {
                    var i = p
                    while i < K {
                        let g = gameRefs[i]
                        // The game may already be in a terminal state
                        // if a previous tick ended it; the game-end
                        // pass clears them but processes them on the
                        // SAME tick (after this one). Skip to avoid
                        // applyMoveAndAdvance throwing gameAlreadyOver.
                        // Also skip when draw-watch termination was
                        // requested earlier in THIS tick's consume —
                        // the game ends right at the flag-firing ply,
                        // no further move is played.
                        if g.engine.result != nil || g.drawWatchTerminationRequested {
                            i += P
                            continue
                        }
                        let legalMoves = g.engine.currentLegalMoves
                        if legalMoves.isEmpty {
                            i += P
                            continue
                        }
                        let sideToMove = g.engine.state.currentPlayer
                        let policySliceStart = policyCarrier.pointer.advanced(by: i * policySize)
                        let policySliceBuf = UnsafeBufferPointer<Float>(
                            start: policySliceStart, count: policySize
                        )
                        let probsSliceStart = probsCarrier.pointer.advanced(by: i * MoveSampler.scratchCapacity)
                        let probsSliceBuf = UnsafeMutableBufferPointer<Float>(
                            start: probsSliceStart, count: MoveSampler.scratchCapacity
                        )
                        let etaSliceStart = etaCarrier.pointer.advanced(by: i * MoveSampler.scratchCapacity)
                        let etaSliceBuf = UnsafeMutableBufferPointer<Float>(
                            start: etaSliceStart, count: MoveSampler.scratchCapacity
                        )

                        // Game-total ply for the position currently
                        // under consideration. At this point neither
                        // side has yet recorded the about-to-be-played
                        // ply, so `g.totalPliesPlayed` equals the
                        // 0-indexed half-move count of THIS position
                        // (0 for the starting position, 1 after white's
                        // first move, etc.). Feeds the tau schedule
                        // and the Dirichlet noise ply limit — both
                        // expressed in game-total ply terms.
                        let gameTotalPly = g.totalPliesPlayed

                        let result = g.sampleMove(
                            logits: policySliceBuf,
                            legalMoves: legalMoves,
                            currentPlayer: sideToMove,
                            ply: gameTotalPly,
                            probsScratch: probsSliceBuf,
                            etaScratch: etaSliceBuf
                        )

                        // Non-pawn piece count for the material-phase
                        // bucket — same per-ply calculation MPSChessPlayer
                        // does today.
                        var matCount: Int = 0
                        for sq in g.engine.state.board {
                            if let piece = sq, piece.type != .pawn {
                                matCount += 1
                            }
                        }
                        let materialCount = UInt8(min(matCount, Int(UInt8.max)))

                        let plyTau = g.schedule(for: sideToMove).tau(forPly: gameTotalPly)
                        g.recordPly(
                            side: sideToMove,
                            encodedBoardSrc: UnsafePointer(scratchCarrier.pointer + i * boardFloats),
                            policyIndex: result.policyIndex,
                            samplingTau: plyTau,
                            materialCount: materialCount
                        )

                        do {
                            try g.engine.applyMoveAndAdvance(result.move)
                        } catch {
                            // Should not fire: result.move came from
                            // engine.currentLegalMoves above. Log
                            // defensively in case a future refactor
                            // breaks the invariant.
                            SessionLogger.shared.log(
                                "[SP-TICK] applyMoveAndAdvance threw on slot \(i): \(error)"
                            )
                        }
                        i += P
                    }
                }
            }
        }

        // (c.5) Live-display emit: when K == 1 the single game's just-
        //       applied move + new state goes to the watcher. We do
        //       this here (post-apply) rather than inside the parallel
        //       loop because GameWatcher takes its own lock and we
        //       want to keep the parallel pass lock-free.
        //       Gated on `moveHistory.count > prior` so a slot that
        //       was skipped (because it was already in a terminal state
        //       at the start of this tick) doesn't re-emit a stale
        //       lastMove — `handleGameEnds` resets such slots at the
        //       end of every tick, so this guards against future
        //       changes that might delay reset across ticks.
        if K == 1,
           let g = games.first,
           g.engine.moveHistory.count > priorMoveCountForLiveDisplay,
           let lastMove = g.engine.moveHistory.last {
            gameWatcher?.onMoveApplied(move: lastMove, newState: g.engine.state)
        }

        // (d) Game-end pass.
        let finishedThisTick = await handleGameEnds()

        // (e) Replay-ratio throttle (proportional scaling — see class doc).
        if let delayMs = replayRatioController?.computedSelfPlayDelayMs,
           delayMs > 0,
           finishedThisTick > 0,
           K > 0 {
            // Per-tick analog of the legacy per-game sleep. In steady
            // state with avg-length games, `finishedThisTick / K ≈
            // K · tickRate / (K · ticksPerGame) ≈ 1 / ticksPerGame`,
            // so the integrated delay matches the legacy
            // delayMs-per-game cadence. Min 1 ms so a single finished
            // game still yields control briefly.
            let scaled = max(1, Int(Double(delayMs) * Double(finishedThisTick) / Double(K)))
            try? await Task.sleep(for: .milliseconds(scaled))
        }

        // (f) Tell the controller about this tick.
        replayRatioController?.recordSelfPlayBarrierTick(
            positionsProduced: K,
            currentDelaySettingMs: Double(replayRatioController?.computedSelfPlayDelayMs ?? 0),
            workerCount: K
        )
    }

    // MARK: - Game-end pass

    /// Returns the number of games that completed (naturally OR via
    /// max-plies drop) this tick. Driven by the replay-ratio throttle
    /// scaling in `runOneTick`.
    private func handleGameEnds() async -> Int {
        let K = games.count
        if K == 0 { return 0 }

        // Read main-actor params once per pass — same cadence as the
        // legacy driver (which reads them per finished game). At the
        // few-finished-games-per-tick rate this is unmeasurably cheap.
        let lp = liveParamsBox.value
        let drawKeepFraction: Double = lp.drawKeepFraction
        let nextMaxPlies: Int = lp.maxPlies

        var finished = 0
        for i in 0..<K {
            let g = games[i]
            let natural = g.engine.result
            let drawWatchTerminated = g.drawWatchTerminationRequested && natural == nil
            let droppedMaxPlies = (natural == nil) && !drawWatchTerminated && (g.totalPliesPlayed >= g.maxPliesCap)
            guard natural != nil || drawWatchTerminated || droppedMaxPlies else { continue }
            finished += 1

            let gameDurationMs = (CFAbsoluteTimeGetCurrent() - g.gameStartedAt) * 1000
            let positions = g.totalPliesPlayed

            if let result = natural {
                statsBox.recordCompletedGame(
                    moves: positions, durationMs: gameDurationMs, result: result
                )
                diversityTracker.recordGame(moves: g.engine.moveHistory)
                replayRatioController?.recordSelfPlayGameLength(positions)

                // Live-display final-game emit.
                if K == 1 {
                    let stats = GameStats(
                        totalMoves: positions,
                        whiteMoves: g.whitePliesRecorded,
                        blackMoves: g.blackPliesRecorded,
                        whiteThinkingTimeMs: 0,
                        blackThinkingTimeMs: 0,
                        totalGameTimeMs: gameDurationMs
                    )
                    gameWatcher?.onGameEnded(result: result, finalState: g.engine.state, stats: stats)
                }

                let isDraw: Bool
                switch result {
                case .checkmate: isDraw = false
                case .stalemate,
                     .drawByFiftyMoveRule,
                     .drawByInsufficientMaterial,
                     .drawByThreefoldRepetition:
                    isDraw = true
                }
                let kept: Bool
                if isDraw && drawKeepFraction < 1.0 {
                    // From the finished game's own stream, so the decision
                    // does not depend on how many other games ended in
                    // the same tick.
                    kept = g.nextUnitDouble() < drawKeepFraction
                } else {
                    kept = true
                }
                if kept {
                    if let flushed = g.flush(buffer: buffer, result: result), flushed.positions > 0 {
                        statsBox.recordEmittedGame(result: result, flushed: flushed)
                        replayRatioController?.recordSelfPlayEmittedGame(positions: flushed.positions)
                    }
                    // Tee the kept (post-draw-filter) game into the recording
                    // corpus. Async + best-effort; never stalls the tick.
                    corpusRecorder?.record(moves: g.engine.moveHistory, result: result)
                }
                // If !kept: skip flush. The next resetForNewGame zeroes
                // the per-side fill counters and the recorded scratch
                // is dropped on the floor (matches legacy behavior).

                // Draw-watch game-completion submission. Outcome
                // encoding matches `ReplayBuffer.append`'s convention
                // (`|x| < 0.5` ⇒ draw): we report `0.0` for draws and
                // `1.0` for decisive results — the tracker only cares
                // about draw-vs-not. `firstFlagPlyIndex` is nil for
                // games that never reached the N-ply streak; the
                // tracker treats nil as "not flagged" (excluded from
                // the bucket histogram and the precision denominator).
                drawWatchTracker?.recordGameCompleted(
                    plyCount: positions,
                    firstFlagPlyIndex: g.drawWatchFirstFlagPlyIndex,
                    excludedFromPrecision: false,
                    outcome: isDraw ? 0.0 : 1.0
                )
            } else if drawWatchTerminated {
                // Draw-watch toggle is ON and this game's N-ply
                // streak completed during this tick's consume. Drop
                // it on the same path as a ply-cap drop: stats +
                // diversity + length feed, NO flush to the replay
                // buffer, no emitted-game count. The "imposed draw"
                // is the user's intent — the network had already
                // decided the position was drawn and they want to
                // save the GPU/throughput of playing it out.
                statsBox.recordDroppedGame(
                    moves: positions, durationMs: gameDurationMs
                )
                diversityTracker.recordGame(moves: g.engine.moveHistory)
                replayRatioController?.recordSelfPlayGameLength(positions)

                // The draw-watch chart bucket histogram still counts
                // this game (it DID flag — that's the whole point),
                // but the flag→draw precision denominator excludes
                // it (excludedFromPrecision=true): we forced the
                // outcome, so it tells us nothing about how the
                // network's call would have played out naturally.
                drawWatchTracker?.recordGameCompleted(
                    plyCount: positions,
                    firstFlagPlyIndex: g.drawWatchFirstFlagPlyIndex,
                    excludedFromPrecision: true,
                    outcome: 0.0   // ignored when excludedFromPrecision
                )
            } else {
                // max-plies dropped: stats, diversity, length feed, but
                // no flush and no emitted-game count.
                statsBox.recordDroppedGame(
                    moves: positions, durationMs: gameDurationMs
                )
                diversityTracker.recordGame(moves: g.engine.moveHistory)
                replayRatioController?.recordSelfPlayGameLength(positions)

                // Draw-watch: cap-terminated. Recorded in
                // `totalGames` / `flaggedGames` / bucket histogram but
                // excluded from the flag→draw precision denominator
                // (locked decision #5).
                drawWatchTracker?.recordGameCompleted(
                    plyCount: positions,
                    firstFlagPlyIndex: g.drawWatchFirstFlagPlyIndex,
                    excludedFromPrecision: true,
                    outcome: 0.0   // ignored when excludedFromPrecision
                )
            }

            // Reset slot for the next game using the latest schedule
            // and the freshly-read cap. Schedule is read once per
            // game-end (per slot) so live UI edits propagate at the
            // same cadence as the legacy driver.
            g.resetForNewGame(maxPliesCap: nextMaxPlies, schedule: scheduleBox.selfPlay, random: nextGameRandom())

            // Reset live-display game-start marker for the K==1 path
            // so the next game in the single watched slot is fresh.
            if K == 1 {
                gameWatcher?.resetCurrentGame()
                gameWatcher?.markPlaying(true)
            }
        }
        return finished
    }

    // MARK: - Scratch capacity

    /// Grow all per-tick scratches if K exceeds the current capacity.
    /// Doubling growth so amortized cost stays O(K) over a session;
    /// never shrinks.
    private func ensureScratchCapacity(_ K: Int) {
        if K <= tickScratchCapK { return }
        let newCap = max(K, tickScratchCapK * 2)
        let boardFloats = BoardEncoder.tensorLength(for: network.inputEncoding)
        let policySize = ChessNetwork.policySize
        let scratchCap = MoveSampler.scratchCapacity

        let newTickFloats = newCap * boardFloats
        let newPolicyFloats = newCap * policySize
        let newSamplerFloats = newCap * scratchCap

        let newTick = UnsafeMutablePointer<Float>.allocate(capacity: newTickFloats)
        newTick.initialize(repeating: 0, count: newTickFloats)
        if let old = tickScratch {
            old.deinitialize(count: tickScratchCapK * boardFloats); old.deallocate()
        }
        tickScratch = newTick

        let newPolicy = UnsafeMutablePointer<Float>.allocate(capacity: newPolicyFloats)
        newPolicy.initialize(repeating: 0, count: newPolicyFloats)
        if let old = policyResultScratch {
            old.deinitialize(count: tickScratchCapK * policySize); old.deallocate()
        }
        policyResultScratch = newPolicy

        let newValue = UnsafeMutablePointer<Float>.allocate(capacity: newCap)
        newValue.initialize(repeating: 0, count: newCap)
        if let old = valueResultScratch {
            old.deinitialize(count: tickScratchCapK); old.deallocate()
        }
        valueResultScratch = newValue

        let newProbs = UnsafeMutablePointer<Float>.allocate(capacity: newSamplerFloats)
        newProbs.initialize(repeating: 0, count: newSamplerFloats)
        if let old = samplerProbsScratch {
            old.deinitialize(count: tickScratchCapK * scratchCap); old.deallocate()
        }
        samplerProbsScratch = newProbs

        let newEta = UnsafeMutablePointer<Float>.allocate(capacity: newSamplerFloats)
        newEta.initialize(repeating: 0, count: newSamplerFloats)
        if let old = samplerEtaScratch {
            old.deinitialize(count: tickScratchCapK * scratchCap); old.deallocate()
        }
        samplerEtaScratch = newEta

        tickScratchCapK = newCap
    }
}

// MARK: - Sendable carrier for the consume-closure pointer copy

/// `UnsafeMutablePointer<T>` is not Sendable but we need to copy bytes
/// into driver-owned scratch from inside the `@Sendable` consume
/// closure of `evaluateBatched`. This is the standard
/// `PolicyDestination`-shaped escape hatch: the driver task owns the
/// underlying buffer, the consume closure runs synchronously on the
/// network's executionQueue and completes before the awaiting
/// `evaluateBatched` call returns, so the pointer is valid for the
/// closure's entire lifetime.
private struct MutablePointerCarrier: @unchecked Sendable {
    let pointer: UnsafeMutablePointer<Float>
}

/// Snapshot of the live-tunable self-play parameters the driver reads on
/// its hot path. Mirrored from `TrainingParameters.shared` (which is
/// `@MainActor`) by an off-hot-path refresh task in `BatchedSelfPlayDriver.run()`,
/// so `runOneTick` / `handleGameEnds` read these lock-free from a `SyncBox`
/// instead of doing `await MainActor.run { TrainingParameters.shared.X }`
/// every tick.
///
/// Why this matters: those per-tick MainActor hops made self-play
/// production hostage to MainActor availability — whenever the UI's
/// 5-second heartbeat monopolized the MainActor (re-evaluating the giant
/// `UpperContentView.body` and rebuilding its `@Observable` tracking set,
/// a ~1s hang), every hop blocked and self-play stalled for the duration.
/// Reading from the box decouples production entirely: a UI hang now only
/// delays propagation of a live parameter edit by one refresh interval; it
/// never blocks game production.
struct SelfPlayLiveParams: Sendable {
    let maxPlies: Int
    let drawWatchThreshold: Float
    let drawWatchTerminate: Bool
    let drawWatchStreakLen: Int
    let drawKeepFraction: Double

    /// Read the current values off the singleton. `@MainActor` because
    /// `TrainingParameters.shared` is main-actor isolated; called only
    /// from inside `MainActor.run` on the driver's refresh task, never on
    /// the per-tick path.
    @MainActor
    static func current() -> SelfPlayLiveParams {
        let p = TrainingParameters.shared
        return SelfPlayLiveParams(
            maxPlies: p.selfPlayMaxPliesPerGame,
            drawWatchThreshold: Float(p.drawWatchPDrawThreshold),
            drawWatchTerminate: p.drawWatchTerminateGames,
            drawWatchStreakLen: p.drawWatchStreakLength,
            drawKeepFraction: p.selfPlayDrawKeepFraction
        )
    }
}
