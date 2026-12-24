import Foundation

// MARK: - Errors

enum TickTournamentDriverError: LocalizedError {
    /// One of the per-network `evaluateBatched` consume closures was
    /// handed an `UnsafeBufferPointer<Float>` with a nil `baseAddress`.
    /// This is structurally unreachable when the per-side batch count
    /// is `> 0` (already guarded upstream of the closure), but losing
    /// the entire app — and every prior arena's results — to a
    /// `preconditionFailure` here is the wrong trade. Surface as a
    /// thrown error so the existing `do/catch` around `driver.run(...)`
    /// in `SessionController+Arena.swift` can abort the arena cleanly
    /// and leave the rest of the session intact.
    case nilEvaluationBuffer(side: String)
    /// A network's policy for a legal move was not a finite number, so the
    /// move that was played means nothing (`stopsOnNonFinitePolicy`).
    case nonFinitePolicy(side: String, gamePly: Int)

    var errorDescription: String? {
        switch self {
        case .nilEvaluationBuffer(let side):
            return "Arena \(side) network returned a nil baseAddress from evaluateBatched; aborting arena."
        case .nonFinitePolicy(let side, let gamePly):
            return "the \(side) network's policy was not finite at ply \(gamePly) of a game"
        }
    }
}

// MARK: - Tick-Based Tournament Driver

/// Tournament driver for arena play, using the same tick-based
/// topology as `BatchedSelfPlayDriver`: one driver Task pumps K
/// active games in lockstep with parallel encode + parallel sample
/// across P CPU workers, and two batched `network.evaluateBatched`
/// calls per tick — one per network (candidate / champion).
///
/// **Public contract.** The signature takes
/// `(candidateNetwork:, championNetwork:)` directly rather than
/// `(playerA:, playerB:)` factories — the tick driver doesn't
/// allocate per-game player objects; it owns the per-game state on
/// an `ActiveGame` and calls `MoveSampler` inline. Output goes into
/// the same downstream `TournamentStats` consumer the call site in
/// `SessionController+Arena.swift` expects.
///
/// **K behavior.** Initial K = `min(concurrency, games)`. As games
/// finish, the slot is recycled for the next gameIndex (alternating
/// candidate-color: even gameIndex → candidate is white, odd → black)
/// until all `games` games have been spawned. Past that point the
/// slot count shrinks as the remaining in-flight games complete.
/// Driver exits when K reaches 0.
///
/// **SPRT mode.** Passing a `sprt:` config replaces the fixed schedule
/// with a sequential test: `games` is ignored, initial K is the full
/// requested concurrency, and slots recycle until the test decides
/// rather than until a count is exhausted. Everything else — the tick
/// loop, the partition, colour alternation, slot retirement — is
/// untouched, because "stop spawning" is the same predicate flip that
/// exhausting the schedule already produced.
///
/// Two consequences worth stating plainly, both of which follow from K
/// games being in flight while the test is fed in start order
/// (`ArenaSPRTStartOrderFeed`):
///
///   - **The verdict is latched, not recomputed.** The test decides on
///     games `0..<gamesAtDecision` in start order. By then other,
///     later-started games have already finished (held while an earlier
///     game was still being played), and `K − 1` are still in flight and
///     finish afterwards. All of them are tallied in
///     `TournamentStats.gamesPlayed`; none is evidence, and
///     `TournamentStats.sprtGamesFinishedAtDecision` tells the two groups
///     apart. Re-deciding on the final tally would admit observations the
///     test only saw *because* it had already stopped — the
///     optional-stopping bias SPRT exists to remove — so the verdict is
///     fixed when it fires. For the same reason the runaway guard is
///     overshot by the `K − 1` in-flight games plus every game that had
///     finished ahead of the sample — a count K does not bound, since it
///     grows with how long the slowest game of the sample runs — without
///     that being a violation.
///   - **K bounds how early the test can stop.** The test cannot decide
///     before K games exist, and the remainder drains afterwards, so a
///     concurrency far above the expected decision point spends most of
///     the saving the sequential test was meant to buy. Larger `elo1`
///     (faster decisions) wants lower arena concurrency.
///
/// **Cancellation.** Checked at top of each tick body via
/// `Task.isCancelled || isCancelled?() == true`.
/// On cancel, the driver finishes the current tick (so we don't
/// abandon in-progress GPU work mid-call) and exits. In-flight games'
/// `TournamentGameRecord`s are NOT emitted for unfinished games —
/// `gamesPlayed` will be less than the requested total.
///
/// **No replay-buffer ingest.** Arena games don't feed the trainer.
/// Each completed game's `TournamentGameRecord` is emitted via the
/// `onGameRecorded` callback for the post-arena validity sweep, and
/// outcomes are tallied locally into `TournamentStats`.
///
/// **Per-side outcome attribution.** Player A is the candidate;
/// player B is the champion. Tallies are kept from A's perspective.
/// For each game we know `aIsWhite` (== `gameIndex % 2 == 0`), so we
/// can decode `result` into A-won / A-lost / draw and bucket by side.
///
/// **Openings.** With `openings`, games `2k` and `2k + 1` both start with
/// opening `k` (wrapping around when there are more games than twice the
/// openings). Colors alternate by game index, so each opening is played once
/// with each color. Without them every game starts from the starting position.
///
/// **Non-finite outputs.** The sampler plays the last legal move when a
/// network's policy is not finite. With `stopsOnNonFinitePolicy` the
/// tournament throws instead of counting such a game.
///
/// **GameWatcher live display is not wired here.** Arena's UX
/// surfaces the per-game progress through `onGameCompleted` (chip
/// + countdown), not a watcher board.
final class TickTournamentDriver: @unchecked Sendable {

    // MARK: - Public API

    /// `randomStreams` and `arenaIndex` name each game's stream:
    /// `arena.<arenaIndex>.game.<gameIndex>`, where `gameIndex` is the
    /// tournament's own game numbering (which also fixes the colors), so a
    /// game's draws do not depend on concurrency, slot or task order.
    /// `arenaIndex` is the run's count of arenas started before this one.
    /// Both players sample under `arenaSchedule`.
    func run(
        randomStreams: DCMRandomStreams,
        arenaIndex: Int,
        candidateNetwork: ChessMPSNetwork,
        championNetwork: ChessMPSNetwork,
        arenaSchedule: SamplingSchedule,
        openings: [[ChessMove]]? = nil,
        games totalGames: Int,
        sprt sprtConfig: ArenaSPRT.SPRTConfig? = nil,
        concurrency: Int = 1,
        stopsOnNonFinitePolicy: Bool = false,
        diversityTracker: GameDiversityTracker? = nil,
        isCancelled: (@Sendable () -> Bool)? = nil,
        onGameCompleted: (@Sendable (Int, Int, Int, Int) -> Void)? = nil,
        onGameRecorded: (@Sendable (TournamentGameRecord) -> Void)? = nil
    ) async throws -> TournamentStats {
        try await run(
            randomStreams: randomStreams, arenaIndex: arenaIndex, candidateNetwork: candidateNetwork,
            championNetwork: championNetwork, candidateSchedule: arenaSchedule, championSchedule: arenaSchedule,
            openings: openings, games: totalGames, sprt: sprtConfig, concurrency: concurrency,
            stopsOnNonFinitePolicy: stopsOnNonFinitePolicy, diversityTracker: diversityTracker,
            isCancelled: isCancelled, onGameCompleted: onGameCompleted, onGameRecorded: onGameRecorded)
    }

    /// As `run(…arenaSchedule:…)`, with each player's own sampling schedule
    /// (for measuring what sampling costs one side against a fixed opponent).
    func run(
        randomStreams: DCMRandomStreams,
        arenaIndex: Int,
        candidateNetwork: ChessMPSNetwork,
        championNetwork: ChessMPSNetwork,
        candidateSchedule: SamplingSchedule,
        championSchedule: SamplingSchedule,
        openings: [[ChessMove]]? = nil,
        games totalGames: Int,
        sprt sprtConfig: ArenaSPRT.SPRTConfig? = nil,
        concurrency: Int = 1,
        stopsOnNonFinitePolicy: Bool = false,
        diversityTracker: GameDiversityTracker? = nil,
        isCancelled: (@Sendable () -> Bool)? = nil,
        onGameCompleted: (@Sendable (Int, Int, Int, Int) -> Void)? = nil,
        onGameRecorded: (@Sendable (TournamentGameRecord) -> Void)? = nil
    ) async throws -> TournamentStats {
        precondition(openings?.isEmpty != true, "TickTournamentDriver: an empty list of openings")
        // In SPRT mode the sequential test owns the sample size, so
        // `totalGames` is ignored and there is nothing to short-circuit on.
        // Under the score threshold it is still the whole schedule.
        guard sprtConfig != nil || totalGames > 0 else {
            return TournamentStats(
                gamesPlayed: 0,
                playerAWins: 0, playerBWins: 0, draws: 0,
                playerAWinsAsWhite: 0, playerAWinsAsBlack: 0,
                playerALossesAsWhite: 0, playerALossesAsBlack: 0,
                playerADrawsAsWhite: 0, playerADrawsAsBlack: 0
            )
        }
        // SPRT has no target game count to clamp against, so K is purely the
        // requested concurrency. Note the consequence: the test cannot decide
        // before K games have been spawned, and once it does, the in-flight
        // remainder still drains. A concurrency far above the expected
        // decision point therefore spends most of the saving the sequential
        // test was supposed to buy — at `elo1 = 35` (median ~60 games) a
        // K of 400 plays the whole first wave regardless. Higher `elo1`
        // wants lower arena concurrency.
        let initialK = sprtConfig != nil
            ? max(1, concurrency)
            : max(1, min(concurrency, totalGames))
        let P = max(1, ProcessInfo.processInfo.activeProcessorCount)
        if let sprtConfig {
            let (lower, upper) = sprtConfig.bounds
            SessionLogger.shared.log(
                "[ARENA-TICK] driver starting (SPRT), elo0=\(sprtConfig.elo0) elo1=\(sprtConfig.elo1) "
                + String(format: "alpha=%.4f beta=%.4f bounds=[%.4f, %.4f] ", sprtConfig.alpha, sprtConfig.beta, lower, upper)
                + "minGames=\(sprtConfig.minGames) maxGames=\(sprtConfig.maxGames == 0 ? "unbounded" : String(sprtConfig.maxGames)) "
                + "initialK=\(initialK) P=\(P)"
            )
        } else {
            SessionLogger.shared.log(
                "[ARENA-TICK] driver starting, totalGames=\(totalGames) initialK=\(initialK) P=\(P)"
            )
        }

        // Allocate scratches sized to initialK (arena K never grows;
        // it only shrinks as the pool retires). Two encode + two
        // policy scratches because the partition by network produces
        // up to two disjoint sub-batches per tick.
        let scratches = TickArenaScratches(
            capK: initialK,
            boardFloats: BoardEncoder.tensorLength(for: candidateNetwork.inputEncoding))
        defer { scratches.deallocate() }

        // Per-tick partition working storage. Sized to capK so the
        // partition pass needs no per-tick allocation.
        var candIndices = [Int]()
        var champIndices = [Int]()
        candIndices.reserveCapacity(initialK)
        champIndices.reserveCapacity(initialK)
        // Inverse map: globalIdx → compactIdx within its network's
        // sub-batch this tick. Sized to capK.
        var compactIdx = [Int](repeating: 0, count: initialK)

        // The K active games. Each holds its (whiteNetwork, blackNetwork)
        // assignment for the entire game (set when the slot is reset
        // to a new gameIndex). `gameIndex` and `aIsWhite` (true when
        // candidate is white this game) are tracked separately so
        // outcome attribution survives slot recycling.
        var games: [ActiveGame] = []
        var gameIndices: [Int] = []      // current gameIndex per slot
        var aIsWhiteForSlot: [Bool] = [] // candidate-is-white flag per slot
        // Per-slot accumulator of candidate value-head readbacks, one
        // entry per candidate-to-move ply. Drained into the slot's
        // `TournamentGameRecord` on game completion, then reset to
        // empty for the recycled gameIndex (or dropped at retirement).
        var perSlotCandidateValues: [[CandidateValueSample]] = []
        games.reserveCapacity(initialK)
        gameIndices.reserveCapacity(initialK)
        aIsWhiteForSlot.reserveCapacity(initialK)
        perSlotCandidateValues.reserveCapacity(initialK)

        // Tally accumulators (driver-task-owned; no locking).
        var aWins = 0
        var bWins = 0
        var draws = 0
        var aWinsAsWhite = 0
        var aWinsAsBlack = 0
        var aLossesAsWhite = 0
        var aLossesAsBlack = 0
        var aDrawsAsWhite = 0
        var aDrawsAsBlack = 0
        var completed = 0
        var nextGameIndexToSpawn = 0
        // Owned by this task alone, like the tally accumulators above, so no
        // lock. Fed through `sprtFeed`, in the order games started — never
        // the driver's finishing-order tally (`ArenaSPRTStartOrderFeed`
        // explains the bias that would cause).
        var sprtMonitor = sprtConfig.map { ArenaSPRT.Monitor(config: $0) }
        var sprtFeed = ArenaSPRTStartOrderFeed()
        // Games completed after the verdict latched, i.e. the in-flight
        // remainder. Reported so the drain is visible rather than looking
        // like the test kept playing past its own stopping rule.
        var gamesDrainedAfterVerdict = 0
        // Games counted as finished when the verdict latched. With the
        // verdict's start-order sample it splits the games past that sample
        // into those that finished before the verdict and the in-flight
        // remainder drained after it (`TournamentStats`).
        var sprtGamesFinishedAtDecision: Int?

        /// Whether a retiring slot should pick up another game.
        ///
        /// Under the score threshold this is the original fixed-schedule
        /// comparison, unchanged. Under SPRT it is "the test has not decided
        /// yet" — the sequential test, not a count, owns the sample size.
        func shouldSpawnAnotherGame() -> Bool {
            if let sprtMonitor { return sprtMonitor.shouldKeepPlaying }
            return nextGameIndexToSpawn < totalGames
        }

        /// The opening of a game: both games of a color-swapped pair get the
        /// same one.
        func playOpening(ofGame gameIndex: Int, in game: ActiveGame) throws {
            guard let openings else { return }
            try game.playOpening(openings[(gameIndex / 2) % openings.count])
        }

        // Initial slot fan-out. Each slot's ActiveGame is initialized
        // with the right (whiteNetwork, blackNetwork) assignment for
        // its gameIndex.
        //
        // `arenaCapPlies` does double duty: (1) sizes the per-side
        // staging scratches; (2) serves as the "max plies, otherwise
        // treat as draw" cap. Realistic chess games end well within
        // this bound via 50-move-rule / 3-fold-repetition / normal
        // termination, so the value is chosen high enough to be
        // effectively "no cap" while keeping the arithmetic well
        // clear of `Int.max` overflow in
        // `ActiveGame.resetForNewGame`'s `(newCap + 1) / 2` step.
        let arenaCapPlies = 1024
        for i in 0..<initialK {
            let candIsWhite = (i % 2 == 0)
            let (wNet, bNet) = candIsWhite
                ? (candidateNetwork, championNetwork)
                : (championNetwork, candidateNetwork)
            let (wSchedule, bSchedule): (SamplingSchedule, SamplingSchedule) = candIsWhite
                ? (candidateSchedule, championSchedule)
                : (championSchedule, candidateSchedule)
            let gameRandom = randomStreams.generator(.arenaGame(arenaIndex: arenaIndex, gameIndex: i))
            let g = ActiveGame(
                workerId: UInt16(truncatingIfNeeded: i),
                whiteNetwork: wNet,
                blackNetwork: bNet,
                capPlies: arenaCapPlies,
                whiteSchedule: wSchedule,
                blackSchedule: bSchedule,
                random: gameRandom
            )
            g.resetForNewGame(maxPliesCap: arenaCapPlies, whiteSchedule: wSchedule, blackSchedule: bSchedule, random: gameRandom)
            try playOpening(ofGame: i, in: g)
            games.append(g)
            gameIndices.append(i)
            aIsWhiteForSlot.append(candIsWhite)
            perSlotCandidateValues.append([])
            nextGameIndexToSpawn += 1
        }

        // Main loop: tick until all games complete or cancellation.
        // No pause/resume in arena (arenas are atomic from the
        // outer scheduler's POV).
        while !games.isEmpty {
            if Task.isCancelled || (isCancelled?() == true) {
                SessionLogger.shared.log(
                    "[ARENA-TICK] cancellation: dropping \(games.count) in-flight games"
                )
                break
            }

            try await runOneTick(
                games: games,
                P: P,
                candidateNetwork: candidateNetwork,
                championNetwork: championNetwork,
                scratches: scratches,
                candIndices: &candIndices,
                champIndices: &champIndices,
                compactIdx: &compactIdx,
                perSlotCandidateValues: &perSlotCandidateValues,
                stopsOnNonFinitePolicy: stopsOnNonFinitePolicy
            )

            // Game-end pass: serially walk slots; on completion,
            // either recycle the slot for the next gameIndex or
            // remove it from the active vector.
            //
            // Two completion paths:
            //   - natural: `engine.result != nil` (checkmate / stalemate / etc.)
            //   - max-plies-drop: `totalPliesPlayed >= maxPliesCap` and no
            //     natural result. Treat as a draw by `.stalemate` (the
            //     least-loaded synthetic outcome — most chess engines
            //     score "ran too long without termination" as a draw).
            //     Without this branch a stuck game would occupy its slot
            //     forever, looping through ticks with no progress.
            var i = 0
            while i < games.count {
                let g = games[i]
                let naturalResult = g.engine.result
                let hitMaxPlies = (naturalResult == nil)
                    && (g.totalPliesPlayed >= g.maxPliesCap)
                guard let result = naturalResult ?? (hitMaxPlies ? .stalemate : nil) else {
                    i += 1
                    continue
                }
                if hitMaxPlies {
                    SessionLogger.shared.log(
                        "[ARENA-TICK] slot \(i) gameIndex \(gameIndices[i]) hit max-plies cap \(g.maxPliesCap) — scoring as draw"
                    )
                }

                let gameIndex = gameIndices[i]
                let aIsWhite = aIsWhiteForSlot[i]
                let record = TournamentGameRecord(
                    gameIndex: gameIndex,
                    aIsWhite: aIsWhite,
                    result: result,
                    moveHistory: g.engine.moveHistory,
                    candidateValueSamples: perSlotCandidateValues[i]
                )

                completed += 1
                let candidateOutcome: ArenaSPRTStartOrderFeed.Outcome
                switch result {
                case .checkmate(let winner):
                    let aWon = (winner == .white && aIsWhite)
                        || (winner == .black && !aIsWhite)
                    if aWon {
                        aWins += 1
                        if aIsWhite { aWinsAsWhite += 1 } else { aWinsAsBlack += 1 }
                        candidateOutcome = .win
                    } else {
                        bWins += 1
                        if aIsWhite { aLossesAsWhite += 1 } else { aLossesAsBlack += 1 }
                        candidateOutcome = .loss
                    }
                case .stalemate,
                     .drawByFiftyMoveRule,
                     .drawByInsufficientMaterial,
                     .drawByThreefoldRepetition:
                    draws += 1
                    if aIsWhite { aDrawsAsWhite += 1 } else { aDrawsAsBlack += 1 }
                    candidateOutcome = .draw
                }

                diversityTracker?.recordGame(moves: record.moveHistory)
                onGameRecorded?(record)
                onGameCompleted?(completed, aWins, bWins, draws)

                // Feed the sequential test every game this one completes the
                // start-order run of, oldest first (`ArenaSPRTStartOrderFeed`).
                // The monitor ignores everything after the first final
                // decision, so the drain below cannot overwrite the verdict.
                if sprtMonitor != nil {
                    let alreadyDecided = sprtMonitor?.verdict != nil
                    for tally in sprtFeed.record(candidateOutcome, gameIndex: gameIndex) {
                        sprtMonitor?.observeCompletedGame(wins: tally.wins, draws: tally.draws, losses: tally.losses)
                    }
                    if alreadyDecided {
                        gamesDrainedAfterVerdict += 1
                    } else if let verdict = sprtMonitor?.verdict {
                        sprtGamesFinishedAtDecision = completed
                        SessionLogger.shared.log(
                            "[ARENA-TICK] SPRT decided \(verdict.decision.rawValue) on games 0..<\(verdict.gamesAtDecision) in start order "
                            + "W/D/L=\(verdict.wins)/\(verdict.draws)/\(verdict.losses) "
                            + (verdict.llr.map { String(format: "llr=%.4f", $0) } ?? "llr=undefined")
                            + " — \(completed) finished, draining \(games.count - 1) in-flight games"
                        )
                    }
                }

                // Recycle slot for next game, or retire it.
                if shouldSpawnAnotherGame() {
                    let nextIdx = nextGameIndexToSpawn
                    let candIsWhiteNext = (nextIdx % 2 == 0)
                    // Slot keeps its per-side scratches and per-ply
                    // metadata allocations from the previous game.
                    // Swap the (whiteNetwork, blackNetwork) pair
                    // in-place, then reset per-game state. Avoids
                    // allocating a fresh ActiveGame (and dropping
                    // the old one) per recycled tournament game.
                    let (wNet, bNet) = candIsWhiteNext
                        ? (candidateNetwork, championNetwork)
                        : (championNetwork, candidateNetwork)
                    let (wSchedule, bSchedule): (SamplingSchedule, SamplingSchedule) = candIsWhiteNext
                        ? (candidateSchedule, championSchedule)
                        : (championSchedule, candidateSchedule)
                    let g = games[i]
                    g.replaceNetworkRefs(white: wNet, black: bNet)
                    g.resetForNewGame(
                        maxPliesCap: arenaCapPlies,
                        whiteSchedule: wSchedule,
                        blackSchedule: bSchedule,
                        random: randomStreams.generator(.arenaGame(arenaIndex: arenaIndex, gameIndex: nextIdx))
                    )
                    try playOpening(ofGame: nextIdx, in: g)
                    gameIndices[i] = nextIdx
                    aIsWhiteForSlot[i] = candIsWhiteNext
                    // Clear the slot's candidate-value buffer for the
                    // new game while keeping its backing capacity.
                    perSlotCandidateValues[i].removeAll(keepingCapacity: true)
                    nextGameIndexToSpawn += 1
                    i += 1
                } else {
                    // No more games to spawn — this slot retires.
                    games.remove(at: i)
                    gameIndices.remove(at: i)
                    aIsWhiteForSlot.remove(at: i)
                    perSlotCandidateValues.remove(at: i)
                    // Do NOT advance i — we just shifted the next
                    // slot into position i.
                }
            }
        }

        if let verdict = sprtMonitor?.verdict {
            SessionLogger.shared.log(
                "[ARENA-TICK] driver done (SPRT \(verdict.decision.rawValue)), completed=\(completed), "
                + "decided at \(verdict.gamesAtDecision), drained \(gamesDrainedAfterVerdict) after the verdict"
            )
        } else if sprtConfig != nil {
            SessionLogger.shared.log(
                "[ARENA-TICK] driver done (SPRT undecided — cancelled), completed=\(completed)"
            )
        } else {
            SessionLogger.shared.log(
                "[ARENA-TICK] driver done, completed=\(completed)/\(totalGames)"
            )
        }

        return TournamentStats(
            gamesPlayed: aWins + bWins + draws,
            playerAWins: aWins,
            playerBWins: bWins,
            draws: draws,
            playerAWinsAsWhite: aWinsAsWhite,
            playerAWinsAsBlack: aWinsAsBlack,
            playerALossesAsWhite: aLossesAsWhite,
            playerALossesAsBlack: aLossesAsBlack,
            playerADrawsAsWhite: aDrawsAsWhite,
            playerADrawsAsBlack: aDrawsAsBlack,
            sprtVerdict: sprtMonitor?.verdict,
            sprtGamesFinishedAtDecision: sprtGamesFinishedAtDecision
        )
    }

    // MARK: - Tick body

    private func runOneTick(
        games: [ActiveGame],
        P: Int,
        candidateNetwork: ChessMPSNetwork,
        championNetwork: ChessMPSNetwork,
        scratches: TickArenaScratches,
        candIndices: inout [Int],
        champIndices: inout [Int],
        compactIdx: inout [Int],
        perSlotCandidateValues: inout [[CandidateValueSample]],
        stopsOnNonFinitePolicy: Bool
    ) async throws {
        let K = games.count
        // Encoding both arena networks expect (candidate is forked from the
        // champion, so they share an architecture). Hoisted to a Sendable
        // local for the parallel encode closure below.
        let encoding = candidateNetwork.inputEncoding
        let boardFloats = BoardEncoder.tensorLength(for: encoding)
        let policySize = ChessNetwork.policySize

        // Partition K games by current-side network. Compute the
        // inverse compactIdx map so the parallel encode pass can
        // write game `i`'s board into its compact slot in the
        // appropriate per-network scratch.
        //
        // We compare ChessMPSNetwork by reference identity (`===`).
        // ChessMPSNetwork is a class; the two networks passed in are
        // distinct instances for arena. Self-play uses one instance
        // for both sides, but TickTournamentDriver is only used for
        // arena — there the two are always distinct.
        candIndices.removeAll(keepingCapacity: true)
        champIndices.removeAll(keepingCapacity: true)
        for i in 0..<K {
            let net = games[i].currentNetwork
            if net === candidateNetwork {
                compactIdx[i] = candIndices.count
                candIndices.append(i)
            } else {
                compactIdx[i] = champIndices.count
                champIndices.append(i)
            }
        }

        // (a) Parallel encode. Per game i: write encoded board into
        //     `(candScratch or champScratch) + compactIdx[i] * boardFloats`
        //     depending on which network owns this ply.
        let gameRefs = games
        let compactIdxSnap = compactIdx
        let candCarrier = ArenaPointerCarrier(pointer: scratches.candTickScratch)
        let champCarrier = ArenaPointerCarrier(pointer: scratches.champTickScratch)
        let candNetRef = NetworkRefCarrier(network: candidateNetwork)
        await withTaskGroup(of: Void.self) { group in
            for p in 0..<P {
                group.addTask {
                    var i = p
                    while i < K {
                        let g = gameRefs[i]
                        let net = g.currentNetwork
                        let dst = (net === candNetRef.network ? candCarrier.pointer : champCarrier.pointer)
                            + compactIdxSnap[i] * boardFloats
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

        // (b) Two batched GPU forwards — one per non-empty sub-batch.
        //     Each consume closure memcpy's the policy + value
        //     readback into the corresponding per-network policy /
        //     value scratch and discards the third arg (W/D/L softmax)
        //     — the draw-watch monitor is self-play only; arena games
        //     are short and not the watch target. Sequential calls
        //     (the network's `executionQueue` would serialize them
        //     anyway). For very small sub-batches the GPU pays a
        //     per-call overhead; skip empty calls.
        let candCount = candIndices.count
        let champCount = champIndices.count
        // Candidate and champion forward passes are independent — two
        // distinct `ChessMPSNetwork` instances with their own MPSGraph
        // executables and `executionQueue`s. Submitting them
        // concurrently lets the Apple Silicon scheduler interleave
        // them on the GPU instead of forcing the second one to wait
        // for the first to fully drain. The two `consume` closures
        // write into disjoint scratch (cand / champ), so there's no
        // shared state to race on.
        @Sendable func runCandidate() async throws {
            guard candCount > 0 else { return }
            let policyTarget = ArenaPointerCarrier(pointer: scratches.candPolicyScratch)
            let valueTarget = ArenaPointerCarrier(pointer: scratches.candValueScratch)
            // The `consume` closure on `evaluateBatched` is non-throwing
            // by signature (used on the hot self-play path), so a nil
            // baseAddress can't be raised out of the closure directly.
            // Capture into a Sendable flag and rethrow after `await` —
            // the call site already propagates errors up to
            // SessionController+Arena's do/catch, which aborts the
            // arena cleanly without taking the app down.
            let nilFlag = SyncBox<Bool>(false)
            try await candidateNetwork.evaluateBatched(
                batchBoardsPointer: UnsafePointer(scratches.candTickScratch),
                floatCount: candCount * boardFloats,
                count: candCount
            ) { policyBuf, valueBuf, _ in
                // Third arg (wdlProbs) is the W/D/L softmax — consumed
                // only by self-play's `DrawWatchTracker`. Arena games
                // are short and not the watch target; ignore it here.
                guard let pBase = policyBuf.baseAddress, let vBase = valueBuf.baseAddress else {
                    nilFlag.value = true
                    return
                }
                policyTarget.pointer.update(from: pBase, count: candCount * policySize)
                valueTarget.pointer.update(from: vBase, count: candCount)
            }
            if nilFlag.value {
                throw TickTournamentDriverError.nilEvaluationBuffer(side: "candidate")
            }
        }
        @Sendable func runChampion() async throws {
            guard champCount > 0 else { return }
            let policyTarget = ArenaPointerCarrier(pointer: scratches.champPolicyScratch)
            let valueTarget = ArenaPointerCarrier(pointer: scratches.champValueScratch)
            let nilFlag = SyncBox<Bool>(false)
            try await championNetwork.evaluateBatched(
                batchBoardsPointer: UnsafePointer(scratches.champTickScratch),
                floatCount: champCount * boardFloats,
                count: champCount
            ) { policyBuf, valueBuf, _ in
                guard let pBase = policyBuf.baseAddress, let vBase = valueBuf.baseAddress else {
                    nilFlag.value = true
                    return
                }
                policyTarget.pointer.update(from: pBase, count: champCount * policySize)
                valueTarget.pointer.update(from: vBase, count: champCount)
            }
            if nilFlag.value {
                throw TickTournamentDriverError.nilEvaluationBuffer(side: "champion")
            }
        }
        async let candDone: Void = runCandidate()
        async let champDone: Void = runChampion()
        try await candDone
        try await champDone

        // Snapshot the candidate value scalar + pre-apply ply for each
        // candidate-to-move slot, before the sample+apply pass mutates
        // engine state and increments `totalPliesPlayed`. The captured
        // ply index is the ply about to be played — the 0-indexed place
        // of the move in the game's full history, a played opening
        // included — and the value is
        // `p_win - p_loss` from the candidate's perspective
        // (side-to-move == candidate this ply).
        //
        // Material advantage and total material are read from the
        // pre-apply board right here — the candidate is the side to
        // move at every candidate slot. The chosen-move policy
        // probability, by contrast, is only known once the parallel
        // apply pass below has sampled, so the complete
        // `CandidateValueSample` is assembled in a sequential pass
        // after that (see `pendingCandidateSamples` and the post-tick
        // assembly loop). Drained per-game into the
        // `TournamentGameRecord` for the post-arena breakdown summaries.
        var pendingCandidateSamples: [(slot: Int, ply: Int, value: Float, materialAdvantage: Int, totalMaterial: Int)] = []
        pendingCandidateSamples.reserveCapacity(candIndices.count)
        for compact in 0..<candIndices.count {
            let slotIdx = candIndices[compact]
            let g = games[slotIdx]
            // Skip slots whose engine has already produced a terminal
            // result this tick — the encode pass still wrote a board
            // for them (they were partitioned by side-to-move before
            // any result check), but the value isn't a meaningful
            // "trainer assessment of this game" sample.
            if g.engine.result != nil { continue }
            let material = ArenaMaterial.summary(
                board: g.engine.state.board,
                candidateColor: g.engine.state.currentPlayer
            )
            pendingCandidateSamples.append(
                (slot: slotIdx,
                 ply: g.engine.moveHistory.count,
                 value: scratches.candValueScratch[compact],
                 materialAdvantage: material.advantage,
                 totalMaterial: material.total)
            )
        }

        // (c) Parallel sample + apply. Per game i: pick its policy
        //     slice from the right per-network scratch (using
        //     compactIdx[i]), sample, apply, record.
        let candPolicyCarrier = ArenaPointerCarrier(pointer: scratches.candPolicyScratch)
        let champPolicyCarrier = ArenaPointerCarrier(pointer: scratches.champPolicyScratch)
        let probsCarrier = ArenaPointerCarrier(pointer: scratches.samplerProbsScratch)
        let etaCarrier = ArenaPointerCarrier(pointer: scratches.samplerEtaScratch)
        let chosenProbCarrier = ArenaPointerCarrier(pointer: scratches.candChosenProbScratch)
        let nonFinitePolicy = SyncBox<TickTournamentDriverError?>(nil)
        // Capture for closure
        let scratchCandCarrier = candCarrier
        let scratchChampCarrier = champCarrier
        await withTaskGroup(of: Void.self) { group in
            for p in 0..<P {
                group.addTask {
                    var i = p
                    while i < K {
                        let g = gameRefs[i]
                        if g.engine.result != nil {
                            i += P
                            continue
                        }
                        let legalMoves = g.engine.currentLegalMoves
                        if legalMoves.isEmpty {
                            i += P
                            continue
                        }
                        let sideToMove = g.engine.state.currentPlayer
                        let net = g.currentNetwork
                        let isCand = (net === candNetRef.network)
                        let compact = compactIdxSnap[i]
                        let policySliceStart = (isCand ? candPolicyCarrier.pointer : champPolicyCarrier.pointer)
                            .advanced(by: compact * policySize)
                        let policySliceBuf = UnsafeBufferPointer<Float>(
                            start: policySliceStart, count: policySize
                        )
                        let probsSliceStart = probsCarrier.pointer
                            .advanced(by: i * MoveSampler.scratchCapacity)
                        let probsSliceBuf = UnsafeMutableBufferPointer<Float>(
                            start: probsSliceStart, count: MoveSampler.scratchCapacity
                        )
                        let etaSliceStart = etaCarrier.pointer
                            .advanced(by: i * MoveSampler.scratchCapacity)
                        let etaSliceBuf = UnsafeMutableBufferPointer<Float>(
                            start: etaSliceStart, count: MoveSampler.scratchCapacity
                        )

                        let gameTotalPly = g.totalPliesPlayed
                        let result = g.sampleMove(
                            logits: policySliceBuf,
                            legalMoves: legalMoves,
                            currentPlayer: sideToMove,
                            ply: gameTotalPly,
                            probsScratch: probsSliceBuf,
                            etaScratch: etaSliceBuf
                        )

                        // A NaN or +infinity among the legal logits makes the
                        // whole softmax, and so the chosen move's probability,
                        // NaN. (-infinity only rules its own move out.)
                        if stopsOnNonFinitePolicy, !result.chosenProbability.isFinite {
                            nonFinitePolicy.value = .nonFinitePolicy(
                                side: isCand ? "candidate" : "champion", gamePly: g.engine.moveHistory.count)
                        }

                        // Record the candidate's commitment to the move
                        // it just sampled — the post-temperature policy
                        // probability — so the post-tick assembly pass
                        // can complete this slot's `CandidateValueSample`.
                        // Champion slots aren't summarized, so skip them.
                        // Distinct `i` per task ⇒ no cross-slot races.
                        if isCand {
                            chosenProbCarrier.pointer[i] = result.chosenProbability
                        }

                        // Material-count loop kept inline; same
                        // cheap 64-square iteration as self-play.
                        var matCount: Int = 0
                        for sq in g.engine.state.board {
                            if let piece = sq, piece.type != .pawn {
                                matCount += 1
                            }
                        }
                        let materialCount = UInt8(min(matCount, Int(UInt8.max)))

                        let plyTau = g.schedule(for: sideToMove).tau(forPly: gameTotalPly)
                        let encodedSrc = (isCand ? scratchCandCarrier.pointer : scratchChampCarrier.pointer)
                            + compact * boardFloats
                        g.recordPly(
                            side: sideToMove,
                            encodedBoardSrc: UnsafePointer(encodedSrc),
                            policyIndex: result.policyIndex,
                            samplingTau: plyTau,
                            materialCount: materialCount
                        )

                        do {
                            try g.engine.applyMoveAndAdvance(result.move)
                        } catch {
                            SessionLogger.shared.log(
                                "[ARENA-TICK] applyMoveAndAdvance threw on slot \(i): \(error)"
                            )
                        }
                        i += P
                    }
                }
            }
        }

        if let error = nonFinitePolicy.value { throw error }

        // Post-tick assembly: complete each candidate-to-move ply's
        // `CandidateValueSample` now that the apply pass has produced
        // its chosen-move policy probability. Every slot in
        // `pendingCandidateSamples` is a non-terminal candidate-to-move
        // slot — exactly the set the apply pass sampled (a non-terminal
        // position always has at least one legal move) — so
        // `candChosenProbScratch` holds a freshly written probability
        // for each one this tick.
        for pending in pendingCandidateSamples {
            perSlotCandidateValues[pending.slot].append(
                CandidateValueSample(
                    ply: pending.ply,
                    value: pending.value,
                    policyProbability: scratches.candChosenProbScratch[pending.slot],
                    materialAdvantage: pending.materialAdvantage,
                    totalMaterial: pending.totalMaterial
                )
            )
        }
    }
}

// MARK: - Per-tick scratches (per-network)

/// Heap-allocated scratch buffers for one arena tournament's worth
/// of ticks. Sized to capK (the initial slot count); arena K only
/// ever shrinks, so this allocation is one-shot per arena run.
/// Mirrors `BatchedSelfPlayDriver`'s tick scratches but duplicated
/// per network (candidate + champion) so the partition pass can
/// write into the right contiguous sub-batch.
private final class TickArenaScratches: @unchecked Sendable {
    let capK: Int
    /// Encoded-board width (floats) for the arena networks' architecture.
    /// Stored so the tick-scratch alloc and dealloc agree on the stride.
    let boardFloats: Int
    let candTickScratch: UnsafeMutablePointer<Float>     // capK * boardFloats
    let champTickScratch: UnsafeMutablePointer<Float>    // capK * boardFloats
    let candPolicyScratch: UnsafeMutablePointer<Float>   // capK * policySize
    let champPolicyScratch: UnsafeMutablePointer<Float>  // capK * policySize
    let candValueScratch: UnsafeMutablePointer<Float>    // capK
    let champValueScratch: UnsafeMutablePointer<Float>   // capK
    let candChosenProbScratch: UnsafeMutablePointer<Float> // capK
    let samplerProbsScratch: UnsafeMutablePointer<Float> // capK * MoveSampler.scratchCapacity
    let samplerEtaScratch: UnsafeMutablePointer<Float>   // capK * MoveSampler.scratchCapacity

    init(capK: Int, boardFloats: Int) {
        precondition(capK >= 1, "TickArenaScratches.init: capK must be >= 1")
        self.capK = capK
        self.boardFloats = boardFloats
        let policySize = ChessNetwork.policySize
        let scratchCap = MoveSampler.scratchCapacity

        self.candTickScratch    = Self.alloc(capK * boardFloats)
        self.champTickScratch   = Self.alloc(capK * boardFloats)
        self.candPolicyScratch  = Self.alloc(capK * policySize)
        self.champPolicyScratch = Self.alloc(capK * policySize)
        self.candValueScratch   = Self.alloc(capK)
        self.champValueScratch  = Self.alloc(capK)
        self.candChosenProbScratch = Self.alloc(capK)
        self.samplerProbsScratch = Self.alloc(capK * scratchCap)
        self.samplerEtaScratch   = Self.alloc(capK * scratchCap)
    }

    private static func alloc(_ count: Int) -> UnsafeMutablePointer<Float> {
        let p = UnsafeMutablePointer<Float>.allocate(capacity: count)
        p.initialize(repeating: 0, count: count)
        return p
    }

    func deallocate() {
        let policySize = ChessNetwork.policySize
        let scratchCap = MoveSampler.scratchCapacity
        candTickScratch.deinitialize(count: capK * boardFloats);   candTickScratch.deallocate()
        champTickScratch.deinitialize(count: capK * boardFloats);  champTickScratch.deallocate()
        candPolicyScratch.deinitialize(count: capK * policySize);  candPolicyScratch.deallocate()
        champPolicyScratch.deinitialize(count: capK * policySize); champPolicyScratch.deallocate()
        candValueScratch.deinitialize(count: capK);  candValueScratch.deallocate()
        champValueScratch.deinitialize(count: capK); champValueScratch.deallocate()
        candChosenProbScratch.deinitialize(count: capK); candChosenProbScratch.deallocate()
        samplerProbsScratch.deinitialize(count: capK * scratchCap); samplerProbsScratch.deallocate()
        samplerEtaScratch.deinitialize(count: capK * scratchCap);   samplerEtaScratch.deallocate()
    }
}

// MARK: - Sendable carrier for the network reference

/// `ChessMPSNetwork` is `@unchecked Sendable`, so a bare reference
/// crosses task boundaries fine. The carrier exists only so the
/// closures inside `runOneTick`'s task groups have a single
/// captured value to refer to (without having to repeat
/// `candidateNetwork === net` everywhere — clearer than a captured
/// raw reference, and matches the `ArenaPointerCarrier` carrier
/// pattern used for pointer state).
private struct NetworkRefCarrier: @unchecked Sendable {
    let network: ChessMPSNetwork
}

// MARK: - Sendable carrier for pointer state (file-private duplicate
// of the same shim in `BatchedSelfPlayDriver.swift`. Used inside the
// `runOneTick` task groups to satisfy Swift 6 strict-concurrency
// without exposing the carrier across files.)
private struct ArenaPointerCarrier: @unchecked Sendable {
    let pointer: UnsafeMutablePointer<Float>
}
