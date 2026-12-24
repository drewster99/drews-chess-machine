import Foundation

/// One concurrent self-play game in the upcoming tick-driver topology.
///
/// Owns the chess engine plus all per-game completed-ply staging
/// buffers needed for the bulk replay-buffer flush at game end. Lives
/// for the lifetime of the slot (driver-allocated once, reused across
/// many games via `resetForNewGame`), not the lifetime of one game —
/// so per-game reset does not free/realloc unless the user has
/// increased `maxPliesPerGame` past the current capacity.
///
/// **Layout choice (Option A from the design):** each side has its own
/// contiguous staging run (white plies 0,1,2,... then 1:1 mirror for
/// black). Mirrors today's two-`MPSChessPlayer` model bit-for-bit, so
/// the bulk `ReplayBuffer.append` calls at flush time stay one
/// memcpy per side per field. Per-game memory scales with `capPlies`
/// (one position's encoded-board floats × `capPlies` × two fields
/// for white plus the same for black, plus the per-ply scalar
/// fields) — substantially below the pre-rework
/// `MPSChessPlayer`-based self-play path which pre-allocated full
/// fixed-length board-history scratch per player.
///
/// **Per-side cap math.** A game of up to `capPlies` total plies has at
/// most `capPlies / 2 + capPlies % 2` plies from white and the rest
/// from black. We allocate `perSideCap = (capPlies + 1) / 2` for both
/// sides — covers the odd-ply case where the game ends on white's
/// move with one more white ply than black.
///
/// **Thread safety.** Driver-owned; mutated only from the tick driver's
/// task. Marked `@unchecked Sendable` to match the project convention
/// for driver-private state (no internal lock — single-task access).
final class ActiveGame: @unchecked Sendable {

    // MARK: - Constants

    /// Per-position STORED board size in floats — the single mover-relative
    /// frame, `planesPerFrame × 64`, NOT the full network-input width. For
    /// single-frame encodings (basic20/basic30) this equals the full
    /// `tensorLength`; for a history encoding (full10ply200) it is just
    /// frame 0 (1,280 floats) because the replay buffer stores each ply
    /// once and reconstructs the history stack at sample time. `recordPly`
    /// therefore copies only the first `boardFloats` floats of the driver's
    /// full inference encoding (frame 0 sits at the start of that buffer).
    /// `init` can't use this computed accessor before every stored property
    /// is set, so it derives the same value from the `whiteNetwork`
    /// parameter directly and passes it into `allocBoardScratch`.
    private var boardFloats: Int {
        whiteNetwork.inputEncoding.planesPerFrame * ChessNetwork.boardSize * ChessNetwork.boardSize
    }

    // MARK: - Identity (set once at init or per-game reset)

    /// Slot-stable worker stamp, attached to each appended position so
    /// `[BATCH-STATS]` can detect per-worker over-representation. Set
    /// once at init by the driver from its monotonic `nextWorkerId`
    /// counter; survives `resetForNewGame`.
    let workerId: UInt16

    /// Bumped on every `resetForNewGame`. The first game on this slot
    /// starts at `1` (init sets `0`; reset bumps before recording any
    /// ply). Stamped into each appended position.
    private(set) var intraWorkerGameIndex: UInt32 = 0

    /// White-side network reference. For self-play this is the
    /// champion; for arena it's whichever network plays white in this
    /// particular game. The driver uses
    /// `currentNetwork` (which reads white/black off this and
    /// `state.currentPlayer`) to partition K games into per-network
    /// sub-batches per tick.
    ///
    /// `var` so the arena's slot-recycle path (which alternates
    /// candidate / champion across the white side per game) can swap
    /// the pair on the same slot via `replaceNetworkRefs(white:black:)`
    /// instead of allocating a fresh `ActiveGame` per game. Self-play
    /// never touches it after init.
    private(set) var whiteNetwork: ChessMPSNetwork

    /// Black-side network reference. See `whiteNetwork`. In self-play
    /// this points at the same instance as `whiteNetwork` — both
    /// sides play the same champion.
    private(set) var blackNetwork: ChessMPSNetwork

    // MARK: - Per-game live state

    /// Engine for the currently-in-flight game. Replaced on
    /// `resetForNewGame`; the previous instance is dropped (its move
    /// history and repetition state are no longer needed once the
    /// game has been flushed).
    private(set) var engine: ChessGameEngine

    /// Sampling schedule active for this game. Captured at
    /// `resetForNewGame` time so a mid-game schedule edit doesn't
    /// retroactively change tau values for plies already played
    /// (matches today's behavior — `MPSChessPlayer` reads `schedule`
    /// each ply but the driver only assigns `schedule` between games).
    /// One per side, so a match can sample its two players at different
    /// temperatures; every other driver gives both sides the same one.
    private(set) var whiteSchedule: SamplingSchedule
    private(set) var blackSchedule: SamplingSchedule

    /// The schedule `side`'s moves are sampled under in the current game.
    func schedule(for side: PieceColor) -> SamplingSchedule {
        side == .white ? whiteSchedule : blackSchedule
    }

    /// Maximum total plies (white + black combined) before the game
    /// is dropped without flush. Latched at `resetForNewGame` so
    /// in-flight games keep their original cap (matches today).
    private(set) var maxPliesCap: Int

    /// Wall time the current game started. Used by the driver to
    /// publish `gameDurationMs` into `ParallelWorkerStatsBox`.
    private(set) var gameStartedAt: CFAbsoluteTime

    /// The current game's own random stream (`selfplay.game.<serial>`,
    /// `arena.<a>.game.<g>` or `vsuci.game.<serial>`), replaced with each new
    /// game. Every draw the game makes — each move sample and the draw-keep
    /// decision — comes from it, inside the game's own task, so a game's
    /// moves depend only on its stream, its positions and the network's
    /// outputs: not on how many other games run, which slot it occupies, or
    /// the order the tick's parallel tasks finish in. No lock: one task owns
    /// a game at a time.
    private var random: DCMRandom

    // MARK: - Per-game completed-ply staging (per-side)

    /// Current per-side allocated capacity (in plies). Equal to
    /// `(currentCapPlies + 1) / 2`. Tracked separately from
    /// `maxPliesCap` so a reset can decide whether to reuse or
    /// reallocate without re-computing.
    private(set) var perSideCap: Int

    /// Per-side encoded-board staging. Each row is `boardFloats`
    /// floats; row `i` corresponds to the i'th ply that THIS side
    /// played. Allocated via raw pointer so layout matches what
    /// `ReplayBuffer.append(boards: UnsafePointer<Float>, ...)`
    /// expects and the bulk flush is a memcpy-style read.
    private var whiteBoardScratch: UnsafeMutablePointer<Float>
    private var blackBoardScratch: UnsafeMutablePointer<Float>

    /// Per-ply policy index (0..<ChessNetwork.policySize) — the index
    /// of the move actually played, in the policy-vector frame for
    /// the side that played it. Source: `MoveSampler.Result.policyIndex`.
    private var whitePolicyIndices: UnsafeMutablePointer<Int32>
    private var blackPolicyIndices: UnsafeMutablePointer<Int32>

    /// Per-recorded-ply **game-total** ply index — the position's
    /// 0-indexed half-move count from the start of the game. White's
    /// recorded positions land on even plies (0, 2, 4, …), black's
    /// on odd plies (1, 3, 5, …). Saturates at UInt16.max — chess
    /// games can't reach that under any realistic cap. Phase-histogram
    /// bucketing in `PhaseHistogram.plyBucket` consumes this value
    /// directly (cutoffs ≤15 / 16–35 / 36–75 / 76–125 / 126+).
    private var whitePlyIndices: UnsafeMutablePointer<UInt16>
    private var blackPlyIndices: UnsafeMutablePointer<UInt16>

    /// Per-ply sampling temperature used at this ply, from
    /// `schedule.tau(forPly:)`. Stored so post-hoc analysis can
    /// reconstruct what temperature each training example was drawn at.
    private var whiteSamplingTaus: UnsafeMutablePointer<Float>
    private var blackSamplingTaus: UnsafeMutablePointer<Float>

    /// Per-ply 64-bit hash of the encoded-board bytes. Used by the
    /// replay buffer's per-hash WLD counters and diagnostic dedup.
    private var whiteStateHashes: UnsafeMutablePointer<UInt64>
    private var blackStateHashes: UnsafeMutablePointer<UInt64>

    /// Per-ply non-pawn piece count, for material-bucket phase
    /// classification.
    private var whiteMaterialCounts: UnsafeMutablePointer<UInt8>
    private var blackMaterialCounts: UnsafeMutablePointer<UInt8>

    /// Number of plies the white side has recorded this game.
    private(set) var whitePliesRecorded: Int = 0
    /// Number of plies the black side has recorded this game.
    private(set) var blackPliesRecorded: Int = 0

    // MARK: - Per-game merged flush staging (reverse game-ply order)

    /// Reusable merged staging for `flush`. The two per-side runs are
    /// interleaved here in REVERSE game-ply order (ply descending: the
    /// last ply played first, the opening ply last) so the whole game
    /// lands as one contiguous, reverse-chronological `ReplayBuffer`
    /// append — which is exactly the layout the trainer's history
    /// reconstruction reads: from any sampled ply's slot, the
    /// `historyFrameCount-1` chronological priors sit at the next ring
    /// slots forward. Capacity is `perSideCap * 2` (the max total plies);
    /// grown in lock-step with the per-side scratch. Contents are
    /// overwritten each flush, never read stale.
    private var mergedBoardScratch: UnsafeMutablePointer<Float>
    private var mergedPolicyIndices: UnsafeMutablePointer<Int32>
    private var mergedPlyIndices: UnsafeMutablePointer<UInt16>
    private var mergedSamplingTaus: UnsafeMutablePointer<Float>
    private var mergedStateHashes: UnsafeMutablePointer<UInt64>
    private var mergedMaterialCounts: UnsafeMutablePointer<UInt8>
    /// Per-row outcome for the merged block: white-mover rows carry
    /// `whiteOutcome` (+1/0/−1), black-mover rows carry its negation.
    private var mergedOutcomes: UnsafeMutablePointer<Float>
    /// Per-row policy credit for the merged block; filled only by a flush
    /// that is given credits.
    private var mergedPolicyCredits: UnsafeMutablePointer<Float>

    // MARK: - Draw-watch (stealth pDraw monitor — does NOT affect gameplay)

    /// Running count of consecutive plies (any side) for which the
    /// network reported `pDraw >= drawWatchPDrawThreshold` (read once
    /// per tick by the driver from `TrainingParameters.shared`).
    /// Reset to 0 at game start and on any below-threshold ply. The
    /// driver inspects this counter inline inside the network's
    /// `consume` closure, before recording the ply. **Observation only**
    /// — the value never influences move selection or termination.
    var drawWatchConsecutivePliesAboveThreshold: UInt16 = 0

    /// 0-indexed game-total ply at which the N-ply streak FIRST
    /// completed this game (i.e. the Nth consecutive above-threshold
    /// ply). `nil` until that happens — and stays at the first value
    /// for the rest of the game; subsequent streaks within the same
    /// game do NOT overwrite it. Reset to nil on game start. The
    /// driver passes this to `DrawWatchTracker.recordGameCompleted`
    /// at game-end so the tracker can bucket the game by where its
    /// confident-draw signal first appeared.
    var drawWatchFirstFlagPlyIndex: UInt16?

    /// When true, the driver drops this game on the spot in the
    /// next `handleGameEnds` pass — same drop path as ply-cap-
    /// terminated games (no flush to the replay buffer). Set inside
    /// the consume closure when the N-ply streak completes AND the
    /// `drawWatchTerminateGames` parameter toggle is on. Reset to
    /// false on game start. Sample-and-apply also checks this so
    /// it skips the slot's about-to-be-played move (the game ends
    /// HERE, not one ply later).
    var drawWatchTerminationRequested: Bool = false

    // MARK: - Convenience

    /// Total plies played in the current game (both sides). Compared
    /// against `maxPliesCap` by the driver's game-end pass to detect
    /// max-plies drops.
    var totalPliesPlayed: Int { whitePliesRecorded + blackPliesRecorded }

    /// Network the current side-to-move uses. Self-play: both sides
    /// resolve to the same champion. Arena: alternates between
    /// candidate and champion across the K active games.
    var currentNetwork: ChessMPSNetwork {
        engine.state.currentPlayer == .white ? whiteNetwork : blackNetwork
    }

    // MARK: - Init / deinit

    /// Allocates all per-side scratch and creates a fresh engine. The
    /// per-side cap is derived from `capPlies` (the total-game cap)
    /// as `(capPlies + 1) / 2`.
    ///
    /// `random` is the first game's stream. A driver that immediately starts
    /// the slot's first game with `resetForNewGame` passes that game's stream
    /// to both; a game whose moves come from a record (corpus replay) never
    /// draws and passes `DCMRandom.seededFromSystem()`.
    convenience init(
        workerId: UInt16,
        whiteNetwork: ChessMPSNetwork,
        blackNetwork: ChessMPSNetwork,
        capPlies: Int,
        schedule: SamplingSchedule,
        random: DCMRandom
    ) {
        self.init(workerId: workerId, whiteNetwork: whiteNetwork, blackNetwork: blackNetwork, capPlies: capPlies,
                  whiteSchedule: schedule, blackSchedule: schedule, random: random)
    }

    /// As `init(workerId:whiteNetwork:blackNetwork:capPlies:schedule:random:)`,
    /// with each side's own sampling schedule.
    init(
        workerId: UInt16,
        whiteNetwork: ChessMPSNetwork,
        blackNetwork: ChessMPSNetwork,
        capPlies: Int,
        whiteSchedule: SamplingSchedule,
        blackSchedule: SamplingSchedule,
        random: DCMRandom
    ) {
        precondition(capPlies >= 1, "ActiveGame.init: capPlies must be >= 1")
        self.workerId = workerId
        self.random = random
        self.whiteNetwork = whiteNetwork
        self.blackNetwork = blackNetwork
        self.engine = ChessGameEngine()
        self.whiteSchedule = whiteSchedule
        self.blackSchedule = blackSchedule
        self.maxPliesCap = capPlies
        self.gameStartedAt = CFAbsoluteTimeGetCurrent()

        let sideCap = (capPlies + 1) / 2
        self.perSideCap = sideCap

        // STORED single-frame width for these networks' architecture —
        // `planesPerFrame × 64`. Derived from the parameter (not the
        // computed `boardFloats`, which can't run until every stored
        // property is initialized). For history encodings this is one
        // frame, matching `ReplayBuffer.floatsPerBoard`.
        let bf = whiteNetwork.inputEncoding.planesPerFrame
            * ChessNetwork.boardSize * ChessNetwork.boardSize
        self.whiteBoardScratch = Self.allocBoardScratch(sideCap, boardFloats: bf)
        self.blackBoardScratch = Self.allocBoardScratch(sideCap, boardFloats: bf)
        self.whitePolicyIndices = Self.allocInt32(sideCap)
        self.blackPolicyIndices = Self.allocInt32(sideCap)
        self.whitePlyIndices = Self.allocUInt16(sideCap)
        self.blackPlyIndices = Self.allocUInt16(sideCap)
        self.whiteSamplingTaus = Self.allocFloat(sideCap)
        self.blackSamplingTaus = Self.allocFloat(sideCap)
        self.whiteStateHashes = Self.allocUInt64(sideCap)
        self.blackStateHashes = Self.allocUInt64(sideCap)
        self.whiteMaterialCounts = Self.allocUInt8(sideCap)
        self.blackMaterialCounts = Self.allocUInt8(sideCap)

        // Merged flush staging holds up to both sides at once.
        let mergedCap = sideCap * 2
        self.mergedBoardScratch = Self.allocBoardScratch(mergedCap, boardFloats: bf)
        self.mergedPolicyIndices = Self.allocInt32(mergedCap)
        self.mergedPlyIndices = Self.allocUInt16(mergedCap)
        self.mergedSamplingTaus = Self.allocFloat(mergedCap)
        self.mergedStateHashes = Self.allocUInt64(mergedCap)
        self.mergedMaterialCounts = Self.allocUInt8(mergedCap)
        self.mergedOutcomes = Self.allocFloat(mergedCap)
        self.mergedPolicyCredits = Self.allocFloat(mergedCap)
    }

    deinit {
        let bf = boardFloats
        whiteBoardScratch.deinitialize(count: perSideCap * bf)
        whiteBoardScratch.deallocate()
        blackBoardScratch.deinitialize(count: perSideCap * bf)
        blackBoardScratch.deallocate()
        whitePolicyIndices.deinitialize(count: perSideCap); whitePolicyIndices.deallocate()
        blackPolicyIndices.deinitialize(count: perSideCap); blackPolicyIndices.deallocate()
        whitePlyIndices.deinitialize(count: perSideCap);    whitePlyIndices.deallocate()
        blackPlyIndices.deinitialize(count: perSideCap);    blackPlyIndices.deallocate()
        whiteSamplingTaus.deinitialize(count: perSideCap);  whiteSamplingTaus.deallocate()
        blackSamplingTaus.deinitialize(count: perSideCap);  blackSamplingTaus.deallocate()
        whiteStateHashes.deinitialize(count: perSideCap);   whiteStateHashes.deallocate()
        blackStateHashes.deinitialize(count: perSideCap);   blackStateHashes.deallocate()
        whiteMaterialCounts.deinitialize(count: perSideCap); whiteMaterialCounts.deallocate()
        blackMaterialCounts.deinitialize(count: perSideCap); blackMaterialCounts.deallocate()

        let mergedCap = perSideCap * 2
        mergedBoardScratch.deinitialize(count: mergedCap * bf); mergedBoardScratch.deallocate()
        mergedPolicyIndices.deinitialize(count: mergedCap);  mergedPolicyIndices.deallocate()
        mergedPlyIndices.deinitialize(count: mergedCap);     mergedPlyIndices.deallocate()
        mergedSamplingTaus.deinitialize(count: mergedCap);   mergedSamplingTaus.deallocate()
        mergedStateHashes.deinitialize(count: mergedCap);    mergedStateHashes.deallocate()
        mergedMaterialCounts.deinitialize(count: mergedCap); mergedMaterialCounts.deallocate()
        mergedOutcomes.deinitialize(count: mergedCap);       mergedOutcomes.deallocate()
        mergedPolicyCredits.deinitialize(count: mergedCap);  mergedPolicyCredits.deallocate()
    }

    // MARK: - Lifecycle

    /// Reset for a new game. Bumps `intraWorkerGameIndex`, refreshes
    /// the engine + schedule + cap, and zeros the per-side fill
    /// counters. Staging contents are NOT zeroed — each ply's
    /// `recordPly` overwrites its slot before any read (matching
    /// today's `MPSChessPlayer.onNewGame` convention).
    ///
    /// If `maxPliesCap > perSideCap * 2` (the user grew the cap
    /// since this slot was allocated), all per-side scratch is
    /// reallocated to the new size. Cap shrinks are ignored — never
    /// shrinks (avoids thrash when the user toggles back and forth).
    ///
    /// `random` is the new game's own stream (see `random`).
    func resetForNewGame(maxPliesCap newCap: Int, schedule newSchedule: SamplingSchedule, random newRandom: DCMRandom) {
        resetForNewGame(maxPliesCap: newCap, whiteSchedule: newSchedule, blackSchedule: newSchedule, random: newRandom)
    }

    /// As `resetForNewGame(maxPliesCap:schedule:random:)`, with each side's
    /// own sampling schedule.
    func resetForNewGame(
        maxPliesCap newCap: Int, whiteSchedule newWhiteSchedule: SamplingSchedule,
        blackSchedule newBlackSchedule: SamplingSchedule, random newRandom: DCMRandom
    ) {
        precondition(newCap >= 1, "ActiveGame.resetForNewGame: newCap must be >= 1")
        intraWorkerGameIndex &+= 1
        random = newRandom
        engine = ChessGameEngine()
        whiteSchedule = newWhiteSchedule
        blackSchedule = newBlackSchedule
        maxPliesCap = newCap
        gameStartedAt = CFAbsoluteTimeGetCurrent()
        whitePliesRecorded = 0
        blackPliesRecorded = 0
        drawWatchConsecutivePliesAboveThreshold = 0
        drawWatchFirstFlagPlyIndex = nil
        drawWatchTerminationRequested = false

        let neededSideCap = (newCap + 1) / 2
        if neededSideCap > perSideCap {
            growSideScratches(to: neededSideCap)
        }
    }

    /// Sample the move for the current position from this game's stream,
    /// under the schedule of the side to move. See `MoveSampler.sampleMove`.
    func sampleMove(
        logits: UnsafeBufferPointer<Float>,
        legalMoves: [ChessMove],
        currentPlayer: PieceColor,
        ply: Int,
        probsScratch: UnsafeMutableBufferPointer<Float>,
        etaScratch: UnsafeMutableBufferPointer<Float>
    ) -> MoveSampler.Result {
        MoveSampler.sampleMove(
            logits: logits,
            legalMoves: legalMoves,
            currentPlayer: currentPlayer,
            ply: ply,
            schedule: schedule(for: currentPlayer),
            probsScratch: probsScratch,
            etaScratch: etaScratch,
            rng: &random
        )
    }

    /// A uniform draw in [0, 1) from this game's stream, for a decision about
    /// the game itself (the self-play draw-keep filter at game end).
    func nextUnitDouble() -> Double {
        random.nextUnitDouble()
    }

    /// Plays an opening chosen for the game, without asking either network.
    /// The moves are in the engine's history but are not recorded plies, so
    /// `totalPliesPlayed` — the temperature schedule's ply and the ply cap —
    /// counts from the end of the opening.
    func playOpening(_ moves: [ChessMove]) throws {
        precondition(engine.moveHistory.isEmpty, "ActiveGame.playOpening: the game has already started")
        for move in moves { try engine.applyMoveAndAdvance(move) }
    }

    /// Swap which networks play which side for this slot's next game.
    /// Used by the arena's recycle path: when a slot finishes one game
    /// and pulls the next pending tournament game off the queue, the
    /// (candidate, champion) → (white, black) pairing typically flips,
    /// and reusing the slot's existing scratch allocations is cheaper
    /// than dropping the `ActiveGame` and allocating a fresh one for
    /// the new pair. Self-play never calls this — both sides hold the
    /// same champion reference for the slot's lifetime.
    ///
    /// Call **before** `resetForNewGame`. Does not touch any per-game
    /// state (`engine`, `schedule`, `maxPliesCap`, `gameStartedAt`, or
    /// the per-side fill counters); those are reset by
    /// `resetForNewGame`.
    func replaceNetworkRefs(white: ChessMPSNetwork, black: ChessMPSNetwork) {
        self.whiteNetwork = white
        self.blackNetwork = black
    }

    // MARK: - Per-ply recording

    /// Record one ply into the side-appropriate staging slot. The
    /// caller (the tick driver) has already encoded the board into
    /// its tick scratch at `encodedBoardSrc` (the FULL network input —
    /// `tensorLength` floats, with frame 0 at its start). This method
    /// copies only the first `boardFloats` floats — the single
    /// mover-relative frame the replay buffer stores per ply (= frame 0
    /// of that encoding; for single-frame encodings the whole thing) —
    /// into the next free slot of the side's `*BoardScratch` and writes
    /// the per-ply metadata fields. The history stack is reconstructed
    /// from neighbouring stored frames at sample time, so storing one
    /// frame per ply is sufficient and ~10× smaller for full10ply200.
    ///
    /// `side` is which color just played this ply — i.e. the side
    /// whose turn it WAS at the time of the move, NOT
    /// `engine.state.currentPlayer` after the move was applied.
    /// (Driver flow: read currentPlayer → encode → sample → apply
    /// → recordPly with the pre-apply currentPlayer.)
    ///
    /// The chosen move's `policyIndex` and the sampling `tau` come
    /// from `MoveSampler.Result`; the caller passes them through to
    /// avoid recomputation.
    func recordPly(
        side: PieceColor,
        encodedBoardSrc: UnsafePointer<Float>,
        policyIndex: Int,
        samplingTau: Float,
        materialCount: UInt8
    ) {
        let bf = boardFloats
        switch side {
        case .white:
            precondition(
                whitePliesRecorded < perSideCap,
                "ActiveGame.recordPly(.white): per-side cap \(perSideCap) exhausted at ply \(whitePliesRecorded)"
            )
            let dst = whiteBoardScratch + whitePliesRecorded * bf
            dst.update(from: encodedBoardSrc, count: bf)
            let stateHash = ReplayBuffer.hashBoard(dst, count: bf)
            whitePolicyIndices[whitePliesRecorded] = Int32(policyIndex)
            // Game-total ply for white's i-th recorded position is
            // 2*i: white moves on even half-moves (0, 2, 4, …).
            whitePlyIndices[whitePliesRecorded] = UInt16(min(2 * whitePliesRecorded, Int(UInt16.max)))
            whiteSamplingTaus[whitePliesRecorded] = samplingTau
            whiteStateHashes[whitePliesRecorded] = stateHash
            whiteMaterialCounts[whitePliesRecorded] = materialCount
            whitePliesRecorded += 1
        case .black:
            precondition(
                blackPliesRecorded < perSideCap,
                "ActiveGame.recordPly(.black): per-side cap \(perSideCap) exhausted at ply \(blackPliesRecorded)"
            )
            let dst = blackBoardScratch + blackPliesRecorded * bf
            dst.update(from: encodedBoardSrc, count: bf)
            let stateHash = ReplayBuffer.hashBoard(dst, count: bf)
            blackPolicyIndices[blackPliesRecorded] = Int32(policyIndex)
            // Game-total ply for black's i-th recorded position is
            // 2*i + 1: black moves on odd half-moves (1, 3, 5, …).
            blackPlyIndices[blackPliesRecorded] = UInt16(min(2 * blackPliesRecorded + 1, Int(UInt16.max)))
            blackSamplingTaus[blackPliesRecorded] = samplingTau
            blackStateHashes[blackPliesRecorded] = stateHash
            blackMaterialCounts[blackPliesRecorded] = materialCount
            blackPliesRecorded += 1
        }
    }

    // MARK: - Flush

    /// Bulk-push every recorded ply from the just-finished game into
    /// `buffer` as ONE merged, reverse-game-ply-ordered append.
    ///
    /// **Why one merged append (was two per-side).** The replay buffer's
    /// history reconstruction reads each game as a single contiguous,
    /// reverse-chronological ring block: from a sampled ply's slot, the
    /// chronological priors sit at the next ring slots forward. Emitting
    /// the whole game in ply-descending order (last ply first, opening ply
    /// last) as one append lands exactly that layout for free — the ring's
    /// FIFO write makes the block contiguous (wrap is handled inside
    /// `append`). The two per-side staging runs are interleaved here by
    /// game-ply parity (white = even ply, black = odd ply).
    ///
    /// **Per-row outcome.** White-mover rows carry `whiteOutcome` (+1 if
    /// white won, −1 if black won, 0 for draws); black-mover rows carry its
    /// negation. The single `append` receives the matching per-row outcome
    /// array — outcomes are no longer broadcast because one game now mixes
    /// both signs.
    ///
    /// For single-frame encodings (basic20/basic30) this changes only the
    /// physical order of stored positions and the append count (two → one);
    /// the stored positions, their metadata, and their outcomes are
    /// identical, and sampling is by-metadata, so behaviour is unchanged.
    ///
    /// Caller is responsible for the draw-keep filter (i.e.
    /// `selfPlayDrawKeepFraction` for drawn games): this method
    /// unconditionally flushes. The caller decides whether to call it.
    ///
    /// `policyCreditsByPly`: the policy credit of every recorded ply, in
    /// game-ply order and from that ply's mover's side, stored beside its
    /// position; nil when the caller computed none.
    ///
    /// Returns the merged `FlushedGameStats`, or `nil` if there's nothing
    /// to flush.
    @discardableResult
    func flush(buffer: ReplayBuffer, result: GameResult, policyCreditsByPly: [Float]? = nil) -> FlushedGameStats? {
        let total = whitePliesRecorded + blackPliesRecorded
        guard total > 0 else { return nil }
        if let policyCreditsByPly {
            precondition(policyCreditsByPly.count == total,
                         "ActiveGame.flush: \(policyCreditsByPly.count) policy credits for \(total) recorded plies")
        }

        let whiteOutcome = Self.whiteOutcome(of: result)
        let blackOutcome: Float = -whiteOutcome

        let gameLengthClamped = UInt16(min(totalPliesPlayed, Int(UInt16.max)))
        let bf = boardFloats

        // Build the merged block in reverse game-ply order: dst row 0 = the
        // last ply played (game-ply total-1), dst row total-1 = the opening
        // ply (game-ply 0). For each game-ply p: even → white side index
        // p/2, odd → black side index (p-1)/2. Sourcing by game-ply (not by
        // a running side cursor) keeps the interleave correct even when one
        // side played one more ply than the other (game ended on white's
        // move) — the per-side index for a given parity is simply p/2.
        var phaseByPly = PhaseHistogram.zero
        var phaseByMaterial = PhaseHistogram.zero
        var dst = 0
        var gamePly = total - 1
        while gamePly >= 0 {
            let isWhite = (gamePly & 1) == 0
            let sideIndex = gamePly / 2
            let dstBoard = mergedBoardScratch + dst * bf
            if isWhite {
                dstBoard.update(from: whiteBoardScratch + sideIndex * bf, count: bf)
                mergedPolicyIndices[dst] = whitePolicyIndices[sideIndex]
                mergedPlyIndices[dst] = whitePlyIndices[sideIndex]
                mergedSamplingTaus[dst] = whiteSamplingTaus[sideIndex]
                mergedStateHashes[dst] = whiteStateHashes[sideIndex]
                mergedMaterialCounts[dst] = whiteMaterialCounts[sideIndex]
                mergedOutcomes[dst] = whiteOutcome
            } else {
                dstBoard.update(from: blackBoardScratch + sideIndex * bf, count: bf)
                mergedPolicyIndices[dst] = blackPolicyIndices[sideIndex]
                mergedPlyIndices[dst] = blackPlyIndices[sideIndex]
                mergedSamplingTaus[dst] = blackSamplingTaus[sideIndex]
                mergedStateHashes[dst] = blackStateHashes[sideIndex]
                mergedMaterialCounts[dst] = blackMaterialCounts[sideIndex]
                mergedOutcomes[dst] = blackOutcome
            }
            if let policyCreditsByPly { mergedPolicyCredits[dst] = policyCreditsByPly[gamePly] }
            // Phase histograms are order-independent over the game's
            // positions, so accumulate straight from the merged row.
            let plyBucket = PhaseHistogram.plyBucket(ply: Int(mergedPlyIndices[dst]))
            let matBucket = PhaseHistogram.materialBucket(materialCount: Int(mergedMaterialCounts[dst]))
            switch plyBucket {
            case 0: phaseByPly.open += 1
            case 1: phaseByPly.early += 1
            case 2: phaseByPly.mid += 1
            case 3: phaseByPly.late += 1
            default: phaseByPly.end += 1
            }
            switch matBucket {
            case 0: phaseByMaterial.open += 1
            case 1: phaseByMaterial.early += 1
            case 2: phaseByMaterial.mid += 1
            case 3: phaseByMaterial.late += 1
            default: phaseByMaterial.end += 1
            }
            dst += 1
            gamePly -= 1
        }

        buffer.append(
            boards: mergedBoardScratch,
            policyIndices: mergedPolicyIndices,
            plyIndices: mergedPlyIndices,
            samplingTaus: mergedSamplingTaus,
            stateHashes: mergedStateHashes,
            materialCounts: mergedMaterialCounts,
            gameLength: gameLengthClamped,
            workerId: workerId,
            intraWorkerGameIndex: intraWorkerGameIndex,
            outcomes: mergedOutcomes,
            policyCredits: policyCreditsByPly == nil ? nil : UnsafePointer(mergedPolicyCredits),
            count: total
        )

        return FlushedGameStats(
            positions: total,
            phaseByPly: phaseByPly,
            phaseByMaterial: phaseByMaterial
        )
    }

    /// The value target of a white-to-move position in a game with this
    /// result (+1 / 0 / −1); a black-to-move position's is its negation. The
    /// one definition of the sign, for the stored outcomes and for whatever
    /// a caller derives from the result before the flush.
    static func whiteOutcome(of result: GameResult) -> Float {
        switch result {
        case .checkmate(let winner):
            return (winner == .white) ? 1.0 : -1.0
        case .stalemate,
             .drawByFiftyMoveRule,
             .drawByInsufficientMaterial,
             .drawByThreefoldRepetition:
            return 0.0
        }
    }

    // MARK: - Scratch growth

    /// Grow every per-side scratch to a new (strictly larger) per-side
    /// capacity. Only called from `resetForNewGame` when the user has
    /// increased `maxPliesPerGame` past the slot's allocated cap, so
    /// it's safe to discard buffer contents — we're between games.
    private func growSideScratches(to newCap: Int) {
        precondition(newCap > perSideCap, "ActiveGame.growSideScratches: must strictly increase")
        let bf = boardFloats

        whiteBoardScratch.deinitialize(count: perSideCap * bf); whiteBoardScratch.deallocate()
        blackBoardScratch.deinitialize(count: perSideCap * bf); blackBoardScratch.deallocate()
        whitePolicyIndices.deinitialize(count: perSideCap); whitePolicyIndices.deallocate()
        blackPolicyIndices.deinitialize(count: perSideCap); blackPolicyIndices.deallocate()
        whitePlyIndices.deinitialize(count: perSideCap);    whitePlyIndices.deallocate()
        blackPlyIndices.deinitialize(count: perSideCap);    blackPlyIndices.deallocate()
        whiteSamplingTaus.deinitialize(count: perSideCap);  whiteSamplingTaus.deallocate()
        blackSamplingTaus.deinitialize(count: perSideCap);  blackSamplingTaus.deallocate()
        whiteStateHashes.deinitialize(count: perSideCap);   whiteStateHashes.deallocate()
        blackStateHashes.deinitialize(count: perSideCap);   blackStateHashes.deallocate()
        whiteMaterialCounts.deinitialize(count: perSideCap); whiteMaterialCounts.deallocate()
        blackMaterialCounts.deinitialize(count: perSideCap); blackMaterialCounts.deallocate()

        let oldMergedCap = perSideCap * 2
        mergedBoardScratch.deinitialize(count: oldMergedCap * bf); mergedBoardScratch.deallocate()
        mergedPolicyIndices.deinitialize(count: oldMergedCap);  mergedPolicyIndices.deallocate()
        mergedPlyIndices.deinitialize(count: oldMergedCap);     mergedPlyIndices.deallocate()
        mergedSamplingTaus.deinitialize(count: oldMergedCap);   mergedSamplingTaus.deallocate()
        mergedStateHashes.deinitialize(count: oldMergedCap);    mergedStateHashes.deallocate()
        mergedMaterialCounts.deinitialize(count: oldMergedCap); mergedMaterialCounts.deallocate()
        mergedOutcomes.deinitialize(count: oldMergedCap);       mergedOutcomes.deallocate()
        mergedPolicyCredits.deinitialize(count: oldMergedCap);  mergedPolicyCredits.deallocate()

        whiteBoardScratch = Self.allocBoardScratch(newCap, boardFloats: bf)
        blackBoardScratch = Self.allocBoardScratch(newCap, boardFloats: bf)
        whitePolicyIndices = Self.allocInt32(newCap)
        blackPolicyIndices = Self.allocInt32(newCap)
        whitePlyIndices = Self.allocUInt16(newCap)
        blackPlyIndices = Self.allocUInt16(newCap)
        whiteSamplingTaus = Self.allocFloat(newCap)
        blackSamplingTaus = Self.allocFloat(newCap)
        whiteStateHashes = Self.allocUInt64(newCap)
        blackStateHashes = Self.allocUInt64(newCap)
        whiteMaterialCounts = Self.allocUInt8(newCap)
        blackMaterialCounts = Self.allocUInt8(newCap)

        let newMergedCap = newCap * 2
        mergedBoardScratch = Self.allocBoardScratch(newMergedCap, boardFloats: bf)
        mergedPolicyIndices = Self.allocInt32(newMergedCap)
        mergedPlyIndices = Self.allocUInt16(newMergedCap)
        mergedSamplingTaus = Self.allocFloat(newMergedCap)
        mergedStateHashes = Self.allocUInt64(newMergedCap)
        mergedMaterialCounts = Self.allocUInt8(newMergedCap)
        mergedOutcomes = Self.allocFloat(newMergedCap)
        mergedPolicyCredits = Self.allocFloat(newMergedCap)

        perSideCap = newCap
    }

    // MARK: - Allocation helpers

    private static func allocBoardScratch(_ sideCap: Int, boardFloats: Int) -> UnsafeMutablePointer<Float> {
        let count = sideCap * boardFloats
        let p = UnsafeMutablePointer<Float>.allocate(capacity: count)
        p.initialize(repeating: 0, count: count)
        return p
    }
    private static func allocInt32(_ count: Int) -> UnsafeMutablePointer<Int32> {
        let p = UnsafeMutablePointer<Int32>.allocate(capacity: count)
        p.initialize(repeating: 0, count: count)
        return p
    }
    private static func allocUInt16(_ count: Int) -> UnsafeMutablePointer<UInt16> {
        let p = UnsafeMutablePointer<UInt16>.allocate(capacity: count)
        p.initialize(repeating: 0, count: count)
        return p
    }
    private static func allocFloat(_ count: Int) -> UnsafeMutablePointer<Float> {
        let p = UnsafeMutablePointer<Float>.allocate(capacity: count)
        p.initialize(repeating: 0, count: count)
        return p
    }
    private static func allocUInt64(_ count: Int) -> UnsafeMutablePointer<UInt64> {
        let p = UnsafeMutablePointer<UInt64>.allocate(capacity: count)
        p.initialize(repeating: 0, count: count)
        return p
    }
    private static func allocUInt8(_ count: Int) -> UnsafeMutablePointer<UInt8> {
        let p = UnsafeMutablePointer<UInt8>.allocate(capacity: count)
        p.initialize(repeating: 0, count: count)
        return p
    }
}
