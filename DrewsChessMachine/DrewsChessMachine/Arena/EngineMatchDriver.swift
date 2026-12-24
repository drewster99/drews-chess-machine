import Foundation

// MARK: - Engine Match Driver

/// Plays one saved network against fixed external UCI engines for a set
/// number of games each — the game loop of `--play-engines`.
///
/// A sibling of `TrainVsUciDriver`, not a mode of it: that driver feeds a
/// live trainer's replay buffer and runs until cancelled, while this one
/// plays a fixed list of games and only records their results. It uses the
/// same pieces: one `UCIArbiter` process per slot (UCI is serial per
/// process), an `ActiveGame` per slot, one batched `evaluateBatched` per
/// tick over every slot where the network is to move, and engine moves on
/// async tasks off the tick, reported back through a `SyncBox`.
///
/// **Games.** Against each opponent, game `n` starts from opening `n / 2`
/// with the network White when `n` is even, so every opening is played once
/// with each colour (`PairedMatchResult`). Each game samples from its own
/// stream (`DCMStream.engineMatchGame`), so a game replayed after an engine
/// failure makes the same network moves.
///
/// **Engine failures.** An engine that fails to answer, returns an illegal
/// move, or claims no move in a live position is relaunched and the game is
/// replayed from the start, so pairs stay complete. More than
/// `maximumEngineFailures` in one match fails it: a misbehaving opponent
/// makes the measurement untrustworthy.
final class EngineMatchDriver: @unchecked Sendable {

    /// One external opponent: a label and one arbiter per concurrent game.
    struct Opponent: Sendable {
        let label: String
        let instances: [UCIArbiter]
    }

    /// A finished game against opponent `opponentIndex`. In `record`,
    /// player A is the network (`aIsWhite` is the network's colour).
    struct GameRecord: Sendable {
        let opponentIndex: Int
        let record: TournamentGameRecord
    }

    enum DriverError: Error, LocalizedError, Equatable {
        case engineFailedToStart(label: String, message: String)
        case tooManyEngineFailures([String])
        case nonFinitePolicy(gamePly: Int)
        case networkFailed(String)

        var errorDescription: String? {
            switch self {
            case let .engineFailedToStart(label, message):
                return "engine \(label) failed to start: \(message)"
            case let .tooManyEngineFailures(failures):
                return "more than \(EngineMatchDriver.maximumEngineFailures) engine failures: "
                    + failures.joined(separator: "; ")
            case let .nonFinitePolicy(gamePly):
                return "the network's policy was not finite at game ply \(gamePly)"
            case let .networkFailed(message):
                return "the network's evaluation failed: \(message)"
            }
        }
    }

    /// Plies after the opening before a game is scored a draw, as the arena
    /// (`TickTournamentDriver`): high enough that real games end first.
    static let capPlies = 1024
    static let maximumEngineFailures = 3

    private let network: ChessMPSNetwork
    private let schedule: SamplingSchedule
    private let openings: [[ChessMove]]
    private let gamesPerOpponent: Int
    private let opponents: [Opponent]
    private let randomStreams: DCMRandomStreams

    private let eventBox = SyncBox<[SlotEvent]>([])

    // Driver-task state.
    private var slots: [EngineSlot] = []
    private var nextGameIndex: [Int]
    private var replayQueue: [[Int]]
    private var failures: [String] = []

    /// - Precondition: `gamesPerOpponent` is even, at least 2, and at most
    ///   twice the number of openings; every opponent has an instance.
    init(
        network: ChessMPSNetwork,
        schedule: SamplingSchedule,
        openings: [[ChessMove]],
        gamesPerOpponent: Int,
        opponents: [Opponent],
        randomStreams: DCMRandomStreams
    ) {
        precondition(gamesPerOpponent >= 2 && gamesPerOpponent.isMultiple(of: 2),
                     "EngineMatchDriver: an even number of games, 2 or more")
        precondition(gamesPerOpponent <= 2 * openings.count, "EngineMatchDriver: two games per opening at most")
        precondition(!opponents.isEmpty && opponents.allSatisfy { !$0.instances.isEmpty },
                     "EngineMatchDriver: every opponent needs an engine instance")
        self.network = network
        self.schedule = schedule
        self.openings = openings
        self.gamesPerOpponent = gamesPerOpponent
        self.opponents = opponents
        self.randomStreams = randomStreams
        self.nextGameIndex = Array(repeating: 0, count: opponents.count)
        self.replayQueue = Array(repeating: [], count: opponents.count)
    }

    /// What a finished match reports besides its games.
    struct Outcome: Sendable {
        /// Each opponent's handshake identity, from its first instance.
        let identities: [UCIArbiter.EngineIdentity]
        /// Engine failures whose games were replayed, at most
        /// `maximumEngineFailures`.
        let engineFailures: [String]
    }

    /// Launch every engine, play every game, shut every engine down.
    func run(onGameRecorded: @escaping @Sendable (GameRecord) -> Void) async throws -> Outcome {
        let identities = try await launchAll()
        let boardFloats = BoardEncoder.tensorLength(for: network.inputEncoding)
        let scratches = EngineMatchScratches(capK: slots.count, boardFloats: boardFloats)
        defer { scratches.deallocate() }
        do {
            for slot in slots { startNextGame(slot, relaunchingEngine: false) }
            while slots.contains(where: { $0.phase != .finished }) {
                try Task.checkCancellation()
                let didWork = try await runOneTick(scratches: scratches, onGameRecorded: onGameRecorded)
                if !didWork { try await Task.sleep(for: .milliseconds(1)) }
            }
        } catch {
            await shutdownAll()
            throw error
        }
        await shutdownAll()
        return Outcome(identities: identities, engineFailures: failures)
    }

    // MARK: - Launch / shutdown

    private func launchAll() async throws -> [UCIArbiter.EngineIdentity] {
        var flat: [(opponent: Int, arbiter: UCIArbiter)] = []
        for (o, opponent) in opponents.enumerated() {
            for arbiter in opponent.instances { flat.append((o, arbiter)) }
        }
        let outcomes = await withTaskGroup(of: (Int, Result<UCIArbiter.EngineIdentity, any Error>).self) { group in
            for (i, entry) in flat.enumerated() {
                group.addTask {
                    do {
                        try await entry.arbiter.launch()
                        return (i, .success(try await entry.arbiter.handshake()))
                    } catch {
                        return (i, .failure(error))
                    }
                }
            }
            var all = [Result<UCIArbiter.EngineIdentity, any Error>?](repeating: nil, count: flat.count)
            for await (i, outcome) in group { all[i] = outcome }
            return all
        }
        var identities = [UCIArbiter.EngineIdentity?](repeating: nil, count: opponents.count)
        var firstFailure: DriverError?
        for (i, outcome) in outcomes.enumerated() {
            let opponent = flat[i].opponent
            switch outcome {
            case .success(let identity)?:
                if identities[opponent] == nil { identities[opponent] = identity }
            case .failure(let error)?:
                if firstFailure == nil {
                    firstFailure = .engineFailedToStart(label: opponents[opponent].label, message: error.localizedDescription)
                }
            case nil:
                firstFailure = firstFailure ?? .engineFailedToStart(label: opponents[opponent].label, message: "no launch result")
            }
        }
        if let firstFailure {
            for entry in flat { await entry.arbiter.shutdown() }
            throw firstFailure
        }
        slots = flat.enumerated().map { i, entry in
            EngineSlot(index: i, opponentIndex: entry.opponent, arbiter: entry.arbiter, network: network,
                       capPlies: Self.capPlies, schedule: schedule)
        }
        return identities.enumerated().map { o, identity in
            guard let identity else { preconditionFailure("opponent \(o) launched without an identity") }
            return identity
        }
    }

    /// Waits for each slot's in-flight engine task first, so a relaunch in
    /// progress cannot start an engine after its slot was shut down.
    private func shutdownAll() async {
        for slot in slots {
            await slot.engineTask?.value
            await slot.arbiter.shutdown()
        }
    }

    // MARK: - Tick

    private func runOneTick(scratches: EngineMatchScratches,
                            onGameRecorded: @Sendable (GameRecord) -> Void) async throws -> Bool {
        let events = eventBox.mutate { pending -> [SlotEvent] in
            let drained = pending
            pending.removeAll(keepingCapacity: true)
            return drained
        }
        for event in events { try applyEvent(event, scratches: scratches) }

        var networkSlots: [Int] = []
        for (i, slot) in slots.enumerated() where slot.phase == .idle && isNetworkToMove(slot) {
            networkSlots.append(i)
        }
        if !networkSlots.isEmpty {
            try await playNetworkMoves(networkSlots, scratches: scratches)
        }

        for slot in slots where slot.phase == .idle {
            let game = slot.game
            let capped = game.totalPliesPlayed >= game.maxPliesCap
            // A capped game is scored a draw, as the arena scores it.
            guard let result = game.engine.result ?? (capped ? .stalemate : nil) else { continue }
            onGameRecorded(GameRecord(opponentIndex: slot.opponentIndex, record: TournamentGameRecord(
                gameIndex: slot.gameIndex, aIsWhite: slot.networkColor == .white, result: result,
                moveHistory: game.engine.moveHistory, candidateValueSamples: [])))
            startNextGame(slot, relaunchingEngine: false)
        }

        for slot in slots where slot.phase == .idle && isEngineToMove(slot) {
            dispatchEngineMove(slot)
        }
        return !events.isEmpty || !networkSlots.isEmpty
    }

    private func isLive(_ slot: EngineSlot) -> Bool {
        slot.game.engine.result == nil && slot.game.totalPliesPlayed < slot.game.maxPliesCap
    }

    private func isNetworkToMove(_ slot: EngineSlot) -> Bool {
        isLive(slot) && slot.game.engine.state.currentPlayer == slot.networkColor
    }

    private func isEngineToMove(_ slot: EngineSlot) -> Bool {
        isLive(slot) && slot.game.engine.state.currentPlayer != slot.networkColor
    }

    private func playNetworkMoves(_ indices: [Int], scratches: EngineMatchScratches) async throws {
        let boardFloats = scratches.boardFloats
        let policySize = ChessNetwork.policySize
        for (compact, i) in indices.enumerated() {
            let game = slots[i].game
            BoardEncoder.encode(
                game.engine.state, history: game.engine.recentStates,
                into: UnsafeMutableBufferPointer(start: scratches.boards + compact * boardFloats, count: boardFloats),
                encoding: network.inputEncoding)
        }
        let policyTarget = EngineMatchPointer(pointer: scratches.policies)
        do {
            try await network.evaluateBatched(
                batchBoardsPointer: UnsafePointer(scratches.boards),
                floatCount: indices.count * boardFloats, count: indices.count
            ) { policy, _, _ in
                guard let base = policy.baseAddress else { return }
                policyTarget.pointer.update(from: base, count: indices.count * policySize)
            }
        } catch {
            throw DriverError.networkFailed(error.localizedDescription)
        }
        for (compact, i) in indices.enumerated() {
            let game = slots[i].game
            let side = game.engine.state.currentPlayer
            let ply = game.totalPliesPlayed
            let sampled = game.sampleMove(
                logits: UnsafeBufferPointer(start: scratches.policies + compact * policySize, count: policySize),
                legalMoves: game.engine.currentLegalMoves, currentPlayer: side, ply: ply,
                probsScratch: UnsafeMutableBufferPointer(
                    start: scratches.probs + compact * MoveSampler.scratchCapacity, count: MoveSampler.scratchCapacity),
                etaScratch: UnsafeMutableBufferPointer(
                    start: scratches.eta + compact * MoveSampler.scratchCapacity, count: MoveSampler.scratchCapacity))
            guard sampled.chosenProbability.isFinite else {
                throw DriverError.nonFinitePolicy(gamePly: game.engine.moveHistory.count)
            }
            // Recorded (never flushed) so `totalPliesPlayed` — the schedule's
            // ply and the cap — counts both sides' plies, as in the arena.
            game.recordPly(side: side, encodedBoardSrc: UnsafePointer(scratches.boards + compact * boardFloats),
                           policyIndex: sampled.policyIndex, samplingTau: game.schedule(for: side).tau(forPly: ply),
                           materialCount: Self.materialCount(game))
            try game.engine.applyMoveAndAdvance(sampled.move)
        }
    }

    private func recordAndApplyEngineMove(_ slot: EngineSlot, move: ChessMove, scratches: EngineMatchScratches) throws {
        let game = slot.game
        let side = game.engine.state.currentPlayer
        let ply = game.totalPliesPlayed
        BoardEncoder.encode(
            game.engine.state, history: game.engine.recentStates,
            into: UnsafeMutableBufferPointer(start: scratches.engineBoard, count: scratches.boardFloats),
            encoding: network.inputEncoding)
        game.recordPly(side: side, encodedBoardSrc: UnsafePointer(scratches.engineBoard),
                       policyIndex: PolicyEncoding.policyIndex(move, currentPlayer: side),
                       samplingTau: game.schedule(for: side).tau(forPly: ply), materialCount: Self.materialCount(game))
        try game.engine.applyMoveAndAdvance(move)
    }

    private static func materialCount(_ game: ActiveGame) -> UInt8 {
        var count = 0
        for square in game.engine.state.board {
            if let piece = square, piece.type != .pawn { count += 1 }
        }
        return UInt8(min(count, Int(UInt8.max)))
    }

    // MARK: - Engine tasks

    private func dispatchEngineMove(_ slot: EngineSlot) {
        slot.phase = .awaitingEngine
        let index = slot.index, arbiter = slot.arbiter, box = eventBox
        let moves = slot.game.engine.moveHistory.map(\.uci)
        slot.engineTask = Task {
            do {
                let best = try await arbiter.bestMove(startFEN: nil, moves: moves)
                box.modify { $0.append(SlotEvent(slotIndex: index, kind: .engineMove(best))) }
            } catch {
                box.modify { $0.append(SlotEvent(slotIndex: index, kind: .engineFailed(error.localizedDescription))) }
            }
        }
    }

    private func applyEvent(_ event: SlotEvent, scratches: EngineMatchScratches) throws {
        let slot = slots[event.slotIndex]
        switch event.kind {
        case .prepared:
            slot.phase = .idle
        case .engineMove(.move(let token)):
            slot.phase = .idle
            guard let move = ChessMove.parseUCI(token, legal: slot.game.engine.currentLegalMoves) else {
                try recordFailure(slot, "played '\(token)', not a legal move")
                return
            }
            try recordAndApplyEngineMove(slot, move: move, scratches: scratches)
        case .engineMove(.null):
            slot.phase = .idle
            // Only an engine-to-move slot is asked, and such a position is live.
            try recordFailure(slot, "claimed no move in a live position")
        case .engineFailed(let message):
            try recordFailure(slot, message)
        }
    }

    /// Count the failure, put the slot's game back to be replayed from the
    /// start, and relaunch the slot's engine.
    private func recordFailure(_ slot: EngineSlot, _ description: String) throws {
        failures.append("game \(slot.gameIndex) vs \(opponents[slot.opponentIndex].label): \(description)")
        SessionLogger.shared.log("[ENGINES] engine failure: \(failures[failures.count - 1]); replaying the game")
        guard failures.count <= Self.maximumEngineFailures else { throw DriverError.tooManyEngineFailures(failures) }
        replayQueue[slot.opponentIndex].append(slot.gameIndex)
        startNextGame(slot, relaunchingEngine: true)
    }

    // MARK: - Game assignment

    /// Give the slot its opponent's next unplayed game (a replay first), or
    /// mark it finished. The game starts once the engine reports ready.
    private func startNextGame(_ slot: EngineSlot, relaunchingEngine: Bool) {
        let o = slot.opponentIndex
        let gameIndex: Int
        if let replay = replayQueue[o].popLast() {
            gameIndex = replay
        } else if nextGameIndex[o] < gamesPerOpponent {
            gameIndex = nextGameIndex[o]
            nextGameIndex[o] += 1
        } else {
            slot.phase = .finished
            return
        }
        slot.gameIndex = gameIndex
        slot.networkColor = gameIndex.isMultiple(of: 2) ? .white : .black
        let random = randomStreams.generator(.engineMatchGame(opponentIndex: o, gameIndex: gameIndex))
        slot.game.resetForNewGame(maxPliesCap: Self.capPlies, schedule: schedule, random: random)
        do {
            try slot.game.playOpening(openings[gameIndex / 2])
        } catch {
            preconditionFailure("opening \(gameIndex / 2) is not legal: \(error)")
        }
        slot.phase = .preparing
        let index = slot.index, arbiter = slot.arbiter, box = eventBox
        slot.engineTask = Task {
            do {
                if relaunchingEngine {
                    await arbiter.shutdown()
                    try await arbiter.launch()
                    _ = try await arbiter.handshake()
                }
                try await arbiter.startNewGame()
                box.modify { $0.append(SlotEvent(slotIndex: index, kind: .prepared)) }
            } catch {
                box.modify { $0.append(SlotEvent(slotIndex: index, kind: .engineFailed(error.localizedDescription))) }
            }
        }
    }
}

// MARK: - Slot

private final class EngineSlot {
    let index: Int
    let opponentIndex: Int
    let arbiter: UCIArbiter
    let game: ActiveGame
    var phase: EngineSlotPhase = .preparing
    var gameIndex = 0
    var networkColor: PieceColor = .white
    /// The slot's one engine task in flight (a move, a new game or a
    /// relaunch), awaited before the engine is shut down.
    var engineTask: Task<Void, Never>?

    init(index: Int, opponentIndex: Int, arbiter: UCIArbiter, network: ChessMPSNetwork, capPlies: Int,
         schedule: SamplingSchedule) {
        self.index = index
        self.opponentIndex = opponentIndex
        self.arbiter = arbiter
        // Both sides hold the network: ActiveGame sizes its scratch from it.
        // Every game is started by `startNextGame` with its own stream, so
        // the generator given here is never drawn from.
        self.game = ActiveGame(workerId: UInt16(truncatingIfNeeded: index), whiteNetwork: network, blackNetwork: network,
                               capPlies: capPlies, schedule: schedule, random: DCMRandom.seededFromSystem())
    }
}

private enum EngineSlotPhase {
    /// Nothing in flight; the tick acts on the position.
    case idle
    /// A `bestMove` task is in flight.
    case awaitingEngine
    /// A new-game (or relaunch) task is in flight.
    case preparing
    /// The slot's opponent has no games left.
    case finished
}

private struct SlotEvent: Sendable {
    let slotIndex: Int
    let kind: Kind
    enum Kind: Sendable {
        case engineMove(UCIBestMove)
        case engineFailed(String)
        case prepared
    }
}

// MARK: - Scratches

private final class EngineMatchScratches: @unchecked Sendable {
    let capK: Int
    let boardFloats: Int
    let boards: UnsafeMutablePointer<Float>
    let policies: UnsafeMutablePointer<Float>
    let probs: UnsafeMutablePointer<Float>
    let eta: UnsafeMutablePointer<Float>
    let engineBoard: UnsafeMutablePointer<Float>

    init(capK: Int, boardFloats: Int) {
        self.capK = capK
        self.boardFloats = boardFloats
        boards = Self.alloc(capK * boardFloats)
        policies = Self.alloc(capK * ChessNetwork.policySize)
        probs = Self.alloc(capK * MoveSampler.scratchCapacity)
        eta = Self.alloc(capK * MoveSampler.scratchCapacity)
        engineBoard = Self.alloc(boardFloats)
    }

    private static func alloc(_ count: Int) -> UnsafeMutablePointer<Float> {
        let pointer = UnsafeMutablePointer<Float>.allocate(capacity: count)
        pointer.initialize(repeating: 0, count: count)
        return pointer
    }

    func deallocate() {
        for (pointer, count) in [(boards, capK * boardFloats), (policies, capK * ChessNetwork.policySize),
                                 (probs, capK * MoveSampler.scratchCapacity), (eta, capK * MoveSampler.scratchCapacity),
                                 (engineBoard, boardFloats)] {
            pointer.deinitialize(count: count)
            pointer.deallocate()
        }
    }
}

/// Lets the batched evaluation's `@Sendable` consumer (run before the await
/// returns) write into a driver-owned buffer, as the other tick drivers do.
private struct EngineMatchPointer: @unchecked Sendable {
    let pointer: UnsafeMutablePointer<Float>
}
