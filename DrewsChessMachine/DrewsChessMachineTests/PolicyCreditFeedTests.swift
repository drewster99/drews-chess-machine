//
//  PolicyCreditFeedTests.swift
//  DrewsChessMachineTests
//
//  Feeding games with policy credits: `CorpusReplayFeeder` stages them,
//  `PolicyCreditValueNetwork` evaluates their positions together, and the
//  buffer ends up as if each game had been fed by itself.
//

import XCTest
@testable import DrewsChessMachine

final class PolicyCreditFeedTests: XCTestCase {

    private static let lambda = 0.8

    private func makeNetwork() throws -> ChessMPSNetwork {
        try ChessMPSNetwork(.randomWeights(initSeed: 21), arch: ResumeEquivalenceTests.architecture)
    }

    private func makeBuffer(_ network: ChessMPSNetwork) -> ReplayBuffer {
        ReplayBuffer(capacity: 256, inputEncoding: network.inputEncoding, sampler: DCMRandom(seed: 1))
    }

    private func moves(_ tokens: String) throws -> [ChessMove] {
        let engine = ChessGameEngine(adjudication: .serverAuthoritative)
        return try tokens.split(separator: " ").map { token in
            let move = try XCTUnwrap(
                ChessMove.parseUCI(String(token), legal: MoveGenerator.legalMoves(for: engine.state)), "\(token)")
            try engine.applyMoveAndAdvance(move)
            return move
        }
    }

    /// White and Black moving last, each result, a one-ply game, and in the
    /// middle a game rejected after its first moves were already encoded.
    private func fixtureGames() throws -> [GameRecord] {
        var illegal = try moves("e2e4 e7e5")
        illegal.append(ChessMove(fromRow: 4, fromCol: 4, toRow: 2, toCol: 4, promotion: nil))
        return [
            GameRecord(moves: try moves("e2e4 e7e5 g1f3 b8c6 f1b5"), outcome: .whiteWin),
            GameRecord(moves: try moves("f2f3 e7e5 g2g4 d8h4"), outcome: .blackWin),
            GameRecord(moves: illegal, outcome: .whiteWin),
            GameRecord(moves: try moves("d2d4"), outcome: .blackWin),
            GameRecord(moves: try moves("d2d4 d7d5 c2c4 e7e6 b1c3 g8f6"), outcome: .draw),
            GameRecord(moves: try moves("c2c4 g8f6 g1f3"), outcome: .blackWin),
        ]
    }

    private struct Slots: Sendable, Equatable {
        var boards: [Float], moves: [Int32], outcomes: [Float], plies: [UInt16], gameLengths: [UInt16]
        var taus: [Float], hashes: [UInt64], games: [UInt32], materials: [UInt8]
    }

    private func slots(_ buffer: ReplayBuffer) -> Slots {
        let stride = buffer.floatsPerBoard
        return buffer.withSlotData { view in
            func array<T>(_ pointer: UnsafePointer<T>, _ count: Int) -> [T] { Array(UnsafeBufferPointer(start: pointer, count: count)) }
            let n = view.count
            return Slots(boards: array(view.boards, n * stride), moves: array(view.moves, n), outcomes: array(view.outcomes, n),
                         plies: array(view.plyIndex, n), gameLengths: array(view.gameLength, n), taus: array(view.samplingTau, n),
                         hashes: array(view.stateHash, n), games: array(view.workerGameId, n), materials: array(view.materialCount, n))
        }
    }

    /// The network's values through `evaluateBatched`, the path self-play
    /// uses, in small batches: independent of `PolicyCreditValueNetwork`'s
    /// batching, padding and value-only executable.
    private func independentValues(_ network: ChessMPSNetwork, positions: Int, planes: [Float]) async throws -> [Float] {
        let stride = planes.count / positions
        let batch = 64
        let box = SyncBox<[Float]>([])
        for first in Swift.stride(from: 0, to: positions, by: batch) {
            let used = min(batch, positions - first)
            var boards = Array(planes[(first * stride)..<((first + used) * stride)])
            boards.append(contentsOf: [Float](repeating: 0, count: (batch - used) * stride))
            try await network.network.evaluateBatched(batchBoards: boards, count: batch) { _, values, _ in
                box.value += values.prefix(used)
            }
        }
        return box.value
    }

    /// Protects: the batches a run trains on do not depend on its credit
    /// mode: staging and flushing leaves the buffer with exactly the slots,
    /// in exactly the order, that feeding each game by itself does.
    /// Fails if: a flush reorders games, drops one, keeps a rejected one, or
    /// a game's slots change on the way through.
    func testFlushedGamesFillTheBufferAsIfFedOneByOne() async throws {
        let network = try makeNetwork()
        let direct = makeBuffer(network)
        let directFeeder = CorpusReplayFeeder(network: network, buffer: direct)
        for game in try fixtureGames() { _ = directFeeder.feed(game) }

        let staged = makeBuffer(network)
        let stagingFeeder = CorpusReplayFeeder(
            network: network, buffer: staged,
            creditValues: PolicyCreditValueNetwork(network: network, lambda: Self.lambda))
        for (index, game) in try fixtureGames().enumerated() {
            _ = stagingFeeder.feed(game)
            if index == 3 {
                XCTAssertEqual(staged.count, 0, "nothing is sampled from before the flush")
                XCTAssertEqual(stagingFeeder.pendingPositions, 10, "the rejected game's positions are not pending")
                try await stagingFeeder.flushPending()
                XCTAssertEqual(stagingFeeder.pendingPositions, 0)
            }
        }
        try await stagingFeeder.flushPending()
        try await stagingFeeder.flushPending()
        XCTAssertEqual(slots(staged), slots(direct))
        XCTAssertEqual(staged.count, 19)
    }

    /// Protects: a feed that stops at a fill level stops after the same game
    /// with and without credits, while games are pending and once the ring is
    /// full.
    /// Fails if: pending positions are left out, or counted past what the
    /// ring can hold.
    func testTheFillLevelAFeedStopsAtIsTheSameWithAndWithoutCredits() async throws {
        let network = try makeNetwork()
        func smallBuffer() -> ReplayBuffer {
            ReplayBuffer(capacity: 12, inputEncoding: network.inputEncoding, sampler: DCMRandom(seed: 1))
        }
        let direct = CorpusReplayFeeder(network: network, buffer: smallBuffer())
        let staging = CorpusReplayFeeder(network: network, buffer: smallBuffer(),
                                         creditValues: PolicyCreditValueNetwork(network: network, lambda: Self.lambda))
        var levels: [Int] = []
        for (index, game) in try fixtureGames().enumerated() {
            _ = direct.feed(game)
            _ = staging.feed(game)
            if index == 1 { try await staging.flushPending() }
            levels.append(direct.bufferCountOnceFlushed)
            XCTAssertEqual(staging.bufferCountOnceFlushed, direct.bufferCountOnceFlushed, "after game \(index)")
        }
        XCTAssertEqual(levels, [5, 9, 9, 10, 12, 12])
    }

    /// Protects: the credit stored beside each position is the λ-return of
    /// the network's values of its own game, ended by its own result, from
    /// its mover's side, with a rejected game in between and games of both
    /// parities and every result.
    /// Fails if: games' planes and values fall out of step, the last mover's
    /// result has the wrong sign, or credits are stored in another order than
    /// their positions.
    func testEveryPositionIsStoredWithItsOwnGamesCredit() async throws {
        let network = try makeNetwork()
        let buffer = makeBuffer(network)
        let credits = PolicyCreditValueNetwork(network: network, lambda: Self.lambda)
        let feeder = CorpusReplayFeeder(network: network, buffer: buffer, creditValues: credits)
        for game in try fixtureGames() { _ = feeder.feed(game) }
        try await feeder.flushPending()

        let stored = slots(buffer)
        let values = try await independentValues(network, positions: stored.moves.count, planes: stored.boards)
        XCTAssertGreaterThan(Set(values).count, 5, "premise: the fixture network tells positions apart")
        // (game, ply) → the credit computed here from the stored slots alone.
        var expected: [UInt64: Float] = [:]
        for game in Set(stored.games) {
            let ordered = stored.games.indices.filter { stored.games[$0] == game }.sorted { stored.plies[$0] < stored.plies[$1] }
            let last = try XCTUnwrap(ordered.last)
            let returns = PolicyMoveCreditSettings.lambdaReturns(
                values: ordered.map { values[$0] }, lambda: Self.lambda, lastMoverOutcome: stored.outcomes[last])
            for (slot, credit) in zip(ordered, returns) { expected[key(game, stored.plies[slot])] = credit }
        }
        XCTAssertEqual(expected.count, 19)

        let n = buffer.count
        var boards = [Float](repeating: 0, count: n * BoardEncoder.tensorLength(for: network.inputEncoding))
        var moves = [Int32](repeating: 0, count: n)
        var outcomes = [Float](repeating: 0, count: n)
        var plies = [UInt16](repeating: 0, count: n)
        var games = [UInt32](repeating: 0, count: n)
        var drawn = [Float](repeating: .nan, count: n)
        var seen = Set<UInt64>()
        for _ in 0..<40 {
            XCTAssertTrue(buffer.sample(count: n, intoBoards: &boards, moves: &moves, zs: &outcomes, plies: &plies,
                                        workerGameIds: &games, policyCredits: &drawn))
            for i in 0..<n {
                let position = key(games[i], plies[i])
                seen.insert(position)
                XCTAssertEqual(drawn[i], try XCTUnwrap(expected[position]), accuracy: 1e-5,
                               "game \(games[i]) ply \(plies[i])")
            }
        }
        XCTAssertEqual(seen.count, 19, "every stored position was drawn")

        let reading = credits.takeStepLineReading()
        XCTAssertEqual(reading.positions, 19)
        let mean = expected.values.reduce(0) { $0 + Double($1) } / 19
        let meanSquare = expected.values.reduce(0) { $0 + Double($1) * Double($1) } / 19
        XCTAssertEqual(try XCTUnwrap(reading.mean), mean, accuracy: 1e-5)
        XCTAssertEqual(try XCTUnwrap(reading.rms), meanSquare.squareRoot(), accuracy: 1e-5)
        XCTAssertEqual(credits.takeStepLineReading().positions, 0, "a reading starts a new window")
    }

    private func key(_ game: UInt32, _ ply: UInt16) -> UInt64 { UInt64(game) << 16 | UInt64(ply) }

    /// Protects: every position gets its own value whatever the count: one
    /// position, a full batch, one more than a batch, and more than the
    /// largest batch.
    /// Fails if: padding leaks into the results, a batch boundary skips or
    /// repeats positions, or the value-only forward differs from the one
    /// self-play evaluates with.
    func testValuesAreEachPositionsOwnAtEveryBatchBoundary() async throws {
        let network = try makeNetwork()
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: ResumeEquivalenceTests.architecture)
        let boards = slots(buffer).boards
        let stride = buffer.floatsPerBoard
        let available = boards.count / stride
        let distinct = try await independentValues(network, positions: available, planes: boards)
        let credits = PolicyCreditValueNetwork(network: network, lambda: Self.lambda)
        for positions in [1, 512, 513, 4097] {
            var planes: [Float] = []
            planes.reserveCapacity(positions * stride)
            // A step coprime to the fixture's size, so neighbours differ from
            // the stored order.
            let order = (0..<positions).map { ($0 * 5 + 3) % available }
            for position in order { planes.append(contentsOf: boards[(position * stride)..<((position + 1) * stride)]) }
            let values = try await credits.values(ofPositions: positions, planes: planes)
            XCTAssertEqual(values.count, positions)
            for (value, position) in zip(values, order) where abs(value - distinct[position]) > 1e-5 {
                XCTFail("\(positions) positions: \(value) where position \(position)'s value is \(distinct[position])")
                break
            }
        }
    }

    /// Protects: a network that produces no usable value stops the feed with
    /// a named error, and none of its games reach the buffer.
    /// Fails if: non-finite values become credits, or part of a flush is
    /// appended before the failure is found.
    func testNonFiniteValuesStopTheFlushBeforeAnythingIsStored() async throws {
        let network = try makeNetwork()
        let weights = try await network.network.exportWeights()
        try await network.network.loadWeights(weights.map { $0.map { _ in Float.nan } })
        let buffer = makeBuffer(network)
        let feeder = CorpusReplayFeeder(
            network: network, buffer: buffer,
            creditValues: PolicyCreditValueNetwork(network: network, lambda: Self.lambda))
        for game in try fixtureGames() { _ = feeder.feed(game) }
        do {
            try await feeder.flushPending()
            XCTFail("NaN values became credits")
        } catch PolicyCreditValueError.nonFinite(let position, let value) {
            XCTAssertEqual(position, 0)
            XCTAssertTrue(value.isNaN)
        }
        XCTAssertEqual(buffer.count, 0)
    }

    /// Protects: credits come from the trainer's current weights: the copy
    /// follows it at the trainer steps it promises, and not in between.
    /// Fails if: a refresh copies nothing, copies the wrong tensors, or runs
    /// off its schedule (a resumed run would then store other credits than an
    /// uninterrupted one from the same step).
    func testTheCopyFollowsTheTrainerAtItsSchedule() async throws {
        let architecture = ResumeEquivalenceTests.architecture
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: architecture)
        let trainer = try ChessTrainer(dropoutStream: DCMRandom(seed: 1), learningRate: 0.05, lrWarmupSteps: 0,
                                       arch: architecture, initialization: .seeded(initSeed: 5))
        let copy = try makeNetwork()
        let credits = PolicyCreditValueNetwork(network: copy, lambda: Self.lambda)
        let interval = PolicyCreditValueNetwork.refreshIntervalTrainerSteps

        func differsFromTrainer() async throws -> Bool {
            let own = try await copy.network.exportWeights()
            let trainers = try await trainer.network.exportWeights()
            XCTAssertLessThanOrEqual(own.count, trainers.count)
            return zip(own, trainers).contains { $0 != $1 }
        }
        let differsAtFirst = try await differsFromTrainer()
        XCTAssertTrue(differsAtFirst, "premise: two inits")
        try await credits.refreshIfDue(from: trainer)
        let differsAtStepZero = try await differsFromTrainer()
        XCTAssertFalse(differsAtStepZero, "step 0 is a multiple of the interval")
        for step in 1...interval {
            _ = try await RelativeGradientCapFixture.step(trainer, buffer)
            try await credits.refreshIfDue(from: trainer)
            let differs = try await differsFromTrainer()
            XCTAssertEqual(differs, step < interval, "trainer step \(step)")
        }
    }
}
