import XCTest
@testable import DrewsChessMachine

/// A9's pairs and patching measure (plan validation V-A9): the removals are
/// legal and keep the accepted moves, the margin over two moves is the one
/// margin, the restore fraction of a full matched patch is 1 and beats an
/// unrelated donor, and the receptive field and squares map as the encoder
/// frames them.
final class PatchingTests: XCTestCase {
    private typealias Fixtures = AblationInterventionFixtures

    private static func move(_ from: (Int, Int), _ to: (Int, Int)) -> ChessMove {
        ChessMove(fromRow: from.0, fromCol: from.1, toRow: to.0, toCol: to.1, promotion: nil)
    }

    /// Protects: a removal that leaves the side not to move in check is no
    /// pair, kings and the accepted move's pieces are never removed, and the
    /// accepted move stays legal.
    /// Fails if: the check test reads the side to move, or protected squares
    /// are removed.
    func testRemovalsAreLegalAndKeepTheAcceptedMoves() throws {
        // White: Ka1, Re2; Black: Ke8, Be5 (blocking the rook's check).
        let state = try FENParser.parse("4k3/8/8/4b3/8/8/4R3/K7 w - - 0 1")
        let kingStep = Self.move((7, 0), (7, 1))
        let removals = ActivationPatching.removals(of: state, acceptable: [kingStep])
        XCTAssertEqual(removals.map(\.edit.square), [52], "only the rook: the bishop's removal checks the side not to move")
        XCTAssertEqual(removals.first?.edit.squareName, "e2")
        // The rook's capture of the bishop is accepted: neither piece is removed.
        let capture = Self.move((6, 4), (3, 4))
        XCTAssertTrue(ActivationPatching.removals(of: state, acceptable: [capture]).isEmpty)
        // An accepted move that is not legal gives no pairs.
        XCTAssertTrue(ActivationPatching.removals(of: state, acceptable: [Self.move((7, 0), (5, 0))]).isEmpty)
    }

    /// Protects: a removed rook on its corner loses its castling right, and
    /// the pawn that just moved two squares takes the en-passant square with
    /// it; any other removal keeps both.
    /// Fails if: Q keeps a right or en-passant square no game could have.
    func testRemovingACornerRookOrTheEnPassantPawnClearsItsRight() throws {
        let castling = try FENParser.parse("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        let noH1 = ActivationPatching.removing(square: 63, from: castling)
        XCTAssertEqual([noH1.whiteKingsideCastle, noH1.whiteQueensideCastle, noH1.blackKingsideCastle, noH1.blackQueensideCastle],
                       [false, true, true, true])
        let noA8 = ActivationPatching.removing(square: 0, from: castling)
        XCTAssertEqual([noA8.whiteKingsideCastle, noA8.whiteQueensideCastle, noA8.blackKingsideCastle, noA8.blackQueensideCastle],
                       [true, true, true, false])
        let passant = try FENParser.parse("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        XCTAssertNil(ActivationPatching.removing(square: 27, from: passant).enPassantSquare)
        let kept = try XCTUnwrap(ActivationPatching.removing(square: 28, from: passant).enPassantSquare)
        XCTAssertEqual([kept.row, kept.col], [2, 3])
    }

    /// Protects: the margin over the accepted moves and one rival is the
    /// frozen margin `PolicyMargin` computes over every legal move.
    /// Fails if: restricting the logits to the two moves changed the margin
    /// (a second margin definition).
    func testTheTwoMoveMarginIsTheFrozenMargin() throws {
        let state = GameState.starting
        let legal = MoveGenerator.legalMoves(for: state)
        var logits = [Float](repeating: 0, count: ChessNetwork.policySize)
        var entries: [PolicyMargin.LegalMoveLogit] = []
        for (k, move) in legal.enumerated() {
            let index = PolicyEncoding.policyIndex(move, currentPlayer: .white)
            logits[index] = Float(k % 7) * 0.37 - 1
            entries.append(.init(move: move, policyIndex: index, logit: logits[index]))
        }
        let accepted = legal.prefix(2).map { ActivationPatching.MoveIndex(move: $0, policyIndex: PolicyEncoding.policyIndex($0, currentPlayer: .white)) }
        let rivalMove = legal[5]
        let rival = ActivationPatching.MoveIndex(move: rivalMove, policyIndex: PolicyEncoding.policyIndex(rivalMove, currentPlayer: .white))
        let full = PolicyMargin.compute(logits: entries, accepted: Set(accepted.map(\.policyIndex)), frozen: .rival(rival.policyIndex))
        let restricted = logits.withUnsafeBufferPointer { ActivationPatching.frozenMargin(logits: $0, accepted: accepted, rival: rival) }
        XCTAssertEqual(restricted, full.frozenMargin, accuracy: 1e-12)
    }

    /// Protects: the restore fraction (m(patched) − m(Q)) / (m(P) − m(Q)),
    /// undefined (nil, never Inf or NaN) without a gap or with a non-finite
    /// margin.
    /// Fails if: the fraction is taken against the wrong baseline or divides
    /// by zero.
    func testTheRestoreFraction() {
        XCTAssertEqual(ActivationPatching.restoreFraction(patched: 1, recipient: -1, donor: 3), 0.5)
        XCTAssertEqual(ActivationPatching.restoreFraction(patched: -1, recipient: -1, donor: 3), 0)
        XCTAssertNil(ActivationPatching.restoreFraction(patched: 1, recipient: 2, donor: 2))
        XCTAssertNil(ActivationPatching.restoreFraction(patched: .nan, recipient: -1, donor: 3))
        XCTAssertNil(ActivationPatching.restoreFraction(patched: 1, recipient: -.infinity, donor: 3))
    }

    /// Protects: a distribution without defined values writes its mean and
    /// median as null in `summary.json`, and one with values writes them.
    /// Fails if: the keys are left out (a reader cannot tell "not available"
    /// from a missing field) or an empty distribution reads as 0.
    func testAnEmptyDistributionWritesNullMeanAndMedian() throws {
        let empty = try XCTUnwrap(JSONSerialization.jsonObject(
            with: JSONEncoder().encode(PatchingSummary.Distribution([nil, nil]))) as? [String: Any])
        XCTAssertEqual(empty["count"] as? Int, 0)
        XCTAssertTrue(empty["mean"] is NSNull)
        XCTAssertTrue(empty["median"] is NSNull)
        let measured = try XCTUnwrap(JSONSerialization.jsonObject(
            with: JSONEncoder().encode(PatchingSummary.Distribution([1, nil, 4]))) as? [String: Any])
        XCTAssertEqual(measured["mean"] as? Double, 2.5)
        XCTAssertEqual(measured["median"] as? Double, 2.5)
    }

    /// Protects: the receptive-field radius (the stem's and every block
    /// conv's half-kernel), the region around a square, and the encoder
    /// frame's square mapping for Black (vertical flip, round trip).
    /// Fails if: a block's second conv is not counted, the region is
    /// Manhattan instead of Chebyshev, or Black's squares are not flipped.
    func testTheReceptiveFieldAndTheEncoderSquares() {
        let arch = Fixtures.architecture
        XCTAssertEqual(ActivationPatching.receptiveFieldRadius(throughBlock: 0, architecture: arch), 3)
        XCTAssertEqual(ActivationPatching.receptiveFieldRadius(throughBlock: 1, architecture: arch), 5)
        XCTAssertTrue(ActivationPatching.globalMixing(throughBlock: 1, architecture: arch).isEmpty)
        XCTAssertEqual(ActivationPatching.region(around: 0, radius: 1), [0, 1, 8, 9])
        XCTAssertEqual(ActivationPatching.region(around: 27, radius: 1).count, 9)
        XCTAssertEqual(ActivationPatching.encoderSquare(56, mover: .black), 0, "a1 is the top-left for Black")
        XCTAssertEqual(ActivationPatching.encoderSquare(56, mover: .white), 56)
        for square in [0, 13, 56, 63] {
            XCTAssertEqual(ActivationPatching.boardSquare(encoder: ActivationPatching.encoderSquare(square, mover: .black), mover: .black), square)
        }
        let keep = ActivationPatching.keep(patching: [5], units: 2)
        XCTAssertEqual(keep.indices.filter { keep[$0] == 0 }, [5, 69])
    }

    /// Pairs from the fixture's game positions: each position P with its
    /// first legal single removal Q, the first legal move accepted, and the
    /// next move legal in both the rival.
    private static func pairs(_ arch: NetworkArchitecture) throws -> [PatchingCLI.MinedPair] {
        let engine = ChessGameEngine(state: .starting, adjudication: .serverAuthoritative)
        var out: [PatchingCLI.MinedPair] = []
        for index in 0..<6 {
            let state = engine.state
            let legal = MoveGenerator.legalMoves(for: state)
            let accepted = try XCTUnwrap(legal.first)
            let probe = TacticalProbe(name: "p\(index)", shortDescription: "p\(index)", category: .lichessMiddlegame,
                                      state: state, acceptable: [accepted])
            let removal = try XCTUnwrap(ActivationPatching.removals(of: state, acceptable: [accepted]).first)
            let legalQ = Set(MoveGenerator.legalMoves(for: removal.state))
            let rival = try XCTUnwrap(legal.dropFirst().first { legalQ.contains($0) })
            let player = state.currentPlayer
            out.append(PatchingCLI.MinedPair(
                puzzleIndex: index, probe: probe, edit: removal.edit, edited: removal.state,
                accepted: [.init(move: accepted, policyIndex: PolicyEncoding.policyIndex(accepted, currentPlayer: player))],
                rival: .init(move: rival, policyIndex: PolicyEncoding.policyIndex(rival, currentPlayer: player))))
            guard let next = legal.last else { break }
            _ = try engine.applyMoveAndAdvance(next)
        }
        return out
    }

    /// Protects: `measureBlock` over chunks: the matched full patch restores
    /// the donor's margin (restore 1, V-F4b's positive control through the
    /// CLI's donor rows), a region covering the whole board restores what the
    /// full patch does, every square of the restore map is measured, the
    /// controls hold, the matched donor restores the margin far more closely
    /// than the unrelated donor on the same squares, and each square's restore
    /// is stored at its board square (Black flipped).
    /// Fails if: donor rows are gathered for the wrong pairs (across a chunk
    /// boundary, or the unrelated permutation used for the matched patch), the
    /// region's baselines differ from the full patch's, a control is not
    /// measured, or the restore map is stored in the encoder frame.
    func testMeasureBlockRestoresTheDonorAcrossChunks() throws {
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        // `measureBlock` blocks on the network's queue, as the CLI runs it:
        // never from inside a task, so this test is synchronous.
        let (weights, _) = try runBlocking { try await Fixtures.seededWeights(arch) }
        let pairs = try Self.pairs(arch)
        let n = pairs.count
        XCTAssertEqual(n, 6)
        let site = AblationSiteID.blockState(block: 0)
        let network = try runBlocking {
            try await Fixtures.network(arch, weights: weights, sites: [site.description], intervention: .inject)
        }
        let donorBoards = pairs.map { BoardEncoder.encode($0.probe.state, encoding: arch.inputEncoding) }
        let recipientBoards = pairs.map { BoardEncoder.encode($0.edited, encoding: arch.inputEncoding) }
        // Donor and recipient values from the injection network's own intact
        // passes, in the chunks `measureBlock` uses (as the CLI reads them).
        let donors = try PatchingCLI.ownActivations(network, boards: donorBoards, chunk: 4)
        let selves = try PatchingCLI.ownActivations(network, boards: recipientBoards, chunk: 4)
        let recipientProbes = pairs.map {
            TacticalProbe(name: $0.probe.name, shortDescription: $0.probe.shortDescription, category: $0.probe.category,
                          state: $0.edited, acceptable: $0.probe.acceptable)
        }
        let unrelated = (0..<n).map { ($0 + n / 2) % n }
        let measured = try PatchingCLI.measureBlock(
            block: 0, network: network, pairs: pairs, unrelated: unrelated, donorBoards: donorBoards,
            recipientBoards: recipientBoards, recipientProbes: recipientProbes,
            donors: donors, selves: selves,
            radius: 8, chunk: 4, classes: arch.valueHeadClasses)
        XCTAssertEqual(measured.results.count, n)
        XCTAssertEqual(measured.roundingEffectSolveDifferences, 0)
        XCTAssertEqual(measured.positiveSolveDifferences, 0)
        XCTAssertLessThanOrEqual(measured.roundingEffectMax, 1e-5)
        XCTAssertEqual(measured.positiveMax, 0, "the same values through the same graph")
        for (k, result) in measured.results.enumerated() {
            let full = try XCTUnwrap(result.fullMatched, "pair \(k)")
            XCTAssertEqual(full, 1, accuracy: 1e-3, "pair \(k)")
            XCTAssertEqual(try XCTUnwrap(result.regionMatched), full, accuracy: 1e-6, "pair \(k)")
            XCTAssertEqual(try XCTUnwrap(result.regionUnrelated), try XCTUnwrap(result.fullUnrelated), accuracy: 1e-6, "pair \(k)")
            XCTAssertEqual(result.regionSquares.count, 64)
            // fp32: decisions do not depend on the batch shape, so the flip
            // at the region's shape is the flip at the chunk's.
            XCTAssertEqual(result.regionFlipHolds, result.flipHolds, "pair \(k)")
            XCTAssertEqual(result.squaresMatched.compactMap { $0 }.count, 64, "pair \(k)")
            // The matched donor restores the margin; another pair's donor on
            // the same squares lands farther from full restoration (an
            // overshoot past 1 is no restoration either).
            XCTAssertGreaterThan(abs(1 - (try XCTUnwrap(result.fullUnrelated))), 10 * abs(1 - full), "pair \(k)")
        }
        // The restore map is stored by board square: for a Black-to-move
        // pair the encoder frame's rows are flipped. Re-run one square by hand on the same batch (pairs 0-3, the first
        // chunk) and find it at the flipped board square.
        let black = try XCTUnwrap(pairs.prefix(4).firstIndex { $0.probe.state.currentPlayer == .black })
        let siteRecord = try XCTUnwrap(network.ablationSites.first)
        let rows = Array(0..<4)
        let width = siteRecord.fillElementCount
        let own = PatchingCLI.gather(try XCTUnwrap(selves[site]), rows: rows, elements: width)
        let matched = PatchingCLI.gather(try XCTUnwrap(donors[site]), rows: rows, elements: width)
        // The unrelated donors read in the recipients' batch shape, as
        // `measureBlock` reads them.
        let otherBoards = rows.flatMap { donorBoards[unrelated[$0]] }
        let other = try XCTUnwrap(try PatchingCLI.inject(network, boards: otherBoards, count: 4, keeps: [:],
                                                         fills: try PatchingCLI.zeroFills(network, count: 4),
                                                         readsSites: true).sites[site])
        let chunkPlanes = recipientBoards.prefix(4).flatMap { $0 }
        let everywhere = [site: [Float](repeating: 0, count: siteRecord.keepElementCount)]
        func restoreByHand(_ donor: [Float], square: Int) throws -> Double {
            // Built here, not by `PatchingCLI.composite`: the recipient's own
            // values with the donor's at one square of every unit.
            var values = own
            for row in 0..<4 {
                for unit in 0..<siteRecord.unitCount { values[row * width + unit * 64 + square] = donor[row * width + unit * 64 + square] }
            }
            let fill = try network.makeResidentInjectionFill(site: site, values: values, count: 4)
            let result = try PatchingCLI.inject(network, boards: chunkPlanes, count: 4, keeps: everywhere, fills: [site: fill])
            let patched = result.policy.withUnsafeBufferPointer { buffer in
                ActivationPatching.frozenMargin(
                    logits: UnsafeBufferPointer(rebasing: buffer[(black * ChessNetwork.policySize)..<((black + 1) * ChessNetwork.policySize)]),
                    accepted: pairs[black].accepted, rival: pairs[black].rival)
            }
            return try XCTUnwrap(ActivationPatching.restoreFraction(
                patched: patched, recipient: measured.results[black].marginRecipient, donor: measured.results[black].marginDonor))
        }
        for encoderSquare in 0..<64 {
            let boardSquare = ActivationPatching.boardSquare(encoder: encoderSquare, mover: .black)
            XCTAssertNotEqual(boardSquare, encoderSquare)
            XCTAssertEqual(try XCTUnwrap(measured.results[black].squaresMatched[boardSquare]),
                           try restoreByHand(matched, square: encoderSquare), accuracy: 1e-9)
            XCTAssertEqual(try XCTUnwrap(measured.results[black].squaresUnrelated[boardSquare]),
                           try restoreByHand(other, square: encoderSquare), accuracy: 1e-9)
        }
    }

    /// Protects: a composite fill takes the donor's values on exactly the
    /// patched squares of every unit of every row, the recipient's elsewhere.
    /// Fails if: the composite returns the recipient (every single-square
    /// patch a self-patch), or indexes squares within a unit wrongly.
    func testACompositeTakesTheDonorOnThePatchedSquaresOnly() {
        let units = 2, rows = 2, width = units * 64
        let base = (0..<(rows * width)).map { Float($0) }
        let donor = base.map { -$0 - 1 }
        let mixed = PatchingCLI.composite(base: base, donor: donor, squares: [5, 63], units: units)
        let patched = Set([5, 63, 64 + 5, 64 + 63].flatMap { [$0, width + $0] })
        for i in mixed.indices {
            XCTAssertEqual(mixed[i], patched.contains(i) ? donor[i] : base[i], "element \(i)")
        }
    }

    /// Protects: the summary reads only confirmed pairs whose flip holds on
    /// each block's baselines, and region distributions only pairs whose flip
    /// holds at the region's shape.
    /// Fails if: a pair whose flip vanished on a block (or a region group)
    /// enters that block's (or region's) distribution.
    func testTheSummaryReadsOnlyPairsWhoseFlipHolds() {
        func result(flip: Bool, regionFlip: Bool, restore: Double) -> PatchingCLI.BlockResult {
            PatchingCLI.BlockResult(
                block: 0, flipHolds: flip, marginDonor: 1, marginRecipient: -1, fullMatched: restore, fullUnrelated: 0,
                regionMatched: restore, regionUnrelated: 0, regionMarginDonor: 1, regionMarginRecipient: -1,
                regionFlipHolds: regionFlip, regionSquares: [0], squaresMatched: Array(repeating: nil, count: 64),
                squaresUnrelated: Array(repeating: nil, count: 64))
        }
        func line(_ confirmed: Bool, _ block: PatchingCLI.BlockResult) -> PatchingCLI.PairLine {
            PatchingCLI.PairLine(
                puzzle: "p", puzzleIndex: 0, category: "c", donorFEN: "", recipientFEN: "",
                edit: .init(square: 0, piece: "pawn", pieceColor: "white"), editSquareName: "a8", accepted: [], rival: "",
                unrelatedDonorPuzzle: "q", flipConfirmed: confirmed, blocks: [block])
        }
        let lines = [line(true, result(flip: true, regionFlip: true, restore: 1)),
                     line(true, result(flip: true, regionFlip: false, restore: 0.5)),
                     line(true, result(flip: false, regionFlip: true, restore: 0.25)),
                     line(false, result(flip: true, regionFlip: true, restore: 0.125))]
        let control = PatchingCLI.BlockControls(
            block: 0, completeness: "full", receptiveFieldRadius: 1, globalMixing: [], intactSolveDifferences: 0,
            intactPositions: 8, intactWithinTolerance: true, roundingEffectMaxAbsOutputDifference: 0,
            roundingEffectSolveDifferences: 0, positiveControlMaxAbsOutputDifference: 0, positiveControlSolveDifferences: 0)
        let summary = PatchingSummary.make(lines: lines, controls: [control])
        XCTAssertEqual(summary.pairs, 4)
        XCTAssertEqual(summary.confirmedPairs, 3)
        let block = summary.blocks[0]
        XCTAssertEqual(block.pairs, 2)
        XCTAssertEqual(block.fullMatched.count, 2)
        XCTAssertEqual(block.fullMatched.mean, 0.75)
        XCTAssertEqual(block.regionMatched.count, 1)
        XCTAssertEqual(block.regionMatched.mean, 1)
    }
}
