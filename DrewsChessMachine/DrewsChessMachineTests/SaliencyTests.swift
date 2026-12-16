import XCTest
@testable import DrewsChessMachine

/// A6's saliency maps (plan validation V-A6): occlusion is a forward pass on
/// the hand-edited board, gradient × input is 0 on an empty square with the
/// broadcast planes reported apart, an edit that removes the rival is "move
/// removed", and the weight-randomization check fails when the maps agree.
final class SaliencyTests: XCTestCase {
    private typealias Fixtures = AblationInterventionFixtures

    static func probe(_ fen: String, accepted: [String]) throws -> TacticalProbe {
        let state = try FENParser.parse(fen)
        let legal = MoveGenerator.legalMoves(for: state)
        let moves = Set(legal.filter { accepted.contains($0.uci) })
        XCTAssertEqual(moves.count, accepted.count, "every accepted move is legal")
        return TacticalProbe(name: fen, shortDescription: "fixture", category: .hangingPieceCapture, state: state, acceptable: moves)
    }

    static func target(_ probe: TacticalProbe, rival: String) throws -> SaliencyCLI.Target {
        let state = probe.state
        let move = try XCTUnwrap(MoveGenerator.legalMoves(for: state).first { $0.uci == rival })
        let index = UInt16(PolicyEncoding.policyIndex(move, currentPlayer: state.currentPlayer))
        return try XCTUnwrap(SaliencyCLI.target(index: 0, probe: probe, rival: index, encoding: .basic30))
    }

    /// Protects: an occlusion is exactly the board with the square's piece
    /// planes and en-passant plane zeroed (the encoder frame flipped for
    /// Black), and its saliency is m(P) − m(that board) from a separate pass.
    /// Fails if: the square is mapped without the flip, a broadcast plane is
    /// zeroed too, or the variants' rows are read in the wrong order.
    func testOcclusionEqualsAForwardPassOnTheHandEditedBoard() throws {
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        let weights = try runBlocking { try await Fixtures.seededWeights(arch) }.weights
        // Black to move, castling rights on (broadcast planes non-zero).
        let probe = try Self.probe("r3k2r/ppp2ppp/2n5/3pp3/3PP3/2N5/PPP2PPP/R3K2R b KQkq - 0 1", accepted: ["c6d4"])
        let target = try Self.target(probe, rival: "e8g8")
        let production = try SaliencyCLI.productionNetwork(architecture: arch, weights: weights)
        let gradient = try InputGradientNetwork.make(architecture: arch, weights: weights, label: "SaliencyTests")
        let maps = try SaliencyCLI.maps(production: production, gradient: gradient, targets: [target], encoding: .basic30,
                                        planesPerPosition: arch.inputPlanes, chunk: 512,
                                        plane: 17, solutionFrom: nil)
        // c6 (board row 2, col 2): Black's knight; for Black the encoder row is 7 − 2 = 5.
        let square = 2 * 8 + 2
        var handEdited = target.planes
        for plane in Array(0..<12) + [16] { handEdited[plane * 64 + 5 * 8 + 2] = 0 }
        XCTAssertEqual(Saliency.occluding(square: square, in: target.planes, encoding: .basic30, mover: .black), handEdited)
        XCTAssertNotEqual(handEdited, target.planes)
        let base = try SaliencyCLI.rawPass(production, boards: target.planes, count: 1)
        let edited = try SaliencyCLI.rawPass(production, boards: handEdited, count: 1)
        let expected = SaliencyCLI.margin(base.policy, row: 0, target: target) - SaliencyCLI.margin(edited.policy, row: 0, target: target)
        let measured = try XCTUnwrap(maps[0].occlusion[square])
        XCTAssertEqual(measured, expected, accuracy: 1e-4)
        XCTAssertGreaterThan(abs(expected), 1e-3, "the knight's removal must move the margin to test anything")
        // An empty square's occlusion changes nothing.
        XCTAssertEqual(try XCTUnwrap(maps[0].occlusion[4 * 8 + 0]), 0, accuracy: 1e-6)
    }

    /// Protects: gradient × input over the per-square planes is 0 on an empty
    /// square, the broadcast planes (castling here) go to one whole-board
    /// number, and the split loses nothing.
    /// Fails if: broadcast planes are spread over squares (an empty square
    /// would get their share) or dropped (the total would not add up).
    func testGradientTimesInputIsZeroOnAnEmptySquareAndTheWholeBoardIsApart() throws {
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        let weights = try runBlocking { try await Fixtures.seededWeights(arch) }.weights
        let probe = try Self.probe("r3k2r/ppp2ppp/2n5/3pp3/3PP3/2N5/PPP2PPP/R3K2R w KQkq - 0 1", accepted: ["c3d5"])
        let target = try Self.target(probe, rival: "e1g1")
        let network = try InputGradientNetwork.make(architecture: arch, weights: weights, label: "SaliencyTests")
        let result = try SaliencyCLI.gradientPass(network, boards: target.planes, targets: [target][...]).result
        let attribution = InputGradientNetwork.attribution(gradient: result.gradients[...], planes: target.planes[...],
                                                           encoding: .basic30, mover: .white)
        // f3 (board row 5, col 5) is empty.
        XCTAssertEqual(attribution.squares[5 * 8 + 5], 0)
        XCTAssertNotEqual(attribution.wholeBoard, 0, "four castling planes hold 1 on every square")
        let total = zip(result.gradients, target.planes).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        XCTAssertEqual(attribution.squares.reduce(0, +) + attribution.wholeBoard, total, accuracy: 1e-5 * max(1, abs(total)))
        // The knight on c3 carries a share of its own.
        XCTAssertNotEqual(attribution.squares[5 * 8 + 2], 0)
    }

    /// Protects: an edit's status, in the order the plan gives: empty, king,
    /// a position with the side not to move in check, an accepted move or the
    /// rival made illegal ("move removed"), measured.
    /// Fails if: removing the rival's captured pawn (making the pawn capture
    /// illegal) is measured, or an illegal position is evaluated.
    func testAnEditRemovingTheRivalIsMoveRemoved() throws {
        // White: Ke1, Bc4, pawn e4; Black: Ke8, Ra8, Be7, pawn d5. Bxd5 is the solution, exd5 the rival.
        let probe = try Self.probe("r3k3/4b3/8/3p4/2B1P3/8/8/4K3 w - - 0 1", accepted: ["c4d5"])
        let target = try Self.target(probe, rival: "e4d5")
        let edits = Saliency.edits(of: probe.state, accepted: target.accepted, rival: target.rival)
        func status(_ name: String) -> Saliency.EditStatus {
            let files = Array("abcdefgh")
            guard let file = files.firstIndex(of: name.first ?? " "), let rank = Int(String(name.last ?? " ")) else {
                preconditionFailure("square \(name)")
            }
            return edits[(8 - rank) * 8 + file].status
        }
        XCTAssertEqual(status("h4"), .empty)
        XCTAssertEqual(status("e1"), .king)
        XCTAssertEqual(status("d5"), .moveRemoved, "the pawn both moves take: the rival's pawn capture is illegal without it")
        XCTAssertEqual(status("c4"), .moveRemoved, "the solution's own piece")
        XCTAssertEqual(status("e4"), .moveRemoved, "the rival's own piece")
        XCTAssertEqual(status("a8"), .measured)
        XCTAssertNotNil(edits[0].state)
        // Removing the bishop that shields Black's king from the rook on e2 checks the side not to move.
        let pinned = try Self.probe("4k3/4b3/8/8/8/8/4R3/K7 w - - 0 1", accepted: ["a1b1"])
        let pinnedTarget = try Self.target(pinned, rival: "e2e3")
        let pinnedEdits = Saliency.edits(of: pinned.state, accepted: pinnedTarget.accepted, rival: pinnedTarget.rival)
        XCTAssertEqual(pinnedEdits[1 * 8 + 4].status, .illegalPosition)
    }

    /// Protects: Spearman's ρ on average ranks, undefined (nil) for a
    /// constant side or fewer than two values.
    /// Fails if: ties are ranked by order, or a constant map correlates.
    func testSpearman() throws {
        XCTAssertEqual(try XCTUnwrap(Saliency.spearman([1, 2, 3, 4], [10, 20, 30, 40])), 1, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(Saliency.spearman([1, 2, 3, 4], [4, 3, 2, 1])), -1, accuracy: 1e-12)
        // Hand-worked: ranks a = [1, 2.5, 2.5, 4], b = [1, 3, 2, 4] → ρ = 4.5 / √(4.5 · 5).
        XCTAssertEqual(try XCTUnwrap(Saliency.spearman([1, 2, 2, 3], [1, 3, 2, 4])), 4.5 / (4.5 * 5).squareRoot(), accuracy: 1e-12)
        XCTAssertNil(Saliency.spearman([1, 1, 1], [1, 2, 3]))
        XCTAssertNil(Saliency.spearman([1], [1]))
        XCTAssertNil(Saliency.spearman([1, .nan], [1, 2]))
        XCTAssertEqual(try XCTUnwrap(Saliency.spearman([1, nil, 3, 2], [2, 9, 6, 4], over: [0, 1, 2, 3])), 1, accuracy: 1e-12)
    }

    /// Protects: a puzzle's variants never straddle two submissions.
    /// Fails if: a group is split or one larger than the chunk is accepted.
    func testChunksNeverSplitAGroup() throws {
        XCTAssertEqual(try Saliency.chunks(groupSizes: [65, 65, 65], capacity: 130), [0..<2, 2..<3])
        XCTAssertEqual(try Saliency.chunks(groupSizes: [3, 5, 2, 9], capacity: 10), [0..<3, 3..<4])
        XCTAssertThrowsError(try Saliency.chunks(groupSizes: [11], capacity: 10))
        XCTAssertEqual(try Saliency.chunks(groupSizes: [], capacity: 10), [])
    }

    /// Protects: maps aligned in the mover's frame: two squares ahead of the
    /// anchor land in the same cell for White and for Black.
    /// Fails if: Black's rows are not flipped (forward would read backward).
    func testAlignmentIsInTheMoversFrame() {
        let e2 = 6 * 8 + 4, e4 = 4 * 8 + 4, e7 = 1 * 8 + 4, e5 = 3 * 8 + 4
        let white = Saliency.alignedCell(square: e4, anchor: e2, mover: .white)
        XCTAssertEqual(white, Saliency.alignedCell(square: e5, anchor: e7, mover: .black))
        XCTAssertEqual(white, (7 - 2) * Saliency.alignedSide + 7)
        XCTAssertEqual(Saliency.alignedCell(square: e2, anchor: e2, mover: .white), 7 * Saliency.alignedSide + 7)
        var map = Saliency.AlignedMap()
        var values = [Double?](repeating: nil, count: 64)
        values[e4] = 2
        map.add(values, anchor: e2, mover: .white)
        values[e4] = nil
        values[e5] = 4
        map.add(values, anchor: e7, mover: .black)
        XCTAssertEqual(map.counts[white], 2)
        XCTAssertEqual(map.means[white] ?? nil, 3)
    }

    static func maps(occlusion: [Double?], gradient: [Double?], edits: [Double?], margin: Double = -1,
                     solved: Bool = false) -> SaliencyCLI.Maps {
        SaliencyCLI.Maps(occlusionBaseline: 1, editBaseline: 1, occlusion: occlusion, edits: edits,
                         editStatus: edits.map { $0 == nil ? .empty : .measured }, gradientTimesInput: gradient,
                         wholeBoard: 0.1, gradientMargin: margin, gradientSolved: solved, continuousPlaneGradient: 0.5,
                         continuousPlaneFiniteDifference: 0.5, solutionPolicyIndex: -1)
    }

    /// `count` copies of one puzzle's summary inputs (the sanity check needs
    /// `SaliencySummary.minimumPuzzles` defined correlations).
    static func summary(_ target: SaliencyCLI.Target, trained: [SaliencyCLI.Maps], random: [SaliencyCLI.Maps],
                        productionFrozen: Double = -1) -> SaliencySummary {
        SaliencySummary.make(targets: Array(repeating: target, count: trained.count), trained: trained, random: random,
                             productionFrozen: Array(repeating: productionFrozen, count: trained.count),
                             productionSolved: Array(repeating: false, count: trained.count),
                             themes: Array(repeating: ["fork"], count: trained.count), encoding: .basic30, trunkOnly: false)
    }

    /// Protects: the weight-randomization check (V-A6): trained and random
    /// maps that agree (ρ = 1) fail it, for any one method alone; maps that do
    /// not (ρ ≈ 0) pass; too few defined correlations fail. The fp32
    /// allowance counts solved bits, not margin signs.
    /// Fails if: the check is inverted, skips a method, passes on one puzzle,
    /// or bounds the wrong statistic.
    func testTheRandomizationCheckFailsWhenTheMapsAgree() throws {
        let probe = try Self.probe("r3k2r/ppp2ppp/2n5/3pp3/3PP3/2N5/PPP2PPP/R3K2R w KQkq - 0 1", accepted: ["c3d5"])
        let target = try Self.target(probe, rival: "e1g1")
        let occupied = Saliency.occupiedSquares(target.planes, encoding: .basic30, mover: .white).sorted()
        // Occlusion and gradient × input are 0 off the occupied squares; edits
        // are measured only on them.
        var trainedMap = [Double?](repeating: 0, count: 64)
        var unrelated = [Double?](repeating: 0, count: 64)
        var trainedEdits = [Double?](repeating: nil, count: 64)
        var unrelatedEdits = [Double?](repeating: nil, count: 64)
        for (k, square) in occupied.enumerated() {
            trainedMap[square] = Double(k)
            // A permutation uncorrelated with k.
            unrelated[square] = Double((k * 7) % occupied.count)
            trainedEdits[square] = trainedMap[square]
            unrelatedEdits[square] = unrelated[square]
        }
        let n = SaliencySummary.minimumPuzzles
        let trained = Self.maps(occlusion: trainedMap, gradient: trainedMap, edits: trainedEdits)
        let random = Self.maps(occlusion: unrelated, gradient: unrelated, edits: unrelatedEdits)
        let rho = try XCTUnwrap(Saliency.spearman(trainedMap, unrelated, over: Set(occupied)))
        XCTAssertLessThan(rho, Saliency.sanityCheckMaximumMedianSpearman)
        let differ = Self.summary(target, trained: Array(repeating: trained, count: n), random: Array(repeating: random, count: n))
        XCTAssertTrue(differ.sanityCheckPassed)
        XCTAssertTrue(differ.finiteDifferencePassed)
        XCTAssertTrue(differ.fp32WithinBound)
        XCTAssertFalse(Self.summary(target, trained: Array(repeating: trained, count: n),
                                    random: Array(repeating: trained, count: n)).sanityCheckPassed)
        // Each method alone agreeing fails the check.
        let oneAgrees = [Self.maps(occlusion: trainedMap, gradient: unrelated, edits: unrelatedEdits),
                         Self.maps(occlusion: unrelated, gradient: trainedMap, edits: unrelatedEdits),
                         Self.maps(occlusion: unrelated, gradient: unrelated, edits: trainedEdits)]
        for (k, randomMaps) in oneAgrees.enumerated() {
            XCTAssertFalse(Self.summary(target, trained: Array(repeating: trained, count: n),
                                        random: Array(repeating: randomMaps, count: n)).sanityCheckPassed, "method \(k)")
        }
        // Too few puzzles to judge.
        XCTAssertFalse(Self.summary(target, trained: [trained], random: [random]).sanityCheckPassed)
        // A margin sign change with the same solved bit is no solve difference;
        // a solved bit that differs is (one of 30 is over the 2 % bound).
        let signOnly = Array(repeating: Self.maps(occlusion: trainedMap, gradient: trainedMap, edits: trainedEdits, margin: 0.2),
                             count: n)
        XCTAssertTrue(Self.summary(target, trained: signOnly, random: Array(repeating: random, count: n)).fp32WithinBound)
        var oneSolved = Array(repeating: trained, count: n)
        oneSolved[0] = Self.maps(occlusion: trainedMap, gradient: trainedMap, edits: trainedEdits, solved: true)
        XCTAssertFalse(Self.summary(target, trained: oneSolved, random: Array(repeating: random, count: n)).fp32WithinBound)
    }

    /// Protects: the per-anchor shares leave out a puzzle whose edit removed
    /// the move (no measured value there) instead of counting it as 0.
    /// Fails if: an unmeasured anchor reads as a zero share.
    func testAnUnmeasuredAnchorIsNoZeroShare() {
        var map = [Double?](repeating: nil, count: 64)
        map[10] = 3
        map[20] = 1
        let shares = Saliency.shares(of: map, at: [10, 30, 20])
        XCTAssertEqual(shares[0] ?? -1, 0.75, accuracy: 1e-12)
        XCTAssertNil(shares[1])
        XCTAssertEqual(shares[2] ?? -1, 0.25, accuracy: 1e-12)
        XCTAssertEqual(Saliency.shares(of: [Double?](repeating: 0, count: 64), at: [1]).count, 1)
        XCTAssertNil(Saliency.shares(of: [Double?](repeating: 0, count: 64), at: [1])[0])
    }

    /// Protects: occlusion of the en-passant target zeroes the en-passant
    /// plane there (a per-square plane on an otherwise empty square), and
    /// that square is in the comparison domain.
    /// Fails if: the en-passant plane is left out of occlusion or of the
    /// occupied squares.
    func testOcclusionOfTheEnPassantTarget() throws {
        let state = try FENParser.parse("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        let planes = BoardEncoder.encode(state, encoding: .basic30)
        let d6 = 2 * 8 + 3
        let encoderD6 = 2 * 8 + 3
        XCTAssertEqual(planes[16 * 64 + encoderD6], 1)
        let occluded = Saliency.occluding(square: d6, in: planes, encoding: .basic30, mover: .white)
        XCTAssertEqual(occluded[16 * 64 + encoderD6], 0)
        XCTAssertEqual(zip(planes, occluded).filter { $0 != $1 }.count, 1)
        XCTAssertTrue(Saliency.occupiedSquares(planes, encoding: .basic30, mover: .white).contains(d6))
    }
}
