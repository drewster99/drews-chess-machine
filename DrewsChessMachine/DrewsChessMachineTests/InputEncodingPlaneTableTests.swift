import XCTest
@testable import DrewsChessMachine

/// The one per-plane table (`InputEncoding.planes`): every display name and
/// every plane group is read from it, and its `fill` says how
/// `BoardEncoder` covers the board, so a spatial ablation of an input plane
/// can tell a per-square plane from a broadcast one
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, R10).
final class InputEncodingPlaneTableTests: XCTestCase {

    // The three literal tables the per-plane table replaced
    // (`InputEncoding+ChannelNames.swift` before R10), kept here so a label
    // changed while moving them into the table fails.
    private static let removedNames = [
        "My Pawns", "My Knights", "My Bishops", "My Rooks", "My Queens", "My King",
        "Opp Pawns", "Opp Knights", "Opp Bishops", "Opp Rooks", "Opp Queens", "Opp King",
        "My Kingside Castle", "My Queenside Castle", "Opp Kingside Castle", "Opp Queenside Castle",
        "En Passant", "Halfmove Clock", "Repetition ≥1×", "Repetition ≥2×",
        "Repetition Same as −1 ply", "Repetition Same as −2 plies", "Repetition Same as −3 plies",
        "Repetition Same as −4 plies", "Repetition Same as −5 plies", "Repetition Same as −6 plies",
        "Repetition Same as −7 plies", "Repetition Same as −8 plies", "Repetition Same as −9 plies",
        "Repetition Same as −10 plies",
    ]
    private static let removedShortNames = [
        "♙", "♘", "♗", "♖", "♕", "♔", "♟", "♞", "♝", "♜", "♛", "♚",
        "K-side", "Q-side", "K-side", "Q-side", "e.p.", "50-mv", "rep≥1", "rep≥2",
        "rep−1", "rep−2", "rep−3", "rep−4", "rep−5", "rep−6", "rep−7", "rep−8", "rep−9", "rep−10",
    ]
    private static let removedAnalyzerLabels = [
        "mover_pawn", "mover_knight", "mover_bishop", "mover_rook", "mover_queen", "mover_king",
        "opp_pawn", "opp_knight", "opp_bishop", "opp_rook", "opp_queen", "opp_king",
        "mover_kingside_castle", "mover_queenside_castle", "opp_kingside_castle", "opp_queenside_castle",
        "en_passant", "halfmove_clock", "rep_>=1", "rep_>=2",
        "rep_1_ply_ago", "rep_2_plies_ago", "rep_3_plies_ago", "rep_4_plies_ago", "rep_5_plies_ago",
        "rep_6_plies_ago", "rep_7_plies_ago", "rep_8_plies_ago", "rep_9_plies_ago", "rep_10_plies_ago",
    ]

    /// Protects: the names every display shows for `basic30`.
    /// Fails if: a label changed while the three literal tables moved into
    /// the per-plane table.
    func testBasic30NamesEqualTheRemovedLiteralTables() {
        XCTAssertEqual(InputEncoding.basic30.channelNames, Self.removedNames)
        XCTAssertEqual(InputEncoding.basic30.shortChannelNames, Self.removedShortNames)
        XCTAssertEqual(InputEncoding.basic30.analyzerPlaneLabels, Self.removedAnalyzerLabels)
    }

    /// Protects: the multi-frame encodings' frame-tagged names, which the
    /// removed code composed from the same tables.
    /// Fails if: a frame tag or a tail name differs from what the removed
    /// composition produced.
    func testHistoryEncodingNamesKeepTheirFrameTags() {
        let names = InputEncoding.full10Ply10Reps210.channelNames
        let short = InputEncoding.full10Ply10Reps210.shortChannelNames
        let labels = InputEncoding.full10Ply10Reps210.analyzerPlaneLabels
        XCTAssertEqual(names[0], "[ply N] My Pawns")
        XCTAssertEqual(names[20 + 17], "[ply N-1] Halfmove Clock")
        XCTAssertEqual(short[0], "♙")
        XCTAssertEqual(short[40], "−2 ♙")
        XCTAssertEqual(labels[20], "ply_N-1_mover_pawn")
        XCTAssertEqual(Array(names[200...]), Array(Self.removedNames[20...]))
        XCTAssertEqual(Array(short[200...]), Array(Self.removedShortNames[20...]))
        XCTAssertEqual(Array(labels[200...]), Array(Self.removedAnalyzerLabels[20...]))
    }

    /// Protects: each encoding's plane count, which sizes the stem, the
    /// replay buffer's stride and every display.
    /// Fails if: the table gains or loses a row for any encoding.
    func testEachEncodingHasOneRowPerInputPlane() {
        let expected: [InputEncoding: Int] = [
            .basic20: 20, .basic30: 30, .basic24: 24, .basic25: 25, .full10ply200: 200, .full10Ply10Reps210: 210,
        ]
        for encoding in InputEncoding.allCases {
            XCTAssertEqual(encoding.planes.count, expected[encoding], "\(encoding)")
            XCTAssertEqual(NetworkArchitecture(
                inputEncoding: encoding, channels: 8, numBlocks: 1, stemConvKernelSize: 3,
                activationFunction: .relu, blockActivationStyle: .pre, blockSkipMerge: .cleanAdd,
                blockUseRezero: false, rezeroAlphaInit: 1, blockConv1KernelSize: 3, blockConv2KernelSize: 3,
                blockSeStyle: .none, blockSeReductionRatio: 4, policyHeadStyle: .simpleConv, policyPreConvChannels: 8,
                valueHeadStyle: .wdlSoftmax, valueHeadConvChannels: 2, valueHeadHiddenUnits: 8,
                computeDataType: .float32).inputPlanes, expected[encoding], "\(encoding)")
        }
    }

    /// The plane groups the removed `planeGroups` literal produced, for
    /// every encoding.
    private static func removedPlaneGroups(_ encoding: InputEncoding) -> [PlaneGroup] {
        let base: [PlaneGroup] = [
            PlaneGroup(0...5, "my pieces: pawn, knight, bishop, rook, queen, king"),
            PlaneGroup(6...11, "opponent's pieces: same order"),
            PlaneGroup(12...13, "my castling: kingside, queenside"),
            PlaneGroup(14...15, "opponent's castling: kingside, queenside"),
            PlaneGroup(16...16, "en passant target square"),
            PlaneGroup(17...17, "halfmove / 50-move clock, min(clock,99)/99"),
            PlaneGroup(18...18, "repetition: current position seen >=1x before"),
            PlaneGroup(19...19, "repetition: seen >=2x before (3-fold threshold)"),
        ]
        let basic24 = base + [4, 6, 8, 10].enumerated().map { offset, distance in
            PlaneGroup((20 + offset)...(20 + offset), "temporal repetition: position \(distance) plies ago is a strict duplicate")
        }
        var stacked: [PlaneGroup] = []
        for f in 0..<10 {
            let label = f == 0 ? "ply N" : "ply N-\(f)"
            for g in base {
                stacked.append(PlaneGroup((g.range.lowerBound + f * 20)...(g.range.upperBound + f * 20), "[\(label)] \(g.meaning)"))
            }
        }
        switch encoding {
        case .basic20: return base
        case .basic30:
            return base + [PlaneGroup(20...29, "temporal-repetition history: plane 20+i = position i+1 plies ago is a strict duplicate")]
        case .basic24: return basic24
        case .basic25: return basic24 + [PlaneGroup(24...24, "constant 1: board-edge marker")]
        case .full10ply200: return stacked
        case .full10Ply10Reps210:
            return stacked + [PlaneGroup(200...209,
                                         "temporal-repetition history: plane 200+i = position i+1 plies ago is a strict duplicate")]
        }
    }

    /// Protects: `planeGroups` (the description and the encoder-range test
    /// read it), now derived from the table.
    /// Fails if: deriving the groups splits, merges or rewords any group.
    func testPlaneGroupsEqualTheRemovedLiteral() {
        for encoding in InputEncoding.allCases {
            XCTAssertEqual(encoding.planeGroups, Self.removedPlaneGroups(encoding), "\(encoding)")
        }
    }

    /// Protects: consumers keyed on plane 24.
    /// Fails if: plane 24 is treated as one thing across encodings — it is
    /// `basic25`'s constant edge marker and a repetition plane of `basic30`.
    func testPlane24MeansSomethingDifferentPerEncoding() {
        XCTAssertEqual(InputEncoding.basic25.planes[24].fill, .constant)
        XCTAssertEqual(InputEncoding.basic25.planes[24].name, "Constant 1 (Board Edge)")
        XCTAssertEqual(InputEncoding.basic30.planes[24].fill, .broadcast)
        XCTAssertEqual(InputEncoding.basic30.planes[24].name, "Repetition Same as −5 plies")
        XCTAssertEqual(InputEncoding.basic25.planeSupport[24], .constant)
        XCTAssertEqual(InputEncoding.basic30.planeSupport[24], .neverFires)
    }

    /// Positions that set every plane kind at least once: the start, a
    /// position with an en-passant target, a long random game (castling
    /// rights lost, the clock running), and one past a repetition.
    private static func positions() throws -> [(state: GameState, history: [GameState])] {
        var out: [(GameState, [GameState])] = []
        out.append((GameState.starting, []))
        out.append((try FENParser.parse("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"), []))
        let engine = ChessGameEngine(state: .starting, adjudication: .serverAuthoritative)
        var lcg: UInt64 = 0x1234_5678_9ABC_DEF1
        for _ in 0..<60 {
            let legal = MoveGenerator.legalMoves(for: engine.state)
            guard !legal.isEmpty else { break }
            lcg = lcg &* 6364136223846793005 &+ 1442695040888963407
            _ = try engine.applyMoveAndAdvance(legal[Int((lcg >> 33) % UInt64(legal.count))])
            out.append((engine.state, engine.recentStates))
        }
        // Knights out and back twice: the start recurs, so the repetition
        // planes fire.
        let shuffle = ChessGameEngine(state: .starting, adjudication: .serverAuthoritative)
        for uci in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"] {
            let move = try XCTUnwrap(MoveGenerator.legalMoves(for: shuffle.state).first { $0.uci == uci })
            _ = try shuffle.applyMoveAndAdvance(move)
            out.append((shuffle.state, shuffle.recentStates))
        }
        return out
    }

    /// Protects: each plane's `fill`, which decides whether a spatial
    /// ablation may cut it by square.
    /// Fails if: a broadcast or constant plane is labelled per-square, or a
    /// per-square plane broadcast, against what `BoardEncoder` writes.
    func testFillsMatchWhatTheEncoderWrites() throws {
        let positions = try Self.positions()
        for encoding in [InputEncoding.basic25, .basic30, .full10Ply10Reps210] {
            let planes = encoding.planes
            var varied = [Bool](repeating: false, count: planes.count)
            for position in positions {
                let tensor = BoardEncoder.encode(position.state, history: position.history, encoding: encoding)
                for (index, plane) in planes.enumerated() {
                    let values = Array(tensor[(index * 64)..<((index + 1) * 64)])
                    let uniform = values.allSatisfy { $0 == values[0] }
                    if !uniform { varied[index] = true }
                    switch plane.fill {
                    case .broadcast:
                        XCTAssertTrue(uniform, "\(encoding) plane \(index) \(plane.name) is not one value for the board")
                    case .constant:
                        XCTAssertEqual(values, [Float](repeating: 1, count: 64), "\(encoding) plane \(index)")
                    case .perSquare:
                        break
                    }
                }
            }
            // The current frame's per-square planes each vary somewhere (an
            // older frame's en-passant plane needs a target that many plies
            // back, which these positions need not hold).
            for (index, plane) in planes.enumerated() where plane.fill == .perSquare && index < 20 {
                XCTAssertTrue(varied[index], "\(encoding) plane \(index) \(plane.name) never varied by square")
            }
        }
    }
}
