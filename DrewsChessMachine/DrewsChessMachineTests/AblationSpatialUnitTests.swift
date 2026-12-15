import XCTest
@testable import DrewsChessMachine

/// R6's spatial units (`AblationSpatialUnits`, `AblationSpatialCut`): their
/// squares against the encoder's own tensor, their passes against oracles
/// built without them, the selection grammar, the side-to-move breakdown, the
/// run kind a resume checks, and the board view's frames
/// (`NETWORK_INSIGHT_PLAN.md` V-R6).
final class AblationSpatialUnitTests: XCTestCase {
    private typealias F = AblationInterventionFixtures

    /// Every site of the fixture network, built (never run).
    private func catalogSites(_ arch: NetworkArchitecture = F.architecture) throws -> [AblationSite] {
        try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad, ablationSites: true).ablationSites
    }

    private func spatialUnit(_ name: String, in units: [AblationMapCLI.Unit]) throws -> AblationMapCLI.Unit {
        try XCTUnwrap(units.first { $0.name == name }, "no unit \(name)")
    }

    /// Protects: a named square is the square the encoder writes for the mover's frame, for both sides to move — the
    /// unit's squares are read against `BoardEncoder`'s actual tensor, never a second formula.
    /// Fails if: units are named in absolute ranks (Black's pieces land on the wrong unit), files are mirrored for
    /// Black, or the rank's tensor row is not 8 − m.
    func testNamedSquaresAreTheEncodersSquaresForBothSidesToMove() throws {
        try F.requireMetal()
        let units = AblationSpatialUnits.units(of: try catalogSites())
        let encoding = F.architecture.inputEncoding
        let pieces = encoding.planes.indices.filter { encoding.planes[$0].name.hasPrefix("My ") || encoding.planes[$0].name.hasPrefix("Opp ") }
            .filter { encoding.planes[$0].fill == .perSquare && !encoding.planes[$0].name.contains("Castle") }
        XCTAssertEqual(pieces.count, 12, "the fixture's piece planes")
        let myKing = try XCTUnwrap(encoding.planes.firstIndex { $0.name == "My King" })
        // An asymmetric position (a white rook on a1, kings on e1 and e8, a black rook on h8): an encoder that
        // stopped flipping for Black would move the occupied squares, not just swap equal ranks.
        for fen in ["4k2r/8/8/8/8/8/8/R3K3 w - - 0 1", "4k2r/8/8/8/8/8/8/R3K3 b - - 0 1"] {
            let state = try FENParser.parse(fen)
            let planes = BoardEncoder.encode(state, encoding: encoding)
            let occupied = Set((0..<64).filter { square in pieces.contains { planes[$0 * 64 + square] != 0 } })
            var expected = Set<Int>()
            for row in 0..<8 {
                for col in 0..<8 where state.board[row * 8 + col] != nil {
                    // The mover's rank as the test reads it: White's rank is 8 − row, Black's row + 1.
                    let moverRank = state.currentPlayer == .white ? 8 - row : row + 1
                    let name = "input.sq\(AblationSpatialCut.fileLetters[col])\(moverRank)"
                    let unit = try spatialUnit(name, in: units)
                    let squares = try XCTUnwrap(unit.spatial).encoderSquares
                    XCTAssertEqual(squares.count, 1)
                    expected.formUnion(squares)
                }
            }
            XCTAssertEqual(expected, occupied, fen)
            // The mover's own king is always on its back rank, file e: unit sqe1, on the "My King" plane.
            let kingSquare = try XCTUnwrap(try spatialUnit("input.sqe1", in: units).spatial).encoderSquares[0]
            XCTAssertEqual(planes[myKing * 64 + kingSquare], 1, fen)
        }
        // The mover's back rank is tensor row 7 for both sides: sqe1 is (7, 4).
        XCTAssertEqual(try XCTUnwrap(try spatialUnit("stem.sqe1", in: units).spatial).encoderSquares, [7 * 8 + 4])
        XCTAssertEqual(try XCTUnwrap(try spatialUnit("stem.rank1", in: units).spatial).encoderSquares, Array(56..<64))
        XCTAssertEqual(try XCTUnwrap(try spatialUnit("stem.filea", in: units).spatial).encoderSquares, (0..<8).map { $0 * 8 })
    }

    /// Protects: on a Black-to-move position the input site's `rank1` is the mover's back rank (tensor row 7), and
    /// only per-square planes are cut there; the spatial network's intact pass equals production.
    /// Fails if: `rank1` cuts White's absolute rank 1 (row 0 for Black), a broadcast plane is cut (production on the
    /// hand-edited planes differs), or the spatial select changes the network with every square kept.
    func testInputRank1EqualsZeroingTheMoversBackRankByHandForBlackToMove() async throws {
        try F.requireMetal()
        let arch = F.architecture
        let seeded = try await F.seededWeights(arch)
        let state = try FENParser.parse("r3k2r/ppp2ppp/8/3pP3/8/8/PPP2PPP/R3K2R b KQkq - 0 9")
        let board = BoardEncoder.encode(state, encoding: arch.inputEncoding)
        let boards = (planes: board, count: 1)
        let network = try await F.network(arch, weights: seeded.weights, sites: ["input"], intervention: .spatialSelect)
        let site = try XCTUnwrap(network.ablationSites.first { $0.id == .inputPlanes })
        let unit = try spatialUnit("input.rank1", in: AblationSpatialUnits.units(of: network.ablationSites))
        let feed = try AblationMapCLI.passFeed(for: unit, method: .zero, site: site, means: nil, encoding: arch.inputEncoding)
        var edited = board
        for (plane, spec) in arch.inputEncoding.planes.enumerated() where spec.fill == .perSquare {
            for col in 0..<8 { edited[plane * 64 + 7 * 8 + col] = 0 }
        }
        XCTAssertNotEqual(edited, board, "Black's back rank holds pieces in the fixture")
        let masked = try await F.pass(network, boards, [.inputPlanes: feed])
        let oracle = try await F.production(arch, weights: seeded.weights, boards: (edited, 1))
        XCTAssertLessThanOrEqual(F.maxAbsDifference(masked.policy, oracle.policy), 1e-5)
        XCTAssertLessThanOrEqual(F.maxAbsDifference(masked.valueProbs, oracle.probs), 1e-6)
        // The intact check: every square kept equals production.
        let intact = try await F.pass(network, boards, [:])
        let production = try await F.production(arch, weights: seeded.weights, boards: boards)
        XCTAssertLessThanOrEqual(F.maxAbsDifference(intact.policy, production.policy), 1e-6)
        XCTAssertLessThanOrEqual(F.maxAbsDifference(intact.valueProbs, production.probs), 1e-6)
    }

    /// Protects: cuts compose to what they cut — a channel's 8 ranks are the channel unit, 8 ranks, 8 files and 64
    /// squares are the whole site, and a hidden site's `rank1` keep is row 7 of every channel.
    /// Fails if: a rank or file misses or repeats a square, a channel cut lands on another channel, or the
    /// all-channel keep skips a channel.
    func testAllRanksTogetherEqualTheWholeChannelUnit() async throws {
        try F.requireMetal()
        let arch = F.architecture
        let seeded = try await F.seededWeights(arch)
        let boards = try F.boards(arch)
        let siteID = AblationSiteID.blockState(block: 0)
        let spatialNetwork = try await F.network(arch, weights: seeded.weights, sites: [siteID.description], intervention: .spatialSelect)
        let channelNetwork = try await F.network(arch, weights: seeded.weights, sites: [siteID.description], intervention: .channelSelect)
        let spatialSite = try XCTUnwrap(spatialNetwork.ablationSites.first { $0.id == siteID })
        let channelSite = try XCTUnwrap(channelNetwork.ablationSites.first { $0.id == siteID })
        let units = AblationSpatialUnits.units(of: spatialNetwork.ablationSites)
        let ranks = try (1...8).map { try spatialUnit("block0.state.ch003.rank\($0)", in: units) }
        let spatialKeep = try AblationSpatialUnits.keep(removing: ranks, site: spatialSite, encoding: arch.inputEncoding)
        let zeros = [Float](repeating: 0, count: spatialSite.fillElementCount)
        let channelUnit = try XCTUnwrap(AblationMapCLI.allUnits(of: channelNetwork.ablationSites).first { $0.name == "block0.state.ch003" })
        let channelFeed = try AblationMapCLI.feed(for: channelUnit, method: .zero, site: channelSite, means: nil)
        let a = try await F.pass(spatialNetwork, boards, [siteID: .init(keep: spatialKeep, fill: zeros)])
        let b = try await F.pass(channelNetwork, boards, [siteID: channelFeed])
        XCTAssertEqual(a.policy.map(\.bitPattern), b.policy.map(\.bitPattern))
        XCTAssertEqual(a.valueProbs.map(\.bitPattern), b.valueProbs.map(\.bitPattern))

        func keep(_ names: [String]) throws -> [Float] {
            try AblationSpatialUnits.keep(removing: names.map { try spatialUnit($0, in: units) }, site: spatialSite,
                                          encoding: arch.inputEncoding)
        }
        let everything = [Float](repeating: 0, count: spatialSite.keepElementCount)
        XCTAssertEqual(try keep((1...8).map { "block0.state.rank\($0)" }), everything)
        XCTAssertEqual(try keep(AblationSpatialCut.fileLetters.map { "block0.state.file\($0)" }), everything)
        XCTAssertEqual(try keep(AblationSpatialCut.fileLetters.flatMap { f in (1...8).map { "block0.state.sq\(f)\($0)" } }),
                       everything)
        let rank1 = try keep(["block0.state.rank1"])
        for channel in 0..<spatialSite.unitCount {
            for square in 0..<64 {
                XCTAssertEqual(rank1[channel * 64 + square], square / 8 == 7 ? 0 : 1, "channel \(channel) square \(square)")
            }
        }
    }

    /// Protects: spatial units exist only where a spatial keep can act: channel-layout sites that take the spatial
    /// select; never hidden units, weight-masked Engram sites or a whole-SE bypass; channel cuts only on `ch` sites.
    /// Fails if: value.fc1 / an SE fc1 / Engram rows or contribution offer ranks, the input site offers per-plane cuts,
    /// or a keep is built on a channel-select site.
    func testHiddenUnitAndWeightMaskedSitesOfferNoSpatialUnits() throws {
        try F.requireMetal()
        var arch = F.architecture
        arch.engram = EngramConfiguration(branches: [
            AblationSitesTests.engramBranch(name: "engram1", insertion: .afterBlock(index: 0), gate: .keyValueDot, seed: 5),
        ])
        try arch.validate()
        let sites = try catalogSites(arch)
        let units = AblationSpatialUnits.units(of: sites)
        let spatialSites = Set(units.map(\.site))
        for site in sites {
            let takes = site.layout == .channels && site.id.interventionRefusal(.spatialSelect) == nil
            XCTAssertEqual(spatialSites.contains(site.id), takes, "\(site.id)")
            let count = units.filter { $0.site == site.id }.count
            if takes {
                let perChannel = site.id.unitPrefix == "ch" && site.id != .inputPlanes ? 16 * site.unitCount : 0
                XCTAssertEqual(count, 80 + perChannel, "\(site.id)")
            }
        }
        XCTAssertFalse(spatialSites.contains(.valueFC1))
        XCTAssertFalse(spatialSites.contains(.engramRows(branch: "engram1", position: 0)))
        XCTAssertFalse(spatialSites.contains(.engramContribution(branch: "engram1", position: 0)))
        XCTAssertTrue(spatialSites.contains(.engramGate(branch: "engram1", position: 0)), "the gate is a [B,1,8,8] select")
        XCTAssertFalse(units.contains { $0.site == .inputPlanes && $0.spatial?.channel != nil })
        let channelSite = try XCTUnwrap(sites.first { $0.id == .stem })
        XCTAssertThrowsError(try AblationSpatialUnits.keep(removing: [try spatialUnit("stem.rank1", in: units)],
                                                           site: channelSite, encoding: arch.inputEncoding))
    }

    /// Protects: spatial units are named only by spatial items, a run holds one kind, and patterns stay inside a
    /// component.
    /// Fails if: `stem.*` or a level keyword pulls in spatial units, `spatial` includes channel cuts, a mixed
    /// selection is accepted, a channel unit's name reads as a spatial item, or `*` crosses a dot.
    func testSelectionGrammarKeepsTheTwoKindsApart() throws {
        try F.requireMetal()
        let sites = try catalogSites()
        let every = AblationMapCLI.everyUnit(of: sites)
        func names(_ items: [String]) throws -> [String] { try AblationMapCLI.selectUnits(items, from: every).map(\.name) }
        XCTAssertEqual(try names(["stem.*"]).count, 16)
        XCTAssertFalse(try names(["channels"]).contains { $0.contains("rank") })
        let spatialSites = sites.filter { $0.layout == .channels && $0.id.interventionRefusal(.spatialSelect) == nil }.count
        XCTAssertEqual(try names(["spatial"]).count, 80 * spatialSites)
        XCTAssertEqual(try names(["block0.state.rank*"]), (1...8).map { "block0.state.rank\($0)" })
        XCTAssertEqual(try names(["block0.state.sqe*"]), (1...8).map { "block0.state.sqe\($0)" })
        XCTAssertEqual(try names(["block0.state.ch*.rank1"]).count, 16)
        XCTAssertEqual(try names(["-block0.state.sq*"]).count, 80 * spatialSites - 64, "a spatial removal starts from `spatial`")
        XCTAssertThrowsError(try names(["block0.state.rank1", "stem.ch001"])) { error in
            XCTAssertTrue(error.localizedDescription.contains("mixes"), error.localizedDescription)
        }
        XCTAssertThrowsError(try names(["block0.state.rank9"]))
        XCTAssertTrue(try names(["block0.*.rank1"]).allSatisfy { $0.hasPrefix("block0.") && $0.split(separator: ".").count == 3 })
        for unit in AblationMapCLI.allUnits(of: sites) {
            XCTAssertFalse(AblationSpatialUnits.isSpatialItem(unit.name), unit.name)
        }
    }

    /// Protects: every pass is split by side to move, each puzzle in exactly one side cell, and a puzzle without a
    /// position in none.
    /// Fails if: the side cells are missing, a puzzle lands in both, or the counts do not add up to the set.
    func testSummaryCellsSplitBySideToMove() throws {
        let sides: [PieceColor] = [.white, .black, .black, .white, .black]
        let puzzles = (0..<60).map { AblationSummary.Puzzle(category: "fork", rating: 1500, tags: [], sideToMove: sides[$0 % 5]) }
        let probe = try XCTUnwrap(LichessProbeData.set200.probes.first)
        func record(_ solved: [UInt8]) throws -> AblationPassRecord {
            var record = AblationPassRecord(classes: 3)
            for value in solved {
                try record.append(ProbeResult(
                    probe: probe, topMoves: [], expectedRank: value == 1 ? 1 : 3, expectedProb: value == 1 ? 0.6 : 0.05,
                    legalCount: 20, legalEntropyNats: 1, uniformLegalEntropy: 3, illegalMass: 0,
                    valueWDL: (0.5, 0.3, 0.2), verdict: value == 1 ? .correctAndConfident : .wrong))
            }
            return record
        }
        let intact = try record((0..<60).map { _ in 1 })
        let ablated = try record((0..<60).map { sides[$0 % 5] == .black ? 0 : 1 })
        let result = AblationSummary.summarize(puzzles: puzzles, intact: intact, ablated: ablated, seed: 1)
        let cells = result.cells.filter { $0.kind == AblationSummary.Kind.sideToMove }
        XCTAssertEqual(Set(cells.map(\.key)), ["white", "black"])
        XCTAssertEqual(cells.map(\.puzzles).reduce(0, +), 60)
        XCTAssertEqual(cells.first { $0.key == "black" }?.lost, 36)
        XCTAssertEqual(cells.first { $0.key == "white" }?.lost, 0)
        let unknown = AblationSummary.summarize(puzzles: (0..<60).map { _ in AblationSummary.Puzzle(category: "fork", rating: 1500, tags: []) },
                                                intact: intact, ablated: ablated, seed: 1)
        XCTAssertFalse(unknown.cells.contains { $0.kind == AblationSummary.Kind.sideToMove })
    }

    /// Protects: the puzzle filter's side-to-move groups are the stored `side_to_move` cells' puzzles (ST5: the
    /// filter recount equals the stored cell's counts and p).
    /// Fails if: the filter has no side membership (a side theme keeps no puzzle), reads the side from anything but
    /// the puzzle's position, or counts it differently from the summary.
    func testTheFilterSplitsBySideToMoveAsTheStoredCellsDo() throws {
        let count = 120
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("spatial-filter-\(UUID().uuidString)")
        let passes = url.appendingPathComponent("passes")
        try FileManager.default.createDirectory(at: passes, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        let side: (Int) -> PieceColor = { $0 % 3 == 0 ? .black : .white }
        let puzzles = (0..<count).map { i in
            AblationRunFolder.IndexedPuzzle(index: i, id: "p\(i)", name: "puzzle \(i)",
                                            fen: "8/8/8/8/8/8/8/K6k \(side(i) == .white ? "w" : "b") - - 0 1",
                                            accepted: ["a1a2"], rating: 1500, category: "lichessFork", tags: [])
        }
        let breakdown = puzzles.map { AblationSummary.Puzzle(category: $0.category, rating: $0.rating, tags: $0.tags) }
        let manifest: [String: Any] = [
            "schema": 2, "methods": ["zero"], "sites": [["id": "stem", "units": 1]], "units": ["stem.ch000"],
            "set": ["id": "fixture", "fingerprint_sha256": "set", "puzzles": count,
                    "breakdown_fingerprint_sha256": AblationRunFolder.breakdownFingerprint(breakdown)]]
        try JSONSerialization.data(withJSONObject: manifest).write(to: url.appendingPathComponent("manifest.json"))
        let index: [String: Any] = [
            "schema": 1, "set_id": "fixture", "set_fingerprint_sha256": "set", "breakdown_fingerprint_sha256": "b",
            "puzzles": try puzzles.map { try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode($0))) }]
        try JSONSerialization.data(withJSONObject: index).write(to: AblationRunFolder.puzzlesURL(url))
        let probe = try XCTUnwrap(LichessProbeData.set200.probes.first)
        func record(_ solved: (Int) -> Bool) throws -> AblationPassRecord {
            var record = AblationPassRecord(classes: 3)
            for i in 0..<count {
                try record.append(ProbeResult(
                    probe: probe, topMoves: [], expectedRank: solved(i) ? 1 : 3, expectedProb: solved(i) ? 0.6 : 0.05,
                    legalCount: 20, legalEntropyNats: 1, uniformLegalEntropy: 3, illegalMass: 0,
                    valueWDL: (0.5, 0.3, 0.2), verdict: solved(i) ? .correctAndConfident : .wrong))
            }
            return record
        }
        let intact = try record { $0 % 2 == 0 || $0 % 5 == 0 }
        let ablated = try record { $0 % 4 == 0 || $0 % 7 == 0 }
        try intact.encoded().write(to: passes.appendingPathComponent("intact.stem.bin"))
        try ablated.encoded().write(to: passes.appendingPathComponent("stem.ch000.zero.bin"))
        let built = try AblationRunIndex.build(passesURL: passes, puzzles: count, setFingerprintSHA256: "set", notes: [], previous: nil)
        try built.index.publish(runFolder: url, previousIdentity: nil)

        let filterIndex = try AblationFilterIndex.load(runFolder: url)
        let summaryPuzzles = (0..<count).map { i in
            AblationSummary.Puzzle(category: "lichessFork", rating: 1500, tags: [], sideToMove: side(i))
        }
        let stored = AblationSummary.summarize(puzzles: summaryPuzzles, intact: intact, ablated: ablated, seed: 9)
        let pass = AblationFilterPass(passID: "stem.ch000.zero", unit: "stem.ch000", site: "stem", index: 0)
        for key in ["white", "black"] {
            let theme = AblationTheme(kind: AblationSummary.Kind.sideToMove, key: key)
            let result = try filterIndex.compute(AblationPuzzleFilter(themes: [theme], match: .any, rating: .full), method: "zero",
                                                 passes: [pass])
            let unit = try XCTUnwrap(result.units.first)
            let cell = try XCTUnwrap(stored.cells.first { $0.kind == theme.kind && $0.key == key })
            XCTAssertEqual(unit.puzzles, cell.puzzles, key)
            XCTAssertEqual(unit.lost, cell.lost, key)
            XCTAssertEqual(unit.gained, cell.gained, key)
            XCTAssertEqual(unit.statistics?.mcnemarP, cell.mcnemarP, key)
        }
        XCTAssertEqual(stored.cells.first { $0.key == "black" }?.puzzles, 40)
    }

    /// Protects: a run's kind and chunk are read back for a resume and a replay, a run made before them is a channel
    /// map at the map's fixed chunk, and only chunks the writer allows are read.
    /// Fails if: an absent `intervention` reads as anything but channel_select, an intervention run's kind (affine)
    /// reads as a map, a chunk above 8,192, a Bool or a missing chunk beside an intervention is accepted.
    func testTheStoredRunRecordsItsKindAndChunk() throws {
        let base: [String: Any] = ["schema": AblationRunFolder.currentSchema, "methods": ["zero"], "sites": [["id": "stem", "units": 16]],
                                   "units": ["stem.ch001"]]
        XCTAssertEqual(try AblationRunFolder.StoredRun(manifest: base).intervention, .channelSelect)
        XCTAssertEqual(try AblationRunFolder.StoredRun(manifest: base).chunkPositions, AblationMapCLI.chunkPositions)
        var spatial = base
        spatial["units"] = ["stem.rank1"]
        spatial["intervention"] = "spatial_select"
        spatial["chunk_positions"] = 512
        let run = try AblationRunFolder.StoredRun(manifest: spatial)
        XCTAssertEqual(run.intervention, .spatialSelect)
        XCTAssertEqual(run.chunkPositions, 512)
        var affine = base
        affine["intervention"] = "affine"
        XCTAssertThrowsError(try AblationRunFolder.StoredRun(manifest: affine))
        for bad: Any in [0, 90_378, true, 512.5] {
            var badChunk = base
            badChunk["chunk_positions"] = bad
            XCTAssertThrowsError(try AblationRunFolder.StoredRun(manifest: badChunk), "\(bad)")
        }
        XCTAssertEqual(try AblationRunFolder.StoredRun(manifest: base).meansChunkPositions, AblationMapCLI.referenceChunkPositions)
        var meansChunk = spatial
        meansChunk["means_chunk_positions"] = 512
        XCTAssertEqual(try AblationRunFolder.StoredRun(manifest: meansChunk).meansChunkPositions, 512)
        meansChunk["means_chunk_positions"] = 4_096
        XCTAssertThrowsError(try AblationRunFolder.StoredRun(manifest: meansChunk), "above the map's site-sum chunk")
        var unstated = spatial
        unstated["chunk_positions"] = nil
        XCTAssertThrowsError(try AblationRunFolder.StoredRun(manifest: unstated), "an intervention without its chunk")
    }

    /// Protects: a stored run's units are read only as units of its own kind, so a summary rebuild or a similarity
    /// never reads a spatial record as a channel map's (or the reverse).
    /// Fails if: a channel-select run listing a spatial unit (or a spatial run listing a channel unit) is accepted.
    func testRecordedPassesRefuseAUnitOfTheOtherKind() throws {
        try F.requireMetal()
        let every = AblationMapCLI.everyUnit(of: try catalogSites())
        let passes = FileManager.default.temporaryDirectory.appendingPathComponent("spatial-kind-\(UUID().uuidString)")
        for (intervention, unit) in [(nil, "stem.rank1"), ("spatial_select", "stem.ch001")] as [(String?, String)] {
            var manifest: [String: Any] = ["schema": AblationRunFolder.currentSchema, "methods": ["zero"],
                                           "sites": [["id": "stem", "units": 16]], "units": [unit]]
            if let intervention {
                manifest["intervention"] = intervention
                manifest["chunk_positions"] = 8_192
            }
            let run = try AblationRunFolder.StoredRun(manifest: manifest)
            XCTAssertThrowsError(try AblationRunFolder.recordedPasses(of: run, all: every, passesURL: passes, rows: 10, classes: 3)) { error in
                XCTAssertTrue(error.localizedDescription.contains(unit), error.localizedDescription)
            }
        }
    }

    /// Protects: the exact name of a channel unit, group or whole site wins over the spatial grammar.
    /// Fails if: an Engram branch named `rank1` (its whole-branch unit `engram.rank1`) is read as a spatial item and
    /// refused, or its removal starts from the spatial units.
    func testAnExactChannelNameWinsOverTheSpatialGrammar() throws {
        try F.requireMetal()
        var arch = F.architecture
        arch.engram = EngramConfiguration(branches: [
            AblationSitesTests.engramBranch(name: "rank1", insertion: .afterBlock(index: 0), gate: .keyValueDot, seed: 5),
        ])
        try arch.validate()
        let every = AblationMapCLI.everyUnit(of: try catalogSites(arch))
        XCTAssertEqual(try AblationMapCLI.selectUnits(["engram.rank1"], from: every).map(\.name), ["engram.rank1"])
        let removed = try AblationMapCLI.selectUnits(["-engram.rank1"], from: every)
        XCTAssertFalse(removed.contains { $0.isSpatial })
        XCTAssertFalse(removed.contains { $0.name == "engram.rank1" })
        XCTAssertEqual(try AblationMapCLI.selectUnits(["engram.rank1.gate.rank1"], from: every).map(\.name), ["engram.rank1.gate.rank1"])
    }

    /// Protects: `units.jsonl`'s cut round-trips and refuses what no cut is.
    /// Fails if: a rank, file or square is written in another frame or letter, or an out-of-range value decodes.
    func testTheCutRoundTripsAndRefusesBadValues() throws {
        for cut in [AblationSpatialCut(squares: .rank(1), channel: nil), AblationSpatialCut(squares: .file(7), channel: 3),
                    AblationSpatialCut(squares: .square(file: 4, rank: 8), channel: nil)] {
            XCTAssertEqual(try JSONDecoder().decode(AblationSpatialCut.self, from: JSONEncoder().encode(cut)), cut)
        }
        let square = try JSONSerialization.jsonObject(with: JSONEncoder().encode(AblationSpatialCut(squares: .square(file: 4, rank: 1), channel: nil)))
        XCTAssertEqual((square as? [String: Any])?["file"] as? String, "e")
        for bad in [#"{"cut":"rank","rank":9}"#, #"{"cut":"file","file":"i"}"#, #"{"cut":"diagonal"}"#,
                    #"{"cut":"rank","rank":1,"channel":-1}"#] {
            XCTAssertThrowsError(try JSONDecoder().decode(AblationSpatialCut.self, from: Data(bad.utf8)), bad)
        }
    }

    /// Protects: the board view places each pass on the squares it cut, flipping ranks only for Black when split by
    /// side, shows the side's own cell, leaves a small side cell uncolored (ST4) and keeps one channel's cuts on
    /// their own boards.
    /// Fails if: Black's mover rank 1 is drawn at the bottom (absolute rank 1) in the Black frame, the mover frame is
    /// flipped, the split frames show the overall change instead of the side cell, a cell under 30 puzzles gets a
    /// rate (and sets the color scale), a channel cut is dropped or drawn on the every-channel board, or the
    /// site's unit list (Map strips, theme grids) leaves spatial units out.
    func testTheBoardViewFlipsOnlyBlacksRanks() throws {
        func line(_ name: String, _ cut: String, deltaSolved: Int, whiteDelta: Double, blackDelta: Double,
                  blackPuzzles: Int = 50) -> (String, String) {
            let unit = """
            {"unit":"stem.\(name)","site":"stem","index":null,"members":null,"method":"zero","puzzles":100,"intactSolved":50,\
            "solved":\(50 + deltaSolved),"lost":0,"gained":0,"mcnemarP":1,"meanDeltaNLL":0,"meanDeltaNLLInterval":{"low":0,"high":0},\
            "deltaPElo":null,"deltaPEloInterval":null,"value":{"meanDelta":0,"meanAbsoluteDelta":0,"wilcoxonP":1},"cells":[],\
            "specialists":[],"spatial":\(cut)}
            """
            func cell(_ key: String, _ delta: Double, _ puzzles: Int) -> String {
                #"{"kind":"side_to_move","key":"\#(key)","puzzles":\#(puzzles),"intactSolved":25,"solved":25,"lost":0,"gained":0,"#
                    + #""deltaSolveRate":\#(delta),"mcnemarP":1,"meanDeltaNLL":0,"small":\#(puzzles < 30),"q":1,"flagged":false}"#
            }
            let breakdown = #"{"unit":"stem.\#(name)","method":"zero","cells":[\#(cell("white", whiteDelta, 50)),"#
                + #"\#(cell("black", blackDelta, blackPuzzles))],"contrasts":[]}"#
            return (unit, breakdown)
        }
        let lines = [line("rank1", #"{"cut":"rank","rank":1,"channel":null}"#, deltaSolved: -10, whiteDelta: -0.02, blackDelta: -0.18),
                     line("rank8", #"{"cut":"rank","rank":8,"channel":null}"#, deltaSolved: 3, whiteDelta: 0.01, blackDelta: 0.05),
                     line("rank2", #"{"cut":"rank","rank":2,"channel":null}"#, deltaSolved: 0, whiteDelta: 0, blackDelta: -1,
                          blackPuzzles: 1),
                     line("ch003.rank1", #"{"cut":"rank","rank":1,"channel":3}"#, deltaSolved: -1, whiteDelta: 0, blackDelta: 0)]
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("spatial-board-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: folder) }
        let manifest = #"{"model_id":"m","model_path":"/x","architecture":"a","build":1,"set":{"id":"s","puzzles":100},"#
            + #""sites":[{"id":"stem","units":16}],"methods":["zero"]}"#
        try Data(manifest.utf8).write(to: folder.appendingPathComponent("manifest.json"))
        try Data(lines.map(\.0).joined(separator: "\n").utf8).write(to: folder.appendingPathComponent("units.jsonl"))
        try Data(lines.map(\.1).joined(separator: "\n").utf8).write(to: folder.appendingPathComponent("breakdowns.jsonl"))
        let run = try AblationRun.load(folder: folder)
        func rankBoard(_ frame: AblationBoardFrame) throws -> [AblationBoardHeat.Square] {
            let heat = AblationBoardHeat.make(run: run, method: "zero", frame: frame)
            return try XCTUnwrap(heat.groups.first?.boards.first { $0.kind == .ranks }).squares
        }
        // Display row 7 is the bottom row.
        let mover = try rankBoard(.mover)
        XCTAssertEqual(mover[7 * 8].passID, "stem.rank1.zero")
        XCTAssertEqual(try XCTUnwrap(mover[7 * 8].delta), -0.10, accuracy: 1e-12)
        let white = try rankBoard(.whiteToMove)
        XCTAssertEqual(white[7 * 8].passID, "stem.rank1.zero")
        XCTAssertEqual(try XCTUnwrap(white[7 * 8].delta), -0.02, accuracy: 1e-12)
        let black = try rankBoard(.blackToMove)
        XCTAssertEqual(black[0].passID, "stem.rank1.zero", "Black's back rank is absolute rank 8, the top row")
        XCTAssertEqual(try XCTUnwrap(black[0].delta), -0.18, accuracy: 1e-12)
        XCTAssertEqual(black[7 * 8].passID, "stem.rank8.zero")
        XCTAssertNil(black[3 * 8].passID, "an unmapped rank is empty")
        XCTAssertEqual(black[1 * 8].passID, "stem.rank2.zero")
        XCTAssertNil(black[1 * 8].delta, "one puzzle of the side: counts only")
        XCTAssertEqual(AblationBoardHeat.make(run: run, method: "zero", frame: .blackToMove).fullScale, 0.18, accuracy: 1e-12,
                       "the small cell's −100% sets no scale")
        let groups = AblationBoardHeat.make(run: run, method: "zero", frame: .mover).groups
        XCTAssertEqual(groups.map(\.id), ["stem", "stem.ch003"])
        XCTAssertEqual(groups.last?.boards.map(\.kind), [.ranks], "a channel's rank cuts only")
        XCTAssertEqual(groups.last?.boards.first?.squares[7 * 8].passID, "stem.ch003.rank1.zero")
        // The Map tab's strips and the theme grids list a spatial site's units in run order.
        XCTAssertEqual(run.unitPasses(site: "stem", method: "zero").map(\.unit),
                       ["stem.rank1", "stem.rank8", "stem.rank2", "stem.ch003.rank1"])
    }
}
