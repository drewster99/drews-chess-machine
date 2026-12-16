import XCTest
@testable import DrewsChessMachine

/// A10's pairwise and cumulative ablations: the interaction arithmetic on
/// records the probe scorer builds, record identity per instrumented
/// network, nulls matched by site pair and method, and the evaluation half
/// (`NETWORK_INSIGHT_PLAN.md` V-A10, V-F4a's pair rules).
final class AblationPairTests: XCTestCase {
    /// A puzzle with at least three legal moves, its right move and one rival.
    private struct Fixture {
        let probe: TacticalProbe
        let right: ChessMove
        let rival: ChessMove
        let legalCount: Int
    }

    private func fixture() throws -> Fixture {
        let probe = try XCTUnwrap(LichessProbeData.set200.probes.first)
        let legal = MoveGenerator.legalMoves(for: probe.state)
        let right = try XCTUnwrap(probe.acceptable.first)
        let rival = try XCTUnwrap(legal.first { !probe.acceptable.contains($0) })
        XCTAssertGreaterThanOrEqual(legal.count, 3)
        return Fixture(probe: probe, right: right, rival: rival, legalCount: legal.count)
    }

    /// Logits: every legal move 0 but the right move (`right`) and the rival
    /// (`rival`); illegal moves far below.
    private func policy(_ f: Fixture, right: Float, rival: Float) -> [Float] {
        let player = f.probe.state.currentPlayer
        var logits = [Float](repeating: -30, count: ChessNetwork.policySize)
        for move in MoveGenerator.legalMoves(for: f.probe.state) {
            logits[PolicyEncoding.policyIndex(move, currentPlayer: player)] = 0
        }
        logits[PolicyEncoding.policyIndex(f.right, currentPlayer: player)] = right
        logits[PolicyEncoding.policyIndex(f.rival, currentPlayer: player)] = rival
        return logits
    }

    /// Records of the four arms (intact, A, B, A+B) over `rows` copies of the
    /// puzzle, row r's logits from `logits(r, keepA, keepB)`; arms take the
    /// intact pass's rival as their frozen reference.
    private func arms(_ f: Fixture, rows: Int, logits: (_ row: Int, _ a: Bool, _ b: Bool) -> (Float, Float))
        throws -> (intact: AblationPassRecord, a: AblationPassRecord, b: AblationPassRecord, ab: AblationPassRecord) {
        let probes = Array(repeating: f.probe, count: rows)
        func record(_ keepA: Bool, _ keepB: Bool, reference: AblationPassRecord?) throws -> AblationPassRecord {
            var record = AblationPassRecord(classes: 3)
            var all: [Float] = []
            for row in 0..<rows {
                let (r, v) = logits(row, keepA, keepB)
                all += policy(f, right: r, rival: v)
            }
            try record.append(probes: probes[...], policy: all,
                              valueProbs: Array(repeating: [Float(0.4), 0.3, 0.3], count: rows).flatMap { $0 },
                              frozenRivals: try reference.map { try XCTUnwrap($0.rival)[...] })
            return record
        }
        let intact = try record(true, true, reference: nil)
        return (intact, try record(false, true, reference: intact), try record(true, false, reference: intact),
                try record(false, false, reference: intact))
    }

    /// Protects: the NLL interaction of units on disjoint paths is the softmax's closed-form value, not zero.
    /// Fails if: the interaction is computed on solve bits, assumes disjoint ⇒ I = 0, or mixes up the arms' signs.
    func testDisjointUnitsInteractThroughTheSoftmaxDenominator() throws {
        let f = try fixture()
        let wa: Double = 2, wb: Double = 1.5
        let records = try arms(f, rows: 1) { _, keepA, keepB in (keepA ? Float(wa) : 0, keepB ? Float(wb) : 0) }
        let others = Double(f.legalCount - 2)
        func nll(_ z1: Double, _ z2: Double) -> Double { log(exp(z1) + exp(z2) + others) - z1 }
        let expected = nll(0, 0) - nll(0, wb) - nll(wa, 0) + nll(wa, wb)
        let computed = try AblationInteraction.perPuzzle(intact: records.intact, a: records.a, b: records.b, ab: records.ab,
                                                         rows: [0])
        XCTAssertGreaterThan(abs(expected), 0.01, "the fixture must have a non-zero softmax interaction")
        XCTAssertEqual(computed.nll[0], expected, accuracy: 1e-4)
        // The frozen margin (against the intact rival) is linear here: z1 − z2.
        XCTAssertEqual(computed.margin[0], 0, accuracy: 1e-5)
    }

    /// Protects: redundant (duplicate) units interact positively on the frozen margin and on NLL.
    /// Fails if: damage signs are flipped (margin damage = intact − arm) or the arms are swapped.
    func testDuplicateUnitsGiveAPositiveMarginInteraction() throws {
        let f = try fixture()
        // The right move's logit is 2·max(a, b): either unit alone carries it.
        let records = try arms(f, rows: 1) { _, keepA, keepB in ((keepA || keepB) ? 2 : 0, 1) }
        let computed = try AblationInteraction.perPuzzle(intact: records.intact, a: records.a, b: records.b, ab: records.ab,
                                                         rows: [0])
        XCTAssertEqual(computed.margin[0], 2, accuracy: 1e-5)
        XCTAssertGreaterThan(computed.nll[0], 0)
    }

    /// Protects: a puzzle where some arm's NLL sits at the probe's floor is left out of the NLL interaction (its stored
    /// NLL is clipped), and kept in the margin's (logits are not clipped).
    /// Fails if: clipped NLLs enter the interaction (A10 asks for the unbounded scale).
    func testFlooredNLLRowsAreLeftOutOfTheNLLInteraction() throws {
        let f = try fixture()
        // Row 0: ordinary. Row 1: removing both units drives the right move's probability under the floor.
        let records = try arms(f, rows: 2) { row, keepA, keepB in
            (row == 1 && !keepA && !keepB) ? (-40, 1) : ((keepA ? 1 : 0) + (keepB ? 1 : 0), 1)
        }
        XCTAssertEqual(records.ab.nll[1], AblationInteraction.nllFloor, "the fixture reaches the floor")
        let computed = try AblationInteraction.perPuzzle(intact: records.intact, a: records.a, b: records.b, ab: records.ab,
                                                         rows: [0, 1])
        XCTAssertEqual(computed.nll.count, 1)
        XCTAssertEqual(computed.margin.count, 2)
    }

    /// Protects: a pair's arms (A, B, A+B) all run on the one network of the pair's site set; curve arms on the
    /// curve's; an arm two pairs share on one network runs once.
    /// Fails if: an arm is planned on another network, or the single arms are reused across site sets.
    func testEveryPairArmRunsOnThePairsNetwork() throws {
        let pairs = [
            AblationPairPlan.Pair(a: "stem.ch001", b: "stem.ch002", method: "zero", kind: .correlated, siteSet: "stem",
                                  rawR: 0.5, residualR: 0.4),
            AblationPairPlan.Pair(a: "stem.ch001", b: "block0.state.ch003", method: "zero", kind: .unrelated,
                                  siteSet: "stem+block0.state", rawR: 0, residualR: 0),
            AblationPairPlan.Pair(a: "stem.ch001", b: "stem.ch009", method: "zero", kind: .null, siteSet: "stem",
                                  rawR: nil, residualR: nil),
        ]
        let plan = makePlan(pairs: pairs, curves: [
            .init(id: "top-zero", method: "zero", kind: .top, units: ["stem.ch001", "stem.ch002"], siteSet: "stem"),
        ])
        let arms = try AblationPairArms.arms(of: plan)
        XCTAssertEqual(Set(arms.keys), ["stem", "stem+block0.state"])
        XCTAssertEqual(arms["stem"]?.map(\.name), ["stem.ch001", "stem.ch002", "stem.ch001+stem.ch002", "stem.ch009",
                                                   "stem.ch001+stem.ch009", "top-zero.k1", "top-zero.k2"])
        XCTAssertEqual(arms["stem+block0.state"]?.map(\.name),
                       ["stem.ch001", "block0.state.ch003", "stem.ch001+block0.state.ch003"],
                       "the shared unit's single arm runs again on the two-site network")
    }

    /// Protects: an arm's record is keyed by its network's site set, apart from the map's single pass, and an
    /// intervention run folder is never read as a map.
    /// Fails if: pair records land in `passes/` under the map's name, or the map reader accepts a pair run.
    func testPairRecordsHaveTheirOwnIdentity() throws {
        let run = URL(fileURLWithPath: "/runs/pairs")
        let twoSite = AblationInterventionRun.networkFolder(run, kind: .pairs,
                                                            siteSet: AblationSiteSet([.blockState(block: 0), .stem]))
        XCTAssertEqual(twoSite.lastPathComponent, "stem+block0.state", "sites in build order")
        let pairArm = AblationInterventionRun.recordURL(twoSite, arm: "stem.ch001", label: "zero")
        let mapPass = AblationRunFolder.recordURL(run.appendingPathComponent("passes"), unit: "stem.ch001", method: .zero)
        XCTAssertNotEqual(pairArm, mapPass)
        XCTAssertEqual(pairArm.deletingLastPathComponent().deletingLastPathComponent().lastPathComponent, "pairs")
        let manifest: [String: Any] = [AblationInterventionRun.kindKey: "pairs", "schema": 2, "methods": ["zero"],
                                       "sites": [["id": "stem"]], "units": ["stem.ch001"]]
        XCTAssertThrowsError(try AblationRunFolder.StoredRun(manifest: manifest))
    }

    /// Protects: every chosen pair has nulls from its own site pair and method, and nulls never repeat a chosen pair.
    /// Fails if: nulls are drawn from all sites, from another method's units, or as many as all pairs instead of the
    /// site set's count.
    func testNullsAreMatchedBySitePairAndMethod() throws {
        var units: [AblationPairChoice.UnitInfo] = []
        for site in [AblationSiteID.stem, .blockState(block: 0), .blockMid(block: 1)] {
            for index in 0..<30 {
                units.append(.init(name: "\(site).ch" + String(format: "%03d", index), site: site, index: index,
                                   lost: (index * 7 + site.description.count) % 40, gained: index % 3, defined: true,
                                   residualDefined: true, space: .policy))
            }
        }
        let n = units.count
        var generator = SplitMix64(seed: 5)
        var residual = [Float](repeating: .nan, count: n * n)
        for a in 0..<n {
            for b in 0..<n where a != b {
                let value = a < b ? Float(Int(generator.next() % 2_001) - 1_000) / 1_000 : residual[b * n + a]
                residual[a * n + b] = value
            }
        }
        let chosen = try AblationPairChoice.choose(method: "zero", units: units, residual: residual, raw: residual, seed: 9)
        let real = chosen.pairs.filter { $0.kind != .null }
        let nulls = chosen.pairs.filter { $0.kind == .null }
        XCTAssertEqual(real.count, 100)
        let realBySet = Dictionary(grouping: real, by: \.siteSet).mapValues(\.count)
        let nullBySet = Dictionary(grouping: nulls, by: \.siteSet).mapValues(\.count)
        XCTAssertEqual(realBySet, nullBySet, "as many nulls per site set as chosen pairs there")
        let realNames = Set(real.map { "\($0.a)|\($0.b)" })
        XCTAssertTrue(nulls.allSatisfy { !realNames.contains("\($0.a)|\($0.b)") && $0.method == "zero" })
        XCTAssertEqual(chosen.curves.count, 1 + AblationPairChoice.randomCurves)
        if let top = chosen.curves.first {
            for random in chosen.curves.dropFirst() {
                XCTAssertEqual(random.siteSet, top.siteSet)
                XCTAssertTrue(Set(random.units).isDisjoint(with: top.units))
            }
        }
    }

    /// Protects: interactions are reported on the evaluation half only, and every chosen pair is reported beside its
    /// random-pair nulls.
    /// Fails if: the selection half's rows enter the means, or a chosen pair's null comparison is missing.
    func testInteractionsUseTheEvaluationHalfAndReportNulls() throws {
        let f = try fixture()
        // The split the pair run uses, on the bundled set's first 16 puzzles' IDs.
        let battery = try XCTUnwrap(ProbeModelCLI.batteries(for: .bundled(.set200)).first)
        let probes = Array(battery.testSet.probes.prefix(16))
        let ids = AblationPuzzleHalf.ids(of: probes, metadata: battery.puzzleMetadata)
        let evaluation = AblationPuzzleHalf.rows(of: .evaluation, ids: ids)
        let selection = Set(AblationPuzzleHalf.rows(of: .selection, ids: ids))
        XCTAssertFalse(evaluation.isEmpty)
        XCTAssertFalse(selection.isEmpty)
        XCTAssertEqual(evaluation.count + selection.count, probes.count)
        let rows = probes.count
        // Two runs differ only on the selection rows (a redundant pair, scaled 40× there in the second); what is
        // reported must not change.
        func make(selectionScale: Float, pairScale: Float) throws
            -> (AblationPassRecord, AblationPassRecord, AblationPassRecord, AblationPassRecord) {
            let r = try arms(f, rows: rows) { row, keepA, keepB in
                let scale = selection.contains(row) ? selectionScale : pairScale
                return ((keepA || keepB) ? 2 * scale : 0, 1)
            }
            return (r.intact, r.a, r.b, r.ab)
        }
        let plan = makePlan(pairs: [
            .init(a: "stem.ch001", b: "stem.ch002", method: "zero", kind: .correlated, siteSet: "stem", rawR: 0.2, residualR: 0.3),
            .init(a: "stem.ch003", b: "stem.ch004", method: "zero", kind: .null, siteSet: "stem", rawR: nil, residualR: nil),
        ], curves: [])
        func report(selectionScale: Float) throws -> AblationPairResults.Products {
            let chosen = try make(selectionScale: selectionScale, pairScale: 1)
            let null = try make(selectionScale: selectionScale, pairScale: 0.5)
            let records: [String: AblationPassRecord] = [
                "stem|stem.ch001.zero": chosen.1, "stem|stem.ch002.zero": chosen.2, "stem|stem.ch001+stem.ch002.zero": chosen.3,
                "stem|stem.ch003.zero": null.1, "stem|stem.ch004.zero": null.2, "stem|stem.ch003+stem.ch004.zero": null.3,
            ]
            // Every arm is measured against the chosen pair's intact pass (one network, one intact pass).
            return try AblationPairResults.make(plan: plan, intacts: ["stem": chosen.0], evaluationRows: evaluation,
                                                categories: Array(repeating: "c", count: rows)) { siteSet, arm, method in
                try XCTUnwrap(records["\(siteSet)|\(arm).\(method)"], "\(arm) \(method)")
            }
        }
        let products = try report(selectionScale: 1)
        let chosen = try XCTUnwrap(products.interactions.first { $0.kind == .correlated })
        let chosenArms = try make(selectionScale: 1, pairScale: 1)
        let perPuzzle = try AblationInteraction.perPuzzle(intact: chosenArms.0, a: chosenArms.1, b: chosenArms.2,
                                                           ab: chosenArms.3, rows: evaluation)
        XCTAssertEqual(try XCTUnwrap(chosen.nll).n, evaluation.count)
        XCTAssertEqual(try XCTUnwrap(chosen.nll).mean, perPuzzle.nll.reduce(0, +) / Double(evaluation.count), accuracy: 1e-12)
        XCTAssertEqual(chosen.evaluationPuzzles, evaluation.count)
        XCTAssertNotNil(chosen.nllAgainstNulls, "a chosen pair is reported beside its nulls")
        XCTAssertNil(products.interactions.first { $0.kind == .null }?.nllAgainstNulls)
        let changed = try report(selectionScale: 40)
        XCTAssertEqual(changed.interactions.map(\.nll), products.interactions.map(\.nll),
                       "selection-half rows never enter an interaction")
        XCTAssertEqual(changed.interactions.map(\.margin), products.interactions.map(\.margin))
    }

    /// Protects: a category under the 30-puzzle minimum shows its independence counts only (ST4).
    /// Fails if: rates are reported for a category of five intact-solved puzzles, or withheld from one of thirty-five.
    func testSmallCategoriesShowIndependenceCountsOnly() throws {
        let f = try fixture()
        let rows = 40
        // Intact solves every row (right 2 > rival 1); removing A or B (or both) loses it.
        let r = try arms(f, rows: rows) { _, keepA, keepB in ((keepA && keepB) ? 2 : 0, 1) }
        let categories = (0..<rows).map { $0 < 35 ? "big" : "small" }
        let result = AblationInteraction.independence(intact: r.intact, a: r.a, b: r.b, ab: r.ab, rows: Array(0..<rows),
                                                      categories: categories)
        let big = try XCTUnwrap(result.first { $0.category == "big" })
        let small = try XCTUnwrap(result.first { $0.category == "small" })
        XCTAssertEqual(big.intactSolved, 35)
        XCTAssertEqual(try XCTUnwrap(big.expectedLostRateAB), 1, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(big.observedLostRateAB), 1, accuracy: 1e-12)
        XCTAssertEqual(small.intactSolved, 5)
        XCTAssertEqual(small.lostAB, 5)
        XCTAssertNil(small.expectedLostRateAB)
        XCTAssertNil(small.observedLostRateAB)
        let encoded = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(small)) as? [String: Any])
        XCTAssertTrue(encoded["expectedLostRateAB"] is NSNull, "a withheld rate is written as null, not left out")
    }

    /// Protects: a pass's boards are concatenated exactly as `joined()` would (order, lengths, empty boards).
    /// Fails if: the copy skips a board, writes at the wrong offset, or reports the wrong count.
    func testBoardsConcatenateLikeJoined() {
        let boards: [[Float]] = [[1, 2, 3], [], [4], [5, 6], [Float](repeating: 7, count: 1_600)]
        for range in [0..<5, 1..<4, 2..<2, 4..<5] {
            XCTAssertEqual(AblationMapCLI.concatenated(boards[range]), Array(boards[range].joined()), "\(range)")
        }
    }

    /// Protects: a plan's mean arms run with the map's reference sample, the one the pairs' similarities were measured
    /// under; a schema-1 plan (no recorded sample) still reads.
    /// Fails if: a run with another sample's means passes, a zero-only plan demands a sample, the digest is lost in a
    /// round trip, or schema-1 plans stop decoding.
    func testMeanArmsMustUseTheMapsReferenceSample() throws {
        let meanPair = AblationPairPlan.Pair(a: "block0.state.ch001", b: "block0.state.ch002", method: "mean", kind: .correlated,
                                             siteSet: "block0.state", rawR: 0.5, residualR: 0.4)
        let zeroPair = AblationPairPlan.Pair(a: "block0.state.ch001", b: "block0.state.ch002", method: "zero", kind: .correlated,
                                             siteSet: "block0.state", rawR: 0.5, residualR: 0.4)
        let plan = makePlan(pairs: [meanPair], curves: [], mapReference: "aaaa")
        XCTAssertEqual(try plan.checkReferenceSample(runPositionsSHA256: "aaaa"), .matchesMap)
        XCTAssertThrowsError(try plan.checkReferenceSample(runPositionsSHA256: "bbbb"))
        XCTAssertThrowsError(try plan.checkReferenceSample(runPositionsSHA256: nil))
        XCTAssertEqual(try makePlan(pairs: [meanPair], curves: [], mapReference: nil).checkReferenceSample(runPositionsSHA256: "bbbb"),
                       .mapUnrecorded)
        XCTAssertEqual(try makePlan(pairs: [zeroPair], curves: [], mapReference: "aaaa").checkReferenceSample(runPositionsSHA256: nil),
                       .notNeeded)
        XCTAssertEqual(try AblationPairPlan.read(try plan.encoded()), plan)
        // Schema 1 (written before the field) reads with no map sample; schema 2 must state it, null or not.
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: try plan.encoded()) as? [String: Any])
        object["map_reference_positions_sha256"] = nil
        XCTAssertThrowsError(try AblationPairPlan.read(try JSONSerialization.data(withJSONObject: object)))
        object["schema"] = 1
        XCTAssertNil(try AblationPairPlan.read(try JSONSerialization.data(withJSONObject: object)).mapReferencePositionsSHA256)
    }

    private func makePlan(pairs: [AblationPairPlan.Pair], curves: [AblationPairPlan.Curve],
                          mapReference: String? = nil) -> AblationPairPlan {
        AblationPairPlan(schema: AblationPairPlan.currentSchema, mapRun: "/m", modelPath: "/m.safetensors",
                         modelFileSHA256: "x", setID: "s", setFingerprintSHA256: "f", puzzles: 4, split: AblationPuzzleHalf.rule,
                         seed: 1, similaritySHA256: [:], mapReferencePositionsSHA256: mapReference, pairs: pairs, curves: curves)
    }
}
