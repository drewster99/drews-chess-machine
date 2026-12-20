import XCTest
@testable import DrewsChessMachine

/// A10's cost-matched nulls (`AblationPairChoice.costMatchedNulls`, phase 4
/// decision 18): per chosen pair, random pairs of the same two sites and
/// method whose units' single-unit costs on the selection half lie within the
/// tolerance of the chosen units', drawn from a named seeded stream; the plan
/// schema that carries them (schema 3, older plans still read); and the pair
/// run's comparison of each chosen pair with both null kinds. CPU only.
final class AblationCostMatchedNullTests: XCTestCase {

    private static let tolerance = AblationPairChoice.CostTolerance(relative: 0.25, minimumPuzzles: 10)

    // MARK: - The matching rule

    /// Protects: the band is |candidate − chosen| ≤ max(relative·|chosen|, floor), both ends inclusive, on the cost
    /// the choice ranks by (negative costs included).
    /// Fails if: an end is exclusive, the floor is ignored for small costs, or the band uses the signed cost.
    func testTheToleranceBandIsInclusiveAndFloored() {
        let band = Self.tolerance
        XCTAssertTrue(band.admits(candidateCost: 125, chosenCost: 100))
        XCTAssertTrue(band.admits(candidateCost: 75, chosenCost: 100))
        XCTAssertFalse(band.admits(candidateCost: 126, chosenCost: 100))
        XCTAssertFalse(band.admits(candidateCost: 74, chosenCost: 100))
        XCTAssertTrue(band.admits(candidateCost: 10, chosenCost: 0), "the floor holds for a cost of zero")
        XCTAssertFalse(band.admits(candidateCost: 11, chosenCost: 0))
        XCTAssertTrue(band.admits(candidateCost: -125, chosenCost: -100))
        XCTAssertFalse(band.admits(candidateCost: -126, chosenCost: -100))
    }

    /// Two sites (stem, block0.state) of `count` pairable units each; unit i of a site costs `costs(site, i)`.
    private func makeUnits(count: Int, costs: (AblationSiteID, Int) -> Int) -> [AblationPairChoice.UnitInfo] {
        var out: [AblationPairChoice.UnitInfo] = []
        for site in [AblationSiteID.stem, .blockState(block: 0)] {
            for index in 0..<count {
                out.append(.init(name: "\(site).ch" + String(format: "%03d", index), site: site, index: index,
                                 lost: costs(site, index), gained: 0, defined: true, residualDefined: true, space: .policy))
            }
        }
        return out
    }

    private func pair(_ a: String, _ b: String, _ kind: AblationPairPlan.Kind, _ siteSet: String) -> AblationPairPlan.Pair {
        .init(a: a, b: b, method: "zero", kind: kind, siteSet: siteSet, rawR: 0, residualR: 0)
    }

    private func draw(_ units: [AblationPairChoice.UnitInfo], _ pairs: [AblationPairPlan.Pair], k: Int, seed: UInt64) throws
        -> (nulls: [AblationPairPlan.Pair], entries: [AblationPairPlan.CostMatch.Entry]) {
        let zeros = [Float](repeating: 0, count: units.count * units.count)
        return try AblationPairChoice.costMatchedNulls(method: "zero", units: units, residual: zeros, raw: zeros, pairs: pairs,
                                                      tolerance: Self.tolerance, nullsPerChosenPair: k, seed: seed)
    }

    /// Protects: every cost-matched null of a chosen pair takes one unit from each of the chosen pair's sites, each
    /// within the band of the chosen unit of its site, never a chosen pair's own unit, never a pair already in the
    /// plan (chosen or plain null) or drawn before; the entry records the exact number of matching pairs.
    /// Fails if: a unit is matched against the other site's unit, an out-of-band unit is drawn, the chosen units or an
    /// existing pair are drawn, or the candidate count is not the brute-force count.
    func testEachNullMatchesTheChosenUnitsOfItsSitesAndExcludesWhatThePlanHolds() throws {
        // Costs 100…290 at stem, 1000…2900 at block0.state (steps of 10 and 100).
        let units = makeUnits(count: 20) { site, i in site == .stem ? 100 + 10 * i : 1_000 + 100 * i }
        let cost = Dictionary(uniqueKeysWithValues: units.map { ($0.name, $0.cost) })
        let site = Dictionary(uniqueKeysWithValues: units.map { ($0.name, $0.site) })
        let chosen = [
            pair("stem.ch005", "block0.state.ch005", .correlated, "stem+block0.state"),
            pair("stem.ch010", "stem.ch012", .anticorrelated, "stem"),
        ]
        let plainNull = pair("stem.ch004", "block0.state.ch006", .null, "stem+block0.state")
        let plan = chosen + [plainNull]
        let made = try draw(units, plan, k: 3, seed: 7)
        XCTAssertEqual(made.entries.map(\.pair), chosen.map(\.armName))
        var seen = Set(plan.map { "\($0.a)|\($0.b)" })
        for null in made.nulls {
            let target = try XCTUnwrap(chosen.first { $0.armName == null.matchedTo })
            XCTAssertEqual(null.kind, .costMatchedNull)
            XCTAssertEqual(null.siteSet, target.siteSet)
            XCTAssertTrue(seen.insert("\(null.a)|\(null.b)").inserted, "\(null.armName) repeats a pair")
            let chosenUnits = [target.a, target.b]
            XCTAssertTrue(Set([null.a, null.b]).isDisjoint(with: chosenUnits), "\(null.armName) reuses a chosen unit")
            // Each null unit matches the chosen unit of its own site (a within-site pair: either assignment).
            func matches(_ candidate: String, _ chosenUnit: String) throws -> Bool {
                try site[candidate] == site[chosenUnit]
                    && Self.tolerance.admits(candidateCost: XCTUnwrap(cost[candidate]), chosenCost: XCTUnwrap(cost[chosenUnit]))
            }
            let straight = try matches(null.a, target.a) && matches(null.b, target.b)
            let crossed = try matches(null.a, target.b) && matches(null.b, target.a)
            XCTAssertTrue(straight || crossed, "\(null.armName) does not match \(target.armName)")
        }
        // Brute force for the cross-site pair: stem 150 ± 37.5 → ch002…ch008 less ch005 (6 units); block0.state
        // 1500 ± 375 → ch002…ch008 less ch005 (6 units); 36 pairs, one of them the plain null.
        XCTAssertEqual(made.entries[0].candidates, 35)
        XCTAssertEqual(made.entries[0].drawn, 3)
        XCTAssertEqual(made.nulls.count, 6)
    }

    /// Protects: the draw is a function of the seed (a plan is reproducible), and the seed matters.
    /// Fails if: the draw reads the system generator, or ignores the plan's seed.
    func testTheDrawIsDeterministicUnderTheSeed() throws {
        let units = makeUnits(count: 40) { _, i in 1_000 + i }
        let chosen = [pair("stem.ch000", "block0.state.ch000", .correlated, "stem+block0.state")]
        let first = try draw(units, chosen, k: 3, seed: 11)
        XCTAssertEqual(try draw(units, chosen, k: 3, seed: 11).nulls, first.nulls)
        XCTAssertNotEqual(try draw(units, chosen, k: 3, seed: 12).nulls, first.nulls)
    }

    /// Protects: a chosen pair with too few matching candidates gets every one there is and its entry records the
    /// count (never a silent short draw), and a method where no chosen pair has a match is refused.
    /// Fails if: a short pair is dropped without a record, padded with out-of-band units, or an empty draw is published.
    func testShortAndUnmatchedPairsAreRecordedOrRefused() throws {
        // stem.ch000 costs 10,000; every other stem unit 100…: no stem peer within 2,500.
        let units = makeUnits(count: 10) { site, i in site == .stem && i == 0 ? 10_000 : 100 + i }
        let lonely = pair("stem.ch000", "block0.state.ch001", .correlated, "stem+block0.state")
        let matched = pair("stem.ch001", "block0.state.ch002", .unrelated, "stem+block0.state")
        let made = try draw(units, [lonely, matched], k: 3, seed: 3)
        XCTAssertEqual(made.entries.first { $0.pair == lonely.armName }?.candidates, 0)
        XCTAssertEqual(made.entries.first { $0.pair == lonely.armName }?.drawn, 0)
        XCTAssertFalse(made.nulls.contains { $0.matchedTo == lonely.armName })
        XCTAssertEqual(made.nulls.filter { $0.matchedTo == matched.armName }.count, 3)
        XCTAssertThrowsError(try draw(units, [lonely], k: 3, seed: 3)) { error in
            XCTAssertTrue(error.localizedDescription.contains("no chosen pair has a cost-matched null"), error.localizedDescription)
        }
        XCTAssertThrowsError(try draw(units, [matched], k: 0, seed: 3))
    }

    // MARK: - The plan file

    private func costMatch(entries: [AblationPairPlan.CostMatch.Entry] = []) -> AblationPairPlan.CostMatch {
        .init(rule: Self.tolerance.recordedRule, relativeTolerance: Self.tolerance.relative,
              minimumTolerancePuzzles: Self.tolerance.minimumPuzzles, nullsPerChosenPair: 1,
              streams: ["zero": DCMStream.ablationCostMatchedNull(method: "zero").name],
              streamDerivation: DCMRandomStreams.derivationVersion, entries: entries)
    }

    private func plan(schema: Int, pairs: [AblationPairPlan.Pair], costMatch: AblationPairPlan.CostMatch?) -> AblationPairPlan {
        AblationPairPlan(schema: schema, mapRun: "/m", modelPath: "/m.safetensors", modelFileSHA256: "x", setID: "s",
                         setFingerprintSHA256: "f", puzzles: 4, split: AblationPuzzleHalf.rule, seed: 1, similaritySHA256: [:],
                         mapReferencePositionsSHA256: nil, pairs: pairs, curves: [], costMatch: costMatch)
    }

    /// Protects: a schema-2 pairs file as earlier builds wrote it still reads (no cost-matched nulls); a schema-3 plan
    /// with cost-matched nulls round-trips; a cost-matched null in a schema-2 file, a schema-2 file with a rule, and a
    /// schema-3 cost-matched null without its rule are refused; an unknown schema is refused.
    /// Fails if: old plans stop decoding, the new fields are lost in a round trip, or a mixed file is read as plain.
    func testOldPairsFilesStillReadAndTheNewSchemaIsChecked() throws {
        let schema2 = """
        {"curves":[],"map_reference_positions_sha256":null,"map_run":"/m","model_file_sha256":"x","model_path":"/m.safetensors",
         "pairs":[{"a":"stem.ch001","b":"stem.ch002","kind":"correlated","method":"zero","raw_r":0.5,"residual_r":0.4,
                   "site_set":"stem"},
                  {"a":"stem.ch003","b":"stem.ch004","kind":"null","method":"zero","site_set":"stem"}],
         "puzzles":4,"schema":2,"seed":1,"set_fingerprint_sha256":"f","set_id":"s","similarity_sha256":{},"split":"r"}
        """
        let old = try AblationPairPlan.read(Data(schema2.utf8))
        XCTAssertNil(old.costMatch)
        XCTAssertEqual(old.pairs.map(\.kind), [.correlated, .null])
        XCTAssertTrue(old.pairs.allSatisfy { $0.matchedTo == nil })

        let chosen = pair("stem.ch001", "stem.ch002", .correlated, "stem")
        let null = AblationPairPlan.Pair(a: "stem.ch005", b: "stem.ch006", method: "zero", kind: .costMatchedNull,
                                         siteSet: "stem", rawR: nil, residualR: nil, matchedTo: chosen.armName)
        let entry = AblationPairPlan.CostMatch.Entry(pair: chosen.armName, method: "zero", costA: 100, costB: 90,
                                                     candidates: 12, drawn: 1)
        let current = plan(schema: AblationPairPlan.currentSchema, pairs: [chosen, null], costMatch: costMatch(entries: [entry]))
        XCTAssertEqual(AblationPairPlan.currentSchema, 3)
        XCTAssertEqual(try AblationPairPlan.read(try current.encoded()), current)

        let refused: [(AblationPairPlan, String)] = [
            (plan(schema: 2, pairs: [chosen, null], costMatch: costMatch()), "schema 2 with cost-matched nulls"),
            (plan(schema: 2, pairs: [chosen], costMatch: costMatch()), "schema 2 with a rule"),
            (plan(schema: 3, pairs: [chosen, null], costMatch: nil), "cost-matched nulls without a rule"),
            (plan(schema: 4, pairs: [chosen], costMatch: nil), "an unknown schema"),
        ]
        for (bad, why) in refused {
            XCTAssertThrowsError(try AblationPairPlan.read(try bad.encoded()), why)
        }
    }

    /// Protects: the run refuses a plan whose cost-matched null names no chosen pair of its method and site set, and a
    /// chosen or plain pair that names a matched pair.
    /// Fails if: the summary could compare a chosen pair with nulls drawn for another pair.
    func testAPlansMatchedPairsMustNameAChosenPairOfTheirNetwork() throws {
        var units: [String: AblationMapCLI.Unit] = [:]
        for index in 1...8 {
            let name = "stem.ch" + String(format: "%03d", index)
            units[name] = .init(name: name, site: .stem, index: index, members: nil, meanRefusal: nil)
        }
        let chosen = pair("stem.ch001", "stem.ch002", .correlated, "stem")
        func null(matchedTo: String?) -> AblationPairPlan.Pair {
            .init(a: "stem.ch005", b: "stem.ch006", method: "zero", kind: .costMatchedNull, siteSet: "stem", rawR: nil,
                  residualR: nil, matchedTo: matchedTo)
        }
        XCTAssertNoThrow(try plan(schema: 3, pairs: [chosen, null(matchedTo: chosen.armName)], costMatch: costMatch())
            .validatedSiteSets(units: units))
        XCTAssertThrowsError(try plan(schema: 3, pairs: [chosen, null(matchedTo: "stem.ch003+stem.ch004")], costMatch: costMatch())
            .validatedSiteSets(units: units))
        XCTAssertThrowsError(try plan(schema: 3, pairs: [chosen, null(matchedTo: nil)], costMatch: costMatch())
            .validatedSiteSets(units: units))
        let chosenNamingAPair = AblationPairPlan.Pair(a: "stem.ch003", b: "stem.ch004", method: "zero", kind: .unrelated,
                                                      siteSet: "stem", rawR: 0, residualR: 0, matchedTo: chosen.armName)
        XCTAssertThrowsError(try plan(schema: 3, pairs: [chosen, chosenNamingAPair], costMatch: costMatch())
            .validatedSiteSets(units: units))
    }

    // MARK: - The run's comparison

    /// A puzzle with at least three legal moves, its right move and one rival.
    private struct Fixture {
        let probe: TacticalProbe
        let right: ChessMove
        let rival: ChessMove
    }

    private func fixture() throws -> Fixture {
        let probe = try XCTUnwrap(LichessProbeData.set200.probes.first)
        let legal = MoveGenerator.legalMoves(for: probe.state)
        let right = try XCTUnwrap(probe.acceptable.first)
        let rival = try XCTUnwrap(legal.first { !probe.acceptable.contains($0) })
        XCTAssertGreaterThanOrEqual(legal.count, 3)
        return Fixture(probe: probe, right: right, rival: rival)
    }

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

    /// Records of the four arms over `rows` copies of the puzzle for a redundant pair (either unit alone carries a
    /// right-move logit of 2·`scale`): its interaction grows with `scale`.
    private func arms(_ f: Fixture, rows: Int, scale: Float) throws
        -> (intact: AblationPassRecord, a: AblationPassRecord, b: AblationPassRecord, ab: AblationPassRecord) {
        let probes = Array(repeating: f.probe, count: rows)
        func record(_ keepA: Bool, _ keepB: Bool, reference: AblationPassRecord?) throws -> AblationPassRecord {
            var record = AblationPassRecord(classes: 3)
            var all: [Float] = []
            for _ in 0..<rows { all += policy(f, right: (keepA || keepB) ? 2 * scale : 0, rival: 1) }
            try record.append(probes: probes[...], policy: all,
                              valueProbs: Array(repeating: [Float(0.4), 0.3, 0.3], count: rows).flatMap { $0 },
                              frozenRivals: try reference.map { try XCTUnwrap($0.rival)[...] })
            return record
        }
        let intact = try record(true, true, reference: nil)
        return (intact, try record(false, true, reference: intact), try record(true, false, reference: intact),
                try record(false, false, reference: intact))
    }

    /// Protects: a chosen pair is compared with its plain nulls (every plain null of its site set and method, never a
    /// cost-matched one) and, separately, with only the cost-matched nulls drawn for it; null rows carry no
    /// comparison; a plan without cost-matched nulls says so (nil count), one with them gives the measured count; the
    /// summary aggregates both comparisons per method and kind.
    /// Fails if: cost-matched nulls are counted as chosen pairs or pooled into the plain nulls, a chosen pair is
    /// compared with nulls matched to another pair, or the summary omits the cost-matched comparison.
    func testAChosenPairIsReportedAgainstBothNullKinds() throws {
        let f = try fixture()
        let rows = 4
        let chosen = pair("stem.ch001", "stem.ch002", .correlated, "stem")
        let other = pair("stem.ch009", "stem.ch010", .unrelated, "stem")
        let plainNull = pair("stem.ch003", "stem.ch004", .null, "stem")
        func matched(_ a: String, _ b: String, to target: AblationPairPlan.Pair) -> AblationPairPlan.Pair {
            .init(a: a, b: b, method: "zero", kind: .costMatchedNull, siteSet: "stem", rawR: nil, residualR: nil,
                  matchedTo: target.armName)
        }
        let pairs = [chosen, other, plainNull, matched("stem.ch005", "stem.ch006", to: chosen),
                     matched("stem.ch007", "stem.ch008", to: chosen), matched("stem.ch011", "stem.ch012", to: other)]
        // The chosen pair interacts most; its matched nulls less; the other pair's matched null most of all (so
        // pooling it into the chosen pair's comparison would move its percentile below 100).
        let scales: [String: Float] = [chosen.armName: 1, other.armName: 0.1, plainNull.armName: 0.2,
                                       pairs[3].armName: 0.25, pairs[4].armName: 0.5, pairs[5].armName: 3]
        var records: [String: AblationPassRecord] = [:]
        var intact: AblationPassRecord?
        for pair in pairs {
            let r = try arms(f, rows: rows, scale: try XCTUnwrap(scales[pair.armName]))
            intact = intact ?? r.intact
            records["\(pair.a).zero"] = r.a
            records["\(pair.b).zero"] = r.b
            records["\(pair.armName).zero"] = r.ab
        }
        func make(_ plan: AblationPairPlan) throws -> AblationPairResults.Products {
            try AblationPairResults.make(plan: plan, intacts: ["stem": try XCTUnwrap(intact)], evaluationRows: Array(0..<rows),
                                         categories: Array(repeating: "c", count: rows)) { _, arm, method in
                try XCTUnwrap(records["\(arm).\(method)"], "\(arm) \(method)")
            }
        }
        let products = try make(plan(schema: 3, pairs: pairs, costMatch: costMatch()))
        let row = try XCTUnwrap(products.interactions.first { $0.a == chosen.a && $0.b == chosen.b })
        XCTAssertEqual(row.nllAgainstNulls?.nulls, 1, "plain nulls only")
        XCTAssertEqual(row.costMatchedNulls, 2)
        XCTAssertEqual(row.nllAgainstCostMatchedNulls?.nulls, 2, "only the nulls matched to this pair")
        XCTAssertEqual(row.nllAgainstCostMatchedNulls?.percentile, AblationPairResults.fullPercentile)
        XCTAssertEqual(row.marginAgainstCostMatchedNulls?.percentile, AblationPairResults.fullPercentile)
        for null in products.interactions where !null.kind.isChosen {
            XCTAssertNil(null.nllAgainstNulls)
            XCTAssertNil(null.nllAgainstCostMatchedNulls)
            XCTAssertNil(null.costMatchedNulls)
        }
        XCTAssertEqual(products.interactions.filter { $0.kind == .costMatchedNull }.map(\.matchedTo),
                       [chosen.armName, chosen.armName, other.armName])

        let summary = AblationPairResults.nullComparisonSummary(products.interactions)
        let correlated = try XCTUnwrap(summary.first { $0["kind"] as? String == "correlated" })
        XCTAssertEqual(correlated["chosen_pairs"] as? Int, 1)
        let costMatched = try XCTUnwrap(correlated["nll_against_cost_matched_nulls"] as? [String: Any])
        XCTAssertEqual(costMatched["pairs"] as? Int, 1)
        XCTAssertEqual(costMatched["above_every_null"] as? Int, 1)
        XCTAssertEqual(summary.count, 2, "one row per chosen kind; nulls are not chosen")

        // A plan drawn without cost-matched nulls (schema 2) reports none.
        let plain = try make(plan(schema: 2, pairs: [chosen, plainNull], costMatch: nil))
        let plainRow = try XCTUnwrap(plain.interactions.first { $0.kind == .correlated })
        XCTAssertNil(plainRow.costMatchedNulls)
        XCTAssertNil(plainRow.nllAgainstCostMatchedNulls)
        XCTAssertNotNil(plainRow.nllAgainstNulls)
    }
}
