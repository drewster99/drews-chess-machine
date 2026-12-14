import XCTest
@testable import DrewsChessMachine

/// The puzzle filter over a whole run (`AblationPuzzleFilter`,
/// `AblationFilterIndex`; plan R11 / R12, V-R11/R12): counted on the run's
/// solved-bit index, its numbers must equal the stored cells for the same
/// puzzles and a recount from the records themselves. Every run folder is
/// a temporary one written in the map's own formats.
final class AblationPuzzleFilterTests: XCTestCase {

    /// 240 puzzles: categories fork / pin alternating, tags by position
    /// (`t0` every puzzle divisible by 2, `t1` by 3, `t2` the first 60),
    /// ratings 800 + 10·i except every 7th unrated.
    private static let count = 240

    private static func puzzle(_ i: Int) -> AblationRunFolder.IndexedPuzzle {
        var tags: [String] = []
        if i % 2 == 0 { tags.append("t0") }
        if i % 3 == 0 { tags.append("t1") }
        if i < 60 { tags.append("t2") }
        return AblationRunFolder.IndexedPuzzle(
            index: i, id: "p\(i)", name: "puzzle \(i)", fen: "8/8/8/8/8/8/8/K6k w - - 0 1", accepted: ["a1a2"],
            rating: i % 7 == 0 ? nil : 800 + 10 * i, category: i % 2 == 0 ? "lichessFork" : "lichessPin", tags: tags)
    }

    /// The records: an intact pass and three units' passes with seeded
    /// solved columns (unit 2 loses almost everything it solved).
    private static let passes: [(file: String, seed: UInt64)] = [
        ("intact.stem.bin", 1), ("stem.ch000.zero.bin", 2), ("stem.ch001.zero.bin", 3), ("stem.ch002.zero.bin", 4),
    ]

    private func solved(seed: UInt64) -> [UInt8] {
        var random = DCMRandom(seed: seed)
        return (0..<Self.count).map { i in
            if seed == 4 { return i % 10 == 0 ? 1 : 0 }
            return random.nextBounded(100) < 55 ? 1 : 0
        }
    }

    private func record(_ solved: [UInt8]) throws -> AblationPassRecord {
        let probe = try XCTUnwrap(LichessProbeData.set200.probes.first)
        var record = AblationPassRecord(classes: 3)
        for (i, s) in solved.enumerated() {
            try record.append(ProbeResult(
                probe: probe, topMoves: [], expectedRank: s == 1 ? 1 : 3, expectedProb: s == 1 ? 0.6 : 0.05 + Float(i % 5) / 100,
                legalCount: 20, legalEntropyNats: 1, uniformLegalEntropy: 3, illegalMass: 0,
                valueWDL: (0.5, 0.3, 0.2), verdict: s == 1 ? .correctAndConfident : .wrong))
        }
        return record
    }

    /// A run folder: manifest (schema 2, per-site intact), `puzzles.json`,
    /// the records and `index/solved.bits`.
    private func runFolder() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("AblationPuzzleFilterTests-\(UUID().uuidString)")
        let passes = url.appendingPathComponent("passes")
        try FileManager.default.createDirectory(at: passes, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        let manifest: [String: Any] = [
            "schema": 2, "methods": ["zero"], "sites": [["id": "stem", "units": 3]],
            "units": ["stem.ch000", "stem.ch001", "stem.ch002"],
            "set": ["id": "fixture", "fingerprint_sha256": "set", "puzzles": Self.count,
                    "breakdown_fingerprint_sha256": AblationRunFolder.breakdownFingerprint(summaryPuzzles())]]
        try JSONSerialization.data(withJSONObject: manifest).write(to: url.appendingPathComponent("manifest.json"))
        let index: [String: Any] = [
            "schema": 1, "set_id": "fixture", "set_fingerprint_sha256": "set", "breakdown_fingerprint_sha256": "b",
            "puzzles": try (0..<Self.count).map { i in
                try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(Self.puzzle(i))))
            }]
        try JSONSerialization.data(withJSONObject: index).write(to: AblationRunFolder.puzzlesURL(url))
        for pass in Self.passes {
            try record(solved(seed: pass.seed)).encoded().write(to: passes.appendingPathComponent(pass.file))
        }
        let built = try AblationRunIndex.build(passesURL: passes, puzzles: Self.count, setFingerprintSHA256: "set", notes: [],
                                               previous: nil)
        try built.index.publish(runFolder: url, previousIdentity: nil)
        return url
    }

    private static let filterPasses = (0..<3).map { (unit: Int) in
        AblationFilterPass(passID: "stem.ch00\(unit).zero", unit: "stem.ch00\(unit)", site: "stem", index: unit)
    }

    private func summaryPuzzles() -> [AblationSummary.Puzzle] {
        (0..<Self.count).map { i in
            let p = Self.puzzle(i)
            return AblationSummary.Puzzle(category: p.category, rating: p.rating, tags: p.tags)
        }
    }

    /// The stored summaries of the three units (what `breakdowns.jsonl` holds).
    private func storedResults() throws -> [AblationSummary.Result] {
        let intact = try record(solved(seed: 1))
        return try (2...4).map { seed in
            AblationSummary.summarize(puzzles: summaryPuzzles(), intact: intact, ablated: try record(solved(seed: UInt64(seed))),
                                      seed: 9)
        }
    }

    /// Protects: a filter of one stored theme with no rating filter (ST6)
    /// gives, per unit, the stored cell's counts, Δ rate and McNemar p — for
    /// a category and for a tag (q is another family, ST7, so not compared).
    /// Fails if: the bits are read in another order than the records' rows,
    /// a lost / gained bit expression is wrong, or the filter path computes
    /// p in its own way.
    func testOneStoredThemeEqualsItsStoredCell() throws {
        let index = try AblationFilterIndex.load(runFolder: runFolder())
        let stored = try storedResults()
        for theme in [AblationTheme(kind: "category", key: "lichessFork"), AblationTheme(kind: "tag", key: "t1"),
                      AblationTheme(kind: "tag", key: "t2")] {
            let result = try index.compute(AblationPuzzleFilter(themes: [theme], match: .any, rating: .full), method: "zero",
                                           passes: Self.filterPasses)
            for (unit, summary) in zip(result.units, stored) {
                let cell = try XCTUnwrap(summary.cells.first { $0.kind == theme.kind && $0.key == theme.key })
                XCTAssertEqual(unit.puzzles, cell.puzzles, "\(theme)")
                XCTAssertEqual(unit.lost, cell.lost, "\(theme)")
                XCTAssertEqual(unit.gained, cell.gained, "\(theme)")
                XCTAssertEqual(unit.intactSolved, cell.intactSolved, "\(theme)")
                XCTAssertEqual(unit.solved, cell.solved, "\(theme)")
                XCTAssertEqual(unit.statistics?.deltaSolveRate, cell.deltaSolveRate, "\(theme)")
                XCTAssertEqual(unit.statistics?.mcnemarP, cell.mcnemarP, "\(theme)")
            }
        }
    }

    /// Protects: a rating preset equals the stored rating cell (both leave
    /// out unrated puzzles, ST6); the full range keeps unrated puzzles and a
    /// narrower range drops them and says how many.
    /// Fails if: "full range" is a bounded range over all ratings (it would
    /// drop the 35 unrated puzzles), or a band is off by one.
    func testARatingPresetEqualsItsCellAndUnratedPuzzlesFollowST6() throws {
        let index = try AblationFilterIndex.load(runFolder: runFolder())
        let stored = try storedResults()
        let band = try XCTUnwrap(AblationSummary.ratingBandBounds("1200-1599"))
        let result = try index.compute(AblationPuzzleFilter(themes: [], match: .any, rating: .bounded(band)), method: "zero",
                                       passes: Self.filterPasses)
        for (unit, summary) in zip(result.units, stored) {
            let cell = try XCTUnwrap(summary.cells.first { $0.kind == "rating" && $0.key == "1200-1599" })
            XCTAssertEqual(unit.puzzles, cell.puzzles)
            XCTAssertEqual(unit.lost, cell.lost)
            XCTAssertEqual(unit.gained, cell.gained)
            XCTAssertEqual(unit.statistics?.mcnemarP, cell.mcnemarP)
        }
        let unrated = (0..<Self.count).filter { $0 % 7 == 0 }.count
        let tagged = AblationTheme(kind: "tag", key: "t2")
        let full = try index.compute(AblationPuzzleFilter(themes: [tagged], match: .any, rating: .full), method: "zero",
                                     passes: Self.filterPasses)
        XCTAssertEqual(full.puzzles, 60, "the full range keeps the unrated puzzles of t2")
        XCTAssertEqual(full.unratedDropped, 0)
        let narrow = try index.compute(AblationPuzzleFilter(themes: [tagged], match: .any, rating: .bounded(800...1400)),
                                       method: "zero", passes: Self.filterPasses)
        let t2Unrated = (0..<60).filter { $0 % 7 == 0 }.count
        XCTAssertEqual(narrow.puzzles, 60 - t2Unrated)
        XCTAssertEqual(narrow.unratedDropped, t2Unrated)
        XCTAssertEqual(try index.compute(AblationPuzzleFilter(themes: [], match: .any, rating: .bounded(0...10_000)),
                                         method: "zero", passes: Self.filterPasses).unratedDropped, unrated)
    }

    /// Protects: a two-theme "any" filter's counts equal a recount from the
    /// raw records (not the bits), and "all" keeps only puzzles with both.
    /// Fails if: the membership mask is built per theme and AND-ed for
    /// "any", or the bits drift from the records.
    func testATwoThemeFilterEqualsARecountFromTheRecords() throws {
        let folder = try runFolder()
        let index = try AblationFilterIndex.load(runFolder: folder)
        let themes: Set<AblationTheme> = [AblationTheme(kind: "tag", key: "t1"), AblationTheme(kind: "tag", key: "t2")]
        let intact = try AblationPassRecord(decoding: Data(contentsOf: folder.appendingPathComponent("passes/intact.stem.bin")))
        for match in AblationPuzzleFilter.Match.allCases {
            let result = try index.compute(AblationPuzzleFilter(themes: themes, match: match, rating: .full), method: "zero",
                                           passes: Self.filterPasses)
            let kept = (0..<Self.count).filter { i in
                let has = (i % 3 == 0, i < 60)
                return match == .any ? (has.0 || has.1) : (has.0 && has.1)
            }
            XCTAssertEqual(result.puzzles, kept.count, match.rawValue)
            for unit in result.units {
                let ablated = try AblationPassRecord(decoding: Data(contentsOf: folder.appendingPathComponent("passes/\(unit.passID).bin")))
                XCTAssertEqual(unit.lost, kept.filter { intact.solved[$0] == 1 && ablated.solved[$0] == 0 }.count, unit.unit)
                XCTAssertEqual(unit.gained, kept.filter { intact.solved[$0] == 0 && ablated.solved[$0] == 1 }.count, unit.unit)
                XCTAssertEqual(unit.solved, kept.filter { ablated.solved[$0] == 1 }.count, unit.unit)
            }
        }
    }

    /// Protects: a filter keeping every puzzle has no specificity ("n/a
    /// (no complement)", never NaN), one under 30 puzzles is counts only
    /// with no q (ST4), and the filter's q is BY over every unit of the run
    /// (ST1), worked by hand from the units' p.
    /// Fails if: an empty complement reaches Welch (NaN), a small filter is
    /// corrected, or q is computed per unit or over the shown units only.
    func testSpecificityEdgesAndTheFiltersFamily() throws {
        let index = try AblationFilterIndex.load(runFolder: runFolder())
        let everything = try index.compute(AblationPuzzleFilter(), method: "zero", passes: Self.filterPasses)
        for unit in everything.units {
            XCTAssertEqual(unit.specificity, .noComplement)
            XCTAssertNotNil(unit.q)
        }
        let p = everything.units.compactMap { $0.statistics?.mcnemarP }
        XCTAssertEqual(p.count, 3)
        let order = p.indices.sorted { p[$0] < p[$1] }
        var expected = [Double](repeating: 1, count: 3)
        var running = 1.0
        for rank in stride(from: 3, through: 1, by: -1) {
            running = min(running, p[order[rank - 1]] * 3 * (11.0 / 6) / Double(rank))
            expected[order[rank - 1]] = min(1, running)
        }
        for (unit, q) in zip(everything.units, expected) {
            XCTAssertEqual(try XCTUnwrap(unit.q), q, accuracy: 1e-15)
        }
        let small = try index.compute(AblationPuzzleFilter(themes: [], match: .any, rating: .bounded(800...900)), method: "zero",
                                      passes: Self.filterPasses)
        XCTAssertLessThan(small.puzzles, AblationSummary.minimumCellPuzzles)
        for unit in small.units {
            XCTAssertEqual(unit.specificity, .smallGroup)
            XCTAssertNil(unit.q)
        }
        let tested = try index.compute(AblationPuzzleFilter(themes: [AblationTheme(kind: "tag", key: "t2")], match: .any, rating: .full),
                                       method: "zero", passes: Self.filterPasses)
        for unit in tested.units {
            guard case .tested(let contrast, let p, let q, _) = unit.specificity else { return XCTFail("\(unit.specificity)") }
            XCTAssertTrue(contrast.isFinite && p.isFinite && q.isFinite)
        }
    }

    /// Protects: an index out of date with its records is refused at load,
    /// naming the record, so the filter never counts stale bits.
    /// Fails if: the filter loads `solved.bits` without checking the
    /// records' trailers.
    func testAStaleIndexIsRefused() throws {
        let folder = try runFolder()
        let changed = folder.appendingPathComponent("passes/stem.ch001.zero.bin")
        try FileManager.default.removeItem(at: changed)
        try record([UInt8](repeating: 1, count: Self.count)).encoded().write(to: changed)
        XCTAssertThrowsError(try AblationFilterIndex.load(runFolder: folder)) { error in
            XCTAssertTrue(error.localizedDescription.contains("stem.ch001.zero.bin"), error.localizedDescription)
        }
    }

    /// Protects: `puzzles.json` whose positions match the run but whose
    /// tags differ (a copied file of another version of the set) is refused
    /// by the run's breakdown fingerprint.
    /// Fails if: the filter trusts `puzzles.json`'s tags without checking
    /// them against the run's manifest.
    func testPuzzlesWithOtherTagsAreRefused() throws {
        let folder = try runFolder()
        let url = AblationRunFolder.puzzlesURL(folder)
        var object = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        var puzzles = try XCTUnwrap(object["puzzles"] as? [[String: Any]])
        puzzles[5]["tags"] = ["retagged"]
        object["puzzles"] = puzzles
        try FileManager.default.removeItem(at: url)
        try JSONSerialization.data(withJSONObject: object).write(to: url)
        XCTAssertThrowsError(try AblationFilterIndex.load(runFolder: folder)) { error in
            guard case AblationRunFolder.FolderError.mismatch = error else { return XCTFail("\(error)") }
        }
    }

    /// Protects: the lost and gained puzzles listed for a unit under a
    /// filter are exactly the filtered puzzles whose solved bit flipped.
    /// Fails if: the list ignores the filter, or swaps lost and gained.
    func testChangedPuzzlesFollowTheFilter() throws {
        let folder = try runFolder()
        let index = try AblationFilterIndex.load(runFolder: folder)
        let filter = AblationPuzzleFilter(themes: [AblationTheme(kind: "category", key: "lichessPin")], match: .any, rating: .full)
        let listed = try index.changedPuzzles(passID: "stem.ch002.zero", site: "stem", filter: filter)
        let intact = solved(seed: 1), ablated = solved(seed: 4)
        XCTAssertEqual(listed.lost, (0..<Self.count).filter { $0 % 2 == 1 && intact[$0] == 1 && ablated[$0] == 0 })
        XCTAssertEqual(listed.gained, (0..<Self.count).filter { $0 % 2 == 1 && intact[$0] == 0 && ablated[$0] == 1 })
    }

    /// Measured, not asserted (V-R11/R12): on map 4's index (6,253 records
    /// over 90,378 puzzles), the warm load and one recompute over every
    /// zero-method unit, through the browser's own filter model (counting,
    /// McNemar, BY and the main-actor publish). Skipped where map 4 is not
    /// on this Mac.
    @MainActor
    func testMap4FilterTimings() async throws {
        let folder = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/DrewsChessMachine/Ablation/map4-782k-large")
        guard FileManager.default.fileExists(atPath: AblationRunIndex.bitsURL(folder).path) else {
            throw XCTSkip("map 4's index is not on this Mac")
        }
        let run = try await runOffTheCooperativePool { try AblationRun.load(folder: folder) }
        let model = AblationPuzzleFilterModel(runFolder: folder)
        model.use(method: "zero", passes: run.filterPasses(method: "zero"))
        model.loadIndexIfNeeded()
        try await Self.waitUntil { model.result != nil }
        let load = try XCTUnwrap(model.indexLoadSeconds)
        model.filter.themes = [AblationTheme(kind: "tag", key: "zugzwang")]
        try await Self.waitUntil { model.result?.filter.themes.isEmpty == false && !model.computing }
        let result = try XCTUnwrap(model.result)
        let publish = try XCTUnwrap(model.publishSeconds)
        // The membership mask alone, to split the recompute's time.
        let index = try XCTUnwrap(model.index)
        let maskStart = DispatchTime.now().uptimeNanoseconds
        _ = index.membership(model.filter)
        let maskMs = Double(DispatchTime.now().uptimeNanoseconds - maskStart) / 1e6
        print(String(format: "[FILTER-TIMING] map4 membership mask %.1f ms", maskMs))
        let line = String(format: "[FILTER-TIMING] map4 warm load %.3f s; recompute %.1f ms (compute %.1f ms) over %d units, %d puzzles kept",
                          load, publish * 1000, result.seconds * 1000, result.units.count, result.puzzles)
        print(line)
        add(XCTAttachment(string: line))
    }

    /// V-R1/R4 and V-R11/R12 on map 4's real data, after its summaries were
    /// rebuilt with contrasts: (1) for three units, the stored cells and
    /// contrasts equal `summarize` on the unit's records, the stored
    /// specialists are exactly the flagged contrasts, and the theme profile's
    /// rows are the stored cells; (2) a one-tag filter over every zero unit
    /// gives each unit's stored tag cell (counts, Δ rate, McNemar p).
    /// Skipped where map 4 is not on this Mac or its summaries predate the
    /// contrasts.
    /// Fails if: the stored summaries and the filter disagree on real data
    /// (row order, a tag set, a band), or the profile reads other cells.
    func testMap4StoredSummariesProfileAndFilterAgree() throws {
        let folder = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/DrewsChessMachine/Ablation/map4-782k-large")
        guard FileManager.default.fileExists(atPath: AblationRunIndex.bitsURL(folder).path) else {
            throw XCTSkip("map 4's index is not on this Mac")
        }
        let run = try AblationRun.load(folder: folder)
        guard run.contrastsRecorded else { throw XCTSkip("map 4's summaries predate the contrasts (rebuild them first)") }
        let index = try AblationFilterIndex.load(runFolder: folder)
        let puzzles = index.puzzles.map { AblationSummary.Puzzle(category: $0.category, rating: $0.rating, tags: $0.tags) }
        for passID in ["stem.ch000.zero", "block2.state.ch011.zero", "block0.state.ch035.mean"] {
            let pass = try XCTUnwrap(run.passes.first { $0.id == passID })
            let breakdown = try XCTUnwrap(run.breakdowns[passID])
            let intact = try AblationCompare.record(runFolder: folder, file: index.intactRecordFile(site: pass.site),
                                                    puzzles: puzzles.count)
            let ablated = try AblationCompare.record(runFolder: folder, file: "\(passID).bin", puzzles: puzzles.count)
            let summary = AblationSummary.summarize(puzzles: puzzles, intact: intact, ablated: ablated,
                                                    seed: AblationMapCLI.bootstrapSeed(passID))
            XCTAssertEqual(summary.cells, breakdown.cells, passID)
            XCTAssertEqual(summary.contrasts, breakdown.contrasts, passID)
            XCTAssertEqual(pass.specialists, summary.specialists, passID)
            let profile = AblationThemeTables.profile(cells: breakdown.cells, contrasts: breakdown.contrasts ?? [])
            for row in profile {
                let cell = try XCTUnwrap(breakdown.cells.first { $0.kind == row.theme.kind && $0.key == row.theme.key })
                XCTAssertEqual([row.puzzles, row.lost, row.gained], [cell.puzzles, cell.lost, cell.gained], "\(passID) \(row.theme)")
                XCTAssertEqual(row.contrast, breakdown.contrasts?.first { $0.kind == row.theme.kind && $0.key == row.theme.key })
            }
        }
        let theme = AblationTheme(kind: "tag", key: "zugzwang")
        let result = try index.compute(AblationPuzzleFilter(themes: [theme], match: .any, rating: .full), method: "zero",
                                       passes: run.filterPasses(method: "zero"))
        for unit in result.units {
            let pass = try XCTUnwrap(run.passes.first { $0.id == unit.passID })
            let cell = try XCTUnwrap(run.cell(of: pass, theme: theme), unit.passID)
            XCTAssertEqual([unit.puzzles, unit.lost, unit.gained, unit.solved], [cell.puzzles, cell.lost, cell.gained, cell.solved],
                           unit.passID)
            XCTAssertEqual(unit.statistics?.mcnemarP, cell.mcnemarP, unit.passID)
            XCTAssertEqual(unit.statistics?.deltaSolveRate, cell.deltaSolveRate, unit.passID)
        }
    }

    private struct TimedOut: Error {}

    /// Waits on the main actor until `condition` holds (120 s at most).
    @MainActor
    private static func waitUntil(_ condition: () -> Bool) async throws {
        let deadline = Date().addingTimeInterval(120)
        while !condition() {
            guard Date() < deadline else { throw TimedOut() }
            try await Task.sleep(nanoseconds: 5_000_000)
        }
    }
}
