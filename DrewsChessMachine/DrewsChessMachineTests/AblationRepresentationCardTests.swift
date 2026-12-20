import SwiftUI
import XCTest
@testable import DrewsChessMachine

/// The unit card's phase-7 fields (A11 over A3 / A4 / A8): the concept-probe
/// rows' metrics and input-only control, the logit lens at the unit's block,
/// and the representation-similarity reports — read from files the
/// commands' own writers produce (`RepresentationSimilarityCLI.similarityReport`
/// over statistics `ActivationStatsFile` wrote, `LogitLensCLI.recordSummary`,
/// `ConceptProbe.Metrics`'s encoder), found only for the run's own model,
/// refused when edited, and shown as rows or "not available: <reason>".
/// CPU only (no network is built).
final class AblationRepresentationCardTests: XCTestCase {

    private let subject = AblationInsightProducts.Subject(modelFileSHA256: "aaaa", modelID: "m", trainerStep: 100, setID: "s",
                                                           setFingerprintSHA256: "ffff", puzzles: 10)

    private func folder(_ name: String = "AblationRepresentationCardTests") throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(name)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return url
    }

    private func writeJSON(_ object: Any, to url: URL) throws {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]).write(to: url)
    }

    // MARK: - A8 fixtures

    private func gaussian(_ random: inout DCMRandom) -> Float {
        let u = max(Double(random.next() >> 11) / Double(1 << 53), 1e-12)
        let v = Double(random.next() >> 11) / Double(1 << 53)
        return Float((-2 * log(u)).squareRoot() * cos(2 * .pi * v))
    }

    private func randomRows(_ n: Int, _ width: Int, _ random: inout DCMRandom) -> [[Float]] {
        (0..<n).map { _ in (0..<width).map { _ in gaussian(&random) } }
    }

    private static let rowsPerFold = 400
    private static let channels = 3

    /// A paired report through the command's own computation: B's channel k
    /// is A's channel (k + 1) mod 3 plus a little noise on every fold, so
    /// every match is accepted and B's channel 1 partners A's channel 2.
    private func pairedReport(a: String, b: String, seed: UInt64) throws -> [String: Any] {
        var random = DCMRandom(seed: seed)
        var values: [ActivationSample.Fold: [String: [Float]]] = [:]
        for fold in ActivationSample.Fold.allCases {
            let x = randomRows(Self.rowsPerFold, Self.channels, &random)
            let y = x.map { row in (0..<Self.channels).map { row[($0 + 1) % Self.channels] + 0.1 * gaussian(&random) } }
            values[fold] = ["A:s": x.flatMap { $0 }, "B:s": y.flatMap { $0 }]
        }
        let statistics = try InsightStatisticsFixtures.write(
            kind: "pair", sites: [.init(name: "A:s", units: Self.channels, squares: 1), .init(name: "B:s", units: Self.channels, squares: 1)],
            values: values, count: Self.rowsPerFold, models: [("A", a), ("B", b)], testCase: self)
        return try RepresentationSimilarityCLI.similarityReport(try ActivationStatsFile.read(folder: statistics))
    }

    /// A single-model report: site t follows site s closely, site u is
    /// unrelated.
    private func withinReport(model: String, seed: UInt64) throws -> [String: Any] {
        var random = DCMRandom(seed: seed)
        var values: [ActivationSample.Fold: [String: [Float]]] = [:]
        for fold in ActivationSample.Fold.allCases {
            let s = randomRows(Self.rowsPerFold, Self.channels, &random)
            let t = s.map { row in row.map { $0 + 0.1 * gaussian(&random) } }
            let u = randomRows(Self.rowsPerFold, Self.channels, &random)
            values[fold] = ["s": s.flatMap { $0 }, "t": t.flatMap { $0 }, "u": u.flatMap { $0 }]
        }
        let statistics = try InsightStatisticsFixtures.write(
            kind: "single", sites: ["s", "t", "u"].map { .init(name: $0, units: Self.channels, squares: 1) },
            values: values, count: Self.rowsPerFold, models: [("model", model)], testCase: self)
        return try RepresentationSimilarityCLI.similarityReport(try ActivationStatsFile.read(folder: statistics))
    }

    /// Writes `report` into the cards' report folder as the command writes
    /// it (`RepresentationSimilarityCLI.handleIfRequested`'s serialization).
    @discardableResult
    private func write(_ report: [String: Any], name: String, in root: URL) throws -> URL {
        let folder = root.appendingPathComponent(RepresentationSimilarityReports.folderName)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let url = folder.appendingPathComponent(name)
        try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys, .prettyPrinted]).write(to: url)
        return url
    }

    private func similarityField(root: URL, site: String = "s", channel: Int?) -> AblationCardField {
        AblationUnitCard.representationSimilarityField(
            site: site, channel: channel, products: .value(AblationInsightProducts.discover(root: root, subject: subject)))
    }

    private struct FieldHasNoRows: Error, CustomStringConvertible {
        let field: AblationCardField
        var description: String { "the field has no rows: \(field)" }
    }

    private func rows(_ field: AblationCardField) throws -> [AblationStatRow] {
        guard case .rows(let rows) = field else { throw FieldHasNoRows(field: field) }
        return rows
    }

    // MARK: - A8

    /// Protects: a paired report is read as the command wrote it, the card's
    /// model found by its file SHA-256 on either side, and a channel's
    /// partner taken from its own side of the matching (here B's channel 1
    /// partners A's channel 2), with the site's CKA and matching summary.
    /// Fails if: the reader does not decode the writer's keys, the role of
    /// the card's model is ignored (B's channel 1 read as A's channel 1, whose
    /// partner is B's channel 0), or the CKA row shows another entry's value.
    func testAPairedReportGivesTheChannelsPartnerFromItsOwnSide() throws {
        let root = try folder()
        let report = try pairedReport(a: "bbbb", b: "aaaa", seed: 61)
        try write(report, name: "pair.json", in: root)
        let field = similarityField(root: root, channel: 1)
        guard case .rows(let rows) = field else { return XCTFail("the report names the model: \(field)") }
        let entries = try XCTUnwrap(report["cka"] as? [[String: Any]])
        let written = try XCTUnwrap(entries.first { $0["a"] as? String == "A:s" && $0["b"] as? String == "B:s" }?["cka"] as? Double)
        let names = rows.map(\.label)
        let cka = try XCTUnwrap(rows.first { $0.label.hasSuffix(" · CKA") }, "\(names)")
        XCTAssertTrue(cka.value.contains(String(format: "%.4f", written)), cka.value)
        // InsightStatisticsFixtures records each model's path as its role.
        XCTAssertTrue(cka.label.hasPrefix("A (A) vs B (B)"), "\(names)")
        let channel = try XCTUnwrap(rows.first { $0.label.hasSuffix(" · channel 1") }, "\(names)")
        XCTAssertTrue(channel.value.hasPrefix("partner: the other model's channel 2,"), channel.value)
        XCTAssertTrue(channel.value.contains("; accepted;"), channel.value)
        let summary = try XCTUnwrap(rows.first { $0.label.hasSuffix(" · site matching") }, "\(names)")
        XCTAssertTrue(summary.value.hasPrefix("3 of 3 A channels matched at test r ≥ 0.5 (0 to the same index)"), summary.value)
        // A whole site has no channel row; a channel the site lacks says so.
        XCTAssertFalse(try self.rows(similarityField(root: root, channel: nil)).contains { $0.label.contains(" · channel") })
        let outside = try XCTUnwrap(try self.rows(similarityField(root: root, channel: 7)).first { $0.label.hasSuffix(" · channel 7") })
        XCTAssertTrue(outside.value.hasPrefix("not available: the report's s has 3 channels"), outside.value)
        // A site the report does not compare is named, never shown as another site's.
        let elsewhere = try self.rows(similarityField(root: root, site: "block2.mid", channel: 1))
        XCTAssertTrue(try XCTUnwrap(elsewhere.first { $0.label.hasSuffix(" · CKA") }).value
            .hasPrefix("not available: the report compares s; not block2.mid"))
    }

    /// Protects: a single-model report lists the sites most similar to the
    /// unit's site by CKA, highest first; reports of other models are never
    /// shown; a folder without the model's reports says where it looked.
    /// Fails if: the order is reversed, another model's report is read, or a
    /// missing report yields rows.
    func testAWithinModelReportListsTheMostSimilarSitesFirst() throws {
        let root = try folder()
        guard case .notAvailable(let reason) = similarityField(root: root, channel: 0) else {
            return XCTFail("no report: not available")
        }
        XCTAssertTrue(reason.contains(RepresentationSimilarityReports.folderName), reason)
        try write(try withinReport(model: "aaaa", seed: 71), name: "within.json", in: root)
        try write(try withinReport(model: "cccc", seed: 72), name: "other-model.json", in: root)
        let products = AblationInsightProducts.discover(root: root, subject: subject)
        XCTAssertEqual(products.representationSimilarity.pairings.map(\.label), ["within model"])
        let row = try XCTUnwrap(try rows(similarityField(root: root, channel: 0)).first { $0.label == "within model · CKA" })
        XCTAssertTrue(row.value.hasPrefix("most similar: t "), row.value)
        XCTAssertTrue(row.value.contains(", u "), row.value)
        XCTAssertTrue(row.value.hasSuffix("; 2 sites compared"), row.value)
    }

    /// Protects: of several reports of one pairing the newest build is read
    /// and the others named; each other pairing (another model, or the same
    /// two models in the other role order) is its own row group.
    /// Fails if: reports are merged across pairings, or the build order is
    /// ignored (the older build's file sorts first by path).
    func testOnePairingReadsTheNewestBuildAndNamesTheOthers() throws {
        let root = try folder()
        var older = try pairedReport(a: "bbbb", b: "aaaa", seed: 81)
        older["build"] = 10
        var newer = try pairedReport(a: "bbbb", b: "aaaa", seed: 82)
        newer["build"] = 12
        try write(older, name: "a-older.json", in: root)
        try write(newer, name: "b-newer.json", in: root)
        try write(try pairedReport(a: "aaaa", b: "bbbb", seed: 83), name: "c-reversed.json", in: root)
        let pairings = AblationInsightProducts.discover(root: root, subject: subject).representationSimilarity.pairings
        XCTAssertEqual(pairings.count, 2)
        let chosen = try XCTUnwrap(pairings.compactMap(\.lookup.located).first { $0.folder.lastPathComponent == "b-newer.json" })
        XCTAssertEqual(chosen.build, 12)
        XCTAssertEqual(chosen.notChosen.map(\.lastPathComponent), ["a-older.json"])
        XCTAssertTrue(pairings.compactMap(\.lookup.located).contains { $0.folder.lastPathComponent == "c-reversed.json" })
    }

    /// Protects: an edited report is refused by name — an `accepted` flag
    /// that disagrees with the report's own test r and threshold, a match
    /// outside the site's channels, roles out of the writer's order, a schema
    /// this build does not read — and files that are not reports are passed
    /// over while unparseable ones are named.
    /// Fails if: any of these checks is dropped (the edited report would be
    /// shown with numbers its own fields contradict).
    func testAnEditedReportIsRefusedByName() throws {
        let original = try pairedReport(a: "bbbb", b: "aaaa", seed: 91)
        func refusal(_ edit: (inout [String: Any]) throws -> Void) throws -> String {
            let root = try folder()
            var report = original
            try edit(&report)
            try write(report, name: "edited.json", in: root)
            let pairings = AblationInsightProducts.discover(root: root, subject: subject).representationSimilarity.pairings
            let lookup = try XCTUnwrap(pairings.first?.lookup)
            switch lookup {
            case .found(let located): return located.provenance
            case .notAvailable(let reason): return reason
            }
        }
        func editFirstMatch(_ report: inout [String: Any], _ edit: (inout [String: Any]) -> Void) throws {
            var matchings = try XCTUnwrap(report["matching"] as? [[String: Any]])
            var matches = try XCTUnwrap(matchings[0]["matches"] as? [[String: Any]])
            edit(&matches[0])
            matchings[0]["matches"] = matches
            report["matching"] = matchings
        }
        let flipped = try refusal { report in try editFirstMatch(&report) { $0["accepted"] = false } }
        XCTAssertTrue(flipped.contains("is not accepted at test r"), flipped)
        let outside = try refusal { report in try editFirstMatch(&report) { $0["b"] = 9 } }
        XCTAssertTrue(outside.contains("outside the kept channels"), outside)
        let roles = try refusal { report in
            var models = try XCTUnwrap(report["models"] as? [[String: Any]])
            models.swapAt(0, 1)
            report["models"] = models
        }
        XCTAssertTrue(roles.contains("lists roles"), roles)
        let squareRows = try refusal { report in
            var rows = try XCTUnwrap(report["rows"] as? [String: Any])
            rows["position_square"] = 1
            report["rows"] = rows
        }
        XCTAssertTrue(squareRows.contains("(position, square) rows"), squareRows)
        let schema = try refusal { $0["schema"] = RepresentationSimilarityCLI.schema + 1 }
        XCTAssertTrue(schema.contains("schema \(RepresentationSimilarityCLI.schema + 1)"), schema)

        let root = try folder()
        let reports = root.appendingPathComponent(RepresentationSimilarityReports.folderName)
        try FileManager.default.createDirectory(at: reports, withIntermediateDirectories: false)
        // An F3 manifest also says `kind: single`; it is no report.
        try writeJSON(["kind": "single", "sample": ["positions": 1]], to: reports.appendingPathComponent("manifest.json"))
        try Data("{ not json".utf8).write(to: reports.appendingPathComponent("broken.json"))
        let found = AblationInsightProducts.discover(root: root, subject: subject).representationSimilarity
        XCTAssertTrue(found.pairings.isEmpty)
        XCTAssertEqual(found.unreadable.count, 1)
        XCTAssertTrue(found.unreadable[0].hasPrefix("broken.json:"), found.unreadable[0])
        guard case .notAvailable(let reason) = similarityField(root: root, channel: 0) else { return XCTFail("no report of the model") }
        XCTAssertTrue(reason.contains("broken.json"), reason)
    }

    /// Protects: the median diagonal r the writer reports is computed by the
    /// one shared definition the reader checks it with.
    /// Fails if: the writer and `RepresentationSimilarity.median` diverge
    /// (the written value would differ from the recomputed one).
    func testTheWrittenMedianIsTheSharedMedian() throws {
        let report = try pairedReport(a: "bbbb", b: "aaaa", seed: 95)
        let matching = try XCTUnwrap((report["matching"] as? [[String: Any]])?.first)
        let diagonal = try XCTUnwrap(matching["diagonal_test_r"] as? [Any]).compactMap { $0 as? Double }
        // JSONSerialization may print a Double's last digit differently from
        // the shortest round-trip form, so the written median is compared
        // within the reader's own tolerance (1e-12 relative).
        let written = try XCTUnwrap(matching["median_diagonal_test_r"] as? Double)
        let shared = try XCTUnwrap(RepresentationSimilarity.median(diagonal))
        XCTAssertEqual(written, shared, accuracy: 1e-12 * max(1, abs(shared)))
        XCTAssertEqual(RepresentationSimilarity.median([3, 1, 2, 10]), 2.5)
        XCTAssertEqual(RepresentationSimilarity.median([5]), 5)
        XCTAssertNil(RepresentationSimilarity.median([]))
    }

    // MARK: - A4

    /// A lens folder (the command's summary keys, each record's statistics
    /// by `LogitLensCLI.recordSummary`) of a 3-block model holding `lenses`.
    private func writeLens(in root: URL, lenses: [String]) throws {
        let url = root.appendingPathComponent("lens")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        let state = try FENParser.parse("r3k2r/ppp2ppp/2n5/3pp3/3PP3/2N5/PPP2PPP/R3K2R w KQkq - 0 1")
        let accepted = try XCTUnwrap(LichessProbeData.parseUCI("c3d5"))
        let rows = subject.puzzles
        let probes = (0..<rows).map { TacticalProbe(name: "p\($0)", shortDescription: "p", category: .lichessFork, state: state, acceptable: [accepted]) }
        var policy = [Float](repeating: 0, count: rows * ChessNetwork.policySize)
        let right = PolicyEncoding.policyIndex(accepted, currentPlayer: .white)
        // The right move first on even rows, below every other move on odd ones.
        for row in 0..<rows { policy[row * ChessNetwork.policySize + right] = row % 2 == 0 ? 5 : -5 }
        var record = AblationPassRecord(classes: 3)
        try record.append(probes: probes[...], policy: policy, valueProbs: [Float](repeating: 1.0 / 3, count: rows * 3))
        let statistics = LogitLensCLI.recordSummary(record)
        let entries: [[String: Any]] = try lenses.map { name in
            let parts = name.split(separator: ".")
            let block = try XCTUnwrap(Int(parts[1].dropFirst("block".count)))
            let entry: [String: Any] = ["name": name, "kind": String(parts[0]), "block": block]
            return entry.merging(statistics) { own, _ in own }
        }
        try writeJSON(["schema": LogitLensCLI.schema, "kind": "logit_lens", "build": 1, "git": "g", "blocks": 3,
                       "model": ["file_sha256": subject.modelFileSHA256, "model_id": "m", "path": "/p"],
                       "set": ["label": "s", "fingerprint_sha256": subject.setFingerprintSHA256, "puzzles": rows],
                       "lenses": entries, "production": statistics], to: url.appendingPathComponent("summary.json"))
        for file in ["production"] + lenses {
            try AblationMapCLI.writeRecord(record, to: url.appendingPathComponent("\(file).bin"))
        }
    }

    /// Protects: a unit inside block i shows the raw and tuned lens at the
    /// state block i reads (block i − 1's) and the one it writes, with the
    /// lens run's own statistics, a lens not built named as such, block 0's
    /// input named as no lens's, and sites outside the blocks not available.
    /// Fails if: the block is taken from the wrong site, a missing lens shows
    /// numbers, or a site outside the blocks (the tower, the heads, an
    /// Engram branch) is mapped to a block.
    func testTheLensAtABlockShowsItsInputAndOutputStates() throws {
        let root = try folder()
        try writeLens(in: root, lenses: ["raw.block0", "raw.block1", "tuned.block1"])
        let products = AblationCardSources.Part.value(AblationInsightProducts.discover(root: root, subject: subject))
        guard case .rows(let rows) = AblationUnitCard.lensAtBlockField(site: "block1.mid", products: products) else {
            return XCTFail("block1.mid is inside block 1")
        }
        XCTAssertEqual(rows.map(\.label), ["Source", "raw · block 0 output (block 1's input)", "tuned · block 0 output (block 1's input)",
                                           "raw · block 1 output", "tuned · block 1 output", "Production"])
        XCTAssertEqual(rows[2].value, "not available: the lens run built no tuned.block0")
        XCTAssertTrue(rows[3].value.hasPrefix("top-1 50.0% · solved 5 of 10 · "), rows[3].value)
        guard case .rows(let first) = AblationUnitCard.lensAtBlockField(site: "block0.state", products: products) else {
            return XCTFail("block0.state is block 0's")
        }
        XCTAssertTrue(try XCTUnwrap(first.first { $0.label == "Input state" }).value.hasPrefix("not available:"))
        for outside in ["tower", "stem", "value.fc1", "engram.e0", "block3.state"] {
            guard case .notAvailable(let reason) = AblationUnitCard.lensAtBlockField(site: outside, products: products) else {
                return XCTFail("\(outside) is not a site of blocks 0-2")
            }
            XCTAssertTrue(reason.contains("is not a site of a block"), reason)
        }
        XCTAssertEqual(AblationUnitCard.block(ofSite: "block2.se.fc1", blocks: 3), 2)
        XCTAssertEqual(AblationUnitCard.block(ofSite: "block1.skip_proj", blocks: 3), 1)
        XCTAssertNil(AblationUnitCard.block(ofSite: "block2.state", blocks: 0))
    }

    // MARK: - A3

    private func writeLines(_ objects: [[String: Any]], to url: URL) throws {
        let lines = try objects.map { String(decoding: try JSONSerialization.data(withJSONObject: $0, options: [.sortedKeys]), as: UTF8.self) }
        try (lines.joined(separator: "\n") + "\n").write(to: url, atomically: false, encoding: .utf8)
    }

    /// A run with one pass, `stem.ch000` (zero).
    private func bareRun() throws -> AblationRun {
        let url = try folder("AblationRepresentationCardTests-run")
        try writeJSON(["schema": 2, "model_id": "m", "model_path": url.appendingPathComponent("missing.safetensors").path,
                       "model_file_sha256": "aaaa", "architecture": "a", "build": 1, "methods": ["zero"],
                       "set": ["id": "s", "puzzles": 100, "fingerprint_sha256": "ffff", "breakdown_fingerprint_sha256": "bbbb"],
                       "sites": [["id": "stem", "units": 2]], "units": ["stem.ch000"]],
                      to: url.appendingPathComponent("manifest.json"))
        let pass: [String: Any] = [
            "unit": "stem.ch000", "site": "stem", "index": 0, "members": NSNull(), "method": "zero",
            "puzzles": 100, "intactSolved": 50, "solved": 45, "lost": 4, "gained": 2, "mcnemarP": 0.5,
            "meanDeltaNLL": 0.01, "meanDeltaNLLInterval": ["low": 0.0, "high": 0.02], "deltaPElo": -3.0,
            "deltaPEloInterval": ["low": -6.0, "high": 0.0],
            "value": ["meanDelta": 0.0, "meanAbsoluteDelta": 0.0, "wilcoxonP": 1.0],
            "cells": [], "specialists": [], "deltaSolved": -5]
        try writeLines([pass], to: url.appendingPathComponent("units.jsonl"))
        try writeLines([["unit": "stem.ch000", "method": "zero", "cells": []]], to: url.appendingPathComponent("breakdowns.jsonl"))
        return try AblationRun.load(folder: url)
    }

    /// One probe as `ConceptProbeCLI` writes it, its metrics through
    /// `ConceptProbe.Metrics`'s own encoder.
    private func probe(_ label: String, binary: Bool, test: ConceptProbe.Metrics, weights: [Double]) throws -> [String: Any] {
        let encoded = try JSONSerialization.jsonObject(with: JSONEncoder().encode(test))
        return ["label": label, "binary": binary, "test": encoded, "control": encoded, "control_is_label": false,
                "selectivity_auroc": binary ? 0.0 as Any : NSNull() as Any, "selectivity_r2": 0.0, "weights": weights, "lambda": 1.0,
                "lambda_relative": 1e-3, "intercept": 0.0, "validation_sse_by_lambda": [1.0], "control_lambda": 1.0]
    }

    /// Protects: each probe row shows average precision with the label's
    /// prevalence (binary) or the mean absolute error (continuous) beside
    /// the headline score, and the input-only probe of the same label (the
    /// plan's control reported beside every result); the unit's weight is
    /// still named.
    /// Fails if: AP, prevalence, MAE or the input-only score is dropped, or
    /// the input-only score is read from another label.
    func testProbeRowsShowPrecisionErrorAndTheInputOnlyControl() throws {
        let root = try folder()
        let url = root.appendingPathComponent("probes")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        try writeJSON(["schema": ConceptProbeCLI.schema, "kind": "concept_probes", "build": 7, "git": "g",
                       "model": ["file_sha256": "aaaa", "model_id": "m", "path": "/p"], "readback_difference_allowed": []],
                      to: url.appendingPathComponent("manifest.json"))
        let binary = ConceptProbe.Metrics(rows: 10, prevalence: 0.25, auroc: 0.9, averagePrecision: 0.7, r2: 0.3, meanAbsoluteError: 0.2)
        let continuous = ConceptProbe.Metrics(rows: 10, prevalence: nil, auroc: nil, averagePrecision: nil, r2: 0.45, meanAbsoluteError: 0.125)
        let inputBinary = ConceptProbe.Metrics(rows: 10, prevalence: 0.25, auroc: 0.6, averagePrecision: 0.4, r2: 0.1, meanAbsoluteError: 0.3)
        let inputContinuous = ConceptProbe.Metrics(rows: 10, prevalence: nil, auroc: nil, averagePrecision: nil, r2: 0.05,
                                                   meanAbsoluteError: 0.5)
        let sites: [[String: Any]] = [
            ["site": "input", "units": 2, "squares": 64,
             "square_labels": [try probe("attacked", binary: true, test: inputBinary, weights: [1, 1])],
             "position_labels": [try probe("material", binary: false, test: inputContinuous, weights: [1, 1])]],
            ["site": "stem", "units": 2, "squares": 64,
             "square_labels": [try probe("attacked", binary: true, test: binary, weights: [0.5, -1])],
             "position_labels": [try probe("material", binary: false, test: continuous, weights: [2, 1])]],
        ]
        try writeJSON(["sites": sites], to: url.appendingPathComponent("probes.json"))
        let run = try bareRun()
        let pass = try XCTUnwrap(run.passes.first)
        let products = AblationInsightProducts.discover(root: root, subject: subject)
        guard case .rows(let rows) = AblationUnitCard.probesField(pass: pass, products: .value(products)) else {
            return XCTFail("the probes cover stem")
        }
        let attacked = try XCTUnwrap(rows.first { $0.label == "attacked" })
        XCTAssertTrue(attacked.value.hasPrefix("test AUROC 0.900, AP 0.700 at prevalence 0.250 (control AUROC 0.900"), attacked.value)
        XCTAssertTrue(attacked.value.contains("input-only AUROC 0.600)"), attacked.value)
        XCTAssertTrue(attacked.value.contains("weight of stem.ch000 +0.5, rank 2 of 2 by |w|"), attacked.value)
        let material = try XCTUnwrap(rows.first { $0.label == "material" })
        XCTAssertTrue(material.value.hasPrefix("test R² 0.450, MAE 0.125 (control R² 0.450"), material.value)
        XCTAssertTrue(material.value.contains("input-only R² 0.050)"), material.value)
        XCTAssertEqual(AblationUnitCard.inputOnlyScore(label: "pinned", site: "stem", inputProbes: products.conceptProbes.located?.value.site("input")),
                       "input-only: the input site has no pinned probe")
        XCTAssertEqual(AblationUnitCard.inputOnlyScore(label: "material", site: "stem", inputProbes: nil),
                       "input-only: the probes hold no input site")
        XCTAssertEqual(AblationUnitCard.inputOnlyScore(label: "material", site: "input", inputProbes: nil),
                       "this site is the input-only probe")
    }

    // MARK: - The card

    /// Protects: the unit card's site fields are there for every pass and say
    /// why when no product exists (never blank), render, and are part of the
    /// card's exports.
    /// Fails if: a missing product yields rows or an empty reason, or the
    /// exports omit the site fields.
    @MainActor
    func testTheSiteFieldsSayWhyAndAreExported() throws {
        let run = try bareRun()
        let sources = AblationCardSources.load(run: run, index: nil, insightRoot: try folder("AblationRepresentationCardTests-insight"))
        let pass = try XCTUnwrap(run.passes.first)
        let card = AblationUnitCard.make(run: run, pass: pass, statistics: .absent("none"), quiet: .absent("none"),
                                         similarity: .failed("none"), propagation: .absent("none"), sources: sources)
        XCTAssertEqual(card.siteSections.map(\.title), ["Lens at its block (A4)", "Representation similarity (A8)"])
        for section in card.siteSections {
            guard case .notAvailable(let reason) = section.field else { return XCTFail("\(section.title) has no producer") }
            XCTAssertFalse(reason.isEmpty, section.title)
        }
        XCTAssertEqual(card.exportContent.sections.map(\.title), (card.sections + card.siteSections).map(\.title))
        let loading = AblationUnitCard.awaitingSelection(run: run, pass: pass, sources: nil)
        XCTAssertTrue(loading.siteSections.allSatisfy { $0.field == .loading })
        XCTAssertFalse(try AblationExport.png(AblationCardSectionsView(title: card.siteTitle, sections: card.siteSections)
            .frame(width: 600)).isEmpty)
    }
}
