import SwiftUI
import XCTest
@testable import DrewsChessMachine

/// A11's cards (`NETWORK_INSIGHT_PLAN.md` phase 10, V-A11): every field shows
/// its producer's numbers or "not available: <reason>", the numbers equal the
/// views and products they summarize, products are found for the run's own
/// model and set only, and the multi-run loader places maps by their model's
/// lineage. The real-data test reads map 4 and its products where this Mac
/// holds them.
final class AblationCardTests: XCTestCase {

    private func folder(_ name: String = "AblationCardTests") throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(name)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return url
    }

    private func writeJSON(_ object: Any, to url: URL) throws {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]).write(to: url)
    }

    private func writeLines(_ objects: [[String: Any]], to url: URL) throws {
        let lines = try objects.map { String(decoding: try JSONSerialization.data(withJSONObject: $0, options: [.sortedKeys]), as: UTF8.self) }
        try (lines.joined(separator: "\n") + "\n").write(to: url, atomically: false, encoding: .utf8)
    }

    private func pass(_ unit: String, site: String, index: Int?, method: String, solved: Int) -> [String: Any] {
        ["unit": unit, "site": site, "index": index ?? NSNull(), "members": NSNull(), "method": method,
         "puzzles": 100, "intactSolved": 50, "solved": solved, "lost": 4, "gained": 2, "mcnemarP": 0.5,
         "meanDeltaNLL": 0.01, "meanDeltaNLLInterval": ["low": 0.0, "high": 0.02], "deltaPElo": -3.0,
         "deltaPEloInterval": ["low": -6.0, "high": 0.0],
         "value": ["meanDelta": 0.0, "meanAbsoluteDelta": 0.0, "wilcoxonP": 1.0],
         "cells": [], "specialists": [], "deltaSolved": solved - 50]
    }

    // MARK: - Products

    /// One saliency line, written by the command's own writer
    /// (`SaliencySummary.puzzleLine`), for puzzle `index`.
    private func saliencyLine(index: Int, mark: Double) throws -> [String: Any] {
        let state = try FENParser.parse("r3k2r/ppp2ppp/2n5/3pp3/3PP3/2N5/PPP2PPP/R3K2R w KQkq - 0 1")
        let accepted = try XCTUnwrap(LichessProbeData.parseUCI("c3d5"))
        let probe = TacticalProbe(name: "p\(index)", shortDescription: "p", category: .lichessFork, state: state, acceptable: [accepted])
        let rival = try XCTUnwrap(MoveGenerator.legalMoves(for: state).first { $0.uci == "a2a3" })
        let target = try XCTUnwrap(SaliencyCLI.target(index: index, probe: probe,
                                                      rival: UInt16(PolicyEncoding.policyIndex(rival, currentPlayer: .white)),
                                                      encoding: .basic30))
        var values = [Double?](repeating: nil, count: 64)
        values[35] = mark
        let maps = SaliencyCLI.Maps(occlusionBaseline: 1, editBaseline: 1.5, occlusion: values, edits: values,
                                    editStatus: Array(repeating: .empty, count: 64), gradientTimesInput: values, wholeBoard: 0.25,
                                    gradientMargin: 1, gradientSolved: false, continuousPlaneGradient: 0,
                                    continuousPlaneFiniteDifference: 0, solutionPolicyIndex: target.accepted[0].policyIndex)
        return SaliencySummary.puzzleLine(target: target, trained: maps, random: maps, productionFrozen: 0.5, themes: ["fork"],
                                          rating: 1500, encoding: .basic30)
    }

    private func writeSaliency(in root: URL, name: String, build: Int, model: String, set: String, mark: Double,
                               schema: Int = SaliencyCLI.schema, sanityPassed: Bool = true) throws {
        let url = root.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        try writeJSON(["schema": schema, "build": build, "git": "g", "model_file_sha256": model, "set_fingerprint_sha256": set,
                       "puzzles": 1, "trunk_only": false, "occlusion": "the square's per-square planes zeroed"],
                      to: url.appendingPathComponent("manifest.json"))
        try writeLines([try saliencyLine(index: 3, mark: mark)], to: url.appendingPathComponent("puzzles.jsonl"))
        // The three verdicts as `SaliencySummary` writes them.
        try writeJSON(["sanity_check": ["passed": sanityPassed], "finite_difference": ["passed": true],
                       "fp32_vs_production": ["within_bound": true]], to: url.appendingPathComponent("summary.json"))
    }

    private let subject = AblationInsightProducts.Subject(modelFileSHA256: "aaaa", modelID: "m", trainerStep: 100, setID: "s",
                                                           setFingerprintSHA256: "ffff", puzzles: 10)

    /// Protects: a card shows a product only when the product's own manifest
    /// names the run's model file and set, and of several such folders the
    /// newest build's (the others named, never silently merged); pilot
    /// folders match no product.
    /// Fails if: the model or set check is dropped (a newer product of another
    /// model or set would be chosen), the build order is reversed or replaced
    /// by path order (the older build's path sorts first), or equal builds
    /// are not broken by path.
    func testProductsAreTheSubjectsOwnAndTheNewestBuildIsRead() throws {
        let root = try folder()
        try writeSaliency(in: root, name: "a-old", build: 10, model: "aaaa", set: "ffff", mark: 0.1)
        try writeSaliency(in: root, name: "c-tie", build: 12, model: "aaaa", set: "ffff", mark: 0.5)
        try writeSaliency(in: root, name: "b-new", build: 12, model: "aaaa", set: "ffff", mark: 0.2)
        try writeSaliency(in: root, name: "other-model", build: 20, model: "bbbb", set: "ffff", mark: 0.3)
        try writeSaliency(in: root, name: "other-set", build: 30, model: "aaaa", set: "eeee", mark: 0.4)
        let pilot = root.appendingPathComponent("pilot")
        try FileManager.default.createDirectory(at: pilot, withIntermediateDirectories: false)
        try writeJSON(["chunk": 512], to: pilot.appendingPathComponent("pilot-512.json"))

        let products = AblationInsightProducts.discover(root: root, subject: subject)
        let located = try XCTUnwrap(products.saliency.located)
        XCTAssertEqual(located.folder.lastPathComponent, "b-new")
        XCTAssertEqual(located.build, 12)
        XCTAssertEqual(located.notChosen.map(\.lastPathComponent), ["c-tie", "a-old"])
        let line = try XCTUnwrap(located.value.lines[3])
        XCTAssertEqual(line.trained.edits[35], 0.2)
        XCTAssertEqual(line.rival, "a2a3")
        for lookup in [products.logitLens.located == nil, products.conceptProbes.located == nil,
                       products.headAgreement.located == nil, products.history.located == nil] {
            XCTAssertTrue(lookup, "a fixture without those products must find none")
        }
        guard case .notAvailable(let reason) = products.logitLens else { return XCTFail("the lens must be not available") }
        XCTAssertTrue(reason.contains("logit lens"), reason)
    }

    /// Protects: a saliency file whose line count disagrees with its
    /// manifest is refused by name, not shown partly.
    /// Fails if: the reader accepts a truncated or padded file.
    func testASaliencyFileShorterThanItsManifestIsRefused() throws {
        let root = try folder()
        try writeSaliency(in: root, name: "short", build: 12, model: "aaaa", set: "ffff", mark: 0.2)
        try writeSaliency(in: root, name: "older", build: 11, model: "aaaa", set: "ffff", mark: 0.1)
        try writeJSON(["schema": SaliencyCLI.schema, "build": 12, "git": "g", "model_file_sha256": "aaaa",
                       "set_fingerprint_sha256": "ffff", "puzzles": 2, "trunk_only": false, "occlusion": "x"],
                      to: root.appendingPathComponent("short/manifest.json"))
        let products = AblationInsightProducts.discover(root: root, subject: subject)
        guard case .notAvailable(let reason) = products.saliency else { return XCTFail("a short file must be refused") }
        XCTAssertTrue(reason.contains("1 puzzles; its manifest says 2"), reason)
        // A newest folder missing its data file is reported, never passed
        // over for the older build.
        try FileManager.default.removeItem(at: root.appendingPathComponent("short/puzzles.jsonl"))
        guard case .notAvailable(let missing) = AblationInsightProducts.discover(root: root, subject: subject).saliency else {
            return XCTFail("the newest folder without its data must be reported")
        }
        XCTAssertTrue(missing.contains("has no puzzles.jsonl"), missing)
    }

    private func probe(_ label: String, weights: [Double]) -> [String: Any] {
        let metrics: [String: Any] = ["rows": 10, "prevalence": 0.5, "auroc": 0.9, "average_precision": 0.8, "r2": 0.4, "mae": 0.1]
        return ["label": label, "binary": true, "test": metrics, "control": metrics, "control_is_label": false,
                "selectivity_auroc": 0.2, "selectivity_r2": 0.1, "weights": weights, "lambda": 1.0, "lambda_relative": 1e-3,
                "intercept": 0.0, "validation_sse_by_lambda": [1.0], "control_lambda": 1.0]
    }

    /// Protects: the concept-probe reader takes the command's layout as
    /// written — a site without squares (value.fc1) has no square labels, not
    /// an empty list — and refuses a probe whose weights do not cover the
    /// site's units (a weight read for a unit would come from another).
    /// Fails if: a square-less site makes the whole product unreadable, or a
    /// short weight vector is accepted.
    func testConceptProbesReadSquarelessSitesAndRefuseShortWeights() throws {
        let root = try folder()
        let url = root.appendingPathComponent("probes")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        try writeJSON(["schema": ConceptProbeCLI.schema, "kind": "concept_probes", "build": 7, "git": "g",
                       "model": ["file_sha256": "aaaa", "model_id": "m", "path": "/p"], "readback_difference_allowed": [String]()],
                      to: url.appendingPathComponent("manifest.json"))
        let sites: [[String: Any]] = [
            ["site": "stem", "units": 2, "squares": 64, "square_labels": [probe("empty", weights: [0.5, -1])],
             "position_labels": [probe("in_check", weights: [1, 2])]],
            ["site": "value.fc1", "units": 2, "squares": 1, "position_labels": [probe("in_check", weights: [3, 4])]],
        ]
        try writeJSON(["sites": sites], to: url.appendingPathComponent("probes.json"))
        let located = try XCTUnwrap(AblationInsightProducts.discover(root: root, subject: subject).conceptProbes.located)
        XCTAssertEqual(located.value.site("stem")?.probes.map(\.label), ["empty", "in_check"])
        XCTAssertNil(located.value.site("value.fc1")?.squareLabels)
        XCTAssertEqual(located.value.site("value.fc1")?.probes.first?.weights, [3, 4])

        var short = sites
        short[1]["position_labels"] = [probe("in_check", weights: [3])]
        try writeJSON(["sites": short], to: url.appendingPathComponent("probes.json"))
        guard case .notAvailable(let reason) = AblationInsightProducts.discover(root: root, subject: subject).conceptProbes else {
            return XCTFail("a short weight vector must be refused")
        }
        XCTAssertTrue(reason.contains("1 weights for 2 units"), reason)
    }

    /// A lens folder: its summary (the command's keys) and the records it
    /// lists, each `rows` rows.
    /// A lens folder: its summary (the command's keys, each record's
    /// statistics by the command's `recordSummary`) and the records it lists,
    /// each `rows` rows, the right move's logit `logit` (rank 1 above 0).
    private func writeLens(in root: URL, name: String, build: Int, lenses: [[String: Any]], rows: Int,
                           schema: Int = LogitLensCLI.schema) throws {
        let url = root.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        let record = try lensRecord(rows: rows, logit: 0)
        let statistics = LogitLensCLI.recordSummary(record)
        try writeJSON(["schema": schema, "kind": "logit_lens", "build": build, "git": "g", "blocks": 2,
                       "model": ["file_sha256": "aaaa", "model_id": "m", "path": "/p"],
                       "set": ["label": "s", "fingerprint_sha256": "ffff", "puzzles": rows],
                       "lenses": lenses.map { $0.merging(statistics) { own, _ in own } }, "production": statistics],
                      to: url.appendingPathComponent("summary.json"))
        for file in ["production"] + lenses.compactMap({ $0["name"] as? String }) {
            try AblationMapCLI.writeRecord(record, to: url.appendingPathComponent("\(file).bin"))
        }
    }

    /// A record of `rows` copies of one puzzle whose right move (c3d5) has
    /// logit `logit` and every other move 0.
    private func lensRecord(rows: Int, logit: Float) throws -> AblationPassRecord {
        let state = try FENParser.parse("r3k2r/ppp2ppp/2n5/3pp3/3PP3/2N5/PPP2PPP/R3K2R w KQkq - 0 1")
        let accepted = try XCTUnwrap(LichessProbeData.parseUCI("c3d5"))
        let probes = (0..<rows).map { TacticalProbe(name: "p\($0)", shortDescription: "p", category: .lichessFork, state: state, acceptable: [accepted]) }
        var policy = [Float](repeating: 0, count: rows * ChessNetwork.policySize)
        let right = PolicyEncoding.policyIndex(accepted, currentPlayer: .white)
        for row in 0..<rows { policy[row * ChessNetwork.policySize + right] = logit }
        var record = AblationPassRecord(classes: 3)
        try record.append(probes: probes[...], policy: policy, valueProbs: [Float](repeating: 1.0 / 3, count: rows * 3))
        return record
    }

    /// Protects: a newest lens folder whose lens list is malformed (a block
    /// that is not a number) is reported, never passed over for an older valid
    /// build.
    /// Fails if: identification decodes the whole summary (the malformed one
    /// would throw there and the older folder would be read).
    func testAMalformedNewestLensIsReportedNotReplaced() throws {
        let root = try folder()
        try writeLens(in: root, name: "a-old", build: 10, lenses: [["name": "raw.block1", "kind": "raw", "block": 1]], rows: 10)
        try writeLens(in: root, name: "b-new", build: 12, lenses: [["name": "raw.block0", "kind": "raw", "block": "zero"]], rows: 10)
        guard case .notAvailable(let reason) = AblationInsightProducts.discover(root: root, subject: subject).logitLens else {
            return XCTFail("the newest folder's malformed list must be reported")
        }
        XCTAssertTrue(reason.contains("b-new") && reason.contains("is unreadable"), reason)
    }

    // MARK: - Not available

    /// A run folder with summaries and nothing else: no index, no model file,
    /// no analysis products, breakdowns without contrasts.
    private func bareRun(puzzles: Int = 100) throws -> AblationRun {
        let url = try folder("AblationCardTests-run")
        try writeJSON(["schema": 2, "model_id": "m", "model_path": url.appendingPathComponent("missing.safetensors").path,
                       "model_file_sha256": "aaaa", "architecture": "a", "build": 1, "methods": ["zero", "mean"],
                       "set": ["id": "s", "puzzles": puzzles, "fingerprint_sha256": "ffff", "breakdown_fingerprint_sha256": "bbbb"],
                       "sites": [["id": "stem", "units": 2]], "units": ["stem.ch000"]],
                      to: url.appendingPathComponent("manifest.json"))
        try writeLines([pass("stem.ch000", site: "stem", index: 0, method: "zero", solved: 45)], to: url.appendingPathComponent("units.jsonl"))
        try writeLines([["unit": "stem.ch000", "method": "zero", "cells": []]], to: url.appendingPathComponent("breakdowns.jsonl"))
        return try AblationRun.load(folder: url)
    }

    /// Protects V-A11's second bullet: for a run lacking every producer, each
    /// card field renders its "not available: <reason>" state (a reason, never
    /// a blank, a zero or a default), the ablation field still shows the
    /// run's own pass, and the missing method is named.
    /// Fails if: a missing producer yields rows, an empty reason, or the
    /// sources load throws instead of saying why.
    @MainActor
    func testEveryFieldOfARunWithoutProducersSaysWhyItIsNotAvailable() throws {
        let run = try bareRun()
        let sources = AblationCardSources.load(run: run, index: nil, insightRoot: try folder("AblationCardTests-insight"))
        XCTAssertNotNil(sources.model.reason, "a missing model file cannot be identified")
        let pass = try XCTUnwrap(run.passes.first)
        let unit = AblationUnitCard.make(run: run, pass: pass, statistics: .absent("no statistics for stem"),
                                         quiet: .absent("no feature cards for stem"), similarity: .failed("no similarity file"),
                                         propagation: .absent("no propagation product"), sources: sources)
        XCTAssertEqual(unit.sections.count, 8)
        guard case .rows(let ablation) = unit.sections[0].field else { return XCTFail("the ablation field always has the pass") }
        XCTAssertEqual(ablation.first?.label, "zero · Solved")
        XCTAssertTrue(ablation.contains { $0.label == "mean" && $0.value.hasPrefix("not available: the run has no mean pass") })
        for section in unit.sections.dropFirst() {
            guard case .notAvailable(let reason) = section.field else { return XCTFail("\(section.title) must be not available") }
            XCTAssertFalse(reason.isEmpty, section.title)
            XCTAssertEqual(section.field.placeholder, "not available: \(reason)")
        }
        let puzzle = AblationPuzzleCard.make(run: run, puzzle: 0, sources: sources)
        guard case .notAvailable(let reason) = puzzle.sections.first?.field else { return XCTFail("no index: no puzzle") }
        XCTAssertTrue(reason.contains("cannot be read"), reason)
        XCTAssertNil(puzzle.board)
        let microscope = PositionMicroscopeCard.sections(.notRun, selectedMove: nil, matchingPuzzles: [])
        XCTAssertTrue(microscope.allSatisfy { if case .notAvailable = $0.field { return true } else { return false } })
        // Each state renders (the sections view draws placeholders as text).
        for sections in [unit.sections, puzzle.sections, microscope] {
            XCTAssertFalse(try AblationExport.png(AblationCardSectionsView(title: "t", sections: sections).frame(width: 600)).isEmpty)
        }
    }

    /// Protects: a run whose solved bits are missing still shows its
    /// puzzle — `puzzles.json` read alone — with the producers it lacks each
    /// named, and the breaking units (the bits' one consumer) not available.
    /// Fails if: a missing index suppresses the whole puzzle card, or a
    /// missing producer yields rows.
    @MainActor
    func testAPuzzleOfARunWithoutSolvedBitsShowsWhatItHas() throws {
        let run = try bareRun(puzzles: 1)
        let state = try FENParser.parse("r3k2r/ppp2ppp/2n5/3pp3/3PP3/2N5/PPP2PPP/R3K2R w KQkq - 0 1")
        try writePuzzles([state], in: run.folder, fingerprint: "ffff")
        let sources = AblationCardSources.load(run: run, index: nil, insightRoot: try folder("AblationCardTests-insight"))
        XCTAssertNotNil(sources.index.reason)
        let card = AblationPuzzleCard.make(run: run, puzzle: 0, sources: sources)
        XCTAssertEqual(card.board, state.board)
        XCTAssertEqual(card.fen, sources.puzzle(0)?.fen)
        guard case .rows(let rows) = card.sections[0].field else { return XCTFail("the puzzle is readable") }
        XCTAssertEqual(rows.first { $0.label == "Right move(s)" }?.value, "c3d5")
        XCTAssertEqual(rows.first { $0.label == "Tags" }?.value, "none")
        for section in card.sections.dropFirst() where section.title != "Units whose removal breaks it" {
            guard case .notAvailable(let reason) = section.field else { return XCTFail("\(section.title) has no producer") }
            XCTAssertFalse(reason.isEmpty, section.title)
        }
        // The breaking units name the open map's own missing index.
        guard case .rows(let breaking) = card.sections[4].field else { return XCTFail("each map is listed") }
        XCTAssertTrue(breaking[0].value.hasPrefix("not available:"), breaking[0].value)
        // The PNG draws the bare position when there is no saliency map.
        let export = AblationPuzzleCardHeaderView.export(card)
        XCTAssertEqual(export.boards.count, 1)
        XCTAssertNil(export.boards.first?.map)
        XCTAssertFalse(try AblationExport.png(AblationCardExportView(content: export)).isEmpty)
        // Without a position the maps are still drawn, over an empty board.
        let map = AblationPuzzleCard.SaliencyMap(method: "edits", values: Array(repeating: 0.1, count: 64))
        let unparsed = AblationCardExportContent(title: "t", sections: [], pieces: nil, saliency: [map])
        XCTAssertEqual(unparsed.boards.map(\.map), [map])
    }

    /// `states` as the run's `puzzles.json` (the app's own writer), each
    /// accepting c3d5 (the set file's first move here). The header's and the
    /// run manifest's breakdown fingerprint are the rows' own
    /// (`AblationRunFolder.breakdownFingerprint`), or both `claimedBreakdown`.
    private func writePuzzles(_ states: [GameState], in runFolder: URL, fingerprint: String,
                              claimedBreakdown: String? = nil) throws {
        let accepted = try XCTUnwrap(LichessProbeData.parseUCI("c3d5"))
        let probes = states.enumerated().map { k, state in
            TacticalProbe(name: "p\(k)", shortDescription: "p", category: .lichessFork, state: state, acceptable: [accepted])
        }
        func index(_ breakdown: String) -> AblationRunFolder.PuzzleIndex {
            AblationRunFolder.PuzzleIndex(probes: probes, metadata: [:], set: AblationRunFolder.SetIdentity(
                id: "s", fingerprintSHA256: fingerprint, puzzles: states.count, breakdownFingerprintSHA256: breakdown))
        }
        let rows = index("").puzzles.map { AblationSummary.Puzzle(category: $0.category, rating: $0.rating, tags: $0.tags) }
        let breakdown = claimedBreakdown ?? AblationRunFolder.breakdownFingerprint(rows)
        try index(breakdown).encoded().write(to: AblationRunFolder.puzzlesURL(runFolder))
        let manifestURL = runFolder.appendingPathComponent("manifest.json")
        var manifest = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any])
        var set = try XCTUnwrap(manifest["set"] as? [String: Any])
        set["breakdown_fingerprint_sha256"] = breakdown
        manifest["set"] = set
        try writeJSON(manifest, to: manifestURL)
    }

    /// Protects: `puzzles.json` read without the index is refused unless it
    /// is the run's set, as the index loader refuses it.
    /// Fails if: another set's puzzles are shown beside this run's rows.
    func testPuzzlesOfAnotherSetAreRefused() throws {
        let run = try bareRun(puzzles: 1)
        try writePuzzles([try FENParser.parse("r3k2r/ppp2ppp/2n5/3pp3/3PP3/2N5/PPP2PPP/R3K2R w KQkq - 0 1")], in: run.folder,
                         fingerprint: "zzzz")
        let sources = AblationCardSources.load(run: run, index: nil, insightRoot: try folder("AblationCardTests-insight"))
        let reason = try XCTUnwrap(sources.puzzles.reason)
        XCTAssertTrue(reason.contains("differs from this one"), reason)
        guard case .notAvailable = AblationPuzzleCard.make(run: run, puzzle: 0, sources: sources).sections[0].field else {
            return XCTFail("no puzzle of another set")
        }
    }

    /// Protects: the microscope finds a run puzzle by the state the network
    /// reads — the halfmove clock included — and keeps every puzzle of one
    /// position.
    /// Fails if: the clock is dropped from the match (the third puzzle would
    /// join the first two) or a repeated position overwrites the other.
    func testPuzzlesArePlacedByTheStateTheNetworkReads() throws {
        let run = try bareRun(puzzles: 3)
        let fen = "r3k2r/ppp2ppp/2n5/3pp3/3PP3/2N5/PPP2PPP/R3K2R w KQkq - 0 1"
        let first = try FENParser.parse(fen), later = try FENParser.parse(fen.replacingOccurrences(of: "- 0 1", with: "- 7 12"))
        try writePuzzles([first, first, later], in: run.folder, fingerprint: "ffff")
        let sources = AblationCardSources.load(run: run, index: nil, insightRoot: try folder("AblationCardTests-insight"))
        XCTAssertEqual(sources.puzzlesByPosition[AblationCardSources.PositionMatch(first)], [0, 1])
        XCTAssertEqual(sources.puzzlesByPosition[AblationCardSources.PositionMatch(later)], [2])
    }

    /// Protects: the microscope's puzzle-only fields appear only for a
    /// selected move on a run puzzle's position (one puzzle: its card; two:
    /// named, not guessed), and the accepted-move field says whether the
    /// puzzle accepts the selection; otherwise each says why not.
    /// Fails if: the fields show without a selection, or with a selection on
    /// a free position, or an ambiguous position picks one puzzle.
    func testMicroscopePuzzleOnlyFieldsNeedASelectionAndOneRunPuzzle() {
        let puzzle = AblationRunFolder.IndexedPuzzle(index: 7, id: "x", name: "p", fen: "f", accepted: ["e2e4"], rating: nil,
                                                     category: "lichessFork", tags: [])
        let other = AblationRunFolder.IndexedPuzzle(index: 9, id: "y", name: "q", fen: "f", accepted: ["d2d4"], rating: nil,
                                                    category: "lichessFork", tags: [])
        func fields(_ move: String?, _ matching: [AblationRunFolder.IndexedPuzzle]) -> (AblationCardField, AblationCardField) {
            let sections = PositionMicroscopeCard.sections(.notRun, selectedMove: move, matchingPuzzles: matching)
            return (sections[3].field, sections[4].field)
        }
        XCTAssertEqual(fields(nil, []).0, .notAvailable("no move selected: the target is production's top move"))
        XCTAssertEqual(fields(nil, [puzzle]).1, .notAvailable("no move selected: the puzzle-only fields need one"))
        XCTAssertEqual(fields("e2e4", []).1, .notAvailable("the position is not a puzzle of this run"))
        guard case .rows(let accepted) = fields("e2e4", [puzzle]).0, case .rows(let link) = fields("e2e4", [puzzle]).1 else {
            return XCTFail("a selection on a run puzzle fills both fields")
        }
        XCTAssertEqual(accepted.last?.value, "accepts e2e4; the selected move is an accepted answer")
        XCTAssertTrue(link[0].value.contains("puzzle 7"))
        guard case .rows(let rejected) = fields("a2a3", [puzzle]).0 else { return XCTFail("a selection is always shown") }
        XCTAssertEqual(rejected.last?.value, "accepts e2e4; the selected move is not an accepted answer")
        guard case .notAvailable(let ambiguous) = fields("e2e4", [puzzle, other]).1 else { return XCTFail("two puzzles are named") }
        XCTAssertTrue(ambiguous.contains("2 puzzles of this run (7, 9)"), ambiguous)
    }

    /// Protects: `puzzles.json` read without the index is refused when its
    /// rows are another breakdown than the run's, whatever its header claims
    /// (the fingerprint is computed from the rows, as the index loader does).
    /// Fails if: the card trusts the header's breakdown fingerprint.
    func testPuzzlesWhoseRowsAreAnotherBreakdownAreRefused() throws {
        let run = try bareRun(puzzles: 1)
        try writePuzzles([try FENParser.parse("r3k2r/ppp2ppp/2n5/3pp3/3PP3/2N5/PPP2PPP/R3K2R w KQkq - 0 1")], in: run.folder,
                         fingerprint: "ffff", claimedBreakdown: "bbbb")
        let sources = AblationCardSources.load(run: run, index: nil, insightRoot: try folder("AblationCardTests-insight"))
        let reason = try XCTUnwrap(sources.puzzles.reason, "rows of another breakdown under the run's header")
        XCTAssertTrue(reason.contains("breakdown fingerprint"), reason)
    }

    // MARK: - Products of another run or a failed check

    /// Protects: a unit card's neighbour shows the percentile the
    /// similarity functions computed (0…100), as the detail view shows it.
    /// Fails if: the card scales it again (99.5 shown as 9950).
    func testANeighboursPercentileIsShownAsTheDetailShowsIt() throws {
        let run = try bareRun()
        let pass = try XCTUnwrap(run.passes.first)
        let unit = { (name: String, index: Int) in
            AblationSimilarity.Header.Unit(name: name, site: "stem", space: .policy, defined: true, residualDefined: true,
                                           index: index, lost: 1, gained: 1)
        }
        let header = AblationSimilarity.Header(
            schema: AblationSimilarity.schema, method: "zero", subset: .all, puzzles: 100, puzzleRowsSHA256: "",
            setFingerprintSHA256: "ffff", modelFileSHA256: "aaaa", build: 1, git: "g",
            units: [unit("stem.ch000", 0), unit("stem.ch001", 1)], sites: [.init(site: "stem", coordinateGroup: nil)],
            components: [], baselines: [.init(space: .policy, raw: [0, 1], residual: [0, 1])], clusters: [], records: [])
        let file = AblationSimilarity.File(header: header, raw: [1, 0.5, 0.5, 1], residual: [1, 0.5, 0.5, 1])
        guard case .rows(let rows) = AblationUnitCard.similarityField(.loaded(file, residualized: true), run: run, pass: pass) else {
            return XCTFail("a defined neighbour is listed")
        }
        let row = try XCTUnwrap(rows.first { $0.label == "stem.ch001" })
        XCTAssertTrue(row.value.contains("percentile 50.0%"), row.value)
    }

    /// Protects: the unit card's theme section lists every flagged contrast
    /// the summaries store, a side-to-move specialist included (the Ablation
    /// section and overall stats list it).
    /// Fails if: the profile keeps only categories, tags and rating bands.
    func testASideToMoveSpecialistIsInTheThemeProfile() throws {
        let bare = try bareRun()
        let cell: [String: Any] = ["kind": AblationSummary.Kind.sideToMove, "key": "white", "puzzles": 60, "intactSolved": 30,
                                   "solved": 20, "lost": 10, "gained": 0, "deltaSolveRate": -10.0 / 60, "mcnemarP": 0.002,
                                   "meanDeltaNLL": 0.1, "small": false, "q": 0.01, "flagged": true]
        let contrast: [String: Any] = ["kind": AblationSummary.Kind.sideToMove, "key": "white", "contrast": -0.15, "p": 0.001,
                                       "q": 0.01, "flagged": true]
        try writeLines([["unit": "stem.ch000", "method": "zero", "cells": [cell], "contrasts": [contrast]]],
                       to: bare.folder.appendingPathComponent("breakdowns.jsonl"))
        let run = try AblationRun.load(folder: bare.folder)
        guard case .rows(let rows) = AblationUnitCard.themesField(run: run, pass: try XCTUnwrap(run.passes.first)) else {
            return XCTFail("contrasts are recorded")
        }
        XCTAssertTrue(rows[0].value.hasSuffix("1 specialist"), rows[0].value)
        XCTAssertTrue(rows.contains { $0.label == "white to move" }, "\(rows.map(\.label))")
    }

    /// Protects: a probe of a site whose F3 readback network differed from
    /// production (allowed by name) says so on the card, as the R7 rows say
    /// it for the same condition.
    /// Fails if: the card drops the manifest's `readback_difference_allowed`.
    func testAProbeSiteWhoseReadbackDifferedSaysSo() throws {
        let root = try folder()
        let url = root.appendingPathComponent("probes")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        try writeJSON(["schema": ConceptProbeCLI.schema, "kind": "concept_probes", "build": 7, "git": "g",
                       "model": ["file_sha256": "aaaa", "model_id": "m", "path": "/p"], "readback_difference_allowed": ["stem"]],
                      to: url.appendingPathComponent("manifest.json"))
        try writeJSON(["sites": [["site": "stem", "units": 2, "squares": 64, "square_labels": [probe("empty", weights: [0.5, -1])],
                                  "position_labels": [probe("in_check", weights: [1, 2])]]]],
                      to: url.appendingPathComponent("probes.json"))
        let products = AblationInsightProducts.discover(root: root, subject: subject)
        let run = try bareRun()
        guard case .rows(let rows) = AblationUnitCard.probesField(pass: try XCTUnwrap(run.passes.first), products: .value(products)) else {
            return XCTFail("the probes cover stem")
        }
        XCTAssertTrue(rows.contains { $0.label == "Readback" && $0.value.contains("beyond the tolerance") }, "\(rows.map(\.label))")
    }


    /// Protects: a saliency run whose own checks failed (the command writes
    /// its files, then exits 164) is never shown: an older passing run of the
    /// same model and set is read, and the failed one named as refused.
    /// Fails if: discovery reads only the manifest and maps, so the newer
    /// failed run wins by build.
    func testASaliencyRunWhoseChecksFailedIsRefused() throws {
        let root = try folder()
        try writeSaliency(in: root, name: "a-passing", build: 10, model: "aaaa", set: "ffff", mark: 0.1)
        try writeSaliency(in: root, name: "b-failed", build: 12, model: "aaaa", set: "ffff", mark: 0.9, sanityPassed: false)
        let located = try XCTUnwrap(AblationInsightProducts.discover(root: root, subject: subject).saliency.located)
        XCTAssertEqual(located.folder.lastPathComponent, "a-passing")
        XCTAssertEqual(located.value.lines[3]?.trained.edits[35], 0.1)
        XCTAssertTrue(located.provenance.contains("b-failed") && located.provenance.contains("sanity check"), located.provenance)
    }

    /// Protects: a product of a schema this build does not read (or none) is
    /// refused and named, never shown under the old reading of its keys.
    /// Fails if: the readers ignore `schema` (the newer schema-2 lens would
    /// be read as schema 1).
    func testAProductOfAnotherSchemaIsRefused() throws {
        let root = try folder()
        try writeLens(in: root, name: "a-old", build: 10, lenses: [["name": "raw.block1", "kind": "raw", "block": 1]], rows: 10)
        try writeLens(in: root, name: "b-new", build: 12, lenses: [["name": "raw.block1", "kind": "raw", "block": 1]], rows: 10,
                      schema: LogitLensCLI.schema + 1)
        let located = try XCTUnwrap(AblationInsightProducts.discover(root: root, subject: subject).logitLens.located)
        XCTAssertEqual(located.folder.lastPathComponent, "a-old")
        XCTAssertTrue(located.provenance.contains("b-new: schema \(LogitLensCLI.schema + 1)"), located.provenance)
    }

    /// Protects: a lens record restored from another run under a lens's name
    /// (an intact file of the same row count) is refused: each record must be
    /// the one `summary.json` describes.
    /// Fails if: the reader checks only the record's own checksum and rows,
    /// so the other run's ranks are shown as this lens's.
    func testALensRecordOfAnotherRunIsRefused() throws {
        let root = try folder()
        try writeLens(in: root, name: "lens", build: 10, lenses: [["name": "raw.block1", "kind": "raw", "block": 1]], rows: 10)
        // The right move under every other legal move: ranks and NLL differ.
        let substituted = root.appendingPathComponent("lens/raw.block1.bin")
        try FileManager.default.removeItem(at: substituted)
        try AblationMapCLI.writeRecord(try lensRecord(rows: 10, logit: -5), to: substituted)
        guard case .notAvailable(let reason) = AblationInsightProducts.discover(root: root, subject: subject).logitLens else {
            return XCTFail("another run's record must be refused")
        }
        XCTAssertTrue(reason.contains("raw.block1.bin is not the record summary.json describes"), reason)
    }

    /// Protects: a history row names a puzzle without Lichess metadata by
    /// its name in the set, as `--checkpoint-history` writes it, so the card
    /// and the Checkpoints tab's link find it.
    /// Fails if: the card compares the history's ID with the run's optional
    /// Lichess ID (nil never equals the written name).
    func testAHistoryRowOfAPuzzleWithoutALichessIDIsFound() {
        let puzzle = { (id: String?) in
            AblationRunFolder.IndexedPuzzle(index: 0, id: id, name: "p0", fen: "f", accepted: ["e2e4"], rating: nil,
                                            category: "lichessFork", tags: [])
        }
        let row = CheckpointHistoryData.Puzzle(index: 0, id: "p0", rating: nil, category: "lichessFork", firstSolvedStep: 1000,
                                               lastSolvedStep: 1000, flips: 1, classes: [])
        let history = HistoryProduct(data: CheckpointHistoryData(folder: URL(fileURLWithPath: "/h"), steps: [1000], puzzles: [row],
                                                                 raster: [1], setFingerprintSHA256: "ffff"), subjectStep: 1000)
        XCTAssertEqual(HistoryProduct.rowID(of: puzzle(nil)), "p0")
        XCTAssertEqual(history.puzzle(puzzle(nil)), row)
        XCTAssertNil(history.puzzle(puzzle("abcde")), "a row naming another puzzle is refused")
        // The Checkpoints tab's link: a set name names a puzzle only on the
        // history's own set; a Lichess ID in any set.
        XCTAssertTrue(HistoryProduct.names(puzzle(nil), rowID: "p0", sameSet: true))
        XCTAssertFalse(HistoryProduct.names(puzzle(nil), rowID: "p0", sameSet: false), "another set's p0 is another puzzle")
        XCTAssertTrue(HistoryProduct.names(puzzle("abcde"), rowID: "abcde", sameSet: false))
        XCTAssertFalse(HistoryProduct.names(puzzle("abcde"), rowID: "p0", sameSet: true), "a Lichess puzzle is named by its ID")
    }

    /// Protects: the microscope's tuned lens comes from the statistics the
    /// chosen lens product recorded fitting from (refused by name when they
    /// are gone or hold other data), and from discovery only when no lens
    /// product recorded any.
    /// Fails if: the microscope uses discovery's choice beside a lens that
    /// names its own source.
    func testTheTunedLensStatisticsAreTheLensProductsOwn() throws {
        let root = try folder()
        try writeLens(in: root, name: "lens", build: 10, lenses: [["name": "raw.block1", "kind": "raw", "block": 1]], rows: 10)
        let discovered = AblationInsightProducts.Lookup<AblationInsightProducts.StatisticsSource>.notAvailable("discovery's")
        let plain = AblationInsightProducts.discover(root: root, subject: subject)
        XCTAssertNil(plain.logitLens.located?.value.summary.statistics)
        guard case .notAvailable("discovery's") = AblationInsightProducts.tunedLensSource(lens: plain.logitLens, discovered: discovered) else {
            return XCTFail("a lens without tuned statistics leaves discovery's")
        }
        let summaryURL = root.appendingPathComponent("lens/summary.json")
        var summary = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: summaryURL)) as? [String: Any])
        summary["statistics"] = ["path": root.appendingPathComponent("gone").path, "data_sha256": "dddd"]
        try writeJSON(summary, to: summaryURL)
        let products = AblationInsightProducts.discover(root: root, subject: subject)
        guard case .notAvailable(let reason) = products.tunedLensStatistics else {
            return XCTFail("the lens's own statistics are gone")
        }
        XCTAssertTrue(reason.contains("was fitted from") && reason.contains("gone"), reason)
    }

    // MARK: - Editing

    /// Protects: an edited board keeps a castling right only while its king
    /// and rook stand on their squares, never keeps an en-passant square, and
    /// a position no game could hold is named, not evaluated.
    /// Fails if: castling rights survive a moved rook or king (the encoder's
    /// castling planes would describe an impossible position).
    func testEditingKeepsOnlyTheCastlingRightsItsPiecesAllow() throws {
        let start = try FENParser.parse("r3k2r/pppppppp/8/8/4P3/8/PPPP1PPP/R3K2R b KQkq e3 0 1")
        let noRook = PositionMicroscopeEditing.placing(nil, at: 63, in: start)
        XCTAssertFalse(noRook.whiteKingsideCastle)
        XCTAssertTrue(noRook.whiteQueensideCastle)
        XCTAssertNil(noRook.enPassantSquare)
        let movedKing = PositionMicroscopeEditing.placing(nil, at: 4, in: PositionMicroscopeEditing.placing(Piece(type: .king, color: .black), at: 3, in: start))
        XCTAssertFalse(movedKing.blackKingsideCastle || movedKing.blackQueensideCastle)
        XCTAssertTrue(movedKing.whiteKingsideCastle && movedKing.whiteQueensideCastle)
        XCTAssertNil(PositionMicroscopeEditing.problem(start))
        XCTAssertEqual(PositionMicroscopeEditing.problem(PositionMicroscopeEditing.placing(Piece(type: .king, color: .white), at: 35, in: start)),
                       "White has 2 kings")
        XCTAssertEqual(PositionMicroscopeEditing.problem(PositionMicroscopeEditing.placing(Piece(type: .pawn, color: .white), at: 1, in: start)),
                       "a pawn stands on the first or last rank")
        // Black to move with White's king attacked: the side not to move is in check.
        let check = PositionMicroscopeEditing.placing(Piece(type: .queen, color: .black), at: 52, in: start)
        XCTAssertEqual(PositionMicroscopeEditing.problem(check), "the side not to move is in check")
    }

    // MARK: - Lineage

    /// A model file of `lineage` at trainer step `step`, written by the app's
    /// encoder.
    private func modelFile(in directory: URL, name: String, tracker: LineageTracker, step: Int) throws -> URL {
        let arch = AblationInterventionFixtures.architecture
        let weights = arch.weightTensorPlan().map { [Float](repeating: 0.5, count: $0.elementCount) }
        let lineage = try tracker.record(at: Date(timeIntervalSince1970: 1_790_000_000 + Double(step)), trainerCompletedSteps: nil,
                                         segmentLocalStep: step, segmentGames: 0, segmentPositions: 0, corpus: nil, parameters: nil,
                                         rng: .withoutRunStreams(dropoutPhiloxState: nil), inputs: tracker.testInputs)
        let data = try SafetensorsModelIO.encode(
            modelID: "20261216-1-CARD", createdAtUnix: 1_790_000_000,
            metadata: ModelCheckpointMetadata(creator: "test", trainingStep: step, parentModelID: "", notes: "card"),
            weights: weights, architecture: arch, includesVelocity: false, lineage: lineage)
        let url = directory.appendingPathComponent(name)
        try data.write(to: url, options: .withoutOverwriting)
        return url
    }

    private func mapFolder(in root: URL, name: String, model: URL, set: String, solved: Int) throws -> URL {
        let url = root.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        try writeJSON(["schema": 2, "model_id": "20261216-1-CARD", "model_path": model.path,
                       "model_file_sha256": try AblationRunFolder.fileSHA256(at: model), "architecture": "a", "build": 1,
                       "methods": ["zero"], "set": ["id": set, "puzzles": 100, "fingerprint_sha256": set],
                       "sites": [["id": "stem", "units": 16]], "units": ["stem.ch000"]], to: url.appendingPathComponent("manifest.json"))
        try writeLines([pass("stem.ch000", site: "stem", index: 0, method: "zero", solved: solved)], to: url.appendingPathComponent("units.jsonl"))
        try writeLines([["unit": "stem.ch000", "method": "zero", "cells": []]], to: url.appendingPathComponent("breakdowns.jsonl"))
        return url
    }

    private func tracker() throws -> LineageTracker {
        try LineageTracker(start: .fresh(initialization: .forTests, naming: .unnamedWithoutPreset), pathKind: .replay,
                           argv: ["DrewsChessMachine", "--test"], startedAt: Date(timeIntervalSince1970: 1_790_000_000),
                           segmentStartTrainerStep: 0)
    }

    /// Protects: the multi-run loader puts a sibling map in the run's lineage
    /// by its model file's lineage record (never its name), keeps the maps of
    /// other checkpoints for the cost history and the same model's maps for
    /// the breaking units, and leaves another lineage's maps out; the unit
    /// card's history row reads the other map's own pass.
    /// Fails if: membership goes by folder name or model ID, another lineage
    /// joins, or the run itself is listed.
    func testTheLineageLoaderPlacesMapsByTheirModelsLineage() throws {
        let root = try folder()
        let models = try folder("AblationCardTests-models")
        let line = try tracker(), other = try tracker()
        let run782 = try modelFile(in: models, name: "a.safetensors", tracker: line, step: 782_000)
        let run700 = try modelFile(in: models, name: "b.safetensors", tracker: line, step: 700_000)
        let stranger = try modelFile(in: models, name: "c.safetensors", tracker: other, step: 700_000)
        let own = try mapFolder(in: root, name: "own", model: run782, set: "wide", solved: 45)
        _ = try mapFolder(in: root, name: "same-model-large", model: run782, set: "large", solved: 44)
        _ = try mapFolder(in: root, name: "earlier", model: run700, set: "wide", solved: 40)
        _ = try mapFolder(in: root, name: "own-lineage-named-stranger", model: stranger, set: "wide", solved: 30)

        let model = try AblationRunModel.read(runFolder: own)
        XCTAssertEqual(model.trainerStep, 782_000)
        let lineage = AblationRunLineage.load(runFolder: own, model: model)
        XCTAssertEqual(lineage.members.map(\.folder.lastPathComponent), ["earlier", "same-model-large"])
        XCTAssertEqual(lineage.otherCheckpoints.map(\.folder.lastPathComponent), ["earlier"])
        XCTAssertEqual(lineage.sameModel(setFingerprintSHA256: "large").map(\.folder.lastPathComponent), ["same-model-large"])
        XCTAssertTrue(lineage.sameModel(setFingerprintSHA256: "wide").isEmpty)

        let run = try AblationRun.load(folder: own)
        let field = AblationUnitCard.historyField(pass: try XCTUnwrap(run.passes.first), lineage: .value(lineage))
        guard case .rows(let rows) = field else { return XCTFail("a map at another checkpoint gives a history row") }
        XCTAssertEqual(rows.count, 1)
        XCTAssertTrue(rows[0].label.hasPrefix("step 700,000 · wide (100) · earlier"), rows[0].label)
        XCTAssertTrue(rows[0].value.hasPrefix("Δ solved -10 (lost 4 / gained 2"), rows[0].value)
    }

    // MARK: - Real data (map 4 and its products)

    /// Protects V-A11's first bullet on real files: map 4's cards find the
    /// products the phases wrote for its model and set (the newest build of
    /// each), and every number a card shows equals what the view or product
    /// it summarizes holds — statistics rows, similarity neighbours,
    /// propagation sites, probe weights, saliency maps, lens ranks, top moves,
    /// history ranks and the breaking units of a puzzle.
    /// Fails if: a card reads another product (older lens pilots, another
    /// model's probes), re-derives a number differently from its view, or
    /// a breaking unit disagrees with the filter's own lost list.
    @MainActor
    func testMap4CardsEqualTheViewsAndProductsTheySummarize() throws {
        let support = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/DrewsChessMachine")
        let map4 = support.appendingPathComponent("Ablation/map4-782k-large")
        let insight = support.appendingPathComponent("Insight")
        guard FileManager.default.fileExists(atPath: map4.appendingPathComponent("index").path),
              FileManager.default.fileExists(atPath: insight.appendingPathComponent("saliency-782000-DCM-3126-477fb254").path) else {
            throw XCTSkip("map 4 and its insight products are not on this Mac")
        }
        let run = try AblationRun.load(folder: map4)
        let sources = AblationCardSources.load(run: run, index: nil, insightRoot: insight)
        let products = try XCTUnwrap(sources.products.value)
        XCTAssertEqual(products.logitLens.located?.folder.lastPathComponent, "DCM-3076-b470d873-782000")
        XCTAssertEqual(products.conceptProbes.located?.folder.lastPathComponent, "DCM-3076-b470d873-782000")
        XCTAssertEqual(products.saliency.located?.folder.lastPathComponent, "saliency-782000-DCM-3126-477fb254")
        XCTAssertEqual(products.headAgreement.located?.folder.lastPathComponent, "heads-782000-DCM-3128-8d0d978e")
        XCTAssertEqual(products.probeRecord.located?.folder.lastPathComponent, "probe-records")
        XCTAssertEqual(products.history.located?.folder.lastPathComponent, "history-rmxrv")
        XCTAssertEqual(products.activationStatistics.located?.folder.lastPathComponent, "DCM-3045-fef5d724-782000")
        // The microscope's tuned lens: the statistics the lens product names.
        let lensStatistics = try XCTUnwrap(products.logitLens.located?.value.summary.statistics)
        XCTAssertEqual(products.tunedLensStatistics.located?.folder.path, URL(fileURLWithPath: lensStatistics.path).path)
        XCTAssertEqual(try AblationSimilarityModel.read(runFolder: map4, method: .zero).header.method, "zero",
                       "map 4's similarity file is its own and current")
        try checkPuzzleCard(run: run, sources: sources, products: products)
        try checkUnitCard(run: run, sources: sources, products: products)
    }

    @MainActor
    private func checkPuzzleCard(run: AblationRun, sources: AblationCardSources, products: AblationInsightProducts) throws {
        let saliency = try XCTUnwrap(products.saliency.located?.value)
        let puzzle = try XCTUnwrap(saliency.lines.keys.min())
        let card = AblationPuzzleCard.make(run: run, puzzle: puzzle, sources: sources)
        let line = try XCTUnwrap(saliency.lines[puzzle])
        XCTAssertEqual(card.saliency.map(\.values), [line.trained.edits, line.trained.occlusion, line.trained.gradientTimesInput])
        let lens = try XCTUnwrap(products.logitLens.located?.value)
        guard case .rows(let lensRows) = card.sections[3].field else { return XCTFail("map 4 has a lens") }
        for block in 0..<lens.summary.blocks {
            let raw = try XCTUnwrap(lens.records["raw.block\(block)"]).rank[puzzle]
            XCTAssertTrue(lensRows.contains { $0.label == "block \(block)" && $0.value.hasPrefix("raw \(raw) ·") }, "block \(block)")
        }
        let record = try XCTUnwrap(products.probeRecord.located?.value.record)
        let state = try FENParser.parse(try XCTUnwrap(sources.index.value?.puzzle(puzzle)).fen)
        let top = try XCTUnwrap(record.topMoves?[puzzle].policyIndices.first)
        guard case .rows(let moveRows) = card.sections[1].field else { return XCTFail("map 4 has a probe record") }
        XCTAssertTrue(moveRows.contains { $0.label == "Played (top 1)" && $0.value.hasPrefix(AblationCardFormat.move(policyIndex: Int(top), in: state)) })
        let history = try XCTUnwrap(products.history.located?.value)
        XCTAssertEqual(card.historyRanks, history.ranks(puzzle: puzzle))
        // Breaking units, on a puzzle some zero removals break and others fix:
        // the card's row counts them, and the filter's own lists agree.
        let index = try XCTUnwrap(sources.index.value)
        let zero = AblationRun.filterPasses(run.passes, method: "zero")
        // A puzzle's solved bit is the same in every site's intact pass, so a
        // puzzle is either broken or fixed by removals: one of each.
        var broken: (puzzle: Int, changes: (lost: [AblationFilterPass], gained: [AblationFilterPass]))?
        var fixed: (puzzle: Int, changes: (lost: [AblationFilterPass], gained: [AblationFilterPass]))?
        for candidate in 0..<400 where broken == nil || fixed == nil {
            let found = try index.changes(puzzle: candidate, passes: zero)
            if broken == nil, !found.lost.isEmpty { broken = (candidate, found) }
            if fixed == nil, !found.gained.isEmpty { fixed = (candidate, found) }
        }
        for picked in [try XCTUnwrap(broken), try XCTUnwrap(fixed)] {
            guard case .rows(let breakingRows) = AblationPuzzleCard.breakingField(puzzle: picked.puzzle, run: run, sources: sources) else {
                return XCTFail("map 4 has an index")
            }
            let mapRow = try XCTUnwrap(breakingRows.first { $0.label == "map4-782k-large · zero" })
            XCTAssertTrue(mapRow.value.hasPrefix("breaks: \(picked.changes.lost.isEmpty ? "none" : "\(picked.changes.lost.count) (")"),
                          mapRow.value)
            XCTAssertTrue(mapRow.value.contains("; fixes: \(picked.changes.gained.isEmpty ? "none" : "\(picked.changes.gained.count) (")"),
                          mapRow.value)
            XCTAssertTrue(breakingRows.contains { $0.label.hasPrefix("map6-782k-spatial-large · ") })
        }
        let picked = try XCTUnwrap(broken)
        let everything = AblationPuzzleFilter()
        let other = try XCTUnwrap(fixed)
        for pass in picked.changes.lost.prefix(2) + other.changes.gained.prefix(2) {
            let listed = try index.changedPuzzles(passID: pass.passID, site: pass.site, filter: everything)
            XCTAssertEqual(listed.lost.contains(picked.puzzle), picked.changes.lost.contains(pass), pass.unit)
            XCTAssertEqual(listed.gained.contains(other.puzzle), other.changes.gained.contains(pass), pass.unit)
        }
        XCTAssertTrue(sources.memberIndexes.contains { $0.member.folder.lastPathComponent == "map6-782k-spatial-large" },
                      "map 6 holds the same model on the same set")
    }

    @MainActor
    private func checkUnitCard(run: AblationRun, sources: AblationCardSources, products: AblationInsightProducts) throws {
        let pass = try XCTUnwrap(run.passes.first { $0.unit == "block2.state.ch011" && $0.method == "zero" })
        let stored = try AblationRunFolder.readStoredRun(run.folder)
        let statistics = try XCTUnwrap(AblationRunFolder.siteStatistics(runFolder: run.folder, run: stored, site: pass.site))
        let propagation = try AblationRunFolder.propagationFiles(runFolder: run.folder, run: stored)
        let similarity = try AblationSimilarity.read(at: AblationSimilarity.fileURL(runFolder: run.folder, method: .zero, subset: .all))
        let card = AblationUnitCard.make(run: run, pass: pass, statistics: .loaded(statistics), quiet: .absent("not read"),
                                         similarity: .loaded(similarity, residualized: true), propagation: .loaded(propagation),
                                         sources: sources)
        XCTAssertEqual(card.sections[2].field, .rows(AblationUnitStatisticsModel.rows(statistics, unit: 11)))
        // The unit models still holding this site's file while another
        // site's pass is shown: its fields wait, never show these numbers.
        let elsewhere = try XCTUnwrap(run.passes.first { $0.site != pass.site && $0.index == 11 && $0.method == "zero" })
        XCTAssertEqual(AblationUnitCard.statisticsField(.loaded(statistics), pass: elsewhere), .loading)
        guard case .rows(let neighbours) = card.sections[4].field else { return XCTFail("map 4 has similarity") }
        let selection = AblationSimilarityModel.selection(unit: pass.unit, in: similarity, method: "zero", run: run,
                                                          residualized: true, limit: AblationUnitCard.neighbourCount)
        XCTAssertEqual(neighbours.filter { $0.label != "Note" }.map(\.label), selection.neighbours.map(\.unit))
        guard case .rows(let downstream) = card.sections[5].field,
              let file = propagation[pass.site],
              let passIndex = file.header.passes.firstIndex(where: { $0.unit == pass.unit && $0.method == "zero" }) else {
            return XCTFail("map 4 has propagation")
        }
        let largest = file.header.taps.indices.max { (file.relativeL2(pass: passIndex, tap: $0) ?? -1) < (file.relativeL2(pass: passIndex, tap: $1) ?? -1) }
        XCTAssertEqual(downstream.first?.label, largest.map { file.header.taps[$0].site })
        let probes = try XCTUnwrap(products.conceptProbes.located?.value.site(pass.site))
        guard case .rows(let probeRows) = card.sections[6].field else { return XCTFail("map 4's model has probes") }
        for row in probeRows.dropFirst() {
            let probe = try XCTUnwrap(probes.probes.first { $0.label == row.label })
            XCTAssertTrue(row.value.contains("weight of \(pass.unit) \(String(format: "%+.4g", probe.weights[11]))"), row.value)
        }
        // R-mxrv's 484,000 timing map (block4.preact ch013-017, zero) is the
        // lineage's one readable map at another checkpoint.
        guard case .rows(let history) = card.sections[7].field else { return XCTFail("map 4's lineage has a map at 484,000") }
        let timing = "step 484,000 · lichess-large (90378) · timing-large-parallel"
        XCTAssertEqual(history.first { $0.label == timing }?.value, "not available: the map has no block2.state.ch011 zero pass")
        let costed = try XCTUnwrap(run.passes.first { $0.unit == "block4.preact.ch013" && $0.method == "zero" })
        guard case .rows(let costedHistory) = AblationUnitCard.historyField(pass: costed, lineage: sources.lineage) else {
            return XCTFail("block4.preact.ch013 has a cost at 484,000")
        }
        let member = try XCTUnwrap(sources.lineage.value?.otherCheckpoints.first { $0.folder.lastPathComponent == "timing-large-parallel" })
        let other = try XCTUnwrap(member.pass(unit: costed.unit, method: "zero"))
        XCTAssertEqual(costedHistory.first { $0.label == timing }?.value.hasPrefix(
            "Δ solved \(AblationBrowserFormat.signed(other.deltaSolved)) (lost \(other.lost) / gained \(other.gained)"), true)
    }
}
