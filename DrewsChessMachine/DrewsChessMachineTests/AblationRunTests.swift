import XCTest
@testable import DrewsChessMachine

/// The Ablation Browser's run loader (`AblationRun.load`) on folders written
/// in the CLI's formats.
final class AblationRunTests: XCTestCase {

    private func folder() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("AblationRunTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return url
    }

    private func cell(_ kind: String, _ key: String, _ rate: Double) -> [String: Any] {
        ["kind": kind, "key": key, "puzzles": 40, "intactSolved": 20, "solved": 20 + Int(rate * 40), "lost": 0,
         "gained": 0, "deltaSolveRate": rate, "mcnemarP": 1.0, "meanDeltaNLL": 0.0, "small": false, "q": 1.0,
         "flagged": false]
    }

    private func pass(_ unit: String, site: String, index: Int?, method: String, solved: Int) -> [String: Any] {
        ["unit": unit, "site": site, "index": index ?? NSNull(), "members": NSNull(), "method": method,
         "puzzles": 100, "intactSolved": 50, "solved": solved, "lost": 0, "gained": 0, "mcnemarP": 1.0,
         "meanDeltaNLL": 0.0, "meanDeltaNLLInterval": ["low": 0.0, "high": 0.0], "deltaPElo": 0.0,
         "deltaPEloInterval": ["low": 0.0, "high": 0.0],
         "value": ["meanDelta": 0.0, "meanAbsoluteDelta": 0.0, "wilcoxonP": 1.0],
         "cells": [], "specialists": [], "deltaSolved": solved - 50]
    }

    private func write(_ objects: [[String: Any]], to url: URL) throws {
        let lines = try objects.map { String(decoding: try JSONSerialization.data(withJSONObject: $0), as: UTF8.self) }
        try (lines.joined(separator: "\n") + "\n").write(to: url, atomically: false, encoding: .utf8)
    }

    func testARunLoadsOrdersUnitsAndReadsCategoryDeltas() throws {
        let url = try folder()
        let manifest: [String: Any] = ["model_id": "m", "model_path": "/tmp/m.safetensors", "architecture": "a",
                                       "build": 1, "set": ["id": "wide", "puzzles": 100],
                                       "sites": [["id": "stem", "units": 2]], "methods": ["zero"]]
        try JSONSerialization.data(withJSONObject: manifest).write(to: url.appendingPathComponent("manifest.json"))
        try write([pass("stem.ch001", site: "stem", index: 1, method: "zero", solved: 40),
                   pass("stem.ch000", site: "stem", index: 0, method: "zero", solved: 45)],
                  to: url.appendingPathComponent("units.jsonl"))
        try write([["unit": "stem.ch001", "method": "zero", "cells": [cell("category", "lichessFork", -0.1), cell("tag", "pin", 0)]],
                   ["unit": "stem.ch000", "method": "zero", "cells": [cell("category", "lichessPin", 0.05)]]],
                  to: url.appendingPathComponent("breakdowns.jsonl"))
        let run = try AblationRun.load(folder: url)
        XCTAssertEqual(run.categories, ["lichessFork", "lichessPin"])
        let passes = run.unitPasses(site: "stem", method: "zero")
        XCTAssertEqual(passes.map(\.unit), ["stem.ch000", "stem.ch001"], "ordered by unit index")
        XCTAssertEqual(passes[1].deltaSolved, -10)
        XCTAssertEqual(run.categoryDeltas(of: passes[1]), [-0.1, nil])
        XCTAssertEqual(run.categoryDeltas(of: passes[0]), [nil, 0.05])
    }

    /// Protects ST4 in the heat strip: a category cell under
    /// `AblationSummary.minimumCellPuzzles` (stored `small`) is not coloured,
    /// as the theme grids, profile and board heat leave it.
    /// Fails if: `categoryDeltas` reads a small cell's rate.
    func testASmallCategoryCellHasNoDelta() throws {
        let url = try folder()
        let manifest: [String: Any] = ["model_id": "m", "model_path": "/tmp/m.safetensors", "architecture": "a",
                                       "build": 1, "set": ["id": "200", "puzzles": 100],
                                       "sites": [["id": "stem", "units": 1]], "methods": ["zero"]]
        try JSONSerialization.data(withJSONObject: manifest).write(to: url.appendingPathComponent("manifest.json"))
        try write([pass("stem.ch000", site: "stem", index: 0, method: "zero", solved: 45)], to: url.appendingPathComponent("units.jsonl"))
        var small = cell("category", "lichessPin", -0.2)
        small["puzzles"] = 12
        small["small"] = true
        small["q"] = NSNull()
        try write([["unit": "stem.ch000", "method": "zero", "cells": [cell("category", "lichessFork", -0.1), small]]],
                  to: url.appendingPathComponent("breakdowns.jsonl"))
        let run = try AblationRun.load(folder: url)
        let pass = try XCTUnwrap(run.passes.first)
        XCTAssertEqual(run.categories, ["lichessFork", "lichessPin"])
        XCTAssertEqual(run.categoryDeltas(of: pass), [-0.1, nil])
    }

    func testAFolderWithoutAManifestIsRefusedByName() throws {
        let url = try folder()
        XCTAssertThrowsError(try AblationRun.load(folder: url)) { error in
            XCTAssertTrue(error.localizedDescription.contains("manifest.json"))
        }
    }

    /// A valid manifest without its summaries is refused, naming the
    /// missing summary file (`units.jsonl`, then `breakdowns.jsonl`).
    func testAFolderWithAManifestButNoSummariesIsRefusedByName() throws {
        let url = try folder()
        try writeManifest(to: url)
        XCTAssertThrowsError(try AblationRun.load(folder: url)) { error in
            XCTAssertTrue(error.localizedDescription.contains("units.jsonl"), error.localizedDescription)
        }
        try write([pass("stem.ch000", site: "stem", index: 0, method: "zero", solved: 45)],
                  to: url.appendingPathComponent("units.jsonl"))
        XCTAssertThrowsError(try AblationRun.load(folder: url)) { error in
            XCTAssertTrue(error.localizedDescription.contains("breakdowns.jsonl"), error.localizedDescription)
        }
    }

    private func writeManifest(to url: URL) throws {
        let manifest: [String: Any] = ["model_id": "m", "model_path": "/tmp/m.safetensors", "architecture": "a",
                                       "build": 1, "set": ["id": "wide", "puzzles": 100],
                                       "sites": [["id": "stem", "units": 2]], "methods": ["zero", "mean"]]
        try JSONSerialization.data(withJSONObject: manifest).write(to: url.appendingPathComponent("manifest.json"))
    }

    /// Switching the browser's method moves the selection to the same
    /// unit's pass of that method (none when the unit has no such pass), so
    /// the detail never shows the other method's pass.
    @MainActor
    func testSwitchingTheMethodSelectsTheSameUnitsPass() async throws {
        let url = try folder()
        try writeManifest(to: url)
        try write([pass("stem.ch000", site: "stem", index: 0, method: "zero", solved: 45),
                   pass("stem.ch000", site: "stem", index: 0, method: "mean", solved: 48),
                   pass("stem.ch001", site: "stem", index: 1, method: "zero", solved: 40)],
                  to: url.appendingPathComponent("units.jsonl"))
        try write([["unit": "stem.ch000", "method": "zero", "cells": []], ["unit": "stem.ch000", "method": "mean", "cells": []],
                   ["unit": "stem.ch001", "method": "zero", "cells": []]],
                  to: url.appendingPathComponent("breakdowns.jsonl"))
        let model = AblationBrowserModel(folder: url)
        model.open()
        for _ in 0..<500 where model.run == nil {
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTAssertNotNil(model.run, "the run loads")
        model.selectedPassID = "stem.ch000.zero"
        model.method = "mean"
        XCTAssertEqual(model.selectedPassID, "stem.ch000.mean")
        XCTAssertEqual(model.selectedPass?.method, "mean")
        model.method = "zero"
        XCTAssertEqual(model.selectedPassID, "stem.ch000.zero")
        model.selectedPassID = "stem.ch001.zero"
        model.method = "mean"
        XCTAssertNil(model.selectedPassID, "stem.ch001 has no mean pass")
    }
}
