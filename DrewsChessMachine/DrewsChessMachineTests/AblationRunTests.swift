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

    func testAFolderWithoutSummariesIsRefusedByName() throws {
        let url = try folder()
        XCTAssertThrowsError(try AblationRun.load(folder: url)) { error in
            XCTAssertTrue(error.localizedDescription.contains("manifest.json"))
        }
    }
}
