//
//  ModelStructureTextTests.swift
//  DrewsChessMachineTests
//
//  `--model-structure` (MODEL_STRUCTURE_VIEW_PLAN.md phase 3): the report
//  reads a model file through `ModelDescription` and a preset or an
//  architecture file through the preset store, and the text carries every
//  section the diagram draws, the Engram table and the total. The argument
//  parser is strict.
//

import XCTest
@testable import DrewsChessMachine

final class ModelStructureTextTests: XCTestCase {

    private typealias F = StructureViewFixtures

    private func temporaryFolder() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("model-structure-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        addTeardownBlock {
            try FileManager.default.removeItem(at: url)
        }
        return url
    }

    /// A real model file of `arch`, written the way `ModelDescriptionTests`
    /// writes one.
    private func writeModelFile(_ arch: NetworkArchitecture, in folder: URL) throws -> URL {
        let weights = arch.weightTensorPlan().enumerated().map { tensorIndex, spec in
            (0..<spec.elementCount).map { Float(tensorIndex * 7 + $0 % 13) * 0.125 + 0.0625 }
        }
        let meta = ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "fixture")
        let data = try SafetensorsModelIO.encode(
            modelID: "20261206-1-STRC", createdAtUnix: 1_790_000_000, metadata: meta, weights: weights,
            architecture: arch, includesVelocity: false,
            lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
        let url = folder.appendingPathComponent("structure.safetensors")
        try data.write(to: url)
        return url
    }

    private func report(_ arch: NetworkArchitecture) throws -> ModelStructureReport {
        let resolved = ArchitecturePresetStore.ResolvedArchitecture(
            named: NamedArchitecture(label: "fixture", architecture: arch), sourceName: "fixture", presetName: nil)
        return try ModelStructureReport(source: .architecture(resolved), architecture: arch)
    }

    // MARK: Text

    func testPresetTextHasEverySectionAndTheTotal() throws {
        let report = try ModelStructureReport.load(NetworkArchitecture.Preset.v4_5block_7x7.rawValue)
        let text = ModelStructureText.render(report)
        for section in report.description.allSections {
            XCTAssertTrue(text.contains("  " + section.title + "\n"), section.id)
        }
        XCTAssertTrue(text.hasSuffix(report.description.totalLine + "\n"))
        XCTAssertTrue(text.contains("  preset"), text)
        XCTAssertFalse(text.contains("Engram"), text)
        XCTAssertFalse(text.contains(" \n"), "no line ends in a space")
    }

    func testEngramTextHasTheBranchAndOneTableRowPerHead() throws {
        let arch = F.currentPreset(with: [F.twoSetBranch(insertion: .afterBlock(index: 1))])
        let report = try report(arch)
        let lines = ModelStructureText.render(report).components(separatedBy: "\n")
        let tableStart = try XCTUnwrap(lines.firstIndex(of: "Engram tables"))
        XCTAssertTrue(lines[tableStart + 1].contains("feature set"))
        let rows = Array(lines[(tableStart + 2)...].prefix { !$0.isEmpty })
        guard rows.count == 3 else { return XCTFail("expected one row per head: \(rows)") }
        XCTAssertTrue(rows[2].contains("patch3x3_knight_squares"), rows[2])
        XCTAssertTrue(rows[2].contains("table2"), rows[2])
        XCTAssertTrue(lines.contains("  engram engram0 · after block 1 (group 1)"))
    }

    func testAMultiLineFactKeepsItsValueColumn() {
        let lines = ModelStructureText.factLines([.init(label: "label", value: "one\ntwo"), .init(label: "l", value: "x")])
        XCTAssertEqual(lines[0], "  label  one\n         two")
        XCTAssertEqual(lines[1], "  l      x")
    }

    func testDerivedSeedsAreNamedAsAFact() throws {
        let arch = F.currentPreset(with: [F.branch(seed: .derivedFromModelInitSeed)])
        XCTAssertTrue(try report(arch).facts.contains { $0.label == "hash seeds" })
        XCTAssertFalse(try report(F.currentPreset(with: [F.branch()])).facts.contains { $0.label == "hash seeds" })
    }

    // MARK: Sources

    func testAModelFileIsDescribedThroughModelDescription() throws {
        let folder = try temporaryFolder()
        let url = try writeModelFile(NetworkArchitecture.current, in: folder)
        let report = try ModelStructureReport.load(url.path)
        guard case .modelFile(_, let described) = report.source else {
            return XCTFail("a model file was not read as one")
        }
        XCTAssertEqual(described.modelID, "20261206-1-STRC")
        let facts = Dictionary(uniqueKeysWithValues: report.facts.map { ($0.label, $0.value) })
        XCTAssertEqual(facts["model ID"], "20261206-1-STRC")
        XCTAssertEqual(facts["format"], "v\(described.formatVersion)")
        XCTAssertNotNil(facts["lineage"])
        XCTAssertNotNil(facts["test sets"])
        XCTAssertEqual(report.description, try ArchitectureDescription.make(for: described.architecture))
    }

    func testOnlyARegularNonJSONFileIsAModelFile() throws {
        let folder = try temporaryFolder()
        let json = folder.appendingPathComponent("arch.json")
        try Data("{}".utf8).write(to: json)
        XCTAssertFalse(try ModelStructureReport.namesModelFile(json))
        XCTAssertFalse(try ModelStructureReport.namesModelFile(folder))
        XCTAssertFalse(try ModelStructureReport.namesModelFile(folder.appendingPathComponent("missing.safetensors")))
        let model = folder.appendingPathComponent("m.safetensors")
        try Data().write(to: model)
        XCTAssertTrue(try ModelStructureReport.namesModelFile(model))
        // A FIFO is refused before anything could block opening it.
        let fifo = folder.appendingPathComponent("pipe.safetensors")
        XCTAssertEqual(mkfifo(fifo.path, 0o600), 0)
        XCTAssertThrowsError(try ModelStructureReport.namesModelFile(fifo))
    }

    func testAnUnknownPresetIsRefused() {
        XCTAssertThrowsError(try ModelStructureReport.load("no-such-preset-\(UUID().uuidString)"))
    }

    // MARK: Arguments

    func testParse() throws {
        let flag = ModelStructureCLI.textFlag
        XCTAssertNil(try ModelStructureCLI.parse(["--describe-model", "x"]))
        XCTAssertEqual(try ModelStructureCLI.parse([flag, "nt8y"]), ModelStructureCLI.Arguments(source: "nt8y", mode: .text))
        for refused in [[flag], [flag, ""], [flag, "--out"], [flag, "a", "b"], [flag, "a", flag, "b"], [flag, "a", "--overwrite"],
                        [flag, "a", "--out", "x.html"], [flag, "a", "--show-default-parameters"]] {
            XCTAssertThrowsError(try ModelStructureCLI.parse(refused), "\(refused)")
        }
    }
}
