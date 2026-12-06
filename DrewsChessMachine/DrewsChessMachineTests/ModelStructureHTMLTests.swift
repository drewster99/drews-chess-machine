//
//  ModelStructureHTMLTests.swift
//  DrewsChessMachineTests
//
//  `--model-structure-html` (MODEL_STRUCTURE_VIEW_PLAN.md phase 4): the page
//  is self-contained (no script, no link, no URL), draws exactly the layout's
//  boxes, connectors and arrowheads, escapes every text, carries light and
//  dark colors; the write never replaces anything without `--overwrite` and
//  never replaces a folder even with it; the arguments are strict.
//

import XCTest
@testable import DrewsChessMachine

final class ModelStructureHTMLTests: XCTestCase {

    private typealias F = StructureViewFixtures

    private func report(_ arch: NetworkArchitecture, label: String = "fixture") throws -> ModelStructureReport {
        let resolved = ArchitecturePresetStore.ResolvedArchitecture(
            named: NamedArchitecture(label: label, architecture: arch), sourceName: "fixture", presetName: nil)
        return try ModelStructureReport(source: .architecture(resolved), architecture: arch)
    }

    private func occurrences(of needle: String, in text: String) -> Int {
        text.components(separatedBy: needle).count - 1
    }

    private func temporaryFolder() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("model-structure-html-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        addTeardownBlock {
            try FileManager.default.removeItem(at: url)
        }
        return url
    }

    // MARK: Page

    func testThePageIsSelfContained() throws {
        let html = ModelStructureHTML.document(for: try report(F.currentPreset(with: [F.twoSetBranch()])))
        for forbidden in ["<script", "<link", "src=", "href=", "http:", "https:", "url(", "@import"] {
            XCTAssertFalse(html.lowercased().contains(forbidden), forbidden)
        }
        XCTAssertEqual(occurrences(of: "<style>", in: html), 1)
        XCTAssertTrue(html.hasPrefix("<!doctype html>"))
        XCTAssertTrue(html.contains("prefers-color-scheme: dark"))
    }

    func testTheSVGDrawsExactlyTheLayout() throws {
        let arch = F.staircase(with: [F.branch(name: "a", insertion: .afterStem),
                                      F.twoSetBranch(name: "b", insertion: .afterBlock(index: 4))])
        let reported = try report(arch)
        let layout = ArchitectureLayout.make(for: reported.description)
        let svg = ModelStructureHTML.svg(layout)
        XCTAssertEqual(occurrences(of: "<svg ", in: svg), 1)
        XCTAssertEqual(occurrences(of: "<rect ", in: svg), layout.boxes.filter { $0.role != .total }.count)
        XCTAssertEqual(occurrences(of: "<polyline ", in: svg), layout.connectors.count)
        XCTAssertEqual(occurrences(of: "<polygon ", in: svg), layout.connectors.filter { !$0.arrowhead.isEmpty }.count)
        XCTAssertEqual(occurrences(of: "<text ", in: svg), layout.boxes.map(\.lines.count).reduce(0, +))
        let html = ModelStructureHTML.document(for: reported)
        for section in reported.description.allSections {
            XCTAssertTrue(html.contains(ModelStructureHTML.escape(section.title)), section.id)
        }
        XCTAssertTrue(html.contains("Engram tables"))
    }

    func testTextIsEscaped() throws {
        XCTAssertEqual(ModelStructureHTML.escape("a<b>&\"c'"), "a&lt;b&gt;&amp;&quot;c&#39;")
        // U+0600 is a prepended mark: "\u{0600}<" is one Character, and its
        // `<` must still be escaped.
        XCTAssertFalse(ModelStructureHTML.escape("\u{0600}<i>").unicodeScalars.contains("<"))
        let html = ModelStructureHTML.document(for: try report(.preset(.v4_5block_7x7), label: "<script>x & y</script>"))
        XCTAssertFalse(html.contains("<script>x"))
        XCTAssertTrue(html.contains("&lt;script&gt;x &amp; y&lt;/script&gt;"))
    }

    // MARK: Write

    func testAPageIsWrittenAsANewFile() throws {
        let url = try temporaryFolder().appendingPathComponent("page.html")
        try ModelStructureHTML.write("<p>one</p>", to: url, overwrite: false)
        XCTAssertEqual(try String(contentsOf: url, encoding: .utf8), "<p>one</p>")
    }

    func testAnExistingFileIsReplacedOnlyWithOverwrite() throws {
        let url = try temporaryFolder().appendingPathComponent("page.html")
        try Data("old".utf8).write(to: url)
        XCTAssertThrowsError(try ModelStructureHTML.write("<p>new</p>", to: url, overwrite: false)) { error in
            guard case .alreadyExists? = error as? FileSafetyError else { return XCTFail("\(error)") }
        }
        XCTAssertEqual(try String(contentsOf: url, encoding: .utf8), "old")
        try ModelStructureHTML.write("<p>new</p>", to: url, overwrite: true)
        XCTAssertEqual(try String(contentsOf: url, encoding: .utf8), "<p>new</p>")
    }

    func testAFolderIsNeverReplaced() throws {
        let folder = try temporaryFolder().appendingPathComponent("page.html", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        XCTAssertThrowsError(try ModelStructureHTML.write("<p>x</p>", to: folder, overwrite: true))
        XCTAssertThrowsError(try ModelStructureHTML.write("<p>x</p>", to: folder, overwrite: false))
        var isDirectory: ObjCBool = false
        XCTAssertTrue(FileManager.default.fileExists(atPath: folder.path, isDirectory: &isDirectory))
        XCTAssertTrue(isDirectory.boolValue)
    }

    // MARK: Arguments

    func testParse() throws {
        let flag = ModelStructureCLI.htmlFlag
        XCTAssertEqual(try ModelStructureCLI.parse([flag, "nt8y", "--out", "a.html"]),
                       ModelStructureCLI.Arguments(source: "nt8y", mode: .html(outPath: "a.html", overwrite: false)))
        XCTAssertEqual(try ModelStructureCLI.parse(["--overwrite", "--out", "B.HTML", flag, "m.safetensors"]),
                       ModelStructureCLI.Arguments(source: "m.safetensors", mode: .html(outPath: "B.HTML", overwrite: true)))
        let refused: [[String]] = [
            [flag, "a"],                                                  // no --out
            [flag, "a", "--out", "a.safetensors"],                        // not .html
            [flag, "a", "--out", "a.html", "--out", "b.html"],
            [flag, "a", "--out", "a.html", "--overwrite", "--overwrite"],
            [flag, "a", "--out"],
            [flag, "a", "--out", "a.html", ModelStructureCLI.textFlag, "b"],
            [flag, "a", "--out", "a.html", "--force"],
        ]
        for arguments in refused {
            XCTAssertThrowsError(try ModelStructureCLI.parse(arguments), "\(arguments)")
        }
    }
}
