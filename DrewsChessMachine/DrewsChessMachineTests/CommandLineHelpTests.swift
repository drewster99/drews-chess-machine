import XCTest
@testable import DrewsChessMachine

/// Pins how the launch path resolves a help request. `--help` / `-h` used to
/// fall through to the top-level unknown-argument scan, which printed
/// "unrecognized argument(s): '--help'" to stderr and exited with the usage
/// error status. A help request must instead resolve to a help mode before any
/// other mode runs; `--derive-model` keeps its own, operation-catalog help.
final class CommandLineHelpTests: XCTestCase {

    func testLongHelpFlagAloneRequestsTopLevelUsage() {
        XCTAssertEqual(CommandLineHelp.request(in: ["--help"]), .topLevelUsage)
    }

    func testShortHelpFlagAloneRequestsTopLevelUsage() {
        XCTAssertEqual(CommandLineHelp.request(in: ["-h"]), .topLevelUsage)
    }

    func testHelpBesideAnotherModeStillRequestsTopLevelUsage() {
        XCTAssertEqual(CommandLineHelp.request(in: ["--train", "--help"]), .topLevelUsage)
        XCTAssertEqual(CommandLineHelp.request(in: ["-h", "--uci"]), .topLevelUsage)
        XCTAssertEqual(CommandLineHelp.request(in: ["--replay-corpus", "corpus", "--help"]), .topLevelUsage)
    }

    func testDeriveModelHelpRequestsDeriveModelUsage() {
        XCTAssertEqual(CommandLineHelp.request(in: [DeriveModelCLI.flag, "--help"]), .deriveModelUsage)
        XCTAssertEqual(CommandLineHelp.request(in: ["--help", DeriveModelCLI.flag]), .deriveModelUsage)
        XCTAssertEqual(CommandLineHelp.request(in: [DeriveModelCLI.flag, "-h"]), .deriveModelUsage)
    }

    func testNoHelpFlagRequestsNothing() {
        XCTAssertNil(CommandLineHelp.request(in: []))
        XCTAssertNil(CommandLineHelp.request(in: ["--train"]))
        XCTAssertNil(CommandLineHelp.request(in: ["--bogus"]))
        XCTAssertNil(CommandLineHelp.request(in: [DeriveModelCLI.flag, "--from", "a.safetensors"]))
        XCTAssertNil(CommandLineHelp.request(in: ["--helpme", "-help", "--h"]))
    }

    /// A process exit status is 8 bits: `exit(264)` reaches the shell as 8,
    /// which another command already uses. Three commands once documented (and
    /// returned) 260–285; every status the help text names must fit in 0…255.
    func testEveryDocumentedExitStatusFitsInEightBits() throws {
        let collapsed = CommandLineHelp.usageText
            .replacingOccurrences(of: #"\n\s+"#, with: " ", options: .regularExpression)
        let sentence = try NSRegularExpression(pattern: #"\b[Ee]xit(?:s| status:?)? (\d[^.]*)"#)
        let number = try NSRegularExpression(pattern: #"(?<![\d,.])(\d+)(?![\d,])"#)
        let text = collapsed as NSString
        var documented: [Int] = []
        for match in sentence.matches(in: collapsed, range: NSRange(location: 0, length: text.length)) {
            let clause = text.substring(with: match.range(at: 1)) as NSString
            for found in number.matches(in: clause as String, range: NSRange(location: 0, length: clause.length)) {
                let digits = clause.substring(with: found.range(at: 1))
                let value = try XCTUnwrap(Int(digits))
                documented.append(value)
            }
        }
        XCTAssertFalse(documented.isEmpty, "the scan must find the documented statuses")
        XCTAssertEqual(documented.filter { $0 > 255 }, [], "an exit status above 255 wraps modulo 256")
    }

    func testUsageTextDocumentsBothHelpSpellings() {
        let usageLines = CommandLineHelp.usageText.split(separator: "\n")
        XCTAssertTrue(usageLines.contains { $0.contains("--help, -h") },
                      "the usage text must list the help flag itself")
    }
}
