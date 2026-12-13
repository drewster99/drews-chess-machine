import XCTest
@testable import DrewsChessMachine

/// The ablation map's unit selection grammar (`AblationMapCLI.selectUnits`).
final class AblationUnitSelectionTests: XCTestCase {

    /// A small unit list: 2 input planes, 2 stem channels, block 0's branch
    /// (whole + 4 channels) and mid (4 channels), 2 value fc1 units.
    private static let all: [AblationMapCLI.Unit] = {
        var units: [AblationMapCLI.Unit] = []
        func add(_ site: AblationSiteID, _ count: Int, whole: Bool = false) {
            if whole { units.append(.init(name: site.description, site: site, index: nil)) }
            for i in 0..<count {
                units.append(.init(name: "\(site).\(site.unitPrefix)\(String(format: "%03d", i))", site: site, index: i))
            }
        }
        add(.inputPlanes, 2)
        add(.stem, 2)
        add(.blockMid(block: 0), 4)
        add(.blockBranch(block: 0), 4, whole: true)
        add(.valueFC1, 2)
        return units.sorted { $0.site < $1.site }
    }()

    private func names(_ items: [String]) throws -> [String] {
        try AblationMapCLI.selectUnits(items, from: Self.all).map(\.name)
    }

    func testExactNamesWholeSitesAndWildcards() throws {
        XCTAssertEqual(try names(["block0.branch.ch002"]), ["block0.branch.ch002"])
        XCTAssertEqual(try names(["block0.branch"]), ["block0.branch"])
        XCTAssertEqual(try names(["block0.mid.*"]),
                       ["block0.mid.ch000", "block0.mid.ch001", "block0.mid.ch002", "block0.mid.ch003"])
    }

    func testRangesAreInclusiveAndRefusedOutsideTheSite() throws {
        XCTAssertEqual(try names(["block0.branch.ch001-002"]), ["block0.branch.ch001", "block0.branch.ch002"])
        XCTAssertThrowsError(try names(["block0.branch.ch002-009"]))
        XCTAssertThrowsError(try names(["block0.branch.ch003-001"]))
    }

    func testLevelKeywords() throws {
        XCTAssertEqual(try names(["inputs"]), ["input.plane000", "input.plane001"])
        XCTAssertEqual(try names(["stem"]), ["stem.ch000", "stem.ch001"])
        XCTAssertEqual(try names(["heads"]), ["value.fc1.u000", "value.fc1.u001"])
        XCTAssertEqual(try names(["blocks"]).count, 9, "4 mid + whole branch + 4 branch channels")
        XCTAssertEqual(try names(["channels"]).count, 10, "stem 2 + mid 4 + branch 4; not planes, not fc units")
    }

    func testRemovalsApplyLeftToRightAndAStartingRemovalStartsFromEverything() throws {
        XCTAssertEqual(try names(["block0.mid.*", "-block0.mid.ch001-002"]), ["block0.mid.ch000", "block0.mid.ch003"])
        XCTAssertEqual(try names(["-blocks", "-inputs"]), ["stem.ch000", "stem.ch001", "value.fc1.u000", "value.fc1.u001"])
        XCTAssertEqual(try names(["stem", "stem.ch000"]), ["stem.ch000", "stem.ch001"], "duplicates collapse")
    }

    func testAnEmptyResultOrAnUnknownItemIsRefused() {
        XCTAssertThrowsError(try names(["stem", "-stem"]))
        XCTAssertThrowsError(try names(["block7.branch"]))
        XCTAssertThrowsError(try names([]))
    }
}
