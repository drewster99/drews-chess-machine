import XCTest
@testable import DrewsChessMachine

/// Protects: `--play-match --match-tau`, the temperature both sides of a match
/// sample at. Without the flag a match must keep playing first choices, so
/// matches played before the flag existed stay comparable with new ones.
/// Fails if: the default stops being `firstChoice`, the three numbers are read
/// in another order, or a schedule the sampler cannot use (zero or negative
/// floor, start below the floor, negative decay, non-finite, wrong count) is
/// accepted instead of refused as a usage error.
final class PlayMatchCLITemperatureTests: XCTestCase {

    private let required = ["--play-match", "/tmp/a.safetensors", "--match-against", "/tmp/b.safetensors",
                            "--match-openings-corpus", "corpus", "--match-out", "/tmp/out.json"]

    func testWithoutTheFlagBothSidesPlayTheirFirstChoice() throws {
        let options = try PlayMatchCLI.Options.parse(required)
        XCTAssertEqual(options.temperature, PlayMatchCLI.firstChoiceTemperature)
        let schedule = options.temperature.schedule
        XCTAssertEqual([schedule.startTau, schedule.decayPerPly, schedule.floorTau],
                       [PlayMatchCLI.firstChoice.startTau, PlayMatchCLI.firstChoice.decayPerPly, PlayMatchCLI.firstChoice.floorTau])
        XCTAssertNil(schedule.dirichletNoise)
    }

    func testTheFlagReadsStartDecayAndFloorInThatOrder() throws {
        let decaying = try PlayMatchCLI.Options.parse(required + ["--match-tau", "0.11,0.02,0.01"])
        XCTAssertEqual(decaying.temperature, PlayMatchCLI.Temperature(start: 0.11, decayPerPly: 0.02, floor: 0.01))
        let schedule = decaying.temperature.schedule
        XCTAssertEqual([schedule.startTau, schedule.decayPerPly, schedule.floorTau], [0.11, 0.02, 0.01])
        XCTAssertNil(schedule.dirichletNoise)

        let flat = try PlayMatchCLI.Options.parse(required + ["--match-tau", " 0.5 , 0 , 0.5 "])
        XCTAssertEqual(flat.temperature, PlayMatchCLI.Temperature(start: 0.5, decayPerPly: 0, floor: 0.5))
    }

    func testUnusableSchedulesAreRefused() {
        let cases: [(name: String, value: String)] = [
            ("zero floor", "0.5,0,0"),
            ("negative floor", "0.5,0,-0.1"),
            ("start below the floor", "0.1,0,0.2"),
            ("negative decay", "0.5,-0.01,0.1"),
            ("not a number", "0.5,x,0.1"),
            ("infinite start", "inf,0,0.1"),
            ("NaN floor", "0.5,0,nan"),
            ("two numbers", "0.5,0.1"),
            ("four numbers", "0.5,0.1,0.1,0.1"),
            ("empty item", "0.5,,0.1"),
        ]
        for (name, value) in cases {
            XCTAssertThrowsError(try PlayMatchCLI.Options.parse(required + ["--match-tau", value]), name) {
                XCTAssertTrue($0 is InsightCLIArguments.UsageError, name)
            }
        }
        XCTAssertThrowsError(try PlayMatchCLI.Options.parse(required + ["--match-tau"]), "no value") {
            XCTAssertTrue($0 is InsightCLIArguments.UsageError, "no value")
        }
        XCTAssertThrowsError(
            try PlayMatchCLI.Options.parse(required + ["--match-tau", "0.5,0,0.5", "--match-tau", "0.4,0,0.4"]), "twice") {
            XCTAssertTrue($0 is InsightCLIArguments.UsageError, "twice")
        }
    }
}
