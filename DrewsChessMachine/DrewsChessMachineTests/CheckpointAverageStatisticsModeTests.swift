import XCTest
@testable import DrewsChessMachine

/// B2's batch-norm statistics mode (`--average-checkpoints-bn`,
/// `CheckpointAverageCLI.parseOptions`, `CheckpointAverage.average`): the
/// flag's parsing and the rule that averaged running statistics are the
/// arithmetic mean of the sources'. Pure: no Metal, no files.
final class CheckpointAverageStatisticsModeTests: XCTestCase {

    private let common = [CheckpointAverageCLI.flag,
                          CheckpointHistoryCLI.listFlag, "/tmp/list.json",
                          CheckpointAverageCLI.stepsFlag, "1000,2000",
                          CheckpointAverageCLI.outFlag, "/tmp/out.safetensors"]

    /// Protects: without the flag the command recalibrates, as before the
    /// option existed, and still needs its corpus.
    /// Fails if: the default mode changes, or the corpus stops being required
    /// for recalibration.
    func testDefaultIsRecalibrateAndNeedsTheCorpus() throws {
        let options = try CheckpointAverageCLI.parseOptions(common + [CheckpointAverageCLI.corpusFlag, "elite"])
        XCTAssertEqual(options.runningStatistics,
                       .recalibrate(corpusArgument: "elite", positions: CheckpointAverageCLI.defaultPositions))
        XCTAssertEqual(options.runningStatistics.mode, .recalibrate)
        XCTAssertEqual(options.steps, [1000, 2000])
        XCTAssertThrowsError(try CheckpointAverageCLI.parseOptions(common))
        let explicit = try CheckpointAverageCLI.parseOptions(
            common + [CheckpointAverageCLI.batchNormFlag, "recalibrate", CheckpointAverageCLI.corpusFlag, "elite",
                      CheckpointAverageCLI.positionsFlag, "512"])
        XCTAssertEqual(explicit.runningStatistics, .recalibrate(corpusArgument: "elite", positions: 512))
    }

    /// Protects: `average` needs no corpus and refuses the calibration flags,
    /// which nothing in that mode would read; an unknown mode is refused.
    /// Fails if: a calibration flag is silently ignored under `average`, or a
    /// misspelled mode falls back to a default.
    func testAverageModeRefusesCalibrationFlags() throws {
        let options = try CheckpointAverageCLI.parseOptions(common + [CheckpointAverageCLI.batchNormFlag, "average"])
        XCTAssertEqual(options.runningStatistics, .average)
        XCTAssertEqual(options.runningStatistics.mode, .average)
        XCTAssertThrowsError(try CheckpointAverageCLI.parseOptions(
            common + [CheckpointAverageCLI.batchNormFlag, "average", CheckpointAverageCLI.corpusFlag, "elite"]))
        XCTAssertThrowsError(try CheckpointAverageCLI.parseOptions(
            common + [CheckpointAverageCLI.batchNormFlag, "average", CheckpointAverageCLI.positionsFlag, "512"]))
        XCTAssertThrowsError(try CheckpointAverageCLI.parseOptions(
            common + [CheckpointAverageCLI.batchNormFlag, "pooled", CheckpointAverageCLI.corpusFlag, "elite"]))
        XCTAssertThrowsError(try CheckpointAverageCLI.parseOptions(
            common + [CheckpointAverageCLI.batchNormFlag, "average", CheckpointAverageCLI.batchNormFlag, "average"]))
    }

    /// Protects: the averaged running variance is the arithmetic mean of the
    /// sources' variances (decision: not the pooled mixture variance, mean of
    /// variances + variance of means), and the running mean the mean of means.
    /// Two sources with means 0 and 2 and variance 1 each: mean 1, variance 1
    /// (pooled would be 2).
    /// Fails if: the variance tensors are combined as a mixture, or running
    /// statistics are left out of the average (the `average` mode writes them
    /// as they come out of it).
    func testAveragedRunningStatisticsAreArithmeticMeans() throws {
        // A trainable, then one batch norm's running mean and variance.
        let first: [[Float]] = [[4], [0, 10], [1, 3]]
        let second: [[Float]] = [[6], [2, 20], [1, 5]]
        let averaged = try CheckpointAverage.average([first, second], tensorCount: 3)
        XCTAssertEqual(averaged, [[5], [1, 15], [1, 4]])
    }
}
