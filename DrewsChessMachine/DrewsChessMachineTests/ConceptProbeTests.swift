import XCTest
@testable import DrewsChessMachine

/// A3's concept probes (plan validation V-A3): the ridge fit from Gram sums
/// recovers a planted linear label, shuffled labels score at chance, the
/// control task keeps each (fold, square, piece state) group's values, the
/// ranking metrics equal hand-worked values, and the statistics sample's
/// folds share no position.
final class ConceptProbeTests: XCTestCase {
    /// A Gram matrix over feature-major rows (column 0 constant), built the
    /// way F3 builds one.
    private func gram(rows: [[Double]]) throws -> GramSums {
        let dimension = rows[0].count + 1
        let accumulator = ActivationGram(dimension: dimension)
        var featureMajor = [Double](repeating: 0, count: dimension * rows.count)
        for (r, row) in rows.enumerated() {
            featureMajor[r] = 1
            for (c, value) in row.enumerated() { featureMajor[(c + 1) * rows.count + r] = value }
        }
        try featureMajor.withUnsafeBufferPointer { try accumulator.add(featureMajor: $0, rows: rows.count) }
        return try GramSums(dimension: dimension, matrix: accumulator.matrix)
    }

    private func gaussian(_ random: inout DCMRandom) -> Double {
        let u = max(Double(random.next() >> 11) / Double(1 << 53), 1e-12)
        let v = Double(random.next() >> 11) / Double(1 << 53)
        return (-2 * log(u)).squareRoot() * cos(2 * .pi * v)
    }

    /// Protects: a probe fitted on train and selected on validation recovers
    /// a planted linear label (weights, intercept, test R² near 1), and a
    /// planted binary label ranks almost perfectly. Fails if the centering,
    /// the intercept, the penalty's scale or the validation error were wrong.
    func testAPlantedLinearLabelIsRecovered() throws {
        var random = DCMRandom(seed: 7)
        let weights = [0.8, -1.5, 0.0, 2.25], intercept = 0.4
        func rows(_ n: Int) -> [[Double]] {
            (0..<n).map { _ in
                let x = (0..<4).map { _ in gaussian(&random) }
                let y = zip(x, weights).reduce(intercept) { $0 + $1.0 * $1.1 } + 0.01 * gaussian(&random)
                return x + [y]
            }
        }
        let validationRows = rows(500)
        let train = try gram(rows: rows(2_000)), validation = try gram(rows: validationRows)
        let fits = try RidgeFit.select(train: train, validation: validation, features: [1, 2, 3, 4], targets: [5])
        let fit = fits[0].fit
        // The validation error of the chosen λ, from sums, equals the
        // residuals summed over the validation rows themselves.
        let direct = validationRows.reduce(0.0) { total, row in
            let residual = row[4] - row.prefix(4).withUnsafeBufferPointer { fit.score($0) }
            return total + residual * residual
        }
        let chosen = try XCTUnwrap(RidgeFit.relativeLambdaGrid.firstIndex {
            abs($0 * RidgeFit.penaltyScale(train, features: [1, 2, 3, 4]) - fit.lambda) <= 1e-12 * fit.lambda
        })
        XCTAssertEqual(fits[0].validationErrors[chosen], direct, accuracy: 1e-9 * direct)
        for (f, weight) in weights.enumerated() { XCTAssertEqual(fit.weights[f], weight, accuracy: 2e-3) }
        XCTAssertEqual(fit.intercepts[0], intercept, accuracy: 2e-3)
        let test = rows(1_000)
        let scores = test.map { row in Float(row.prefix(4).withUnsafeBufferPointer { fit.score($0) }) }
        let metrics = ConceptProbe.metrics(scores: scores, labels: test.map { Float($0[4]) }, binary: false)
        XCTAssertGreaterThan(try XCTUnwrap(metrics.r2), 0.999)
        // A binary label planted on the same features ranks almost perfectly.
        let binaryTrain = try gram(rows: rows(2_000).map { Array($0.prefix(4)) + [$0[4] > intercept ? 1 : 0] })
        let binaryValidation = try gram(rows: rows(500).map { Array($0.prefix(4)) + [$0[4] > intercept ? 1 : 0] })
        let binaryFit = try RidgeFit.select(train: binaryTrain, validation: binaryValidation, features: [1, 2, 3, 4],
                                            targets: [5])[0].fit
        let binaryTest = rows(1_000)
        let binaryScores = binaryTest.map { row in Float(row.prefix(4).withUnsafeBufferPointer { binaryFit.score($0) }) }
        let ranking = ConceptProbe.rankingMetrics(scores: binaryScores, positive: binaryTest.map { $0[4] > intercept })
        XCTAssertGreaterThan(try XCTUnwrap(ranking.auroc), 0.97)
    }

    /// Protects: a probe of a label with no relation to the features scores
    /// at chance on held-out rows (V-A3: shuffled labels give AUROC within
    /// 0.02 of 0.5). Fails if the test rows leaked into the fit or the
    /// metric favoured either class.
    func testShuffledLabelsScoreAtChance() throws {
        var random = DCMRandom(seed: 11)
        func rows(_ n: Int) -> [[Double]] {
            (0..<n).map { _ in (0..<8).map { _ in gaussian(&random) } + [random.nextBounded(4) == 0 ? 1 : 0] }
        }
        let fit = try RidgeFit.select(train: try gram(rows: rows(4_000)), validation: try gram(rows: rows(1_000)),
                                      features: Array(1...8), targets: [9])[0].fit
        let test = rows(20_000)
        let scores = test.map { row in Float(row.prefix(8).withUnsafeBufferPointer { fit.score($0) }) }
        let auroc = try XCTUnwrap(ConceptProbe.rankingMetrics(scores: scores, positive: test.map { $0[8] > 0.5 }).auroc)
        XCTAssertEqual(auroc, 0.5, accuracy: 0.02)
    }

    /// Protects: the ranking metrics' definitions, against scikit-learn's
    /// documented example (AUROC 0.75, average precision 0.8333) and a tie
    /// shared by both classes (each tied pair counts one half). Fails if ties
    /// were broken by order or precision were read at every row.
    func testRankingMetricsEqualHandWorkedValues() throws {
        let example = ConceptProbe.rankingMetrics(scores: [0.1, 0.4, 0.35, 0.8], positive: [false, false, true, true])
        XCTAssertEqual(try XCTUnwrap(example.auroc), 0.75, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(example.averagePrecision), 5.0 / 6.0, accuracy: 1e-12)
        let tied = ConceptProbe.rankingMetrics(scores: [0.5, 0.5, 0.2, 0.9], positive: [true, false, false, true])
        // Pairs (pos, neg): (0.5, 0.5) = 1/2, (0.5, 0.2) = 1, (0.9, 0.5) = 1, (0.9, 0.2) = 1 → 3.5 / 4.
        XCTAssertEqual(try XCTUnwrap(tied.auroc), 0.875, accuracy: 1e-12)
        // Thresholds 0.9 (1/1), 0.5 (2/3): AP = 1/2·1 + 1/2·2/3.
        XCTAssertEqual(try XCTUnwrap(tied.averagePrecision), 0.5 + 1.0 / 3.0, accuracy: 1e-12)
        // Positives only: no AUROC; every threshold's precision is 1.
        let positivesOnly = ConceptProbe.rankingMetrics(scores: [1, 2, 2], positive: [true, true, true])
        XCTAssertNil(positivesOnly.auroc)
        XCTAssertEqual(positivesOnly.averagePrecision, 1)
        XCTAssertNil(ConceptProbe.rankingMetrics(scores: [1, 2], positive: [false, false]).averagePrecision)
    }

    /// Protects: the control task permutes each square label only among rows
    /// of the same fold, square and piece state, so each group keeps its
    /// values' multiset (prevalence per square and piece) while rows move,
    /// and the 13 piece-state labels (constant within a group) are unchanged.
    /// Fails if the permutation crossed folds, squares or pieces, or left
    /// every label in place.
    func testTheControlTaskPermutesWithinFoldSquareAndPiece() {
        let positions = 60, labelCount = 15, squares = 64
        var random = DCMRandom(seed: 3)
        let folds: [ActivationSample.Fold] = (0..<positions).map { [.train, .validation, .test][$0 % 3] }
        let states = (0..<(positions * squares)).map { _ in UInt8(random.nextBounded(3)) }
        var labels = [UInt8](repeating: 0, count: positions * squares * labelCount)
        for row in 0..<(positions * squares) {
            labels[row * labelCount + Int(states[row])] = 1
            for label in 13..<labelCount { labels[row * labelCount + label] = UInt8(random.nextBounded(2)) }
        }
        var shuffle = DCMRandom(seed: 99)
        let control = ConceptProbe.controlSquareLabels(labels, labelCount: labelCount, folds: folds, states: states, random: &shuffle)
        var moved = 0
        for fold in 0..<3 {
            for square in 0..<squares {
                for state in 0..<3 {
                    let rows = (0..<positions).filter { $0 % 3 == fold }.map { $0 * squares + square }
                        .filter { Int(states[$0]) == state }
                    for label in 0..<labelCount {
                        let before = rows.map { labels[$0 * labelCount + label] }.sorted()
                        let after = rows.map { control[$0 * labelCount + label] }.sorted()
                        XCTAssertEqual(before, after, "fold \(fold) square \(square) state \(state) label \(label)")
                        if label < 13 {
                            XCTAssertEqual(rows.map { labels[$0 * labelCount + label] }, rows.map { control[$0 * labelCount + label] })
                        } else {
                            moved += zip(rows.map { labels[$0 * labelCount + label] }, rows.map { control[$0 * labelCount + label] })
                                .filter { $0 != $1 }.count
                        }
                    }
                }
            }
        }
        XCTAssertGreaterThan(moved, 0, "the control task must move values between rows")
    }

    /// Protects: the statistics sample keeps every position in one fold (V-A3:
    /// folds share no `PositionKey`; F3's folds by game-ID hash). Reads the
    /// real sample file the app wrote for phase 5; skips when it is absent.
    /// Fails if a position (a transposition from another game) appeared in
    /// two folds.
    func testTheStatisticsSampleFoldsShareNoPosition() throws {
        let url = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(
            "Library/Application Support/DrewsChessMachine/Insight/activation-stats/heldout-2026-10-sample-20000.json")
        guard FileManager.default.fileExists(atPath: url.path) else { throw XCTSkip("phase 5's sample file is not on this Mac") }
        let (sample, _) = try ActivationSample.read(at: url)
        let positions = try sample.positions()
        var foldOf: [PositionKey: ActivationSample.Fold] = [:]
        for position in positions {
            let key = PositionKey(from: position.state)
            if let earlier = foldOf[key] { XCTAssertEqual(earlier, position.fold) }
            foldOf[key] = position.fold
        }
        XCTAssertEqual(foldOf.count, positions.count)
        XCTAssertEqual(Set(positions.map(\.fold)), Set(ActivationSample.Fold.allCases))
    }
}
