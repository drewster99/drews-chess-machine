import XCTest
@testable import DrewsChessMachine

/// A8's similarity (plan validation V-A8): debiased CKA from Gram entries
/// equals the estimator computed from the kernels; a paired pass's CKA
/// depends on the rows being paired; channel matching recovers a known
/// permutation and refuses matches that only the train fold supports; the
/// Hungarian assignment is optimal.
final class RepresentationSimilarityTests: XCTestCase {
    private func gaussian(_ random: inout DCMRandom) -> Double {
        let u = max(Double(random.next() >> 11) / Double(1 << 53), 1e-12)
        let v = Double(random.next() >> 11) / Double(1 << 53)
        return (-2 * log(u)).squareRoot() * cos(2 * .pi * v)
    }

    /// The Gram sums of two sites' rows in F3's layout (constant, X, Y,
    /// ‖x‖², ‖y‖²), through the accumulator's own row builder.
    private func pairedGram(x: [[Float]], y: [[Float]]) throws -> (gram: GramSums, layout: ActivationFeatureLayout) {
        let n = x.count, p = x[0].count, q = y[0].count
        let accumulator = ActivationStatsAccumulator(
            sites: [.init(name: "A:s", units: p, squares: 1), .init(name: "B:s", units: q, squares: 1)],
            withLabels: false, withMoments: false)
        let values = ["A:s": x.flatMap { $0 }, "B:s": y.flatMap { $0 }]
        let rows = try accumulator.positionRows(values: values, count: n, labels: [])
        let gram = ActivationGram(dimension: accumulator.positionLayout.dimension)
        try rows.withUnsafeBufferPointer { try gram.add(featureMajor: $0, rows: n) }
        return (try GramSums(dimension: gram.dimension, matrix: gram.matrix), accumulator.positionLayout)
    }

    /// The unbiased HSIC computed directly from the n × n kernels (the
    /// estimator's definition), for the oracle.
    private func directHSIC(_ x: [[Float]], _ y: [[Float]]) -> Double {
        let n = x.count
        func kernel(_ rows: [[Float]]) -> [[Double]] {
            (0..<n).map { i in (0..<n).map { j in i == j ? 0 : zip(rows[i], rows[j]).reduce(0.0) { $0 + Double($1.0) * Double($1.1) } } }
        }
        let k = kernel(x), l = kernel(y)
        var trace = 0.0, sumK = 0.0, sumL = 0.0, oneKL = 0.0
        for i in 0..<n {
            for j in 0..<n { trace += k[i][j] * l[j][i]; sumK += k[i][j]; sumL += l[i][j] }
        }
        for i in 0..<n {
            let rowK = k[i].reduce(0, +), rowL = l[i].reduce(0, +)
            oneKL += rowK * rowL
        }
        let nn = Double(n)
        return (trace + sumK * sumL / ((nn - 1) * (nn - 2)) - 2 / (nn - 2) * oneKL) / (nn * (nn - 3))
    }

    private func randomRows(_ n: Int, _ width: Int, _ random: inout DCMRandom) -> [[Float]] {
        (0..<n).map { _ in (0..<width).map { _ in Float(gaussian(&random)) } }
    }

    /// Protects: every term of debiased CKA read from Gram entries (cross
    /// products, column sums, the norm columns). Fails if any of the
    /// estimator's three terms or its normalization were wrong; CKA of a site
    /// with itself is 1 (sanity only).
    func testDebiasedCKAFromGramEntriesEqualsTheKernelEstimator() throws {
        var random = DCMRandom(seed: 5)
        let x = randomRows(40, 6, &random)
        let y = x.map { row in [row[0] + row[1], row[2] * 2, Float(gaussian(&random))] }
        let (gram, layout) = try pairedGram(x: x, y: y)
        let a = try XCTUnwrap(RepresentationSimilarity.columns(of: "A:s", in: layout))
        let b = try XCTUnwrap(RepresentationSimilarity.columns(of: "B:s", in: layout))
        XCTAssertEqual(try DebiasedCKA.hsic(gram, a, b), directHSIC(x, y), accuracy: 1e-9 * abs(directHSIC(x, y)) + 1e-12)
        XCTAssertEqual(try DebiasedCKA.hsic(gram, a, a), directHSIC(x, x), accuracy: 1e-9 * abs(directHSIC(x, x)))
        XCTAssertEqual(try XCTUnwrap(try DebiasedCKA.cka(gram, a, a)), 1, accuracy: 1e-12)
    }

    /// Protects: cross-model CKA uses the paired rows (V-A8: shuffling one
    /// model's rows drops it to the shuffled baseline), and the estimator is
    /// debiased (two independent random sites score near 0, where the biased
    /// estimator would not). Fails if the pairing were unused or the
    /// estimator biased.
    func testShuffledPairingDropsCKAToTheBaseline() throws {
        var random = DCMRandom(seed: 17)
        let x = randomRows(600, 16, &random)
        let y = x.map { row in (0..<16).map { row[$0] * 0.9 + row[($0 + 1) % 16] * 0.3 } }
        var order = Array(0..<600)
        ConceptProbe.shuffle(&order, random: &random)
        let shuffled = order.map { y[$0] }
        let paired = try pairedGram(x: x, y: y)
        let unpaired = try pairedGram(x: x, y: shuffled)
        let independent = try pairedGram(x: x, y: randomRows(600, 16, &random))
        func cka(_ built: (gram: GramSums, layout: ActivationFeatureLayout)) throws -> Double {
            let a = try XCTUnwrap(RepresentationSimilarity.columns(of: "A:s", in: built.layout))
            let b = try XCTUnwrap(RepresentationSimilarity.columns(of: "B:s", in: built.layout))
            return try XCTUnwrap(try DebiasedCKA.cka(built.gram, a, b))
        }
        XCTAssertGreaterThan(try cka(paired), 0.9)
        XCTAssertLessThan(abs(try cka(unpaired)), 0.05)
        XCTAssertLessThan(abs(try cka(independent)), 0.05)
    }

    /// Protects: matching fits on train and judges on test. A known channel
    /// permutation (plus noise) is recovered exactly and accepted; pure-noise
    /// channels whose train correlations clear 0.5 by chance (few train
    /// rows) fall below it on the test fold and are reported unmatched.
    /// Fails if matches were accepted on the train fold or the assignment
    /// were not optimal.
    func testMatchingRecoversAPermutationAndRefusesTrainOnlyMatches() throws {
        var random = DCMRandom(seed: 23)
        let permutation = [3, 0, 4, 1, 5, 2]
        func permuted(_ n: Int) -> (x: [[Float]], y: [[Float]]) {
            let x = randomRows(n, 6, &random)
            return (x, x.map { row in (0..<6).map { row[permutation.firstIndex(of: $0) ?? 0] + 0.1 * Float(gaussian(&random)) } })
        }
        let train = permuted(400), test = permuted(400)
        let trainGram = try pairedGram(x: train.x, y: train.y), testGram = try pairedGram(x: test.x, y: test.y)
        let a = try XCTUnwrap(RepresentationSimilarity.columns(of: "A:s", in: trainGram.layout))
        let b = try XCTUnwrap(RepresentationSimilarity.columns(of: "B:s", in: trainGram.layout))
        let matching = try RepresentationSimilarity.match(site: "s", a: a, b: b, rows: .position, train: trainGram.gram,
                                                          test: testGram.gram)
        XCTAssertEqual(matching.matches.count, 6)
        for match in matching.matches {
            XCTAssertEqual(match.b, permutation[match.a])
            XCTAssertTrue(match.accepted)
        }
        // Noise: 6 train rows give chance correlations above 0.5; 4,000 test rows do not.
        let noiseTrain = try pairedGram(x: randomRows(6, 6, &random), y: randomRows(6, 6, &random))
        let noiseTest = try pairedGram(x: randomRows(4_000, 6, &random), y: randomRows(4_000, 6, &random))
        let noise = try RepresentationSimilarity.match(site: "s", a: a, b: b, rows: .position, train: noiseTrain.gram,
                                                       test: noiseTest.gram)
        XCTAssertTrue(noise.matches.contains { $0.trainCorrelation >= 0.5 }, "the fixture must have a chance train match")
        XCTAssertTrue(noise.matches.allSatisfy { !$0.accepted })
        XCTAssertEqual(noise.unmatchedA, Array(0..<6))
    }

    /// Protects: the Hungarian assignment is a maximum (against brute force
    /// over every assignment), square and rectangular. Fails on a greedy or
    /// off-by-one implementation.
    func testHungarianAssignmentIsOptimal() throws {
        var random = DCMRandom(seed: 29)
        for (rows, columns) in [(4, 4), (3, 5), (5, 5), (1, 3)] {
            for _ in 0..<20 {
                let scores = (0..<(rows * columns)).map { _ in gaussian(&random) }
                let assignment = try HungarianAssignment.maximize(scores, rows: rows, columns: columns)
                XCTAssertEqual(Set(assignment).count, rows)
                let total = assignment.enumerated().reduce(0.0) { $0 + scores[$1.offset * columns + $1.element] }
                var best = -Double.infinity
                func search(_ row: Int, _ used: Set<Int>, _ sum: Double) {
                    guard row < rows else { best = max(best, sum); return }
                    for column in 0..<columns where !used.contains(column) {
                        search(row + 1, used.union([column]), sum + scores[row * columns + column])
                    }
                }
                search(0, [], 0)
                XCTAssertEqual(total, best, accuracy: 1e-12)
            }
        }
    }
}
