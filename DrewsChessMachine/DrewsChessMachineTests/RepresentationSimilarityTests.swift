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

    /// Protects: a channel constant over the rows (a non-dyadic value, whose centered sum Σx² − (Σx)²/n keeps fp64
    /// rounding) has σ = 0 and no correlation, and r never leaves [−1, 1].
    /// Fails if: the rounding (≈ 6e-10 here) passes for variance, giving the constant channel a small σ and a finite,
    /// meaningless r (A8's test fold), or a correlation of a column with itself rounds past 1.
    func testAConstantChannelHasNoCorrelation() throws {
        let n = 20_000
        let constant = Double(Float(0.3))
        // Column 0 is the layout's constant 1, so row 0 holds the row count and each column's sum.
        var products = [Double](repeating: 0, count: 9)
        for row in 0..<n {
            let values = [1, constant, Double(row % 7) * 0.37]
            for i in 0..<3 {
                for j in 0..<3 { products[i * 3 + j] += values[i] * values[j] }
            }
        }
        let gram = try GramSums(dimension: 3, matrix: products)
        XCTAssertGreaterThan(gram.entry(1, 1) - gram.sum(1) * gram.sum(1) / gram.rows, 0,
                             "the fixture must leave rounding in the constant column's centered sum")
        XCTAssertEqual(ChannelCorrelation.standardDeviations(gram, [1]), [0])
        XCTAssertTrue(ChannelCorrelation.matrix(gram, [1], [2])[0].isNaN)
        let selfCorrelation = ChannelCorrelation.matrix(gram, [2], [2])[0]
        XCTAssertLessThanOrEqual(abs(selfCorrelation), 1)
        XCTAssertEqual(selfCorrelation, 1, accuracy: 1e-12)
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
        order.stableShuffle(using: &random)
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

    /// Protects: the estimator is debiased (V-A8: the random-network
    /// baseline uses debiased CKA). With fewer rows than features, two
    /// independent random sites have a large biased linear CKA (checked
    /// directly here, so the fixture discriminates) and a debiased CKA near
    /// 0. Fails if the biased estimator were used.
    func testDebiasedCKADiffersFromTheBiasedEstimator() throws {
        var random = DCMRandom(seed: 37)
        let x = randomRows(60, 50, &random), y = randomRows(60, 50, &random)
        let built = try pairedGram(x: x, y: y)
        let a = try XCTUnwrap(RepresentationSimilarity.columns(of: "A:s", in: built.layout))
        let b = try XCTUnwrap(RepresentationSimilarity.columns(of: "B:s", in: built.layout))
        // Biased linear CKA: ‖YcᵀXc‖² / (‖XcᵀXc‖·‖YcᵀYc‖) on centered columns.
        func centered(_ rows: [[Float]]) -> [[Double]] {
            let n = Double(rows.count)
            let means = (0..<rows[0].count).map { c in rows.reduce(0.0) { $0 + Double($1[c]) } / n }
            return rows.map { row in row.enumerated().map { Double($1) - means[$0] } }
        }
        func cross(_ p: [[Double]], _ q: [[Double]]) -> Double {
            var total = 0.0
            for i in 0..<p[0].count {
                for j in 0..<q[0].count {
                    let value = zip(p, q).reduce(0.0) { $0 + $1.0[i] * $1.1[j] }
                    total += value * value
                }
            }
            return total
        }
        let cx = centered(x), cy = centered(y)
        let biased = cross(cx, cy) / (cross(cx, cx) * cross(cy, cy)).squareRoot()
        XCTAssertGreaterThan(biased, 0.3, "the fixture must have a large biased CKA")
        XCTAssertLessThan(abs(try XCTUnwrap(try DebiasedCKA.cka(built.gram, a, b))), 0.1)
    }

    /// Protects: a channel constant on the test fold leaves its match
    /// unaccepted with no test r (JSON null), without losing the other
    /// matches or the report's encoding; sites of different widths are
    /// matched (rectangular), with the extra channels unmatched. Fails if a
    /// NaN reached the encoder or unequal widths were skipped.
    func testMatchingEncodesAConstantTestChannelAndUnequalWidths() throws {
        var random = DCMRandom(seed: 43)
        func rows(_ n: Int, constantOnTest: Bool) -> (x: [[Float]], y: [[Float]]) {
            let x = randomRows(n, 4, &random)
            let y = x.map { row in [row[0], row[1], row[2], constantOnTest ? 0 : row[3]] + [Float(gaussian(&random)), Float(gaussian(&random))] }
            return (x, y)
        }
        let train = rows(300, constantOnTest: false), test = rows(300, constantOnTest: true)
        let trainGram = try pairedGram(x: train.x, y: train.y), testGram = try pairedGram(x: test.x, y: test.y)
        let a = try XCTUnwrap(RepresentationSimilarity.columns(of: "A:s", in: trainGram.layout))
        let b = try XCTUnwrap(RepresentationSimilarity.columns(of: "B:s", in: trainGram.layout))
        let matching = try RepresentationSimilarity.match(site: "s", a: a, b: b, rows: .position, train: trainGram.gram,
                                                          test: testGram.gram)
        XCTAssertEqual(matching.channelsA, 4)
        XCTAssertEqual(matching.channelsB, 6)
        XCTAssertEqual(matching.matches.count, 4)
        let constant = try XCTUnwrap(matching.matches.first { $0.a == 3 })
        XCTAssertNil(constant.testCorrelation)
        XCTAssertFalse(constant.accepted)
        XCTAssertEqual(matching.matches.filter(\.accepted).map(\.a).sorted(), [0, 1, 2])
        XCTAssertEqual(matching.unmatchedB.count, 3)
        let encoded = try JSONSerialization.jsonObject(with: JSONEncoder().encode(matching)) as? [String: Any]
        XCTAssertNotNil(encoded)
    }

    /// Protects: the margin is the A channel's best minus second-best train r,
    /// whatever the assignment chose (A8's definition). Fails if it were read
    /// from the assigned partner.
    func testTheMarginIsBestMinusSecondBest() throws {
        // A0 leans to B0 (r ≈ 0.75) over B1 (≈ 0.66); A1 is almost B0 (≈ 0.99):
        // the optimal assignment gives A0 its second choice, B1.
        var random = DCMRandom(seed: 47)
        func rows(_ n: Int) -> (x: [[Float]], y: [[Float]]) {
            var x: [[Float]] = [], y: [[Float]] = []
            for _ in 0..<n {
                let u = gaussian(&random), v = gaussian(&random)
                x.append([Float(0.9 * u + 0.8 * v + 0.1 * gaussian(&random)), Float(0.85 * u + 0.1 * v + 0.1 * gaussian(&random))])
                y.append([Float(u), Float(v)])
            }
            return (x, y)
        }
        let data = rows(2_000)
        let built = try pairedGram(x: data.x, y: data.y)
        let a = try XCTUnwrap(RepresentationSimilarity.columns(of: "A:s", in: built.layout))
        let b = try XCTUnwrap(RepresentationSimilarity.columns(of: "B:s", in: built.layout))
        let matching = try RepresentationSimilarity.match(site: "s", a: a, b: b, rows: .position, train: built.gram, test: built.gram)
        let correlations = ChannelCorrelation.matrix(built.gram, a.features, b.features)
        XCTAssertEqual(matching.matches.first { $0.a == 0 }?.b, 1, "the fixture must give A0 its second choice")
        for match in matching.matches {
            let row = [correlations[match.a * 2], correlations[match.a * 2 + 1]].sorted(by: >)
            XCTAssertEqual(try XCTUnwrap(match.margin), row[0] - row[1], accuracy: 1e-12)
            XCTAssertGreaterThanOrEqual(try XCTUnwrap(match.margin), 0)
        }
    }

    /// Protects: the report reads train for the matching and test for its
    /// acceptance (V-A8 wiring through a written paired folder): a channel
    /// pair correlated on train and independent on test is matched but not
    /// accepted, with the test fold's own r. Fails if the report passed train
    /// twice or test for the fit.
    func testTheReportFitsOnTrainAndScoresOnTest() throws {
        var random = DCMRandom(seed: 53)
        var allX: [[Float]] = [], allY: [[Float]] = []
        // Train pairs channel c with c; validation with c + 1 (so a fit on the
        // wrong fold would match differently); test is unrelated.
        func fold(related: Bool, shift: Int = 0) -> [String: [Float]] {
            let x = randomRows(400, 3, &random)
            let y = related ? x.map { row in (0..<3).map { row[($0 + shift) % 3] + 0.1 * Float(gaussian(&random)) } }
                : randomRows(400, 3, &random)
            allX += x
            allY += y
            return ["A:s": x.flatMap { $0 }, "B:s": y.flatMap { $0 }]
        }
        let values: [ActivationSample.Fold: [String: [Float]]] = [.train: fold(related: true),
                                                                   .validation: fold(related: true, shift: 1),
                                                                   .test: fold(related: false)]
        let folder = try InsightStatisticsFixtures.write(
            kind: "pair", sites: [.init(name: "A:s", units: 3, squares: 1), .init(name: "B:s", units: 3, squares: 1)],
            values: values, count: 400, models: [("A", "a"), ("B", "b")], testCase: self)
        let stored = try ActivationStatsFile.read(folder: folder)
        let report = try RepresentationSimilarityCLI.similarityReport(stored)
        // The report's cross-model CKA is the estimator over every fold's rows
        // (the kernel oracle on the concatenated rows).
        let cka = try XCTUnwrap((report["cka"] as? [[String: Any]])?.first { $0["a"] as? String == "A:s" && $0["b"] as? String == "B:s" })
        let oracle = directHSIC(allX, allY) / (directHSIC(allX, allX) * directHSIC(allY, allY)).squareRoot()
        XCTAssertEqual(try XCTUnwrap(cka["cka"] as? Double), oracle, accuracy: 1e-9)
        let matching = try XCTUnwrap((report["matching"] as? [[String: Any]])?.first)
        let matches = try XCTUnwrap(matching["matches"] as? [[String: Any]])
        XCTAssertEqual(matches.count, 3)
        let test = try RepresentationSimilarityCLI.gram(stored, "gram_position", fold: .test)
        let layout = stored.manifest.positionLayout
        let a = try XCTUnwrap(RepresentationSimilarity.columns(of: "A:s", in: layout))
        let b = try XCTUnwrap(RepresentationSimilarity.columns(of: "B:s", in: layout))
        let testR = ChannelCorrelation.matrix(test, a.features, b.features)
        for match in matches {
            let i = try XCTUnwrap(match["a"] as? Int), j = try XCTUnwrap(match["b"] as? Int)
            XCTAssertEqual(i, j, "train pairs channel c with c")
            XCTAssertGreaterThan(try XCTUnwrap(match["train_r"] as? Double), 0.9)
            XCTAssertEqual(try XCTUnwrap(match["test_r"] as? Double), testR[i * 3 + j], accuracy: 1e-12)
            XCTAssertEqual(match["accepted"] as? Bool, false)
        }
    }

    /// Protects: a statistics manifest edited so one fold's Gram block points
    /// at another fold's bytes (the data hash still matches) is refused
    /// before any consumer reads it. Fails if fold blocks could overlap.
    func testAManifestPointingOneFoldAtAnothersBytesIsRefused() throws {
        var random = DCMRandom(seed: 59)
        let fold = ["A:s": randomRows(50, 2, &random).flatMap { $0 }, "B:s": randomRows(50, 2, &random).flatMap { $0 }]
        let folder = try InsightStatisticsFixtures.write(
            kind: "pair", sites: [.init(name: "A:s", units: 2, squares: 1), .init(name: "B:s", units: 2, squares: 1)],
            values: [.train: fold, .validation: fold, .test: fold], count: 50, models: [("A", "a"), ("B", "b")], testCase: self)
        XCTAssertNoThrow(try ActivationStatsFile.read(folder: folder))
        let manifestURL = folder.appendingPathComponent(ActivationStatsFile.manifestName)
        let manifest = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any])
        let blocks = try XCTUnwrap(manifest["blocks"] as? [[String: Any]])
        let trainIndex = try XCTUnwrap(blocks.firstIndex { $0["name"] as? String == "gram_position" && $0["fold"] as? String == "train" })
        let testIndex = try XCTUnwrap(blocks.firstIndex { $0["name"] as? String == "gram_position" && $0["fold"] as? String == "test" })
        let original = try Data(contentsOf: manifestURL)
        func refused(_ edit: (inout [String: Any]) -> Void) throws {
            var edited = manifest
            edit(&edited)
            try JSONSerialization.data(withJSONObject: edited, options: [.sortedKeys]).write(to: manifestURL)
            XCTAssertThrowsError(try ActivationStatsFile.read(folder: folder))
            try original.write(to: manifestURL)
        }
        // One fold's block pointed at another's bytes.
        try refused { edited in
            var copy = blocks
            copy[testIndex]["offset"] = blocks[trainIndex]["offset"]
            edited["blocks"] = copy
        }
        // Two folds' blocks swapped (equal sizes, disjoint, the hash unchanged).
        try refused { edited in
            var copy = blocks
            copy[testIndex]["offset"] = blocks[trainIndex]["offset"]
            copy[trainIndex]["offset"] = blocks[testIndex]["offset"]
            edited["blocks"] = copy
        }
        // A paired site's `site` renamed (its name no longer `role:site`).
        try refused { edited in
            guard var sites = edited["sites"] as? [[String: Any]], let index = sites.firstIndex(where: { $0["name"] as? String == "B:s" })
            else { return }
            sites[index]["site"] = "other"
            edited["sites"] = sites
        }
        // A second model record of role A (another checkpoint's hash).
        try refused { edited in
            guard var models = edited["models"] as? [[String: Any]], var extra = models.first else { return }
            extra["file_sha256"] = "another"
            models.append(extra)
            edited["models"] = models
        }
        // An extra readback check naming no site (it would vanish from the
        // flattened site list and past the end of the per-site pairing).
        try refused { edited in
            guard var agreements = edited["agreements"] as? [[String: Any]], var extra = agreements.last else { return }
            extra["sites"] = [String]()
            agreements.append(extra)
            edited["agreements"] = agreements
        }
        // A site too wide to add up (no trap, a refusal).
        try refused { edited in
            guard var sites = edited["sites"] as? [[String: Any]] else { return }
            sites[0]["units"] = Int.max
            edited["sites"] = sites
        }
        // Two sites' names swapped in a layout (equal widths).
        try refused { edited in
            guard var layout = edited["position_layout"] as? [String: Any],
                  var layoutBlocks = layout["blocks"] as? [[String: Any]] else { return }
            for index in layoutBlocks.indices {
                switch layoutBlocks[index]["name"] as? String {
                case "A:s": layoutBlocks[index]["name"] = "B:s"
                case "B:s": layoutBlocks[index]["name"] = "A:s"
                default: break
                }
            }
            layout["blocks"] = layoutBlocks
            edited["position_layout"] = layout
        }
        XCTAssertNoThrow(try ActivationStatsFile.read(folder: folder))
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
