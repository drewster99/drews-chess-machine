import XCTest
import Metal
import MetalPerformanceShadersGraph
@testable import DrewsChessMachine

/// Phase 0 of `documentation/plans-active/ENGRAM_SPARSE_TABLE_UPDATE_PLAN.md`:
/// can MPSGraph update only the Engram table rows a batch looks up?
///
/// The `touched_rows` table update (plan S2–S6) rests on three framework
/// mechanics, checked here on plain MPSGraph (no DCM graph code, so a failure
/// is about the framework, not the trainer):
///
/// 1. `graph.gradients(of:with:)` with respect to an intermediate tensor (the
///    gathered rows) returns the per-lookup gradient `dRows`, exactly.
/// 2. The per-unique-row gradient `dU`, formed by differentiating a compact
///    proxy (`proxy = gather(table, U)`, `L′ = Σ gather(proxy, slots) ⊙ dRows`),
///    equals the looked-up rows of the dense table gradient bit for bit — so a
///    `touched_rows` step at μ = 0 can equal the dense update bit for bit.
///    A direct `scatter(.add)` of `dRows` by slot is measured beside it.
/// 3. A scatter `.set` of P rows into a variable, assigned inside one run,
///    writes exactly those rows and leaves every other row bit-unchanged;
///    padded duplicate slots (each repeating the last real row's values)
///    write identical bits.
///
/// Plus: a variable read inside an MPSGraph `if` region after a scatter
/// assign holds the assigned values (the `[DYNAMICS]` region's contract), and
/// (gated, sized like the experiment) repeatability and cost.
final class EngramSparseUpdateFeasibilityTests: XCTestCase {

    // MARK: - Helpers

    private struct Setup {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let graphDevice: MPSGraphDevice
    }

    private func metal() throws -> Setup {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal not available")
        }
        return Setup(device: device, queue: queue, graphDevice: MPSGraphDevice(mtlDevice: device))
    }

    private func bf16Rounded(_ value: Float) -> Float {
        ChessNetwork.bFloat16BitsToFloat32(ChessNetwork.float32ToBFloat16Bits(value))
    }

    private func bytes(_ values: [Float], dtype: MPSDataType) -> Data {
        if dtype == .float32 {
            return values.withUnsafeBufferPointer { Data(buffer: $0) }
        }
        let bits = values.map { ChessNetwork.float32ToBFloat16Bits($0) }
        return bits.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    private func intData(_ values: [Int32], shape: [Int], device: MPSGraphDevice) -> MPSGraphTensorData {
        MPSGraphTensorData(device: device, data: values.withUnsafeBufferPointer { Data(buffer: $0) },
                           shape: shape.map { NSNumber(value: $0) }, dataType: .int32)
    }

    private func floatData(_ values: [Float], shape: [Int], dtype: MPSDataType, device: MPSGraphDevice) -> MPSGraphTensorData {
        MPSGraphTensorData(device: device, data: bytes(values, dtype: dtype),
                           shape: shape.map { NSNumber(value: $0) }, dataType: dtype)
    }

    /// Raw element bytes of a result, for bit-for-bit comparison.
    private func rawBytes(_ data: MPSGraphTensorData?, count: Int, dtype: MPSDataType) throws -> [UInt8] {
        let tensorData = try XCTUnwrap(data, "graph.run returned no value")
        var out = [UInt8](repeating: 0, count: count * (dtype == .float32 ? 4 : 2))
        tensorData.mpsndarray().readBytes(&out, strideBytes: nil)
        return out
    }

    private func floats(_ data: MPSGraphTensorData?, count: Int, dtype: MPSDataType) throws -> [Float] {
        let tensorData = try XCTUnwrap(data, "graph.run returned no value")
        if dtype == .float32 {
            var values = [Float](repeating: 0, count: count)
            tensorData.mpsndarray().readBytes(&values, strideBytes: nil)
            return values
        }
        var bits = [UInt16](repeating: 0, count: count)
        tensorData.mpsndarray().readBytes(&bits, strideBytes: nil)
        return bits.map { ChessNetwork.bFloat16BitsToFloat32($0) }
    }

    /// The CPU form of the plan's S4 compaction: ascending distinct rows,
    /// each lookup's slot in them, padded to `slotCount` with the last real
    /// row.
    private func compact(_ indices: [Int32], slotCount: Int) -> (rows: [Int32], slots: [Int32], count: Int) {
        let unique = Array(Set(indices)).sorted()
        var slotOf: [Int32: Int32] = [:]
        for (slot, row) in unique.enumerated() { slotOf[row] = Int32(slot) }
        let slots = indices.map { slotOf[$0] ?? -1 }
        precondition(unique.count <= slotCount)
        let padded = unique + [Int32](repeating: unique[unique.count - 1], count: slotCount - unique.count)
        return (padded, slots, unique.count)
    }

    private enum IndexPattern { case allOneRow, allDistinct, engramLike }

    private func indices(_ pattern: IndexPattern, count: Int, rows: Int, seed: UInt64) -> [Int32] {
        var random = DCMRandom(seed: seed)
        switch pattern {
        case .allOneRow:
            return [Int32](repeating: Int32(rows / 3), count: count)
        case .allDistinct:
            precondition(count <= rows)
            return Array((0..<Int32(rows)).shuffled(using: &random).prefix(count))
        case .engramLike:
            let hot = (0..<64).map { _ in Int32(Int.random(in: 0..<rows, using: &random)) }
            return (0..<count).map { _ in
                Int.random(in: 0..<10, using: &random) < 6
                    ? hot[Int.random(in: 0..<hot.count, using: &random)]
                    : Int32(Int.random(in: 0..<rows, using: &random))
            }
        }
    }

    /// One graph holding both gradient routes over a gathered table:
    /// `loss = Σ cast32(rows² ⊙ noise)`, the dense table gradient, `dRows`
    /// (gradient with respect to the gathered rows), `dU` through the compact
    /// proxy, `dU` by a direct scatter-add, and `gather(dense, U)`.
    private struct GradientGraph {
        let graph: MPSGraph
        let indices, uniqueRows, slots: MPSGraphTensor
        let dense, dRows, proxyGradient, scatterGradient, denseAtUnique: MPSGraphTensor
    }

    private func buildGradientGraph(rows: Int, width: Int, lookups: Int, slotCount: Int, dtype: MPSDataType,
                                    table: [Float], noise: [Float]) throws -> GradientGraph {
        let graph = MPSGraph()
        let tableVariable = graph.variable(with: bytes(table, dtype: dtype), shape: [NSNumber(value: rows), NSNumber(value: width)],
                                           dataType: dtype, name: "table")
        let indexPlaceholder = graph.placeholder(shape: [NSNumber(value: lookups)], dataType: .int32, name: "indices")
        let uniquePlaceholder = graph.placeholder(shape: [NSNumber(value: slotCount)], dataType: .int32, name: "unique")
        let slotPlaceholder = graph.placeholder(shape: [NSNumber(value: lookups)], dataType: .int32, name: "slots")
        let gathered = graph.gather(withUpdatesTensor: tableVariable, indicesTensor: indexPlaceholder,
                                    axis: 0, batchDimensions: 0, name: "gathered")
        let noiseTensor = graph.constant(bytes(noise, dtype: dtype), shape: [NSNumber(value: lookups), NSNumber(value: width)], dataType: dtype)
        let product = graph.multiplication(graph.square(with: gathered, name: nil), noiseTensor, name: nil)
        let loss = graph.reductionSum(with: graph.cast(graph.reshape(product, shape: [-1], name: nil), to: .float32, name: nil),
                                      axis: 0, name: "loss")
        let dense = try XCTUnwrap(graph.gradients(of: loss, with: [tableVariable], name: "dense")[tableVariable])
        let dRows = try XCTUnwrap(graph.gradients(of: loss, with: [gathered], name: "d_rows")[gathered],
                                  "MPSGraph returned no gradient with respect to an intermediate tensor")
        let proxy = graph.gather(withUpdatesTensor: tableVariable, indicesTensor: uniquePlaceholder,
                                 axis: 0, batchDimensions: 0, name: "proxy")
        let regathered = graph.gather(withUpdatesTensor: proxy, indicesTensor: slotPlaceholder, axis: 0, batchDimensions: 0, name: nil)
        let proxyLoss = graph.reductionSum(
            with: graph.reshape(graph.multiplication(regathered, dRows, name: nil), shape: [-1], name: nil), axis: 0, name: nil)
        let proxyGradient = try XCTUnwrap(graph.gradients(of: proxyLoss, with: [proxy], name: "d_unique")[proxy])
        let scatterGradient = graph.scatter(dRows, indices: slotPlaceholder,
                                            shape: [NSNumber(value: slotCount), NSNumber(value: width)],
                                            axis: 0, mode: .add, name: "d_unique_scatter")
        let denseAtUnique = graph.gather(withUpdatesTensor: dense, indicesTensor: uniquePlaceholder, axis: 0, batchDimensions: 0, name: nil)
        return GradientGraph(graph: graph, indices: indexPlaceholder, uniqueRows: uniquePlaceholder, slots: slotPlaceholder,
                             dense: dense, dRows: dRows, proxyGradient: proxyGradient, scatterGradient: scatterGradient,
                             denseAtUnique: denseAtUnique)
    }

    private struct GradientComparison {
        let realRows: Int
        let proxyEqualsDense: Bool
        let scatterEqualsDense: Bool
        let proxyPaddingZero: Bool
        let dRowsEqualsCPU: Bool?
    }

    private func compareGradients(pattern: IndexPattern, dtype: MPSDataType, rows: Int = 512, width: Int = 6,
                                  lookups: Int = 256) throws -> GradientComparison {
        let metal = try metal()
        var random = DCMRandom(seed: 41)
        let table = (0..<(rows * width)).map { _ in bf16Rounded(Float.random(in: -1...1, using: &random)) }
        let noise = (0..<(lookups * width)).map { _ in bf16Rounded(Float.random(in: -1...1, using: &random)) }
        let lookupRows = indices(pattern, count: lookups, rows: rows, seed: 42)
        let slotCount = min(rows, lookups)
        let compacted = compact(lookupRows, slotCount: slotCount)
        let built = try buildGradientGraph(rows: rows, width: width, lookups: lookups, slotCount: slotCount,
                                           dtype: dtype, table: table, noise: noise)
        let results = built.graph.run(
            with: metal.queue,
            feeds: [built.indices: intData(lookupRows, shape: [lookups], device: metal.graphDevice),
                    built.uniqueRows: intData(compacted.rows, shape: [slotCount], device: metal.graphDevice),
                    built.slots: intData(compacted.slots, shape: [lookups], device: metal.graphDevice)],
            targetTensors: [built.dRows, built.proxyGradient, built.scatterGradient, built.denseAtUnique],
            targetOperations: nil)
        let rowBytes = width * (dtype == .float32 ? 4 : 2)
        let realBytes = compacted.count * rowBytes
        let proxy = try rawBytes(results[built.proxyGradient], count: slotCount * width, dtype: dtype)
        let scatter = try rawBytes(results[built.scatterGradient], count: slotCount * width, dtype: dtype)
        let reference = try rawBytes(results[built.denseAtUnique], count: slotCount * width, dtype: dtype)
        let proxyPadding = try floats(results[built.proxyGradient], count: slotCount * width, dtype: dtype)
            .dropFirst(compacted.count * width)
        var dRowsEqualsCPU: Bool? = nil
        if dtype == .float32 {
            // d/drows Σ rows²·noise = 2·rows·noise; scaling by 2 is exact, so
            // every association of the product gives the same fp32 bits.
            let dRows = try floats(results[built.dRows], count: lookups * width, dtype: .float32)
            var equal = true
            for lookup in 0..<lookups {
                for column in 0..<width {
                    let r = table[Int(lookupRows[lookup]) * width + column]
                    let expected = 2 * r * noise[lookup * width + column]
                    if dRows[lookup * width + column].bitPattern != expected.bitPattern { equal = false }
                }
            }
            dRowsEqualsCPU = equal
        }
        return GradientComparison(
            realRows: compacted.count,
            proxyEqualsDense: proxy[0..<realBytes] == reference[0..<realBytes],
            scatterEqualsDense: scatter[0..<realBytes] == reference[0..<realBytes],
            proxyPaddingZero: proxyPadding.allSatisfy { $0 == 0 },
            dRowsEqualsCPU: dRowsEqualsCPU)
    }

    // MARK: - 1, 2: gradients

    func testGradientWithRespectToGatheredRowsIsExact() throws {
        let result = try compareGradients(pattern: .engramLike, dtype: .float32)
        XCTAssertEqual(result.dRowsEqualsCPU, true, "dRows differs from 2·rows·noise computed on the CPU")
    }

    func testCompactProxyGradientEqualsDenseGradientRows() throws {
        for dtype in [MPSDataType.bFloat16, .float32] {
            for pattern in [IndexPattern.allOneRow, .allDistinct, .engramLike] {
                let result = try compareGradients(pattern: pattern, dtype: dtype)
                print("[SPARSE-FEASIBILITY] dtype=\(dtype == .float32 ? "fp32" : "bf16") pattern=\(pattern) n=\(result.realRows) "
                      + "proxy==dense:\(result.proxyEqualsDense) scatterAdd==dense:\(result.scatterEqualsDense) "
                      + "proxyPaddingZero:\(result.proxyPaddingZero)")
                XCTAssertTrue(result.proxyPaddingZero, "\(pattern): proxy gradient rows past n are not zero")
                if dtype == .bFloat16 || pattern == .allDistinct {
                    // fp32 duplicate accumulation adds in no fixed order (plan
                    // R1; measured 2026-12-04: the all-one-row fp32 case
                    // differs, the Engram-like one happened to match), so only
                    // the duplicate-free fp32 case can be pinned; bf16 is
                    // pinned in every case.
                    XCTAssertTrue(result.proxyEqualsDense, "\(pattern) \(dtype): proxy gradient differs from the dense gradient's rows")
                }
            }
        }
    }

    // MARK: - 3: scatter .set

    private enum ScatterOp: CaseIterable { case scatterAxis0, scatterND }

    /// One run: `V ← scatterSet(V, U, gather(V, U) − 0.25·gather(G, src))`,
    /// `src = min(iota, n − 1)`, with G zero past n. Returns V before, V after
    /// and the inputs.
    private func scatterSetRun(op: ScatterOp, dtype: MPSDataType, n uniqueCount: Int, slotCount: Int,
                               rows: Int = 300, width: Int = 5) throws
        -> (before: [Float], after: [Float], afterBytes: [UInt8], unique: [Int32], gradient: [Float]) {
        let metal = try metal()
        var random = DCMRandom(seed: 51)
        let initial = (0..<(rows * width)).map { _ in bf16Rounded(Float.random(in: -1...1, using: &random)) }
        let realRows = Array((0..<Int32(rows)).shuffled(using: &random).prefix(uniqueCount)).sorted()
        let unique = realRows + [Int32](repeating: realRows[uniqueCount - 1], count: slotCount - uniqueCount)
        var gradient = (0..<(slotCount * width)).map { _ in bf16Rounded(Float.random(in: -1...1, using: &random)) }
        for index in (uniqueCount * width)..<gradient.count { gradient[index] = 0 }

        let graph = MPSGraph()
        let variable = graph.variable(with: bytes(initial, dtype: dtype), shape: [NSNumber(value: rows), NSNumber(value: width)],
                                      dataType: dtype, name: "v")
        let uniquePh = graph.placeholder(shape: [NSNumber(value: slotCount)], dataType: .int32, name: "u")
        let countPh = graph.placeholder(shape: [1], dataType: .int32, name: "n")
        let gradientPh = graph.placeholder(shape: [NSNumber(value: slotCount), NSNumber(value: width)], dataType: dtype, name: "g")
        let iota = graph.coordinate(alongAxis: 0, withShape: [NSNumber(value: slotCount)], name: nil)
        let last = graph.subtraction(countPh, graph.constant(1, dataType: .int32), name: nil)
        let source = graph.minimum(iota, last, name: "src")
        let gathered = graph.gather(withUpdatesTensor: graphReadable(graph, variable), indicesTensor: uniquePh, axis: 0, batchDimensions: 0, name: nil)
        let gradientAtSlot = graph.gather(withUpdatesTensor: gradientPh, indicesTensor: source, axis: 0, batchDimensions: 0, name: nil)
        let quarter = graph.constant(0.25, dataType: dtype)
        let updates = graph.subtraction(gathered, graph.multiplication(gradientAtSlot, quarter, name: nil), name: nil)
        let scattered: MPSGraphTensor
        switch op {
        case .scatterAxis0:
            scattered = graph.scatterWithData(variable, updates: updates, indices: uniquePh,
                                      axis: 0, mode: .set, name: nil)
        case .scatterND:
            scattered = graph.scatterNDWithData(variable, updates: updates,
                                        indices: graph.reshape(uniquePh, shape: [NSNumber(value: slotCount), 1], name: nil),
                                        batchDimensions: 0, mode: .set, name: nil)
        }
        let assign = graph.assign(variable, tensor: scattered, name: nil)
        let feeds: [MPSGraphTensor: MPSGraphTensorData] = [
            uniquePh: intData(unique, shape: [slotCount], device: metal.graphDevice),
            countPh: intData([Int32(uniqueCount)], shape: [1], device: metal.graphDevice),
            gradientPh: floatData(gradient, shape: [slotCount, width], dtype: dtype, device: metal.graphDevice),
        ]
        _ = graph.run(with: metal.queue, feeds: feeds, targetTensors: [], targetOperations: [assign])
        let read = graph.run(with: metal.queue, feeds: feeds, targetTensors: [variable], targetOperations: nil)
        return (initial,
                try floats(read[variable], count: rows * width, dtype: dtype),
                try rawBytes(read[variable], count: rows * width, dtype: dtype),
                unique, gradient)
    }

    private func graphReadable(_ graph: MPSGraph, _ variable: MPSGraphTensor) -> MPSGraphTensor {
        graph.read(variable, name: nil)
    }

    func testScatterSetWritesOnlyUniqueRowsWithIdenticalPadding() throws {
        let rows = 300, width = 5, slotCount = 64
        for op in ScatterOp.allCases {
            for dtype in [MPSDataType.float32, .bFloat16] {
                for uniqueCount in [1, 17, slotCount] {
                    let run = try scatterSetRun(op: op, dtype: dtype, n: uniqueCount, slotCount: slotCount, rows: rows, width: width)
                    var expected = run.before
                    for slot in 0..<uniqueCount {
                        let row = Int(run.unique[slot])
                        for column in 0..<width {
                            let old = run.before[row * width + column]
                            let step = run.gradient[slot * width + column] * 0.25
                            expected[row * width + column] = dtype == .float32
                                ? old - step : bf16Rounded(old - bf16Rounded(step))
                        }
                    }
                    var mismatches = 0
                    for index in 0..<(rows * width) where expected[index].bitPattern != run.after[index].bitPattern {
                        mismatches += 1
                    }
                    XCTAssertEqual(mismatches, 0, "\(op) \(dtype) n=\(uniqueCount): \(mismatches) elements differ from the CPU reference")
                    let again = try scatterSetRun(op: op, dtype: dtype, n: uniqueCount, slotCount: slotCount, rows: rows, width: width)
                    XCTAssertEqual(again.afterBytes, run.afterBytes, "\(op) \(dtype) n=\(uniqueCount): not repeatable")
                }
            }
        }
    }

    // MARK: - 4: if-region read after a scatter assign

    func testIfRegionReadsScatterAssignedValues() throws {
        let metal = try metal()
        let rows = 200, width = 4, slotCount = 8
        let graph = MPSGraph()
        let variable = graph.variable(with: bytes([Float](repeating: 0, count: rows * width), dtype: .float32),
                                      shape: [NSNumber(value: rows), NSNumber(value: width)], dataType: .float32, name: "v")
        let uniquePh = graph.placeholder(shape: [NSNumber(value: slotCount)], dataType: .int32, name: "u")
        let updates = graph.constant(1000, shape: [NSNumber(value: slotCount), NSNumber(value: width)], dataType: .float32)
        let scattered = graph.scatterWithData(variable, updates: updates, indices: uniquePh, axis: 0, mode: .set, name: nil)
        let assign = graph.assign(variable, tensor: scattered, name: nil)
        let flag = graph.placeholder(shape: [1], dataType: .float32, name: "flag")
        let predicate = graph.greaterThan(flag, graph.constant(0.5, dataType: .float32), name: nil)
        let region = graph.if(predicate, then: {
            [graph.reductionSum(with: graph.reshape(variable, shape: [-1], name: nil), axis: 0, name: nil)]
        }, else: {
            [graph.constant(-1, shape: [1], dataType: .float32)]
        }, name: nil)
        let unique: [Int32] = [3, 9, 27, 81, 100, 150, 151, 199]
        let results = graph.run(
            with: metal.queue,
            feeds: [uniquePh: intData(unique, shape: [slotCount], device: metal.graphDevice),
                    flag: floatData([1], shape: [1], dtype: .float32, device: metal.graphDevice)],
            targetTensors: [region[0]], targetOperations: [assign])
        let sum = try floats(results[region[0]], count: 1, dtype: .float32)[0]
        print("[SPARSE-FEASIBILITY] if-region sum after scatter assign: \(sum) (assigned 32000, before 0)")
        XCTAssertEqual(sum, Float(slotCount * width) * 1000)
    }
}

/// The experiment-sized checks: repeatability (plan R1's 20-run protocol) and
/// the cost of a touched update against the dense one. Gated: they allocate
/// hundreds of MiB and print timings that mean something only on a quiet GPU.
final class EngramSparseUpdateFeasibilityAtScaleTests: XCTestCase {

    override func setUpWithError() throws {
        try SlowTestGate.requireEnabled("EngramSparseUpdateFeasibilityAtScaleTests")
    }

    private func bytes(_ values: [Float], dtype: MPSDataType) -> Data {
        if dtype == .float32 { return values.withUnsafeBufferPointer { Data(buffer: $0) } }
        let bits = values.map { ChessNetwork.float32ToBFloat16Bits($0) }
        return bits.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    private func intData(_ values: [Int32], device: MPSGraphDevice) -> MPSGraphTensorData {
        MPSGraphTensorData(device: device, data: values.withUnsafeBufferPointer { Data(buffer: $0) },
                           shape: [NSNumber(value: values.count)], dataType: .int32)
    }

    private func engramLike(count: Int, rows: Int, seed: UInt64) -> [Int32] {
        var random = DCMRandom(seed: seed)
        // Roughly the measured density: ~30% of lookups distinct.
        let hot = (0..<20_000).map { _ in Int32(Int.random(in: 0..<rows, using: &random)) }
        return (0..<count).map { _ in
            Int.random(in: 0..<10, using: &random) < 7
                ? hot[Int.random(in: 0..<hot.count, using: &random)]
                : Int32(Int.random(in: 0..<rows, using: &random))
        }
    }

    private struct Built {
        let graph: MPSGraph
        let feeds: [MPSGraphTensor: MPSGraphTensorData]
        let operations: [MPSGraphOperation]
        let checkTensors: [MPSGraphTensor]
        let uniqueCount: Int
    }

    /// One table step at experiment size. `touched`: dRows → proxy dU →
    /// per-slot update of the fp32 master, scattered into master and the
    /// working copy. Dense: today's dense momentum update and full working
    /// cast.
    private func build(touched: Bool, width: Int, dtype: MPSDataType, device: MTLDevice) throws -> Built {
        let rows = 1 << 20, lookups = 4096 * 64, slotCount = lookups
        var random = DCMRandom(seed: 61)
        let master = (0..<(rows * width)).map { _ in Float.random(in: -0.2...0.2, using: &random) }
        let noise = (0..<(lookups * width)).map { _ in Float.random(in: -1...1, using: &random) }
        let lookupRows = engramLike(count: lookups, rows: rows, seed: 62)
        let unique = Array(Set(lookupRows)).sorted()
        var slotOf = [Int32](repeating: -1, count: rows)
        for (slot, row) in unique.enumerated() { slotOf[Int(row)] = Int32(slot) }
        let slots = lookupRows.map { slotOf[Int($0)] }
        let padded = unique + [Int32](repeating: unique[unique.count - 1], count: slotCount - unique.count)

        let graph = MPSGraph()
        let shape: [NSNumber] = [NSNumber(value: rows), NSNumber(value: width)]
        let masterVariable = graph.variable(with: bytes(master, dtype: .float32), shape: shape, dataType: .float32, name: "master")
        let working = graph.variable(with: bytes(master, dtype: dtype), shape: shape, dataType: dtype, name: "working")
        let indexPh = graph.placeholder(shape: [NSNumber(value: lookups)], dataType: .int32, name: "indices")
        let gathered = graph.gather(withUpdatesTensor: working, indicesTensor: indexPh, axis: 0, batchDimensions: 0, name: nil)
        let noiseTensor = graph.constant(bytes(noise, dtype: dtype), shape: [NSNumber(value: lookups), NSNumber(value: width)], dataType: dtype)
        let loss = graph.reductionSum(
            with: graph.cast(graph.reshape(graph.multiplication(gathered, noiseTensor, name: nil), shape: [-1], name: nil), to: .float32, name: nil),
            axis: 0, name: nil)
        let lr = graph.constant(0.005, dataType: .float32)
        let graphDevice = MPSGraphDevice(mtlDevice: device)
        var feeds: [MPSGraphTensor: MPSGraphTensorData] = [indexPh: intData(lookupRows, device: graphDevice)]
        if !touched {
            let velocity = graph.variable(with: Data(count: rows * width * 4), shape: shape, dataType: .float32, name: "velocity")
            let gradient = try XCTUnwrap(graph.gradients(of: loss, with: [working], name: nil)[working])
            let g32 = gradient.dataType == .float32 ? gradient : graph.cast(gradient, to: .float32, name: nil)
            let newVelocity = graph.addition(graph.multiplication(velocity, graph.constant(0.9, dataType: .float32), name: nil), g32, name: nil)
            let newMaster = graph.subtraction(masterVariable, graph.multiplication(lr, newVelocity, name: nil), name: nil)
            var operations = [graph.assign(velocity, tensor: newVelocity, name: nil), graph.assign(masterVariable, tensor: newMaster, name: nil)]
            if dtype != .float32 {
                operations.append(graph.assign(working, tensor: graph.cast(newMaster, to: dtype, name: nil), name: nil))
            }
            return Built(graph: graph, feeds: feeds, operations: operations, checkTensors: [gradient, newMaster], uniqueCount: unique.count)
        }
        let uniquePh = graph.placeholder(shape: [NSNumber(value: slotCount)], dataType: .int32, name: "unique")
        let slotPh = graph.placeholder(shape: [NSNumber(value: lookups)], dataType: .int32, name: "slots")
        let countPh = graph.placeholder(shape: [1], dataType: .int32, name: "n")
        feeds[uniquePh] = intData(padded, device: graphDevice)
        feeds[slotPh] = intData(slots, device: graphDevice)
        feeds[countPh] = intData([Int32(unique.count)], device: graphDevice)
        let dRows = try XCTUnwrap(graph.gradients(of: loss, with: [gathered], name: nil)[gathered])
        let proxy = graph.gather(withUpdatesTensor: working, indicesTensor: uniquePh, axis: 0, batchDimensions: 0, name: nil)
        let regathered = graph.gather(withUpdatesTensor: proxy, indicesTensor: slotPh, axis: 0, batchDimensions: 0, name: nil)
        let proxyLoss = graph.reductionSum(with: graph.reshape(graph.multiplication(regathered, dRows, name: nil), shape: [-1], name: nil),
                                           axis: 0, name: nil)
        let dU = try XCTUnwrap(graph.gradients(of: proxyLoss, with: [proxy], name: nil)[proxy])
        let iota = graph.coordinate(alongAxis: 0, withShape: [NSNumber(value: slotCount)], name: nil)
        let source = graph.minimum(iota, graph.subtraction(countPh, graph.constant(1, dataType: .int32), name: nil), name: nil)
        let gAtSlot = graph.gather(withUpdatesTensor: dU, indicesTensor: source, axis: 0, batchDimensions: 0, name: nil)
        let g32 = gAtSlot.dataType == .float32 ? gAtSlot : graph.cast(gAtSlot, to: .float32, name: nil)
        let oldMaster = graph.gather(withUpdatesTensor: masterVariable, indicesTensor: uniquePh, axis: 0, batchDimensions: 0, name: nil)
        let newRows = graph.subtraction(oldMaster, graph.multiplication(lr, g32, name: nil), name: nil)
        var operations = [graph.assign(masterVariable, tensor: graph.scatterWithData(
            masterVariable, updates: newRows, indices: uniquePh, axis: 0, mode: .set, name: nil), name: nil)]
        if dtype != .float32 {
            operations.append(graph.assign(working, tensor: graph.scatterWithData(
                working, updates: graph.cast(newRows, to: dtype, name: nil), indices: uniquePh,
                axis: 0, mode: .set, name: nil), name: nil))
        }
        return Built(graph: graph, feeds: feeds, operations: operations, checkTensors: [dU, newRows], uniqueCount: unique.count)
    }

    /// R1's protocol for the touched step: 20 runs of the same step's
    /// gradient and new rows (nothing assigned, so every run sees the same
    /// state), compared byte for byte.
    func testTouchedStepRepeatability() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { throw XCTSkip("Metal") }
        for dtype in [MPSDataType.bFloat16, .float32] {
            let built = try build(touched: true, width: 32, dtype: dtype, device: device)
            var first: [[UInt8]]? = nil
            var identical = 0
            let runs = 20
            for _ in 0..<runs {
                let results = built.graph.run(with: queue, feeds: built.feeds, targetTensors: built.checkTensors, targetOperations: nil)
                var current: [[UInt8]] = []
                for tensor in built.checkTensors {
                    let data = try XCTUnwrap(results[tensor])
                    let count = (tensor.shape ?? []).reduce(1) { $0 * $1.intValue }
                    var out = [UInt8](repeating: 0, count: count * (tensor.dataType == .float32 ? 4 : 2))
                    data.mpsndarray().readBytes(&out, strideBytes: nil)
                    current.append(out)
                }
                if let first {
                    if first == current { identical += 1 }
                } else {
                    first = current
                }
            }
            print("[SPARSE-FEASIBILITY] touched step 2^20 x 32 \(dtype == .float32 ? "fp32" : "bf16") table: "
                  + "\(identical)/\(runs - 1) repeats identical to the first (n=\(built.uniqueCount))")
            if dtype == .bFloat16 { XCTAssertEqual(identical, runs - 1) }
        }
    }

    /// Wall time of one table's step, touched vs dense, W = 4 and 32, and
    /// the allocation the first run adds (in place or a copy). Printed, not
    /// asserted (shared GPU).
    func testTouchedVersusDenseCost() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { throw XCTSkip("Metal") }
        for width in [4, 32] {
            for touched in [false, true, false] {
                let built = try build(touched: touched, width: width, dtype: .bFloat16, device: device)
                let before = device.currentAllocatedSize
                _ = built.graph.run(with: queue, feeds: built.feeds, targetTensors: [], targetOperations: built.operations)
                let firstRun = device.currentAllocatedSize - before
                var times: [Double] = []
                for iteration in 0..<12 {
                    let start = CFAbsoluteTimeGetCurrent()
                    _ = built.graph.run(with: queue, feeds: built.feeds, targetTensors: [], targetOperations: built.operations)
                    if iteration >= 2 { times.append((CFAbsoluteTimeGetCurrent() - start) * 1000) }
                }
                times.sort()
                print("[SPARSE-FEASIBILITY] one table 2^20 x \(width) bf16 \(touched ? "touched" : "dense  ") "
                      + "median \(String(format: "%.1f", times[times.count / 2])) ms min \(String(format: "%.1f", times[0])) "
                      + "firstRunAlloc=\(firstRun / 1_048_576) MiB n=\(built.uniqueCount)")
            }
        }
    }
}
