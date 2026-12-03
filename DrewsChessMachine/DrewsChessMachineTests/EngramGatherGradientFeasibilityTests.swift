import XCTest
import Metal
import MetalPerformanceShadersGraph
@testable import DrewsChessMachine

/// Phase 0 of `documentation/plans-active/ENGRAM_MEMORY_PLAN.md` (finding R1):
/// can MPSGraph train an Engram table at all?
///
/// The Engram branch looks up rows of a large table by Int32 index and trains
/// the table through `graph.gradients`. That only works if MPSGraph
/// differentiates through `gather` from a variable (its gradient is a
/// scatter-add of the incoming gradients into the looked-up rows), in both
/// float32 and bfloat16, and does so deterministically: a GPU scatter-add that
/// accumulates duplicate indices in a run-dependent order would make two
/// identical training steps differ, breaking the project's exact-resume and
/// identical-run checks. Plain MPSGraph here, no DCM graph code, so a failure
/// is about the framework, not the branch builder.
///
/// What each test pins:
/// - the gradient equals the scatter-add reference (computed in float64 on
///   the CPU) for duplicate-heavy indices, in float32 and bfloat16;
/// - running the same step again gives bit-identical gradients in bfloat16
///   at the planned test size (2²⁰ rows × 32, 4,096 positions × 64
///   squares); float32 does not (bug map below);
/// - the cost of one table's gather + gradient + a dense momentum update at
///   that size, printed for the plan's benchmark notes (not asserted: the
///   GPU is shared with live training).
final class EngramGatherGradientFeasibilityTests: XCTestCase {

    private func bf16Rounded(_ value: Float) -> Float {
        ChessNetwork.bFloat16BitsToFloat32(ChessNetwork.float32ToBFloat16Bits(value))
    }

    private func indexData(_ values: [Int32], device: MPSGraphDevice) -> MPSGraphTensorData {
        MPSGraphTensorData(device: device, data: values.withUnsafeBufferPointer { Data(buffer: $0) },
                           shape: [NSNumber(value: values.count)], dataType: .int32)
    }

    private func readFloats(_ data: MPSGraphTensorData, count: Int, dtype: MPSDataType) -> [Float] {
        if dtype == .float32 {
            var values = [Float](repeating: 0, count: count)
            data.mpsndarray().readBytes(&values, strideBytes: nil)
            return values
        }
        var bits = [UInt16](repeating: 0, count: count)
        data.mpsndarray().readBytes(&bits, strideBytes: nil)
        return bits.map { ChessNetwork.bFloat16BitsToFloat32($0) }
    }

    /// Indices shaped like Engram traffic: a few very frequent rows (common
    /// patterns) mixed with a long tail, so duplicates are heavy and
    /// accumulation order matters.
    private func engramLikeIndices(count: Int, rows: Int, seed: UInt64) -> [Int32] {
        var random = DCMRandom(seed: seed)
        let hotRows = (0..<64).map { _ in Int32(Int.random(in: 0..<rows, using: &random)) }
        return (0..<count).map { _ in
            if Int.random(in: 0..<10, using: &random) < 6 {
                return hotRows[Int.random(in: 0..<hotRows.count, using: &random)]
            }
            return Int32(Int.random(in: 0..<rows, using: &random))
        }
    }

    /// One graph: gathered = table[indices]; loss = Σ gathered · noise (in
    /// float32); returns the graph, the table variable, the indices
    /// placeholder and dLoss/dTable.
    private func buildGatherGraph(rows: Int, width: Int, lookups: Int, dtype: MPSDataType,
                                  table: [Float], noise: [Float]) throws
        -> (graph: MPSGraph, table: MPSGraphTensor, indices: MPSGraphTensor, gradient: MPSGraphTensor) {
        let graph = MPSGraph()
        let tableData: Data
        if dtype == .float32 {
            tableData = table.withUnsafeBufferPointer { Data(buffer: $0) }
        } else {
            let bits = table.map { ChessNetwork.float32ToBFloat16Bits($0) }
            tableData = bits.withUnsafeBufferPointer { Data(buffer: $0) }
        }
        let tableVariable = graph.variable(with: tableData, shape: [NSNumber(value: rows), NSNumber(value: width)],
                                           dataType: dtype, name: "table")
        let indices = graph.placeholder(shape: [NSNumber(value: lookups)], dataType: .int32, name: "indices")
        let rowsGathered = graph.gather(withUpdatesTensor: tableVariable, indicesTensor: indices,
                                        axis: 0, batchDimensions: 0, name: "gathered")
        let noiseBits: Data
        if dtype == .float32 {
            noiseBits = noise.withUnsafeBufferPointer { Data(buffer: $0) }
        } else {
            let bits = noise.map { ChessNetwork.float32ToBFloat16Bits($0) }
            noiseBits = bits.withUnsafeBufferPointer { Data(buffer: $0) }
        }
        let noiseTensor = graph.constant(noiseBits, shape: [NSNumber(value: lookups), NSNumber(value: width)], dataType: dtype)
        let product = graph.cast(graph.reshape(graph.multiplication(rowsGathered, noiseTensor, name: nil), shape: [-1], name: nil),
                                 to: .float32, name: nil)
        let loss = graph.reductionSum(with: product, axis: 0, name: "loss")
        let gradient = try XCTUnwrap(graph.gradients(of: loss, with: [tableVariable], name: nil)[tableVariable],
                                     "MPSGraph returned no gradient for a gathered table")
        return (graph, tableVariable, indices, gradient)
    }

    private func gradientMatchesScatterAddReference(dtype: MPSDataType) throws -> Double {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal not available")
        }
        let rows = 1024, width = 8, lookups = 4096
        var random = DCMRandom(seed: 11)
        let table = (0..<(rows * width)).map { _ in bf16Rounded(Float.random(in: -1...1, using: &random)) }
        let noise = (0..<(lookups * width)).map { _ in bf16Rounded(Float.random(in: -1...1, using: &random)) }
        let indices = engramLikeIndices(count: lookups, rows: rows, seed: 12)
        let built = try buildGatherGraph(rows: rows, width: width, lookups: lookups, dtype: dtype, table: table, noise: noise)
        let graphDevice = MPSGraphDevice(mtlDevice: device)
        let results = built.graph.run(with: queue, feeds: [built.indices: indexData(indices, device: graphDevice)],
                                      targetTensors: [built.gradient], targetOperations: nil)
        let gradient = readFloats(try XCTUnwrap(results[built.gradient]), count: rows * width, dtype: dtype)

        var reference = [Double](repeating: 0, count: rows * width)
        for (lookup, row) in indices.enumerated() {
            for column in 0..<width {
                reference[Int(row) * width + column] += Double(noise[lookup * width + column])
            }
        }
        var errorSquared = 0.0, referenceSquared = 0.0
        for index in reference.indices {
            let difference = Double(gradient[index]) - reference[index]
            errorSquared += difference * difference
            referenceSquared += reference[index] * reference[index]
        }
        return (errorSquared / referenceSquared).squareRoot()
    }

    func testFloat32GatherGradientEqualsScatterAddReference() throws {
        let error = try gradientMatchesScatterAddReference(dtype: .float32)
        print("[ENGRAM-FEASIBILITY] fp32 gather gradient relative error vs float64 scatter-add: \(error)")
        XCTAssertLessThan(error, 1e-6)
    }

    /// bfloat16 accumulation of up to ~2,500 duplicate contributions per hot
    /// row loses precision; the bound is what bf16 accumulation can give, and
    /// the printed value tells whether the trainer must accumulate in fp32.
    func testBFloat16GatherGradientEqualsScatterAddReference() throws {
        let error = try gradientMatchesScatterAddReference(dtype: .bFloat16)
        print("[ENGRAM-FEASIBILITY] bf16 gather gradient relative error vs float64 scatter-add: \(error)")
        XCTAssertLessThan(error, 0.05)
    }

    private func repeatedGradientsAreIdentical(dtype: MPSDataType) throws -> (identical: Bool, runs: Int) {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal not available")
        }
        let rows = 1 << 20, width = 32, lookups = 4096 * 64
        var random = DCMRandom(seed: 21)
        let table = (0..<(rows * width)).map { _ in Float.random(in: -0.2...0.2, using: &random) }
        let noise = (0..<(lookups * width)).map { _ in Float.random(in: -1...1, using: &random) }
        let indices = engramLikeIndices(count: lookups, rows: rows, seed: 22)
        let built = try buildGatherGraph(rows: rows, width: width, lookups: lookups, dtype: dtype, table: table, noise: noise)
        let graphDevice = MPSGraphDevice(mtlDevice: device)
        let feeds = [built.indices: indexData(indices, device: graphDevice)]
        var first: [UInt8]? = nil
        let runs = 3
        let byteCount = rows * width * (dtype == .float32 ? 4 : 2)
        for _ in 0..<runs {
            let results = built.graph.run(with: queue, feeds: feeds, targetTensors: [built.gradient], targetOperations: nil)
            var bytes = [UInt8](repeating: 0, count: byteCount)
            try XCTUnwrap(results[built.gradient]).mpsndarray().readBytes(&bytes, strideBytes: nil)
            if let first {
                if first != bytes { return (false, runs) }
            } else {
                first = bytes
            }
        }
        return (true, runs)
    }

    /// Bug map, measured 2026-12-03 (macOS 27.2, Apple M5 Max): the float32
    /// gather gradient differs between identical runs (19 of 19 repeats
    /// differed at this size), consistent with an atomic scatter-add whose
    /// accumulation order varies. bfloat16 was identical in all 20 runs.
    /// Engram tables are bf16 by owner decision E5; an fp32-stored table
    /// makes training steps non-repeatable. This asserts the measured
    /// behaviour: when it fails, MPSGraph changed, so re-measure and update
    /// the plan's finding R1.
    func testFloat32GatherGradientIsNotRepeatableAtTestSize() throws {
        let result = try repeatedGradientsAreIdentical(dtype: .float32)
        print("[ENGRAM-FEASIBILITY] fp32 gradient identical across \(result.runs) runs (2^20 x 32, 262144 lookups): \(result.identical)")
        XCTAssertFalse(result.identical)
    }

    func testBFloat16GatherGradientIsBitForBitRepeatableAtTestSize() throws {
        let result = try repeatedGradientsAreIdentical(dtype: .bFloat16)
        print("[ENGRAM-FEASIBILITY] bf16 gradient identical across \(result.runs) runs (2^20 x 32, 262144 lookups): \(result.identical)")
        XCTAssertTrue(result.identical)
    }

    /// One table at the planned test size: bf16 working table gathered for a
    /// 4,096-position batch, gradient, then the dense fp32 master update the
    /// trainer would do (v = μv + g; w -= lr·v; working = bf16(w)). Prints the
    /// median wall time of 10 runs after 2 warm-ups. Not asserted.
    func testOneTableTrainingStepCostAtTestSize() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal not available")
        }
        let rows = 1 << 20, width = 32, lookups = 4096 * 64
        var random = DCMRandom(seed: 31)
        let master = (0..<(rows * width)).map { _ in Float.random(in: -0.2...0.2, using: &random) }
        let noise = (0..<(lookups * width)).map { _ in Float.random(in: -1...1, using: &random) }
        let indices = engramLikeIndices(count: lookups, rows: rows, seed: 32)

        let graph = MPSGraph()
        let shape: [NSNumber] = [NSNumber(value: rows), NSNumber(value: width)]
        let masterVariable = graph.variable(with: master.withUnsafeBufferPointer { Data(buffer: $0) }, shape: shape,
                                            dataType: .float32, name: "master")
        let velocity = graph.variable(with: Data(count: rows * width * 4), shape: shape, dataType: .float32, name: "velocity")
        let working = graph.cast(masterVariable, to: .bFloat16, name: "working")
        let indexPlaceholder = graph.placeholder(shape: [NSNumber(value: lookups)], dataType: .int32, name: "indices")
        let gathered = graph.gather(withUpdatesTensor: working, indicesTensor: indexPlaceholder, axis: 0, batchDimensions: 0, name: nil)
        let noiseBits = noise.map { ChessNetwork.float32ToBFloat16Bits($0) }
        let noiseTensor = graph.constant(noiseBits.withUnsafeBufferPointer { Data(buffer: $0) },
                                         shape: [NSNumber(value: lookups), NSNumber(value: width)], dataType: .bFloat16)
        let product = graph.cast(graph.reshape(graph.multiplication(gathered, noiseTensor, name: nil), shape: [-1], name: nil),
                                 to: .float32, name: nil)
        let loss = graph.reductionSum(with: product, axis: 0, name: nil)
        let gradient = try XCTUnwrap(graph.gradients(of: loss, with: [working], name: nil)[working])
        let gradient32 = graph.cast(gradient, to: .float32, name: nil)
        let newVelocity = graph.addition(graph.multiplication(velocity, graph.constant(0.9, dataType: .float32), name: nil),
                                         gradient32, name: nil)
        let newMaster = graph.subtraction(masterVariable,
                                          graph.multiplication(newVelocity, graph.constant(0.005, dataType: .float32), name: nil),
                                          name: nil)
        let assignVelocity = graph.assign(velocity, tensor: newVelocity, name: nil)
        let assignMaster = graph.assign(masterVariable, tensor: newMaster, name: nil)

        let feeds = [indexPlaceholder: indexData(indices, device: MPSGraphDevice(mtlDevice: device))]
        var times: [Double] = []
        for iteration in 0..<12 {
            let start = CFAbsoluteTimeGetCurrent()
            _ = graph.run(with: queue, feeds: feeds, targetTensors: [], targetOperations: [assignVelocity, assignMaster])
            let elapsed = (CFAbsoluteTimeGetCurrent() - start) * 1000
            if iteration >= 2 { times.append(elapsed) }
        }
        times.sort()
        let median = times[times.count / 2]
        print("[ENGRAM-FEASIBILITY] one table 2^20 x 32 bf16, 262144 lookups: gather+grad+dense fp32 momentum update median \(String(format: "%.1f", median)) ms (min \(String(format: "%.1f", times.first ?? 0)), max \(String(format: "%.1f", times.last ?? 0)); GPU shared with live training)")
    }
}
