//
//  GPUSubmissionFeedCheckTests.swift
//  DrewsChessMachineTests
//
//  Every checked submission refuses, with a thrown error, inputs MPSGraph
//  would otherwise abort on (an unfed placeholder its targets need, or
//  executable inputs that don't match what it was compiled for). Without the
//  check these runs end the test process (or stop it in Xcode's debugger, as
//  the 2026-12-13 suite run did), so each negative case here also proves the
//  check runs before the encode.
//

import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import XCTest
@testable import DrewsChessMachine

final class GPUSubmissionFeedCheckTests: XCTestCase {

    private func requireMetal() throws -> (MTLDevice, MTLCommandQueue) {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal not available")
        }
        return (device, queue)
    }

    private static func tensorData(_ values: [Float], shape: [NSNumber], device: MTLDevice) -> MPSGraphTensorData {
        let bytes = values.withUnsafeBufferPointer { Data(buffer: $0) }
        return MPSGraphTensorData(device: MPSGraphDevice(mtlDevice: device), data: bytes, shape: shape, dataType: .float32)
    }

    /// The detail of the `graphInputsNotFed` error `body` throws (fails the
    /// test on any other outcome).
    private func notFedDetail(_ body: () throws -> Void, file: StaticString = #filePath, line: UInt = #line) -> String? {
        do {
            try body()
            XCTFail("expected graphInputsNotFed, nothing thrown", file: file, line: line)
            return nil
        } catch ChessNetworkError.graphInputsNotFed(_, let detail) {
            return detail
        } catch {
            XCTFail("expected graphInputsNotFed, got \(error)", file: file, line: line)
            return nil
        }
    }

    /// Protects: a graph run whose target needs an unfed placeholder throws,
    /// naming it, instead of reaching MPSGraph.
    /// Fails if: `runGraph` stops calling `requireFeeds`, or the walk misses
    /// placeholders behind operation inputs (the process would abort here).
    func testRunGraphRefusesAnUnfedPlaceholderTheTargetNeedsAndNamesIt() throws {
        let (device, queue) = try requireMetal()
        let graph = MPSGraph()
        let fed = graph.placeholder(shape: [4], dataType: .float32, name: "fed_input")
        let unfed = graph.placeholder(shape: [4], dataType: .float32, name: "unfed_mask")
        let output = graph.multiplication(graph.addition(fed, fed, name: nil), unfed, name: nil)
        let detail = notFedDetail {
            _ = try GPUSubmission.runGraph(
                graph, on: queue, feeds: [fed: Self.tensorData([1, 2, 3, 4], shape: [4], device: device)],
                targetTensors: [output], targetOperations: nil, stage: .analysisTaps, work: .notPerPosition)
        }
        XCTAssertTrue(detail?.contains("unfed_mask") ?? false, detail ?? "")
        XCTAssertFalse(detail?.contains("fed_input") ?? true, detail ?? "")
    }

    /// Protects: a placeholder the targets don't reach may stay unfed (the
    /// graphs hold training-only placeholders an inference run never feeds).
    /// Fails if: the check requires every placeholder in the graph.
    func testRunGraphAcceptsAnUnfedPlaceholderTheTargetDoesNotReach() throws {
        let (device, queue) = try requireMetal()
        let graph = MPSGraph()
        let fed = graph.placeholder(shape: [4], dataType: .float32, name: "fed_input")
        let elsewhere = graph.placeholder(shape: [4], dataType: .float32, name: "other_branch_input")
        let output = graph.addition(fed, fed, name: nil)
        _ = graph.addition(elsewhere, elsewhere, name: nil)
        let results = try GPUSubmission.runGraph(
            graph, on: queue, feeds: [fed: Self.tensorData([1, 2, 3, 4], shape: [4], device: device)],
            targetTensors: [output], targetOperations: nil, stage: .analysisTaps, work: .notPerPosition)
        XCTAssertNotNil(results[output])
    }

    /// Protects: a placeholder needed only by a target operation (a variable
    /// assign, the weight-load / sync form) is required.
    /// Fails if: the walk starts from the target tensors only.
    func testRunGraphRefusesAnUnfedPlaceholderOnlyATargetOperationNeeds() throws {
        let (_, queue) = try requireMetal()
        let graph = MPSGraph()
        let zeros = [Float](repeating: 0, count: 4).withUnsafeBufferPointer { Data(buffer: $0) }
        let variable = graph.variable(with: zeros, shape: [4], dataType: .float32, name: "v")
        let newValue = graph.placeholder(shape: [4], dataType: .float32, name: "new_value")
        let assign = graph.assign(variable, tensor: newValue, name: "assign_v")
        let detail = notFedDetail {
            _ = try GPUSubmission.runGraph(
                graph, on: queue, feeds: [:], targetTensors: [variable], targetOperations: [assign],
                stage: .weightLoad, work: .notPerPosition)
        }
        XCTAssertTrue(detail?.contains("new_value") ?? false, detail ?? "")
    }

    /// Protects: a placeholder reached only through a control dependency is
    /// required (MPSGraph runs the dependency first).
    /// Fails if: the walk skips `controlDependencies`.
    func testRunGraphRefusesAnUnfedPlaceholderBehindAControlDependency() throws {
        let (device, queue) = try requireMetal()
        let graph = MPSGraph()
        let zeros = [Float](repeating: 0, count: 4).withUnsafeBufferPointer { Data(buffer: $0) }
        let variable = graph.variable(with: zeros, shape: [4], dataType: .float32, name: "v")
        let newValue = graph.placeholder(shape: [4], dataType: .float32, name: "dependency_value")
        let assign = graph.assign(variable, tensor: newValue, name: "assign_v")
        let fed = graph.placeholder(shape: [4], dataType: .float32, name: "fed_input")
        let dependent = graph.controlDependency(with: [assign], dependentBlock: {
            [graph.addition(fed, fed, name: nil)]
        }, name: nil)
        let output = try XCTUnwrap(dependent.first)
        let detail = notFedDetail {
            _ = try GPUSubmission.runGraph(
                graph, on: queue, feeds: [fed: Self.tensorData([1, 2, 3, 4], shape: [4], device: device)],
                targetTensors: [output], targetOperations: nil, stage: .analysisTaps, work: .notPerPosition)
        }
        XCTAssertTrue(detail?.contains("dependency_value") ?? false, detail ?? "")
    }

    /// Protects: feeding an intermediate tensor replaces its producer, so the
    /// placeholders behind it are not required (MPSGraph accepts any tensor
    /// as a feed).
    /// Fails if: the walk passes through fed tensors.
    func testRunGraphAcceptsAPlaceholderBehindAFedIntermediateTensor() throws {
        let (device, queue) = try requireMetal()
        let graph = MPSGraph()
        let hidden = graph.placeholder(shape: [4], dataType: .float32, name: "behind_the_feed")
        let intermediate = graph.addition(hidden, hidden, name: nil)
        let output = graph.multiplication(intermediate, intermediate, name: nil)
        let results = try GPUSubmission.runGraph(
            graph, on: queue, feeds: [intermediate: Self.tensorData([1, 2, 3, 4], shape: [4], device: device)],
            targetTensors: [output], targetOperations: nil, stage: .analysisTaps, work: .notPerPosition)
        XCTAssertNotNil(results[output])
    }

    /// Protects: a graph run's feed has its placeholder's data type and fixed
    /// dimensions (a dynamic dimension takes any size).
    /// Fails if: the graph check only tests that a feed key exists.
    func testRunGraphRefusesAFeedOfTheWrongTypeOrFixedShape() throws {
        let (device, queue) = try requireMetal()
        let graph = MPSGraph()
        let input = graph.placeholder(shape: [-1, 4], dataType: .float32, name: "x")
        let output = graph.addition(input, input, name: nil)
        func run(_ data: MPSGraphTensorData) throws {
            _ = try GPUSubmission.runGraph(
                graph, on: queue, feeds: [input: data], targetTensors: [output], targetOperations: nil,
                stage: .analysisTaps, work: .notPerPosition)
        }
        let half = [Float16](repeating: 1, count: 8).withUnsafeBufferPointer { Data(buffer: $0) }
        let wrongType = MPSGraphTensorData(device: MPSGraphDevice(mtlDevice: device), data: half, shape: [2, 4], dataType: .float16)
        XCTAssertTrue(notFedDetail { try run(wrongType) }?.contains("data type") ?? false)
        let wrongFixedDimension = Self.tensorData([Float](repeating: 1, count: 6), shape: [2, 3], device: device)
        XCTAssertTrue(notFedDetail { try run(wrongFixedDimension) }?.contains("shape") ?? false)
        let wrongRank = Self.tensorData([Float](repeating: 1, count: 4), shape: [4], device: device)
        XCTAssertTrue(notFedDetail { try run(wrongRank) }?.contains("shape") ?? false)
        // Any size in the dynamic dimension runs.
        try run(Self.tensorData([Float](repeating: 1, count: 12), shape: [3, 4], device: device))
    }

    /// Protects: an executable compiled from a placeholder with a dynamic
    /// batch is checked against the batch it was compiled for, not the
    /// placeholder's `-1` (every app executable is compiled per batch size).
    /// Fails if: the executable check reads the placeholder's symbolic shape.
    func testRunExecutableRefusesABatchOtherThanTheOneItWasCompiledFor() throws {
        let (device, queue) = try requireMetal()
        let graph = MPSGraph()
        let input = graph.placeholder(shape: [-1, 4], dataType: .float32, name: "x")
        let output = graph.addition(input, input, name: nil)
        let types = [input: MPSGraphShapedType(shape: [32, 4], dataType: .float32)]
        let executable = try CheckedExecutable(
            graph.compile(with: MPSGraphDevice(mtlDevice: device), feeds: types, targetTensors: [output],
                          targetOperations: nil, compilationDescriptor: nil),
            compiledFrom: types, stage: .batchedInference)
        let detail = notFedDetail {
            _ = try GPUSubmission.runExecutable(
                executable, on: queue, inputs: [Self.tensorData([Float](repeating: 1, count: 64), shape: [16, 4], device: device)],
                results: nil, stage: .batchedInference, work: .notPerPosition)
        }
        XCTAssertTrue(detail?.contains("shape [16, 4], expected [32, 4]") ?? false, detail ?? "")
    }

    /// Protects: compiling refuses feed types that leave out a placeholder
    /// the targets need (MPSGraph aborts compiling without one), and a run
    /// whose feeds lack data for one of the executable's inputs throws.
    /// Fails if: a compile site compiles before `requireCompileFeeds`, or
    /// input assembly traps on a missing binding.
    func testCompileAndInputAssemblyRefuseAMissingPlaceholder() throws {
        let (device, _) = try requireMetal()
        let graph = MPSGraph()
        let first = graph.placeholder(shape: [4], dataType: .float32, name: "first")
        let second = graph.placeholder(shape: [4], dataType: .float32, name: "second")
        let output = graph.addition(first, second, name: nil)
        let partial = [first: MPSGraphShapedType(shape: [4], dataType: .float32)]
        let compileDetail = notFedDetail {
            try CheckedExecutable.requireCompileFeeds(of: graph, partial, targetTensors: [output],
                                                      targetOperations: nil, stage: .trainingStep)
        }
        XCTAssertTrue(compileDetail?.contains("second") ?? false, compileDetail ?? "")

        let full = [first: MPSGraphShapedType(shape: [4], dataType: .float32),
                    second: MPSGraphShapedType(shape: [4], dataType: .float32)]
        try CheckedExecutable.requireCompileFeeds(of: graph, full, targetTensors: [output],
                                                  targetOperations: nil, stage: .trainingStep)
        let executable = try CheckedExecutable(
            graph.compile(with: MPSGraphDevice(mtlDevice: device), feeds: full, targetTensors: [output],
                          targetOperations: nil, compilationDescriptor: nil),
            compiledFrom: full, stage: .trainingStep)
        let assemblyDetail = notFedDetail {
            _ = try executable.inputs(from: [first: Self.tensorData([1, 2, 3, 4], shape: [4], device: device)],
                                      stage: .trainingStep)
        }
        XCTAssertTrue(assemblyDetail?.contains("second") ?? false, assemblyDetail ?? "")
    }

    /// Protects: an executable gets exactly its compiled inputs — count, data
    /// type, and every fixed dimension — or the submission throws, naming
    /// which; matching inputs run.
    /// Fails if: `runExecutable` stops calling `requireInputs`, or one of the
    /// three comparisons is dropped (each case below would abort the process).
    func testRunExecutableRefusesInputsThatDoNotMatchTheCompiledFeeds() throws {
        let (device, queue) = try requireMetal()
        let graph = MPSGraph()
        let input = graph.placeholder(shape: [2, 4], dataType: .float32, name: "x")
        let output = graph.addition(input, input, name: nil)
        let types = [input: MPSGraphShapedType(shape: [2, 4], dataType: .float32)]
        let executable = try CheckedExecutable(
            graph.compile(with: MPSGraphDevice(mtlDevice: device), feeds: types,
                          targetTensors: [output], targetOperations: nil, compilationDescriptor: nil),
            compiledFrom: types, stage: .batchedInference)
        let matching = Self.tensorData([Float](repeating: 1, count: 8), shape: [2, 4], device: device)
        let half = [Float16](repeating: 1, count: 8).withUnsafeBufferPointer { Data(buffer: $0) }
        let cases: [(name: String, inputs: [MPSGraphTensorData], expected: String)] = [
            ("no inputs", [], "takes 1 input(s), given 0"),
            ("one input too many", [matching, matching], "takes 1 input(s), given 2"),
            ("wrong data type",
             [MPSGraphTensorData(device: MPSGraphDevice(mtlDevice: device), data: half, shape: [2, 4], dataType: .float16)],
             "data type"),
            ("wrong fixed dimension",
             [Self.tensorData([Float](repeating: 1, count: 8), shape: [4, 2], device: device)], "shape"),
            ("wrong rank",
             [Self.tensorData([Float](repeating: 1, count: 8), shape: [8], device: device)], "shape"),
        ]
        for testCase in cases {
            let detail = notFedDetail {
                _ = try GPUSubmission.runExecutable(
                    executable, on: queue, inputs: testCase.inputs, results: nil, stage: .batchedInference,
                    work: .notPerPosition)
            }
            XCTAssertTrue(detail?.contains(testCase.expected) ?? false, "\(testCase.name): \(detail ?? "")")
        }
        let results = try GPUSubmission.runExecutable(
            executable, on: queue, inputs: [matching], results: nil, stage: .batchedInference, work: .notPerPosition)
        XCTAssertEqual(results.count, 1)
    }
}
