import Foundation
import MetalPerformanceShadersGraph
import os

/// The check every GPU submission runs before it encodes: each graph input
/// the requested work needs is fed, and an executable gets exactly the inputs
/// it was compiled for.
///
/// Why: MPSGraph does not report a missing or mismatched input as an error.
/// An unfed placeholder that the targets depend on fails an assertion inside
/// MPSGraph ("Unsupported MPS operation mps.placeholder") and aborts the
/// process; under Xcode's debugger the process instead stops on the abort and
/// waits there. Both happened: the 2026-09-27 KL-probe crash (an ad-hoc run
/// missing the board input) and the 2026-12-13 test-suite stop (analysis taps
/// on an ablation network, the site masks unfed). Checking before the encode
/// turns either into a thrown `ChessNetworkError.graphInputsNotFed` naming the
/// stage and the inputs, which every caller already handles like any other
/// submission failure.
///
/// What a graph run needs: the placeholders reachable backward from its
/// target tensors and target operations, through each operation's inputs and
/// control dependencies. A placeholder the targets don't reach may stay
/// unfed (MPSGraph ignores it), so the check doesn't require every
/// placeholder in the graph. A fed tensor that isn't a placeholder (MPSGraph
/// accepts any tensor as a feed) replaces its producer, so the walk stops
/// there; such runs are walked fresh each time. The walk is cached per graph and target set: the
/// training step and inference reuse the same few target sets, so the walk
/// runs once per set. A cache entry holds its graph weakly and is used only
/// while that same graph object is alive, so a reused object address can't
/// pick up another graph's entry.
///
/// Every fed input must also match: a graph run's feed has its placeholder's
/// data type and fixed dimensions; an executable's inputs are exactly the
/// types it was compiled for (`CheckedExecutable`, which records them:
/// `MPSGraphExecutable` exposes its feed tensors but not their compiled
/// shapes, and its placeholders' own shapes may be dynamic).
extension GPUSubmission {
    /// Throws `ChessNetworkError.graphInputsNotFed` when a placeholder that
    /// `targetTensors` / `targetOperations` depend on is missing from `feeds`.
    static func requireFeeds(
        of graph: MPSGraph,
        _ feeds: [MPSGraphTensor: MPSGraphTensorData],
        targetTensors: [MPSGraphTensor],
        targetOperations: [MPSGraphOperation]?,
        stage: GPUStage
    ) throws {
        let needed = GraphFeedRequirementCache.shared.placeholders(
            of: graph, targetTensors: targetTensors, targetOperations: targetOperations ?? [],
            feeds: feeds)
        let missing = needed.filter { feeds[$0] == nil }
        guard missing.isEmpty else {
            throw ChessNetworkError.graphInputsNotFed(
                stage: stage.rawValue,
                detail: "unfed placeholder(s) the targets need: "
                    + missing.map(Self.describe).sorted().joined(separator: ", "))
        }
        for placeholder in needed {
            guard let data = feeds[placeholder] else { continue }
            try requireMatch(data.dataType, data.shape.map(\.intValue),
                             to: placeholder.dataType, placeholder.shape?.map(\.intValue),
                             input: describe(placeholder), stage: stage)
        }
    }

    /// Throws `ChessNetworkError.graphInputsNotFed` when `inputs` don't match
    /// what `executable` was compiled for, in count, data type or shape.
    static func requireInputs(
        of executable: CheckedExecutable,
        _ inputs: [MPSGraphTensorData],
        stage: GPUStage
    ) throws {
        guard inputs.count == executable.inputTypes.count else {
            throw ChessNetworkError.graphInputsNotFed(
                stage: stage.rawValue,
                detail: "the executable takes \(executable.inputTypes.count) input(s), given \(inputs.count)")
        }
        for (index, (compiled, input)) in zip(executable.inputTypes, inputs).enumerated() {
            try requireMatch(input.dataType, input.shape.map(\.intValue),
                             to: compiled.dataType, compiled.shape?.map(\.intValue),
                             input: "input \(index) (\(describe(executable.feedTensors[index])))", stage: stage)
        }
    }

    /// One input against what it must be: the same data type, and the same
    /// rank and size in every dimension the expected shape fixes (a negative
    /// expected size is dynamic; no expected shape fixes nothing).
    static func requireMatch(
        _ dataType: MPSDataType, _ shape: [Int],
        to expectedType: MPSDataType, _ expectedShape: [Int]?,
        input: String, stage: GPUStage
    ) throws {
        guard dataType == expectedType else {
            throw ChessNetworkError.graphInputsNotFed(
                stage: stage.rawValue,
                detail: "\(input): data type \(dataType.rawValue), expected \(expectedType.rawValue)")
        }
        guard let expectedShape else { return }
        let matches = expectedShape.count == shape.count
            && zip(expectedShape, shape).allSatisfy { expected, given in expected < 0 || expected == given }
        guard matches else {
            throw ChessNetworkError.graphInputsNotFed(
                stage: stage.rawValue, detail: "\(input): shape \(shape), expected \(expectedShape)")
        }
    }



    static func describe(_ tensor: MPSGraphTensor) -> String {
        let name = tensor.operation.name
        return name.isEmpty ? "unnamed placeholder" : name
    }
}

/// The placeholders each (graph, target set) needs, computed once.
/// `OSAllocatedUnfairLock`-guarded: submissions run on several networks'
/// serial queues at once.
final class GraphFeedRequirementCache: @unchecked Sendable {
    static let shared = GraphFeedRequirementCache()

    private struct Key: Hashable {
        let graph: ObjectIdentifier
        let targetTensors: [ObjectIdentifier]
        let targetOperations: [ObjectIdentifier]
    }

    private struct Entry {
        weak var graph: MPSGraph?
        let placeholders: [MPSGraphTensor]
    }

    /// MPSGraph objects aren't `Sendable`. The entries are touched only
    /// inside this lock, and a graph is only compared by identity here (never
    /// used from the lock), so the unchecked state is sound.
    private let entries = OSAllocatedUnfairLock<[Key: Entry]>(uncheckedState: [:])

    func placeholders(
        of graph: MPSGraph,
        targetTensors: [MPSGraphTensor],
        targetOperations: [MPSGraphOperation],
        feeds: [MPSGraphTensor: MPSGraphTensorData]
    ) -> [MPSGraphTensor] {
        let placeholderIDs = Set(graph.placeholderTensors.map(ObjectIdentifier.init))
        let fedNonPlaceholders = Set(feeds.keys.map(ObjectIdentifier.init)).subtracting(placeholderIDs)
        guard fedNonPlaceholders.isEmpty else {
            return Self.reachablePlaceholders(
                of: graph, targetTensors: targetTensors, targetOperations: targetOperations,
                stoppingAt: fedNonPlaceholders)
        }
        let key = Key(
            graph: ObjectIdentifier(graph),
            targetTensors: targetTensors.map(ObjectIdentifier.init),
            targetOperations: targetOperations.map(ObjectIdentifier.init))
        let cached = entries.withLockUnchecked { state -> [MPSGraphTensor]? in
            guard let entry = state[key] else { return nil }
            guard entry.graph === graph else {
                // The graph this entry was computed for is gone and its
                // address was reused: drop it and walk the new graph.
                state[key] = nil
                return nil
            }
            return entry.placeholders
        }
        if let cached { return cached }
        let computed = Self.reachablePlaceholders(
            of: graph, targetTensors: targetTensors, targetOperations: targetOperations, stoppingAt: [])
        entries.withLockUnchecked { state in
            state = state.filter { $0.value.graph != nil }
            state[key] = Entry(graph: graph, placeholders: computed)
        }
        return computed
    }

    /// Placeholders reachable backward from the targets through operation
    /// inputs and control dependencies (iterative: training graphs are deep),
    /// not walking past the tensors in `fedTensors`.
    static func reachablePlaceholders(
        of graph: MPSGraph,
        targetTensors: [MPSGraphTensor],
        targetOperations: [MPSGraphOperation],
        stoppingAt fedTensors: Set<ObjectIdentifier>
    ) -> [MPSGraphTensor] {
        let placeholderIDs = Set(graph.placeholderTensors.map(ObjectIdentifier.init))
        var visitedOperations = Set<ObjectIdentifier>()
        var foundIDs = Set<ObjectIdentifier>()
        var found: [MPSGraphTensor] = []
        var pending: [MPSGraphOperation] = targetOperations
            + targetTensors.filter { !fedTensors.contains(ObjectIdentifier($0)) }.map(\.operation)
        while let operation = pending.popLast() {
            guard visitedOperations.insert(ObjectIdentifier(operation)).inserted else { continue }
            for output in operation.outputTensors where placeholderIDs.contains(ObjectIdentifier(output)) {
                if foundIDs.insert(ObjectIdentifier(output)).inserted { found.append(output) }
            }
            pending.append(contentsOf: operation.inputTensors
                .filter { !fedTensors.contains(ObjectIdentifier($0)) }
                .map(\.operation))
            pending.append(contentsOf: operation.controlDependencies)
        }
        return found
    }
}

/// An `MPSGraphExecutable` with the input types it was compiled for, in
/// `feedTensors` order — the one way the app compiles a graph, so every
/// executable run can be checked (`GPUSubmission.requireInputs`) before it
/// reaches MPSGraph, which aborts on a mismatch.
final class CheckedExecutable: @unchecked Sendable {
    /// Immutable after init; MPSGraphExecutable is used from one serial
    /// queue at a time by its owner (the network's or trainer's).
    let executable: MPSGraphExecutable
    let feedTensors: [MPSGraphTensor]
    let inputTypes: [MPSGraphShapedType]

    /// Checks that `feeds` gives a type to every placeholder the targets
    /// need (MPSGraph aborts compiling without one). Call before compiling.
    static func requireCompileFeeds(
        of graph: MPSGraph,
        _ feeds: [MPSGraphTensor: MPSGraphShapedType],
        targetTensors: [MPSGraphTensor],
        targetOperations: [MPSGraphOperation]?,
        stage: GPUStage
    ) throws {
        let placeholderIDs = Set(graph.placeholderTensors.map(ObjectIdentifier.init))
        let fedNonPlaceholders = Set(feeds.keys.map(ObjectIdentifier.init)).subtracting(placeholderIDs)
        let needed = GraphFeedRequirementCache.reachablePlaceholders(
            of: graph, targetTensors: targetTensors, targetOperations: targetOperations ?? [],
            stoppingAt: fedNonPlaceholders)
        let missing = needed.filter { feeds[$0] == nil }
        guard missing.isEmpty else {
            throw ChessNetworkError.graphInputsNotFed(
                stage: stage.rawValue,
                detail: "compile: no type for placeholder(s) the targets need: "
                    + missing.map(GPUSubmission.describe).sorted().joined(separator: ", "))
        }
        for placeholder in needed {
            guard let type = feeds[placeholder] else { continue }
            try GPUSubmission.requireMatch(
                type.dataType, type.shape?.map(\.intValue) ?? [],
                to: placeholder.dataType, type.shape == nil ? nil : placeholder.shape?.map(\.intValue),
                input: "compile type of \(GPUSubmission.describe(placeholder))", stage: stage)
        }
    }

    /// Wraps `executable`, compiled from `feeds`, recording each feed
    /// tensor's compiled type.
    init(_ executable: MPSGraphExecutable, compiledFrom feeds: [MPSGraphTensor: MPSGraphShapedType],
         stage: GPUStage) throws {
        let feedTensors = executable.feedTensors ?? []
        var types: [MPSGraphShapedType] = []
        types.reserveCapacity(feedTensors.count)
        for tensor in feedTensors {
            guard let type = feeds[tensor] else {
                throw ChessNetworkError.graphInputsNotFed(
                    stage: stage.rawValue,
                    detail: "the executable feeds \(GPUSubmission.describe(tensor)), which it was not compiled with a type for")
            }
            types.append(type)
        }
        self.executable = executable
        self.feedTensors = feedTensors
        self.inputTypes = types
    }

    /// The inputs for one run, in feed order, from `feeds` (with
    /// `overrides` taking precedence), checked against the compiled types.
    func inputs(
        from feeds: [MPSGraphTensor: MPSGraphTensorData],
        overriding overrides: [MPSGraphTensor: MPSGraphTensorData] = [:],
        stage: GPUStage
    ) throws -> [MPSGraphTensorData] {
        var inputs: [MPSGraphTensorData] = []
        inputs.reserveCapacity(feedTensors.count)
        for tensor in feedTensors {
            guard let data = overrides[tensor] ?? feeds[tensor] else {
                throw ChessNetworkError.graphInputsNotFed(
                    stage: stage.rawValue,
                    detail: "no data for the executable's feed \(GPUSubmission.describe(tensor))")
            }
            inputs.append(data)
        }
        try GPUSubmission.requireInputs(of: self, inputs, stage: stage)
        return inputs
    }
}
