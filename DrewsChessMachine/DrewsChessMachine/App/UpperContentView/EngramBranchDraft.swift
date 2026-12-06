//
//  EngramBranchDraft.swift
//  DrewsChessMachine
//
//  The Engram branches being edited on the Build-New-Model screen
//  (`MODEL_STRUCTURE_VIEW_PLAN.md` phase 5): one draft per branch, per
//  feature set and per hash head.
//

import Foundation
import Observation

/// How a feature set's hash seed is chosen in the editor.
enum EngramSeedMode: String, CaseIterable, Sendable {
    /// Left out of the architecture: derived from the model's init seed when
    /// the model is built (`EngramHashSeed.derivedFromModelInitSeed`).
    case derivedFromInitSeed = "derived from init seed"
    /// Typed in (`EngramHashSeed.stated`).
    case stated
}

/// The seed field, read.
enum EngramHashSeedEntry: Equatable, Sendable {
    case derivedFromInitSeed
    case stated(UInt64)
    /// Not a decimal UInt64; Build and Save are disabled while any seed
    /// field reads this.
    case invalid(String)
}

/// The value projection's initial value, as the editor's picker offers it
/// (`EngramValueInit`; the std field belongs to `normal`).
enum EngramValueInitKind: String, CaseIterable, Sendable {
    case zero
    case standard
    case normal
}

/// One hash head being edited. Identity-addressed like `BlockGroupDraft`:
/// a control's binding kept past the update that removes the row reads and
/// writes this orphan draft, never a neighbour (nor a stale index).
@MainActor
@Observable
final class EngramHeadDraft: Identifiable {
    var rows: Int
    var width: Int

    init(_ head: EngramHead) {
        rows = head.rows
        width = head.width
    }

    var head: EngramHead { EngramHead(rows: rows, width: width) }

    /// The row counts the Rows picker offers under `algorithm`: every power
    /// of two it can index, plus `current` when it is not one of them (a
    /// value `validate()` then names, never replaced silently).
    static func rowChoices(for algorithm: EngramHashAlgorithm, including current: Int) -> [Int] {
        var choices: [Int] = []
        var rows = algorithm.minimumRows
        while rows <= algorithm.maximumRows {
            if algorithm.supports(rows: rows) { choices.append(rows) }
            rows *= 2
        }
        if !choices.contains(current) { choices.append(current) }
        return choices
    }

    /// `2^20 = 1,048,576`, or the plain count for one that is not a power
    /// of two.
    static func rowsLabel(_ rows: Int) -> String {
        guard rows > 0, rows & (rows - 1) == 0 else { return "\(rows.formatted(.number)) (unsupported)" }
        return "2^\(rows.trailingZeroBitCount) = \(rows.formatted(.number))"
    }
}

/// One feature set of a branch being edited, with its hash.
@MainActor
@Observable
final class EngramFeatureSetDraft: Identifiable {
    var featureSet: EngramBranchFeatureSet
    var algorithm: EngramHashAlgorithm
    var seedMode: EngramSeedMode {
        didSet { recordValidSeed() }
    }
    var seedText: String {
        didSet { recordValidSeed() }
    }
    /// The last seed the fields stated validly: what the architecture is
    /// composed with while the text is invalid (decision D9) — never built
    /// or saved, because `seedEntry` is `.invalid` then and the model's
    /// `validationError` disables both.
    private(set) var lastValidSeed: EngramHashSeed
    private(set) var heads: [EngramHeadDraft]

    init(_ entry: EngramFeatureSetHash) {
        featureSet = entry.featureSet
        algorithm = entry.hash.algorithm
        switch entry.hash.seed {
        case .stated(let seed):
            seedMode = .stated
            seedText = String(seed)
        case .derivedFromModelInitSeed:
            seedMode = .derivedFromInitSeed
            seedText = ""
        }
        lastValidSeed = entry.hash.seed
        heads = entry.hash.heads.map(EngramHeadDraft.init)
    }

    var seedEntry: EngramHashSeedEntry {
        switch seedMode {
        case .derivedFromInitSeed:
            return .derivedFromInitSeed
        case .stated:
            let text = seedText.trimmingCharacters(in: .whitespaces)
            guard let seed = UInt64(strictDecimal: text) else {
                return .invalid("Engram hash seed must be a whole number from 0 to \(UInt64.max), not '\(seedText)'")
            }
            return .stated(seed)
        }
    }

    private func recordValidSeed() {
        switch seedEntry {
        case .derivedFromInitSeed: lastValidSeed = .derivedFromModelInitSeed
        case .stated(let seed): lastValidSeed = .stated(seed)
        case .invalid: break
        }
    }

    var entry: EngramFeatureSetHash {
        EngramFeatureSetHash(featureSet: featureSet,
                             hash: EngramHash(algorithm: algorithm, seed: lastValidSeed, heads: heads.map(\.head)))
    }

    /// A new head like the last one.
    func appendHead() {
        guard let last = heads.last else {
            preconditionFailure("EngramFeatureSetDraft has no heads (removeHead keeps at least one)")
        }
        heads.append(EngramHeadDraft(last.head))
    }

    /// Removes `draft`, keeping at least one head (`validate()` refuses a
    /// set without heads; the button is disabled at one).
    func removeHead(_ draft: EngramHeadDraft) {
        guard heads.count > 1 else { return }
        heads.removeAll { $0 === draft }
    }
}

/// One Engram branch being edited.
@MainActor
@Observable
final class EngramBranchDraft: Identifiable {
    var name: String
    /// The insertion point's kind and, for `after_block`, its block (kept
    /// while the point is `after_stem`, so switching back restores it).
    var insertionPoint: EngramInsertion.Point
    var insertionBlockIndex: Int
    var placement: EngramPlacement
    var tableInitStyle: EngramTableInit.Style
    /// The table std for `normal`; kept while the style is `zero` so
    /// switching back restores it.
    var tableInitStd: Float
    var valueInitKind: EngramValueInitKind
    /// The value projection std for `normal`; kept the same way.
    var valueInitStd: Float
    var keyInit: EngramKeyInit
    var gate: EngramGate
    var storage: EngramStorage
    private(set) var featureSets: [EngramFeatureSetDraft]

    /// The std a value projection switched to `normal` starts at when the
    /// branch never stated one: the low end of the owner's range
    /// (0.01–0.02, 2026-12-05), shown in its field.
    static let initialValueInitNormalStd: Float = 0.01

    init(_ branch: EngramBranch) {
        name = branch.name
        switch branch.insertion {
        case .afterStem:
            insertionPoint = .afterStem
            insertionBlockIndex = 0
        case .afterBlock(let index):
            insertionPoint = .afterBlock
            insertionBlockIndex = index
        }
        placement = branch.placement
        switch branch.tableInit {
        case .normal(let std):
            tableInitStyle = .normal
            tableInitStd = std
        case .zero:
            tableInitStyle = .zero
            // Only the value the std field shows if the style is switched
            // to normal: E2's std for the branch's first head (width 1 for
            // a branch with no heads, which `validate()` refuses anyway).
            tableInitStd = Self.unitRowStd(width: branch.heads.first?.width ?? 1)
        }
        switch branch.valueInit {
        case .zero:
            valueInitKind = .zero
            valueInitStd = Self.initialValueInitNormalStd
        case .standard:
            valueInitKind = .standard
            valueInitStd = Self.initialValueInitNormalStd
        case .normal(let std):
            valueInitKind = .normal
            valueInitStd = std
        }
        keyInit = branch.keyInit
        gate = branch.gate
        storage = branch.storage
        featureSets = branch.featureSets.map(EngramFeatureSetDraft.init)
    }

    var insertion: EngramInsertion {
        switch insertionPoint {
        case .afterStem: return .afterStem
        case .afterBlock: return .afterBlock(index: insertionBlockIndex)
        }
    }

    /// Owner decision E2: a table row starts at about unit length.
    static func unitRowStd(width: Int) -> Float {
        1 / Float(width).squareRoot()
    }

    var branch: EngramBranch {
        let tableInit: EngramTableInit = tableInitStyle == .normal ? .normal(std: tableInitStd) : .zero
        let valueInit: EngramValueInit
        switch valueInitKind {
        case .zero: valueInit = .zero
        case .standard: valueInit = .standard
        case .normal: valueInit = .normal(std: valueInitStd)
        }
        return EngramBranch(name: name, featureSets: featureSets.map(\.entry), insertion: insertion,
                            placement: placement, tableInit: tableInit, valueInit: valueInit, keyInit: keyInit,
                            gate: gate, storage: storage)
    }

    /// The first invalid seed field's reason, or nil.
    var seedError: String? {
        for set in featureSets {
            if case .invalid(let reason) = set.seedEntry { return "\(name): \(reason)" }
        }
        return nil
    }

    /// The feature sets not yet in the branch (`validate()` refuses a set
    /// twice), in declaration order.
    var unusedFeatureSets: [EngramBranchFeatureSet] {
        EngramBranchFeatureSet.allCases.filter { candidate in !featureSets.contains { $0.featureSet == candidate } }
    }

    /// A new feature set: the first unused one, with the last set's heads
    /// and algorithm and a seed derived from the init seed. Nothing when
    /// every feature set is in the branch (the button is disabled then).
    func appendFeatureSet() {
        guard let featureSet = unusedFeatureSets.first, let last = featureSets.last else { return }
        featureSets.append(EngramFeatureSetDraft(EngramFeatureSetHash(
            featureSet: featureSet,
            hash: EngramHash(algorithm: last.algorithm, seed: .derivedFromModelInitSeed, heads: last.heads.map(\.head)))))
    }

    /// Removes `draft`, keeping at least one set (the button is disabled at
    /// one).
    func removeFeatureSet(_ draft: EngramFeatureSetDraft) {
        guard featureSets.count > 1 else { return }
        featureSets.removeAll { $0 === draft }
    }

    /// The branch a new editor branch starts as: the first-experiment
    /// configuration of `documentation/engram.md` (Configuration example;
    /// plan decisions E1, E2, E8) with a seed derived from the init seed
    /// (decision D8): `patch3x3_square`, three heads of 2²⁰ rows × 32, table
    /// normal std 1/√32, value zero, key standard, gate `key_value_dot`,
    /// storage `model_compute_dtype`.
    static func documentedFirstBranch(name: String, insertion: EngramInsertion) -> EngramBranch {
        let width = 32
        return EngramBranch(
            name: name,
            featureSets: [EngramFeatureSetHash(featureSet: .patch3x3Square, hash: EngramHash(
                algorithm: .splitmix64BitSlice, seed: .derivedFromModelInitSeed,
                heads: Array(repeating: EngramHead(rows: 1 << 20, width: width), count: 3)))],
            insertion: insertion, placement: .afterOutputNorm, tableInit: .normal(std: unitRowStd(width: width)),
            valueInit: .zero, keyInit: .standard, gate: .keyValueDot, storage: .modelComputeDtype)
    }
}
