//
//  StructureViewFixtures.swift
//  DrewsChessMachineTests
//
//  Architectures the structure-view tests share
//  (`MODEL_STRUCTURE_VIEW_PLAN.md`): presets with Engram branches at the
//  insertion points the description and layout treat differently.
//

import Foundation
@testable import DrewsChessMachine

enum StructureViewFixtures {

    /// One branch reading `patch3x3_square` (or the given feature sets).
    static func branch(
        name: String = "engram0",
        insertion: EngramInsertion = .afterBlock(index: 0),
        featureSets: [EngramFeatureSetHash]? = nil,
        gate: EngramGate = .keyValueDot,
        valueInit: EngramValueInit = .zero,
        seed: EngramHashSeed = .stated(7)
    ) -> EngramBranch {
        let sets = featureSets ?? [
            EngramFeatureSetHash(featureSet: .patch3x3Square, hash: EngramHash(
                algorithm: .splitmix64BitSlice, seed: seed,
                heads: [EngramHead(rows: 1 << 10, width: 8), EngramHead(rows: 1 << 9, width: 4)])),
        ]
        return EngramBranch(
            name: name, featureSets: sets, insertion: insertion, placement: .afterOutputNorm,
            tableInit: .normal(std: 0.25), valueInit: valueInit, keyInit: .standard, gate: gate,
            storage: .modelComputeDtype)
    }

    /// Two feature sets, three heads in all (global head indices 0, 1, 2).
    static func twoSetBranch(name: String = "engram0", insertion: EngramInsertion = .afterBlock(index: 1)) -> EngramBranch {
        branch(name: name, insertion: insertion, featureSets: [
            EngramFeatureSetHash(featureSet: .patch3x3Square, hash: EngramHash(
                algorithm: .splitmix64BitSlice, seed: 3,
                heads: [EngramHead(rows: 1 << 12, width: 4), EngramHead(rows: 1 << 11, width: 4)])),
            EngramFeatureSetHash(featureSet: .patch3x3KnightSquares, hash: EngramHash(
                algorithm: .splitmix64BitSlice, seed: 5, heads: [EngramHead(rows: 1 << 8, width: 2)])),
        ])
    }

    /// The current preset (one group of 5 blocks) with `branches`.
    static func currentPreset(with branches: [EngramBranch]) -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.engram = branches.isEmpty ? nil : EngramConfiguration(branches: branches)
        return arch
    }

    /// Two groups: blocks 0–2 at 64 channels, blocks 3–6 at 128 (a width
    /// staircase with a skip projection before group 1), with `branches`.
    static func staircase(with branches: [EngramBranch] = []) -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        var narrow = arch.blockGroups[0]
        narrow.count = 3
        narrow.channels = 64
        var wide = arch.blockGroups[0]
        wide.count = 4
        arch.blockGroups = [narrow, wide]
        arch.engram = branches.isEmpty ? nil : EngramConfiguration(branches: branches)
        return arch
    }
}
