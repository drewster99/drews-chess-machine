//
//  ModelInitSeedChoice.swift
//  DrewsChessMachine
//
//  How a path that creates a model with fresh weights — `--new-model`, GUI
//  Build Network, a graft (`--derive-model --graft-to`) — chooses its init
//  seed (Engram plan, owner decision E11 / R7).
//
//  Every such path derives the init seed from a run seed the way a fresh
//  corpus-replay or train-vs-UCI run always has:
//  `DCMRandomStreams(masterSeed:).freshModelInitSeed`
//  (= `childSeed(master, "init")`). The run seed comes from the one resolver,
//  `RunRandomSeed.resolve` (`--seed`, else the configured `random_seed_mode`
//  / `random_seed`; mode 0 draws one and logs it), so one seed reproduces a
//  model and the runs trained from it. An explicit init seed (`--init-seed`,
//  the Build New Model screen's init-seed field) stays as an override: it
//  names the model's init seed directly and is logged and recorded as such.
//
//  Before E11 these paths drew the init seed straight from the system; a
//  drawn init seed is no longer produced (an unseeded run seed is drawn
//  instead, and recorded with the derivation).
//

import Foundation

/// How a fresh model's init seed was chosen, recorded beside the seed in the
/// lineage record (`rng.init_seed_source`, schema 7).
enum ModelInitSeedSource: Equatable, Sendable, Codable {
    /// `childSeed(masterSeed, "init")` of a run seed (`freshModelInitSeed`
    /// under `streamDerivation`); `seedOrigin` is how the run seed was chosen
    /// (the settings, `--seed`, or drawn under `random_seed_mode` = 0).
    case runSeed(masterSeed: UInt64, seedOrigin: LineageRecord.RunStreams.SeedOrigin, streamDerivation: String)
    /// Named directly: `--init-seed`, or the Build New Model init-seed field.
    case entered

    private enum Kind: String, Codable {
        case runSeed = "run_seed"
        case entered
    }

    private enum CodingKeys: String, CodingKey, CaseIterable {
        case kind
        case masterSeed = "master_seed"
        case seedOrigin = "seed_origin"
        case streamDerivation = "stream_derivation"
    }

    /// Any key, so a key the kind does not carry is named and refused.
    private struct AnyKey: CodingKey {
        let stringValue: String
        var intValue: Int? { nil }
        init(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) { nil }
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try c.decode(Kind.self, forKey: .kind)
        let allowed: Set<String>
        switch kind {
        case .runSeed:
            let seedText = try c.decode(String.self, forKey: .masterSeed)
            guard let masterSeed = UInt64(strictDecimal: seedText) else {
                throw DecodingError.dataCorruptedError(
                    forKey: .masterSeed, in: c, debugDescription: "master_seed '\(seedText)' is not a decimal UInt64")
            }
            let derivation = try c.decode(String.self, forKey: .streamDerivation)
            guard !derivation.isEmpty else {
                throw DecodingError.dataCorruptedError(forKey: .streamDerivation, in: c,
                                                       debugDescription: "stream_derivation is empty")
            }
            self = .runSeed(masterSeed: masterSeed,
                            seedOrigin: try c.decode(LineageRecord.RunStreams.SeedOrigin.self, forKey: .seedOrigin),
                            streamDerivation: derivation)
            allowed = Set(CodingKeys.allCases.map(\.stringValue))
        case .entered:
            self = .entered
            allowed = [CodingKeys.kind.stringValue]
        }
        let all = try decoder.container(keyedBy: AnyKey.self)
        if let extra = all.allKeys.first(where: { !allowed.contains($0.stringValue) }) {
            throw DecodingError.dataCorruptedError(
                forKey: extra, in: all,
                debugDescription: "init_seed_source of kind '\(kind.rawValue)' does not carry '\(extra.stringValue)'")
        }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case let .runSeed(masterSeed, seedOrigin, streamDerivation):
            try c.encode(Kind.runSeed, forKey: .kind)
            // A decimal string: a UInt64 above 2^53 does not survive a JSON
            // number in every reader.
            try c.encode(String(masterSeed), forKey: .masterSeed)
            try c.encode(seedOrigin, forKey: .seedOrigin)
            try c.encode(streamDerivation, forKey: .streamDerivation)
        case .entered:
            try c.encode(Kind.entered, forKey: .kind)
        }
    }
}

/// A creation path's init seed and how it was chosen. Made only by
/// `derived(from:)` and `entered(_:)`, so the seed and its source cannot
/// disagree.
struct ModelInitSeedChoice: Equatable, Sendable {
    let initSeed: UInt64
    let source: ModelInitSeedSource
    /// The run seed the init seed derives from; nil for an entered seed.
    let runSeed: RunRandomSeed?

    private init(initSeed: UInt64, source: ModelInitSeedSource, runSeed: RunRandomSeed?) {
        self.initSeed = initSeed
        self.source = source
        self.runSeed = runSeed
    }

    /// The init seed a fresh model of a run on `runSeed` gets — the one
    /// derivation corpus replay, train-vs-UCI, `--new-model`, Build Network
    /// and a graft share.
    static func derived(from runSeed: RunRandomSeed) -> ModelInitSeedChoice {
        ModelInitSeedChoice(
            initSeed: runSeed.streams.freshModelInitSeed,
            source: .runSeed(masterSeed: runSeed.masterSeed, seedOrigin: runSeed.recordedOrigin,
                             streamDerivation: DCMRandomStreams.derivationVersion),
            runSeed: runSeed)
    }

    /// An init seed named directly (`--init-seed`, the Build New Model field).
    static func entered(_ initSeed: UInt64) -> ModelInitSeedChoice {
        ModelInitSeedChoice(initSeed: initSeed, source: .entered, runSeed: nil)
    }

    /// The entered seed when there is one, else the init seed derived from the
    /// run seed `resolveRunSeed` returns. The run seed is resolved only when it
    /// is used, so an entered seed draws nothing. The command line refuses
    /// `--seed` together with `--init-seed` before this (`ModelInitSeedArguments`);
    /// the GUI's entered field overrides the process's `--seed` on purpose (it
    /// is the more specific request).
    static func resolve(entered: UInt64?, resolveRunSeed: () -> RunRandomSeed) -> ModelInitSeedChoice {
        if let entered {
            return .entered(entered)
        }
        return .derived(from: resolveRunSeed())
    }

    /// The init record of a model built as a calibrated inference network
    /// (`ChessMPSNetwork(.randomWeights)`: GUI Build Network, `--new-model`)
    /// in `architecture`'s precision: its BN running statistics come from the
    /// warmup calibration this build runs.
    func calibratedBuildInitRecord(architecture: NetworkArchitecture) -> ModelInitRecord {
        initRecord(computeDataType: architecture.computeDataType,
                   runningStatisticsStart: .calibratedWarmupOfThisBuild)
    }

    /// How a fresh trainer starts (`ChessTrainer` built `.seeded` under this
    /// init seed) and the init record its files carry: running statistics at
    /// the builder's mean 0 / variance 1, in `architecture`'s precision. The
    /// one function both CLI runners (a fresh corpus-replay or train-vs-UCI
    /// run, whose files hold the trainer's weights) take both from, so the
    /// recorded start cannot drift from the trainer actually built.
    func freshTrainerStart(architecture: NetworkArchitecture) -> FreshTrainerStart {
        FreshTrainerStart(weightInitialization: .seeded(initSeed: initSeed),
                          initRecord: initRecord(computeDataType: architecture.computeDataType,
                                                 runningStatisticsStart: .unit))
    }

    /// A fresh trainer's weight initialization and its init record
    /// (`freshTrainerStart(architecture:)`).
    struct FreshTrainerStart: Equatable, Sendable {
        let weightInitialization: WeightInitialization
        let initRecord: ModelInitRecord
    }

    /// The init record with the start facts the creation path knows and the
    /// seed cannot (lineage schema 8): the precision it builds the model in
    /// and how that build starts the BN running statistics. Reached only
    /// through the two builds above, so a path states its facts by naming
    /// the build it runs.
    private func initRecord(computeDataType: ComputeDataType,
                            runningStatisticsStart: RunningStatisticsStart) -> ModelInitRecord {
        ModelInitRecord(initSeed: initSeed, scheme: WeightInitScheme.current, seedSource: .recorded(source),
                        runningStatisticsStart: .recorded(runningStatisticsStart),
                        computeDataType: .recorded(computeDataType))
    }

    /// `init_seed=… (<how>) init_scheme=…` for the creation path's log line.
    var logText: String {
        let how: String
        if let runSeed {
            how = "from run seed: \(runSeed.provenanceFields)"
        } else {
            how = "entered"
        }
        return "init_seed=\(initSeed) (\(how)) init_scheme=\(WeightInitScheme.current)"
    }

    /// What happened to the configured seed settings, logged before the
    /// creation path's own line (`RunRandomSeed.parameterNotes`); none for an
    /// entered seed, which does not read them.
    var parameterNotes: [String] {
        runSeed?.parameterNotes ?? []
    }
}

/// The seed flags a command-line creation path (`--new-model`, a graft) was
/// given: `--seed <u64>` (the run seed the init seed derives from),
/// `--init-seed <u64>` (the init seed itself), or neither (the configured run
/// seed). Both together are refused: one would silently win over the other.
enum ModelInitSeedArguments: Equatable, Sendable {
    /// Derive from the run seed; `commandLineSeed` is `--seed` when given.
    case fromRunSeed(commandLineSeed: UInt64?)
    /// `--init-seed`.
    case initSeed(UInt64)

    enum ParseError: Error, Equatable, CustomStringConvertible {
        case seedAndInitSeedTogether
        case notADecimalUInt64(flag: String, text: String)

        var description: String {
            switch self {
            case .seedAndInitSeedTogether:
                return "--seed and --init-seed cannot be given together: --seed derives the init seed "
                    + "(childSeed(seed, \"init\")), --init-seed names it directly"
            case let .notADecimalUInt64(flag, text):
                return "\(flag) '\(text)' is not a decimal UInt64"
            }
        }
    }

    /// Parses the two flags' values (nil = flag absent), digits only
    /// (`UInt64(strictDecimal:)`, the one seed parser).
    static func parse(seedText: String?, initSeedText: String?) throws(ParseError) -> ModelInitSeedArguments {
        switch (seedText, initSeedText) {
        case (.some, .some):
            throw ParseError.seedAndInitSeedTogether
        case (nil, let initSeedText?):
            guard let seed = UInt64(strictDecimal: initSeedText) else {
                throw ParseError.notADecimalUInt64(flag: "--init-seed", text: initSeedText)
            }
            return .initSeed(seed)
        case (let seedText?, nil):
            guard let seed = UInt64(strictDecimal: seedText) else {
                throw ParseError.notADecimalUInt64(flag: "--seed", text: seedText)
            }
            return .fromRunSeed(commandLineSeed: seed)
        case (nil, nil):
            return .fromRunSeed(commandLineSeed: nil)
        }
    }

    /// The init seed these arguments choose; `resolveRunSeed` resolves the
    /// run seed from `--seed` and the settings (only called when needed).
    func choice(resolveRunSeed: (_ commandLineSeed: UInt64?) -> RunRandomSeed) -> ModelInitSeedChoice {
        switch self {
        case .initSeed(let seed):
            return .entered(seed)
        case .fromRunSeed(let commandLineSeed):
            return .derived(from: resolveRunSeed(commandLineSeed))
        }
    }
}
