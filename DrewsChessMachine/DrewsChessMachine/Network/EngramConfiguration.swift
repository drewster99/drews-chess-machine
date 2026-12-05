//
//  EngramConfiguration.swift
//  DrewsChessMachine
//
//  The Engram memory branches of a network (`NetworkArchitecture.engram`,
//  format v13; plan `documentation/plans-active/ENGRAM_MEMORY_PLAN.md`).
//
//  Per board square, a pattern key (the branch's feature set) is hashed into
//  one row of each of several learned tables (the hash heads); the rows are
//  joined, projected to the trunk's channels by a 1×1 value projection, gated
//  by the trunk's own state, and added to the trunk at the branch's insertion
//  point. Everything that decides the graph and the rows a position reads is
//  stored here, with the model, so every loader rebuilds the same network
//  from the file alone — including the hash seed, because a model's init seed
//  is not always recorded (branches, derives, copies) and networks built to
//  receive loaded weights never see one. An architecture file (a preset, an
//  `--architecture` JSON) may leave a branch's seed out (`EngramHashSeed`);
//  the path that creates a model from it derives the seed from the model's
//  init seed, so every model file states it (phase 6a).
//
//  Strictness: every token field is decoded through `decodeToken`, so a value
//  this build does not know (a feature set, algorithm or placement added by a
//  later build, or a typo) is a decode error naming the field and the values
//  this build supports — never a silent default. Each token enum lists only
//  what is built, so the decode is the one gate for "is this supported";
//  `NetworkArchitecture.validate()` checks the numbers and the topology
//  (`validateEngram`).
//

import Foundation

// MARK: - Configuration

/// The Engram branches of one network: at least one (`validate()`); an
/// architecture without Engram has `NetworkArchitecture.engram == nil`, never
/// an empty list.
struct EngramConfiguration: Codable, Hashable, Sendable {
    var branches: [EngramBranch]

    init(branches: [EngramBranch]) {
        self.branches = branches
    }

    enum CodingKeys: String, CodingKey {
        case branches
    }

    /// Decodes under `EngramHashSeedRule.stated` (a model file's rule).
    init(from decoder: Decoder) throws {
        try self.init(from: decoder, hashSeeds: .stated)
    }

    /// Decodes the branches under `hashSeeds`: whether a branch may leave its
    /// hash seed out (an architecture file) or must state it (a model file).
    init(from decoder: Decoder, hashSeeds: EngramHashSeedRule) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        var list = try c.nestedUnkeyedContainer(forKey: .branches)
        var decoded: [EngramBranch] = []
        while !list.isAtEnd {
            decoded.append(try EngramBranch(from: try list.superDecoder(), hashSeeds: hashSeeds))
        }
        branches = decoded
    }

    /// Encodes under `EngramHashSeedRule.stated`: a seed still to be derived
    /// is refused, so no model file can carry one.
    func encode(to encoder: Encoder) throws {
        try encode(to: encoder, hashSeeds: .stated)
    }

    /// Encodes the branches; under `.mayDeriveFromInitSeed` a seed still to
    /// be derived is written by leaving the key out.
    func encode(to encoder: Encoder, hashSeeds: EngramHashSeedRule) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        var list = c.nestedUnkeyedContainer(forKey: .branches)
        for branch in branches {
            try branch.encode(to: list.superEncoder(), hashSeeds: hashSeeds)
        }
    }

    /// True when every branch states its hash seed — required of every
    /// architecture a network is built from or a model file is written with.
    var statesEveryHashSeed: Bool {
        branches.allSatisfy { branch in
            if case .stated = branch.hash.seed { return true }
            return false
        }
    }

    /// Decodes one string token of `Token`, or throws a decode error naming
    /// the key, the stated value and every value this build supports. The one
    /// strict token reader of the Engram configuration.
    static func decodeToken<Token, Key>(
        _ type: Token.Type, forKey key: Key, in container: KeyedDecodingContainer<Key>
    ) throws -> Token where Token: RawRepresentable & CaseIterable, Token.RawValue == String, Key: CodingKey {
        let text = try container.decode(String.self, forKey: key)
        guard let token = Token(rawValue: text) else {
            throw DecodingError.dataCorruptedError(
                forKey: key, in: container,
                debugDescription: "Engram field '\(key.stringValue)' is '\(text)', which this build does not support; "
                    + "supported: \(Token.allCases.map(\.rawValue).joined(separator: ", "))")
        }
        return token
    }
}

// MARK: - Tokens

/// The pattern each square's key is built from. Only what is built is listed
/// (see the file header); every key is defined in `EngramFeatureVariant`.
enum EngramBranchFeatureSet: String, CaseIterable, Sendable, Hashable {
    /// The 3×3 patch around the square plus the square itself: the 41-bit key
    /// `patch | square << 35` (`EngramFeatureVariant.patch3x3Square`).
    case patch3x3Square = "patch3x3_square"

    /// The fewest distinct keys any one position gives a head: for
    /// `patch3x3_square` the square number is part of every key, so the 64
    /// squares' keys always differ. The `engram_index_anomaly` health rule's
    /// floor: a window that touched far fewer distinct rows than this can
    /// only come from an indexing or hashing defect.
    var distinctKeysPerPosition: Int {
        switch self {
        case .patch3x3Square: return 64
        }
    }
}

/// Where in the block a branch's output is added (plan R2). Only the
/// placement that is built is listed.
enum EngramPlacement: String, CaseIterable, Sendable, Hashable {
    /// After the block's output norm (for a block without one, after the
    /// residual merge): the trunk stream the next block reads.
    case afterOutputNorm = "after_output_norm"
}

/// How a square's key becomes one row index per head.
enum EngramHashAlgorithm: String, CaseIterable, Sendable, Hashable {
    /// SplitMix64 of the key XOR a per-word seed, sliced into consecutive bit
    /// fields (`EngramHashLayout`). Needs power-of-two row counts.
    case splitmix64BitSlice = "splitmix64_bit_slice"

    /// The largest row count a head may have under this algorithm: MPSGraph
    /// gathers with Int32 indices, so a bit-sliced row index has at most 31
    /// bits.
    var maximumRows: Int {
        switch self {
        case .splitmix64BitSlice: return 1 << 31
        }
    }

    /// The smallest row count: one row bit.
    var minimumRows: Int {
        switch self {
        case .splitmix64BitSlice: return 2
        }
    }

    /// Whether `rows` is a row count this algorithm can index: a power of two
    /// from `minimumRows` to `maximumRows` for bit slicing.
    func supports(rows: Int) -> Bool {
        switch self {
        case .splitmix64BitSlice:
            return rows >= minimumRows && rows <= maximumRows && rows & (rows - 1) == 0
        }
    }
}

/// Initial value of the value projection `<name>.value.weight` (a 1×1 conv
/// Σwidth → trunk channels).
///
/// JSON: the strings `"zero"` and `"standard"` (unchanged since format v13
/// first shipped, so every existing file reads as before), or
/// `{"style": "normal", "std": s}`. The object form is deliberate: a build
/// that knows only the two strings fails to decode an object, so an older
/// build refuses a file using `normal` instead of misreading it.
enum EngramValueInit: Hashable, Sendable {
    /// All zeros: the network starts computing exactly what the same network
    /// without the branch computes (owner decision E3/E4).
    case zero
    /// He-normal, like every other convolution.
    case standard
    /// Normal with standard deviation `std`, drawn from the init seed by the
    /// tensor's name like every other draw
    /// (`WeightInitScheme.engramValueNormalStoredValues`): a small std
    /// (0.01–0.02, owner request 2026-12-05) starts the memory almost silent
    /// while giving the tables a gradient from the first step, which a zero
    /// projection does not (R3).
    case normal(std: Float)

    /// The string forms.
    enum Token: String, CaseIterable, Sendable {
        case zero
        case standard
    }

    /// The object form's `style`.
    enum Style: String, CaseIterable, Sendable {
        case normal
    }

    enum CodingKeys: String, CodingKey {
        case style
        case std
    }

    /// Summaries and log lines: `zero`, `standard`, `normal(std=<s>)`.
    var logToken: String {
        switch self {
        case .zero: return Token.zero.rawValue
        case .standard: return Token.standard.rawValue
        case .normal(let std): return "normal(std=\(std))"
        }
    }
}

extension EngramValueInit: Codable {
    init(from decoder: Decoder) throws {
        let single = try decoder.singleValueContainer()
        let text: String?
        do {
            text = try single.decode(String.self)
        } catch DecodingError.typeMismatch {
            text = nil
        }
        if let text {
            guard let token = Token(rawValue: text) else {
                throw DecodingError.dataCorruptedError(
                    in: single,
                    debugDescription: "Engram value_init '\(text)' is not one this build supports; supported: "
                        + Token.allCases.map(\.rawValue).joined(separator: ", ")
                        + ", or {\"style\": \"normal\", \"std\": s}")
            }
            switch token {
            case .zero: self = .zero
            case .standard: self = .standard
            }
            return
        }
        let c = try decoder.container(keyedBy: CodingKeys.self)
        switch try EngramConfiguration.decodeToken(Style.self, forKey: .style, in: c) {
        case .normal:
            self = .normal(std: try c.decode(Float.self, forKey: .std))
        }
    }

    func encode(to encoder: Encoder) throws {
        switch self {
        case .zero:
            var single = encoder.singleValueContainer()
            try single.encode(Token.zero.rawValue)
        case .standard:
            var single = encoder.singleValueContainer()
            try single.encode(Token.standard.rawValue)
        case .normal(let std):
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(Style.normal.rawValue, forKey: .style)
            try c.encode(std, forKey: .std)
        }
    }
}

/// Initial value of the key projection `<name>.key.weight`.
enum EngramKeyInit: String, CaseIterable, Sendable, Hashable {
    /// He-normal, like every other convolution.
    case standard
}

/// How the branch's value is gated before it is added to the trunk.
enum EngramGate: String, CaseIterable, Sendable, Hashable {
    /// Per square, α = sigmoid(RMSNorm(h)·RMSNorm(k) / √C) with h the trunk's
    /// C numbers at the square and k the key projection (the paper's Eq. 4).
    /// Builds the key projection.
    case keyValueDot = "key_value_dot"
    /// α = 1: the value is added as is. No key projection.
    case none

    /// Whether the gate reads a key projection (`<name>.key.weight` exists).
    var hasKeyProjection: Bool {
        switch self {
        case .keyValueDot: return true
        case .none: return false
        }
    }
}

/// The data type of the table variables in the graph. On disk every tensor is
/// fp32 whatever this says.
enum EngramStorage: String, CaseIterable, Sendable, Hashable {
    /// The model's compute dtype (bf16 for a bf16 model, owner decision E5).
    case modelComputeDtype = "model_compute_dtype"
    /// Always fp32. Allowed, but MPSGraph's fp32 gather gradient is not
    /// bit-repeatable (plan R1 result), so training steps with fp32 tables
    /// are not repeatable either.
    case fp32

    /// The tables' data type in the graph of a model of `computeDataType`.
    func tableDataType(modelComputeDataType computeDataType: ComputeDataType) -> ComputeDataType {
        switch self {
        case .fp32: return .float32
        case .modelComputeDtype: return computeDataType
        }
    }

    /// Bytes per table element in the graph of a model of `computeDataType`.
    func bytesPerTableElement(modelComputeDataType computeDataType: ComputeDataType) -> Int {
        switch tableDataType(modelComputeDataType: computeDataType) {
        case .float32: return MemoryLayout<Float>.size
        case .bFloat16, .float16: return MemoryLayout<UInt16>.size
        }
    }
}

// MARK: - Insertion

/// Where a branch's output joins the trunk.
enum EngramInsertion: Codable, Hashable, Sendable, CustomStringConvertible {
    /// After the stem (its BN and, for a post-activation first block, its
    /// activation): the stream block 0 reads.
    case afterStem
    /// After expanded block `index` (0-based into `expandedBlocks`), before
    /// the next block reads it.
    case afterBlock(index: Int)

    /// The JSON `point` token.
    enum Point: String, CaseIterable, Sendable {
        case afterStem = "after_stem"
        case afterBlock = "after_block"
    }

    enum CodingKeys: String, CodingKey {
        case point
        case blockIndex = "block_index"
    }

    /// `after_stem` or `after_block <index>`, as summaries and errors write it.
    var description: String {
        switch self {
        case .afterStem: return Point.afterStem.rawValue
        case .afterBlock(let index): return "\(Point.afterBlock.rawValue) \(index)"
        }
    }

    /// `{"point": "after_stem"}` or `{"point": "after_block", "block_index": k}`.
    /// `block_index` is required with `after_block` and refused with
    /// `after_stem`, where it would mean nothing.
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        switch try EngramConfiguration.decodeToken(Point.self, forKey: .point, in: c) {
        case .afterStem:
            guard !c.contains(.blockIndex) else {
                throw DecodingError.dataCorruptedError(
                    forKey: .blockIndex, in: c,
                    debugDescription: "Engram insertion '\(Point.afterStem.rawValue)' takes no "
                        + "'\(CodingKeys.blockIndex.rawValue)'")
            }
            self = .afterStem
        case .afterBlock:
            self = .afterBlock(index: try c.decode(Int.self, forKey: .blockIndex))
        }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .afterStem:
            try c.encode(Point.afterStem.rawValue, forKey: .point)
        case .afterBlock(let index):
            try c.encode(Point.afterBlock.rawValue, forKey: .point)
            try c.encode(index, forKey: .blockIndex)
        }
    }
}

// MARK: - Table init

/// Initial value of every table of a branch.
enum EngramTableInit: Hashable, Sendable {
    /// Normal with standard deviation `std` (owner decision E2: 1/√width, so a
    /// row starts at about unit length), drawn per table from the init seed
    /// like every other tensor (`WeightInitScheme.engramTableStoredValues`).
    case normal(std: Float)
    /// All zeros. A zero table gets no gradient until the value projection
    /// moves, and with a zero value projection nothing moves.
    case zero

    /// The JSON `style` token.
    enum Style: String, CaseIterable, Sendable {
        case normal
        case zero
    }

    enum CodingKeys: String, CodingKey {
        case style
        case std
    }
}

extension EngramTableInit: Codable {
    /// `{"style": "normal", "std": s}` or `{"style": "zero"}`. `std` is
    /// required with `normal` and refused with `zero`, which has none.
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        switch try EngramConfiguration.decodeToken(Style.self, forKey: .style, in: c) {
        case .normal:
            self = .normal(std: try c.decode(Float.self, forKey: .std))
        case .zero:
            guard !c.contains(.std) else {
                throw DecodingError.dataCorruptedError(
                    forKey: .std, in: c,
                    debugDescription: "Engram table_init style '\(Style.zero.rawValue)' takes no "
                        + "'\(CodingKeys.std.rawValue)'")
            }
            self = .zero
        }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .normal(let std):
            try c.encode(Style.normal.rawValue, forKey: .style)
            try c.encode(std, forKey: .std)
        case .zero:
            try c.encode(Style.zero.rawValue, forKey: .style)
        }
    }
}

// MARK: - Hash

/// One hash head: a table of `rows` rows of `width` numbers.
struct EngramHead: Codable, Hashable, Sendable {
    var rows: Int
    var width: Int

    enum CodingKeys: String, CodingKey {
        case rows
        case width
    }

    init(rows: Int, width: Int) {
        self.rows = rows
        self.width = width
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        rows = try c.decode(Int.self, forKey: .rows)
        width = try c.decode(Int.self, forKey: .width)
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(rows, forKey: .rows)
        try c.encode(width, forKey: .width)
    }
}

/// Whether an architecture's carrier may leave an Engram branch's hash seed
/// out (TRIAGE P5#1, Engram plan phase 6a).
enum EngramHashSeedRule: Sendable, Equatable {
    /// Every branch states its seed: model files (safetensors headers, legacy
    /// files, session manifests) and every carrier that is not an
    /// architecture file. A missing seed is a decode error, and a seed still
    /// to be derived cannot be encoded.
    case stated
    /// An architecture file (a saved preset, an `--architecture` JSON,
    /// `architecture.json`): a branch may leave its seed out, and a path that
    /// creates a model from the file derives it from the model's init seed
    /// (`NetworkArchitecture.resolvingEngramHashSeeds(initSeed:)`).
    case mayDeriveFromInitSeed
}

/// A branch's hash seed as its architecture states it.
///
/// `derivedFromModelInitSeed` exists only between reading an architecture
/// file that left the seed out and the creation path that resolves it
/// (`--new-model`, Build Network, a graft, a fresh corpus-replay or
/// train-vs-UCI run): no network is built from it (`ChessNetwork` refuses it,
/// as `EngramBranchHasher` does), and no model file is written with it (the
/// `.stated` encoding refuses it).
enum EngramHashSeed: Hashable, Sendable, CustomStringConvertible {
    /// The seed the architecture states. `0` is a stated choice — the
    /// unseeded layout of the frequency analysis (`EngramRowHash`) — never
    /// read as "missing".
    case stated(UInt64)
    /// Left out of an architecture file: the model's creation fills in
    /// `EngramBranchHasher.branchSeed(initSeed:branchName:)`.
    case derivedFromModelInitSeed

    /// The stated seed as logs and summaries print it (the decimal number),
    /// or `from-init-seed` before resolution.
    var description: String {
        switch self {
        case .stated(let seed): return String(seed)
        case .derivedFromModelInitSeed: return "from-init-seed"
        }
    }
}

/// How a branch's keys become row indices: the algorithm, its seed, and the
/// heads in order.
struct EngramHash: Codable, Hashable, Sendable {
    var algorithm: EngramHashAlgorithm
    /// Lives in the architecture, so every loader hashes the same way from
    /// the file alone. In JSON a decimal string, like every 64-bit seed the
    /// app writes (JSON numbers lose integers above 2⁵³).
    ///
    /// A model file always states it (`EngramHashSeedRule.stated`). An
    /// architecture file may leave it out; the path that creates a model
    /// from that file fills it in from the model's init seed before building
    /// (`NetworkArchitecture.resolvingEngramHashSeeds(initSeed:)`), so the
    /// model file states it. A stated seed — 0 included — always wins.
    var seed: EngramHashSeed
    var heads: [EngramHead]

    enum CodingKeys: String, CodingKey {
        case algorithm
        case seed
        case heads
    }

    /// A hash with a stated seed.
    init(algorithm: EngramHashAlgorithm, seed: UInt64, heads: [EngramHead]) {
        self.init(algorithm: algorithm, seed: .stated(seed), heads: heads)
    }

    init(algorithm: EngramHashAlgorithm, seed: EngramHashSeed, heads: [EngramHead]) {
        self.algorithm = algorithm
        self.seed = seed
        self.heads = heads
    }

    /// Decodes under `EngramHashSeedRule.stated` (a model file's rule).
    init(from decoder: Decoder) throws {
        try self.init(from: decoder, hashSeeds: .stated)
    }

    /// A missing `seed` is `derivedFromModelInitSeed` under
    /// `.mayDeriveFromInitSeed` and a decode error under `.stated`. A stated
    /// `null` is refused under both: a file leaves the seed out by omitting
    /// the key, so a null can only be a mistake.
    init(from decoder: Decoder, hashSeeds: EngramHashSeedRule) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        algorithm = try EngramConfiguration.decodeToken(EngramHashAlgorithm.self, forKey: .algorithm, in: c)
        if !c.contains(.seed), hashSeeds == .mayDeriveFromInitSeed {
            seed = .derivedFromModelInitSeed
        } else {
            let seedText: String
            do {
                seedText = try c.decode(String.self, forKey: .seed)
            } catch DecodingError.typeMismatch {
                throw DecodingError.dataCorruptedError(
                    forKey: .seed, in: c,
                    debugDescription: "Engram hash seed must be a decimal string (a JSON number loses integers above 2^53)")
            } catch DecodingError.valueNotFound {
                throw DecodingError.dataCorruptedError(
                    forKey: .seed, in: c,
                    debugDescription: "Engram hash seed is null; an architecture file leaves it out by omitting the key, "
                        + "and a model file must state it")
            }
            guard let parsed = UInt64(strictDecimal: seedText) else {
                throw DecodingError.dataCorruptedError(
                    forKey: .seed, in: c, debugDescription: "Engram hash seed '\(seedText)' is not a decimal UInt64")
            }
            seed = .stated(parsed)
        }
        heads = try c.decode([EngramHead].self, forKey: .heads)
    }

    func encode(to encoder: Encoder) throws {
        try encode(to: encoder, hashSeeds: .stated)
    }

    /// Under `.stated` a seed still to be derived is an encoding error: a
    /// model file (or any carrier but an architecture file) never leaves it
    /// out. Under `.mayDeriveFromInitSeed` it is written by omitting the key.
    func encode(to encoder: Encoder, hashSeeds: EngramHashSeedRule) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(algorithm.rawValue, forKey: .algorithm)
        switch (seed, hashSeeds) {
        case (.stated(let value), _):
            try c.encode(String(value), forKey: .seed)
        case (.derivedFromModelInitSeed, .mayDeriveFromInitSeed):
            break
        case (.derivedFromModelInitSeed, .stated):
            throw EncodingError.invalidValue(seed, EncodingError.Context(
                codingPath: c.codingPath + [CodingKeys.seed],
                debugDescription: "an Engram hash seed still to be derived from the model's init seed cannot be written "
                    + "here; resolve it first (NetworkArchitecture.resolvingEngramHashSeeds(initSeed:))"))
        }
        try c.encode(heads, forKey: .heads)
    }

    /// The heads' bit fields in the hash words (`EngramHashLayout`).
    func layout() throws -> EngramHashLayout {
        try EngramHashLayout(rowCounts: heads.map(\.rows))
    }
}

// MARK: - Branch

/// One Engram branch. Its tensors (`NetworkArchitecture.weightTensorPlan()`)
/// are named from `name`: `<name>.table<h>.weight` per head,
/// `<name>.value.weight`, and `<name>.key.weight` when the gate reads a key.
struct EngramBranch: Codable, Hashable, Sendable {
    /// Tensor-name prefix: non-empty, `[a-z0-9_]`, unique, not a prefix the
    /// rest of the plan uses (`reservedNames`).
    var name: String
    var featureSet: EngramBranchFeatureSet
    var insertion: EngramInsertion
    var placement: EngramPlacement
    var hash: EngramHash
    var tableInit: EngramTableInit
    var valueInit: EngramValueInit
    var keyInit: EngramKeyInit
    var gate: EngramGate
    var storage: EngramStorage

    /// Top-level names the rest of the weight plan (and the trainer file's
    /// `opt.<tensor>.velocity` entries) already use; a branch named one of
    /// them would put its tensors in that family.
    static let reservedNames: Set<String> = ["stem", "blocks", "tower_final_bn", "feature_skip", "policy", "value", "opt"]

    enum CodingKeys: String, CodingKey {
        case name
        case featureSet = "feature_set"
        case insertion
        case placement
        case hash
        case tableInit = "table_init"
        case valueInit = "value_init"
        case keyInit = "key_init"
        case gate
        case storage
    }

    init(name: String, featureSet: EngramBranchFeatureSet, insertion: EngramInsertion, placement: EngramPlacement,
         hash: EngramHash, tableInit: EngramTableInit, valueInit: EngramValueInit, keyInit: EngramKeyInit,
         gate: EngramGate, storage: EngramStorage) {
        self.name = name
        self.featureSet = featureSet
        self.insertion = insertion
        self.placement = placement
        self.hash = hash
        self.tableInit = tableInit
        self.valueInit = valueInit
        self.keyInit = keyInit
        self.gate = gate
        self.storage = storage
    }

    init(from decoder: Decoder) throws {
        try self.init(from: decoder, hashSeeds: .stated)
    }

    init(from decoder: Decoder, hashSeeds: EngramHashSeedRule) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        name = try c.decode(String.self, forKey: .name)
        featureSet = try EngramConfiguration.decodeToken(EngramBranchFeatureSet.self, forKey: .featureSet, in: c)
        insertion = try c.decode(EngramInsertion.self, forKey: .insertion)
        placement = try EngramConfiguration.decodeToken(EngramPlacement.self, forKey: .placement, in: c)
        hash = try EngramHash(from: try c.superDecoder(forKey: .hash), hashSeeds: hashSeeds)
        tableInit = try c.decode(EngramTableInit.self, forKey: .tableInit)
        valueInit = try c.decode(EngramValueInit.self, forKey: .valueInit)
        keyInit = try EngramConfiguration.decodeToken(EngramKeyInit.self, forKey: .keyInit, in: c)
        gate = try EngramConfiguration.decodeToken(EngramGate.self, forKey: .gate, in: c)
        storage = try EngramConfiguration.decodeToken(EngramStorage.self, forKey: .storage, in: c)
    }

    func encode(to encoder: Encoder) throws {
        try encode(to: encoder, hashSeeds: .stated)
    }

    func encode(to encoder: Encoder, hashSeeds: EngramHashSeedRule) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(name, forKey: .name)
        try c.encode(featureSet.rawValue, forKey: .featureSet)
        try c.encode(insertion, forKey: .insertion)
        try c.encode(placement.rawValue, forKey: .placement)
        try hash.encode(to: c.superEncoder(forKey: .hash), hashSeeds: hashSeeds)
        try c.encode(tableInit, forKey: .tableInit)
        try c.encode(valueInit, forKey: .valueInit)
        try c.encode(keyInit.rawValue, forKey: .keyInit)
        try c.encode(gate.rawValue, forKey: .gate)
        try c.encode(storage.rawValue, forKey: .storage)
    }

    /// Whether `name` is a well-formed branch name: non-empty, only `a`–`z`,
    /// `0`–`9` and `_`.
    static func isWellFormedName(_ name: String) -> Bool {
        !name.isEmpty && name.unicodeScalars.allSatisfy { scalar in
            lowercaseLetters.contains(scalar) || digits.contains(scalar) || scalar == "_"
        }
    }

    private static let lowercaseLetters: ClosedRange<Unicode.Scalar> = "a"..."z"
    private static let digits: ClosedRange<Unicode.Scalar> = "0"..."9"

    // Tensor names — the one definition shared by the weight plan, the
    // parameter count's consumers and (from phase 3) the graph builder.

    func tableTensorName(head: Int) -> String { "\(name).table\(head).weight" }
    var valueTensorName: String { "\(name).value.weight" }
    var keyTensorName: String { "\(name).key.weight" }
}
