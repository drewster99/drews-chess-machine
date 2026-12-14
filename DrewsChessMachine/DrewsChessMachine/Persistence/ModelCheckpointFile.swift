import CryptoKit
import Foundation

// MARK: - Errors

enum ModelCheckpointError: LocalizedError {
    case fileTooShort
    case magicMismatch
    case unsupportedVersion(UInt32)
    case archMismatch(expected: UInt32, got: UInt32)
    case archNotLegacyEncodable(archHash: UInt32)
    /// The architecture's policy tail is not the tail of the preset its
    /// legacy hash rebuilds on read.
    case policyTailNotLegacyEncodable(policyTailPrecision: PolicyTailPrecisionSetting, presetPolicyTailPrecision: PolicyTailPrecisionSetting)
    /// The architecture matches a legacy preset's shape hash but is not that
    /// preset (an Engram branch, an init option, an activation…), so the
    /// `.dcmmodel` reader, which rebuilds the preset, would load another
    /// network.
    case architectureNotLegacyPreset(preset: String)
    case tensorCountMismatch(expected: Int, got: Int)
    case tensorIndexMismatch(expected: Int, got: UInt32)
    case elementCountMismatch(tensorIndex: Int, expected: Int, got: Int)
    case implausibleTensorSize(tensorIndex: Int, elementCount: Int, maxAllowed: Int)
    case truncated
    case trailingBytesAfterPayload(remaining: Int)
    case hashMismatch
    case invalidJSON(Error)
    case invalidUTF8
    case encodingFailed(String)

    var errorDescription: String? {
        switch self {
        case .fileTooShort:
            return "File is shorter than the minimum valid .dcmmodel size"
        case .magicMismatch:
            return "Not a .dcmmodel file (magic bytes mismatch)"
        case .unsupportedVersion(let v):
            return "Unsupported .dcmmodel format version \(v)"
        case .archMismatch(let expected, let got):
            return "Architecture mismatch: file was saved with archHash 0x\(String(got, radix: 16)), current build expects 0x\(String(expected, radix: 16))"
        case .archNotLegacyEncodable(let archHash):
            return "This architecture (archHash 0x\(String(archHash, radix: 16))) has no legacy .dcmmodel hash and could not be read back from a .dcmmodel file — save it as .safetensors (which carries the full embedded config) instead."
        case .policyTailNotLegacyEncodable(let tail, let presetTail):
            return "This architecture's policy tail precision is \(tail.rawValue), but a .dcmmodel file reads back as its "
                + "preset, whose tail is \(presetTail.rawValue) — save it as .safetensors (which carries the full embedded config) instead."
        case .architectureNotLegacyPreset(let preset):
            return "This architecture shares the legacy preset \(preset)'s shape hash but differs from it, and a .dcmmodel "
                + "file reads back as that preset — save it as .safetensors (which carries the full embedded config) instead."
        case .tensorCountMismatch(let expected, let got):
            return "Tensor count mismatch: file has \(got) tensors, current build expects \(expected)"
        case .tensorIndexMismatch(let expected, let got):
            return "Tensor index mismatch at position \(expected) (file says \(got))"
        case .elementCountMismatch(let i, let expected, let got):
            return "Tensor \(i) element count mismatch: expected \(expected), got \(got)"
        case .implausibleTensorSize(let i, let elementCount, let maxAllowed):
            return "Tensor \(i) reports \(elementCount) elements, exceeds sanity cap \(maxAllowed) — file is malformed or corrupted"
        case .truncated:
            return "File is truncated — ran out of bytes before the declared payload"
        case .trailingBytesAfterPayload(let remaining):
            return "\(remaining) trailing bytes after payload but before SHA — file is malformed"
        case .hashMismatch:
            return "Integrity check failed: SHA-256 hash at end of file does not match content"
        case .invalidJSON(let err):
            return "Invalid metadata JSON: \(err.localizedDescription)"
        case .invalidUTF8:
            return "Invalid UTF-8 in string field"
        case .encodingFailed(let detail):
            return "Encoding failed: \(detail)"
        }
    }
}

// MARK: - Metadata

/// How a freshly minted model's weights were drawn: the init seed and the
/// published scheme that turns it into values (`WeightInitScheme`). Together
/// they reproduce the mint's drawn tensors in the precision the model was
/// minted in. `seedSource` says how the seed was chosen
/// (`ModelInitSeedSource`: derived from a run seed, or entered); unrecorded
/// on a record written before lineage schema 7.
///
/// The two start facts lineage schema 8 adds (owner approval 2026-12-13,
/// `documentation/plans-active/LINEAGE_START_FACTS_PLAN.md`) are what the
/// seed and scheme alone do not determine:
/// - `runningStatisticsStart`: how the BN running statistics started. A GUI
///   build and `--new-model` calibrate them on a warmup game; a fresh
///   trainer starts them at mean 0, variance 1. Without it no analyzer can
///   give running statistics an init figure.
/// - `computeDataType`: the precision the weights were minted in. A bf16 or
///   fp16 build rounds its fp32 draw into its working variables and seeds
///   the fp32 masters from the rounded values, so the rounded values are the
///   model's real start and no unrounded copy ever exists. A model later
///   loaded as fp32 (Load as Float32) still started from the rounded values.
///
/// Both are unrecorded on a record written before schema 8, never guessed.
struct ModelInitRecord: Equatable, Sendable {
    let initSeed: UInt64
    let scheme: String
    let seedSource: LineageRecord.Recorded<ModelInitSeedSource>
    let runningStatisticsStart: LineageRecord.Recorded<RunningStatisticsStart>
    let computeDataType: LineageRecord.Recorded<ComputeDataType>

    init(initSeed: UInt64, scheme: String, seedSource: LineageRecord.Recorded<ModelInitSeedSource>,
         runningStatisticsStart: LineageRecord.Recorded<RunningStatisticsStart>,
         computeDataType: LineageRecord.Recorded<ComputeDataType>) {
        self.initSeed = initSeed
        self.scheme = scheme
        self.seedSource = seedSource
        self.runningStatisticsStart = runningStatisticsStart
        self.computeDataType = computeDataType
    }

    /// A record carried from before lineage schema 8: its seed, scheme and
    /// seed source as that record states them, and the schema-8 start facts
    /// unrecorded (that schema never stored them). The decoders of older
    /// records use it; a fresh build states every fact
    /// (`ModelInitSeedChoice.initRecord(computeDataType:runningStatisticsStart:)`).
    init(initSeed: UInt64, scheme: String, seedSource: LineageRecord.Recorded<ModelInitSeedSource>) {
        self.init(initSeed: initSeed, scheme: scheme, seedSource: seedSource,
                  runningStatisticsStart: .unrecorded, computeDataType: .unrecorded)
    }
}

/// How a fresh model's BN running statistics started (lineage schema 8,
/// `ModelInitRecord.runningStatisticsStart`). JSON:
/// `{"kind":"unit"}` or `{"kind":"calibrated_warmup","warmup_stream":"…",
/// "warmup_plies":64,"stream_derivation":"v1"}`.
enum RunningStatisticsStart: Equatable, Sendable, Codable {
    /// Mean 0, variance 1: the builder's own values, with no calibration —
    /// a fresh trainer (`ChessTrainer` built `.seeded`), the start of every
    /// fresh corpus-replay and train-vs-UCI run.
    case unit
    /// Calibrated from one batched training-mode forward pass over the
    /// positions of a random game (`ChessMPSNetwork.calibratedFreshNetwork`):
    /// GUI Build Network and `--new-model`. What a replay of the calibration
    /// needs (`CalibratedWarmup`). The statistics themselves are a GPU result,
    /// not bit-reproducible across chips, OS builds or policy-tail precisions.
    case calibratedWarmup(CalibratedWarmup)

    /// The warmup game of a calibrated start: walked from the stream
    /// `warmupStream` under the model's init seed (`DCMRandomStreams.childSeed`,
    /// derivation `streamDerivation`) for `warmupPlies` positions. Built only
    /// through the validating init, so a value that the decoder would refuse
    /// cannot be made, encoded and written.
    struct CalibratedWarmup: Equatable, Sendable {
        let warmupStream: String
        let warmupPlies: Int
        let streamDerivation: String

        struct InvalidValue: Error, CustomStringConvertible, Equatable {
            let description: String
        }

        init(warmupStream: String, warmupPlies: Int, streamDerivation: String) throws(InvalidValue) {
            if let problem = Self.problem(warmupStream: warmupStream, warmupPlies: warmupPlies,
                                          streamDerivation: streamDerivation) {
                throw InvalidValue(description: problem)
            }
            self.warmupStream = warmupStream
            self.warmupPlies = warmupPlies
            self.streamDerivation = streamDerivation
        }

        /// The one rule a calibration's fields follow; nil when they do.
        static func problem(warmupStream: String, warmupPlies: Int, streamDerivation: String) -> String? {
            if warmupStream.isEmpty { return "warmup_stream is empty" }
            if warmupPlies <= 0 { return "warmup_plies \(warmupPlies) is not positive" }
            if streamDerivation.isEmpty { return "stream_derivation is empty" }
            return nil
        }
    }

    /// The calibration this build's fresh GUI / `--new-model` network runs:
    /// what such a build records, and the only recorded calibration the init
    /// reference can replay. Its fields are this build's constants, so a
    /// failure here is a programming error in them.
    static var calibratedWarmupOfThisBuild: RunningStatisticsStart {
        do {
            return .calibratedWarmup(try CalibratedWarmup(
                warmupStream: DCMRandomStreams.batchNormCalibrationStreamName,
                warmupPlies: ChessMPSNetwork.warmupBatchSize,
                streamDerivation: DCMRandomStreams.derivationVersion))
        } catch {
            preconditionFailure("this build's BN calibration constants are invalid: \(error)")
        }
    }

    private enum Kind: String, Codable {
        case unit
        case calibratedWarmup = "calibrated_warmup"
    }

    private enum CodingKeys: String, CodingKey, CaseIterable {
        case kind
        case warmupStream = "warmup_stream"
        case warmupPlies = "warmup_plies"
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
        case .unit:
            self = .unit
            allowed = [CodingKeys.kind.stringValue]
        case .calibratedWarmup:
            do {
                self = .calibratedWarmup(try CalibratedWarmup(
                    warmupStream: try c.decode(String.self, forKey: .warmupStream),
                    warmupPlies: try c.decode(Int.self, forKey: .warmupPlies),
                    streamDerivation: try c.decode(String.self, forKey: .streamDerivation)))
            } catch let invalid as CalibratedWarmup.InvalidValue {
                throw DecodingError.dataCorruptedError(forKey: .kind, in: c, debugDescription: invalid.description)
            }
            allowed = Set(CodingKeys.allCases.map(\.stringValue))
        }
        let all = try decoder.container(keyedBy: AnyKey.self)
        if let extra = all.allKeys.first(where: { !allowed.contains($0.stringValue) }) {
            throw DecodingError.dataCorruptedError(
                forKey: extra, in: all,
                debugDescription: "running_statistics_start of kind '\(kind.rawValue)' does not carry '\(extra.stringValue)'")
        }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .unit:
            try c.encode(Kind.unit, forKey: .kind)
        case .calibratedWarmup(let warmup):
            // The same rule the decoder applies; a value built through the
            // validating init always passes it.
            if let problem = CalibratedWarmup.problem(warmupStream: warmup.warmupStream, warmupPlies: warmup.warmupPlies,
                                                      streamDerivation: warmup.streamDerivation) {
                throw EncodingError.invalidValue(warmup, .init(codingPath: c.codingPath, debugDescription: problem))
            }
            try c.encode(Kind.calibratedWarmup, forKey: .kind)
            try c.encode(warmup.warmupStream, forKey: .warmupStream)
            try c.encode(warmup.warmupPlies, forKey: .warmupPlies)
            try c.encode(warmup.streamDerivation, forKey: .streamDerivation)
        }
    }
}

/// Descriptive metadata written alongside a model's weights in a
/// `.dcmmodel` file. Extensible — new fields can be added in this
/// JSON blob without breaking the fixed binary header.
struct ModelCheckpointMetadata: Codable, Equatable {
    /// Who wrote the file: a GUI save tag (`guiCreators`), a CLI runner
    /// (`corpusReplayCreator`, `trainVsUciCreator`), or another tool
    /// (`new-model`, `derive-model`, …). It names the writer, which is what a
    /// file before format v11 is read by (`ModelFileStepReading`).
    let creator: String
    /// The trainer step the weights were taken at (format v11; on a
    /// trainer-state file it equals the schedule's `completedTrainSteps`,
    /// refused otherwise). Nil for a file that states none (a fresh build,
    /// a derive, a graft). A file written before v11 states what its writer
    /// wrote here — read it through `ModelFileStepReading`.
    let trainingStep: Int?
    /// Parent model ID (e.g. the champion that the trainer was forked
    /// from, or the previous champion prior to a promotion). Empty
    /// string if none.
    let parentModelID: String
    /// Short free-form note for the human reading the folder.
    let notes: String
    /// The trainer's step clock, warmup length and LR/momentum cycle at the
    /// moment the file was written — present exactly on trainer-state files
    /// written for exact resume (see `TrainerScheduleState`), nil on plain
    /// model files and on trainer files written before exact resume existed.
    /// Safetensors only: it rides in `__metadata__` under the `trainer_*`
    /// keys and is deliberately not part of this struct's `Codable` form, so
    /// the legacy `.dcmmodel` writer refuses a file that carries one rather
    /// than dropping it.
    let trainerSchedule: TrainerScheduleState?
    /// The relative gradient cap's per-step history at the moment the file
    /// was written (`trainer_grad_norm_history`, `GradientNormHistory`) —
    /// present on trainer-state files written since the relative cap, nil on
    /// plain model files and on older trainer files. Decoded on its own,
    /// not with the four schedule keys, because a file written before it
    /// has the schedule but no history. Safetensors only, like
    /// `trainerSchedule`.
    let trainerGradNormHistory: GradientNormHistory?

    private enum CodingKeys: String, CodingKey {
        case creator, trainingStep, parentModelID, notes
    }

    /// Corpus replay's `creator`.
    static let corpusReplayCreator = "replay"
    /// Train-vs-UCI's `creator` (its trainer files and its session's
    /// champion file).
    static let trainVsUciCreator = "train-vs-uci"
    /// The writers whose `training_step` before format v11 is the writing
    /// segment's own step.
    static let segmentStepCreators: Set<String> = [corpusReplayCreator, trainVsUciCreator]
    /// The GUI's save tags (`SessionSaveTrigger` disk tags, pinned by
    /// `TrainingStepBasisTests`), whose `training_step` before format v11 is
    /// the GUI's cumulative trainer step.
    static let guiCreators: Set<String> = ["manual", "periodic", SessionSaveTrigger.promotionDiskTag, "sigusr2"]

    init(
        creator: String,
        trainingStep: Int?,
        parentModelID: String,
        notes: String,
        trainerSchedule: TrainerScheduleState? = nil,
        trainerGradNormHistory: GradientNormHistory? = nil
    ) {
        self.creator = creator
        self.trainingStep = trainingStep
        self.parentModelID = parentModelID
        self.notes = notes
        self.trainerSchedule = trainerSchedule
        self.trainerGradNormHistory = trainerGradNormHistory
    }

    /// Metadata for a trainer-state file: every trainer-file writer (corpus
    /// replay, train-vs-UCI, session saves, the post-promotion save) builds
    /// its metadata here, so none can omit the trainer's schedule or its
    /// gradient-norm history. (The policy-tail precision it trained with is
    /// the architecture's from format v12, so it is not metadata; files
    /// before v12 recorded it as `trainer_policy_tail_precision`, which only
    /// `SafetensorsModelIO.recordedPolicyTailPrecision` reads.)
    static func trainerFile(
        creator: String,
        trainingStep: Int?,
        parentModelID: String,
        notes: String,
        schedule: TrainerScheduleState,
        gradNormHistory: GradientNormHistory?
    ) -> ModelCheckpointMetadata {
        ModelCheckpointMetadata(
            creator: creator,
            trainingStep: trainingStep,
            parentModelID: parentModelID,
            notes: notes,
            trainerSchedule: schedule,
            trainerGradNormHistory: gradNormHistory
        )
    }

    /// Metadata for a trainer-state file that records no gradient-norm
    /// history — the form every trainer file had before the relative cap
    /// (tests build such files to exercise the old-file path). Production
    /// writers use the overload that takes the history.
    static func trainerFile(
        creator: String,
        trainingStep: Int?,
        parentModelID: String,
        notes: String,
        schedule: TrainerScheduleState
    ) -> ModelCheckpointMetadata {
        ModelCheckpointMetadata(
            creator: creator,
            trainingStep: trainingStep,
            parentModelID: parentModelID,
            notes: notes,
            trainerSchedule: schedule,
            trainerGradNormHistory: nil
        )
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        creator = try container.decode(String.self, forKey: .creator)
        trainingStep = try container.decodeIfPresent(Int.self, forKey: .trainingStep)
        parentModelID = try container.decode(String.self, forKey: .parentModelID)
        notes = try container.decode(String.self, forKey: .notes)
        trainerSchedule = nil
        trainerGradNormHistory = nil
    }
}

// MARK: - Binary format

/// `.dcmmodel` — flat binary checkpoint for one `ChessNetwork` worth
/// of persistent state (trainable weights + BN running stats).
///
/// Format (little-endian throughout):
///
///     [  0 ..  8 ]  magic "DCMMODEL"
///     [  8 .. 12 ]  u32  formatVersion
///     [ 12 .. 16 ]  u32  archHash
///     [ 16 .. 20 ]  u32  numTensors
///     [ 20 .. 28 ]  i64  createdAtUnix
///     [ 28 .. 32 ]  u32  modelIDByteCount
///     [ 32 ..  m ]  utf-8 modelID
///     [  m ..  m+4] u32  metadataJSONByteCount
///     [  m+4..  q ] utf-8 metadataJSON
///     repeated `numTensors` times in declared order:
///         [ .. +4 ]  u32  tensorIndex    (must match its position)
///         [ .. +4 ]  u32  elementCount
///         [ .. .. ]  Float32 × elementCount
///     [ last 32 bytes ] SHA-256 over all preceding bytes
///
/// The trailing SHA guards against disk rot, truncation, and
/// hand-editing. `archHash` hard-refuses to load a file that was
/// minted against a different network shape — there is no
/// migration path.
struct ModelCheckpointFile {
    static let magic: [UInt8] = Array("DCMMODEL".utf8)
    /// Current write version. New encodes always emit this version.
    /// Trainer session files use the same flat tensor-list container
    /// but append optimizer velocity buffers after trainables + BN.
    static let formatVersion: UInt32 = 2
    /// Versions the decoder accepts. Older model-file versions are
    /// rejected instead of silently inventing missing session state.
    static let supportedReadVersions: Set<UInt32> = [2]

    /// Legacy `.dcmmodel` architecture hash for a given architecture — the
    /// FNV-1a mix (channels, numBlocks, inputPlanes, boardSize, policySize,
    /// valueHeadClasses, plus the architecture version for v4 and later;
    /// v3 files were stamped before the version was mixed in) that historical
    /// files embedded so a stale file refused to land in wrong-sized slots.
    /// Retained only for the legacy `.dcmmodel` write/read path; the
    /// safetensors format carries the full embedded config instead. The
    /// values are mixed from the *given* architecture (not a global
    /// default), so a freshly-saved `.dcmmodel` round-trips through
    /// `legacyDcmmodelArchHashes` to the matching preset.
    static func archHash(for arch: NetworkArchitecture) -> UInt32 {
        var h: UInt32 = 0x811C9DC5 // FNV-1a offset basis
        func mix(_ value: Int) {
            guard let u32 = UInt32(exactly: value) else {
                preconditionFailure("Architecture constant exceeds UInt32: \(value). Widen archHash before using values this large.")
            }
            var v = u32.littleEndian
            withUnsafeBytes(of: &v) { raw in
                for byte in raw {
                    h ^= UInt32(byte)
                    h = h &* 0x01000193
                }
            }
        }
        // Legacy presets are all uniform towers, so the tower-output width
        // IS the historical `channels` scalar — hashes are unchanged.
        mix(arch.towerOutputChannels)
        mix(arch.numBlocks)
        mix(arch.inputPlanes)
        mix(ChessNetwork.boardSize)
        mix(ChessNetwork.policySize)
        mix(arch.valueHeadClasses)
        // Topology version — distinguishes forward-graph changes the
        // shape-only mixes above can't see (e.g. the v3→v4 pre-activation
        // rebuild), so an incompatible-topology checkpoint is rejected.
        // The version scalar was only added to the mix with the v4 rebuild
        // (cb3b4cf); every v3 file was stamped with the six shape scalars
        // alone, and `legacyDcmmodelArchHashes` holds those historical
        // values. Mixing it for v3 would make the v3 presets hash to values
        // no real file carries, so they could neither be written nor
        // matched. Label 3 therefore contributes nothing; 4 and above do.
        let topologyVersion = legacyTopologyVersion(of: arch)
        if topologyVersion >= 4 {
            mix(topologyVersion)
        }
        return h
    }

    /// The topology "version" the legacy `.dcmmodel` hash mixes: 5 when any
    /// group has an output norm (the v5-era re-centered clean-add highway,
    /// which post-dates the v3/v4 split and so takes precedence), else 4
    /// for a pre-activation first group, else 3. Mixed-style towers report
    /// the first group's. It once also labelled every architecture in the
    /// UI; it now exists only so `archHash` keeps matching the files it
    /// stamped, and must never change.
    static func legacyTopologyVersion(of arch: NetworkArchitecture) -> Int {
        guard let first = arch.blockGroups.first else {
            preconditionFailure("NetworkArchitecture.blockGroups is empty (validate() rejects this)")
        }
        if arch.blockGroups.contains(where: { $0.resolvedOutputNorm != .none }) { return 5 }
        return first.activationStyle == .pre ? 4 : 3
    }

    /// Smallest legal encoded size — just the fixed header plus a
    /// zero-length modelID, zero-length metadata, and the 32-byte
    /// trailing SHA. Decoding data shorter than this can't produce
    /// a valid file. The tensor count is checked in two places: decode
    /// rejects an unmarked W/D/L file whose count is neither a model nor
    /// a trainer file (value-head recentering needs to know which), and
    /// `ChessNetwork.loadWeights` validates the count against the live
    /// variable list when the decoded weights are handed to it.
    static let minimumEncodedSize: Int = 8 + 4 + 4 + 4 + 8 + 4 + 4 + 32

    /// Sanity cap on the per-tensor element count read from disk.
    /// Computed from the live arch constants so it auto-tracks any
    /// architecture change (channels, policy width, input planes,
    /// SE width) instead of needing a manual bump.
    ///
    /// Largest plausible single-tensor element count for `arch` (with its
    /// own per-conv kernel sizes):
    /// - residual conv weights: `channels × channels × k²`
    /// - stem conv: `inputPlanes × channels × stemK²`
    /// - policy 1×1 conv: `channels × policyChannels`
    /// - value FC1: `(boardSize² × valueHeadConvChannels) × valueHeadHiddenUnits`
    /// - SE FC: `channels × (channels / r)`
    /// The 65,536-element slack lets a minor architectural tweak land
    /// without immediately tripping the implausibleTensorSize guard.
    ///
    /// Paired with the SHA-256 trailer (which already catches corruption
    /// pre-decode) this is defense-in-depth: if the hash ever matches a
    /// malformed element count, we still reject before allocating.
    static func maxTensorElementCount(for arch: NetworkArchitecture) -> Int {
        // Upper-bound with the WIDEST block and the LARGEST kernel anywhere
        // in the tower — per-group widths/kernels make any single-width
        // formula an undercount, and this guard only needs a plausible
        // ceiling, not exactness.
        let c = arch.maxBlockChannels
        let maxKernel = arch.blockGroups
            .map { max($0.conv1KernelSize, $0.conv2KernelSize) }
            .max() ?? 1
        let blockArea = maxKernel * maxKernel
        let stemArea = arch.stemConvKernelSize * arch.stemConvKernelSize
        let residualConv = c * c * blockArea
        let stemConv = arch.inputPlanes * c * stemArea
        let policyConv = c * ChessNetwork.policyChannels
        // fc_bottleneck policy head: a single FC of [pK·64, policySize] — far
        // larger than any conv term, so it must bound the ceiling or a valid
        // fc_bottleneck model is rejected on load as implausibleTensorSize.
        let policyFC = arch.policyPreConvChannels * ChessNetwork.boardSize * ChessNetwork.boardSize * ChessNetwork.policySize
        let valueFC1 = (ChessNetwork.boardSize * ChessNetwork.boardSize * arch.valueHeadConvChannels) * arch.valueHeadHiddenUnits
        // SE fc2 for the scaleAndBias style is [outC/r, 2·outC] = 2·outC²/r,
        // which at r=1 exceeds c². Use 2·c² so the ceiling covers every SE
        // style at any reduction ratio the validator permits.
        let seFC = 2 * c * c
        let largest = max(residualConv, stemConv, policyConv, policyFC, valueFC1, seFC)
        return largest + 65_536
    }

    let modelID: String
    let createdAtUnix: Int64
    let metadata: ModelCheckpointMetadata
    /// Architecture the weights belong to. Populated from the embedded config
    /// for safetensors files; defaults to the current arch for legacy
    /// `.dcmmodel` files (which pass the archHash == current check). Lets the
    /// load path build a matching graph instead of assuming the current arch.
    let architecture: NetworkArchitecture
    /// One sub-array per persistent tensor.
    /// - Champion/candidate/probe files: `trainableVariables +
    ///   bnRunningStatsVariables`.
    /// - Trainer session files: the same base tensors followed by
    ///   optimizer-state tensors, currently velocity buffers parallel
    ///   to `trainableVariables`. Session resume requires the full
    ///   trainer shape; fresh forks from champion use an explicit base
    ///   load path.
    /// Element count per sub-array matches the tensor's static shape.
    let weights: [[Float]]
    /// Format version actually decoded. New encodes always write
    /// `Self.formatVersion` (currently 2). Payload shape is validated
    /// by the call site that knows whether it is loading a base model
    /// or full trainer state.
    let formatVersion: UInt32
    /// What decode did about the value head's shared logit offset (see
    /// `ValueHeadCentering`). Set by both decoders; nil only on a file built
    /// in memory to be encoded, which was never decoded.
    let valueHeadCentering: ValueHeadCentering?
    /// The format version the embedded architecture JSON was decoded under,
    /// with any legacy resolutions it made (see `ArchitectureFormat`). Set
    /// by the safetensors decoder; nil for a legacy `.dcmmodel` (whose
    /// architecture is a compiled-in preset, not decoded JSON) and for a
    /// file built in memory to be encoded.
    let architectureFormat: ArchitectureFormat.DecodeFormat?
    /// What a safetensors file states about where its weights came from.
    /// Set by the safetensors decoder only; nil for a legacy `.dcmmodel`
    /// and for a file built in memory to be encoded.
    let safetensorsProvenance: SafetensorsProvenance?
    /// What the file's `training_step` means (`ModelFileStepReading`): set by
    /// both decoders from the file's own format and writer. A file built in
    /// memory to be encoded is read at the current format — the version its
    /// encode stamps.
    let trainingStepReading: ModelFileStepReading

    /// A safetensors file's own identity and history, as decoded.
    struct SafetensorsProvenance: Equatable, Sendable {
        /// `__metadata__["content_sha256"]`, which the decode verified;
        /// nil only for a file written by a tool that did not stamp it.
        let contentSHA256: String?
        let lineage: LineageRecord.Presence
        /// The derivations the weights went through
        /// (`LineageTracker.ParentFile.derivationHistory(lineage:metadata:)`).
        let derivationHistory: [ModelDerivation.DerivationRecord]
    }

    /// Memberwise init with `formatVersion` defaulted to the current
    /// write version, so call sites that build a file for ENCODING
    /// don't need to specify it. The decode paths pass the actual
    /// decoded version and the decode-time centering explicitly.
    init(
        modelID: String,
        createdAtUnix: Int64,
        metadata: ModelCheckpointMetadata,
        weights: [[Float]],
        architecture: NetworkArchitecture = .current,
        formatVersion: UInt32 = ModelCheckpointFile.formatVersion,
        valueHeadCentering: ValueHeadCentering? = nil,
        architectureFormat: ArchitectureFormat.DecodeFormat? = nil,
        safetensorsProvenance: SafetensorsProvenance? = nil,
        trainingStepReading: ModelFileStepReading? = nil
    ) {
        self.modelID = modelID
        self.createdAtUnix = createdAtUnix
        self.metadata = metadata
        self.weights = weights
        self.architecture = architecture
        self.formatVersion = formatVersion
        self.valueHeadCentering = valueHeadCentering
        self.architectureFormat = architectureFormat
        self.safetensorsProvenance = safetensorsProvenance
        self.trainingStepReading = trainingStepReading ?? Self.currentFormatReading(of: metadata)
    }

    /// The step reading of a file built in memory to be encoded: the current
    /// format's rule (`training_step` is the trainer step), which is what the
    /// encode stamps. Its segment step is the lineage record's, which travels
    /// separately to the encode, so it is not known here.
    private static func currentFormatReading(of metadata: ModelCheckpointMetadata) -> ModelFileStepReading {
        ModelFileStepReading(basis: .trainerStep, statedTrainingStep: metadata.trainingStep,
                             trainerStep: metadata.trainingStep ?? metadata.trainerSchedule?.completedTrainSteps,
                             segmentStep: nil, legacyResolution: nil)
    }

    /// This file as the parent of a segment that trains from it, for a file
    /// decoded from safetensors. A legacy `.dcmmodel` states neither a
    /// content hash nor a lineage, so its lineage is unrecorded at the
    /// legacy format.
    var lineageParent: LineageTracker.ParentFile {
        // The parent's stated step: the trainer step where the file records
        // one, else the step it states (`ModelFileStepReading`).
        let trainerClock = trainingStepReading.trainerStepOrStatedStep
        guard let provenance = safetensorsProvenance else {
            // `.dcmmodel` predates `--derive-model`, so it states no
            // derivation history.
            return LineageTracker.ParentFile(
                modelID: modelID, contentSHA256: nil, trainerCompletedSteps: trainerClock,
                lineage: .unrecorded(formatVersion: ArchitectureFormat.unversionedLegacyVersion),
                derivationHistory: [])
        }
        return LineageTracker.ParentFile(
            modelID: modelID, contentSHA256: provenance.contentSHA256,
            trainerCompletedSteps: trainerClock, lineage: provenance.lineage,
            derivationHistory: provenance.derivationHistory)
    }

    /// Count of the model's own tensors (trainables + BN running stats) —
    /// the prefix of `weights` every network-loading consumer wants.
    var networkTensorCount: Int { architecture.weightTensorPlan().count }

    /// The model's own tensors, without any optimizer state a trainer-state
    /// file appends after them. What an inference network, a feeder net or a
    /// fresh-fork trainer loads.
    var networkWeights: [[Float]] { Array(weights.prefix(networkTensorCount)) }

    /// True when `weights` carries optimizer velocity after the model's own
    /// tensors (a trainer-state file).
    var includesOptimizerVelocity: Bool { weights.count > networkTensorCount }

    // MARK: Encoding

    /// Serialize the checkpoint to a `Data` blob including the
    /// trailing SHA-256. Caller writes the result atomically to
    /// disk.
    func encode() throws -> Data {
        if metadata.trainerSchedule != nil || metadata.trainerGradNormHistory != nil {
            throw ModelCheckpointError.encodingFailed(
                "the legacy .dcmmodel format cannot carry trainer schedule state; save as .safetensors"
            )
        }
        // A lineage record (run totals, derivation history, init seed) has no
        // place in the positional .dcmmodel layout; writing one would drop it
        // without a trace.
        if safetensorsProvenance?.lineage.record != nil {
            throw ModelCheckpointError.encodingFailed(
                "the legacy .dcmmodel format cannot carry a lineage record; save as .safetensors"
            )
        }
        // The .dcmmodel reader is positional and embeds no config — it can only
        // resolve a fixed set of historical preset hashes back to an
        // architecture (`decode`'s `legacyDcmmodelArchHashes` lookup). Stamping a
        // hash the reader can't resolve would silently produce a file that
        // `decode` rejects as `archMismatch`. Refuse to write an unreadable file
        // rather than discover it on the next load; modern saves use safetensors,
        // which carries the full embedded architecture and has no such limit.
        let hash = Self.archHash(for: architecture)
        guard let legacyPreset = NetworkArchitecture.legacyDcmmodelArchHashes[hash] else {
            throw ModelCheckpointError.archNotLegacyEncodable(archHash: hash)
        }
        // The shape-only hash cannot carry the policy tail, and the reader
        // rebuilds the preset — whose tail is its dtype's historical one. A
        // file at another tail would load as a different graph than it was
        // written from.
        let presetTail = NetworkArchitecture.preset(legacyPreset).policyTailPrecision
        guard architecture.policyTailPrecision == presetTail else {
            throw ModelCheckpointError.policyTailNotLegacyEncodable(
                policyTailPrecision: architecture.policyTailPrecision, presetPolicyTailPrecision: presetTail)
        }
        // The hash is shape-only and the reader rebuilds the preset itself, so
        // anything else the architecture states — an Engram branch above all,
        // whose tables a shape hash never sees — would be lost on read. Only
        // the preset, exactly, round-trips.
        guard architecture == NetworkArchitecture.preset(legacyPreset) else {
            throw ModelCheckpointError.architectureNotLegacyPreset(preset: legacyPreset.rawValue)
        }

        var out = Data()
        out.reserveCapacity(Self.estimateEncodedSize(weights: weights))

        // Fixed header
        out.append(contentsOf: Self.magic)
        out.appendUInt32LE(Self.formatVersion)
        out.appendUInt32LE(hash)
        out.appendUInt32LE(UInt32(weights.count))
        out.appendInt64LE(createdAtUnix)

        // Model ID (length-prefixed utf-8)
        guard let idBytes = modelID.data(using: .utf8) else {
            throw ModelCheckpointError.invalidUTF8
        }
        out.appendUInt32LE(UInt32(idBytes.count))
        out.append(idBytes)

        // Metadata JSON (length-prefixed utf-8). Sorted keys so the
        // same metadata struct always encodes to byte-identical bytes,
        // which matters for reproducible file hashes.
        //
        // The JSON also carries the value-head-centered marker (see
        // `ValueHeadRecentering`), like every safetensors save, so a file
        // written now round-trips bit-exactly. `ModelCheckpointMetadata`
        // decoding ignores the extra key.
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let metadataBytes: Data
        do {
            metadataBytes = try encoder.encode(LegacyMetadataEnvelope(
                metadata: metadata,
                valueHeadCentered: ValueHeadRecentering.metadataValue
            ))
        } catch {
            throw ModelCheckpointError.invalidJSON(error)
        }
        out.appendUInt32LE(UInt32(metadataBytes.count))
        out.append(metadataBytes)

        // Tensors
        for (i, tensor) in weights.enumerated() {
            out.appendUInt32LE(UInt32(i))
            out.appendUInt32LE(UInt32(tensor.count))
            // Raw Float32 bytes. Apple platforms are all little-endian
            // and IEEE-754 conformant, so withUnsafeBytes on [Float]
            // gives the correct on-disk representation directly.
            tensor.withUnsafeBytes { raw in
                out.append(contentsOf: raw)
            }
        }

        // Trailing SHA-256
        let digest = SHA256.hash(data: out)
        out.append(contentsOf: digest)
        return out
    }

    private static func estimateEncodedSize(weights: [[Float]]) -> Int {
        var total = 8 + 4 + 4 + 4 + 8 // magic + version + arch + numTensors + createdAt
        total += 4 + 64                // modelID length + ~64 bytes
        total += 4 + 512               // metadata length + ~512 bytes
        for t in weights {
            total += 4 + 4 + t.count * 4
        }
        total += 32                    // SHA-256
        return total
    }

    // MARK: Decoding

    static func decode(_ data: Data) throws -> ModelCheckpointFile {
        try decode(data, valueHead: .recenterUnlessMarked)
    }

    /// `decode(_:)`, choosing whether the value head is recentered; only
    /// analysis asks for `.asStored`.
    static func decode(_ data: Data, valueHead: ValueHeadDecoding) throws -> ModelCheckpointFile {
        guard data.count >= minimumEncodedSize else {
            throw ModelCheckpointError.fileTooShort
        }

        // Verify trailing SHA-256 before trusting anything else.
        let contentEnd = data.count - 32
        let content = data.subdata(in: 0..<contentEnd)
        let storedHash = data.subdata(in: contentEnd..<data.count)
        let computedHash = Data(SHA256.hash(data: content))
        guard storedHash == computedHash else {
            throw ModelCheckpointError.hashMismatch
        }

        var reader = DataReader(data: content)

        // Magic
        let magicBytes = try reader.readBytes(8)
        guard magicBytes == Self.magic else {
            throw ModelCheckpointError.magicMismatch
        }

        let version = try reader.readUInt32LE()
        guard Self.supportedReadVersions.contains(version) else {
            throw ModelCheckpointError.unsupportedVersion(version)
        }

        // Legacy .dcmmodel files are anonymous/positional and embed no config,
        // so resolve the stored archHash to a built-in historical preset (the
        // only backward-compat shim, per plan §6) and rebuild that architecture.
        // The current arch's hash is in the table too, so this also covers
        // freshly-saved .dcmmodel files. An unknown hash can't be rebuilt -> reject.
        let archHash = try reader.readUInt32LE()
        guard let legacyPreset = NetworkArchitecture.legacyDcmmodelArchHashes[archHash] else {
            throw ModelCheckpointError.archMismatch(
                expected: Self.archHash(for: .current),
                got: archHash
            )
        }
        let resolvedArchitecture = NetworkArchitecture.preset(legacyPreset)

        let numTensors = Int(try reader.readUInt32LE())

        let createdAtUnix = try reader.readInt64LE()

        // Model ID
        let idLen = Int(try reader.readUInt32LE())
        let idBytes = try reader.readBytes(idLen)
        guard let modelID = String(bytes: idBytes, encoding: .utf8) else {
            throw ModelCheckpointError.invalidUTF8
        }

        // Metadata
        let metadataLen = Int(try reader.readUInt32LE())
        let metadataBytes = try reader.readBytes(metadataLen)
        let metadata: ModelCheckpointMetadata
        let centeringMarker: LegacyCenteringMarker
        do {
            metadata = try JSONDecoder().decode(
                ModelCheckpointMetadata.self,
                from: Data(metadataBytes)
            )
            centeringMarker = try JSONDecoder().decode(
                LegacyCenteringMarker.self,
                from: Data(metadataBytes)
            )
        } catch {
            throw ModelCheckpointError.invalidJSON(error)
        }

        // Tensors
        var weights: [[Float]] = []
        weights.reserveCapacity(numTensors)
        for expectedIndex in 0..<numTensors {
            let actualIndex = try reader.readUInt32LE()
            guard actualIndex == UInt32(expectedIndex) else {
                throw ModelCheckpointError.tensorIndexMismatch(
                    expected: expectedIndex,
                    got: actualIndex
                )
            }
            let elementCount = Int(try reader.readUInt32LE())
            let maxElements = Self.maxTensorElementCount(for: resolvedArchitecture)
            guard elementCount >= 0, elementCount <= maxElements else {
                throw ModelCheckpointError.implausibleTensorSize(
                    tensorIndex: expectedIndex,
                    elementCount: elementCount,
                    maxAllowed: maxElements
                )
            }
            let (byteCount, overflowed) = elementCount.multipliedReportingOverflow(by: MemoryLayout<Float>.size)
            guard !overflowed else {
                throw ModelCheckpointError.implausibleTensorSize(
                    tensorIndex: expectedIndex,
                    elementCount: elementCount,
                    maxAllowed: maxElements
                )
            }
            let raw = try reader.readBytes(byteCount)
            var floats = [Float](repeating: 0, count: elementCount)
            raw.withUnsafeBufferPointer { src in
                floats.withUnsafeMutableBufferPointer { dst in
                    guard let srcBase = src.baseAddress, let dstBase = dst.baseAddress else {
                        return
                    }
                    memcpy(dstBase, srcBase, byteCount)
                }
            }
            weights.append(floats)
        }

        let remaining = reader.remaining
        guard remaining == 0 else {
            throw ModelCheckpointError.trailingBytesAfterPayload(remaining: remaining)
        }

        // Recenter the value head unless the file is marked (see
        // `ValueHeadRecentering`). A positional file does not say whether it
        // is a trainer file; its tensor count does, and `apply` rejects a
        // count that is neither a model nor a trainer file.
        let baseCount = resolvedArchitecture.weightTensorPlan().count
        let valueHeadCentering: ValueHeadCentering
        switch valueHead {
        case .recenterUnlessMarked:
            valueHeadCentering = try ValueHeadRecentering.apply(
                to: &weights,
                architecture: resolvedArchitecture,
                includesVelocity: weights.count != baseCount,
                markedCentered: try ValueHeadRecentering.isMarkedCentered(centeringMarker.valueHeadCentered)
            )
        case .asStored:
            valueHeadCentering = .keptAsStored
        }

        // A `.dcmmodel` predates format versions and lineage: it is read at
        // the unversioned legacy version, by its `creator` (every one on disk
        // is a GUI save). It carries no `DecodeFormat`, so its loaders log
        // the reading's legacy entry themselves
        // (`CheckpointManager.logLegacyFileFacts`).
        let stepReading = try ModelFileStepReading.reading(
            formatVersion: ArchitectureFormat.unversionedLegacyVersion,
            creator: metadata.creator,
            statedTrainingStep: metadata.trainingStep,
            trainerCompletedSteps: nil,
            recordSteps: { nil },
            source: modelID + " (.dcmmodel)")

        return ModelCheckpointFile(
            modelID: modelID,
            createdAtUnix: createdAtUnix,
            metadata: metadata,
            weights: weights,
            architecture: resolvedArchitecture,
            formatVersion: version,
            valueHeadCentering: valueHeadCentering,
            trainingStepReading: stepReading
        )
    }
}

/// The legacy metadata JSON as written: `ModelCheckpointMetadata`'s own keys
/// plus the value-head-centered marker. Encoded through the metadata's own
/// `Encodable` conformance so its keys and spelling stay single-sourced.
private struct LegacyMetadataEnvelope: Encodable {
    let metadata: ModelCheckpointMetadata
    let valueHeadCentered: String

    private enum MarkerKey: String, CodingKey {
        case valueHeadCentered = "value_head_centered"
    }

    func encode(to encoder: Encoder) throws {
        try metadata.encode(to: encoder)
        var container = encoder.container(keyedBy: MarkerKey.self)
        try container.encode(valueHeadCentered, forKey: .valueHeadCentered)
    }
}

/// The marker half of a legacy metadata JSON. Absent in every file written
/// before the marker existed.
private struct LegacyCenteringMarker: Decodable {
    let valueHeadCentered: String?

    private enum CodingKeys: String, CodingKey {
        case valueHeadCentered = "value_head_centered"
    }
}

// MARK: - Binary Data Reader

/// Minimal forward-only reader for a checkpoint payload. Tracks an
/// offset into a `Data` and throws `ModelCheckpointError.truncated`
/// if a read would go past the end. Not general-purpose — used
/// only by `ModelCheckpointFile.decode`.
private struct DataReader {
    let data: Data
    private var offset: Int = 0

    init(data: Data) {
        self.data = data
    }

    var remaining: Int { data.count - offset }

    mutating func readBytes(_ count: Int) throws -> [UInt8] {
        guard count >= 0, remaining >= count else {
            throw ModelCheckpointError.truncated
        }
        let slice = data.subdata(in: offset..<offset + count)
        offset += count
        return Array(slice)
    }

    mutating func readUInt32LE() throws -> UInt32 {
        let bytes = try readBytes(4)
        var raw: UInt32 = 0
        withUnsafeMutableBytes(of: &raw) { dest in
            bytes.withUnsafeBufferPointer { src in
                guard let srcBase = src.baseAddress, let destBase = dest.baseAddress else {
                    return
                }
                memcpy(destBase, srcBase, 4)
            }
        }
        return UInt32(littleEndian: raw)
    }

    mutating func readInt64LE() throws -> Int64 {
        let bytes = try readBytes(8)
        var raw: Int64 = 0
        withUnsafeMutableBytes(of: &raw) { dest in
            bytes.withUnsafeBufferPointer { src in
                guard let srcBase = src.baseAddress, let destBase = dest.baseAddress else {
                    return
                }
                memcpy(destBase, srcBase, 8)
            }
        }
        return Int64(littleEndian: raw)
    }
}

// MARK: - Data append helpers

private extension Data {
    mutating func appendUInt32LE(_ value: UInt32) {
        var le = value.littleEndian
        // Explicitly qualify with `Swift.` because the unqualified
        // `withUnsafeBytes` inside a `Data` extension resolves to the
        // instance method on `self`, not the global function.
        Swift.withUnsafeBytes(of: &le) { raw in
            append(contentsOf: raw)
        }
    }

    mutating func appendInt64LE(_ value: Int64) {
        var le = value.littleEndian
        Swift.withUnsafeBytes(of: &le) { raw in
            append(contentsOf: raw)
        }
    }
}
