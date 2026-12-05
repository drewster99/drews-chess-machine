//
//  SafetensorsModelIO.swift
//  DrewsChessMachine
//
//  Bridges the in-memory `ModelCheckpointFile` (flat `[[Float]]` weights +
//  metadata) to/from the native safetensors container. Tensor names come from
//  `NetworkArchitecture.weightTensorPlan()`; trainer optimizer state (velocity)
//  is appended as `opt.<trainableName>.velocity`. Model metadata rides in the
//  safetensors `__metadata__` string map, including the full architecture as a
//  JSON string so a loader can rebuild the matching graph.
//

import Foundation

enum SafetensorsModelIO {

    /// `dcm_format_version` stamped on every write — the architecture format
    /// version (`ArchitectureFormat.currentVersion`), which gates how the
    /// embedded architecture JSON is decoded on load.
    static let formatVersion = String(ArchitectureFormat.currentVersion)

    enum IOError: Error, CustomStringConvertible {
        case tensorCountMismatch(weights: Int, names: Int)
        case missingTensor(String)
        /// A header names one tensor twice.
        case duplicateTensor(String)
        case missingArchitecture
        case badArchitectureJSON(String)
        case tensorShapeMismatch(name: String, expected: Int, got: Int)
        /// The stored DIMENSIONS disagree with the plan even though the element
        /// count may match — e.g. a `.linear` written `[in, out]` instead of
        /// `[out, in]`, which `fromTorchLayout` would transpose with swapped
        /// dims and silently scramble.
        case tensorDimsMismatch(name: String, expected: [Int], got: [Int])
        /// Trainer schedule metadata (`trainer_*`) without optimizer velocity
        /// tensors, on write or read.
        case trainerScheduleWithoutVelocity
        case gradNormHistoryWithoutTrainerSchedule
        /// `trainer_policy_tail_precision`, or a pre-v12 lineage
        /// configuration's `policy_tail_precision`, holds a value no
        /// precision spells.
        case malformedRecordedPolicyTailPrecision(key: String, value: String)
        /// A format-v12-or-later file carries the flat
        /// `trainer_policy_tail_precision` key, which only files written
        /// before the tail was an architecture field hold (and the PT-D3
        /// header edit adds only to such files); in a v12 file it would be a
        /// second copy of the architecture's value.
        case retiredTrainerPolicyTailPrecisionKey(formatVersion: Int, source: String)
        /// A file at a format version that requires `dcm_lineage` has none.
        case missingLineage(formatVersion: Int)
        /// `dcm_lineage` is present but does not decode.
        case malformedLineage(String)
        /// A header without `model_id`.
        case missingModelID(source: String)
        /// `training_step` is present but not an integer.
        case malformedTrainingStep(String, source: String)
        /// A trainer-state file's lineage total disagrees with its trainer
        /// clock (`trainer_completed_steps`), on write.
        case lineageStepDisagreesWithTrainerClock(lineageStep: Int?, trainerClock: Int)
        /// A trainer-state file's lineage parameter snapshot lacks a schedule
        /// key, or holds a value other than the file's flat `trainer_*`
        /// schedule (hyperparameter recording plan, gap 5 backstop), on write.
        case scheduleDisagreesWithLineage(key: String, detail: String)
        /// A pre-v12 file's flat `trainer_policy_tail_precision` and its
        /// lineage configuration name different tails, on read (the writer of
        /// that era refused to write such a file).
        case policyTailDisagreesWithLineage(flat: String, lineage: String)
        /// A trainer-state file's `training_step` is not its trainer clock
        /// (`trainer_completed_steps`), on write: from format v11 the two are
        /// one value.
        case trainingStepDisagreesWithTrainerClock(trainingStep: Int?, trainerClock: Int)
        /// A format-v11-or-later trainer-state file read with a
        /// `training_step` that is absent or not its trainer clock.
        case decodedTrainingStepDisagreesWithTrainerClock(source: String, formatVersion: Int, trainingStep: Int?, trainerClock: Int)

        var description: String {
            switch self {
            case .tensorCountMismatch(let w, let n): return "safetensors model: \(w) weight arrays but \(n) names"
            case .missingTensor(let name): return "safetensors model: missing tensor '\(name)'"
            case .duplicateTensor(let name): return "safetensors model: the header names tensor '\(name)' twice"
            case .missingArchitecture: return "safetensors model: no architecture in __metadata__"
            case .badArchitectureJSON(let d): return "safetensors model: architecture JSON failed to decode (\(d))"
            case .tensorShapeMismatch(let name, let expected, let got):
                return "safetensors model: tensor '\(name)' has \(got) elements but the embedded architecture's plan expects \(expected)"
            case .tensorDimsMismatch(let name, let expected, let got):
                return "safetensors model: tensor '\(name)' is stored with shape \(got) but the embedded "
                    + "architecture's plan expects \(expected) — same element count is not enough, the "
                    + "dimensions decide how the tensor is un-transposed on load"
            case .trainerScheduleWithoutVelocity:
                return "safetensors model: trainer schedule metadata (trainer_*) without optimizer velocity "
                    + "tensors — exact-resume state must travel with the velocity it was captured alongside"
            case .gradNormHistoryWithoutTrainerSchedule:
                return "safetensors model: \(GradientNormHistory.metadataKey) without trainer schedule metadata — "
                    + "the history is indexed by the trainer clock the schedule carries"
            case .malformedRecordedPolicyTailPrecision(let key, let raw):
                let allowed = PolicyTailPrecisionSetting.allCases.map(\.rawValue).joined(separator: ", ")
                return "safetensors model: \(key) is '\(raw)', expected one of \(allowed)"
            case .retiredTrainerPolicyTailPrecisionKey(let version, let source):
                return "safetensors model \(source): format v\(version) carries \(Key.trainerPolicyTailPrecision), "
                    + "which only files written before format v\(ArchitectureFormat.policyTailPrecisionRequiredFromVersion) "
                    + "may hold; from v\(ArchitectureFormat.policyTailPrecisionRequiredFromVersion) the tail is the "
                    + "architecture's policy_tail_precision"
            case .missingLineage(let version):
                return "safetensors model: format version \(version) requires a \(LineageRecord.metadataKey) record "
                    + "in __metadata__ (required from version \(ArchitectureFormat.lineageRequiredFromVersion)), and this file has none"
            case .malformedLineage(let detail):
                return "safetensors model: \(LineageRecord.metadataKey) does not decode (\(detail))"
            case .missingModelID(let source):
                return "safetensors model \(source): no model_id (or an empty one) in __metadata__"
            case .malformedTrainingStep(let raw, let source):
                return "safetensors model \(source): training_step '\(raw)' is not an integer"
            case .scheduleDisagreesWithLineage(let key, let detail):
                return "safetensors model: the lineage parameter snapshot's \(key) disagrees with the trainer schedule the file is written with (\(detail))"
            case .policyTailDisagreesWithLineage(let flat, let lineage):
                return "safetensors model: trainer_policy_tail_precision \(flat) disagrees with the lineage configuration's \(lineage)"
            case .lineageStepDisagreesWithTrainerClock(let lineageStep, let trainerClock):
                return "safetensors model: lineage cum_trainer_step \(lineageStep.map(String.init) ?? "null") must equal the "
                    + "trainer-state file's trainer_completed_steps \(trainerClock)"
            case .trainingStepDisagreesWithTrainerClock(let trainingStep, let trainerClock):
                return "safetensors model: training_step \(trainingStep.map(String.init) ?? "(none)") must equal the "
                    + "trainer-state file's trainer_completed_steps \(trainerClock) (from format "
                    + "v\(ArchitectureFormat.trainingStepIsTrainerStepFromVersion) training_step is the trainer step)"
            case .decodedTrainingStepDisagreesWithTrainerClock(let source, let version, let trainingStep, let trainerClock):
                return "safetensors model \(source): format v\(version) trainer-state file states training_step "
                    + "\(trainingStep.map(String.init) ?? "(none)") but trainer_completed_steps \(trainerClock); from format "
                    + "v\(ArchitectureFormat.trainingStepIsTrainerStepFromVersion) the two are one value"
            }
        }
    }

    // Metadata keys
    enum Key {
        static let formatVersion = "dcm_format_version"
        static let modelID = "model_id"
        static let createdAt = "created_at_unix"
        static let creator = "creator"
        static let trainingStep = "training_step"
        static let parentModelID = "parent_model_id"
        static let notes = "notes"
        static let architecture = "architecture"
        /// Written by trainer-file writers before format v12 (the tail they
        /// trained under); never written now, read only to resolve a pre-v12
        /// file's tail (`recordedPolicyTailPrecision`).
        static let trainerPolicyTailPrecision = "trainer_policy_tail_precision"
    }

    /// Ordered tensor names for `architecture`: the base plan, plus, for a
    /// trainer file, one `opt.<trainableName>.velocity` per trainable (in
    /// trainable order) appended after the base tensors.
    static func tensorNames(for architecture: NetworkArchitecture, includesVelocity: Bool) -> [String] {
        tensorNames(for: architecture, velocityLayout: includesVelocity ? .everyTrainable : nil)
    }

    /// Ordered tensor names: the base plan, then one
    /// `opt.<trainableName>.velocity` per trainable `velocityLayout` keeps a
    /// velocity for (nil: a model file, no velocity).
    static func tensorNames(for architecture: NetworkArchitecture, velocityLayout: TrainerVelocityLayout?) -> [String] {
        var names = architecture.weightTensorPlan().map(\.name)
        if let velocityLayout {
            names.append(contentsOf: velocityLayout.velocityTensorNames(architecture))
        }
        return names
    }

    /// The persisted name of a trainable's optimizer velocity tensor.
    static func velocityTensorName(forTrainable trainableName: String) -> String {
        "opt.\(trainableName).velocity"
    }

    /// Encode a model file to safetensors bytes. `weights` order must match
    /// `tensorNames(for:includesVelocity:)`. `testSetResults` is the
    /// evaluation of these same weights (`ModelTestSetEvaluating`); it is
    /// required so no writer can leave it out. `prepare` + `encoded`.
    static func encode(
        modelID: String,
        createdAtUnix: Int64,
        metadata: ModelCheckpointMetadata,
        weights: [[Float]],
        architecture: NetworkArchitecture,
        includesVelocity: Bool,
        lineage: LineageRecord,
        testSetResults: ModelTestSetResultsField
    ) throws -> Data {
        try prepare(modelID: modelID, createdAtUnix: createdAtUnix, metadata: metadata, weights: weights,
                    architecture: architecture, includesVelocity: includesVelocity, lineage: lineage)
            .encoded(testSetResults: testSetResults)
    }

    /// A model file checked and described, missing only its test-set
    /// results: the one input a writer computes (on the GPU) after the
    /// others are fixed. `encode` is `prepare` + `encoded`; every check that
    /// doesn't read the results belongs in `prepare`, so a writer that must
    /// fail before slow work (`CheckpointManager.saveSession`, before the
    /// replay buffer; every writer, before its evaluation) runs exactly the
    /// checks every writer runs. Holds the validated inputs, not the
    /// laid-out tensors, so it costs no copy while the slow work runs.
    struct PreparedModelFile {
        fileprivate let weights: [[Float]]
        fileprivate let names: [String]
        fileprivate let plan: [WeightTensorSpec]
        fileprivate let metadata: [String: String]

        /// The file's bytes, with `testSetResults` (the evaluation of these
        /// weights).
        func encoded(testSetResults: ModelTestSetResultsField) throws -> Data {
            var tensors: [SafetensorsTensor] = []
            tensors.reserveCapacity(weights.count)
            for (i, w) in weights.enumerated() {
                if i < plan.count {
                    // Base model tensors: store in PyTorch state_dict layout so the
                    // file is load_state_dict-ready (FC weights transposed to
                    // [out,in], biases 1-D; conv OIHW + BN [C] already match).
                    let (shape, data) = SafetensorsModelIO.toTorchLayout(kind: plan[i].kind, nativeShape: plan[i].shape, data: w)
                    tensors.append(SafetensorsTensor(name: names[i], shape: shape, data: data))
                } else {
                    // Optimizer velocity (trainer file): DCM-internal optimizer state,
                    // not part of a torch state_dict — stored 1-D in native order.
                    tensors.append(SafetensorsTensor(name: names[i], shape: [w.count], data: w))
                }
            }
            var md = metadata
            md[ModelTestSetResultsField.metadataKey] = try testSetResults.metadataValue()
            return try SafetensorsFile.encode(tensors: tensors, metadata: md)
        }
    }

    /// Every check `encode` makes and the metadata it writes, except the
    /// test-set results (`PreparedModelFile`).
    static func prepare(
        modelID: String,
        createdAtUnix: Int64,
        metadata: ModelCheckpointMetadata,
        weights: [[Float]],
        architecture: NetworkArchitecture,
        includesVelocity: Bool,
        lineage: LineageRecord
    ) throws -> PreparedModelFile {
        // A trainer file's velocity layout is identified by its tensor count:
        // a touched-rows trainer state carries none for the Engram tables
        // (`TrainerVelocityLayout`); a count that is neither layout's is
        // judged against the every-trainable one and refused below.
        var velocityLayout: TrainerVelocityLayout? = includesVelocity ? .everyTrainable : nil
        if includesVelocity, TrainerVelocityLayout.hasEngramTables(architecture),
           weights.count == tensorNames(for: architecture, velocityLayout: .everyTrainableExceptEngramTables).count {
            velocityLayout = .everyTrainableExceptEngramTables
        }
        let names = tensorNames(for: architecture, velocityLayout: velocityLayout)
        guard weights.count == names.count else {
            throw IOError.tensorCountMismatch(weights: weights.count, names: names.count)
        }
        let plan = architecture.weightTensorPlan()
        let trainablePlan = architecture.trainableTensorPlan()
        // Each tensor's size against the plan: a short linear tensor would
        // trap in the torch-layout transpose and a long one be truncated,
        // and a velocity tensor (written 1-D) would never be checked at all.
        let expectedCounts = plan.map(\.elementCount)
            + (velocityLayout?.velocityTrainableIndices(architecture).map { trainablePlan[$0].elementCount } ?? [])
        for (i, w) in weights.enumerated() where w.count != expectedCounts[i] {
            throw IOError.tensorShapeMismatch(name: names[i], expected: expectedCounts[i], got: w.count)
        }
        var md: [String: String] = [
            Key.formatVersion: formatVersion,
            Key.modelID: modelID,
            Key.createdAt: String(createdAtUnix),
            Key.creator: metadata.creator,
            Key.parentModelID: metadata.parentModelID,
            Key.notes: metadata.notes,
        ]
        if let step = metadata.trainingStep { md[Key.trainingStep] = String(step) }
        // Exact-resume state travels only with the optimizer velocity it was
        // captured alongside; one without the other is not resumable.
        if metadata.trainerGradNormHistory != nil && metadata.trainerSchedule == nil {
            throw IOError.gradNormHistoryWithoutTrainerSchedule
        }
        if let schedule = metadata.trainerSchedule {
            guard includesVelocity else { throw IOError.trainerScheduleWithoutVelocity }
            for (key, value) in try trainerStateMetadataEntries(
                schedule: schedule, gradNormHistory: metadata.trainerGradNormHistory,
                trainingStep: metadata.trainingStep, lineage: lineage) {
                md[key] = value
            }
        }
        // Every save marks the value head centered, so a file is recentered
        // at most once in its life and every new file round-trips bit-exactly
        // (see `ValueHeadRecentering`).
        md[ValueHeadRecentering.metadataKey] = ValueHeadRecentering.metadataValue
        let archData = try JSONEncoder().encode(architecture)
        md[Key.architecture] = String(decoding: archData, as: UTF8.self)

        // The file's lineage: the record's JSON plus its derived flat mirrors.
        for (key, value) in try lineage.metadataEntries() { md[key] = value }

        return PreparedModelFile(weights: weights, names: names, plan: plan, metadata: md)
    }

    /// The `__metadata__` entries of a trainer-state file's trainer state —
    /// its schedule (`trainer_*`, always in the current form) and, when the
    /// writer has one, its gradient-norm history — after the checks that
    /// make the file one source for its clock:
    /// - the lineage total of a trainer-state file IS its trainer clock, and
    ///   so is its `training_step` (format v11); values that could disagree
    ///   would not be one source;
    /// - the relative cap's history, when present (every production
    ///   trainer-file writer has one), ends at that clock;
    /// - the record's schedule keys are composed from this same schedule
    ///   (gap 5's rule), so a disagreement is a writer that bypassed the
    ///   rule; refused, never written.
    ///
    /// Shared by every trainer-file writer (`prepare`) and by the derive of a
    /// trainer-state file (`ModelDerivation.derive`), which writes the
    /// source's decoded trainer state into a file it encodes itself: one set
    /// of checks, so a derived trainer file can never pass with state a
    /// training save would have refused.
    static func trainerStateMetadataEntries(
        schedule: TrainerScheduleState,
        gradNormHistory: GradientNormHistory?,
        trainingStep: Int?,
        lineage: LineageRecord
    ) throws -> [String: String] {
        guard lineage.steps.cumTrainerStep == schedule.completedTrainSteps else {
            throw IOError.lineageStepDisagreesWithTrainerClock(
                lineageStep: lineage.steps.cumTrainerStep, trainerClock: schedule.completedTrainSteps)
        }
        guard trainingStep == schedule.completedTrainSteps else {
            throw IOError.trainingStepDisagreesWithTrainerClock(
                trainingStep: trainingStep, trainerClock: schedule.completedTrainSteps)
        }
        var entries = try schedule.metadataEntries()
        if let history = gradNormHistory {
            try history.checkEnds(atTrainerClock: schedule.completedTrainSteps)
            entries[GradientNormHistory.metadataKey] = try history.metadataValue()
        }
        if let parameters = lineage.parameters {
            try checkScheduleAgrees(parameters, with: schedule)
        }
        return entries
    }

    /// Refuse a lineage snapshot whose schedule keys (`scheduleKeyIDs`) are not exactly
    /// `schedule`'s (compared by each key's declared type, so a whole-number
    /// `Double` written as a JSON integer is the same value).
    static func checkScheduleAgrees(_ parameters: LineageRecord.Parameters, with schedule: TrainerScheduleState) throws {
        let recorded = try ParameterValue.parametersObject(fromJSON: Data(parameters.snapshotJSON.utf8))
        let expected = try TrainingParametersSnapshot.declaredDefaults(overriding: [:]).adoptingSchedule(schedule).rawValueMap()
        let keysByID = Dictionary(uniqueKeysWithValues: TrainingParameters.allKeys.map { ($0.id, $0) })
        for id in TrainingParametersSnapshot.scheduleKeyIDs {
            guard let key = keysByID[id], let want = expected[id] else {
                throw IOError.scheduleDisagreesWithLineage(key: id, detail: "not a declared parameter")
            }
            guard let raw = recorded[id] else {
                throw IOError.scheduleDisagreesWithLineage(key: id, detail: "absent from the snapshot")
            }
            let have = try canonical(key, raw)
            guard try have == canonical(key, want) else {
                throw IOError.scheduleDisagreesWithLineage(key: id, detail: "snapshot \(have.displayText), schedule \(want.displayText)")
            }
        }
    }

    private static func canonical<K: TrainingParameterKey>(_ key: K.Type, _ raw: ParameterValue) throws -> ParameterValue {
        K.encode(try K.decode(raw))
    }

    struct Decoded {
        let file: ModelCheckpointFile
        let architecture: NetworkArchitecture
        /// Velocity tensors present (trainer file) beyond the base plan.
        let hasVelocity: Bool
        /// The format the embedded architecture was decoded under, carrying
        /// any legacy resolutions made (see `ArchitectureFormat`). Loaders
        /// that know the file's name call `logLegacyResolutions()` once.
        let architectureFormat: ArchitectureFormat.DecodeFormat
    }

    /// Name used in errors and log lines when the caller decodes bytes it
    /// did not read from a named file.
    static let unnamedSource = "safetensors data"

    /// Decode safetensors bytes into a `ModelCheckpointFile`, ordering weights
    /// to match the embedded architecture's plan (+ trailing velocity tensors,
    /// in trainable order, if present).
    static func decode(_ data: Data) throws -> Decoded {
        try decode(data, valueHead: .recenterUnlessMarked, source: unnamedSource)
    }

    /// `decode(_:)`, choosing whether the value head is recentered; only
    /// analysis asks for `.asStored`.
    static func decode(_ data: Data, valueHead: ValueHeadDecoding) throws -> Decoded {
        try decode(data, valueHead: valueHead, source: unnamedSource)
    }

    /// Decode the architecture embedded in a safetensors `__metadata__` map
    /// under the file's own `dcm_format_version`. Shared by the full decode
    /// and the header-only readers (model catalog, `--derive-model`) so every
    /// reader applies the same version gate — and the same policy-tail
    /// resolution for a pre-v12 file (`recordedPolicyTailPrecision`), so the
    /// catalog shows the tail a load builds.
    static func decodeArchitecture(
        fromMetadata md: [String: String],
        source: String
    ) throws -> (architecture: NetworkArchitecture, format: ArchitectureFormat.DecodeFormat) {
        try decodeArchitecture(fromMetadata: md, source: source, sessionTrainerPolicyTail: nil)
    }

    /// `decodeArchitecture(fromMetadata:source:)` for a session's
    /// `champion.safetensors`: a pre-v12 champion that records no tail takes
    /// `sessionTrainerPolicyTail`, the tail the same session's
    /// `trainer.safetensors` records (PT-D3 rule 4) — the champion is a plain
    /// file and never recorded one, while the process that wrote both ran one
    /// tail. Nil applies rule 1 alone.
    static func decodeArchitecture(
        fromMetadata md: [String: String],
        source: String,
        sessionTrainerPolicyTail: ArchitectureFormat.RecordedPolicyTailPrecision?
    ) throws -> (architecture: NetworkArchitecture, format: ArchitectureFormat.DecodeFormat) {
        guard let archJSON = md[Key.architecture] else { throw IOError.missingArchitecture }
        let version = try ArchitectureFormat.safetensorsFormatVersion(
            metadataValue: md[Key.formatVersion], source: source)
        let recorded: ArchitectureFormat.RecordedPolicyTailPrecision?
        if version < ArchitectureFormat.policyTailPrecisionRequiredFromVersion {
            recorded = try recordedPolicyTailPrecision(fromMetadata: md, formatVersion: version) ?? sessionTrainerPolicyTail
        } else {
            guard md[Key.trainerPolicyTailPrecision] == nil else {
                throw IOError.retiredTrainerPolicyTailPrecisionKey(formatVersion: version, source: source)
            }
            recorded = nil
        }
        let format = ArchitectureFormat.DecodeFormat(
            formatVersion: version, source: source, recordedPolicyTailPrecision: recorded)
        do {
            let architecture = try ArchitectureFormat.makeDecoder(format: format)
                .decode(NetworkArchitecture.self, from: Data(archJSON.utf8))
            return (architecture, format)
        } catch let formatError as ArchitectureFormat.FormatError {
            // Already names the field and the file; keep it intact.
            throw formatError
        } catch {
            throw IOError.badArchitectureJSON(String(describing: error))
        }
    }

    /// The policy tail a pre-v12 file records outside its architecture JSON
    /// (PT-D3 rule 1): its flat `trainer_policy_tail_precision` key (trainer
    /// files from `4582aca0`, and files the PT-D3 header edit approves), else
    /// its lineage record's `configuration.policy_tail_precision` (schema 3),
    /// else nil. Both present and different is refused — the writers of that
    /// era refused to write such a file, so it is damage, and neither value
    /// can be preferred over the other.
    static func recordedPolicyTailPrecision(
        fromMetadata md: [String: String], formatVersion: Int
    ) throws -> ArchitectureFormat.RecordedPolicyTailPrecision? {
        var flat: PolicyTailPrecisionSetting?
        if let raw = md[Key.trainerPolicyTailPrecision] {
            guard let value = PolicyTailPrecisionSetting(rawValue: raw) else {
                throw IOError.malformedRecordedPolicyTailPrecision(key: Key.trainerPolicyTailPrecision, value: raw)
            }
            flat = value
        }
        var configured: PolicyTailPrecisionSetting?
        if let raw = try lineage(fromMetadata: md, formatVersion: formatVersion).record?.configuration.value?.policyTailPrecision {
            guard let value = PolicyTailPrecisionSetting(rawValue: raw) else {
                throw IOError.malformedRecordedPolicyTailPrecision(
                    key: "\(LineageRecord.metadataKey) configuration.policy_tail_precision", value: raw)
            }
            configured = value
        }
        switch (flat, configured) {
        case (.some(let flat), .some(let configured)) where flat != configured:
            throw IOError.policyTailDisagreesWithLineage(flat: flat.rawValue, lineage: configured.rawValue)
        case (.some(let flat), _):
            return ArchitectureFormat.RecordedPolicyTailPrecision(value: flat, recordedIn: Key.trainerPolicyTailPrecision)
        case (.none, .some(let configured)):
            return ArchitectureFormat.RecordedPolicyTailPrecision(
                value: configured, recordedIn: "\(LineageRecord.metadataKey) configuration")
        case (.none, .none):
            return nil
        }
    }

    /// `decode(_:valueHead:)` for bytes read from `source` (a file name used in
    /// format-version errors and the legacy-resolution log line).
    static func decode(_ data: Data, valueHead: ValueHeadDecoding, source: String) throws -> Decoded {
        try decode(data, valueHead: valueHead, source: source, sessionTrainerPolicyTail: nil)
    }

    /// `decode(_:valueHead:source:)` for a session's `champion.safetensors`
    /// (see `decodeArchitecture(fromMetadata:source:sessionTrainerPolicyTail:)`).
    static func decode(
        _ data: Data, valueHead: ValueHeadDecoding, source: String,
        sessionTrainerPolicyTail: ArchitectureFormat.RecordedPolicyTailPrecision?
    ) throws -> Decoded {
        let (tensors, md) = try SafetensorsFile.decode(data)
        // Keep each tensor's stored SHAPE, not just its data: the dimensions are
        // what decide whether `fromTorchLayout` un-transposes correctly, and
        // discarding them here is what left the load guard unable to see a
        // transposed tensor (see the dims check in `inspect`).
        //
        // Identity is the embedded architecture itself (no arch_hash); integrity
        // is content_sha256 (verified in SafetensorsFile). A hand-edited config
        // surfaces as a weight-shape mismatch against the plan in `inspect`.
        var byName: [String: SafetensorsTensor] = [:]
        byName.reserveCapacity(tensors.count)
        for t in tensors { byName[t.name] = t }

        let inspected = try inspect(
            tensorShapes: byName.mapValues(\.shape), metadata: md, source: source,
            sessionTrainerPolicyTail: sessionTrainerPolicyTail)
        let plan = inspected.architecture.weightTensorPlan()

        var weights: [[Float]] = []
        weights.reserveCapacity(inspected.tensorNames.count)
        for (i, name) in inspected.tensorNames.enumerated() {
            guard let tensor = byName[name] else { throw IOError.missingTensor(name) }
            if i < plan.count {
                // Reverse the PyTorch layout back to the engine's native flat order.
                weights.append(Self.fromTorchLayout(kind: plan[i].kind, nativeShape: plan[i].shape, torchData: tensor.data))
            } else {
                weights.append(tensor.data) // velocity: stored native flat
            }
        }

        // Remove the value head's shared offset unless the file is marked as
        // already centered (see `ValueHeadRecentering`). Runs here, on the
        // decoded native-layout values, so every loader — model files,
        // sessions' champion and trainer files, CLIs — sees the same weights.
        let valueHeadCentering: ValueHeadCentering
        switch valueHead {
        case .recenterUnlessMarked:
            valueHeadCentering = try ValueHeadRecentering.apply(
                to: &weights,
                architecture: inspected.architecture,
                includesVelocity: inspected.hasVelocity,
                markedCentered: try ValueHeadRecentering.isMarkedCentered(inspected.valueHeadCenteringMarker)
            )
        case .asStored:
            valueHeadCentering = .keptAsStored
        }

        let file = ModelCheckpointFile(
            modelID: inspected.modelID,
            createdAtUnix: md[Key.createdAt].flatMap { Int64($0) } ?? 0,
            metadata: inspected.metadata,
            weights: weights,
            architecture: inspected.architecture,
            valueHeadCentering: valueHeadCentering,
            architectureFormat: inspected.architectureFormat,
            safetensorsProvenance: inspected.provenance,
            trainingStepReading: inspected.stepReading
        )
        return Decoded(file: file, architecture: inspected.architecture, hasVelocity: inspected.hasVelocity,
                       architectureFormat: inspected.architectureFormat)
    }

    /// Everything a model file's header says, checked as a load checks it.
    struct InspectedHeader {
        let architecture: NetworkArchitecture
        let architectureFormat: ArchitectureFormat.DecodeFormat
        /// The tensors a load reads, in weight order (`tensorNames`).
        let tensorNames: [String]
        let hasVelocity: Bool
        /// The value-head centering marker as stored. Validated only where it
        /// is used — a decode that recenters — so an `.asStored` read (the
        /// numerics audit, derive and graft sources) still opens a file whose
        /// marker is damaged, as it did before `inspect` existed.
        let valueHeadCenteringMarker: String?
        let metadata: ModelCheckpointMetadata
        let modelID: String
        let provenance: ModelCheckpointFile.SafetensorsProvenance
        let stepReading: ModelFileStepReading
    }

    /// Every rule of a model-file load that needs only the header: the
    /// architecture (format-version gates, legacy resolutions); each tensor the
    /// plan names present, with the plan's element count and dimensions
    /// (`[out, in]` vs `[in, out]` included — a transposed tensor is refused,
    /// not silently scrambled); the value-head centering marker (as stored); the trainer
    /// schedule and gradient-norm history (and that a schedule comes with
    /// velocity); the lineage record; `training_step` and the step reading;
    /// the model ID. `decode` runs it before touching tensor data and
    /// `ModelDescription` runs it on a header alone (`SafetensorsFile.readHeader`),
    /// so a description and a load can never disagree about a header.
    ///
    /// `tensorShapes` maps each tensor name to its stored shape; the header
    /// parse has already checked each shape against its byte range.
    static func inspect(
        header: SafetensorsFile.Header, source: String,
        sessionTrainerPolicyTail: ArchitectureFormat.RecordedPolicyTailPrecision?
    ) throws -> InspectedHeader {
        var shapes: [String: [Int]] = [:]
        for entry in header.entries {
            guard shapes.updateValue(entry.shape, forKey: entry.name) == nil else {
                throw IOError.duplicateTensor(entry.name)
            }
        }
        return try inspect(tensorShapes: shapes, metadata: header.metadata, source: source,
                           sessionTrainerPolicyTail: sessionTrainerPolicyTail)
    }

    /// `inspect(header:source:sessionTrainerPolicyTail:)` over each tensor's
    /// stored shape, for `decode`, which already holds the tensors.
    static func inspect(
        tensorShapes: [String: [Int]], metadata md: [String: String], source: String,
        sessionTrainerPolicyTail: ArchitectureFormat.RecordedPolicyTailPrecision?
    ) throws -> InspectedHeader {
        let (architecture, architectureFormat) = try decodeArchitecture(
            fromMetadata: md, source: source, sessionTrainerPolicyTail: sessionTrainerPolicyTail)

        let velocityNames = Set(tensorShapes.keys.filter { $0.hasPrefix("opt.") && $0.hasSuffix(".velocity") })
        let hasVelocity = !velocityNames.isEmpty
        // A trainer file's velocity set must be exactly one layout's
        // (`TrainerVelocityLayout`: every trainable, or every trainable but
        // the Engram tables for a trainer without table momentum). Any other
        // set — a velocity missing, or one no trainable has — is refused
        // here, never read as the nearest layout with the odd tensor ignored.
        let velocityLayout: TrainerVelocityLayout? = hasVelocity
            ? try TrainerVelocityLayout(velocityTensorNames: velocityNames, architecture: architecture)
            : nil
        let names = tensorNames(for: architecture, velocityLayout: velocityLayout)
        let velocityElementCounts: [Int] = {
            guard let velocityLayout else { return [] }
            let trainables = architecture.trainableTensorPlan()
            return velocityLayout.velocityTrainableIndices(architecture).map { trainables[$0].elementCount }
        }()
        let plan = architecture.weightTensorPlan()

        // Pass 1 — element counts, across EVERY plan position before any
        // dimension is judged.
        //
        // The file's per-tensor element count (validated against its own header
        // shape in `SafetensorsFile.parseHeader`) must also agree with the
        // embedded architecture's plan — they are two independent shape sources
        // and `fromTorchLayout` indexes by the plan's dims. A mismatch
        // (hand-edited config, buggy external writer) would otherwise run
        // `transpose2D` off the end of the data; surface it as a clean error so
        // the embedded arch stays the single source of truth for what shapes we
        // accept.
        //
        // Deliberately a separate pass rather than folded into the one below: a
        // truncated or overlong tensor is a grosser failure than a mis-declared
        // shape, so it should be reported wherever it sits. Interleaved, a
        // dimension complaint about position 0 would mask a truncated tensor at
        // position 90 and send the reader chasing the wrong thing.
        func elementCount(_ shape: [Int]) -> Int { shape.reduce(1, *) }
        for (i, name) in names.enumerated() where i < plan.count {
            guard let shape = tensorShapes[name] else { throw IOError.missingTensor(name) }
            guard elementCount(shape) == plan[i].elementCount else {
                throw IOError.tensorShapeMismatch(
                    name: name, expected: plan[i].elementCount, got: elementCount(shape)
                )
            }
        }
        // A velocity tensor holds exactly its trainable's element count (it
        // is stored flat, so only the count can be checked).
        for (position, name) in names.dropFirst(plan.count).enumerated() {
            guard let shape = tensorShapes[name] else { throw IOError.missingTensor(name) }
            guard elementCount(shape) == velocityElementCounts[position] else {
                throw IOError.tensorShapeMismatch(
                    name: name, expected: velocityElementCounts[position], got: elementCount(shape))
            }
        }
        for (i, name) in names.enumerated() {
            guard let shape = tensorShapes[name] else { throw IOError.missingTensor(name) }
            guard i < plan.count else { continue }
            // Count alone is not sufficient. `fromTorchLayout` un-transposes a
            // `.linear` using the PLAN's dims, so a tensor stored `[in, out]`
            // instead of `[out, in]` has an identical element count, sails past
            // the check above, and comes back silently scrambled. Compare the
            // stored dimensions against what this position is supposed to look
            // like in torch layout. Squeezed, so a writer that spells a bias
            // `[1, C, 1, 1]` rather than `[C]` is still accepted — the axes that
            // carry no values are not worth rejecting a file over.
            let expectedDims = WeightTensorSpec.squeeze(Self.torchShape(for: plan[i]))
            guard WeightTensorSpec.squeeze(shape) == expectedDims else {
                throw IOError.tensorDimsMismatch(name: name, expected: Self.torchShape(for: plan[i]), got: shape)
            }
        }

        let trainerSchedule = try TrainerScheduleState.decode(fromMetadata: md)
        if trainerSchedule != nil && !hasVelocity {
            throw IOError.trainerScheduleWithoutVelocity
        }
        // Decoded on its own: a trainer file written before the relative cap
        // has the schedule keys but no history, and reads as such (nil).
        let trainerGradNormHistory = try GradientNormHistory.decode(fromMetadata: md)
        if let history = trainerGradNormHistory {
            guard let schedule = trainerSchedule else { throw IOError.gradNormHistoryWithoutTrainerSchedule }
            try history.checkEnds(atTrainerClock: schedule.completedTrainSteps)
        }
        let fileLineage = try lineage(fromMetadata: md, formatVersion: architectureFormat.formatVersion)
        let provenance = ModelCheckpointFile.SafetensorsProvenance(
            contentSHA256: md[SafetensorsFile.contentHashKey],
            lineage: fileLineage,
            derivationHistory: try LineageTracker.ParentFile.derivationHistory(lineage: fileLineage, metadata: md)
        )
        let metadata = ModelCheckpointMetadata(
            creator: md[Key.creator] ?? "",
            trainingStep: try trainingStep(fromMetadata: md, source: source),
            parentModelID: md[Key.parentModelID] ?? "",
            notes: md[Key.notes] ?? "",
            trainerSchedule: trainerSchedule,
            trainerGradNormHistory: trainerGradNormHistory
        )
        // What `training_step` means in this file (format v11 or its
        // writer's meaning before), checked against the trainer clock from
        // v11. A file before v11 that states a step is flagged through the
        // same legacy log as its architecture resolutions, so its loader
        // writes one `[ARCH]` line for both.
        let stepReading = try ModelFileStepReading.reading(
            formatVersion: architectureFormat.formatVersion,
            creator: metadata.creator,
            statedTrainingStep: metadata.trainingStep,
            trainerCompletedSteps: trainerSchedule?.completedTrainSteps,
            recordSteps: { fileLineage.record?.steps },
            source: source)
        if let legacy = stepReading.legacyResolution {
            architectureFormat.legacyLog.record(legacy)
        }
        return InspectedHeader(
            architecture: architecture, architectureFormat: architectureFormat, tensorNames: names,
            hasVelocity: hasVelocity, valueHeadCenteringMarker: md[ValueHeadRecentering.metadataKey],
            metadata: metadata,
            modelID: try requiredModelID(fromMetadata: md, source: source), provenance: provenance,
            stepReading: stepReading)
    }

    // MARK: - Lineage

    /// The lineage a safetensors `__metadata__` map carries, under the file's
    /// own format version: required (and decoded strictly) from
    /// `ArchitectureFormat.lineageRequiredFromVersion`, reported unrecorded
    /// for older files. Shared by `inspect` (so by the full decode and
    /// `--describe-model`) and the header-only parent reader.
    static func lineage(fromMetadata md: [String: String], formatVersion: Int) throws -> LineageRecord.Presence {
        guard formatVersion >= ArchitectureFormat.lineageRequiredFromVersion else {
            return .unrecorded(formatVersion: formatVersion)
        }
        guard let text = md[LineageRecord.metadataKey] else {
            throw IOError.missingLineage(formatVersion: formatVersion)
        }
        do {
            return .recorded(try LineageRecord.decode(jsonText: text))
        } catch {
            throw IOError.malformedLineage(String(describing: error))
        }
    }

    /// Header-only read of a safetensors model file's identity and lineage:
    /// model ID, content hash, the step it records as a parent (its step
    /// reading's `trainerStepOrStatedStep`: the trainer step where the file
    /// records one, else the step it states) and lineage, with no tensor
    /// decode.
    static func readParentFile(at url: URL) throws -> LineageTracker.ParentFile {
        try readParentFile(fromMetadata: try ModelFileCatalog.headerMetadata(at: url), source: url.lastPathComponent)
    }

    /// `readParentFile(at:)` over a header's `__metadata__` already read, so
    /// a caller that needs other keys of the same header reads it once.
    /// `source` names the file in errors.
    static func readParentFile(fromMetadata md: [String: String], source: String) throws -> LineageTracker.ParentFile {
        let version = try ArchitectureFormat.safetensorsFormatVersion(
            metadataValue: md[Key.formatVersion], source: source)
        let modelID = try requiredModelID(fromMetadata: md, source: source)
        let fileLineage = try lineage(fromMetadata: md, formatVersion: version)
        return LineageTracker.ParentFile(
            modelID: modelID,
            contentSHA256: md[SafetensorsFile.contentHashKey],
            trainerCompletedSteps: try trainingStepReading(fromMetadata: md, source: source).trainerStepOrStatedStep,
            lineage: fileLineage,
            derivationHistory: try LineageTracker.ParentFile.derivationHistory(lineage: fileLineage, metadata: md)
        )
    }

    /// A file's `training_step`, nil when it states none. A value that is
    /// present but not an integer is an error, never read as absent.
    static func trainingStep(fromMetadata md: [String: String], source: String) throws -> Int? {
        guard let raw = md[Key.trainingStep] else { return nil }
        guard let value = Int(raw) else {
            throw IOError.malformedTrainingStep(raw, source: source)
        }
        return value
    }

    /// A file's `model_id`. A file without one (or with an empty one) has
    /// no identity to record as anyone's parent or to load a network
    /// under, so it is refused rather than read as an empty ID.
    static func requiredModelID(fromMetadata md: [String: String], source: String) throws -> String {
        guard let modelID = md[Key.modelID], !modelID.isEmpty else {
            throw IOError.missingModelID(source: source)
        }
        return modelID
    }

    // MARK: - Resume provenance

    /// Where a corpus-replay checkpoint stood in its corpus. Read from the
    /// file's lineage record, or — for a file written before lineage — from
    /// the `replay_*` / `built_by_*` keys corpus replay wrote then.
    struct ReplayResumeMetadata: Sendable {
        var corpusID: String
        /// Where the corpus was when the checkpoint was written — a hint;
        /// the corpus is matched by `corpusID`. Nil when a file written
        /// before lineage does not record it.
        var corpusPath: String?
        var nextGameIndex: Int
        var epoch: Int
        /// Positions in the replay buffer at the save, and its capacity.
        /// Nil when a file written before lineage does not record them.
        var populatedPlies: Int?
        var capacity: Int?
        var builtByBuild: Int?
        var builtByGit: String?
    }

    /// Why a file cannot be exact-resumed by corpus replay.
    enum ReplayResumeError: Error, CustomStringConvertible {
        case noCorpusPosition(file: String)
        case noLegacyResumeMetadata(file: String)
        /// A file written before lineage names its corpus but not this
        /// part of its position.
        case legacyKeyMissing(file: String, key: String)
        /// A file written before lineage holds `value` for `key`, which is
        /// not an integer.
        case legacyKeyMalformed(file: String, key: String, value: String)

        var description: String {
            switch self {
            case .noCorpusPosition(let file):
                return "\(file) carries a lineage without a corpus position (not a corpus-replay checkpoint)"
            case .noLegacyResumeMetadata(let file):
                return "\(file) carries no replay_* resume metadata (not a corpus-replay checkpoint)"
            case let .legacyKeyMissing(file, key):
                return "\(file) names its corpus (replay_corpus_id) but has no \(key), so where it stood in the "
                    + "corpus is unknown"
            case let .legacyKeyMalformed(file, key, value):
                return "\(file) has \(key) \"\(value)\", which is not an integer"
            }
        }
    }

    /// Where a corpus-replay checkpoint stood in its corpus: from its
    /// lineage record (`fed.corpus`) when it has one, else — for a file
    /// written before lineage — from the legacy `replay_*` keys. The header
    /// is read once, for both.
    static func replayResumePoint(at url: URL) throws -> ReplayResumeMetadata {
        let md = try ModelFileCatalog.headerMetadata(at: url)
        let parent = try readParentFile(fromMetadata: md, source: url.lastPathComponent)
        switch parent.lineage {
        case .recorded(let record):
            guard let corpus = record.fed.corpus else {
                throw ReplayResumeError.noCorpusPosition(file: url.lastPathComponent)
            }
            return ReplayResumeMetadata(
                corpusID: corpus.corpusIdentity.firstCorpusID,
                corpusPath: corpus.corpusIdentity.firstCorpusPath,
                nextGameIndex: corpus.nextGameIndex,
                epoch: corpus.epoch,
                populatedPlies: corpus.populatedPlies,
                capacity: corpus.bufferCapacity,
                builtByBuild: record.build.buildNumber,
                builtByGit: record.build.gitHash
            )
        case .unrecorded:
            guard let legacy = try legacyResumeMetadata(fromMetadata: md, file: url.lastPathComponent) else {
                throw ReplayResumeError.noLegacyResumeMetadata(file: url.lastPathComponent)
            }
            return legacy
        }
    }

    /// The resume point a file written before lineage records in its
    /// `replay_*` / `built_by_*` header keys, or nil when it names no corpus
    /// (`replay_corpus_id`; not a corpus-replay checkpoint). The position
    /// (`replay_next_game_index`, `replay_epoch`) is required: a missing or
    /// non-integer one throws, never reads as game 0 of epoch 0, which would
    /// silently retrain the corpus from its start. The buffer fill and
    /// capacity and the build number are nil when absent and throw when
    /// present but not an integer.
    static func legacyResumeMetadata(fromMetadata md: [String: String], file: String) throws -> ReplayResumeMetadata? {
        guard let corpusID = md["replay_corpus_id"] else { return nil }
        func optionalInt(_ key: String) throws -> Int? {
            guard let text = md[key] else { return nil }
            guard let value = Int(text) else {
                throw ReplayResumeError.legacyKeyMalformed(file: file, key: key, value: text)
            }
            return value
        }
        func requiredInt(_ key: String) throws -> Int {
            guard let value = try optionalInt(key) else {
                throw ReplayResumeError.legacyKeyMissing(file: file, key: key)
            }
            return value
        }
        return ReplayResumeMetadata(
            corpusID: corpusID,
            corpusPath: md["replay_corpus_path"],
            nextGameIndex: try requiredInt("replay_next_game_index"),
            epoch: try requiredInt("replay_epoch"),
            populatedPlies: try optionalInt("replay_populated_plies"),
            capacity: try optionalInt("replay_capacity"),
            builtByBuild: try optionalInt("built_by_build"),
            builtByGit: md["built_by_git"]
        )
    }

    // MARK: - PyTorch layout transforms

    /// Native engine layout -> PyTorch state_dict layout (for the on-disk file).
    /// Only Linear weights need a data transpose; biases reshape to 1-D; conv
    /// (OIHW) and BN params ([C]) already match torch.
    /// The shape a plan entry takes ON DISK, in PyTorch state_dict layout.
    ///
    /// Single definition shared by the writer (`toTorchLayout`) and the
    /// load-time dimension guard in `decode`, so the two cannot drift apart —
    /// a guard computing "expected" differently from how the file is actually
    /// written would either reject valid files or wave through the very
    /// transposition it exists to catch.
    static func torchShape(kind: WeightKind, nativeShape: [Int]) -> [Int] {
        switch kind {
        case .linear:
            return [nativeShape[1], nativeShape[0]]   // native [in, out] -> torch [out, in]
        case .bias:
            return [nativeShape.reduce(1, *)]         // [1,N,1,1] / [1,N] -> [N]
        case .conv, .bnAffine, .bnRunningStat, .scalar, .embeddingTable:
            return nativeShape                        // embedding [rows, width] = torch nn.Embedding.weight
        }
    }

    static func torchShape(for spec: WeightTensorSpec) -> [Int] {
        torchShape(kind: spec.kind, nativeShape: spec.shape)
    }

    static func toTorchLayout(kind: WeightKind, nativeShape: [Int], data: [Float]) -> (shape: [Int], data: [Float]) {
        let shape = torchShape(kind: kind, nativeShape: nativeShape)
        switch kind {
        case .linear:
            // native [in, out] -> torch [out, in]
            return (shape, transpose2D(data, rows: nativeShape[0], cols: nativeShape[1]))
        case .bias, .conv, .bnAffine, .bnRunningStat, .scalar, .embeddingTable:
            return (shape, data)
        }
    }

    /// PyTorch layout -> native engine flat order (for loading into the graph,
    /// and for weight initialization, which draws in the on-disk order).
    static func fromTorchLayout(kind: WeightKind, nativeShape: [Int], torchData: [Float]) -> [Float] {
        switch kind {
        case .linear:
            // torch [out, in] -> native [in, out]
            let inDim = nativeShape[0]
            let outDim = nativeShape[1]
            return transpose2D(torchData, rows: outDim, cols: inDim)
        case .conv, .bias, .bnAffine, .bnRunningStat, .scalar, .embeddingTable:
            return torchData                       // count preserved; flat load is shape-agnostic
        }
    }

    /// Transpose a row-major `rows × cols` matrix (flat) to its `cols × rows`
    /// transpose (flat): out[c*rows + r] = flat[r*cols + c].
    private static func transpose2D(_ flat: [Float], rows: Int, cols: Int) -> [Float] {
        var out = [Float](repeating: 0, count: rows * cols)
        for r in 0..<rows {
            let base = r * cols
            for c in 0..<cols {
                out[c * rows + r] = flat[base + c]
            }
        }
        return out
    }
}
