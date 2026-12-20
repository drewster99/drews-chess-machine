import CryptoKit
import Foundation

/// A10's pairwise and cumulative ablations
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, A10):
///
/// ```
/// DrewsChessMachine --ablation-choose-pairs <map run folder> --ablation-pairs-out <new pairs.json>
///     [--ablation-method zero|mean|both] [--ablation-pairs-seed <n>]
///     [--ablation-cost-tolerance <fraction>] [--ablation-cost-matched-nulls <k>]
/// DrewsChessMachine --ablation-pairs <pairs.json> --ablation-out <folder>
///     [--ablation-set large|wide|200 | --probe-set-file <set.json>]
///     [--ablation-reference-corpus <id or folder>] [--ablation-reference-positions <n>] [--resume]
/// ```
///
/// `--ablation-choose-pairs` (CPU) reads the map's selection-half
/// similarity (`similarity/<method>.selection.bin`, `--ablation-similarity
/// --ablation-puzzle-subset selection`) and picks, per method, pairs among
/// the costliest units (correlated, anticorrelated, unrelated), random null
/// pairs from the same two sites and method, cost-matched null pairs (per
/// chosen pair, `--ablation-cost-matched-nulls` random pairs of the same sites
/// and method whose units' single-unit costs lie within
/// `--ablation-cost-tolerance` of the chosen units'; plain nulls are mostly
/// weak units, so they cannot tell a pair's interaction from its units'
/// cost), and cumulative top-k curves with random-k curves from the same
/// sites (`AblationPairChoice`).
///
/// `--ablation-pairs` (GPU) runs them as a new run (`AblationInterventionRun`,
/// kind `pairs`): one network per site set, each with its own intact pass
/// against production; per pair the arms A, B and A+B on that network; per
/// curve the arms k = 1…8. Map records are never reused. At the end it
/// writes `interactions.jsonl` (per pair, on the evaluation half: the mean
/// interaction on Δ NLL and Δ frozen margin with standard errors, the solve
/// changes against independence per category, and, for a chosen pair, where
/// its mean interaction falls among its plain nulls and among the
/// cost-matched nulls drawn for it), `curves.jsonl` (per curve and k, the
/// evaluation half's solve change and mean Δ NLL) and `summary.json` (with
/// the per-method, per-kind aggregate against both null kinds).
/// A network whose intact pass is outside the 1-in-1,000 rule is skipped and
/// named (its arms would measure another network).
///
/// Exit status: 0 done; 220 usage; 221 map or pairs file unusable; 222 model
/// unusable; 223 output folder unusable; 224 set or reference unusable; 225 a
/// pass failed; 226 a network skipped (intact outside tolerance).
enum AblationPairsCLI {
    static let chooseFlag = "--ablation-choose-pairs"
    static let chooseOutFlag = "--ablation-pairs-out"
    static let seedFlag = "--ablation-pairs-seed"
    static let runFlag = "--ablation-pairs"
    /// The cost-matched nulls' relative tolerance (`AblationPairChoice.CostTolerance.relative`).
    static let costToleranceFlag = "--ablation-cost-tolerance"
    /// Cost-matched nulls drawn per chosen pair.
    static let costMatchedNullsFlag = "--ablation-cost-matched-nulls"
    static let defaultSeed: UInt64 = 0x4131_3050_4149_5253

    private enum ExitCode: Int32 {
        case usage = 220
        case inputUnusable = 221
        case modelUnusable = 222
        case outputUnusable = 223
        case setUnusable = 224
        case passFailed = 225
        case networkSkipped = 226
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[PAIRS] " + message + "\n").utf8))
        SessionLogger.shared.log("[PAIRS] " + message)
    }

    static func methods(_ raw: String?) throws -> [AblationMapCLI.Method] {
        switch raw ?? "both" {
        case "zero": return [.zero]
        case "mean": return [.mean]
        case "both": return [.zero, .mean]
        case let other: throw InsightCLIArguments.UsageError(message: "\(AblationMapCLI.methodFlag) zero|mean|both, not '\(other)'")
        }
    }

    @MainActor
    static func handleIfRequested(rawArgs: [String]) {
        if rawArgs.contains(chooseFlag) {
            SessionLogger.shared.start()
            choose(rawArgs)
        }
        if rawArgs.contains(runFlag) {
            SessionLogger.shared.start()
            run(rawArgs)
        }
    }

    // MARK: - Choosing

    private static func choose(_ rawArgs: [String]) -> Never {
        let mapURL: URL
        let outURL: URL
        let chosenMethods: [AblationMapCLI.Method]
        let seed: UInt64
        let tolerance: AblationPairChoice.CostTolerance
        let costMatchedNullsPerChosenPair: Int
        do {
            let arguments = try InsightCLIArguments(rawArgs, command: chooseFlag,
                                                    valueFlags: [chooseFlag, chooseOutFlag, AblationMapCLI.methodFlag, seedFlag,
                                                                 costToleranceFlag, costMatchedNullsFlag])
            tolerance = AblationPairChoice.CostTolerance(
                relative: try relativeCostTolerance(arguments.values[costToleranceFlag]),
                minimumPuzzles: AblationPairChoice.minimumCostTolerancePuzzles)
            costMatchedNullsPerChosenPair = try arguments.positiveInt(
                costMatchedNullsFlag, defaultValue: AblationPairChoice.defaultCostMatchedNullsPerChosenPair)
            mapURL = try arguments.url(chooseFlag)
            outURL = try arguments.url(chooseOutFlag)
            chosenMethods = try methods(arguments.values[AblationMapCLI.methodFlag])
            if let raw = arguments.values[seedFlag] {
                guard let parsed = UInt64(strictDecimal: raw) else {
                    throw InsightCLIArguments.UsageError(message: "\(seedFlag) takes a whole number, not '\(raw)'")
                }
                seed = parsed
            } else {
                seed = defaultSeed
            }
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        do {
            // The map's lock is held from the similarity checks to the plan's
            // publication, so no pass recorded meanwhile can make the plan's
            // similarity stale after it was checked.
            let lock = try AblationRunFolder.lockExistingRun(mapURL)
            defer { withExtendedLifetime(lock) {} }
            let opened = try OpenedMap.open(mapURL)
            let model = try opened.loadModel()
            guard let modelPath = opened.stored.manifest["model_path"] as? String,
                  let set = opened.stored.manifest["set"] as? [String: Any], let setID = set["id"] as? String else {
                throw AblationRunFolder.FolderError.manifest("the map names no model path or set")
            }
            let sitesByUnit = Dictionary(uniqueKeysWithValues: model.units.map { ($0.name, $0.site) })
            var pairs: [AblationPairPlan.Pair] = []
            var curves: [AblationPairPlan.Curve] = []
            var digests: [String: String] = [:]
            var costMatchEntries: [AblationPairPlan.CostMatch.Entry] = []
            var streams: [String: String] = [:]
            let selectionRows = AblationPuzzleHalf.rows(of: .selection, in: opened.puzzles.puzzles)
            for method in chosenMethods {
                let url = AblationSimilarity.fileURL(runFolder: mapURL, method: method, subset: .selection)
                // One read: the bytes hashed are the bytes decoded.
                let data = try Data(contentsOf: url)
                let file = try AblationSimilarity.read(data: data, path: url.path)
                // The similarity browser's two rules, not a second copy: the
                // file describes this map's method on the selection half of
                // its set and model (`mismatch`), and lists exactly the
                // records the writer would read now (`staleRecords` against
                // the writer's record list: the chooser always has the model).
                let expected = AblationSimilarity.Expectation(
                    method: method.rawValue, subset: .selection, setFingerprintSHA256: opened.puzzles.setFingerprintSHA256,
                    puzzleRows: selectionRows, modelFileSHA256: model.identity.fileSHA256)
                if let mismatch = AblationSimilarity.mismatch(of: file.header, expected: expected) {
                    throw AblationRunFolder.FolderError.mismatch(
                        "\(url.path) is not this map's \(method.rawValue) similarity on the selection half: \(mismatch)")
                }
                let stale = try AblationSimilarity.staleRecords(
                    of: file.header, method: method, passesFolder: mapURL.appendingPathComponent("passes"),
                    against: .writerRecordFiles(try opened.writerRecordFiles(model: model, method: method)))
                guard stale.isEmpty else {
                    throw AblationRunFolder.FolderError.mismatch(
                        "\(url.path) was computed from records that changed since (\(stale.count): "
                        + "\(stale.prefix(3).joined(separator: ", "))\(stale.count > 3 ? ", …" : "")); "
                        + "run --ablation-similarity again")
                }
                digests[method.rawValue] = AblationRunFolder.hex(SHA256.hash(data: data))
                let units = try file.header.units.map { unit -> AblationPairChoice.UnitInfo in
                    guard let site = sitesByUnit[unit.name], site.description == unit.site else {
                        throw AblationRunFolder.FolderError.manifest("\(unit.name) is not a unit of site \(unit.site) in the map's model")
                    }
                    return AblationPairChoice.UnitInfo(name: unit.name, site: site, index: unit.index, lost: unit.lost,
                                                       gained: unit.gained, defined: unit.defined,
                                                       residualDefined: unit.residualDefined, space: unit.space)
                }
                let chosen = try AblationPairChoice.choose(method: method.rawValue, units: units, residual: file.residual,
                                                       raw: file.raw, seed: seed &+ UInt64(method == .zero ? 0 : 1))
                pairs += chosen.pairs
                curves += chosen.curves
                say("\(method.rawValue): \(chosen.pairs.filter(\.kind.isChosen).count) chosen pairs, "
                    + "\(chosen.pairs.filter { $0.kind == .null }.count) nulls, \(chosen.curves.count) curves")
                // Cost-matched nulls, from the method's own stream: the plain
                // nulls and curves above are unchanged by them.
                let matched = try AblationPairChoice.costMatchedNulls(
                    method: method.rawValue, units: units, residual: file.residual, raw: file.raw, pairs: chosen.pairs,
                    tolerance: tolerance, nullsPerChosenPair: costMatchedNullsPerChosenPair, seed: seed)
                pairs += matched.nulls
                costMatchEntries += matched.entries
                streams[method.rawValue] = DCMStream.ablationCostMatchedNull(method: method.rawValue).name
                let short = matched.entries.filter { $0.drawn < costMatchedNullsPerChosenPair }
                let shortNames: [String] = short.prefix(5).map { "\($0.pair): \($0.candidates)" }
                let shortList: String = short.isEmpty
                    ? "" : " (\(shortNames.joined(separator: ", "))\(short.count > 5 ? ", …" : ""))"
                say("\(method.rawValue): \(matched.nulls.count) cost-matched nulls; \(short.count) of \(matched.entries.count) "
                    + "chosen pairs have fewer than \(costMatchedNullsPerChosenPair) matching candidates\(shortList)")
            }
            // The positions the map's mean passes were taken over: a schema-2
            // map records their digest; a schema-1 map (maps 1-4) recorded
            // only a recipe, whose digest its `means` product (regenerated and
            // checked against the legacy means) records. Nil when neither
            // exists; a zero-only plan needs none.
            let mapReference: String?
            if let sample = opened.stored.manifest["reference_sample"] as? [String: Any],
               let digest = sample["positions_sha256"] as? String {
                mapReference = digest
            } else if let means = try AblationRunFolder.analysisProduct(
                named: .means, schema: AblationRunFolder.MeansPayload.schema, payload: AblationRunFolder.MeansPayload.self,
                runFolder: mapURL, run: opened.stored) {
                mapReference = means.payload.positionsSHA256
            } else {
                mapReference = nil
            }
            let plan = AblationPairPlan(
                schema: AblationPairPlan.currentSchema, mapRun: mapURL.path, modelPath: modelPath, modelFileSHA256: model.identity.fileSHA256,
                setID: setID, setFingerprintSHA256: opened.puzzles.setFingerprintSHA256, puzzles: opened.puzzles.puzzles.count,
                split: AblationPuzzleHalf.rule, seed: seed, similaritySHA256: digests,
                mapReferencePositionsSHA256: mapReference, pairs: pairs, curves: curves,
                costMatch: AblationPairPlan.CostMatch(
                    rule: tolerance.recordedRule, relativeTolerance: tolerance.relative,
                    minimumTolerancePuzzles: tolerance.minimumPuzzles, nullsPerChosenPair: costMatchedNullsPerChosenPair,
                    streams: streams, streamDerivation: DCMRandomStreams.derivationVersion, entries: costMatchEntries))
            if plan.needsMeans && mapReference == nil {
                say("note: the map recorded no reference sample, so the mean arms' sample cannot be checked against it")
            }
            _ = try FileSafety.publishNewFile(try plan.encoded(), to: outURL)
            say("wrote \(outURL.path)")
        } catch {
            fail("error: \(error.localizedDescription)", code: .inputUnusable)
        }
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    /// `--ablation-cost-tolerance`: a finite fraction above 0, or the
    /// default when the flag is absent.
    static func relativeCostTolerance(_ raw: String?) throws -> Double {
        guard let raw else { return AblationPairChoice.defaultRelativeCostTolerance }
        guard let value = Double(raw), value.isFinite, value > 0 else {
            throw InsightCLIArguments.UsageError(message: "\(costToleranceFlag) takes a fraction above 0 (e.g. 0.25), not '\(raw)'")
        }
        return value
    }

    // MARK: - Running

    @MainActor
    private static func run(_ rawArgs: [String]) -> Never {
        let planURL: URL
        let outURL: URL
        let set: AblationMapCLI.PuzzleSet
        let referenceCorpus: String?
        let referencePositions: Int
        let resume: Bool
        let chunkPositions: Int
        do {
            let arguments = try InsightCLIArguments(
                rawArgs, command: runFlag,
                valueFlags: [runFlag, AblationMapCLI.outFlag, AblationMapCLI.setFlag, ProbeModelCLI.setFileFlag,
                             AblationMapCLI.referenceCorpusFlag, AblationMapCLI.referencePositionsFlag,
                             AblationInterventionRun.chunkFlag],
                switchFlags: [AblationMapCLI.resumeFlag])
            planURL = try arguments.url(runFlag)
            outURL = try arguments.url(AblationMapCLI.outFlag)
            set = try AblationAffineCLI.puzzleSet(arguments)
            referenceCorpus = arguments.values[AblationMapCLI.referenceCorpusFlag]
            referencePositions = try arguments.positiveInt(AblationMapCLI.referencePositionsFlag,
                                                           defaultValue: AblationMapCLI.defaultReferencePositions)
            resume = arguments.switches.contains(AblationMapCLI.resumeFlag)
            chunkPositions = try arguments.chunkPositions(AblationInterventionRun.chunkFlag,
                                                       defaultValue: ProbeModelCLI.forwardChunkPositions)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        let planData: Data
        let plan: AblationPairPlan
        do {
            planData = try Data(contentsOf: planURL)
            plan = try AblationPairPlan.read(planData)
        } catch {
            fail("error: \(planURL.path): \(error.localizedDescription)", code: .inputUnusable)
        }
        if plan.needsMeans && referenceCorpus == nil {
            fail("error: the plan has mean-ablation arms: \(AblationMapCLI.referenceCorpusFlag) is required", code: .usage)
        }
        let made: (inputs: AblationInterventionRun.Inputs, battery: ProbeModelCLI.ProbeBattery, reference: [String: Any]?)
        do {
            made = try AblationInterventionRun.makeInputs(modelURL: URL(fileURLWithPath: plan.modelPath), set: set,
                                                          referenceCorpus: referenceCorpus,
                                                          referencePositions: referencePositions,
                                                          chunkPositions: chunkPositions)
        } catch {
            fail("error: \(error.localizedDescription)", code: .modelUnusable)
        }
        let inputs = made.inputs
        guard inputs.modelFileSHA256 == plan.modelFileSHA256 else {
            fail("error: \(plan.modelPath) is not the model the pairs were chosen on (SHA-256)", code: .modelUnusable)
        }
        guard made.battery.testSet.fingerprintSHA256 == plan.setFingerprintSHA256, inputs.probes.count == plan.puzzles else {
            fail("error: the puzzle set is not the one the pairs were chosen on", code: .setUnusable)
        }
        do {
            let runReference = made.reference?["positions_sha256"] as? String
            if try plan.checkReferenceSample(runPositionsSHA256: runReference) == .mapUnrecorded {
                say("note: the map recorded no reference sample; the mean arms use \(runReference ?? "-"), unchecked against it")
            }
        } catch {
            fail("error: \(AblationMapCLI.referenceCorpusFlag): \(error.localizedDescription)", code: .setUnusable)
        }
        let unitsByName: [String: AblationMapCLI.Unit]
        do {
            unitsByName = try AblationInterventionRun.unitsByName(inputs.file.architecture)
        } catch {
            fail("error: \(error.localizedDescription)", code: .modelUnusable)
        }
        let manifest: [String: Any] = [
            AblationInterventionRun.kindKey: AblationInterventionRun.Kind.pairs.rawValue,
            "model_path": plan.modelPath, "model_file_sha256": plan.modelFileSHA256,
            "pairs_file_sha256": AblationRunFolder.hex(SHA256.hash(data: planData)),
            "set": ["id": made.battery.label, "fingerprint_sha256": plan.setFingerprintSHA256, "puzzles": plan.puzzles],
            "split": AblationPuzzleHalf.rule, "reference_sample": AblationMapCLI.json(made.reference),
            "build": BuildInfo.buildNumber, "git": BuildInfo.gitHash, "record_schema": Int(AblationPassRecord.schema),
            "chunk_positions": chunkPositions,
        ]
        // The plan, checked against this model before anything is written:
        // every unit exists and takes its method, every site set is its
        // units', curve IDs are file-name components, and no two arms share
        // a name on one network with different units.
        var siteSets: [String: AblationSiteSet] = [:]
        let armsBySiteSet: [String: [AblationPairArms.Arm]]
        do {
            siteSets = try plan.validatedSiteSets(units: unitsByName)
            armsBySiteSet = try AblationPairArms.arms(of: plan)
        } catch {
            fail("error: \(planURL.path): \(error.localizedDescription)", code: .inputUnusable)
        }

        let lock: FileHandle
        do {
            lock = try AblationInterventionRun.openFolder(
                outURL, resume: resume, manifest: manifest,
                identityKeys: ["model_file_sha256", "pairs_file_sha256", "set", "reference_sample", "build", "chunk_positions"])
            let copy = outURL.appendingPathComponent("pairs.json")
            // The run's copy of its plan, written whole or not at all; a
            // resume finishes a copy an interrupted run never wrote and
            // refuses one that is not the plan's bytes.
            if try FileSafety.existingItem(at: copy) == nil {
                _ = try FileSafety.publishNewFile(planData, to: copy)
            } else if try Data(contentsOf: copy) != planData {
                throw AblationRunFolder.FolderError.mismatch("\(copy.path) is not this plan")
            }
        } catch {
            fail("error: \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }

        // The evaluation half, and the products gathered network by network
        // (nulls are matched within a site set, so a network's results need
        // only its own records).
        let evaluation = AblationPuzzleHalf.rows(
            of: .evaluation, ids: AblationPuzzleHalf.ids(of: inputs.probes, metadata: made.battery.puzzleMetadata))
        let categories = inputs.probes.map(\.category.rawValue)
        var interactions: [AblationPairResults.Interaction] = []
        var curvePoints: [AblationPairResults.CurvePoint] = []
        var skipped: [String] = []
        var ran = 0
        var armsMeasured = 0
        let started = Date()
        for name in siteSets.keys.sorted() {
            guard let sites = siteSets[name] else { continue }
            let network: AblationInterventionRun.Network
            do {
                let wantsMeans = (armsBySiteSet[name] ?? []).contains { $0.method == AblationMapCLI.Method.mean.rawValue }
                network = try AblationInterventionRun.openNetwork(run: outURL, kind: .pairs, siteSet: sites,
                                                                   intervention: .channelSelect, inputs: inputs,
                                                                   needsMeans: wantsMeans)
            } catch {
                fail("error: \(name): \(error.localizedDescription)", code: .passFailed)
            }
            guard network.intactWithinTolerance else {
                say("SKIPPED \(name): its intact pass differs from production on \(network.solveDifferences) puzzles")
                skipped.append(name)
                continue
            }
            say("\(name): intact = production (\(network.solveDifferences) puzzles differ)")
            var measured = 0
            do {
                for arm in armsBySiteSet[name] ?? [] {
                    guard let method = AblationMapCLI.Method(rawValue: arm.method) else {
                        throw AblationError.passFailed("arm \(arm.name): method \(arm.method)")
                    }
                    let units = try arm.units.map { unitName -> AblationMapCLI.Unit in
                        guard let unit = unitsByName[unitName] else { throw AblationError.passFailed("no unit \(unitName)") }
                        return unit
                    }
                    var feeds: [AblationSiteID: ChessNetwork.AblationSiteFeed] = [:]
                    for site in Set(units.map(\.site)) {
                        feeds[site] = try AblationMapCLI.feed(removing: units.filter { $0.site == site }, method: method,
                                                              site: try network.site(site), means: network.means[site])
                    }
                    var companion: [String: Any] = ["units": arm.units, "method": arm.method, "role": arm.role]
                    if let curve = arm.curve, let k = arm.k {
                        companion["curve"] = curve
                        companion["k"] = k
                    }
                    let result = try AblationInterventionRun.runArm(network, arm: arm.name, label: arm.method, feeds: feeds,
                                                                    companion: companion, inputs: inputs)
                    measured += 1
                    if result.ran {
                        ran += 1
                        let delta = result.record.solvedCount - network.intact.solvedCount
                        say("\(name) \(arm.name) \(arm.method): solved \(result.record.solvedCount) "
                            + "(\(delta >= 0 ? "+" : "")\(delta)); \(ran) passes in \(Int(Date().timeIntervalSince(started))) s")
                    }
                }
            } catch {
                fail("error: \(name): \(error.localizedDescription)", code: .passFailed)
            }
            do {
                // Records are read back from disk as each pair needs them, so a
                // network's arms are never all resident at once.
                let folder = network.folder
                let rows = inputs.probes.count, classes = inputs.classes
                let products = try AblationPairResults.make(
                    plan: plan.restricted(toSiteSet: name), intacts: [name: network.intact], evaluationRows: evaluation,
                    categories: categories) { _, arm, method in
                    // Released per read (see `AblationSimilarity.compute`'s
                    // row reads: the main thread's pool never drains).
                    try autoreleasepool {
                        try AblationPassRecord.read(at: AblationInterventionRun.recordURL(folder, arm: arm, label: method),
                                                    rows: rows, classes: classes)
                    }
                }
                armsMeasured += measured
                interactions += products.interactions
                curvePoints += products.curves
            } catch {
                fail("error: \(name): interactions: \(error.localizedDescription)", code: .passFailed)
            }
        }

        // Interactions and curves on the evaluation half.
        do {
            let products = AblationPairResults.Products(interactions: interactions, curves: curvePoints)
            try AblationPairResults.publish(products, run: outURL, skipped: skipped, evaluationPuzzles: evaluation.count,
                                            armsPlanned: armsBySiteSet.values.reduce(0) { $0 + $1.count },
                                            armsMeasured: armsMeasured)
            say("interactions for \(products.interactions.count) pairs, \(products.curves.count) curve points "
                + "on \(evaluation.count) evaluation puzzles; \(ran) passes run")
        } catch {
            fail("error: interactions: \(error.localizedDescription)", code: .outputUnusable)
        }
        withExtendedLifetime(lock) {}
        guard skipped.isEmpty else {
            fail("done with \(skipped.count) network(s) skipped (intact outside tolerance): \(skipped.joined(separator: ", "))",
                 code: .networkSkipped)
        }
        say("done: \(outURL.path)")
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }
}

/// The pair run's products from its records (`interactions.jsonl`,
/// `curves.jsonl`, `summary.json`): one place, so a test computes exactly
/// what the run writes.
enum AblationPairResults {
    struct Interaction: Codable, Equatable, Sendable {
        let a: String
        let b: String
        let method: String
        let kind: AblationPairPlan.Kind
        let siteSet: String
        let selectionResidualR: Float?
        let evaluationPuzzles: Int
        /// Mean damage of each arm on the evaluation half (Δ NLL).
        let meanDamageA: Double
        let meanDamageB: Double
        let meanDamageAB: Double
        let nll: AblationInteraction.Moments?
        let margin: AblationInteraction.Moments?
        /// Evaluation puzzles with no finite margin in some arm.
        let marginExcluded: Int
        /// Evaluation puzzles left out of the NLL interaction because some
        /// arm's NLL sits at the probe's floor (`ProbeBookmoveNLL`): there
        /// the stored NLL is not the true one.
        let nllFloorExcluded: Int
        let independence: [AblationInteraction.CategoryIndependence]
        /// For a chosen pair, its mean interaction among its nulls' (same
        /// site set and method); nil for a null pair.
        let nllAgainstNulls: AblationInteraction.NullComparison?
        let marginAgainstNulls: AblationInteraction.NullComparison?
        /// A cost-matched null's chosen pair (`a+b`); nil for every other kind.
        let matchedTo: String?
        /// For a chosen pair of a plan with cost-matched nulls, how many of
        /// the nulls matched to it were measured (0 when none: its entry in
        /// the plan's `cost_match` records why); nil otherwise, so a plan
        /// without them is told apart from a pair that had none.
        let costMatchedNulls: Int?
        /// For a chosen pair, its mean interaction among the cost-matched
        /// nulls drawn for it (`Pair.matchedTo`); nil without any.
        let nllAgainstCostMatchedNulls: AblationInteraction.NullComparison?
        let marginAgainstCostMatchedNulls: AblationInteraction.NullComparison?

        enum CodingKeys: String, CodingKey {
            case a, b, method, kind, nll, margin, independence
            case siteSet = "site_set"
            case selectionResidualR = "selection_residual_r"
            case evaluationPuzzles = "evaluation_puzzles"
            case meanDamageA = "mean_damage_a"
            case meanDamageB = "mean_damage_b"
            case meanDamageAB = "mean_damage_ab"
            case marginExcluded = "margin_excluded"
            case nllFloorExcluded = "nll_floor_excluded"
            case nllAgainstNulls = "nll_against_nulls"
            case marginAgainstNulls = "margin_against_nulls"
            case matchedTo = "matched_to"
            case costMatchedNulls = "cost_matched_nulls"
            case nllAgainstCostMatchedNulls = "nll_against_cost_matched_nulls"
            case marginAgainstCostMatchedNulls = "margin_against_cost_matched_nulls"
        }
    }

    struct CurvePoint: Codable, Equatable, Sendable {
        let curve: String
        let kind: AblationPairPlan.CurveKind
        let method: String
        let k: Int
        let units: [String]
        /// Evaluation half: (solved − intact solved) / puzzles.
        let solveRateChange: Double
        let meanDamage: Double

        enum CodingKeys: String, CodingKey {
            case curve, kind, method, k, units
            case solveRateChange = "solve_rate_change"
            case meanDamage = "mean_damage"
        }
    }

    struct Products: Sendable {
        let interactions: [Interaction]
        let curves: [CurvePoint]
    }

    /// The results of `plan`'s pairs and curves; `load(siteSet, arm, method)`
    /// gives an arm's record (read as needed, so records need not all be
    /// resident). Pairs and curves of a site set missing from `intacts` (a
    /// skipped network) are left out.
    static func make(plan: AblationPairPlan, intacts: [String: AblationPassRecord], evaluationRows: [Int],
                     categories: [String],
                     load: (_ siteSet: String, _ arm: String, _ method: String) throws -> AblationPassRecord) throws -> Products {
        func record(_ siteSet: String, _ arm: String, _ method: String) throws -> AblationPassRecord {
            try load(siteSet, arm, method)
        }
        func meanDamage(_ arm: AblationPassRecord, _ intact: AblationPassRecord) -> Double {
            guard !evaluationRows.isEmpty else { return .nan }
            return evaluationRows.reduce(0.0) { $0 + Double(arm.nll[$1]) - Double(intact.nll[$1]) } / Double(evaluationRows.count)
        }
        // Per pair: its interactions (pairs of a skipped network have none).
        var raw: [(pair: AblationPairPlan.Pair, nll: AblationInteraction.Moments?, margin: AblationInteraction.Moments?,
                   excluded: Int, floorExcluded: Int, damage: (Double, Double, Double),
                   independence: [AblationInteraction.CategoryIndependence])] = []
        for pair in plan.pairs {
            guard let intact = intacts[pair.siteSet] else { continue }
            let a = try record(pair.siteSet, pair.a, pair.method), b = try record(pair.siteSet, pair.b, pair.method)
            let ab = try record(pair.siteSet, pair.armName, pair.method)
            let values = try AblationInteraction.perPuzzle(intact: intact, a: a, b: b, ab: ab, rows: evaluationRows)
            raw.append((pair, AblationInteraction.moments(values.nll), AblationInteraction.moments(values.margin),
                        evaluationRows.count - values.margin.count, evaluationRows.count - values.nll.count,
                        (meanDamage(a, intact), meanDamage(b, intact), meanDamage(ab, intact)),
                        AblationInteraction.independence(intact: intact, a: a, b: b, ab: ab, rows: evaluationRows,
                                                         categories: categories)))
        }
        var interactions: [Interaction] = []
        for entry in raw {
            let pair = entry.pair
            var againstNLL: AblationInteraction.NullComparison?
            var againstMargin: AblationInteraction.NullComparison?
            var costMatchedCount: Int?
            var againstCostMatchedNLL: AblationInteraction.NullComparison?
            var againstCostMatchedMargin: AblationInteraction.NullComparison?
            if pair.kind.isChosen {
                // The plain nulls: every null of the pair's site set and method.
                let nulls = raw.filter { $0.pair.kind == .null && $0.pair.siteSet == pair.siteSet && $0.pair.method == pair.method }
                if let mean = entry.nll?.mean {
                    againstNLL = AblationInteraction.compare(mean, toNulls: nulls.compactMap { $0.nll?.mean })
                }
                if let mean = entry.margin?.mean {
                    againstMargin = AblationInteraction.compare(mean, toNulls: nulls.compactMap { $0.margin?.mean })
                }
                // The cost-matched nulls: only those drawn for this pair, so
                // the comparison holds the single-unit costs fixed.
                if plan.costMatch != nil {
                    let matched = raw.filter {
                        $0.pair.kind == .costMatchedNull && $0.pair.matchedTo == pair.armName && $0.pair.method == pair.method
                            && $0.pair.siteSet == pair.siteSet
                    }
                    costMatchedCount = matched.count
                    if let mean = entry.nll?.mean {
                        againstCostMatchedNLL = AblationInteraction.compare(mean, toNulls: matched.compactMap { $0.nll?.mean })
                    }
                    if let mean = entry.margin?.mean {
                        againstCostMatchedMargin = AblationInteraction.compare(mean, toNulls: matched.compactMap { $0.margin?.mean })
                    }
                }
            }
            interactions.append(Interaction(
                a: pair.a, b: pair.b, method: pair.method, kind: pair.kind, siteSet: pair.siteSet,
                selectionResidualR: pair.residualR, evaluationPuzzles: evaluationRows.count,
                meanDamageA: entry.damage.0, meanDamageB: entry.damage.1, meanDamageAB: entry.damage.2,
                nll: entry.nll, margin: entry.margin, marginExcluded: entry.excluded, nllFloorExcluded: entry.floorExcluded,
                independence: entry.independence,
                nllAgainstNulls: againstNLL, marginAgainstNulls: againstMargin, matchedTo: pair.matchedTo,
                costMatchedNulls: costMatchedCount, nllAgainstCostMatchedNulls: againstCostMatchedNLL,
                marginAgainstCostMatchedNulls: againstCostMatchedMargin))
        }
        var points: [CurvePoint] = []
        for curve in plan.curves {
            guard let intact = intacts[curve.siteSet] else { continue }
            let intactSolved = evaluationRows.filter { intact.solved[$0] != 0 }.count
            for k in stride(from: 1, through: curve.units.count, by: 1) {
                let arm = try record(curve.siteSet, curve.armName(k: k), curve.method)
                let solved = evaluationRows.filter { arm.solved[$0] != 0 }.count
                points.append(CurvePoint(
                    curve: curve.id, kind: curve.kind, method: curve.method, k: k, units: Array(curve.units.prefix(k)),
                    solveRateChange: evaluationRows.isEmpty ? .nan : Double(solved - intactSolved) / Double(evaluationRows.count),
                    meanDamage: meanDamage(arm, intact)))
            }
        }
        return Products(interactions: interactions, curves: points)
    }

    /// What identifies `summary.json` as a pair run's (a resume replaces only its own).
    struct SummaryIdentity: Decodable {
        let evaluationPuzzles: Int
        let chosenPairs: Int
        let armsPlanned: Int

        enum CodingKeys: String, CodingKey {
            case evaluationPuzzles = "evaluation_puzzles"
            case chosenPairs = "chosen_pairs"
            case armsPlanned = "arms_planned"
        }
    }

    /// Per method and chosen kind, the chosen pairs against each null kind,
    /// on NLL and on the frozen margin: how many pairs have a comparison, the
    /// mean of their percentiles (≈ 50 when chosen pairs interact like their
    /// nulls), and how many lie above every null (percentile 100) or below
    /// every one (0). The aggregate of what `interactions.jsonl` states per
    /// pair; null where no pair has a comparison.
    static func nullComparisonSummary(_ interactions: [Interaction]) -> [[String: Any]] {
        func aggregate(_ comparisons: [AblationInteraction.NullComparison?]) -> [String: Any] {
            let present = comparisons.compactMap { $0 }
            let percentiles = present.map(\.percentile)
            return [
                "pairs": present.count,
                "mean_percentile": AblationMapCLI.json(percentiles.isEmpty ? nil : percentiles.reduce(0, +) / Double(percentiles.count)),
                "above_every_null": percentiles.filter { $0 == fullPercentile }.count,
                "below_every_null": percentiles.filter { $0 == 0 }.count,
            ]
        }
        let chosen = interactions.filter { $0.kind.isChosen }
        let groups = Dictionary(grouping: chosen) { "\($0.method)|\($0.kind.rawValue)" }
        return groups.keys.sorted().compactMap { key in
            guard let members = groups[key], let first = members.first else { return nil }
            return [
                "method": first.method,
                "kind": first.kind.rawValue,
                "chosen_pairs": members.count,
                "nll_against_nulls": aggregate(members.map(\.nllAgainstNulls)),
                "margin_against_nulls": aggregate(members.map(\.marginAgainstNulls)),
                "nll_against_cost_matched_nulls": aggregate(members.map(\.nllAgainstCostMatchedNulls)),
                "margin_against_cost_matched_nulls": aggregate(members.map(\.marginAgainstCostMatchedNulls)),
            ]
        }
    }

    /// The percentile of a value above every null (`AblationInteraction.compare`).
    static let fullPercentile = 100.0

    static func publish(_ products: Products, run: URL, skipped: [String], evaluationPuzzles: Int,
                        armsPlanned: Int, armsMeasured: Int) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        func lines<T: Encodable>(_ items: [T]) throws -> Data {
            var data = Data()
            for item in items {
                data.append(try encoder.encode(item))
                data.append(0x0A)
            }
            return data
        }
        try AblationInterventionRun.publishProduct(try lines(products.interactions), at: run.appendingPathComponent("interactions.jsonl")) {
            AblationInterventionRun.isJSONLines($0, of: Interaction.self)
        }
        try AblationInterventionRun.publishProduct(try lines(products.curves), at: run.appendingPathComponent("curves.jsonl")) {
            AblationInterventionRun.isJSONLines($0, of: CurvePoint.self)
        }
        let chosen = products.interactions.filter { $0.kind.isChosen }
        let summary: [String: Any] = [
            "evaluation_puzzles": evaluationPuzzles,
            "pairs": products.interactions.count,
            "chosen_pairs": chosen.count,
            "null_pairs": products.interactions.filter { $0.kind == .null }.count,
            "cost_matched_null_pairs": products.interactions.filter { $0.kind == .costMatchedNull }.count,
            "null_comparisons": nullComparisonSummary(products.interactions),
            "curve_points": products.curves.count,
            "skipped_networks": skipped,
            "arms_planned": armsPlanned,
            "arms_measured": armsMeasured,
            "build": BuildInfo.buildNumber,
            "git": BuildInfo.gitHash,
        ]
        try AblationInterventionRun.publishProduct(try AblationMapCLI.encodeJSON(summary), at: run.appendingPathComponent("summary.json")) {
            AblationInterventionRun.isJSON($0, of: SummaryIdentity.self)
        }
    }
}
