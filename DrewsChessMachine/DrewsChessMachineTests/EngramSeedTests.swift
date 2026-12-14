import XCTest
import Metal
@testable import DrewsChessMachine

/// Engram plan phase 6a (`documentation/plans-active/ENGRAM_MEMORY_PLAN.md`,
/// owner decisions E11 / R7 and TRIAGE P5#1): every path that creates a model
/// with fresh weights derives its init seed from a run seed the way a fresh
/// corpus-replay run does (`childSeed(master, "init")`), `--init-seed` stays
/// an explicit override, and the two together are refused; the seed's source
/// is recorded in the lineage record (schema 7). An architecture file may
/// leave an Engram branch's hash seed out — a creation path derives it from
/// the init seed — while a model file must state it, and a stated seed
/// (0 included) always wins.
final class EngramSeedTests: XCTestCase {

    // MARK: - Fixtures

    private func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    /// The current preset cut down to 2 blocks of 16 channels, fp32, with one
    /// small Engram branch whose hash seed is `seed`.
    private static func architecture(
        seed: EngramHashSeed,
        heads: [EngramHead] = [EngramHead(rows: 1 << 10, width: 8), EngramHead(rows: 1 << 9, width: 8)]
    ) throws -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 2
        arch.blockGroups[0].channels = 16
        if arch.computeDataType != .float32 {
            arch = try arch.withComputeDataType(.float32, tail: nil)
        }
        arch.engram = EngramConfiguration(branches: [EngramBranch(
            name: branchName, featureSet: .patch3x3Square, insertion: .afterBlock(index: 0), placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: seed, heads: heads),
            tableInit: .normal(std: 0.35), valueInit: .standard, keyInit: .standard, gate: .keyValueDot,
            storage: .modelComputeDtype)])
        try arch.validate()
        return arch
    }

    private static let branchName = "engram0"

    private static func hashSeed(_ arch: NetworkArchitecture) throws -> EngramHashSeed {
        try XCTUnwrap(arch.engram?.branches.first?.featureSets.first?.hash.seed)
    }

    /// A run seed as `RunRandomSeed.resolve` makes it.
    private static func runSeed(mode: RandomSeedMode, configured: UInt64, commandLine: UInt64?,
                                drawn: UInt64 = 0) -> RunRandomSeed {
        RunRandomSeed.resolve(mode: mode, configuredSeed: configured, commandLineSeed: commandLine, drawSeed: { drawn })
    }

    /// `work` on a GCD queue: building a network is long synchronous work
    /// that must not hold a cooperative-pool thread.
    private static func offThePool<T>(_ work: @Sendable @escaping () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(with: Result { try work() })
            }
        }
    }

    private static func object(_ text: String) throws -> [String: Any] {
        try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
    }

    private static func text(_ object: [String: Any]) throws -> String {
        String(decoding: try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]), as: UTF8.self)
    }

    private var temporaryFolder: URL!

    override func setUpWithError() throws {
        temporaryFolder = FileManager.default.temporaryDirectory
            .appendingPathComponent("EngramSeedTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: temporaryFolder, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let temporaryFolder, FileManager.default.fileExists(atPath: temporaryFolder.path) {
            try FileManager.default.removeItem(at: temporaryFolder)
        }
    }

    /// `named` written as an architecture file, with `edit` applied to its
    /// first Engram branch's `hash` object.
    private func writeArchitectureFile(_ named: NamedArchitecture,
                                       editingHash edit: (inout [String: Any]) -> Void) throws -> URL {
        var file = try Self.object(String(decoding: try JSONEncoder().encode(named), as: UTF8.self))
        var architecture = try XCTUnwrap(file["architecture"] as? [String: Any])
        var engram = try XCTUnwrap(architecture["engram"] as? [String: Any])
        var branches = try XCTUnwrap(engram["branches"] as? [[String: Any]])
        var featureSets = try XCTUnwrap(branches[0]["feature_sets"] as? [[String: Any]])
        var hash = try XCTUnwrap(featureSets[0]["hash"] as? [String: Any])
        edit(&hash)
        featureSets[0]["hash"] = hash
        branches[0]["feature_sets"] = featureSets
        engram["branches"] = branches
        architecture["engram"] = engram
        file["architecture"] = architecture
        let url = temporaryFolder.appendingPathComponent("\(UUID().uuidString).json")
        try Data(try Self.text(file).utf8).write(to: url)
        return url
    }

    // MARK: - Seed flags

    /// Protects: `--seed` and `--init-seed` together are refused (R7).
    /// Fails if: one of them silently wins over the other.
    func testSeedAndInitSeedTogetherAreRefused() {
        XCTAssertThrowsError(try ModelInitSeedArguments.parse(seedText: "1", initSeedText: "2")) { error in
            XCTAssertEqual(error as? ModelInitSeedArguments.ParseError, .seedAndInitSeedTogether)
        }
    }

    /// Protects: each flag alone parses to its meaning, neither means "from
    /// the configured run seed", and a value that is not a strict decimal
    /// UInt64 is refused naming its flag.
    /// Fails if: the flags swap meanings, a missing flag defaults to a fixed
    /// seed, or a sign / non-digit is accepted.
    func testEachSeedFlagParsesAloneAndBadValuesAreRefused() throws {
        XCTAssertEqual(try ModelInitSeedArguments.parse(seedText: "42", initSeedText: nil), .fromRunSeed(commandLineSeed: 42))
        XCTAssertEqual(try ModelInitSeedArguments.parse(seedText: nil, initSeedText: "0"), .initSeed(0))
        XCTAssertEqual(try ModelInitSeedArguments.parse(seedText: nil, initSeedText: nil), .fromRunSeed(commandLineSeed: nil))
        for bad in ["+5", "-0", "5x", "", "18446744073709551616"] {
            XCTAssertThrowsError(try ModelInitSeedArguments.parse(seedText: bad, initSeedText: nil)) { error in
                XCTAssertEqual(error as? ModelInitSeedArguments.ParseError, .notADecimalUInt64(flag: "--seed", text: bad))
            }
            XCTAssertThrowsError(try ModelInitSeedArguments.parse(seedText: nil, initSeedText: bad)) { error in
                XCTAssertEqual(error as? ModelInitSeedArguments.ParseError, .notADecimalUInt64(flag: "--init-seed", text: bad))
            }
        }
    }

    // MARK: - Init seed derivation

    /// Protects: `--seed N` gives the init seed a fresh corpus-replay /
    /// train-vs-UCI run on seed N gives its model (`freshModelInitSeed` =
    /// `childSeed(N, "init")`), recorded with the master seed and its origin.
    /// Fails if: the creation paths derive the init seed another way than
    /// the training paths, or record it without its run seed.
    func testAnInitSeedFromASeedIsTheFreshRunsInitSeed() {
        let choice = ModelInitSeedArguments.fromRunSeed(commandLineSeed: 42).choice { commandLineSeed in
            Self.runSeed(mode: .unseeded, configured: 9, commandLine: commandLineSeed, drawn: 77)
        }
        XCTAssertEqual(choice.initSeed, DCMRandomStreams(masterSeed: 42).freshModelInitSeed)
        XCTAssertEqual(choice.initSeed, DCMRandomStreams.childSeed(parent: 42, name: "init"))
        XCTAssertEqual(choice.source, .runSeed(masterSeed: 42, seedOrigin: .commandLine,
                                               streamDerivation: DCMRandomStreams.derivationVersion))
        XCTAssertEqual(choice.calibratedBuildInitRecord(architecture: .current).seedSource, .recorded(choice.source))
        XCTAssertTrue(choice.logText.contains("init_seed=\(choice.initSeed) (from run seed: seed=42 mode=seeded(--seed)"),
                      choice.logText)
    }

    /// Protects: without either flag the configured settings decide through
    /// the one resolver: `random_seed_mode` = 1 uses `random_seed`, 0 draws a
    /// run seed (recorded as drawn) — never an init seed drawn directly.
    /// Fails if: a creation path ignores the settings or draws its init seed
    /// from the system.
    func testWithoutSeedFlagsTheConfiguredRunSeedDecides() {
        let configured = ModelInitSeedArguments.fromRunSeed(commandLineSeed: nil).choice { commandLineSeed in
            Self.runSeed(mode: .seeded, configured: 9, commandLine: commandLineSeed, drawn: 77)
        }
        XCTAssertEqual(configured.initSeed, DCMRandomStreams(masterSeed: 9).freshModelInitSeed)
        XCTAssertEqual(configured.source, .runSeed(masterSeed: 9, seedOrigin: .configured,
                                                   streamDerivation: DCMRandomStreams.derivationVersion))
        XCTAssertTrue(configured.parameterNotes.isEmpty)

        let drawn = ModelInitSeedArguments.fromRunSeed(commandLineSeed: nil).choice { commandLineSeed in
            Self.runSeed(mode: .unseeded, configured: 9, commandLine: commandLineSeed, drawn: 77)
        }
        XCTAssertEqual(drawn.initSeed, DCMRandomStreams(masterSeed: 77).freshModelInitSeed)
        XCTAssertEqual(drawn.source, .runSeed(masterSeed: 77, seedOrigin: .drawn,
                                              streamDerivation: DCMRandomStreams.derivationVersion))
        XCTAssertEqual(drawn.parameterNotes.count, 1, "the ignored configured seed is logged")
    }

    /// Protects: `--init-seed` (and the Build New Model field) names the init
    /// seed itself, recorded as entered, and resolves no run seed (so nothing
    /// is drawn); the GUI's entered value wins over a process `--seed`.
    /// Fails if: the override is derived again, or a run seed is drawn for it.
    func testAnEnteredInitSeedOverridesAndResolvesNoRunSeed() {
        let entered = ModelInitSeedArguments.initSeed(5).choice { _ in
            XCTFail("an entered init seed resolves no run seed")
            return Self.runSeed(mode: .seeded, configured: 1, commandLine: nil)
        }
        XCTAssertEqual(entered.initSeed, 5)
        XCTAssertEqual(entered.source, .entered)
        XCTAssertNil(entered.runSeed)
        XCTAssertEqual(entered.calibratedBuildInitRecord(architecture: .current).seedSource, .recorded(.entered))

        let gui = ModelInitSeedChoice.resolve(entered: 6) {
            XCTFail("an entered init seed resolves no run seed")
            return Self.runSeed(mode: .seeded, configured: 1, commandLine: 3)
        }
        XCTAssertEqual(gui, .entered(6))
        let guiDerived = ModelInitSeedChoice.resolve(entered: nil) { Self.runSeed(mode: .seeded, configured: 1, commandLine: 3) }
        XCTAssertEqual(guiDerived.initSeed, DCMRandomStreams(masterSeed: 3).freshModelInitSeed)
    }

    // MARK: - Same seed, same model

    /// Protects: `--new-model` with the same seed mints bit-identical
    /// trainable tensors, including an Engram table and the hash seed the
    /// architecture file left out (derived from the init seed); another seed
    /// gives other tensors.
    /// Fails if: anything in the mint draws outside the init seed, or the
    /// left-out hash seed is derived from something else.
    func testTheSameSeedMintsBitIdenticalTrainableTensors() async throws {
        try requireMetal()
        let arch = try Self.architecture(seed: .derivedFromModelInitSeed)
        func mint(_ seed: UInt64) async throws -> NewModelCLI.MintedModel {
            let choice = ModelInitSeedArguments.fromRunSeed(commandLineSeed: seed).choice { commandLineSeed in
                Self.runSeed(mode: .unseeded, configured: 0, commandLine: commandLineSeed)
            }
            return try await Self.offThePool {
                try NewModelCLI.mint(architecture: arch, naming: .unnamedWithoutPreset, initSeedChoice: choice,
                                     argv: ["DrewsChessMachine", "--new-model", "--seed", String(seed)],
                                     at: Date(timeIntervalSince1970: 1_790_000_000))
            }
        }
        let first = try await mint(42)
        let second = try await mint(42)
        let other = try await mint(43)

        let initSeed = DCMRandomStreams(masterSeed: 42).freshModelInitSeed
        XCTAssertEqual(try Self.hashSeed(first.architecture),
                       .stated(EngramBranchHasher.branchSeed(initSeed: initSeed, branchName: Self.branchName)))
        XCTAssertEqual(first.architecture, second.architecture)
        XCTAssertNotEqual(first.architecture, other.architecture, "another init seed, another hash seed")
        XCTAssertEqual(first.lineage.rng.initialization?.initSeed, initSeed)
        XCTAssertEqual(first.lineage.rng.initialization?.seedSource,
                       .recorded(.runSeed(masterSeed: 42, seedOrigin: .commandLine,
                                          streamDerivation: DCMRandomStreams.derivationVersion)))

        let plan = first.architecture.weightTensorPlan()
        XCTAssertEqual(first.weights.count, plan.count)
        var compared = 0
        var differing = 0
        for (index, spec) in plan.enumerated() where spec.kind != .bnRunningStat {
            XCTAssertEqual(first.weights[index].map(\.bitPattern), second.weights[index].map(\.bitPattern), spec.name)
            if first.weights[index].map(\.bitPattern) != other.weights[index].map(\.bitPattern) { differing += 1 }
            compared += 1
        }
        XCTAssertGreaterThan(compared, 0)
        let table = try XCTUnwrap(plan.firstIndex { $0.kind == .embeddingTable })
        XCTAssertNotEqual(first.weights[table], other.weights[table], "another seed draws another table")
        XCTAssertGreaterThan(differing, 0)
    }

    // MARK: - Lineage record (schema 7)

    /// Protects: the init seed's source travels in the lineage record beside
    /// `init_seed` (`rng.init_seed_source`), the master seed as a decimal
    /// string, and reads back equal.
    /// Fails if: the source is dropped, or the master seed goes through a
    /// JSON number (losing values above 2⁵³).
    func testTheInitSeedSourceRoundTripsThroughTheLineageRecord() throws {
        let master = UInt64.max - 6
        let choices = [ModelInitSeedChoice.derived(from: Self.runSeed(mode: .seeded, configured: master, commandLine: nil)),
                       ModelInitSeedChoice.entered(12)]
        for choice in choices {
            let record = try LineageTracker.mintRecord(pathKind: .newModel, argv: ["DrewsChessMachine", "--new-model"],
                                                       initialization: choice.calibratedBuildInitRecord(architecture: .current), naming: .unnamedWithoutPreset,
                                                       at: Date(timeIntervalSince1970: 1_790_000_000))
            XCTAssertEqual(record.schema, LineageRecord.currentSchema)
            let text = try record.jsonText()
            XCTAssertTrue(text.contains("\"init_seed_source\""), text)
            XCTAssertEqual(try LineageRecord.decode(jsonText: text), record)
            if choice.runSeed != nil {
                XCTAssertTrue(text.contains("\"master_seed\":\"\(master)\""), text)
            }
        }
    }

    /// Protects: a schema-6 record (no `init_seed_source`) still reads, its
    /// init seed's source unrecorded; schema 6 may not carry the key, and
    /// schema 7 and later must.
    /// Fails if: older files stop loading, or the key gains a silent default
    /// at schema 7.
    func testTheInitSeedSourceIsASchemaSevenKey() throws {
        let record = try LineageTracker.mintRecord(
            pathKind: .newModel, argv: ["DrewsChessMachine"], initialization: ModelInitSeedChoice.entered(3).calibratedBuildInitRecord(architecture: .current),
            naming: .unnamedWithoutPreset, at: Date(timeIntervalSince1970: 1_790_000_000))
        let current = try Self.object(try record.jsonText())
        var rng = try XCTUnwrap(current["rng"] as? [String: Any])
        XCTAssertNotNil(rng["init_seed_source"])

        var older = current
        older["schema"] = 6
        // Schema 8's start facts are refused below schema 8 too, so a
        // schema-6 form strips them: what is refused here is the seed source.
        var olderRNG = rng
        olderRNG.removeValue(forKey: "init_running_statistics_start")
        olderRNG.removeValue(forKey: "init_compute_data_type")
        older["rng"] = olderRNG
        XCTAssertThrowsError(try LineageRecord.decode(jsonText: try Self.text(older)), "schema 6 carrying the key")
        rng.removeValue(forKey: "init_seed_source")
        olderRNG.removeValue(forKey: "init_seed_source")
        older["rng"] = olderRNG
        let decoded = try LineageRecord.decode(jsonText: try Self.text(older))
        XCTAssertEqual(decoded.rng.initialization?.initSeed, 3)
        XCTAssertEqual(decoded.rng.initialization?.seedSource, .unrecorded)

        var missing = current
        missing["rng"] = rng
        XCTAssertThrowsError(try LineageRecord.decode(jsonText: try Self.text(missing)), "the current schema without the key")
    }

    // MARK: - Engram hash seeds in architecture files and model files

    /// Protects: an architecture file may leave a branch's hash seed out; it
    /// reads as still to be derived and resolves to
    /// `branchSeed(initSeed, name)`.
    /// Fails if: the omission is refused in an architecture file, reads as a
    /// number, or resolves from anything but the init seed and branch name.
    func testAnArchitectureFileWithoutAHashSeedResolvesFromTheInitSeed() throws {
        let named = NamedArchitecture(label: "no seed", architecture: try Self.architecture(seed: .stated(7)))
        let url = try writeArchitectureFile(named) { $0.removeValue(forKey: "seed") }
        let loaded = try ArchitecturePresetStore.loadFile(at: url)
        XCTAssertEqual(try Self.hashSeed(loaded.architecture), .derivedFromModelInitSeed)
        let resolved = loaded.architecture.resolvingEngramHashSeeds(initSeed: 5)
        XCTAssertEqual(try Self.hashSeed(resolved),
                       .stated(EngramBranchHasher.branchSeed(initSeed: 5, branchName: Self.branchName)))
        XCTAssertTrue(resolved.architectureSummary.contains(
            "seed \(EngramBranchHasher.branchSeed(initSeed: 5, branchName: Self.branchName)),"), resolved.architectureSummary)
        XCTAssertNoThrow(try resolved.requireEngramHashSeedsStated())

        // A null is not an omission.
        let nullURL = try writeArchitectureFile(named) { $0["seed"] = NSNull() }
        XCTAssertThrowsError(try ArchitecturePresetStore.loadFile(at: nullURL))
    }

    /// Protects: a stated seed — 0, the unseeded analysis layout, included —
    /// always wins over the init seed.
    /// Fails if: 0 is read as "missing", or resolution rewrites a stated seed.
    func testAStatedHashSeedZeroWinsOverTheInitSeed() throws {
        let named = NamedArchitecture(label: "seed 0", architecture: try Self.architecture(seed: .stated(7)))
        let url = try writeArchitectureFile(named) { $0["seed"] = "0" }
        let loaded = try ArchitecturePresetStore.loadFile(at: url)
        XCTAssertEqual(try Self.hashSeed(loaded.architecture), .stated(0))
        XCTAssertEqual(loaded.architecture.resolvingEngramHashSeeds(initSeed: 5), loaded.architecture)
    }

    /// Protects: saving a preset keeps a left-out seed left out (the file
    /// stays reusable for other init seeds) and reloads equal.
    /// Fails if: the preset writer refuses the omission or fills it in.
    func testAPresetKeepsALeftOutHashSeedLeftOut() throws {
        let named = NamedArchitecture(label: "left out", architecture: try Self.architecture(seed: .derivedFromModelInitSeed))
        let data = try JSONEncoder().encode(named)
        let file = try Self.object(String(decoding: data, as: UTF8.self))
        let branch = try XCTUnwrap((((file["architecture"] as? [String: Any])?["engram"] as? [String: Any])?["branches"]
            as? [[String: Any]])?.first)
        let featureSet = try XCTUnwrap((branch["feature_sets"] as? [[String: Any]])?.first)
        let hash = try XCTUnwrap(featureSet["hash"] as? [String: Any])
        XCTAssertNil(hash["seed"])
        let url = temporaryFolder.appendingPathComponent("left-out.json")
        try data.write(to: url)
        XCTAssertEqual(try ArchitecturePresetStore.loadFile(at: url), named)
    }

    /// Protects: a model file must state every hash seed: one whose header
    /// leaves it out is a load error, and an architecture still to be
    /// resolved is neither written into a model file nor built.
    /// Fails if: a model file without its seed loads (hashing with a seed the
    /// file does not name), or a creation path can skip the resolution.
    func testAModelFileMustStateItsHashSeed() throws {
        let arch = try Self.architecture(seed: .stated(11))
        let weights = arch.weightTensorPlan().enumerated().map { index, spec in
            (0..<spec.elementCount).map { Float((index + $0) % 7) * 0.125 }
        }
        let metadata = ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "seed test")
        let lineage = try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil)
        let data = try SafetensorsModelIO.encode(
            modelID: "20261204-1-SEED", createdAtUnix: 1_790_000_000, metadata: metadata, weights: weights,
            architecture: arch, includesVelocity: false, lineage: lineage)
        let (tensors, header) = try SafetensorsFile.decode(data)

        // The same header written back decodes: the refusal below is the seed's.
        let unchanged = try SafetensorsFile.encode(tensors: tensors, metadata: header)
        XCTAssertEqual(try SafetensorsModelIO.decode(unchanged, valueHead: .asStored).architecture, arch)

        var archObject = try Self.object(try XCTUnwrap(header[SafetensorsModelIO.Key.architecture]))
        var engram = try XCTUnwrap(archObject["engram"] as? [String: Any])
        var branches = try XCTUnwrap(engram["branches"] as? [[String: Any]])
        var featureSets = try XCTUnwrap(branches[0]["feature_sets"] as? [[String: Any]])
        var hash = try XCTUnwrap(featureSets[0]["hash"] as? [String: Any])
        XCTAssertEqual(hash["seed"] as? String, "11")
        hash.removeValue(forKey: "seed")
        featureSets[0]["hash"] = hash
        branches[0]["feature_sets"] = featureSets
        engram["branches"] = branches
        archObject["engram"] = engram
        var edited = header
        edited[SafetensorsModelIO.Key.architecture] = try Self.text(archObject)
        let withoutSeed = try SafetensorsFile.encode(tensors: tensors, metadata: edited)
        XCTAssertThrowsError(try SafetensorsModelIO.decode(withoutSeed, valueHead: .asStored))

        let unresolved = try Self.architecture(seed: .derivedFromModelInitSeed)
        XCTAssertThrowsError(try SafetensorsModelIO.encode(
            modelID: "20261204-2-SEED", createdAtUnix: 1_790_000_000, metadata: metadata, weights: weights,
            architecture: unresolved, includesVelocity: false, lineage: lineage))
        XCTAssertThrowsError(try JSONEncoder().encode(unresolved))
        XCTAssertThrowsError(try unresolved.requireEngramHashSeedsStated()) { error in
            XCTAssertEqual(error as? NetworkArchitectureError,
                           .engramHashSeedNotResolved(branch: 0, name: Self.branchName))
        }
    }

    /// Protects: no network is built from an architecture whose hash seed is
    /// still to be derived.
    /// Fails if: the build hashes with no seed (or a default one).
    func testANetworkIsNotBuiltFromAnUnresolvedHashSeed() async throws {
        try requireMetal()
        let unresolved = try Self.architecture(seed: .derivedFromModelInitSeed)
        do {
            _ = try await Self.offThePool { try ChessNetwork(arch: unresolved, initialization: .seeded(initSeed: 1)) }
            XCTFail("a network was built from an unresolved hash seed")
        } catch {
            XCTAssertEqual(error as? NetworkArchitectureError,
                           .engramHashSeedNotResolved(branch: 0, name: Self.branchName))
        }
    }

    /// Protects: a graft onto a target whose architecture file left the hash
    /// seed out derives it from the graft's init seed; a stated one is kept.
    /// Fails if: the graft writes a target without its seed or ignores the
    /// init seed.
    func testAGraftDerivesALeftOutHashSeedFromItsInitSeed() async throws {
        try requireMetal()
        let leftOut = try Self.architecture(seed: .derivedFromModelInitSeed)
        let fresh = try await Self.offThePool { try GraftFreshTarget.build(architecture: leftOut, initSeed: 9) }
        XCTAssertEqual(try Self.hashSeed(fresh.architecture),
                       .stated(EngramBranchHasher.branchSeed(initSeed: 9, branchName: Self.branchName)))
        let stated = try Self.architecture(seed: .stated(0))
        let statedFresh = try await Self.offThePool { try GraftFreshTarget.build(architecture: stated, initSeed: 9) }
        XCTAssertEqual(try Self.hashSeed(statedFresh.architecture), .stated(0))
    }

    // MARK: - Review fixes (phase 6a, second pass)

    /// Protects: Build Network and the first Play-and-Train start on the
    /// champion it built use one run seed: in `random_seed_mode` = 0 the
    /// build draws once and the start takes the carried seed instead of
    /// drawing again; a later start (nothing carried) resolves normally.
    /// Fails if: the start draws a second seed, so the run's recorded seed no
    /// longer reproduces its model.
    func testABuildAndItsFirstStartShareOneRunSeed() {
        var draws: [UInt64] = []
        var nextDraws: [UInt64] = [1111, 2222]
        let draw: () -> UInt64 = {
            let value = nextDraws.removeFirst()
            draws.append(value)
            return value
        }
        let build = SessionController.buildInitSeedChoice(entered: nil, mode: .unseeded, configuredSeed: 9,
                                                          commandLineSeed: nil, drawSeed: draw)
        let carried = build.runSeed
        XCTAssertEqual(carried?.masterSeed, 1111)
        XCTAssertEqual(build.initSeed, DCMRandomStreams(masterSeed: 1111).freshModelInitSeed)
        let start = SessionController.freshRunSeed(carriedFromBuild: carried, resumingWithoutItsRun: false,
                                                   mode: .unseeded, configuredSeed: 9, commandLineSeed: nil, drawSeed: draw)
        XCTAssertEqual(start.masterSeed, 1111)
        XCTAssertEqual(draws, [1111], "one draw for the build and its first start")
        let later = SessionController.freshRunSeed(carriedFromBuild: nil, resumingWithoutItsRun: false,
                                                   mode: .unseeded, configuredSeed: 9, commandLineSeed: nil, drawSeed: draw)
        XCTAssertEqual(later.masterSeed, 2222)
        // An entered init seed carries no run seed.
        XCTAssertNil(SessionController.buildInitSeedChoice(entered: 5, mode: .unseeded, configuredSeed: 9,
                                                           commandLineSeed: nil, drawSeed: draw).runSeed)
        XCTAssertEqual(draws, [1111, 2222])
    }

    /// Protects: a carried build seed is dropped when the champion changes
    /// (a load, a rebuild) — it never seeds a run on other weights.
    /// Fails if: a loaded model's run starts on the earlier build's seed.
    @MainActor
    func testAChampionChangeDropsTheCarriedBuildSeed() {
        let controller = SessionController()
        let seed = Self.runSeed(mode: .seeded, configured: 4, commandLine: nil)
        controller.championOrigin = .built(initialization: ModelInitSeedChoice.derived(from: seed).calibratedBuildInitRecord(architecture: .current),
                                           naming: .unnamedWithoutPreset)
        controller.builtChampionRunSeed = seed
        XCTAssertEqual(controller.builtChampionRunSeed, seed)
        controller.championOrigin = nil
        XCTAssertNil(controller.builtChampionRunSeed)
    }

    /// The trained-looking source of a graft: `arch`'s plan filled with
    /// distinct values, written as a plain model file.
    private static func sourceModel(_ arch: NetworkArchitecture) throws -> Data {
        let weights = arch.weightTensorPlan().enumerated().map { index, spec in
            (0..<spec.elementCount).map { Float((index * 31 + $0) % 97) * 0.01 - 0.4 }
        }
        return try SafetensorsModelIO.encode(
            modelID: "20261204-3-SRCE", createdAtUnix: 1_790_000_000,
            metadata: ModelCheckpointMetadata(creator: "test", trainingStep: 1000, parentModelID: "", notes: "source"),
            weights: weights, architecture: arch, includesVelocity: false,
            lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
    }

    private static func graft(_ source: Data, onto target: NetworkArchitecture, initSeed: UInt64,
                              map: GraftMap = .empty) async throws -> ModelDerivation.GraftResult {
        try await offThePool {
            let fresh = try GraftFreshTarget.build(architecture: target, initSeed: initSeed)
            return try ModelDerivation.graft(
                sourceData: source, sourceName: "source.safetensors", fresh: fresh, targetLabel: "target",
                targetPreset: nil, map: map, initSeedOrigin: .entered, newModelID: "20261204-4-GRFT",
                createdAtUnix: 1_790_000_100, build: "test", invocationArguments: ["test"], renamedTo: nil)
        }
    }

    /// Protects: a graft that copies a trained Engram table keeps the hash
    /// the table was trained under: a target that leaves the seed out takes
    /// the source branch's (not one derived from the graft's init seed), and
    /// a target stating another seed is refused naming both.
    /// Fails if: the copied table is read through another hash, so every
    /// position selects other rows of the trained table.
    func testAGraftKeepsTheHashSeedOfACopiedEngramTable() async throws {
        try requireMetal()
        let source = try Self.sourceModel(try Self.architecture(seed: .stated(5)))

        let leftOut = try await Self.graft(source, onto: try Self.architecture(seed: .derivedFromModelInitSeed), initSeed: 9)
        XCTAssertTrue(leftOut.copied.contains("\(Self.branchName).table0.weight"))
        XCTAssertEqual(try Self.hashSeed(leftOut.targetArchitecture), .stated(5))
        let decoded = try SafetensorsModelIO.decode(leftOut.data, valueHead: .asStored)
        XCTAssertEqual(try Self.hashSeed(decoded.architecture), .stated(5))

        let same = try await Self.graft(source, onto: try Self.architecture(seed: .stated(5)), initSeed: 9)
        XCTAssertEqual(try Self.hashSeed(same.targetArchitecture), .stated(5))

        do {
            _ = try await Self.graft(source, onto: try Self.architecture(seed: .stated(6)), initSeed: 9)
            XCTFail("a stated seed other than the copied table's was accepted")
        } catch {
            XCTAssertEqual(error as? ModelDerivation.GraftError,
                           .copiedTableHashSeedDiffers(branch: Self.branchName, targetSeed: 6,
                                                       sourceBranch: Self.branchName, sourceSeed: 5))
        }
    }

    /// Protects: the legacy `.dcmmodel` writer, whose shape-only hash does
    /// not see an Engram branch, refuses any architecture that is not exactly
    /// the preset its reader rebuilds.
    /// Fails if: an Engram model is written as the branchless preset.
    func testTheDcmmodelWriterRefusesAnEngramArchitecture() throws {
        var arch = NetworkArchitecture.current
        let branch = try XCTUnwrap(try Self.architecture(seed: .derivedFromModelInitSeed).engram?.branches.first)
        arch.engram = EngramConfiguration(branches: [branch])
        try arch.validate()
        XCTAssertEqual(ModelCheckpointFile.archHash(for: arch), ModelCheckpointFile.archHash(for: .current),
                       "the shape-only hash does not see the branch")
        let weights = arch.weightTensorPlan().map { [Float](repeating: 0.5, count: $0.elementCount) }
        let meta = ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "")
        XCTAssertThrowsError(try ModelCheckpointFile(
            modelID: "20261204-5-DCMM", createdAtUnix: 1_790_000_000, metadata: meta,
            weights: weights, architecture: arch).encode()) { error in
            guard case ModelCheckpointError.architectureNotLegacyPreset = error else {
                return XCTFail("expected architectureNotLegacyPreset, got \(error)")
            }
        }
    }

    /// Protects: `--new-model` reads every flag once: a repeated flag (any of
    /// them) and a value flag without its value are refused, never resolved
    /// to the first occurrence.
    /// Fails if: `--seed 1 --seed 2` mints with seed 1.
    func testNewModelArgumentsRefuseRepeatsAndMissingValues() throws {
        // As production hands them over: the executable's path already dropped.
        let base = ["--new-model", "--architecture", "v4_5block_7x7"]
        let parsed = try NewModelArguments.parse(base + ["--seed", "1", "--name", "n", "--out-model", "/tmp/x"])
        XCTAssertEqual(parsed.seeds, .fromRunSeed(commandLineSeed: 1))
        XCTAssertEqual(parsed.architecture, "v4_5block_7x7")
        XCTAssertEqual(parsed.name, "n")
        XCTAssertEqual(parsed.outPath, "/tmp/x")
        let cases: [([String], NewModelArguments.ParseError)] = [
            (base + ["--seed", "1", "--seed", "2"], .repeatedFlag("--seed")),
            (base + ["--init-seed", "1", "--init-seed", "1"], .repeatedFlag("--init-seed")),
            (base + ["--architecture", "other"], .repeatedFlag("--architecture")),
            (base + ["--name", "a", "--name", "b"], .repeatedFlag("--name")),
            (base + ["--out-model", "a", "--out-model", "b"], .repeatedFlag("--out-model")),
            (base + ["--new-model"], .repeatedFlag("--new-model")),
            (base + ["--seed"], .missingValue(flag: "--seed")),
            (base + ["--seed", "--name", "x"], .missingValue(flag: "--seed")),
            (["--new-model", "--architecture"], .missingValue(flag: "--architecture")),
            (base + ["--seed", "1", "2"], .unexpectedValue("2")),
            (["stray"] + base, .unexpectedValue("stray")),
            (base + ["--bogus"], .unknownFlag("--bogus")),
            (base + ["--seed", "1", "--init-seed", "2"], .seeds(.seedAndInitSeedTogether)),
            (base + ["--seed", "+1"], .seeds(.notADecimalUInt64(flag: "--seed", text: "+1"))),
        ]
        for (arguments, expected) in cases {
            XCTAssertThrowsError(try NewModelArguments.parse(arguments), arguments.joined(separator: " ")) { error in
                XCTAssertEqual(error as? NewModelArguments.ParseError, expected, arguments.joined(separator: " "))
            }
        }
        XCTAssertEqual(NewModelArguments.ParseError.seeds(.seedAndInitSeedTogether).exitCode, 79)
        XCTAssertEqual(NewModelArguments.ParseError.repeatedFlag("--seed").exitCode, 76)
    }

    /// Protects: a copy is judged per copied head: a target that appends a
    /// head keeps the earlier heads' bit fields, so their tables copy and the
    /// seed is the source's; a copied table whose bit field moved is refused.
    /// Fails if: an appended head refuses a valid copy, or a moved field is
    /// accepted (the trained rows read by other keys).
    func testAGraftJudgesEachCopiedHeadByItsBitField() async throws {
        try requireMetal()
        let eight = { (rows: Int) in EngramHead(rows: rows, width: 8) }
        // The projections' input width grows with the heads, so they are dropped.
        let dropProjections = try GraftMap.parse("\(Self.branchName).value.weight=,\(Self.branchName).key.weight=")

        let source = try Self.sourceModel(try Self.architecture(seed: .stated(5)))
        let appended = try await Self.graft(
            source, onto: try Self.architecture(seed: .derivedFromModelInitSeed,
                                                heads: [eight(1 << 10), eight(1 << 9), eight(1 << 8)]),
            initSeed: 9, map: dropProjections)
        XCTAssertTrue(appended.copied.contains("\(Self.branchName).table0.weight"))
        XCTAssertTrue(appended.copied.contains("\(Self.branchName).table1.weight"))
        XCTAssertTrue(appended.initialized.contains("\(Self.branchName).table2.weight"))
        XCTAssertEqual(try Self.hashSeed(appended.targetArchitecture), .stated(5))

        // Source head 1 sits at bits 10–19; moved into target head 0 it would
        // read bits 0–9.
        let twoEqual = try Self.sourceModel(try Self.architecture(seed: .stated(5), heads: [eight(1 << 10), eight(1 << 10)]))
        let moved = try GraftMap.parse("\(Self.branchName).table0.weight=,"
            + "\(Self.branchName).table1.weight=\(Self.branchName).table0.weight,"
            + "\(Self.branchName).value.weight=,\(Self.branchName).key.weight=")
        do {
            _ = try await Self.graft(twoEqual, onto: try Self.architecture(seed: .derivedFromModelInitSeed,
                                                                          heads: [eight(1 << 10)]),
                                     initSeed: 9, map: moved)
            XCTFail("a copied table whose bit field moved was accepted")
        } catch {
            guard case ModelDerivation.GraftError.copiedTableIndexedDifferently(let branch, _)? = error as? ModelDerivation.GraftError else {
                return XCTFail("expected copiedTableIndexedDifferently, got \(error)")
            }
            XCTAssertEqual(branch, Self.branchName)
        }
    }

    /// A small champion built through the controller's own Build Network.
    @MainActor
    private func builtController() async throws -> SessionController {
        let controller = SessionController()
        var arch = NetworkArchitecture.current
        arch.blockGroups[0].count = 1
        arch.blockGroups[0].channels = 16
        controller.buildNetwork(architecture: arch, enteredInitSeed: nil, naming: .unnamedWithoutPreset)
        let deadline = Date().addingTimeInterval(120)
        while controller.isBuilding {
            guard Date() < deadline else { throw XCTSkip("the build did not finish within 120 s") }
            try await Task.sleep(for: .milliseconds(50))
        }
        XCTAssertNotNil(controller.network)
        return controller
    }

    /// Protects: a start that fails before its lineage segment begins leaves
    /// the build's run seed with the champion, so the retry runs on the same
    /// seed; the start that gets under way spends it.
    /// Fails if: the seed is taken when the start resolves it (a failed start
    /// then makes its retry draw a second seed).
    @MainActor
    func testAFailedStartKeepsTheBuildSeedForItsRetry() async throws {
        try requireMetal()
        let controller = try await builtController()
        let carried = try XCTUnwrap(controller.builtChampionRunSeed)
        let p = TrainingParameters.shared
        XCTAssertEqual(controller.freshStartRunSeed(resumingWithoutItsRun: false, settings: p), carried)
        // The start failed before `noteRunLineageBegan`; the retry:
        XCTAssertEqual(controller.freshStartRunSeed(resumingWithoutItsRun: false, settings: p), carried)
        controller.noteRunLineageBegan(with: carried)
        XCTAssertNil(controller.builtChampionRunSeed)
    }

    /// Protects: a weight replacement drops the build seed when it begins, so
    /// a load that fails partway (weights of uncertain origin) never runs on it.
    /// Fails if: the seed survives until a successful load records a new origin.
    @MainActor
    func testAWeightReplacementDropsTheBuildSeedWhenItBegins() async throws {
        try requireMetal()
        let controller = try await builtController()
        XCTAssertNotNil(controller.builtChampionRunSeed)
        controller.noteChampionWeightsReplaced()
        XCTAssertNil(controller.builtChampionRunSeed)
    }
}
