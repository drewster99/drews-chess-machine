import Metal
import MetalPerformanceShadersGraph
import XCTest
@testable import DrewsChessMachine

/// The weight analyzers against every network feature the app builds
/// (`documentation/plans-active/ANALYZER_COVERAGE_PLAN.md`): each test pins
/// one audit gap's fix.
final class AnalyzerCoverageTests: XCTestCase {

    private func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    /// A one-block tower of `channels` with SE of `seStyle`.
    private static func architecture(
        seStyle: SEStyle, channels: Int = 16, activationStyle: BlockActivationStyle = .pre
    ) -> NetworkArchitecture {
        NetworkArchitecture(
            inputEncoding: .basic30, channels: channels, numBlocks: 1, stemConvKernelSize: 3,
            activationFunction: .relu, blockActivationStyle: activationStyle,
            blockSkipMerge: .cleanAdd, blockUseRezero: true, rezeroAlphaInit: 0.5,
            blockConv1KernelSize: 3, blockConv2KernelSize: 3,
            blockSeStyle: seStyle, blockSeReductionRatio: 4,
            policyHeadStyle: .intermediateConv, policyPreConvChannels: 16,
            valueHeadStyle: .wdlSoftmax, valueHeadConvChannels: 4, valueHeadHiddenUnits: 16,
            computeDataType: .float32
        )
    }

    /// An untrained network's analysis snapshot under its own seed and its
    /// recorded mint precision (lineage schema 8; the running statistics'
    /// start left unrecorded, so they get no init figures).
    private static func snapshot(network: ChessNetwork, initSeed: UInt64) async throws -> AnalyzedNetworkSnapshot {
        let names = (network.trainableVariables + network.bnRunningStatsVariables).map { $0.operation.name }
        let weights = try await network.exportWeights()
        let recorded = ModelInitRecord(initSeed: initSeed, scheme: WeightInitScheme.current, seedSource: .recorded(.entered),
                                       runningStatisticsStart: .unrecorded,
                                       computeDataType: .recorded(network.arch.computeDataType))
        let reference = try await AnalysisInitReferenceCache().reference(architecture: network.arch, initialization: recorded)
        return AnalyzedNetworkSnapshot(
            role: .trainer, modelID: "20261213-1-TEST", architecture: network.arch,
            names: names, weights: weights,
            trainableCount: network.trainableVariables.count, trainingStep: 0,
            trainingStepSource: "test", takenAt: Date(), initReference: reference)
    }

    // MARK: - G2: the SE gate slice follows the block's SE style

    /// Both SE styles report one gate per channel, each sigmoid of the FC2
    /// bias entry that feeds the graph's gate: the first C of 2C for
    /// scale-and-bias, all C for attenuate-only. Before the fix an
    /// attenuate-only block reported C/2 gates.
    func testBothSEStylesReportOneGatePerChannelFromTheGateBias() async throws {
        try requireMetal()
        let channels = 16
        for style in [SEStyle.scaleAndBias, .attenuateOnly] {
            let arch = Self.architecture(seStyle: style, channels: channels)
            let network = try ChessNetwork(arch: arch, bnMode: .training, initialization: .seeded(initSeed: 11))
            let snapshot = try await Self.snapshot(network: network, initSeed: 11)
            let result = try NetworkWeightAnalyzer.run(snapshot: snapshot, modelLabel: snapshot.modelLabel)
            XCTAssertEqual(result.seAttentionDetails.count, 1, "\(style)")
            let detail = try XCTUnwrap(result.seAttentionDetails.first)
            XCTAssertEqual(detail.seStyle, style)
            XCTAssertEqual(detail.channelCount, channels, "\(style)")
            let biasIndex = try XCTUnwrap(snapshot.names.firstIndex(of: "block0_se_fc2_bias"))
            let bias = snapshot.weights[biasIndex]
            XCTAssertEqual(bias.count, style == .scaleAndBias ? 2 * channels : channels, "\(style)")
            let gates = bias.prefix(channels).map { 1.0 / (1.0 + exp(-Double($0))) }
            XCTAssertEqual(detail.baselineGateMean, gates.reduce(0, +) / Double(channels), accuracy: 1e-12, "\(style)")
            XCTAssertEqual(detail.baselineGateMin, try XCTUnwrap(gates.min()), accuracy: 1e-12, "\(style)")
            XCTAssertEqual(detail.baselineGateMax, try XCTUnwrap(gates.max()), accuracy: 1e-12, "\(style)")
        }
    }

    /// A block without SE has no SE detail.
    func testABlockWithoutSEHasNoSEDetail() async throws {
        try requireMetal()
        let network = try ChessNetwork(arch: Self.architecture(seStyle: .none), bnMode: .training,
                                       initialization: .seeded(initSeed: 11))
        let snapshot = try await Self.snapshot(network: network, initSeed: 11)
        let result = try NetworkWeightAnalyzer.run(snapshot: snapshot, modelLabel: snapshot.modelLabel)
        XCTAssertTrue(result.seAttentionDetails.isEmpty)
    }

    /// A bias whose width is not its style's is refused, never sliced by
    /// guess; so is a gate read for a block without SE.
    func testTheGateBiasRefusesAWidthThatIsNotItsStyles() throws {
        let bias = [Float](repeating: 0.5, count: 32)
        XCTAssertEqual(try NetworkWeightAnalyzer.seGateBias(bias, seStyle: .scaleAndBias, channels: 16, variableName: "b").count, 16)
        XCTAssertEqual(try NetworkWeightAnalyzer.seGateBias(bias, seStyle: .attenuateOnly, channels: 32, variableName: "b").count, 32)
        XCTAssertThrowsError(try NetworkWeightAnalyzer.seGateBias(bias, seStyle: .attenuateOnly, channels: 16, variableName: "b")) {
            XCTAssertEqual($0 as? NetworkWeightAnalyzerError,
                           .seBiasWidthMismatch(variableName: "b", seStyle: .attenuateOnly, expected: 16, got: 32))
        }
        XCTAssertThrowsError(try NetworkWeightAnalyzer.seGateBias(bias, seStyle: .scaleAndBias, channels: 32, variableName: "b")) {
            XCTAssertEqual($0 as? NetworkWeightAnalyzerError,
                           .seBiasWidthMismatch(variableName: "b", seStyle: .scaleAndBias, expected: 64, got: 32))
        }
        XCTAssertThrowsError(try NetworkWeightAnalyzer.seGateBias(bias, seStyle: .none, channels: 16, variableName: "b")) {
            XCTAssertEqual($0 as? NetworkWeightAnalyzerError, .seBiasOnBlockWithoutSE(variableName: "b"))
        }
    }

    // MARK: - G1: the analysis export takes the trainer's velocity layout

    /// A small Engram model (one branch after block 0, two heads).
    private static func engramArchitecture() throws -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 2
        arch.blockGroups[0].channels = 32
        arch.engram = EngramConfiguration(branches: [EngramBranch(
            name: "engram0", featureSet: .patch3x3Square, insertion: .afterBlock(index: 0),
            placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: 7,
                             heads: [EngramHead(rows: 1 << 12, width: 8), EngramHead(rows: 1 << 11, width: 8)]),
            tableInit: .normal(std: 0.35), valueInit: .standard, keyInit: .standard,
            gate: .keyValueDot, storage: .modelComputeDtype)])
        try arch.validate()
        return arch
    }

    /// An Engram trainer whose tables train without momentum (touched rows,
    /// or dense with table momentum off) keeps no table velocity; its
    /// analysis export succeeds and carries the layout, every velocity
    /// tensor sized as the trainable it belongs to. A dense trainer with
    /// table momentum keeps one per trainable. Before the fix the export
    /// required one velocity per trainable and threw on the first two.
    func testTheAnalysisExportTakesEitherVelocityLayout() async throws {
        try requireMetal()
        let arch = try Self.engramArchitecture()
        let trainables = arch.trainableTensorPlan()
        let cases: [(EngramTableOptimizer, TrainerVelocityLayout)] = [
            (try EngramTableOptimizer(update: .touchedRows, momentum: false), .everyTrainableExceptEngramTables),
            (try EngramTableOptimizer(update: .dense, momentum: false), .everyTrainableExceptEngramTables),
            (try EngramTableOptimizer(update: .dense, momentum: true), .everyTrainable),
        ]
        for (optimizer, expectedLayout) in cases {
            let trainer = try ChessTrainer(
                dropoutStream: DCMRandom(seed: 1), arch: arch, initialization: .seeded(initSeed: 3),
                engramTableOptimizer: optimizer)
            let state = try await trainer.exportAnalysisState()
            XCTAssertEqual(state.velocityLayout, expectedLayout, "\(optimizer.logFields)")
            let indices = expectedLayout.velocityTrainableIndices(arch)
            XCTAssertEqual(state.velocity.count, indices.count, "\(optimizer.logFields)")
            for (values, index) in zip(state.velocity, indices) {
                XCTAssertEqual(values.count, trainables[index].elementCount, trainables[index].name)
            }
            if expectedLayout == .everyTrainableExceptEngramTables {
                XCTAssertFalse(indices.contains { trainables[$0].kind == .embeddingTable })
                XCTAssertLessThan(state.velocity.count, state.trainableCount)
            } else {
                XCTAssertEqual(state.velocity.count, state.trainableCount)
            }
        }
    }

    // MARK: - G3: sections come from the architecture, not graph names

    /// Two Engram branches whose graph names read like a block's and the
    /// value head's (`block3_table0`, `value_mem_value_weights`).
    private static func confusableEngramArchitecture() throws -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 2
        arch.blockGroups[0].channels = 32
        func branch(_ name: String, after block: Int, seed: UInt64) -> EngramBranch {
            EngramBranch(
                name: name, featureSet: .patch3x3Square, insertion: .afterBlock(index: block),
                placement: .afterOutputNorm,
                hash: EngramHash(algorithm: .splitmix64BitSlice, seed: seed,
                                 heads: [EngramHead(rows: 1 << 10, width: 8), EngramHead(rows: 1 << 9, width: 8)]),
                tableInit: .normal(std: 0.35), valueInit: .standard, keyInit: .standard,
                gate: .keyValueDot, storage: .modelComputeDtype)
        }
        arch.engram = EngramConfiguration(branches: [branch("block3", after: 0, seed: 7), branch("value_mem", after: 1, seed: 9)])
        try arch.validate()
        return arch
    }

    /// Every plan entry gets a section; each branch's tables and projections
    /// are in its own `engram:<branch>` section; the value and block
    /// sections hold only their own plan families.
    func testEverySectionComesFromThePlan() throws {
        let arch = try Self.confusableEngramArchitecture()
        let plan = arch.weightTensorPlan()
        let sections = try arch.weightTensorSections()
        XCTAssertEqual(sections.count, plan.count)
        for (spec, section) in zip(plan, sections) {
            switch section {
            case .engram(let branch):
                XCTAssertTrue(spec.name.hasPrefix("\(branch)."), spec.name)
            case .value:
                XCTAssertTrue(spec.name.hasPrefix("value."), spec.name)
            case .block(let index):
                XCTAssertTrue(spec.name.hasPrefix("blocks.\(index)."), spec.name)
            case .stem, .towerFinal, .featureSkip, .policy:
                XCTAssertFalse(spec.name.hasPrefix("block3.") || spec.name.hasPrefix("value_mem."), spec.name)
            }
        }
        let engramTensors = Set(zip(plan, sections).compactMap { spec, section -> String? in
            if case .engram = section { return spec.name } else { return nil }
        })
        XCTAssertEqual(engramTensors, [
            "block3.table0.weight", "block3.table1.weight", "block3.value.weight", "block3.key.weight",
            "value_mem.table0.weight", "value_mem.table1.weight", "value_mem.value.weight", "value_mem.key.weight",
        ])
    }

    /// The weight analyzer files every variable of a model with confusable
    /// branch names into its own section (none in a block or the value head
    /// by name), gives every table a row summary and every projection a
    /// per-channel detail; the value-head analyzer reads only the head.
    func testTheAnalyzersSectionAnEngramModelByItsArchitecture() async throws {
        try requireMetal()
        let arch = try Self.confusableEngramArchitecture()
        let network = try ChessNetwork(arch: arch, bnMode: .training, initialization: .seeded(initSeed: 13))
        let snapshot = try await Self.snapshot(network: network, initSeed: 13)
        let result = try NetworkWeightAnalyzer.run(snapshot: snapshot, modelLabel: snapshot.modelLabel)
        let sectionNames = result.sections.map(\.sectionName)
        XCTAssertFalse(sectionNames.contains("other"))
        XCTAssertEqual(sectionNames.filter { $0.hasPrefix("engram:") }, ["engram:block3", "engram:value_mem"])
        XCTAssertEqual(result.sections.flatMap(\.variables).count, snapshot.names.count)
        // Each variable in its plan entry's section; the branches' variables
        // (graph names `<branch>_…`) in their own.
        let planSections = try arch.weightTensorSections()
        for section in result.sections {
            for variable in section.variables {
                let index = try XCTUnwrap(snapshot.names.firstIndex(of: variable.name))
                XCTAssertEqual(section.sectionName, planSections[index].description, variable.name)
                if let owner = ["block3", "value_mem"].first(where: { variable.name.hasPrefix("\($0)_") }) {
                    XCTAssertEqual(section.sectionName, "engram:\(owner)", variable.name)
                }
            }
        }
        XCTAssertEqual(result.engramTableDetails.map(\.branch), ["block3", "block3", "value_mem", "value_mem"])
        XCTAssertEqual(result.engramTableDetails.map(\.head), [0, 1, 0, 1])
        for table in result.engramTableDetails {
            XCTAssertEqual(table.width, 8)
            XCTAssertEqual(table.rowNorms.count, table.rows)
            let drift = try XCTUnwrap(table.drift, "the seeded reference knows the initial table exactly")
            XCTAssertEqual(drift.neverMovedRows, table.rows, "an untrained table has not moved")
        }
        let convNames = Set(result.convOutputChannelDetails.map(\.variableName))
        for name in ["block3_value_weights", "block3_key_weights", "value_mem_value_weights", "value_mem_key_weights"] {
            XCTAssertTrue(convNames.contains(name), name)
        }

        let valueHead = try ValueHeadAnalyzer.run(snapshot: snapshot, modelLabel: snapshot.modelLabel)
        XCTAssertFalse(valueHead.weightStats.isEmpty)
        for stats in valueHead.weightStats {
            XCTAssertTrue(stats.name.hasPrefix("value_"), stats.name)
            XCTAssertFalse(stats.name.hasPrefix("value_mem_"), stats.name)
        }
    }

    // MARK: - G4: bounded-memory percentiles equal the sorted ones

    /// The radix selection gives exactly the sort-and-interpolate numbers,
    /// for signed values with ties, by magnitude, at the ends and for one or
    /// two values.
    func testBoundedPercentilesEqualTheSortedOnes() {
        var generator = DCMRandom(seed: 21)
        let percentiles: [Double] = [0, 1, 10, 25, 50, 75, 90, 99, 100]
        var cases: [[Float]] = [[3], [-2, 5], [0, -0.0, 0, 1e-30, -1e-30]]
        cases.append((0..<10_001).map { _ in Float.random(in: -4...4, using: &generator) })
        cases.append((0..<5_000).map { _ in Float(Int.random(in: -3...3, using: &generator)) })
        cases.append((0..<(1 << 20)).map { _ in Float.random(in: -1e3...1e-3, using: &generator) })
        for values in cases {
            for transform in [FloatPercentiles.Transform.identity, .absoluteValue] {
                let sorted = values.map { transform == .absoluteValue ? abs(Double($0)) : Double($0) }.sorted()
                let expected = percentiles.map { NetworkWeightAnalyzer.percentile(p: $0, sortedAscending: sorted) }
                let got = FloatPercentiles.percentiles(of: values, percentiles, transform: transform)
                XCTAssertEqual(got, expected, "count \(values.count) \(transform)")
            }
        }
        XCTAssertEqual(FloatPercentiles.percentiles(of: [], [50]), [0])
    }

    /// Drift over the moved rows only: one row of a thousand moved by 1
    /// leaves every whole-table quantile below p99.9 at zero, while the
    /// moved-rows distribution reports it.
    func testDriftOfTheMovedRowsIsReportedApart() {
        let rows = 1_000, width = 4
        let initial = [Float](repeating: 0.25, count: rows * width)
        var values = initial
        values[7 * width] += 1
        let analysis = EngramTableAnalysis.analyze(values: values, rows: rows, width: width, initial: initial, topRows: 0)
        let drift = analysis.drift
        XCTAssertEqual(drift?.neverMovedRows, rows - 1)
        XCTAssertEqual(drift?.distance.p99, 0)
        XCTAssertEqual(drift?.movedRowsDistance.count, 1)
        XCTAssertEqual(drift?.movedRowsDistance.p50, 1)
    }

    // MARK: - G5, G6: BN sites classified by activation; LayerNorms apart

    /// A post-activation block with `zero_last_bn_gamma` starts its bn2 at
    /// γ = 0; bn2 feeds no activation, so it is not classified (no dead
    /// channels), while bn1 (feeding ReLU) is. The BN sites are exactly
    /// `LayerHealth.batchNormSites`, in order.
    func testBNSitesFollowLayerHealthAndAZeroGammaBN2IsNotDead() async throws {
        try requireMetal()
        var arch = Self.architecture(seStyle: .scaleAndBias, activationStyle: .post)
        arch.blockGroups[0].branchOutputInit = .zeroLastBNGamma
        try arch.validate()
        let network = try ChessNetwork(arch: arch, bnMode: .training, initialization: .seeded(initSeed: 17))
        let snapshot = try await Self.snapshot(network: network, initSeed: 17)
        let result = try NetworkWeightAnalyzer.run(snapshot: snapshot, modelLabel: snapshot.modelLabel)
        XCTAssertEqual(result.bnLayerDetails.map(\.layerName), LayerHealth.batchNormSites(for: arch).map(\.name))
        let bn2 = try XCTUnwrap(result.bnLayerDetails.first { $0.layerName == "blocks.0.bn2" })
        XCTAssertNil(bn2.activation)
        XCTAssertEqual(bn2.classification, .notApplicableNoActivation)
        XCTAssertNil(bn2.deadChannelCount)
        XCTAssertNil(bn2.parkedChannelCount)
        XCTAssertEqual(bn2.zeroGammaChannelCount, bn2.channelCount, "zero_last_bn_gamma starts every γ at 0")
        let bn1 = try XCTUnwrap(result.bnLayerDetails.first { $0.layerName == "blocks.0.bn1" })
        XCTAssertEqual(bn1.classification, .classified)
        XCTAssertEqual(bn1.deadChannelCount, 0, "a fresh BN (γ 1, β 0) has no dead channel")
    }

    /// A `layer_norm` output norm's γ/β are LayerNorm rows, never BN rows.
    func testResidualLayerNormsHaveTheirOwnRows() async throws {
        try requireMetal()
        var arch = Self.architecture(seStyle: .scaleAndBias)
        arch.blockGroups[0].outputNorm = .layerNorm
        try arch.validate()
        let network = try ChessNetwork(arch: arch, bnMode: .training, initialization: .seeded(initSeed: 19))
        let snapshot = try await Self.snapshot(network: network, initSeed: 19)
        let result = try NetworkWeightAnalyzer.run(snapshot: snapshot, modelLabel: snapshot.modelLabel)
        XCTAssertEqual(result.layerNormDetails.map(\.layerName), ["blocks.0.res_ln"])
        XCTAssertEqual(result.layerNormDetails.first?.channelCount, 16)
        XCTAssertFalse(result.bnLayerDetails.contains { $0.layerName.contains("res_ln") })
    }

    // MARK: - G7: export metadata carries the whole architecture

    /// The metadata stamped on an analysis embeds the architecture file,
    /// which decodes back to the analyzed architecture (Engram branches
    /// included) with the current format version; a headless file's
    /// metadata names the source file and no session.
    func testTheExportMetadataDecodesBackToTheAnalyzedArchitecture() async throws {
        try requireMetal()
        let arch = try Self.confusableEngramArchitecture()
        let network = try ChessNetwork(arch: arch, bnMode: .training, initialization: .seeded(initSeed: 23))
        let snapshot = try await Self.snapshot(network: network, initSeed: 23)
        let source = AnalysisExportMetadata.SourceFile(
            path: "/tmp/model.safetensors", fileSHA256: "ab", contentSHA256: "cd", modelID: snapshot.modelID)
        var result = try NetworkWeightAnalyzer.run(snapshot: snapshot, modelLabel: snapshot.modelLabel)
        result.exportMetadata = AnalysisExportMetadata.headless(sourceFile: source).describing(snapshot)
        let json = try JSONEncoder().encode(result)
        let object = try XCTUnwrap(try JSONSerialization.jsonObject(with: json) as? [String: Any])
        let metadata = try XCTUnwrap(object["exportMetadata"] as? [String: Any])
        XCTAssertNil(metadata["model"], "a headless analysis has no session")
        XCTAssertEqual((metadata["sourceFile"] as? [String: Any])?["fileSHA256"] as? String, "ab")
        let weights = try XCTUnwrap(metadata["analyzedWeights"] as? [String: Any])
        let architectureObject = try XCTUnwrap(weights["architecture"])
        XCTAssertEqual((architectureObject as? [String: Any])?["format_version"] as? Int, ArchitectureFormat.currentVersion)
        let architectureJSON = try JSONSerialization.data(withJSONObject: architectureObject)
        let decoded = try JSONDecoder().decode(VersionedArchitectureFile.self, from: architectureJSON).architecture
        XCTAssertEqual(decoded, arch)
    }

    // MARK: - G11: the weights' initialization through ancestry

    /// R-mxrv's 782,000 file's ancestry (segments left out): a branch from
    /// the GUI-minted `20261201-3-MxRV`, whose run drew seed
    /// 17026497628901686051. In the schema-8 shape (decoded at the current
    /// schema): the drawing run's three start facts stated, here unrecorded
    /// as a copy carried from a schema-7 file states them.
    private static func ancestry(
        leftBy: String = "branch", initialization: String =
            #"{"recorded":true,"value":{"init_compute_data_type":{"recorded":false},"init_running_statistics_start":{"recorded":false},"init_scheme":"dcm-init-1","init_seed":"17026497628901686051","init_seed_source":{"recorded":false}}}"#,
        historyBefore: String = "none"
    ) throws -> LineageRecord.Ancestry {
        let json = """
        {"history_before_oldest_run":"\(historyBefore)","runs":[{"architecture_at_departure":null,
         "initialization":\(initialization),
         "left_at":{"content_sha256":"b9aa0b9816a2983d984d891765c4617048e3b1e6a281c14e9cfd9aa2e13ac960",
          "lineage_run_id":"899F0584-1DE2-436E-BE63-82FDC41FAD85","model_id":"20261201-3-MxRV",
          "segment_id":"1771A470-2697-4054-A68B-37D011456C8E","trainer_completed_steps":0},
         "left_by":"\(leftBy)","lineage_run_id":"899F0584-1DE2-436E-BE63-82FDC41FAD85","segments":[],
         "totals_at_departure":{"cum_games":0,"cum_positions":0,"cum_train_step_sec":0,"cum_trainer_step":0,"cum_wall_sec":0}}]}
        """
        return try JSONDecoder().decode(LineageRecord.Ancestry.self, from: Data(json.utf8))
    }

    /// A branched run with no draw of its own resolves to its ancestor's
    /// seed (R-mxrv: 17026497628901686051); its own draw wins when it has
    /// one; a derive departure, an unrecorded ancestor, a recorded "started
    /// from a file" with nothing older, and a graft in the history leave it
    /// unresolved.
    func testTheWeightsInitializationFollowsBranchesThroughAncestry() throws {
        let ancestorSeed: UInt64 = 17026497628901686051
        let resolved = WeightsInitialization.resolve(
            ownInitialization: nil, ancestry: try Self.ancestry(), derivationHistory: [])
        XCTAssertEqual(resolved.record?.initSeed, ancestorSeed)
        XCTAssertEqual(resolved.record?.scheme, "dcm-init-1")
        XCTAssertEqual(resolved, .drawn(ModelInitRecord(initSeed: ancestorSeed, scheme: "dcm-init-1", seedSource: .unrecorded),
                                        drawnBy: .ancestor(lineageRunID: "899F0584-1DE2-436E-BE63-82FDC41FAD85")))
        XCTAssertEqual(AnalysisInitReference.basis(for: resolved), .modelInitSeed(ancestorSeed))

        let own = ModelInitRecord(initSeed: 5, scheme: WeightInitScheme.current, seedSource: .recorded(.entered))
        XCTAssertEqual(WeightsInitialization.resolve(ownInitialization: own, ancestry: try Self.ancestry(), derivationHistory: []),
                       .drawn(own, drawnBy: .thisRun))

        for (ancestry, what) in [
            (try Self.ancestry(leftBy: "derive"), "a derive departure"),
            (try Self.ancestry(initialization: #"{"recorded":false}"#), "an unrecorded ancestor"),
            (try Self.ancestry(initialization: #"{"recorded":true,"value":null}"#), "a file start with nothing older"),
            (try Self.ancestry(initialization: #"{"recorded":true,"value":null}"#, historyBefore: "unrecorded"), "unrecorded history"),
            (LineageRecord.Ancestry.fresh, "no ancestry"),
        ] {
            let result = WeightsInitialization.resolve(ownInitialization: nil, ancestry: ancestry, derivationHistory: [])
            XCTAssertNil(result.record, what)
            guard case .fallbackSeed(.unresolved(_, _)) = AnalysisInitReference.basis(for: result) else {
                return XCTFail("\(what): an unresolved start must build a fallback reference")
            }
        }
    }

    // MARK: - G8: the scalar value head

    /// A scalar (`scalar_tanh`) head reports its one fc2 bias and one
    /// output column, the W/D/L fields as not applicable, and a per-unit fc1
    /// table — at init, every unit at its own init L2.
    func testTheScalarValueHeadIsAnalyzedAsScalar() async throws {
        try requireMetal()
        var arch = Self.architecture(seStyle: .scaleAndBias)
        arch.valueHeadStyle = .scalarTanh
        try arch.validate()
        let network = try ChessNetwork(arch: arch, bnMode: .training, initialization: .seeded(initSeed: 29))
        let snapshot = try await Self.snapshot(network: network, initSeed: 29)
        let result = try ValueHeadAnalyzer.run(snapshot: snapshot, modelLabel: snapshot.modelLabel)
        XCTAssertEqual(result.headStyle, .scalarTanh)
        XCTAssertNil(result.fc2Bias)
        XCTAssertEqual(result.wdlDetailsNotApplicable, "not applicable: scalar head")
        let bias = try XCTUnwrap(result.scalarFC2Bias)
        XCTAssertEqual(bias.delta, 0)
        XCTAssertEqual(result.fc2Weights?.columnL2Norms.count, 1)
        let fc1 = try XCTUnwrap(result.fc1Units)
        XCTAssertEqual(fc1.unitCount, arch.valueHeadHiddenUnits)
        XCTAssertEqual(fc1.perUnitL2, fc1.initPerUnitL2)
    }

    // MARK: - G9: stem plane support

    /// basic30's six impossible repetition planes never fire, basic25's
    /// edge plane is constant, full10Ply10Reps210's tail matches basic30's.
    func testPlaneSupportMarksImpossibleAndConstantPlanes() {
        let basic30 = InputEncoding.basic30.planeSupport
        XCTAssertEqual(basic30.count, 30)
        XCTAssertEqual(basic30.indices.filter { basic30[$0] == .neverFires }, [20, 21, 22, 24, 26, 28])
        XCTAssertEqual(InputEncoding.basic25.planeSupport.indices.filter { InputEncoding.basic25.planeSupport[$0] != .canFire }, [24])
        XCTAssertEqual(InputEncoding.basic25.planeSupport[24], .constant)
        let full = InputEncoding.full10Ply10Reps210.planeSupport
        XCTAssertEqual(full.indices.filter { full[$0] == .neverFires }, [200, 201, 202, 204, 206, 208])
        for encoding in [InputEncoding.basic20, .basic24, .full10ply200] {
            XCTAssertTrue(encoding.planeSupport.allSatisfy { $0 == .canFire }, "\(encoding)")
            XCTAssertEqual(encoding.planeSupport.count, encoding.planeCount)
        }
    }

    // MARK: - G10: the fc_bottleneck policy FC

    /// An `fc_bottleneck` head reports L2 per pre-conv channel and per
    /// policy channel, at init equal to their init values.
    func testTheFCBottleneckPolicyHeadHasAPerChannelDetail() async throws {
        try requireMetal()
        var arch = Self.architecture(seStyle: .scaleAndBias)
        arch.policyHeadStyle = .fcBottleneck
        arch.policyPreConvChannels = 4
        try arch.validate()
        let network = try ChessNetwork(arch: arch, bnMode: .training, initialization: .seeded(initSeed: 31))
        let snapshot = try await Self.snapshot(network: network, initSeed: 31)
        let result = try NetworkWeightAnalyzer.run(snapshot: snapshot, modelLabel: snapshot.modelLabel)
        let fc = try XCTUnwrap(result.policyFCDetail)
        XCTAssertEqual(fc.perPreConvChannelL2.count, 4)
        XCTAssertEqual(fc.perPolicyChannelL2.count, ChessNetwork.policyChannels)
        XCTAssertEqual(fc.perPreConvChannelL2, fc.initPerPreConvChannelL2)
        XCTAssertEqual(fc.perPolicyChannelL2, fc.initPerPolicyChannelL2)
        let other = try NetworkWeightAnalyzer.run(
            snapshot: try await Self.snapshot(
                network: try ChessNetwork(arch: Self.architecture(seStyle: .scaleAndBias), bnMode: .training,
                                          initialization: .seeded(initSeed: 31)), initSeed: 31),
            modelLabel: "x")
        XCTAssertNil(other.policyFCDetail)
    }

    // MARK: - Fix 11: every architecture feature, every analyzer

    /// One small model per architecture feature (each feature in at least
    /// one model, several together where the format combines them): both
    /// block styles, the three SE styles, ReZero off, a LayerNorm output
    /// norm, a width staircase, both feature-skip fusions and destinations,
    /// the three policy styles, both value styles, every input encoding,
    /// bf16, and Engram with two feature sets and both gate modes. Also the
    /// base of `AnalysisTapCoverageTests`' architecture set.
    static func coverageArchitectures() throws -> [(String, NetworkArchitecture)] {
        let base = architecture(seStyle: .scaleAndBias)
        var models: [(String, NetworkArchitecture)] = [("base", base)]
        func variant(_ name: String, _ change: (inout NetworkArchitecture) throws -> Void) rethrows {
            var arch = base
            try change(&arch)
            models.append((name, arch))
        }
        var post = architecture(seStyle: .scaleAndBias, activationStyle: .post)
        post.blockGroups[0].branchOutputInit = .zeroLastBNGamma
        models.append(("post-activation, zero last BN γ", post))
        variant("SE none") { $0.blockGroups[0].seStyle = .none; $0.blockGroups[0].seActivation = .doesNotApply }
        variant("SE attenuate-only") { $0.blockGroups[0].seStyle = .attenuateOnly }
        variant("no ReZero") { $0.blockGroups[0].useRezero = false }
        variant("LayerNorm output") { $0.blockGroups[0].outputNorm = .layerNorm }
        variant("width staircase") { arch in
            var wider = arch.blockGroups[0]
            wider.channels = 32
            arch.blockGroups.append(wider)
        }
        variant("policy simple_conv") { $0.policyHeadStyle = .simpleConv; $0.policyHeadActivation = .doesNotApply }
        variant("policy fc_bottleneck") { $0.policyHeadStyle = .fcBottleneck; $0.policyPreConvChannels = 4 }
        variant("scalar value head") { $0.valueHeadStyle = .scalarTanh }
        for encoding in InputEncoding.allCases {
            variant("encoding \(encoding.rawValue)") { $0.inputEncoding = encoding }
        }
        variant("feature skip concat to both heads") { arch in
            arch.featureSkipSource = .stemOutput
            arch.featureSkipFusion = .concatDirect
            arch.featureSkipToPolicyHead = true
            arch.featureSkipToValueHead = true
        }
        variant("feature skip compress to both heads") { arch in
            arch.featureSkipSource = .stemOutput
            arch.featureSkipFusion = .compressConvBNReLU
            arch.featureSkipToPolicyHead = true
            arch.featureSkipToValueHead = true
            arch.featureSkipActivation = .relu
        }
        variant("feature skip concat to the final block") { arch in
            arch.featureSkipSource = .stemOutput
            arch.featureSkipFusion = .concatDirect
            arch.featureSkipToFinalBlock = true
        }
        try variant("bf16") { arch in
            arch = try arch.withComputeDataType(.bFloat16, tail: .mixedFinalProjection)
        }
        variant("Engram: two feature sets, key-value gate; one set, no gate") { arch in
            func hash(_ seed: UInt64) -> EngramHash {
                EngramHash(algorithm: .splitmix64BitSlice, seed: seed,
                           heads: [EngramHead(rows: 1 << 9, width: 4), EngramHead(rows: 1 << 8, width: 4)])
            }
            arch.engram = EngramConfiguration(branches: [
                EngramBranch(
                    name: "mem", featureSets: [
                        EngramFeatureSetHash(featureSet: .patch3x3Square, hash: hash(3)),
                        EngramFeatureSetHash(featureSet: .patch3x3KnightSquares, hash: hash(4)),
                    ],
                    insertion: .afterStem, placement: .afterOutputNorm,
                    tableInit: .normal(std: 0.35), valueInit: .standard, keyInit: .standard,
                    gate: .keyValueDot, storage: .modelComputeDtype),
                EngramBranch(
                    name: "late", featureSet: .patch3x3Square, insertion: .afterBlock(index: 0),
                    placement: .afterOutputNorm, hash: hash(5),
                    tableInit: .normal(std: 0.35), valueInit: .zero, keyInit: .standard,
                    gate: .none, storage: .modelComputeDtype),
            ])
        }
        return models
    }

    /// Every model: both analyzers and the numerics audit's static checks
    /// run; every variable is in exactly one section, none in "other", each
    /// in its plan entry's section; every Engram head has a table row
    /// summary; a W/D/L-only field is never filled for a scalar head; the BN
    /// rows are exactly the layer-health sites.
    func testEveryArchitectureFeatureIsAnalyzed() async throws {
        try requireMetal()
        for (name, arch) in try Self.coverageArchitectures() {
            XCTAssertNoThrow(try arch.validate(), name)
            let network = try ChessNetwork(arch: arch, bnMode: .training, initialization: .seeded(initSeed: 41))
            let snapshot = try await Self.snapshot(network: network, initSeed: 41)
            let weights = try NetworkWeightAnalyzer.run(snapshot: snapshot, modelLabel: name)
            let sections = try arch.weightTensorSections()
            XCTAssertFalse(weights.sections.contains { $0.sectionName == "other" }, name)
            let variables = weights.sections.flatMap { section in section.variables.map { (section.sectionName, $0.name) } }
            XCTAssertEqual(variables.count, snapshot.names.count, name)
            XCTAssertEqual(Set(variables.map(\.1)).count, snapshot.names.count, "\(name): each variable once")
            for (sectionName, variable) in variables {
                let index = try XCTUnwrap(snapshot.names.firstIndex(of: variable), name)
                XCTAssertEqual(sectionName, sections[index].description, "\(name): \(variable)")
            }
            let headCount = arch.engram?.branches.reduce(0) { $0 + $1.heads.count } ?? 0
            XCTAssertEqual(weights.engramTableDetails.count, headCount, name)
            XCTAssertEqual(weights.bnLayerDetails.map(\.layerName), LayerHealth.batchNormSites(for: arch).map(\.name), name)
            XCTAssertEqual(weights.policyFCDetail != nil, arch.policyHeadStyle == .fcBottleneck, name)

            let valueHead = try ValueHeadAnalyzer.run(snapshot: snapshot, modelLabel: name)
            XCTAssertEqual(valueHead.headStyle, arch.valueHeadStyle, name)
            if arch.valueHeadStyle == .scalarTanh {
                XCTAssertNil(valueHead.fc2Bias, name)
                XCTAssertNotNil(valueHead.scalarFC2Bias, name)
            } else {
                XCTAssertNotNil(valueHead.fc2Bias, name)
                XCTAssertNil(valueHead.scalarFC2Bias, name)
            }
            XCTAssertNotNil(valueHead.fc1Units, name)

            XCTAssertNoThrow(try NumericsAudit.runStatic(
                names: snapshot.names, weights: snapshot.weights, arch: arch, masters: nil, mastersNote: "test",
                biasInitialMean: { try snapshot.initReference.exactInitialMean(of: $0) }), name)
        }

        // With the mint's precision unrecorded (a record before schema 8), the
        // W/D/L bias's draw prior is not known exactly: a narrow mint rounds its
        // log values. The exact-only yardstick refuses it.
        let arch = Self.architecture(seStyle: .scaleAndBias)
        XCTAssertEqual(arch.valueHeadStyle, .wdlSoftmax)
        let reference = try await AnalysisInitReferenceCache().reference(
            architecture: arch,
            initialization: ModelInitRecord(initSeed: 41, scheme: WeightInitScheme.current, seedSource: .recorded(.entered)))
        XCTAssertEqual(reference.mintPrecision, .unrecorded)
        XCTAssertThrowsError(try reference.exactInitialMean(of: "value_wdl_fc2_bias")) { error in
            guard case AnalysisInitReferenceError.initialValuesNotExact = error else {
                return XCTFail("expected initialValuesNotExact, got \(error)")
            }
        }
    }

    /// A head-bias init mean that is not the model's own (an unresolved
    /// start: derive or graft) is reported flagged, not refused; the
    /// exact-only form still treats every mean it is given as exact.
    func testTheAuditFlagsAnInexactHeadBiasInitMean() throws {
        try requireMetal()
        let arch = Self.architecture(seStyle: .scaleAndBias)
        let network = try ChessNetwork(arch: arch, bnMode: .training, initialization: .seeded(initSeed: 43))
        let names = (network.trainableVariables + network.bnRunningStatsVariables).map { $0.operation.name }
        let weights = try network.exportWeightsBlocking()
        let inexact = try NumericsAudit.runStatic(
            names: names, weights: weights, arch: arch, masters: nil, mastersNote: "test",
            biasInitialMeanWithExactness: { _ in (0.5, false) })
        XCTAssertEqual(inexact.valueHeadOffset?.biasInitMeanExact, false)
        XCTAssertEqual(inexact.valueHeadOffset?.biasInitMean, 0.5)
        let exact = try NumericsAudit.runStatic(
            names: names, weights: weights, arch: arch, masters: nil, mastersNote: "test",
            biasInitialMean: { _ in 0.5 })
        XCTAssertEqual(exact.valueHeadOffset?.biasInitMeanExact, true)
    }
}
