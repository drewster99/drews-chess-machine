import XCTest
@testable import DrewsChessMachine

/// The five Engram health rules (rules 15–19, Engram plan "Warning signs"):
/// each raises on the synthetic observation that crosses its threshold,
/// clears on one back past its clear level with the rule's own sustain, and
/// never has data — or fires — on an observation of a model without Engram.
/// The evaluator is driven directly with `EngramStepObservation`s, so each
/// rule's arithmetic is pinned without a GPU.
final class EngramHealthRuleTests: XCTestCase {

    private typealias S = TrainingHealthTestSupport

    // MARK: - Fixtures

    /// One branch, one head, every measurement healthy unless overridden.
    private static func observation(
        step: Int,
        gateMean: Double? = 0.5,
        contribution: Double = 0.1,
        valueNorm: Double? = 0.5,
        gradientShare: Double? = 0.1,
        distinct: Int = 5_000,
        lookups: Int = 262_144,
        rows: Int = 1 << 20,
        outOfRange: Int = 0,
        rowNormMax: Double? = 2.0,
        nonFiniteRows: Int = 0,
        initialScale: Double? = 1.0,
        tablesRead: Bool = true,
        distinctPositions: Int? = nil
    ) -> EngramStepObservation {
        let window = EngramBranchWindowReading(
            branch: "engram0",
            heads: [EngramBranchWindowReading.HeadUsage(
                rows: rows, windowDistinctRows: distinct, runDistinctRows: distinct, windowLookups: lookups,
                windowOutOfRangeLookups: outOfRange)],
            // Every looked-up position distinct unless a test says otherwise.
            distinctPositions: EngramDistinctPositions(count: distinctPositions ?? lookups / 64, reachedCap: false),
            gate: gateMean.map {
                EngramBranchWindowReading.Gate(
                    steps: 5, mean: $0, standardDeviation: 0.1, fractionBelow: 0, fractionAbove: 0,
                    contributionRatio: contribution)
            },
            gradientShare: gradientShare.map { EngramBranchWindowReading.GradientShare(share: $0, trainerStep: step) })
        let tables = EngramBranchTableState(
            branch: "engram0",
            heads: [EngramRowNormSummary(rows: rows, nonFiniteRows: nonFiniteRows, p50: 1.0, p99: 1.5, max: rowNormMax)],
            valueWeightNorm: valueNorm ?? 0, keyWeightNorm: 3.0)
        return EngramStepObservation(trainerStep: step, branches: [EngramStepObservation.Branch(
            window: window, tables: tablesRead ? tables : nil, initialRowNormScales: [initialScale],
            distinctKeysPerPosition: 64)])
    }

    private static func engramObservation(_ engram: EngramStepObservation) -> TrainingHealthObservation {
        TrainingHealthObservation(
            trainerStep: engram.trainerStep, window: nil, layerHealth: nil, engram: engram, stamp: S.stamp(),
            effectiveLearningRate: nil, effectiveMomentum: nil)
    }

    private static func config(gate: Int = 0) throws -> TrainingHealthConfig {
        try S.config(learningGraceSteps: 0, lrWarmupSteps: gate)
    }

    private static func evaluator() -> TrainingHealthEvaluator {
        TrainingHealthEvaluator(valueFC1Applicability: .applies)
    }

    private static func events(
        _ evaluation: TrainingHealthEvaluation, _ rule: TrainingHealthRule
    ) -> [TrainingHealthEvent] {
        evaluation.events.filter { $0.rule == rule }
    }

    // MARK: - engram_memory_ignored

    /// Protects: a gate that never opens, or a value projection that never
    /// leaves zero, raises a warning past the learning gate (two evaluations
    /// over ≥ 50 steps) and not before it; it clears only with both measures
    /// at twice their raise levels.
    /// Fails if: either arm, the gate, the sustain or the hysteresis changes.
    func testMemoryIgnoredRaisesOnALowGateOrValueNormAndClears() throws {
        let config = try Self.config(gate: 1000)
        var evaluator = Self.evaluator()
        // Before the gate: held, never raised.
        for step in [100, 200] {
            let result = evaluator.evaluate(Self.engramObservation(Self.observation(step: step, gateMean: 0.001)), config: config)
            XCTAssertTrue(Self.events(result, .engramMemoryIgnored).isEmpty)
        }
        _ = evaluator.evaluate(Self.engramObservation(Self.observation(step: 1000, gateMean: 0.01)), config: config)
        let raised = evaluator.evaluate(Self.engramObservation(Self.observation(step: 1050, gateMean: 0.01)), config: config)
        let raise = try XCTUnwrap(Self.events(raised, .engramMemoryIgnored).first)
        XCTAssertEqual(raise.kind, .raise)
        XCTAssertEqual(raise.severity, .warning)
        XCTAssertEqual(raise.value, "engram0:gate=0.0100,valueNorm=0.5")
        XCTAssertEqual(raise.detail, "branches=engram0")

        // Between the levels: held. Above both clear levels twice: cleared.
        let held = evaluator.evaluate(Self.engramObservation(Self.observation(step: 1100, gateMean: 0.03)), config: config)
        XCTAssertTrue(Self.events(held, .engramMemoryIgnored).isEmpty)
        _ = evaluator.evaluate(Self.engramObservation(Self.observation(step: 1150, gateMean: 0.05)), config: config)
        let cleared = evaluator.evaluate(Self.engramObservation(Self.observation(step: 1200, gateMean: 0.05)), config: config)
        XCTAssertEqual(Self.events(cleared, .engramMemoryIgnored).map(\.kind), [.clear])

        // The value-norm arm alone.
        var valueOnly = Self.evaluator()
        _ = valueOnly.evaluate(Self.engramObservation(Self.observation(step: 1000, valueNorm: 5e-5)), config: config)
        let valueRaised = valueOnly.evaluate(Self.engramObservation(Self.observation(step: 1050, valueNorm: 5e-5)), config: config)
        XCTAssertEqual(Self.events(valueRaised, .engramMemoryIgnored).map(\.kind), [.raise])
    }

    // MARK: - engram_memory_dominant

    /// Protects: a contribution ratio above 1.0 raises only when sustained
    /// (three evaluations over ≥ 100 steps) and clears below 0.7.
    /// Fails if: the level, the sustain or the clear changes.
    func testMemoryDominantNeedsASustainedRatioAboveOne() throws {
        let config = try Self.config()
        var evaluator = Self.evaluator()
        let first = evaluator.evaluate(Self.engramObservation(Self.observation(step: 50, contribution: 1.4)), config: config)
        XCTAssertTrue(Self.events(first, .engramMemoryDominant).isEmpty)
        _ = evaluator.evaluate(Self.engramObservation(Self.observation(step: 100, contribution: 1.4)), config: config)
        let raised = evaluator.evaluate(Self.engramObservation(Self.observation(step: 150, contribution: 1.4)), config: config)
        let raise = try XCTUnwrap(Self.events(raised, .engramMemoryDominant).first)
        XCTAssertEqual(raise.kind, .raise)
        XCTAssertEqual(raise.value, "contrib=1.4000")
        XCTAssertEqual(raise.threshold, "contrib>1")
        _ = evaluator.evaluate(Self.engramObservation(Self.observation(step: 200, contribution: 0.5)), config: config)
        let cleared = evaluator.evaluate(Self.engramObservation(Self.observation(step: 250, contribution: 0.5)), config: config)
        XCTAssertEqual(Self.events(cleared, .engramMemoryDominant).map(\.kind), [.clear])
    }

    // MARK: - engram_table_runaway

    /// Protects: a row norm at 50× the starting scale is an immediate
    /// warning, a non-finite table value escalates it to critical, and a
    /// zero-initialized table (no scale) is judged by the non-finite arm only.
    /// Fails if: the ratio, its scale or the non-finite arm changes.
    func testTableRunawayWarnsAtFiftyTimesTheScaleAndIsCriticalWhenNonFinite() throws {
        let config = try Self.config()
        var evaluator = Self.evaluator()
        let healthy = evaluator.evaluate(Self.engramObservation(Self.observation(step: 50, rowNormMax: 49)), config: config)
        XCTAssertTrue(Self.events(healthy, .engramTableRunaway).isEmpty)
        let warned = evaluator.evaluate(Self.engramObservation(Self.observation(step: 100, rowNormMax: 50)), config: config)
        let warning = try XCTUnwrap(Self.events(warned, .engramTableRunaway).first)
        XCTAssertEqual(warning.kind, .raise)
        XCTAssertEqual(warning.severity, .warning)
        XCTAssertEqual(warning.value, "maxRatio=50.00 nonFiniteRows=0")
        XCTAssertEqual(warning.detail, "table=engram0.table0")
        let escalated = evaluator.evaluate(
            Self.engramObservation(Self.observation(step: 150, rowNormMax: 50, nonFiniteRows: 3)), config: config)
        let escalation = try XCTUnwrap(Self.events(escalated, .engramTableRunaway).first)
        XCTAssertEqual(escalation.kind, .escalate)
        XCTAssertEqual(escalation.severity, .critical)

        var zeroInit = Self.evaluator()
        let noScale = zeroInit.evaluate(
            Self.engramObservation(Self.observation(step: 50, rowNormMax: 1e6, initialScale: nil)), config: config)
        XCTAssertTrue(Self.events(noScale, .engramTableRunaway).isEmpty, "a zero-init table has no starting scale")
        let nonFinite = zeroInit.evaluate(
            Self.engramObservation(Self.observation(step: 100, nonFiniteRows: 1, initialScale: nil)), config: config)
        XCTAssertEqual(Self.events(nonFinite, .engramTableRunaway).map(\.severity), [.critical])

        // Back under 25× clears a warning.
        var recovering = Self.evaluator()
        _ = recovering.evaluate(Self.engramObservation(Self.observation(step: 50, rowNormMax: 60)), config: config)
        let cleared = recovering.evaluate(Self.engramObservation(Self.observation(step: 100, rowNormMax: 20)), config: config)
        XCTAssertEqual(Self.events(cleared, .engramTableRunaway).map(\.kind), [.clear])
    }

    /// Protects (A3): non-finite row counts whose total passes `Int.max`
    /// (two branches of a damaged log, each accepted alone) are summed with
    /// saturation, so the rule raises critical with `Int.max` instead of
    /// trapping.
    /// Fails if: the total is summed with `+=` (an overflow trap).
    func testTableRunawayNonFiniteTotalSaturatesInsteadOfTrapping() throws {
        let config = try Self.config()
        var evaluator = Self.evaluator()
        let one = Self.observation(step: 50, rows: Int.max, nonFiniteRows: Int.max - 1)
        let branch = try XCTUnwrap(one.branches.first)
        let renamed = EngramStepObservation.Branch(
            window: EngramBranchWindowReading(
                branch: "engram1", heads: branch.window.heads, distinctPositions: branch.window.distinctPositions,
                gate: branch.window.gate, gradientShare: branch.window.gradientShare),
            tables: branch.tables.map {
                EngramBranchTableState(branch: "engram1", heads: $0.heads, valueWeightNorm: $0.valueWeightNorm,
                                       keyWeightNorm: $0.keyWeightNorm)
            },
            initialRowNormScales: branch.initialRowNormScales, distinctKeysPerPositionByHead: branch.distinctKeysPerPositionByHead)
        let two = EngramStepObservation(trainerStep: 50, branches: [branch, renamed])
        let result = evaluator.evaluate(Self.engramObservation(two), config: config)
        let raise = try XCTUnwrap(Self.events(result, .engramTableRunaway).first)
        XCTAssertEqual(raise.severity, .critical)
        XCTAssertTrue(raise.value.hasSuffix("nonFiniteRows=\(Int.max)"), raise.value)
    }

    // MARK: - engram_gradient_dominance

    /// Protects: the tables' share of the squared gradient norm above 0.5
    /// raises after three evaluations over ≥ 100 steps (one alone does not),
    /// and the branches' shares add.
    /// Fails if: the level, the sustain or the sum over branches changes.
    func testGradientDominanceNeedsSeveralLinesAboveHalf() throws {
        let config = try Self.config()
        var evaluator = Self.evaluator()
        _ = evaluator.evaluate(Self.engramObservation(Self.observation(step: 50, gradientShare: 0.6)), config: config)
        let dip = evaluator.evaluate(Self.engramObservation(Self.observation(step: 100, gradientShare: 0.4)), config: config)
        XCTAssertTrue(Self.events(dip, .engramGradientDominance).isEmpty, "the streak restarts below the level")
        for step in [150, 200] {
            let result = evaluator.evaluate(Self.engramObservation(Self.observation(step: step, gradientShare: 0.6)), config: config)
            XCTAssertTrue(Self.events(result, .engramGradientDominance).isEmpty)
        }
        let raised = evaluator.evaluate(Self.engramObservation(Self.observation(step: 250, gradientShare: 0.6)), config: config)
        let raise = try XCTUnwrap(Self.events(raised, .engramGradientDominance).first)
        XCTAssertEqual(raise.value, "tableGradSqShare=0.6000")

        // Two branches at 0.3 each are 0.6 together.
        let one = Self.observation(step: 0, gradientShare: 0.3).branches[0]
        let twoBranches = { (step: Int) in
            EngramStepObservation(trainerStep: step, branches: [one, one])
        }
        var summed = Self.evaluator()
        var kinds: [TrainingHealthEvent.Kind] = []
        for step in [50, 100, 150] {
            kinds += Self.events(summed.evaluate(Self.engramObservation(twoBranches(step)), config: config),
                                 .engramGradientDominance).map(\.kind)
        }
        XCTAssertEqual(kinds, [.raise])
    }

    // MARK: - engram_index_anomaly

    /// Protects: the rule's two floors and the out-of-table arm — critical
    /// below half of min(64 keys per position, rows) or on any out-of-table
    /// lookup, warning below 1% of min(lookups, rows) — and a clear once the
    /// window is back above both.
    /// Fails if: a floor, its fraction or the out-of-range arm changes.
    func testIndexAnomalyFloorsAndOutOfRangeLookups() throws {
        let config = try Self.config()
        // min(262144, 2^20) × 1% = 2621.44: 2621 distinct rows warn, 2622 do not.
        var evaluator = Self.evaluator()
        let healthy = evaluator.evaluate(Self.engramObservation(Self.observation(step: 50, distinct: 2622)), config: config)
        XCTAssertTrue(Self.events(healthy, .engramIndexAnomaly).isEmpty)
        let narrow = evaluator.evaluate(Self.engramObservation(Self.observation(step: 100, distinct: 2621)), config: config)
        let warning = try XCTUnwrap(Self.events(narrow, .engramIndexAnomaly).first)
        XCTAssertEqual(warning.severity, .warning)
        XCTAssertEqual(warning.value, "distinct=2621 lookups=262144 rows=1048576 oob=0")
        XCTAssertEqual(warning.threshold, "distinct<0.01xmin(rows,64xpositions)")
        // Half of 64 = 32: 31 distinct rows are critical.
        let collapsed = evaluator.evaluate(Self.engramObservation(Self.observation(step: 150, distinct: 31)), config: config)
        XCTAssertEqual(Self.events(collapsed, .engramIndexAnomaly).map(\.kind), [.escalate])
        XCTAssertEqual(Self.events(collapsed, .engramIndexAnomaly).map(\.severity), [.critical])

        // A small table: the key floor is half its rows; a single-step
        // window's fraction floor is small (2048 lookups → 20.48).
        var small = Self.evaluator()
        let smallHealthy = small.evaluate(
            Self.engramObservation(Self.observation(step: 50, distinct: 21, lookups: 2048, rows: 32)), config: config)
        XCTAssertTrue(Self.events(smallHealthy, .engramIndexAnomaly).isEmpty)
        let smallCollapsed = small.evaluate(
            Self.engramObservation(Self.observation(step: 100, distinct: 15, lookups: 2048, rows: 32)), config: config)
        XCTAssertEqual(Self.events(smallCollapsed, .engramIndexAnomaly).map(\.severity), [.critical])

        var outOfRange = Self.evaluator()
        let oob = outOfRange.evaluate(Self.engramObservation(Self.observation(step: 50, outOfRange: 1)), config: config)
        let oobEvent = try XCTUnwrap(Self.events(oob, .engramIndexAnomaly).first)
        XCTAssertEqual(oobEvent.severity, .critical)
        XCTAssertEqual(oobEvent.value, "distinct=5000 lookups=262144 rows=1048576 oob=1")
        let cleared = outOfRange.evaluate(Self.engramObservation(Self.observation(step: 100)), config: config)
        XCTAssertEqual(Self.events(cleared, .engramIndexAnomaly).map(\.kind), [.clear])
    }

    // MARK: - Models without Engram

    /// Protects: rules 15–19 read only the Engram observation. A live or a
    /// checkpoint evaluation (all a model without Engram ever gets) gives
    /// them no data, never counts them as "no data" on the check line, and
    /// never raises them; an Engram observation feeds only them.
    /// Fails if: an Engram rule reads another tier's input, or another rule
    /// reads the Engram observation.
    func testEngramRulesNeverFireOrCountWithoutAnEngramObservation() throws {
        let config = try Self.config()
        var evaluator = Self.evaluator()
        let engramRules = TrainingHealthRule.allCases.filter(TrainingHealthEvaluator.isEngramRule)
        XCTAssertEqual(engramRules, [.engramMemoryIgnored, .engramMemoryDominant, .engramTableRunaway,
                                     .engramGradientDominance, .engramIndexAnomaly])
        for step in stride(from: 50, through: 500, by: 50) {
            let live = evaluator.evaluate(S.liveObservation(step: step), config: config)
            XCTAssertTrue(live.events.allSatisfy { !TrainingHealthEvaluator.isEngramRule($0.rule) })
            XCTAssertTrue(live.noDataRules.allSatisfy { !TrainingHealthEvaluator.isEngramRule($0) })
            let checkpoint = evaluator.evaluate(S.checkpointObservation(step: step, digest: S.deadDigest(dead: 0)),
                                                config: config)
            XCTAssertTrue(checkpoint.noDataRules.allSatisfy { !TrainingHealthEvaluator.isEngramRule($0) })
        }
        // An Engram observation that cannot be judged (no gate, no tables, no
        // lookups) is "no data" for exactly the Engram rules.
        let empty = EngramStepObservation(trainerStep: 600, branches: [EngramStepObservation.Branch(
            window: EngramBranchWindowReading(branch: "engram0", heads: [],
                                              distinctPositions: EngramDistinctPositions(count: 0, reachedCap: false),
                                              gate: nil, gradientShare: nil),
            tables: nil, initialRowNormScales: [], distinctKeysPerPosition: 64)])
        let result = evaluator.evaluate(Self.engramObservation(empty), config: config)
        XCTAssertEqual(Set(result.noDataRules), Set(engramRules))
        XCTAssertTrue(result.events.isEmpty)
    }

    /// Protects: the monitor's Engram evaluation commits through the same
    /// stamp check as every other, logs its events, and counts with the
    /// checkpoint-tier evaluations on the check line.
    /// Fails if: `evaluateEngram` skips the stamp validation or the log.
    func testTheMonitorEvaluatesAnEngramObservation() throws {
        let monitor = TrainingHealthMonitor(valueFC1Applicability: .applies)
        let config = try Self.config()
        let lines = SyncBox<[String]>([])
        let sink: TrainingHealthLogSink = { line in lines.mutate { $0.append(line.text) } }
        let stamp = monitor.observationStamp()
        let evaluation = try XCTUnwrap(monitor.evaluateEngram(
            stamp: stamp, observation: Self.observation(step: 50, outOfRange: 2), config: config, log: sink))
        XCTAssertEqual(evaluation.events.map(\.rule), [.engramIndexAnomaly])
        XCTAssertTrue(lines.value.contains { $0.hasPrefix("[ALARM] health raise rule=engram_index_anomaly severity=critical") },
                      "\(lines.value)")
        XCTAssertEqual(monitor.segmentSummary().evaluations, 1)

        let stale = TrainingHealthStamp(runID: UUID(), generation: 0, stepsTrainedByThisProcess: 0,
                                        lastRecordedTrainerStep: nil)
        XCTAssertNil(monitor.evaluateEngram(stamp: stale, observation: Self.observation(step: 100), config: config, log: sink))
        XCTAssertTrue(lines.value.contains { $0.hasPrefix("[HEALTH] stale engram observation ignored") }, "\(lines.value)")
    }

    // MARK: - Review fixes (phase 6)

    /// Protects: the warning floor is bounded by the distinct keys the
    /// window offered — 64 per distinct position — not by its raw lookups.
    /// 262,144 lookups touching 100 distinct rows: from 100 positions (at
    /// most 6,400 keys, floor 64) that is healthy; from 10,000 positions
    /// (floor 1% of min(262,144, 2²⁰) = 2,621) it warns. 64 rows from one
    /// repeated position are healthy.
    /// Fails if: the floor reads min(lookups, rows) again, or ignores the
    /// positions.
    func testIndexAnomalyFloorFollowsDistinctPositions() throws {
        let config = try Self.config()
        for (distinct, positions) in [(100, 100), (64, 1)] {
            var evaluator = Self.evaluator()
            let result = evaluator.evaluate(Self.engramObservation(
                Self.observation(step: 50, distinct: distinct, distinctPositions: positions)), config: config)
            XCTAssertTrue(Self.events(result, .engramIndexAnomaly).isEmpty, "\(distinct)/\(positions): \(result.events)")
        }
        var many = Self.evaluator()
        let warned = many.evaluate(Self.engramObservation(
            Self.observation(step: 50, distinct: 100, distinctPositions: 10_000)), config: config)
        XCTAssertEqual(Self.events(warned, .engramIndexAnomaly).map(\.severity), [.warning])
    }

    /// Two branches, the second's head the offender; the first's head has
    /// the larger finite ratio and the lower coverage.
    private static func twoBranchObservation(step: Int, secondNonFinite: Int, secondOutOfRange: Int) -> EngramStepObservation {
        let healthy = observation(step: step, distinct: 3000, rowNormMax: 40).branches[0]
        let offender = observation(step: step, distinct: 9000, outOfRange: secondOutOfRange, rowNormMax: 2,
                                   nonFiniteRows: secondNonFinite).branches[0]
        let renamed = EngramStepObservation.Branch(
            window: EngramBranchWindowReading(branch: "engram1", heads: offender.window.heads,
                                              distinctPositions: offender.window.distinctPositions,
                                              gate: offender.window.gate, gradientShare: offender.window.gradientShare),
            tables: offender.tables.map {
                EngramBranchTableState(branch: "engram1", heads: $0.heads, valueWeightNorm: $0.valueWeightNorm,
                                       keyWeightNorm: $0.keyWeightNorm)
            },
            initialRowNormScales: offender.initialRowNormScales, distinctKeysPerPosition: 64)
        return EngramStepObservation(trainerStep: step, branches: [healthy, renamed])
    }

    /// Protects: a critical raise names the head that met the critical
    /// condition — the table with non-finite rows (runaway) and the head
    /// with out-of-table lookups (index anomaly) — not the head with the
    /// largest finite ratio or the lowest coverage.
    /// Fails if: the critical arm reports the warning arm's head.
    func testCriticalRaisesNameTheOffendingHead() throws {
        let config = try Self.config()
        var runaway = Self.evaluator()
        let nonFinite = runaway.evaluate(Self.engramObservation(
            Self.twoBranchObservation(step: 50, secondNonFinite: 2, secondOutOfRange: 0)), config: config)
        let runawayRaise = try XCTUnwrap(Self.events(nonFinite, .engramTableRunaway).first)
        XCTAssertEqual(runawayRaise.severity, .critical)
        XCTAssertEqual(runawayRaise.detail, "table=engram1.table0")

        var anomaly = Self.evaluator()
        let outside = anomaly.evaluate(Self.engramObservation(
            Self.twoBranchObservation(step: 50, secondNonFinite: 0, secondOutOfRange: 4)), config: config)
        let anomalyRaise = try XCTUnwrap(Self.events(outside, .engramIndexAnomaly).first)
        XCTAssertEqual(anomalyRaise.severity, .critical)
        XCTAssertEqual(anomalyRaise.detail, "table=engram1.table0")
        XCTAssertEqual(anomalyRaise.value, "distinct=9000 lookups=262144 rows=1048576 oob=4")
    }
}
