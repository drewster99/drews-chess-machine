import Foundation

/// The two points where every training path (GUI Play-and-Train and
/// `--train`, `--replay-corpus`, `--train-vs-uci`) touches the Engram
/// telemetry, written once so the paths cannot drift: the run start (beside
/// the `[RUN]` line) and the step line (beside `[DYNAMICS]`). A model without
/// Engram gets `engram: {"enabled": false}` in results.json and nothing else.
enum EngramRunTelemetry {

    /// At a run start: start the trainer's row-usage run, record the
    /// results.json block, and return the `[ENGRAM] config (run start
    /// <path>)` lines for the caller to log (none without Engram). The
    /// tables' training treatment is the trainer's own, the values it trains
    /// with.
    static func beginRun(trainer: ChessTrainer, path: String, recorder: CliTrainingRecorder?) throws -> [String] {
        guard let engram = trainer.arch.engram else {
            recorder?.setEngram(.off)
            return []
        }
        guard let telemetry = trainer.engramTelemetry else {
            preconditionFailure("a trainer of an Engram architecture always builds its Engram telemetry")
        }
        let training = EngramTableTraining(
            lrMultiplier: Double(trainer.engramTableLRMultiplier),
            tableWeightDecay: trainer.engramTableWeightDecay,
            tableUpdate: trainer.engramTableUpdate,
            tableMomentum: trainer.engramTableMomentum,
            valueProjectionWeightDecay: trainer.engramValueProjectionWeightDecay,
            keyProjectionWeightDecay: trainer.engramKeyProjectionWeightDecay)
        telemetry.beginRun()
        recorder?.setEngram(.configured(engram, tableTraining: training))
        return try EngramLog.configLines(architecture: trainer.arch, event: .runStart(path: path, training: training))
    }

    /// Which step-line read: the shared cadence's, or the last one at a
    /// run's normal end.
    enum StepLineKind: Sendable, Equatable {
        /// On the shared step-line cadence: always written.
        case cadence
        /// At a run's normal end (before its final save): written only when
        /// steps landed since the previous line, so the last partial window
        /// reaches the log, the rules and results.json, and a run whose last
        /// step already had its line writes nothing more.
        case finalFlush
    }

    /// At a step line: take the trainer's Engram cut (drain the window and
    /// read the tables in one turn of its queue), log one `[ENGRAM] step`
    /// line per branch through `log`, record the reading in results.json, and
    /// evaluate rules 15–19 when `health` is given (the monitor's stamp is
    /// taken before the read, D2). Returns the evaluation (nil without
    /// Engram, without `health`, when a final flush had nothing to write, or
    /// when nothing was committed); the caller records its events and acts
    /// on a stop as for any other evaluation.
    ///
    /// A failed table read never stops training: it is logged, the line
    /// prints `--` for the norms, and the rules that need them have no data.
    ///
    /// `dynamicsSample` is the `[DYNAMICS]` sample this step line drained and
    /// logged (nil: none); the tables' gradient share comes from it, never
    /// from a second drain, so both lines describe the same step.
    static func stepLine(
        trainer: ChessTrainer,
        kind: StepLineKind = .cadence,
        dynamicsSample: TrainingDynamicsSample?,
        health: (monitor: TrainingHealthMonitor, config: TrainingHealthConfig)?,
        recorder: CliTrainingRecorder?,
        log: (String) -> Void,
        healthLog: TrainingHealthLogSink
    ) async -> TrainingHealthEvaluation? {
        guard let engram = trainer.arch.engram else { return nil }
        let stamp = health?.monitor.observationStamp()
        guard let cut = await trainer.readEngramStepLineCut(onlyIfStepsLanded: kind == .finalFlush,
                                                                dynamicsSample: dynamicsSample) else { return nil }
        let tables: [EngramBranchTableState]?
        switch cut.tables {
        case .success(let states):
            tables = states
        case .failure(let error):
            tables = nil
            log("\(EngramLog.tag) table read failed at trainerStep=\(cut.completedTrainSteps): \(error.localizedDescription); "
                + "this line's row norms and projection norms are not measured")
        }
        let observation = EngramStepObservation(
            trainerStep: cut.completedTrainSteps, configuration: engram, windows: cut.windows, tables: tables)
        for line in EngramLog.stepLines(observation) {
            log(line)
        }
        recorder?.recordEngramStep(observation)
        guard let health, let stamp else { return nil }
        return health.monitor.evaluateEngram(
            stamp: stamp, observation: observation, config: health.config, log: healthLog)
    }
}
