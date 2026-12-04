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
            tableWeightDecay: trainer.engramTableWeightDecay)
        telemetry.beginRun()
        recorder?.setEngram(.configured(engram, tableTraining: training))
        return try EngramLog.configLines(architecture: trainer.arch, event: .runStart(path: path, training: training))
    }

    /// At a step line: drain the trainer's window, read the tables on the
    /// trainer's queue, log one `[ENGRAM] step` line per branch through
    /// `log`, record the reading in results.json, and evaluate rules 15–19
    /// when `health` is given (the monitor's stamp is taken before the read,
    /// D2). Returns the evaluation (nil without Engram, without `health`, or
    /// when nothing was committed); the caller records its events and acts on
    /// a stop as for any other evaluation.
    ///
    /// A failed table read never stops training: it is logged, the line
    /// prints `--` for the norms, and the rules that need them have no data.
    static func stepLine(
        trainer: ChessTrainer,
        health: (monitor: TrainingHealthMonitor, config: TrainingHealthConfig)?,
        recorder: CliTrainingRecorder?,
        log: (String) -> Void,
        healthLog: TrainingHealthLogSink
    ) async -> TrainingHealthEvaluation? {
        guard let engram = trainer.arch.engram, let telemetry = trainer.engramTelemetry else { return nil }
        let stamp = health?.monitor.observationStamp()
        let windows = telemetry.drain()
        let tables: [EngramBranchTableState]?
        let trainerStep: Int
        do {
            let read = try await trainer.readEngramTableState()
            tables = read.states
            trainerStep = read.completedTrainSteps
        } catch {
            trainerStep = trainer.completedTrainSteps
            tables = nil
            log("\(EngramLog.tag) table read failed at trainerStep=\(trainerStep): \(error.localizedDescription); "
                + "this line's row norms and projection norms are not measured")
        }
        let observation = EngramStepObservation(
            trainerStep: trainerStep, configuration: engram, windows: windows, tables: tables)
        for line in EngramLog.stepLines(observation) {
            log(line)
        }
        recorder?.recordEngramStep(observation)
        guard let health, let stamp else { return nil }
        return health.monitor.evaluateEngram(
            stamp: stamp, observation: observation, config: health.config, log: healthLog)
    }
}
