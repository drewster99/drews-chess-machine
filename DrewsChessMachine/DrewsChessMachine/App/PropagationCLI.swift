import Foundation

/// R8 as an F0b product of an existing map
/// (`--ablation-analysis <run> --ablation-product propagation --ablation-sites …`,
/// `documentation/plans-active/NETWORK_INSIGHT_PLAN.md` R8, phase 8): for every
/// recorded pass of each named site, how the unit's removal changes every site
/// downstream of it in the dataflow graph (`AblationSiteDataflow.downstreamSites`),
/// on a fixed sample of the run's puzzles stratified by category.
///
/// One network per ablated site: the site masked (as the map masked it) and a
/// propagation tap on each downstream site (`AblationPropagationTap`), never a
/// mask there. Per chunk the network runs once with every unit kept and its
/// taps' tensors are kept resident; every pass of the chunk then feeds them
/// back and reads only the per-unit Σ|Δ| and ΣΔ². The downstream sites are
/// those the run measured (a recorded pass): a site the map left out (a spatial map's hidden-unit
/// sites, a partial channel map's heads) can get no R7 statistics, because
/// the stats product needs the map's passes there for its replay check, so
/// tapping it would make propagation demand a product that cannot be made.
/// Each downstream unit's σ is its reference σ from R7's statistics of the
/// run (`--ablation-product stats`), which must exist for every downstream
/// site. The network's intact outputs
/// must agree with production inference on the sample under the map's intact
/// rule (a multi-site network's own check, F4a), and a pass keeping every unit
/// is measured too: its largest mean |Δ| per tap is recorded (0 when the
/// measurement is exact).
///
/// `AblationIndexCLI` runs it after the replay check accepted every named site
/// on this build, holding the run folder's lock.
enum PropagationCLI {
    static let puzzlesFlag = "--propagation-puzzles"

    /// A site's propagation network disagrees with production beyond what
    /// it may (the stats product's readback-disagreement refusal, so the
    /// command exits with the same status for both).
    struct NetworkDisagrees: Error, LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    struct Request {
        let runFolder: URL
        let stored: AblationRunFolder.StoredRun
        let probes: [TacticalProbe]
        let categories: [String]
        let file: ModelCheckpointFile
        let modelFileSHA256: String
        /// Every site of the model (a catalog network's), for the downstream sets.
        let catalog: [AblationSite]
        let units: [AblationMapCLI.Unit]
        let sites: [AblationSiteID]
        /// Sites whose propagation network may differ from production by
        /// name (`--ablation-allow-readback-difference`), up to
        /// `AblationPropagation.maximumAllowedDifferenceFraction`.
        let allowDifference: Set<String>
        let puzzles: Int
        let chunkPositions: Int
    }

    /// The sites a propagation network for `site` measures: every site of
    /// the model with a unit tensor that the run measured (`mapped`, by
    /// name: the sites of its recorded passes) and `site` reaches.
    static func tapSites(of site: AblationSiteID, catalog: [AblationSiteID], mapped: Set<String>,
                         architecture: NetworkArchitecture) -> [AblationSiteID] {
        AblationSiteDataflow.downstreamSites(
            of: site, among: catalog.filter { $0.hasUnitTensor && mapped.contains($0.description) },
            architecture: architecture)
    }

    /// Measures every named site and publishes each site's file and the
    /// manifest after it, so an interrupted run keeps the sites it finished.
    static func run(_ request: Request, makeProduct: (AblationRunFolder.PropagationPayload) -> AblationRunFolder.AnalysisProduct<AblationRunFolder.PropagationPayload>,
                    say: (String) -> Void) throws {
        let recorded = try AblationRunFolder.recordedPasses(
            of: request.stored, all: request.units, passesURL: request.runFolder.appendingPathComponent("passes"),
            rows: request.probes.count, classes: request.file.architecture.valueHeadClasses)
        for note in recorded.notes { say("note: \(note)") }
        // Sites with a recorded pass: a site the manifest names but the map
        // never measured has no pass for the stats product's replay check
        // either, so it can get no statistics and is not tapped.
        let measuredSites = Set(recorded.units.map(\.site.description))
        let indices = try AblationPropagation.stratifiedSample(categories: request.categories, count: request.puzzles)
        let sample = AblationPropagation.Sample(indices: indices, categories: request.categories)
        let probes = indices.map { request.probes[$0] }
        let encoding = request.file.architecture.inputEncoding
        let boards = probes.map { BoardEncoder.encode($0.state, encoding: encoding) }
        let classes = request.file.architecture.valueHeadClasses
        let production = try AblationMapCLI.productionRecord(file: request.file, probes: probes, boards: boards,
                                                             classes: classes, chunk: request.chunkPositions)
        say("propagation sample: \(indices.count) puzzles (\(sample.categoryCounts.count) categories), "
            + "indices \(sample.indicesSHA256.prefix(12))")
        let folder = AblationRunFolder.analysisFolderURL(request.runFolder, product: .propagation)
        var sigmas: [String: [Double]] = [:]
        for site in request.sites {
            let start = Date()
            let passes = recorded.units.filter { $0.site == site }.flatMap { unit in
                unit.methods(request.stored.methods).map { (unit: unit, method: $0) }
            }
            for tap in tapSites(of: site, catalog: request.catalog.map(\.id), mapped: measuredSites,
                                architecture: request.file.architecture)
            where sigmas[tap.description] == nil {
                sigmas[tap.description] = try referenceSigma(site: tap.description, request: request)
            }
            let measured = try measure(site: site, passes: passes, measuredSites: measuredSites, request: request,
                                       probes: probes, boards: boards,
                                       production: production, sample: sample, sigmas: sigmas, say: say)
            let data = try measured.encoded()
            try AblationRunFolder.publishAnalysisFolder(request.runFolder, product: .propagation)
            let name = AblationRunFolder.propagationFileName(site: site.description, build: BuildInfo.buildNumber, contents: data)
            try AblationRunFolder.publishImmutableChild(data, at: folder.appendingPathComponent(name))
            let manifestURL = AblationRunFolder.analysisManifestURL(request.runFolder, product: .propagation)
            let previousIdentity = try FileSafety.existingItem(at: manifestURL)?.identity
            let previous = try AblationRunFolder.analysisProduct(
                named: .propagation, schema: AblationRunFolder.PropagationPayload.schema,
                payload: AblationRunFolder.PropagationPayload.self, runFolder: request.runFolder, run: request.stored)
            let kept = previous.flatMap { $0.modelFileSHA256 == request.modelFileSHA256 ? $0.payload : nil }
            let entry = AblationRunFolder.PropagationPayload.SiteFile(
                site: site.description, file: name, build: BuildInfo.buildNumber, passes: measured.header.passes.count,
                taps: measured.header.taps.count, chunkPositions: request.chunkPositions)
            let payload = (kept ?? AblationRunFolder.PropagationPayload(sample: sample, sites: []))
                .merging([entry], sample: sample)
            let dropped = AblationRunFolder.droppedSites(previous: previous?.payload.sites.map(\.site) ?? [],
                                                         next: payload.sites.map(\.site))
            if !dropped.isEmpty {
                say("note: the propagation product no longer lists \(dropped.joined(separator: ", ")): measured over "
                    + "another sample or model file than this run's (their files stay, unlisted)")
            }
            try AblationRunFolder.publishAnalysisProduct(makeProduct(payload), name: .propagation,
                                                         runFolder: request.runFolder, previousIdentity: previousIdentity)
            let floor = measured.header.taps.map(\.nullPassMaxMeanAbsolute).max() ?? 0
            say(String(format: "propagation %@: %d passes × %d downstream sites in %.1f s; null pass max mean |Δ| %.3g; %@",
                       site.description, measured.header.passes.count, measured.header.taps.count,
                       Date().timeIntervalSince(start), floor, name))
        }
    }

    /// One ablated site's file: its network's intact check, the scale of
    /// every downstream unit, the null pass and every recorded pass.
    private static func measure(site: AblationSiteID, passes: [(unit: AblationMapCLI.Unit, method: AblationMapCLI.Method)],
                                measuredSites: Set<String>,
                                request: Request, probes: [TacticalProbe], boards: [[Float]],
                                production: AblationPassRecord, sample: AblationPropagation.Sample,
                                sigmas: [String: [Double]], say: (String) -> Void) throws -> AblationPropagation.File {
        let architecture = request.file.architecture
        let encoding = architecture.inputEncoding
        let classes = architecture.valueHeadClasses
        let taps = tapSites(of: site, catalog: request.catalog.map(\.id), mapped: measuredSites,
                            architecture: architecture)
        let means: [Float]? = try passes.contains { $0.method == .mean }
            ? AblationRunFolder.readableMeans(site: site, runFolder: request.runFolder, run: request.stored).0 : nil
        guard !taps.isEmpty else {
            // Nothing mapped downstream (value.fc1): the file lists the passes and no
            // tap; there is nothing to measure, so no network runs.
            let header = AblationPropagation.Header(
                schema: AblationPropagation.schema, site: site.description, build: BuildInfo.buildNumber,
                git: BuildInfo.gitHash, modelFileSHA256: request.modelFileSHA256, sampleIndicesSHA256: sample.indicesSHA256,
                puzzles: probes.count, chunkPositions: request.chunkPositions,
                agreement: nil, taps: [], passes: passes.map { .init(unit: $0.unit.name, method: $0.method.rawValue) })
            return try AblationPropagation.File(header: header, values: [])
        }
        let network = try ChessNetwork(arch: architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSites: true, ablationSiteFilter: [site.description],
                                       ablationIntervention: request.stored.intervention,
                                       ablationPropagationTaps: Set(taps.map(\.description)))
        network.commandQueue.label = "PropagationCLI.\(site)"
        let baseCount = network.trainableVariables.count + network.bnRunningStatsVariables.count
        guard request.file.weights.count >= baseCount else {
            throw AblationError.passFailed("the model holds \(request.file.weights.count) tensors, fewer than the network's \(baseCount)")
        }
        let weights = Array(request.file.weights.prefix(baseCount))
        try runBlocking { try await network.loadWeights(weights) }
        guard let siteRecord = network.ablationSites.first(where: { $0.id == site }) else {
            throw AblationError.passFailed("site \(site) was not built")
        }
        let tapRecords = network.ablationPropagationTaps
        // The largest submission this run makes: the chunk, or the whole
        // sample when that is smaller.
        let residentBytes = min(request.chunkPositions, probes.count) * tapRecords.reduce(0) { total, tap in
            total + tap.elementsPerPosition * (tap.dataType == .float32 ? 4 : 2)
        }
        guard residentBytes <= AblationPropagation.maximumResidentBytes else {
            throw AblationError.passFailed("\(site)'s intact activations at \(request.chunkPositions) positions per chunk are "
                + "\(residentBytes) B, above the \(AblationPropagation.maximumResidentBytes) B bound; give a smaller "
                + "\(AblationInterventionRun.chunkFlag)")
        }
        var intactSquares = [Double](repeating: 0, count: tapRecords.count)
        var accumulators = passes.map { _ in AblationPropagation.PassAccumulator(units: tapRecords.map(\.unitCount)) }
        var null = AblationPropagation.PassAccumulator(units: tapRecords.map(\.unitCount))
        var intactRecord = AblationPassRecord(classes: classes)
        var start = 0
        while start < probes.count {
            let end = min(start + request.chunkPositions, probes.count)
            let count = end - start
            let planes = AblationMapCLI.concatenated(boards[start..<end])
            let intact = try runBlocking { try await network.evaluatePropagationIntact(boards: planes, count: count) }
            _ = try intactRecord.append(probes: probes[start..<end], policy: intact.policy, valueProbs: intact.valueProbs)
            for (index, tap) in tapRecords.enumerated() {
                guard let squares = intact.squareSums[tap.id], squares.allSatisfy(\.isFinite) else {
                    throw AblationError.passFailed("no finite intact Σx² of \(tap.id)")
                }
                intactSquares[index] += squares.reduce(0.0) { $0 + Double($1) }
            }
            try addPass(into: &null, network: network, planes: planes, count: count, feeds: [:], intact: intact,
                        taps: tapRecords)
            for (index, pass) in passes.enumerated() {
                let feed = try AblationMapCLI.passFeed(for: pass.unit, method: pass.method, site: siteRecord,
                                                       means: pass.method == .mean ? means : nil, encoding: encoding)
                try autoreleasepool {
                    try addPass(into: &accumulators[index], network: network, planes: planes, count: count,
                                feeds: [site: feed], intact: intact, taps: tapRecords)
                }
            }
            start = end
        }
        let differences = zip(intactRecord.solved, production.solved).filter { $0 != $1 }.count
        let maxNLL = zip(intactRecord.nll, production.nll).map { abs(Double($0) - Double($1)) }.max() ?? 0
        let within = !AblationRunFolder.intactOutsideTolerance(solveDifferences: differences, puzzles: probes.count)
        say("propagation \(site): network intact vs production: \(differences) of \(probes.count) puzzles change solved, "
            + String(format: "max |ΔNLL| %.3g", maxNLL))
        // Reading every downstream site's tensor makes MPSGraph materialize
        // values it otherwise fuses in bf16 (phase 5's all-site readback
        // moved 806 of 90,378 puzzles), so a site's network may be allowed
        // to differ by name, recorded, and never beyond a bound.
        let allowed = !within && request.allowDifference.contains(site.description)
            && Double(differences) <= AblationPropagation.maximumAllowedDifferenceFraction * Double(probes.count)
        guard within || allowed else {
            throw NetworkDisagrees(message: "the propagation network of \(site) differs from production on \(differences) of "
                + "\(probes.count) puzzles (more than one in a thousand" + (request.allowDifference.contains(site.description)
                    ? ", and above the allowed \(AblationPropagation.maximumAllowedDifferenceFraction)" : ", not allowed by name") + ")")
        }
        let rows = tapRecords.map { probes.count * ($0.elementsPerPosition / $0.unitCount) }
        let tapDescriptions = try describeTaps(tapRecords, null: null, rows: rows, intactSquares: intactSquares, sigmas: sigmas)
        let header = AblationPropagation.Header(
            schema: AblationPropagation.schema, site: site.description, build: BuildInfo.buildNumber, git: BuildInfo.gitHash,
            modelFileSHA256: request.modelFileSHA256, sampleIndicesSHA256: sample.indicesSHA256, puzzles: probes.count,
            chunkPositions: request.chunkPositions,
            agreement: .init(puzzles: probes.count, solveDifferences: differences, maxNLLDifference: maxNLL, withinTolerance: within,
                             differenceAllowed: allowed),
            taps: tapDescriptions, passes: passes.map { .init(unit: $0.unit.name, method: $0.method.rawValue) })
        return try AblationPropagation.File(header: header, values: accumulators.flatMap { $0.means(rows: rows) })
    }

    /// Each tap's description: its reference σ and median, the intact mean
    /// square per row and the null pass's largest mean |Δ|.
    private static func describeTaps(_ tapRecords: [AblationPropagationTap], null: AblationPropagation.PassAccumulator,
                                     rows: [Int], intactSquares: [Double],
                                     sigmas: [String: [Double]]) throws -> [AblationPropagation.Tap] {
        let nullMeans = null.means(rows: rows)
        var tapDescriptions: [AblationPropagation.Tap] = []
        var offset = 0
        for (index, tap) in tapRecords.enumerated() {
            guard let sigma = sigmas[tap.id.description], sigma.count == tap.unitCount else {
                throw AblationError.passFailed("no reference σ of \(tap.unitCount) units for \(tap.id)")
            }
            let floors = (0..<tap.unitCount).map { Double(nullMeans[offset + 2 * $0]) }
            // A tap without units has no σ median and no floor: refused,
            // never described with 0 for either.
            guard let medianSigma = AblationPropagation.median(sigma), let floor = floors.max() else {
                throw AblationError.passFailed("tap \(tap.id) has no units")
            }
            offset += 2 * tap.unitCount
            tapDescriptions.append(AblationPropagation.Tap(
                site: tap.id.description, units: tap.unitCount, squares: tap.elementsPerPosition / tap.unitCount, sigma: sigma,
                medianSigma: medianSigma, intactMeanSquareTotal: intactSquares[index] / Double(rows[index]),
                nullPassMaxMeanAbsolute: floor, nullPassMeanAbsolute: floors))
        }
        return tapDescriptions
    }

    /// Each unit's reference σ at `site` from R7's statistics of the run.
    private static func referenceSigma(site: String, request: Request) throws -> [Double] {
        guard let statistics = try AblationRunFolder.siteStatistics(runFolder: request.runFolder, run: request.stored,
                                                                     site: site) else {
            throw AblationError.passFailed("the run has no statistics of \(site), whose σ scales its changes "
                + "(--ablation-analysis … --ablation-product stats --ablation-sites \(site))")
        }
        return statistics.summaries.map(AblationPropagation.referenceSigma)
    }

    private static func addPass(into accumulator: inout AblationPropagation.PassAccumulator, network: ChessNetwork,
                                planes: [Float], count: Int, feeds: [AblationSiteID: ChessNetwork.AblationSiteFeed],
                                intact: ChessNetwork.PropagationIntact, taps: [AblationPropagationTap]) throws {
        let result = try runBlocking {
            try await network.evaluatePropagationPass(boards: planes, count: count, feeds: feeds, intact: intact)
        }
        for (index, tap) in taps.enumerated() {
            guard let absolute = result.absoluteChangeSums[tap.id], let squared = result.squaredChangeSums[tap.id] else {
                throw AblationError.passFailed("no sums of \(tap.id)")
            }
            guard absolute.allSatisfy(\.isFinite), squared.allSatisfy(\.isFinite) else {
                throw AblationError.passFailed("non-finite change at \(tap.id)")
            }
            try accumulator.add(tap: index, absolute: absolute, squared: squared)
        }
    }
}
