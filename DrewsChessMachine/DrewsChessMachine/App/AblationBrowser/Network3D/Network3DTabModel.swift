import AppKit
import Foundation
import Observation
import os

/// The Ablation Browser's 3D tab (`NETWORK_INSIGHT_PLAN.md` R9): the scene of
/// the run's model, the quantity and slice shown, the renderer, and what a
/// click selected. It follows the browser's own state (method, selected
/// pass, puzzle filter, propagation rows, glossary) through observation, so
/// the view recolours whenever the map does; every value comes from those
/// models' readers, never recomputed here.
///
/// Values and instances are built on a GCD queue (191,680 instances on
/// R-mxrv) and published only for the request still current.
@MainActor
@Observable
final class Network3DTabModel {
    enum SceneState {
        /// The glossary (the model's sites) is still being read.
        case waiting(String)
        case building
        case ready(Network3DSceneModel, Network3DRenderer)
        case unavailable(String)
    }

    private enum StatisticsState {
        case notLoaded
        case loading
        /// Every run site's statistics that could be read, and why the
        /// others could not.
        case loaded([String: AblationSiteStatistics], problems: [String])
    }

    private(set) var sceneState: SceneState = .waiting("Reading the model's sites…")
    var quantity: Network3DQuantity = .ablationCost(perSquare: false) {
        didSet { if quantity != oldValue { refresh() } }
    }
    var slice: Network3DSceneModel.Slice = .everything {
        didSet { if slice != oldValue { refresh() } }
    }

    /// How the slice is chosen in the controls; every edit sets `slice`.
    enum SliceKind: String, CaseIterable, Identifiable {
        case everything = "Everything"
        case channel = "Channel"
        case square = "Square"
        var id: String { rawValue }
    }

    var sliceKind: SliceKind = .everything {
        didSet { if sliceKind != oldValue { updateSlice() } }
    }
    /// The unit index a channel slice shows.
    var sliceChannel = 0 {
        didSet { if sliceChannel != oldValue { updateSlice() } }
    }
    /// The file (0 = a) and mover-relative rank (1 = the mover's back rank)
    /// a square slice shows, named as R6 names squares.
    var sliceFile = 4 {
        didSet { if sliceFile != oldValue { updateSlice() } }
    }
    var sliceRank = 4 {
        didSet { if sliceRank != oldValue { updateSlice() } }
    }

    /// "computing…" while a frame is being computed, else empty.
    var computingLabel: String { computing ? "computing…" : "" }

    /// Whether the scene is laid out and drawn by a renderer.
    var sceneIsReady: Bool {
        if case .ready = sceneState { return true }
        return false
    }

    /// The channel slice's range: every unit index of the scene's widest
    /// site; 0...0 until the scene is laid out (the control is disabled then).
    var channelSliceRange: ClosedRange<Int> {
        guard case .ready(let scene, _) = sceneState else { return 0...0 }
        return 0...max(0, scene.slabs.reduce(0) { max($0, $1.units) } - 1)
    }

    /// Whether the channel stepper applies: a channel slice of a laid-out scene.
    var channelSliceEnabled: Bool {
        guard case .ready = sceneState else { return false }
        return sliceKind == .channel
    }

    private func updateSlice() {
        switch sliceKind {
        case .everything:
            slice = .everything
        case .channel:
            slice = .channel(sliceChannel)
        case .square:
            // R6's own mapping from a named square to the encoder frame.
            let squares = AblationSpatialCut(squares: .square(file: sliceFile, rank: sliceRank), channel: nil).encoderSquares
            guard squares.count == 1 else {
                notes.append("square \(sliceFile), \(sliceRank) did not map to one encoder square")
                return
            }
            slice = .square(squares[0])
        }
    }
    /// The quantities the run can show (`Network3DQuantity.available`).
    private(set) var quantities: [Network3DQuantity] = []
    /// What the colours mean: granularity, full scale, coverage.
    private(set) var caption = ""
    /// Sites not drawn, statistics that could not be read, shape mismatches.
    private(set) var notes: [String] = []
    /// The clicked element and what the click selected.
    private(set) var pickText = "Click an element to select the unit the colour is defined on."
    private(set) var computing = false

    /// The frame the renderer holds: what was drawn, for which request. A
    /// click and an export describe this frame, never a quantity still
    /// being computed.
    private struct Published {
        let generation: Int
        let quantity: Network3DQuantity
        let method: String
        let values: Network3DValues
    }

    private var published: Published?
    /// Whether the frame on screen is the current request's (clicks and
    /// export are enabled only then).
    var frameIsCurrent: Bool { published?.generation == generation }

    private weak var browser: AblationBrowserModel?
    private var statistics: StatisticsState = .notLoaded
    private var colours: Network3DColours?
    private var generation = 0
    /// The newest request, read by queued work so a superseded request is
    /// skipped before it computes (rapid previews queue no backlog).
    private let latestRequest = OSAllocatedUnfairLock<Int>(initialState: 0)
    /// Whether the tab is shown (work runs only then) and whether the
    /// browser is being observed (from the first showing on).
    private var active = false
    private var observing = false
    private static let queue = DispatchQueue(label: "Network3DTabModel", qos: .userInitiated)

    init() {}

    /// The tab is shown: follow `browser` (held weakly: the browser owns the
    /// tab) and bring the frame up to date.
    func activate(browser: AblationBrowserModel) {
        self.browser = browser
        active = true
        if observing {
            refresh()
        } else {
            observing = true
            observeBrowser()
        }
    }

    /// The tab is hidden: no recolouring until it is shown again, and work
    /// already queued is superseded (it is skipped, never published).
    func deactivate() {
        active = false
        generation += 1
        let superseded = generation
        latestRequest.withLock { $0 = superseded }
        computing = false
    }

    /// The view's appearance changed (or the view appeared): re-resolve the
    /// colours (light / dark). Applied after the current view update, which
    /// may be what reported it.
    func appearanceChanged(_ appearance: NSAppearance) {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            do {
                let colours = try Network3DColours.resolve(in: appearance)
                guard colours != self.colours else { return }
                self.colours = colours
                self.refresh()
            } catch {
                self.notes.append(error.localizedDescription)
            }
        }
    }

    /// Re-reads the browser's state whenever any of it changes. The
    /// observation fires once per change, before it lands; the follow-up
    /// runs after it on the main actor and observes again.
    private func observeBrowser() {
        withObservationTracking {
            if let browser { Self.readObservedState(of: browser) }
        } onChange: { [weak self] in
            Task { @MainActor in
                guard let self else { return }
                // While hidden, stop observing; `activate` observes again.
                guard self.active else {
                    self.observing = false
                    return
                }
                self.observeBrowser()
            }
        }
        refresh()
    }

    /// Reads every browser property the frame depends on, so observation
    /// registers each; nothing is built here (the filter's rates are read
    /// once, when a filtered frame is built).
    private static func readObservedState(of browser: AblationBrowserModel) {
        _ = browser.glossary == nil
        _ = browser.state
        _ = browser.method
        _ = browser.selectedPassID
        let filter = browser.filter
        _ = filter.result == nil
        _ = filter.preview == nil
        _ = filter.computing
        _ = filter.failure
        _ = filter.indexState
        _ = browser.propagation.rows.count
    }

    // MARK: - Scene

    private func buildSceneIfNeeded() {
        guard case .waiting = sceneState, let browser else { return }
        guard let glossary = browser.glossary else { return }
        if let reason = glossary.unavailableReason {
            sceneState = .unavailable(reason)
            return
        }
        guard let run = browser.run else { return }
        sceneState = .building
        let entries = glossary.networkEntries
        let planes = glossary.inputPlanes
        Self.queue.async { [weak self] in
            let scene = Result { try Network3DSceneModel(entries: entries, inputPlanes: planes) }
            Task { @MainActor in
                guard let self else { return }
                switch scene {
                case .success(let scene):
                    do {
                        self.sceneState = .ready(scene, try Network3DRenderer(scene: scene))
                        // After the scene: availability reads its site widths
                        // (a one-unit gate's whole-gate pass is its unit).
                        self.quantities = Network3DQuantity.available(in: run, scene: scene)
                        if let first = self.quantities.first, !self.quantities.contains(self.quantity) { self.quantity = first }
                    } catch {
                        self.sceneState = .unavailable(error.localizedDescription)
                    }
                case .failure(let error):
                    self.sceneState = .unavailable(error.localizedDescription)
                }
                self.refresh()
            }
        }
    }

    // MARK: - Values

    /// What one recolouring needs, copied off the browser's models.
    private struct Inputs: Sendable {
        let scene: Network3DSceneModel
        let quantity: Network3DQuantity
        let slice: Network3DSceneModel.Slice
        let colours: Network3DColours
        let method: String
        let passes: [AblationRun.Pass]
        let selectedPass: AblationRun.Pass?
        let filterDeltas: [String: Double]?
        let filterLabel: String?
        /// Why the filter shows no rates (nil when it shows them).
        let filterAbsence: String?
        let propagationRows: [AblationPropagationModel.HeatRow]
        let propagationCaption: String
        let statistics: [String: AblationSiteStatistics]
        /// Why some sites' statistics could not be read.
        let statisticsProblems: [String]
    }

    /// A recolouring's result.
    private struct Output: Sendable {
        let instances: [Network3DInstance]
        let values: Network3DValues
        let caption: String
        let notes: [String]
    }

    private func refresh() {
        guard active else { return }
        buildSceneIfNeeded()
        guard case .ready(let scene, let renderer) = sceneState, let browser, let run = browser.run, let colours else { return }
        // Every refresh supersedes the frame being computed, one waiting for
        // statistics included.
        generation += 1
        let requested = generation
        latestRequest.withLock { $0 = requested }
        computing = true
        if case .statistic = quantity, case .notLoaded = statistics { loadStatistics(run: run, scene: scene) }
        var loadedStatistics: [String: AblationSiteStatistics] = [:]
        var statisticsNotes: [String] = []
        if case .statistic = quantity {
            switch statistics {
            case .notLoaded, .loading:
                caption = "Reading every site's activation statistics…"
                return
            case .loaded(let files, let problems):
                loadedStatistics = files
                statisticsNotes = problems
            }
        }
        let filter = browser.filter
        // The filter's rates only for a filtered frame, read once; while it
        // recomputes, its previous result is not this filter's (a hover's
        // stored preview stays valid).
        var filterDeltas: [String: Double]?
        var filterAbsence: String?
        if case .filteredCost = quantity {
            filterDeltas = filter.computing && filter.preview == nil ? nil : filter.displayedDeltas
            if filterDeltas == nil { filterAbsence = Self.filterAbsence(filter) }
        }
        let inputs = Inputs(scene: scene, quantity: quantity, slice: slice, colours: colours, method: browser.method,
                            passes: run.passes, selectedPass: browser.selectedPass,
                            filterDeltas: filterDeltas, filterLabel: filterDeltas == nil ? nil : filter.displayedLabel,
                            filterAbsence: filterAbsence,
                            propagationRows: browser.propagation.rows, propagationCaption: browser.propagation.caption,
                            statistics: loadedStatistics, statisticsProblems: statisticsNotes)
        let latest = latestRequest
        Self.queue.async { [weak self] in
            guard latest.withLock({ $0 }) == requested else { return }
            let output = Self.compute(inputs)
            Task { @MainActor in
                guard let self, self.generation == requested else { return }
                self.computing = false
                self.caption = output.caption
                var notes = output.notes + scene.undrawnSites.map { "\($0) is not drawn: a whole SE module has no tensor of its own." }
                renderer.background = colours.background
                do {
                    try renderer.setInstances(output.instances)
                    self.published = Published(generation: requested, quantity: inputs.quantity, method: inputs.method,
                                               values: output.values)
                } catch {
                    notes.append(error.localizedDescription)
                }
                self.notes = Self.unique(notes)
            }
        }
    }

    /// `notes` without repeats, in first-seen order (the caption's identity).
    private static func unique(_ notes: [String]) -> [String] {
        var seen = Set<String>()
        return notes.filter { seen.insert($0).inserted }
    }

    /// Why the filter shows no rates on the map: failed, still computing,
    /// too few puzzles (ST4: counts only), or no filter set.
    private static func filterAbsence(_ filter: AblationPuzzleFilterModel) -> String {
        if let failure = filter.failure { return "The filter failed: \(failure)" }
        if case .failed(let reason) = filter.indexState { return "The run's index could not be read: \(reason)" }
        if filter.computing { return "The filter is computing; the view recolours when it is done." }
        if case .loading = filter.indexState { return "Loading the run's index for the filter…" }
        if let result = filter.result, !result.filter.keepsEverything {
            return "The filter keeps \(result.puzzles) puzzles, too few for rates (fewer than "
                + "\(AblationSummary.minimumCellPuzzles)): counts only, nothing coloured."
        }
        return "No filter or theme preview is shown: set one in the filter bar."
    }

    nonisolated private static func compute(_ inputs: Inputs) -> Output {
        let scene = inputs.scene
        var notes: [String] = []
        let values: Network3DValues
        var scaleText: String
        let full: Double?
        let floorWeight: Float
        switch inputs.quantity {
        case .ablationCost(let perSquare), .filteredCost(let perSquare):
            let filtered: Bool
            if case .filteredCost = inputs.quantity { filtered = true } else { filtered = false }
            let deltas = inputs.filterDeltas
            if filtered, let absence = inputs.filterAbsence { notes.append(absence) }
            let costs = Network3DPassLookup.costs(inputs.passes, method: inputs.method, perSquare: perSquare, scene: scene) { pass in
                filtered ? deltas?[pass.id] : pass.deltaSolveRate
            }
            values = perSquare ? .perSquare(costs, scene: scene) : .perUnit(costs, scene: scene)
            // R6's board view scales single squares to the largest change shown.
            full = perSquare ? Network3DColourScale.largest(of: values) : AblationBrowserStyle.fullScale
            floorWeight = 0.12
            scaleText = "Δ solve rate (\(inputs.method)\(filtered ? ", \(inputs.filterLabel ?? "no filtered rates")" : ""))"
        case .statistic(let statistic):
            let perElement = Network3DValues.perElement(inputs.statistics.mapValues { statistic.values(of: $0) }, scene: scene)
            values = perElement.values
            notes += perElement.mismatched.map { "\($0): its statistics' shape is not the site's; not drawn." }
            let chosen = Network3DColourScale.statisticsScale(of: values)
            full = chosen?.scale
            floorWeight = 0.10
            scaleText = "activation \(statistic.rawValue)" + (chosen.map { ", full at \($0.label)" } ?? "")
        case .propagation:
            var magnitudes: [String: [Int: Double]] = [:]
            var constant: [String: Set<Int>] = [:]
            for row in inputs.propagationRows {
                for (unit, magnitude) in row.magnitudes.enumerated() { magnitudes[row.site, default: [:]][unit] = magnitude }
                constant[row.site] = Set(row.constant.indices.filter { row.constant[$0] })
            }
            values = .perUnit(magnitudes, scene: scene, constant: constant)
            full = AblationBrowserStyle.propagationFullScale
            floorWeight = 0.08
            scaleText = "mean |Δ| / σ (grey: constant units, absolute |Δ|). \(inputs.propagationCaption)"
        }
        // With no full scale nothing measured is above 0, so every strength
        // is 0 whatever the scale; 1 only keeps the scale valid.
        let scale = Network3DColourScale(fullScale: full ?? 1, floorWeight: floorWeight)
        let coverage = inputs.selectedPass.map { Network3DPassLookup.instances(of: $0, in: scene) }
        let selected = coverage?.instances ?? []
        if let problem = coverage?.problem { notes.append(problem) }
        let instances = scale.instances(scene: scene, values: values, palette: inputs.colours.palette(for: inputs.quantity),
                                        slice: inputs.slice, selected: selected)
        scaleText += full.map { String(format: "; full colour and size at |value| %.4g", $0) } ?? "; no value above 0"
        let caption = "\(inputs.quantity.granularityText) \(scaleText). "
            + "\(values.measuredCount.formatted()) of \(scene.instanceCount.formatted()) elements have a value; "
            + "small grey cubes have none."
        return Output(instances: instances, values: values, caption: caption, notes: notes + inputs.statisticsProblems)
    }

    /// R7's files of every run site the scene draws: a site without a unit
    /// tensor (a whole SE module, `hasUnitTensor`) has no statistics and is
    /// not counted as missing them.
    private func loadStatistics(run: AblationRun, scene: Network3DSceneModel) {
        statistics = .loading
        let folder = run.folder
        let drawn = Set(scene.slabs.map(\.site.description))
        let sites = run.manifest.sites.map(\.id).filter(drawn.contains)
        Self.queue.async { [weak self] in
            var files: [String: AblationSiteStatistics] = [:]
            var problems: [String] = []
            var missing: [String] = []
            do {
                let stored = try AblationRunFolder.readStoredRun(folder)
                for site in sites {
                    do {
                        if let file = try AblationRunFolder.siteStatistics(runFolder: folder, run: stored, site: site) {
                            files[site] = file
                        } else {
                            missing.append(site)
                        }
                    } catch {
                        problems.append("\(site): \(error.localizedDescription)")
                    }
                }
            } catch {
                problems.append(error.localizedDescription)
            }
            if !missing.isEmpty {
                problems.insert("No statistics for \(missing.count) of \(sites.count) sites (--ablation-analysis … "
                                + "--ablation-product stats): \(missing.joined(separator: ", "))", at: 0)
            }
            let summary = problems
            Task { @MainActor in
                guard let self else { return }
                self.statistics = .loaded(files, problems: summary)
                self.refresh()
            }
        }
    }

    // MARK: - Camera and picking

    /// The renderer once the scene is laid out.
    var renderer: Network3DRenderer? {
        if case .ready(_, let renderer) = sceneState { return renderer }
        return nil
    }

    /// What the tab shows instead of the scene, or nil when it is drawn.
    var status: String? {
        switch sceneState {
        case .waiting(let text): return text
        case .building: return "Laying out the network…"
        case .unavailable(let reason): return "3D view unavailable: \(reason)"
        case .ready: return nil
        }
    }

    func orbit(azimuth: Float, elevation: Float) {
        guard case .ready(_, let renderer) = sceneState else { return }
        renderer.orbit(azimuth: azimuth, elevation: elevation)
    }

    func zoom(by factor: Float) {
        guard case .ready(_, let renderer) = sceneState else { return }
        renderer.zoom(by: factor)
    }

    func resetCamera() {
        guard case .ready(_, let renderer) = sceneState else { return }
        renderer.resetCamera()
    }

    /// A click at drawable pixel (`x`, `y`): read against the frame on
    /// screen, and only while it is the current request's.
    func clicked(x: Int, y: Int) {
        guard case .ready(let scene, let renderer) = sceneState else { return }
        guard frameIsCurrent, let frame = published else {
            pickText = "The view is recolouring; click again when it is done."
            return
        }
        renderer.pick(x: x, y: y) { [weak self] outcome in
            guard let self else { return }
            // The request, not only the drawn frame, must be unchanged: a
            // method or selection change starts a new request first.
            guard self.active, self.generation == frame.generation, self.published?.generation == frame.generation,
                  self.browser?.method == frame.method else {
                self.pickText = "The view recoloured during the click; click again."
                return
            }
            switch outcome {
            case .failure(let error): self.pickText = error.localizedDescription
            case .success(nil): self.pickText = "Nothing there."
            case .success(let instance?): self.picked(instance: instance, scene: scene, frame: frame)
            }
        }
    }

    private func picked(instance: Int, scene: Network3DSceneModel, frame: Published) {
        let quantity = frame.quantity
        guard let element = scene.element(atInstance: instance), let browser, let run = browser.run else { return }
        let slab = scene.slabs[element.slab]
        let square = element.square.map { encoder in
            Network3DPassLookup.squareNames[encoder].map { " · square \($0) (mover's frame)" }
                ?? " · encoder square \(encoder), which R6's mapping does not name (an invalid square)"
        } ?? ""
        let value: String
        let values = frame.values
        if values.kinds.indices.contains(instance), values.kinds[instance] != .unmeasured {
            value = String(format: " · value %+.4g", values.values[instance])
        } else {
            value = " · no value"
        }
        let element3D = "\(slab.site.unitName(element.unit, unitCount: slab.units))\(square)\(value)"
        guard let pick = scene.pick(instance: instance, granularity: quantity.granularity) else {
            pickText = element.square == nil ? "\(element3D). \(slab.site) has no squares, so it has no square unit."
                : "\(element3D). A square cut leaves this plane whole (one value for the whole board), so no square unit removes it."
            return
        }
        if quantity == .propagation, case .unit(let site, let index) = pick {
            browser.propagation.selectTarget(site: site.description, unit: index)
            pickText = "\(element3D). Its feeders are listed under Propagation."
            return
        }
        guard let passID = Network3DPassLookup.passID(for: pick, in: run.passes, method: frame.method, scene: scene) else {
            pickText = "\(element3D). The run has no \(frame.method) pass of this unit."
            return
        }
        browser.selectedPassID = passID
        pickText = "\(element3D). Selected \(passID)."
    }

    /// The frame on screen drawn offscreen as PNG data (S2's export of every
    /// map), at the display's aspect with its longer side `longSide` pixels,
    /// and the quantity it shows (the file name's). Refused unless the frame
    /// on screen is the current request's, before and after drawing, so the
    /// name and the pixels describe one frame.
    func renderPNG(longSide: Int) async throws -> (data: Data, quantity: Network3DQuantity) {
        guard case .ready(_, let renderer) = sceneState, frameIsCurrent, let frame = published else {
            throw Network3DRenderer.RendererError.gpu("the view is not drawn yet or is recolouring; export again when it is done")
        }
        // The frame on screen as drawn (its camera and size), only when its
        // draw of the current scene succeeded.
        guard let shown = renderer.drawnFrame else {
            throw Network3DRenderer.RendererError.gpu("the view on screen is still drawing (or its draw failed); export again")
        }
        let scale = Double(longSide) / Double(max(shown.width, shown.height))
        let image = try await renderer.renderFrame(width: max(1, Int((Double(shown.width) * scale).rounded())),
                                                   height: max(1, Int((Double(shown.height) * scale).rounded())),
                                                   camera: shown.camera).image()
        guard published?.generation == frame.generation, generation == frame.generation else {
            throw Network3DRenderer.RendererError.gpu("the view recoloured while exporting; export again")
        }
        guard let data = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]) else {
            throw AblationExport.ExportError.render
        }
        return (data, frame.quantity)
    }
}

/// Every colour the 3D view draws in, resolved to opaque sRGB under one
/// appearance (`AblationBrowserStyle`'s colours composited over the
/// background), so the GPU never sees a dynamic system colour.
struct Network3DColours: Sendable, Equatable {
    let background: SIMD4<Float>
    let neutral: SIMD4<Float>
    let selection: SIMD4<Float>
    let cost: SIMD4<Float>
    let gain: SIMD4<Float>
    let propagation: SIMD4<Float>
    let propagationConstant: SIMD4<Float>
    let activationPositive: SIMD4<Float>
    let activationNegative: SIMD4<Float>

    /// The colours under `appearance`.
    @MainActor
    static func resolve(in appearance: NSAppearance) throws -> Network3DColours {
        var resolved: Network3DColours?
        var failure: Error?
        appearance.performAsCurrentDrawingAppearance {
            do {
                let background = try rgba(AblationBrowserStyle.sceneBackgroundNS, over: nil)
                func colour(_ colour: NSColor) throws -> SIMD4<Float> { try rgba(colour, over: background) }
                resolved = Network3DColours(
                    background: background, neutral: try colour(AblationBrowserStyle.neutralNS),
                    selection: try colour(AblationBrowserStyle.selectionNS), cost: try colour(AblationBrowserStyle.costNS),
                    gain: try colour(AblationBrowserStyle.gainNS), propagation: try colour(AblationBrowserStyle.propagationNS),
                    propagationConstant: try colour(AblationBrowserStyle.propagationConstantNS),
                    activationPositive: try colour(AblationBrowserStyle.activationPositiveNS),
                    activationNegative: try colour(AblationBrowserStyle.activationNegativeNS))
            } catch {
                failure = error
            }
        }
        if let failure { throw failure }
        guard let resolved else { throw Network3DRenderer.RendererError.setup("the appearance's colours were not resolved") }
        return resolved
    }

    /// `colour` in sRGB, composited over `background` (opaque when nil).
    private static func rgba(_ colour: NSColor, over background: SIMD4<Float>?) throws -> SIMD4<Float> {
        guard let srgb = colour.usingColorSpace(.sRGB) else {
            throw Network3DRenderer.RendererError.setup("\(colour) has no sRGB form")
        }
        let rgb = SIMD3(Float(srgb.redComponent), Float(srgb.greenComponent), Float(srgb.blueComponent))
        let alpha = Float(srgb.alphaComponent)
        let under = background.map { SIMD3($0.x, $0.y, $0.z) } ?? rgb
        let mixed = under + (rgb - under) * alpha
        return SIMD4(mixed, 1)
    }

    /// The palette `quantity` is drawn in: cost / gain for solve-rate
    /// changes, the activation pair for statistics, the propagation hues.
    func palette(for quantity: Network3DQuantity) -> Network3DPalette {
        switch quantity {
        case .ablationCost, .filteredCost:
            return Network3DPalette(background: background, neutral: neutral, selection: selection, positive: gain,
                                    negative: cost, constant: neutral)
        case .statistic:
            return Network3DPalette(background: background, neutral: neutral, selection: selection,
                                    positive: activationPositive, negative: activationNegative, constant: neutral)
        case .propagation:
            return Network3DPalette(background: background, neutral: neutral, selection: selection,
                                    positive: propagation, negative: propagation, constant: propagationConstant)
        }
    }
}
