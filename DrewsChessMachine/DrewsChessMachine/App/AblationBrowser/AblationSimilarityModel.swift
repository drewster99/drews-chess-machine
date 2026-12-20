import AppKit
import Foundation
import Observation

/// The browser's view of a run's R2 similarity (`similarity/<method>.bin`,
/// `AblationSimilarity`): the selected unit's nearest neighbours with their
/// percentile in the random-pair baseline and the cheap theme-profile
/// correlation beside them, the same channel across a residual-coordinate
/// group, and a site's clustered heat map in the order the file stores (so
/// browser and report share it). Every number comes from the file or
/// `AblationSimilarity`'s functions; nothing is recomputed here. Reads run
/// off the main actor and publish only for the request still current.
@MainActor
@Observable
final class AblationSimilarityModel {
    enum State {
        case empty
        case loading
        case loaded(AblationSimilarity.File)
        case failed(String)
    }

    /// One listed unit beside the selected one.
    struct Row: Identifiable, Equatable, Sendable {
        var id: String { unit }
        let unit: String
        let r: Float
        /// Mid-rank percentile in the space's random-pair baseline.
        let percentile: Double
        /// Pearson correlation of the two units' tag profiles (Δ solve rate
        /// per tag, stored breakdown cells); nil without enough shared tags.
        let profileR: Double?
    }

    /// Neighbours listed.
    nonisolated static let neighbourCount = 20

    private(set) var state: State = .empty
    /// The method the loaded (or loading) file is for.
    private(set) var method: String?
    /// Rank neighbours by residualized r (the default: raw r mostly ranks
    /// effect size) or raw r.
    var residualized = true
    private(set) var neighbours: [Row] = []
    private(set) var sameChannel: [Row] = []
    /// Why the selected unit has no neighbours in the chosen mode (its effect
    /// is constant, or it lies on the first component), or nil.
    private(set) var selectionNote: String?
    /// The clustered heat map of `clusterSite`'s channels, residualized r.
    private(set) var clusterImage: CGImage?
    private(set) var clusterOrder: [String] = []
    private(set) var clusterSite: String?
    /// How the loaded file's records were checked when that was weaker than
    /// the writer's own record list (`AblationSimilarity.RecordCheckBasis.note`),
    /// shown beside it; nil otherwise.
    private(set) var recordCheckNote: String?
    private var generation = 0
    let runFolder: URL

    init(runFolder: URL) {
        self.runFolder = runFolder
    }

    var file: AblationSimilarity.File? {
        if case .loaded(let file) = state { return file }
        return nil
    }

    /// Reads the method's similarity file (once per method).
    func load(method: String) {
        guard method != self.method else { return }
        self.method = method
        generation += 1
        let requested = generation
        state = .loading
        neighbours = []
        sameChannel = []
        clusterImage = nil
        clusterOrder = []
        clusterSite = nil
        recordCheckNote = nil
        guard let parsed = AblationMapCLI.Method(rawValue: method) else {
            state = .failed("unknown method \(method)")
            return
        }
        let folder = runFolder
        // A GCD queue, never the cooperative pool: the read hashes and
        // expands the whole file (hundreds of MB on map 4).
        Self.queue.async { [weak self] in
            let result = Result { try Self.readChecked(runFolder: folder, method: parsed) }
            Task { @MainActor in
                guard let self, self.generation == requested else { return }
                switch result {
                case .success(let checked):
                    self.recordCheckNote = checked.basis.note
                    self.state = .loaded(checked.file)
                case .failure(let error): self.state = .failed(error.localizedDescription)
                }
            }
        }
    }

    private static let queue = DispatchQueue(label: "AblationSimilarityModel.load", qos: .userInitiated)

    /// The run's `similarity/<method>.bin` (`readChecked`, without how its
    /// records were checked). Synchronous file work.
    nonisolated static func read(runFolder: URL, method: AblationMapCLI.Method) throws -> AblationSimilarity.File {
        try readChecked(runFolder: runFolder, method: method).file
    }

    /// The run's `similarity/<method>.bin`, refused unless it is this run's:
    /// that method on every puzzle of the run's set and model
    /// (`AblationSimilarity.mismatch`), listing the records the writer would
    /// read now (`AblationSimilarity.staleRecords` against
    /// `recordReference`). A file of another method, subset or run restored
    /// under the name is never shown beside this run's profiles. Returns how
    /// the records were checked, so a file accepted without the model is
    /// labeled. Synchronous file work.
    nonisolated static func readChecked(runFolder: URL, method: AblationMapCLI.Method) throws
        -> (file: AblationSimilarity.File, basis: AblationSimilarity.RecordCheckBasis) {
        let url = AblationSimilarity.fileURL(runFolder: runFolder, method: method, subset: .all)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw AblationSimilarity.SimilarityError.invalid("no \(url.lastPathComponent) in this run (run --ablation-similarity on it)")
        }
        let file = try AblationSimilarity.read(at: url)
        let stored = try AblationRunFolder.readStoredRun(runFolder)
        guard let set = stored.manifest["set"] as? [String: Any], let fingerprint = set["fingerprint_sha256"] as? String,
              let puzzles = set["puzzles"] as? Int, puzzles > 0 else {
            throw AblationRunFolder.FolderError.manifest("the run's manifest names no set fingerprint and positive puzzle count")
        }
        // The rows are built only for a file of the run's size (a manifest's
        // count is never trusted to size an array on its own).
        guard file.header.puzzles == puzzles else {
            throw AblationSimilarity.SimilarityError.invalid("\(url.lastPathComponent) covers \(file.header.puzzles) puzzles; "
                + "the run's set has \(puzzles)")
        }
        // A schema-2 map records its model file's SHA-256; a schema-1 map's
        // model is identified from the file itself (still the run's).
        let modelFileSHA256 = try (stored.manifest["model_file_sha256"] as? String)
            ?? AblationRunModel.read(runFolder: runFolder).fileSHA256
        let expected = AblationSimilarity.Expectation(method: method.rawValue, subset: .all, setFingerprintSHA256: fingerprint,
                                                      puzzleRows: Array(0..<puzzles), modelFileSHA256: modelFileSHA256)
        if let mismatch = AblationSimilarity.mismatch(of: file.header, expected: expected) {
            throw AblationSimilarity.SimilarityError.invalid("\(url.lastPathComponent) is not this run's \(method.rawValue) "
                + "similarity on its whole set: \(mismatch)")
        }
        let reference = try recordReference(runFolder: runFolder, stored: stored, method: method)
        let stale = try AblationSimilarity.staleRecords(
            of: file.header, method: method, passesFolder: runFolder.appendingPathComponent("passes"), against: reference)
        guard stale.isEmpty else {
            throw AblationSimilarity.SimilarityError.invalid("\(url.lastPathComponent) was computed from records that changed since "
                + "(\(stale.count): \(stale.prefix(3).joined(separator: ", "))\(stale.count > 3 ? ", …" : "")); "
                + "run --ablation-similarity again")
        }
        return (file, reference.basis)
    }

    /// What the browser checks a similarity file's records against: the
    /// writer's own record list when the run's model file is on this Mac (the
    /// exact rule the pair chooser applies), else the check without the model
    /// (`AblationSimilarity.RecordReference.withoutModel`, labeled on screen).
    /// Only a model file that is absent selects the weaker check; one that is
    /// present but unreadable, or not the run's model, is an error.
    nonisolated static func recordReference(runFolder: URL, stored: AblationRunFolder.StoredRun,
                                            method: AblationMapCLI.Method) throws -> AblationSimilarity.RecordReference {
        guard let modelPath = stored.manifest["model_path"] as? String else {
            throw AblationRunFolder.FolderError.manifest("the run's manifest names no model_path")
        }
        guard try FileSafety.existingItem(at: URL(fileURLWithPath: modelPath)) != nil else {
            return .withoutModel(modelPath: modelPath)
        }
        let opened = try OpenedMap.open(runFolder)
        return .writerRecordFiles(try opened.writerRecordFiles(model: try opened.loadModel(), method: method))
    }

    /// The selected unit's neighbours and same-channel rows; profiles from
    /// `run`'s stored breakdowns of the loaded method.
    func select(unit: String?, run: AblationRun) {
        guard let file, let unit, let method else {
            neighbours = []
            sameChannel = []
            selectionNote = nil
            return
        }
        let selection = Self.selection(unit: unit, in: file, method: method, run: run, residualized: residualized,
                                       limit: Self.neighbourCount)
        neighbours = selection.neighbours
        sameChannel = selection.sameChannel
        selectionNote = selection.note
    }

    /// What the browser lists for `unit`: its nearest neighbours (at most
    /// `limit`), the same channel across its residual-coordinate group, and a
    /// note when the unit is missing or undefined in the chosen mode. The one
    /// computation the detail view and the unit card (A11) both show.
    nonisolated static func selection(unit: String, in file: AblationSimilarity.File, method: String, run: AblationRun,
                                      residualized: Bool, limit: Int) -> (neighbours: [Row], sameChannel: [Row], note: String?) {
        guard let index = file.header.units.firstIndex(where: { $0.name == unit }) else {
            return ([], [], "\(unit) is not in this similarity file")
        }
        let entry = file.header.units[index]
        var note: String?
        if !entry.defined {
            note = "\(unit): undefined (its effect is the same on every puzzle)"
        } else if residualized && !entry.residualDefined {
            note = "\(unit): undefined after residualizing (its effect lies on the first component); see raw r"
        }
        let baseline = file.baseline(entry.space, residualized: residualized)
        let profile = Self.profile(run.breakdowns["\(unit).\(method)"]?.cells)
        func row(_ other: Int, r: Float, percentile: Double) -> Row {
            let name = file.header.units[other].name
            return Row(unit: name, r: r, percentile: percentile,
                       profileR: AblationSimilarity.profileCorrelation(
                           profile, Self.profile(run.breakdowns["\(name).\(method)"]?.cells)))
        }
        // A neighbour's percentile is the one `neighbours` computed.
        let neighbours = AblationSimilarity.neighbours(of: index, in: file, residualized: residualized, limit: limit)
            .map { row($0.unit, r: $0.r, percentile: $0.percentile) }
        let sameChannel = AblationSimilarity.sameChannelAcrossBlocks(index, in: file).compactMap { other -> Row? in
            let r = residualized ? file.residual(index, other) : file.raw(index, other)
            return r.isFinite ? row(other, r: r, percentile: AblationSimilarity.percentile(r, in: baseline)) : nil
        }
        return (neighbours, sameChannel, note)
    }

    /// A unit's tag profile: Δ solve rate per tag with enough puzzles.
    nonisolated static func profile(_ cells: [AblationSummary.Cell]?) -> [String: Double] {
        var out: [String: Double] = [:]
        for cell in cells ?? [] where cell.kind == "tag" && !cell.small { out[cell.key] = cell.deltaSolveRate }
        return out
    }

    /// Draws `site`'s clustered heat map (residualized r, one pixel per
    /// pair, in the file's stored cluster order).
    func showCluster(site: String?) {
        guard let file, let site, let cluster = file.header.clusters.first(where: { $0.site == site }) else {
            clusterImage = nil
            clusterOrder = []
            clusterSite = nil
            return
        }
        clusterSite = site
        clusterOrder = cluster.order
        let positions = Dictionary(uniqueKeysWithValues: file.header.units.enumerated().map { ($1.name, $0) })
        let indices = cluster.order.compactMap { positions[$0] }
        let count = indices.count
        var pixels = [UInt8](repeating: 0, count: count * count * 4)
        let similar = Self.rgb(AblationBrowserStyle.similarNS), dissimilar = Self.rgb(AblationBrowserStyle.dissimilarNS)
        for (y, a) in indices.enumerated() {
            for (x, b) in indices.enumerated() {
                let r = file.residual(a, b)
                let offset = (y * count + x) * 4
                guard r.isFinite else { continue }
                let strength = Double(min(1, abs(r))).squareRoot()
                let color = r >= 0 ? similar : dissimilar
                // Premultiplied RGBA: the color at `strength` opacity.
                pixels[offset] = UInt8((color.0 * strength * 255).rounded())
                pixels[offset + 1] = UInt8((color.1 * strength * 255).rounded())
                pixels[offset + 2] = UInt8((color.2 * strength * 255).rounded())
                pixels[offset + 3] = UInt8((strength * 255).rounded())
            }
        }
        clusterImage = pixels.withUnsafeMutableBytes { buffer in
            CGContext(data: buffer.baseAddress, width: count, height: count, bitsPerComponent: 8, bytesPerRow: count * 4,
                      space: Self.sRGB,
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)?.makeImage()
        }
    }

    /// The unit pair under a point of the cluster image, for the caption.
    func clusterCaption(at point: CGPoint?) -> String? {
        guard let point, let file, clusterOrder.count > 0 else { return nil }
        let x = Int(point.x), y = Int(point.y)
        guard (0..<clusterOrder.count).contains(x), (0..<clusterOrder.count).contains(y),
              let a = file.header.units.firstIndex(where: { $0.name == clusterOrder[y] }),
              let b = file.header.units.firstIndex(where: { $0.name == clusterOrder[x] }) else { return nil }
        let r = file.residual(a, b)
        return "\(clusterOrder[y]) × \(clusterOrder[x]): residualized r " + (r.isFinite ? String(format: "%.3f", r) : "undefined")
    }

    private static func rgb(_ color: NSColor) -> (Double, Double, Double) {
        guard let srgb = color.usingColorSpace(.sRGB) else {
            preconditionFailure("a system color always converts to sRGB")
        }
        return (Double(srgb.redComponent), Double(srgb.greenComponent), Double(srgb.blueComponent))
    }

    private static let sRGB: CGColorSpace = {
        guard let space = CGColorSpace(name: CGColorSpace.sRGB) else { preconditionFailure("sRGB is always available") }
        return space
    }()
}
