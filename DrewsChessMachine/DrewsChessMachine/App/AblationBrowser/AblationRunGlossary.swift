import Foundation

/// The glossary of one run's sites for the Ablation Browser
/// (`AblationSiteGlossary`), with the run's input planes, read from the
/// model file the run mapped (the run folder holds no architecture: the
/// model file's hash names it). The file must still be the run's
/// (`StoredRun.requireSameModel`); otherwise the glossary says why it is
/// missing instead of describing another model.
struct AblationRunGlossary: Sendable {
    /// The run's sites, in run order.
    let entries: [AblationSiteGlossaryEntry]
    /// Every site of the model, mapped by the run or not, in build order:
    /// the whole network the 3D view draws (R9). Empty when there is no
    /// glossary.
    let networkEntries: [AblationSiteGlossaryEntry]
    /// The model's input planes (the input site's units).
    let inputPlanes: [InputPlane]
    /// Why there is no glossary, or nil when there is one.
    let unavailableReason: String?
    /// What the run's index and analysis products record about provenance:
    /// a schema-1 run's tags read from the set as it is now, means whose
    /// recipe did not reproduce the legacy arrays.
    let runNotes: [String]

    /// Reads the run's manifest and model file. Synchronous file work (the
    /// whole model file is hashed): call off the main actor.
    static func load(folder: URL) -> AblationRunGlossary {
        do {
            let manifestURL = folder.appendingPathComponent("manifest.json")
            guard let object = try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any] else {
                throw AblationRunFolder.FolderError.manifest("\(manifestURL.path) is not an object")
            }
            let run = try AblationRunFolder.StoredRun(manifest: object)
            guard let path = object["model_path"] as? String else {
                throw AblationRunFolder.FolderError.manifest("no model_path")
            }
            let url = URL(fileURLWithPath: path)
            let (file, identity) = try AblationRunFolder.loadModel(at: url)
            try run.requireSameModel(identity)
            let runSites = Set(run.siteNames)
            let network = try AblationSiteGlossary.entries(for: AblationSiteGlossary.sites(of: file.architecture),
                                                           architecture: file.architecture)
            let missing = runSites.subtracting(network.map(\.site.description))
            guard missing.isEmpty else {
                throw AblationRunFolder.FolderError.mismatch("the model has no site \(missing.sorted().joined(separator: ", "))")
            }
            return AblationRunGlossary(
                entries: network.filter { runSites.contains($0.site.description) }, networkEntries: network,
                inputPlanes: file.architecture.inputEncoding.planes, unavailableReason: nil,
                runNotes: runNotes(folder: folder, run: run))
        } catch {
            return AblationRunGlossary(entries: [], networkEntries: [], inputPlanes: [],
                                       unavailableReason: "Glossary unavailable: \(error.localizedDescription)", runNotes: [])
        }
    }

    /// The index's notes and the means product's failed reproductions,
    /// each read by its one reader; a reader's error is itself a note.
    private static func runNotes(folder: URL, run: AblationRunFolder.StoredRun) -> [String] {
        var notes: [String] = []
        do {
            if let index = try AblationRunIndex.read(runFolder: folder) {
                notes += index.header.notes
            } else {
                notes.append("The run has no index (run --ablation-index).")
            }
        } catch {
            notes.append("The run's index is unreadable: \(error.localizedDescription)")
        }
        do {
            let means = try AblationRunFolder.analysisProduct(
                named: .means, schema: AblationRunFolder.MeansPayload.schema, payload: AblationRunFolder.MeansPayload.self,
                runFolder: folder, run: run)
            for site in means?.payload.sites ?? [] where site.legacy?.reproduced == false {
                notes.append("\(site.site): regenerated means differ from the legacy array (the recipe did not reproduce it)")
            }
        } catch {
            notes.append("The run's means product is unreadable: \(error.localizedDescription)")
        }
        return notes
    }

    func entry(forSite site: String) -> AblationSiteGlossaryEntry? {
        entries.first { $0.site.description == site }
    }

    /// A site's tooltip: what it is and where.
    func help(forSite site: String) -> String {
        guard let entry = entry(forSite: site) else { return unavailableReason ?? site }
        return "\(entry.title): \(entry.tensor)\n\(entry.placement)"
    }

    /// A unit's tooltip: the input plane it is, an R6 cut's squares (`spatial`),
    /// or its site's unit and tensor.
    func help(forUnit unit: String, site: String, index: Int?, spatial: AblationSpatialCut?) -> String {
        guard let entry = entry(forSite: site) else { return unavailableReason ?? unit }
        if let spatial {
            let squares: String
            switch spatial.squares {
            case .rank(let rank): squares = "mover-relative rank \(rank) (1 = the side to move's back rank)"
            case .file: squares = "file \(spatial.squaresName.dropFirst(4))"
            case .square: squares = "square \(spatial.squaresName.dropFirst(2)) of the mover's board, named as White sees it"
            }
            return "\(unit): \(squares), " + (spatial.channel.map { "channel \($0)" } ?? "every channel")
                + "\nSpatial: \(entry.spatial)\n\(entry.title): \(entry.tensor)"
        }
        if entry.site == .inputPlanes, let index, inputPlanes.indices.contains(index) {
            let plane = inputPlanes[index]
            return "\(unit): \(plane.name) — \(plane.meaning) (\(plane.fill.rawValue))"
        }
        return "\(unit): \(index == nil ? "the whole site or a group of its units" : entry.unit)\n"
            + "\(entry.title): \(entry.tensor)"
    }
}
