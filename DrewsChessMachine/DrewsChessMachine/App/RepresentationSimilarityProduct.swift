import Foundation

/// One `--representation-similarity` report (A8, `RepresentationSimilarityCLI`;
/// `documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, "A3 / A4 / A8"),
/// read for the A11 unit card as the command wrote it.
///
/// The report is one JSON file (the path `--similarity-out` named): its
/// provenance (`schema`, `kind`, `build`, the statistics folder and the
/// model files it was computed from, by SHA-256), the debiased CKA of every
/// site pair it compared and, for a paired pass, each shared site's channel
/// matching. The numbers are shown, never recomputed; the reader checks that
/// they are the shape and the internal agreement the writer gives them (every
/// match inside the site's channels and used once, each `accepted` flag the
/// report's own threshold applied to its own test r, the unmatched lists and
/// the summaries equal to what the matches say), so an edited or truncated
/// report is refused by name instead of being shown partly right.
///
/// The matching structures are the command's own `Codable` types
/// (`RepresentationSimilarity.Matching`, `CKAEntry`): one decoder of the
/// keys the writer encodes.
struct RepresentationSimilarityProduct: Sendable {
    /// The statistics kind the report was computed from: one model's sites
    /// against each other, or two models' sites against each other.
    enum Kind: String, Decodable, Sendable {
        case single
        case pair
    }

    /// A model's role in the statistics (`ActivationStatsCLI` writes
    /// `model` for a single pass, `A` and `B` for a paired one).
    enum Role: String, Decodable, Sendable {
        case model
        case a = "A"
        case b = "B"
    }

    struct Model: Decodable, Sendable, Equatable {
        let role: Role
        let modelID: String
        let fileSHA256: String
        /// The path the statistics recorded; a label only (the file is
        /// identified by `fileSHA256`).
        let path: String

        enum CodingKeys: String, CodingKey {
            case role, path
            case modelID = "model_id"
            case fileSHA256 = "file_sha256"
        }

        /// The model file's name, for labels.
        var fileName: String { URL(fileURLWithPath: path).lastPathComponent }
    }

    struct Statistics: Decodable, Sendable, Equatable {
        let path: String
        let dataSHA256: String
        let build: Int

        enum CodingKeys: String, CodingKey {
            case path, build
            case dataSHA256 = "data_sha256"
        }
    }

    struct Sample: Decodable, Sendable, Equatable {
        let sha256: String
        let corpusID: String
        let positions: Int

        enum CodingKeys: String, CodingKey {
            case sha256, positions
            case corpusID = "corpus_id"
        }
    }

    struct Rows: Decodable, Sendable, Equatable {
        let positionSquare: Int
        let position: Int

        enum CodingKeys: String, CodingKey {
            case position
            case positionSquare = "position_square"
        }
    }

    /// The thresholds the report applied (`RepresentationSimilarity`'s
    /// constants of the writing build): the card shows the report's own.
    struct Acceptance: Decodable, Sendable, Equatable {
        let testCorrelation: Double
        let lowVarianceRelativeFloor: Double

        enum CodingKeys: String, CodingKey {
            case testCorrelation = "test_r"
            case lowVarianceRelativeFloor = "low_variance_relative_floor"
        }
    }

    /// A site's matching as written: the command's `Matching` plus the two
    /// summaries the writer adds beside it.
    struct SiteMatching: Decodable, Sendable, Equatable {
        let matching: RepresentationSimilarity.Matching
        let acceptedMatches: Int
        /// Nil when no diagonal r is defined (JSON null).
        let medianDiagonalTestCorrelation: Double?

        private enum SummaryKeys: String, CodingKey {
            case acceptedMatches = "accepted_matches"
            case medianDiagonalTestCorrelation = "median_diagonal_test_r"
        }

        init(from decoder: Decoder) throws {
            matching = try RepresentationSimilarity.Matching(from: decoder)
            let container = try decoder.container(keyedBy: SummaryKeys.self)
            acceptedMatches = try container.decode(Int.self, forKey: .acceptedMatches)
            // Required key, null allowed: the writer always writes it.
            medianDiagonalTestCorrelation = try container.decode(Double?.self, forKey: .medianDiagonalTestCorrelation)
        }
    }

    struct Report: Decodable, Sendable {
        let schema: Int
        let kind: Kind
        let build: Int
        let git: String
        let statistics: Statistics
        let models: [Model]
        let sample: Sample
        /// Sites whose F3 readback network differed from production and were
        /// allowed by name: their values are the site's, the network's
        /// outputs are what moved (the card says so for such a site).
        let readbackDifferenceAllowed: [String]
        let rows: Rows
        let acceptance: Acceptance
        let cka: [RepresentationSimilarity.CKAEntry]
        /// Present exactly for a paired report.
        let matching: [SiteMatching]?

        enum CodingKeys: String, CodingKey {
            case schema, kind, build, git, statistics, models, sample, rows, acceptance, cka, matching
            case readbackDifferenceAllowed = "readback_difference_allowed"
        }
    }

    let report: Report

    /// The name a site carries in the report's CKA entries: a paired
    /// report's names carry the model's role (`A:block2.state`, as
    /// `ActivationStatsCLI` names a paired pass's sites), a single one's
    /// are the site itself.
    static func layoutName(site: String, role: Role, kind: Kind) -> String {
        kind == .pair ? "\(role.rawValue):\(site)" : site
    }

    /// The roles a report of `kind` lists, in the writer's order.
    static func roles(of kind: Kind) -> [Role] {
        kind == .pair ? [.a, .b] : [.model]
    }

    /// The model whose file is `fileSHA256`, the first in role order (a model
    /// paired with itself is read as A).
    func model(fileSHA256: String) -> Model? { report.models.first { $0.fileSHA256 == fileSHA256 } }

    /// The other model of a paired report.
    func otherModel(than role: Role) -> Model? { report.models.first { $0.role != role } }

    /// The CKA entry between `a` and `b` (layout names), in either order.
    func cka(_ a: String, _ b: String) -> RepresentationSimilarity.CKAEntry? {
        report.cka.first { ($0.a == a && $0.b == b) || ($0.a == b && $0.b == a) }
    }

    /// The matching of `site` (paired reports only).
    func matching(site: String) -> SiteMatching? { report.matching?.first { $0.matching.site == site } }

    /// The sites the report's matching covers, in the report's order.
    var matchedSites: [String] { report.matching?.map(\.matching.site) ?? [] }

    // MARK: Reading

    /// What identifies a report before choosing: its build, kind and models
    /// (the rest is read only for the chosen report).
    struct Identity: Decodable {
        let build: Int
        let kind: Kind
        let models: [Model]
    }

    /// Whether `object` is shaped as an A8 report (an F3 manifest also
    /// carries `kind` `single` / `pair`, but no `cka` or `acceptance`).
    static func isReport(_ object: [String: Any]) -> Bool {
        guard let kind = object["kind"] as? String, Kind(rawValue: kind) != nil else { return false }
        return object["cka"] != nil && object["acceptance"] != nil
    }

    /// The candidate for `file` (`AblationInsightProducts.choose`'s
    /// identify), or nil when the file is no A8 report.
    static func identify(file: URL, subject: AblationInsightProducts.Subject) throws -> AblationInsightProducts.Candidate? {
        let object = try AblationInsightProducts.jsonObject(at: file)
        guard isReport(object) else { return nil }
        let identity = try JSONDecoder().decode(Identity.self, from: Data(contentsOf: file))
        return AblationInsightProducts.Candidate(
            build: identity.build, describesSubject: identity.models.contains { $0.fileSHA256 == subject.modelFileSHA256 },
            refusal: AblationInsightProducts.schemaRefusal(object, current: RepresentationSimilarityCLI.schema)) {
            try read(file: file)
        }
    }

    /// The report at `file`, refused unless `validate` accepts it.
    static func read(file: URL) throws -> RepresentationSimilarityProduct {
        let report = try JSONDecoder().decode(Report.self, from: Data(contentsOf: file))
        try validate(report)
        return RepresentationSimilarityProduct(report: report)
    }

    private static func refuse(_ detail: String) -> AblationInsightProducts.ProductError {
        .unreadable("similarity report: \(detail)")
    }

    /// Checks the report's provenance and the agreement between its own
    /// numbers (see the type doc); throws naming the first disagreement.
    static func validate(_ report: Report) throws {
        guard report.models.map(\.role) == roles(of: report.kind) else {
            throw refuse("a \(report.kind.rawValue) report lists roles \(report.models.map(\.role.rawValue)), not "
                + "\(roles(of: report.kind).map(\.rawValue))")
        }
        // F3's row builder writes one row per position and one per (position,
        // square): 64 square rows per position, never fewer or more.
        let squaresPerPosition = ChessNetwork.boardSize * ChessNetwork.boardSize
        guard report.sample.positions > 0, report.rows.position == report.sample.positions,
              report.rows.positionSquare == report.sample.positions * squaresPerPosition else {
            throw refuse("\(report.rows.position) position rows and \(report.rows.positionSquare) (position, square) rows for a "
                + "sample of \(report.sample.positions) positions (one row per position, \(squaresPerPosition) per position "
                + "and square)")
        }
        guard report.acceptance.testCorrelation.isFinite, report.acceptance.lowVarianceRelativeFloor.isFinite else {
            throw refuse("a non-finite acceptance threshold")
        }
        try validateCKA(report)
        switch (report.kind, report.matching) {
        case (.single, nil): return
        case (.single, .some): throw refuse("a single-model report carries a channel matching")
        case (.pair, nil): throw refuse("a paired report carries no channel matching")
        case (.pair, .some(let matchings)):
            var sites = Set<String>()
            for siteMatching in matchings {
                guard sites.insert(siteMatching.matching.site).inserted else {
                    throw refuse("site \(siteMatching.matching.site) is matched twice")
                }
                try validate(siteMatching, acceptance: report.acceptance)
                let a = layoutName(site: siteMatching.matching.site, role: .a, kind: .pair)
                let b = layoutName(site: siteMatching.matching.site, role: .b, kind: .pair)
                guard report.cka.contains(where: { $0.a == a && $0.b == b }) else {
                    throw refuse("site \(siteMatching.matching.site) is matched but has no CKA entry \(a) / \(b)")
                }
            }
        }
    }

    /// Each CKA entry names sites of the report's kind (role-prefixed A then
    /// B in a paired report), once per pair.
    private static func validateCKA(_ report: Report) throws {
        var pairs = Set<String>()
        for entry in report.cka {
            switch report.kind {
            case .pair:
                guard entry.a.hasPrefix("\(Role.a.rawValue):"), entry.b.hasPrefix("\(Role.b.rawValue):") else {
                    throw refuse("CKA entry \(entry.a) / \(entry.b) is not an A site against a B site")
                }
            case .single:
                guard !entry.a.contains(":"), !entry.b.contains(":") else {
                    throw refuse("CKA entry \(entry.a) / \(entry.b) carries a role in a single-model report")
                }
            }
            if let cka = entry.cka, !cka.isFinite { throw refuse("CKA \(entry.a) / \(entry.b) is not finite") }
            guard pairs.insert("\(entry.a)\u{0}\(entry.b)").inserted else {
                throw refuse("CKA entry \(entry.a) / \(entry.b) appears twice")
            }
        }
    }

    /// One site's matching agrees with itself and with the report's
    /// threshold (see the type doc).
    private static func validate(_ siteMatching: SiteMatching, acceptance: Acceptance) throws {
        let m = siteMatching.matching
        let site = m.site
        guard m.channelsA > 0, m.channelsB > 0 else { throw refuse("\(site) has \(m.channelsA) / \(m.channelsB) channels") }
        let lowA = Set(m.lowVarianceA), lowB = Set(m.lowVarianceB)
        guard lowA.allSatisfy({ (0..<m.channelsA).contains($0) }), lowB.allSatisfy({ (0..<m.channelsB).contains($0) }) else {
            throw refuse("\(site) lists a low-variance channel outside its channels")
        }
        var usedA = Set<Int>(), usedB = Set<Int>()
        for match in m.matches {
            guard (0..<m.channelsA).contains(match.a), (0..<m.channelsB).contains(match.b),
                  !lowA.contains(match.a), !lowB.contains(match.b),
                  usedA.insert(match.a).inserted, usedB.insert(match.b).inserted else {
                throw refuse("\(site)'s match \(match.a) → \(match.b) is outside the kept channels or reuses a channel")
            }
            guard match.trainCorrelation.isFinite, match.margin.map(\.isFinite) ?? true,
                  match.testCorrelation.map(\.isFinite) ?? true else {
                throw refuse("\(site)'s match \(match.a) → \(match.b) has a non-finite correlation")
            }
            let shouldAccept = match.testCorrelation.map { $0 >= acceptance.testCorrelation } ?? false
            guard match.accepted == shouldAccept else {
                throw refuse("\(site)'s match \(match.a) → \(match.b) is \(match.accepted ? "" : "not ")accepted at test r "
                    + "\(match.testCorrelation.map { String($0) } ?? "undefined") against the report's threshold \(acceptance.testCorrelation)")
            }
        }
        let accepted = m.matches.filter(\.accepted)
        let acceptedA = Set(accepted.map(\.a)), acceptedB = Set(accepted.map(\.b))
        guard m.unmatchedA == (0..<m.channelsA).filter({ !acceptedA.contains($0) }),
              m.unmatchedB == (0..<m.channelsB).filter({ !acceptedB.contains($0) }),
              m.identityMatches == accepted.filter({ $0.a == $0.b }).count,
              siteMatching.acceptedMatches == accepted.count else {
            throw refuse("\(site)'s unmatched lists or counts disagree with its accepted matches")
        }
        guard m.diagonalTestCorrelation.count == min(m.channelsA, m.channelsB),
              m.diagonalTestCorrelation.allSatisfy({ $0.map(\.isFinite) ?? true }) else {
            throw refuse("\(site)'s diagonal holds \(m.diagonalTestCorrelation.count) values for "
                + "\(min(m.channelsA, m.channelsB)) shared channel indices")
        }
        guard agrees(siteMatching.medianDiagonalTestCorrelation, RepresentationSimilarity.median(m.diagonalTestCorrelation.compactMap { $0 })) else {
            throw refuse("\(site)'s median diagonal test r is not its diagonal's median")
        }
    }

    /// Two written values agree: both nil, or equal to a relative 1e-12 (the
    /// JSON text of a Double).
    private static func agrees(_ written: Double?, _ own: Double?) -> Bool {
        switch (written, own) {
        case (nil, nil): return true
        case (.some(let x), .some(let y)): return abs(x - y) <= 1e-12 * max(1, abs(y))
        default: return false
        }
    }
}

/// Every A8 report that names one model, found under the Insight folder's
/// `representation-similarity/` (and one level below), one per pairing of
/// models: the model against itself (a single-model report) and against each
/// other model it was paired with (each role order its own pairing). Of
/// several reports of one pairing the newest build is read, ties by path,
/// the others named (`AblationInsightProducts.choose`).
///
/// **Why a fixed folder.** The command writes one file wherever
/// `--similarity-out` points; the A11 cards find every other product by
/// scanning the Insight folder for the files their commands write, and
/// parsing every JSON file there (some are megabytes of sample FENs) to find
/// these would cost each card open far more than reading the reports. So the
/// cards read the reports placed in this one folder, named by the files'
/// own provenance (the model SHA-256s), never by their names.
struct RepresentationSimilarityReports: Sendable {
    /// The folder under the Insight root the cards read reports from.
    static let folderName = "representation-similarity"

    /// One pairing of models and its chosen report (or why none is shown).
    struct Pairing: Sendable {
        /// The pairing as the card names it (the model files' names and
        /// roles).
        let label: String
        let lookup: AblationInsightProducts.Lookup<RepresentationSimilarityProduct>
    }

    let folder: URL
    /// Within-model reports first, then paired ones by label.
    let pairings: [Pairing]
    /// Report-shaped files whose identity could not be decoded ("file: why"):
    /// possibly the subject's, so the card names them.
    let unreadable: [String]
    /// Folders that could not be listed ("folder: why").
    let unlisted: [String]

    /// The reports under `root` that name `subject`'s model. Synchronous
    /// file work: call off the main actor.
    static func discover(root: URL, subject: AblationInsightProducts.Subject) -> RepresentationSimilarityReports {
        let folder = root.appendingPathComponent(folderName, isDirectory: true)
        let (files, unlisted) = reportFiles(in: folder)
        var unreadable: [String] = []
        var groups: [String: (identity: RepresentationSimilarityProduct.Identity, label: String, files: [URL])] = [:]
        for file in files {
            do {
                guard RepresentationSimilarityProduct.isReport(try AblationInsightProducts.jsonObject(at: file)) else { continue }
                let identity = try JSONDecoder().decode(RepresentationSimilarityProduct.Identity.self, from: Data(contentsOf: file))
                guard identity.models.contains(where: { $0.fileSHA256 == subject.modelFileSHA256 }) else { continue }
                let key = identity.kind.rawValue + "|" + identity.models.map { "\($0.role.rawValue)=\($0.fileSHA256)" }.joined(separator: "|")
                let label = identity.kind == .single
                    ? "within \(identity.models.map(\.fileName).joined())"
                    : identity.models.map { "\($0.fileName) (\($0.role.rawValue))" }.joined(separator: " vs ")
                groups[key, default: (identity: identity, label: label, files: [])].files.append(file)
            } catch {
                unreadable.append("\(file.lastPathComponent): \(error.localizedDescription)")
            }
        }
        let ordered = groups.sorted { x, y in
            x.value.identity.kind != y.value.identity.kind ? x.value.identity.kind == .single
                : (x.value.label, x.key) < (y.value.label, y.key)
        }
        // Labels are file names; two pairings whose files share names (other
        // folders) are told apart by their models' SHA-256 prefixes, so every
        // row label of the card stays unique.
        let labelCounts = Dictionary(grouping: ordered) { $0.value.label }.mapValues(\.count)
        let pairings = ordered.map { _, group in
            let label = labelCounts[group.label, default: 0] > 1
                ? group.label + " [" + group.identity.models.map { String($0.fileSHA256.prefix(12)) }.joined(separator: ", ") + "]"
                : group.label
            return Pairing(label: label, lookup: AblationInsightProducts.choose(
                "representation similarity (A8)", perPuzzle: false, group.files, subject, identify: RepresentationSimilarityProduct.identify))
        }
        return RepresentationSimilarityReports(folder: folder, pairings: pairings, unreadable: unreadable, unlisted: unlisted)
    }

    /// The `.json` files in `folder` and in its subfolders (one level), by
    /// path, and the folders that could not be listed. A missing folder
    /// gives none.
    static func reportFiles(in folder: URL) -> (files: [URL], unlisted: [String]) {
        guard FileManager.default.fileExists(atPath: folder.path) else { return ([], []) }
        var unlisted: [String] = []
        func entries(of url: URL) -> [URL] {
            do {
                return try FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
            } catch {
                unlisted.append("\(url.path): \(error.localizedDescription)")
                return []
            }
        }
        func isDirectory(_ url: URL) -> Bool {
            var directory: ObjCBool = false
            return FileManager.default.fileExists(atPath: url.path, isDirectory: &directory) && directory.boolValue
        }
        let top = entries(of: folder)
        let candidates = top + top.filter(isDirectory).flatMap(entries(of:))
        let files = candidates.filter { $0.pathExtension == "json" && !isDirectory($0) }.sorted { $0.path < $1.path }
        return (files, unlisted)
    }
}
