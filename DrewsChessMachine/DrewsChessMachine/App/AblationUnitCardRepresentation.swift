import Foundation

/// The unit card's site fields (A11): the logit lens at the unit's block
/// (A4) and the site's representation similarity (A8), each built from the
/// product as its command wrote it (`LogitLensProduct`'s summary, whose
/// statistics the reader checked against the records;
/// `RepresentationSimilarityProduct`), never recomputed. Every field is rows
/// or "not available: <reason>".
///
/// Neither field shows a test statistic or a q value, so the statistics rules
/// (ST1-ST7) do not apply: the lens rows are counts, fractions and means over
/// the whole set, CKA and r are descriptive measures, and a match's
/// acceptance is the report's own held-out threshold.
extension AblationUnitCard {
    /// Sites shown in a within-model report's CKA row, most similar first.
    static let similarSitesShown = 5

    // MARK: A4 lens at the block

    /// The two lens kinds `--logit-lens` writes (`<kind>.block<i>`, the
    /// names `LogitLensProduct.read` accepts).
    enum LensKind: String, CaseIterable {
        case raw
        case tuned
    }

    /// The block whose sites include `site` (`AblationSiteID`'s per-block
    /// sites: pre-activation, mid, SE, branch, skip projection, state), among
    /// the lens's `blocks`; nil for any other site. The names are the site
    /// IDs' own spelling, never a second parser of them.
    static func block(ofSite site: String, blocks: Int) -> Int? {
        guard blocks > 0 else { return nil }
        return (0..<blocks).first { block in
            let inBlock: [AblationSiteID] = [
                .blockPreactivation(block: block), .blockMid(block: block), .blockSEFC1(block: block), .blockSE(block: block),
                .blockBranch(block: block), .blockSkipProjection(block: block), .blockState(block: block),
            ]
            return inBlock.contains { $0.description == site }
        }
    }

    /// One lens record's summary as the card shows it (the command's
    /// `recordSummary`, read from `summary.json`).
    static func lensSummary(_ statistics: LogitLensProduct.Summary.RecordStatistics, puzzles: Int) -> String {
        String(format: "top-1 %.1f%% · solved %@ of %@ · median rank %g · mean rank %.2f · mean NLL %.3f",
               statistics.rankOneFraction * 100, statistics.solved.formatted(.number.grouping(.automatic)),
               puzzles.formatted(.number.grouping(.automatic)), statistics.medianRank, statistics.meanRank, statistics.meanNLL)
    }

    /// The raw and tuned lens at the state the unit's block reads (the
    /// previous block's; none before block 0) and the state it writes, and
    /// production's, over the lens run's puzzles.
    static func lensAtBlockField(site: String, products: AblationCardSources.Part<AblationInsightProducts>) -> AblationCardField {
        guard let products = products.value else { return .notAvailable(products.reason ?? "") }
        guard let located = products.logitLens.located else {
            if case .notAvailable(let reason) = products.logitLens { return .notAvailable(reason) }
            return .notAvailable("")
        }
        let summary = located.value.summary
        guard let block = block(ofSite: site, blocks: summary.blocks) else {
            return .notAvailable("the lens reads the states of blocks 0-\(summary.blocks - 1); \(site) is not a site of a block")
        }
        let puzzles = summary.set.puzzles
        var rows = [AblationStatRow(label: "Source", value: "\(located.provenance); set \(summary.set.label) (\(puzzles) puzzles); "
            + "top-1 = the right move ranked first by the lens's policy, solved = the puzzle scorer's solved count")]
        if block == 0 {
            rows.append(AblationStatRow(label: "Input state", value: AblationCardField.notAvailableText(
                "block 0 reads the stem's output, which no lens reads (the lens starts at block 0's state)")))
        }
        for depth in [block - 1, block] where depth >= 0 {
            let role = depth == block ? "block \(depth) output" : "block \(depth) output (block \(block)'s input)"
            for kind in LensKind.allCases {
                let name = "\(kind.rawValue).block\(depth)"
                let value = summary.lenses.first { $0.name == name }.map { lensSummary($0.statistics, puzzles: puzzles) }
                    ?? AblationCardField.notAvailableText("the lens run built no \(name)")
                rows.append(AblationStatRow(label: "\(kind.rawValue) · \(role)", value: value))
            }
        }
        rows.append(AblationStatRow(label: "Production", value: lensSummary(summary.production, puzzles: puzzles)))
        return .rows(rows)
    }

    // MARK: A8 representation similarity

    /// Every A8 report naming the run's model: for a within-model report the
    /// sites most similar to `site` (CKA); for a paired report the CKA of
    /// `site` with the same site of the other model, `channel`'s matched
    /// partner (train r, test r, margin, accepted) and diagonal test r, and
    /// the site's matching summary. `channel` is nil for a whole site, a
    /// group or a spatial cut (site rows only).
    static func representationSimilarityField(site: String, channel: Int?,
                                              products: AblationCardSources.Part<AblationInsightProducts>) -> AblationCardField {
        guard let products = products.value else { return .notAvailable(products.reason ?? "") }
        let reports = products.representationSimilarity
        let subject = products.subject
        var trailer: [AblationStatRow] = []
        if !reports.unreadable.isEmpty {
            trailer.append(AblationStatRow(label: "Unreadable reports", value: reports.unreadable.joined(separator: "; ")))
        }
        if !reports.unlisted.isEmpty {
            trailer.append(AblationStatRow(label: "Folders not listed", value: reports.unlisted.joined(separator: "; ")))
        }
        guard !reports.pairings.isEmpty else {
            let skipped = trailer.map { "\($0.label.lowercased()): \($0.value)" }.joined(separator: "; ")
            return .notAvailable("no representation-similarity (A8) report of model \(subject.modelID) (file "
                + "\(subject.modelFileSHA256.prefix(12))…) in \(reports.folder.path)" + (skipped.isEmpty ? "" : " (\(skipped))"))
        }
        var rows: [AblationStatRow] = []
        for pairing in reports.pairings {
            switch pairing.lookup {
            case .notAvailable(let reason):
                rows.append(AblationStatRow(label: pairing.label, value: AblationCardField.notAvailableText(reason)))
            case .found(let located):
                rows += similarityRows(located, label: pairing.label, site: site, channel: channel, subjectSHA256: subject.modelFileSHA256)
            }
        }
        return .rows(rows + trailer)
    }

    /// One report's rows for `site` (see `representationSimilarityField`).
    static func similarityRows(_ located: AblationInsightProducts.Located<RepresentationSimilarityProduct>, label: String,
                               site: String, channel: Int?, subjectSHA256: String) -> [AblationStatRow] {
        let product = located.value
        let report = product.report
        var source = "\(located.provenance); statistics \(report.statistics.path) (build \(report.statistics.build)), "
            + "\(report.sample.positions) positions of corpus \(report.sample.corpusID)"
        if report.readbackDifferenceAllowed.contains(site) {
            source += "; \(site)'s readback network differed from production beyond the tolerance (allowed by name): its values "
                + "are the site's, the network's outputs moved"
        }
        let sourceRow = AblationStatRow(label: "\(label) · source", value: source)
        guard let subject = product.model(fileSHA256: subjectSHA256) else {
            // Discovery groups reports by the models they name: unreachable
            // unless the report changed between grouping and reading.
            return [sourceRow, AblationStatRow(label: label, value: AblationCardField.notAvailableText(
                "the report no longer names this model"))]
        }
        switch report.kind {
        case .single:
            return [sourceRow, withinModelRow(product, label: label, site: site)]
        case .pair:
            return [sourceRow] + pairedRows(product, label: label, site: site, channel: channel, subjectRole: subject.role)
        }
    }

    /// The sites most similar to `site` within the model (debiased CKA over
    /// all three folds' rows).
    static func withinModelRow(_ product: RepresentationSimilarityProduct, label: String, site: String) -> AblationStatRow {
        let rowLabel = "\(label) · CKA"
        let others = product.report.cka.compactMap { entry -> (site: String, cka: Double?, rows: RepresentationSimilarity.RowKind)? in
            guard entry.a != entry.b else { return nil }
            if entry.a == site { return (site: entry.b, cka: entry.cka, rows: entry.rows) }
            if entry.b == site { return (site: entry.a, cka: entry.cka, rows: entry.rows) }
            return nil
        }
        guard !others.isEmpty else {
            return AblationStatRow(label: rowLabel, value: AblationCardField.notAvailableText("the report compares no site \(site)"))
        }
        let defined = others.compactMap { other in other.cka.map { (site: other.site, cka: $0, rows: other.rows) } }
            .sorted { ($0.cka, $1.site) > ($1.cka, $0.site) }
        let listed = defined.prefix(similarSitesShown).map { String(format: "%@ %.3f (%@ rows)", $0.site, $0.cka, $0.rows.rawValue) }
        let undefined = others.count - defined.count
        return AblationStatRow(label: rowLabel, value: "most similar: " + (listed.isEmpty ? "none defined" : listed.joined(separator: ", "))
            + "; \(others.count) sites compared" + (undefined > 0 ? ", \(undefined) undefined (a site constant over the rows)" : ""))
    }

    /// A paired report's rows for `site`: the CKA with the other model's same
    /// site, the channel's partner and the site's matching.
    static func pairedRows(_ product: RepresentationSimilarityProduct, label: String, site: String, channel: Int?,
                           subjectRole: RepresentationSimilarityProduct.Role) -> [AblationStatRow] {
        let otherRole: RepresentationSimilarityProduct.Role = subjectRole == .a ? .b : .a
        let ckaRow: AblationStatRow
        let ownName = RepresentationSimilarityProduct.layoutName(site: site, role: subjectRole, kind: .pair)
        let otherName = RepresentationSimilarityProduct.layoutName(site: site, role: otherRole, kind: .pair)
        if let entry = product.cka(ownName, otherName) {
            ckaRow = AblationStatRow(label: "\(label) · CKA", value: "\(site) against the other model's \(site): "
                + (entry.cka.map { String(format: "%.4f", $0) } ?? "undefined (a site constant over the rows)")
                + " (\(entry.rows.rawValue) rows, all folds)")
        } else {
            ckaRow = AblationStatRow(label: "\(label) · CKA", value: AblationCardField.notAvailableText(
                "the report compares \(product.matchedSites.joined(separator: ", ")); not \(site)"))
        }
        guard let siteMatching = product.matching(site: site) else { return [ckaRow] }
        let threshold = product.report.acceptance.testCorrelation
        var rows = [ckaRow, matchingSummaryRow(siteMatching, label: label, threshold: threshold)]
        if let channel {
            rows.append(AblationStatRow(label: "\(label) · channel \(channel)",
                                        value: channelMatch(siteMatching.matching, channel: channel, role: subjectRole, threshold: threshold)))
        }
        return rows
    }

    /// The site's matching in a line: accepted matches, identity matches,
    /// low-variance channels and the median diagonal test r.
    static func matchingSummaryRow(_ siteMatching: RepresentationSimilarityProduct.SiteMatching, label: String,
                                   threshold: Double) -> AblationStatRow {
        let m = siteMatching.matching
        let median = siteMatching.medianDiagonalTestCorrelation.map { String(format: "%.3f", $0) } ?? "undefined"
        return AblationStatRow(label: "\(label) · site matching", value: "\(siteMatching.acceptedMatches) of \(m.channelsA) A channels "
            + "matched at test r ≥ \(String(format: "%g", threshold)) (\(m.identityMatches) to the same index); median "
            + "diagonal test r \(median); low variance A \(m.lowVarianceA.count), B \(m.lowVarianceB.count) (\(m.rows.rawValue) rows; "
            + "fitted on train, judged on test)")
    }

    /// The channel's partner in the other model and its diagonal r, or why
    /// it has none. The margin is the A channel's best minus second-best
    /// train r, whichever side the channel is on.
    static func channelMatch(_ m: RepresentationSimilarity.Matching, channel: Int, role: RepresentationSimilarityProduct.Role,
                             threshold: Double) -> String {
        let isA = role == .a
        let channels = isA ? m.channelsA : m.channelsB
        guard (0..<channels).contains(channel) else {
            return AblationCardField.notAvailableText("the report's \(m.site) has \(channels) channels on this model's side")
        }
        let diagonal = m.diagonalTestCorrelation.indices.contains(channel)
            ? (m.diagonalTestCorrelation[channel].map { String(format: "%+.3f", $0) } ?? "undefined (left out or constant on test)")
            : "none (the other model's \(m.site) has fewer channels)"
        let diagonalText = "; diagonal test r (channel \(channel) against channel \(channel)) \(diagonal)"
        if (isA ? m.lowVarianceA : m.lowVarianceB).contains(channel) {
            return "left out of the matching (σ below the report's floor × the site's median σ on train)" + diagonalText
        }
        guard let match = m.matches.first(where: { (isA ? $0.a : $0.b) == channel }) else {
            return "no partner (the assignment left it out: more kept channels on this side)" + diagonalText
        }
        let partner = isA ? match.b : match.a
        let test = match.testCorrelation.map { String(format: "%+.3f", $0) } ?? "undefined (constant on test)"
        let margin = match.margin.map { String(format: "%.3f", $0) } ?? "undefined (one kept channel)"
        let verdict = match.accepted ? "accepted" : "unmatched (test r below \(String(format: "%g", threshold)))"
        return "partner: the other model's channel \(partner), train r \(String(format: "%+.3f", match.trainCorrelation)), test r "
            + "\(test), margin \(margin) (\(isA ? "this" : "the partner") channel's best − second-best train r); \(verdict)" + diagonalText
    }
}
