import Foundation

// MARK: - Reading the [ENGRAM] lines back

// The offline reader of the lines `EngramLog` writes, for
// `--replay-health-log` (`TrainingHealthLogReplay`): an `[ENGRAM] config` line
// gives what a branch's rules are judged by (feature set, heads, table init),
// an `[ENGRAM] step` line one branch's window and table readings. The format
// is `EngramLog`'s; this is its only reader, and `EngramAnalyzerTests` feeds
// it lines the writer itself produced, so the two cannot drift apart
// unnoticed.
//
// Every number a rule reads comes back exactly: counts are printed as
// integers and measured values at round-trip precision (`EngramLog.number`).
// The `used:` fractions are display only; the reader checks them against the
// counts beside them (to their four printed decimals) and refuses a line
// where they disagree, are not finite or fall outside 0…1.
extension EngramLog {

    /// The start of every `[ENGRAM] config` line (`configLines`).
    static let configLinePrefix = "\(tag) config ("
    /// The start of every `[ENGRAM] step` line (`stepLines`).
    static let stepLinePrefix = "\(tag) step "

    /// What the health rules need from one branch's `[ENGRAM] config` line.
    struct ParsedConfig: Sendable, Equatable {
        /// The line's event (`ConfigEvent.label`: `run start <path>`,
        /// `network build <mode>`).
        let event: String
        let branch: String
        /// The branch's feature sets with their head counts, in order
        /// (`feature_set=` and, for several sets, `set_heads=`).
        let featureSets: [(featureSet: EngramBranchFeatureSet, heads: Int)]
        /// Rows and width of each head, in branch head order (`heads=` field).
        let heads: [EngramHead]
        let tableInit: EngramTableInit
        /// A run start's `table_update=`; nil when the line does not state it
        /// (a network-build line, or a log written before the field existed:
        /// not stated, never assumed `dense`).
        let tableUpdate: EngramTableUpdate?
        /// A run start's `table_momentum=`; nil when not stated (as above).
        let tableMomentum: Bool?

        /// The starting row norm per head (`EngramStepObservation.initialRowNormScales`).
        var initialRowNormScales: [Double?] {
            EngramStepObservation.initialRowNormScales(tableInit: tableInit, heads: heads)
        }

        /// Each head's per-position key floor
        /// (`EngramStepObservation.distinctKeysPerPositionByHead`).
        var distinctKeysPerPositionByHead: [Int] {
            EngramStepObservation.distinctKeysPerPositionByHead(featureSets)
        }

        static func == (lhs: ParsedConfig, rhs: ParsedConfig) -> Bool {
            lhs.event == rhs.event && lhs.branch == rhs.branch
                && lhs.featureSets.map(\.featureSet) == rhs.featureSets.map(\.featureSet)
                && lhs.featureSets.map(\.heads) == rhs.featureSets.map(\.heads)
                && lhs.heads == rhs.heads && lhs.tableInit == rhs.tableInit
                && lhs.tableUpdate == rhs.tableUpdate && lhs.tableMomentum == rhs.tableMomentum
        }
    }

    /// The event label of a run start's config lines (`ConfigEvent.runStart`).
    static let runStartEventPrefix = "run start "

    /// One branch's `[ENGRAM] step` line.
    struct ParsedStep: Sendable, Equatable {
        let trainerStep: Int
        let window: EngramBranchWindowReading
        /// nil when the line's table read failed (`value_norm=--`).
        let tables: EngramBranchTableState?
    }

    /// Parses an `[ENGRAM] config (<event>) …` line (the whole line after its
    /// timestamp). Throws through `malformed` on a line that does not carry
    /// the fields `configLines` writes.
    static func parseConfigLine(
        _ content: Substring, malformed: (String) -> TrainingHealthLogReplayError
    ) throws -> ParsedConfig {
        guard content.hasPrefix(configLinePrefix) else { throw malformed("not an [ENGRAM] config line") }
        let afterPrefix = content.dropFirst(configLinePrefix.count)
        // The event label holds no parenthesis (`ConfigEvent.label`).
        guard let close = afterPrefix.range(of: ") ") else { throw malformed("[ENGRAM] config line without its event") }
        let event = String(afterPrefix[afterPrefix.startIndex..<close.lowerBound])
        let fields = try TrainingHealthLogReplay.keyValueFields(afterPrefix[close.upperBound...], malformed: malformed)
        func field(_ key: String) throws -> String {
            guard let value = fields[key] else { throw malformed("[ENGRAM] config line without \(key)=") }
            return value
        }
        var featureSetList: [EngramBranchFeatureSet] = []
        for featureText in try field("feature_set").split(separator: Character(setSeparator), omittingEmptySubsequences: false) {
            guard let featureSet = EngramBranchFeatureSet(rawValue: String(featureText)) else {
                throw malformed("[ENGRAM] config feature_set=\(featureText) is not one this build knows")
            }
            featureSetList.append(featureSet)
        }
        var heads: [EngramHead] = []
        for item in try field("heads").split(separator: ",", omittingEmptySubsequences: false) {
            // `<rows>x<width>@w<word>:<offset>+<bits>`
            guard let at = item.firstIndex(of: "@") else { throw malformed("[ENGRAM] config head \(item) without @") }
            let size = item[item.startIndex..<at].split(separator: "x", omittingEmptySubsequences: false)
            guard size.count == 2, let rows = Int(size[0]), let width = Int(size[1]), rows > 0, width > 0 else {
                throw malformed("[ENGRAM] config head \(item) is not <rows>x<width>@…")
            }
            heads.append(EngramHead(rows: rows, width: width))
        }
        // `set_heads=` exists exactly when the branch reads several sets;
        // without it every head is the one set's (the line of format v13).
        let setHeadCounts: [Int]
        if let setHeadsText = fields["set_heads"] {
            guard featureSetList.count > 1 else {
                throw malformed("[ENGRAM] config set_heads=\(setHeadsText) on a branch of one feature set")
            }
            setHeadCounts = try setHeadsText.split(separator: Character(setSeparator), omittingEmptySubsequences: false)
                .map { text in
                    guard let count = Int(text), count > 0 else {
                        throw malformed("[ENGRAM] config set_heads=\(setHeadsText) is not positive counts")
                    }
                    return count
                }
            // Each count against the heads still unassigned, so a damaged
            // line cannot overflow a sum.
            var unassigned = heads.count
            var fits = true
            for count in setHeadCounts {
                guard count <= unassigned else {
                    fits = false
                    break
                }
                unassigned -= count
            }
            guard setHeadCounts.count == featureSetList.count, fits, unassigned == 0 else {
                throw malformed("[ENGRAM] config set_heads=\(setHeadsText) does not split the \(heads.count) heads "
                    + "among the \(featureSetList.count) feature sets")
            }
        } else {
            guard featureSetList.count == 1 else {
                throw malformed("[ENGRAM] config line of \(featureSetList.count) feature sets without set_heads=")
            }
            setHeadCounts = [heads.count]
        }
        let featureSets = zip(featureSetList, setHeadCounts).map { (featureSet: $0.0, heads: $0.1) }
        let initText = try field("table_init")
        let tableInit: EngramTableInit
        if initText == EngramTableInit.Style.zero.rawValue {
            tableInit = .zero
        } else if initText.hasPrefix("normal(std="), initText.hasSuffix(")"),
                  let std = Float(initText.dropFirst("normal(std=".count).dropLast()) {
            tableInit = .normal(std: std)
        } else {
            throw malformed("[ENGRAM] config table_init=\(initText) is not normal(std=…) or zero")
        }
        var tableUpdate: EngramTableUpdate? = nil
        if let updateText = fields["table_update"] {
            guard let mode = EngramTableUpdate(logToken: updateText) else {
                throw malformed("[ENGRAM] config table_update=\(updateText) is not one this build knows")
            }
            tableUpdate = mode
        }
        var tableMomentum: Bool? = nil
        if let momentumText = fields["table_momentum"] {
            switch momentumText {
            case "on": tableMomentum = true
            case "off": tableMomentum = false
            default: throw malformed("[ENGRAM] config table_momentum=\(momentumText) is not on or off")
            }
        }
        return ParsedConfig(event: event, branch: try field("branch"), featureSets: featureSets, heads: heads,
                            tableInit: tableInit, tableUpdate: tableUpdate, tableMomentum: tableMomentum)
    }

    /// Parses an `[ENGRAM] step trainerStep=N branch=… …` line (the whole
    /// line after its timestamp) into the window and table readings
    /// `stepLines` printed. Throws through `malformed` on anything the writer
    /// cannot have written (a missing field, a head gap, norms on one head but
    /// not another, a contribution ratio without gate statistics).
    static func parseStepLine(
        _ content: Substring, malformed: (String) -> TrainingHealthLogReplayError
    ) throws -> ParsedStep {
        guard content.hasPrefix(stepLinePrefix) else { throw malformed("not an [ENGRAM] step line") }
        let fields = try TrainingHealthLogReplay.keyValueFields(content.dropFirst(stepLinePrefix.count), malformed: malformed)
        func field(_ key: String) throws -> String {
            guard let value = fields[key] else { throw malformed("[ENGRAM] step line without \(key)=") }
            return value
        }
        func integer(_ text: String, _ what: String) throws -> Int {
            guard let value = Int(text) else { throw malformed("[ENGRAM] step \(what)=\(text) is not an integer") }
            return value
        }
        func count(_ text: String, _ what: String) throws -> Int {
            let value = try integer(text, what)
            guard value >= 0 else { throw malformed("[ENGRAM] step \(what)=\(text) is negative") }
            return value
        }
        /// A display fraction of `numerator / denominator`, printed to four
        /// decimals: finite, within 0…1, and that ratio to its precision.
        func displayFraction(_ text: Substring, of numerator: Int, over denominator: Int, _ what: String) throws {
            guard let value = Double(text), value.isFinite, (0...1).contains(value) else {
                throw malformed("[ENGRAM] step \(what)=\(text) is not a fraction in 0…1")
            }
            let exact = Double(numerator) / Double(denominator)
            // Half a unit in the fourth decimal, plus Double's own error.
            guard abs(value - exact) <= 0.00005 + 1e-12 else {
                throw malformed("[ENGRAM] step \(what)=\(text) disagrees with \(numerator)/\(denominator)")
            }
        }
        func real(_ text: String, _ what: String) throws -> Double {
            guard let value = Double(text) else { throw malformed("[ENGRAM] step \(what)=\(text) is not a number") }
            return value
        }
        func measured(_ text: String) -> Bool { text != notMeasured }
        /// `key:value,key:value,…` (the sub-fields of one field).
        func subfields(_ text: some StringProtocol, _ what: String) throws -> [String: String] {
            var out: [String: String] = [:]
            for item in text.split(separator: ",", omittingEmptySubsequences: false) {
                guard let colon = item.firstIndex(of: ":") else { throw malformed("[ENGRAM] step \(what) item \(item) without :") }
                let key = String(item[item.startIndex..<colon])
                guard out.updateValue(String(item[item.index(after: colon)...]), forKey: key) == nil else {
                    throw malformed("[ENGRAM] step \(what) repeats \(key)")
                }
            }
            return out
        }
        func subfield(_ map: [String: String], _ key: String, _ what: String) throws -> String {
            guard let value = map[key] else { throw malformed("[ENGRAM] step \(what) without \(key):") }
            return value
        }

        let trainerStep = try count(try field("trainerStep"), "trainerStep")
        let branch = try field("branch")
        let lookups = try count(try field("lookups"), "lookups")
        var positionsText = try field("positions")
        let reachedCap = positionsText.hasSuffix(positionsCapMarker)
        if reachedCap { positionsText.removeLast(positionsCapMarker.count) }
        let positionCount = try count(positionsText, "positions")
        // Every distinct position the window counted made 64 lookups per
        // head (one per square), so its positions cannot exceed lookups / 64:
        // a line claiming more is not one the app wrote, and its key bound
        // (positions × 64) could overflow `Int`.
        guard positionCount <= lookups / EngramIndexer.squareCount else {
            throw malformed("[ENGRAM] step positions=\(positionCount) is more than lookups=\(lookups) / "
                + "\(EngramIndexer.squareCount) (each distinct position makes one lookup per square)")
        }
        let distinctPositions = EngramDistinctPositions(count: positionCount, reachedCap: reachedCap)

        let gateText = try field("gate")
        let contributionText = try field("contrib")
        let gate: EngramBranchWindowReading.Gate?
        if measured(gateText) {
            guard measured(contributionText) else { throw malformed("[ENGRAM] step gate measured but contrib=--") }
            let g = try subfields(gateText, "gate")
            gate = EngramBranchWindowReading.Gate(
                steps: try integer(try subfield(g, "steps", "gate"), "gate steps"),
                mean: try real(try subfield(g, "mean", "gate"), "gate mean"),
                standardDeviation: try real(try subfield(g, "std", "gate"), "gate std"),
                fractionBelow: try real(try subfield(g, gateClosedKey, "gate"), "gate \(gateClosedKey)"),
                fractionAbove: try real(try subfield(g, gateOpenKey, "gate"), "gate \(gateOpenKey)"),
                contributionRatio: try real(contributionText, "contrib"))
        } else {
            guard !measured(contributionText) else { throw malformed("[ENGRAM] step contrib measured but gate=--") }
            gate = nil
        }

        let shareText = try field("grad_share")
        let share: EngramBranchWindowReading.GradientShare?
        if measured(shareText) {
            let s = try subfields(shareText, "grad_share")
            if s["share"] != nil {
                // `share:<x>,step:<N>`: one sampled step (2026-12-04 on).
                let stepText = try subfield(s, "step", "grad_share")
                share = EngramBranchWindowReading.GradientShare(
                    share: try real(try subfield(s, "share", "grad_share"), "grad_share share"),
                    trainerStep: measured(stepText) ? try integer(stepText, "grad_share step") : nil)
            } else {
                // `mean:…,max:…,steps:…`: a log written before sampling. The
                // rule judged the window mean, so the mean is the share it
                // read; the steps it covered are not named.
                share = EngramBranchWindowReading.GradientShare(
                    share: try real(try subfield(s, "mean", "grad_share"), "grad_share mean"),
                    trainerStep: nil)
            }
        } else {
            share = nil
        }

        let headKeys = fields.keys.filter { $0.hasPrefix("head") }
        guard !headKeys.isEmpty else { throw malformed("[ENGRAM] step line without head0=") }
        /// `a + b`, or a malformed-line error naming `what` when the sum
        /// does not fit in `Int` (the rule sums the heads' oob counts).
        func checkedSum(_ a: Int, _ b: Int, _ what: String) throws -> Int {
            let (sum, overflow) = a.addingReportingOverflow(b)
            guard !overflow else { throw malformed("[ENGRAM] step \(what) overflow Int") }
            return sum
        }
        var totalOutOfRange = 0
        var usages: [EngramBranchWindowReading.HeadUsage] = []
        var norms: [EngramRowNormSummary?] = []
        for head in 0..<headKeys.count {
            guard let text = fields["head\(head)"] else {
                throw malformed("[ENGRAM] step line has \(headKeys.count) head fields but no head\(head)=")
            }
            let what = "head\(head)"
            let h = try subfields(text, what)
            let used = try subfield(h, "used", what).split(separator: "/", omittingEmptySubsequences: false)
            guard used.count == 2 else { throw malformed("[ENGRAM] step \(what) used: is not <window>/<run>") }
            let rows = try count(try subfield(h, "rows", what), "\(what) rows")
            guard rows > 0 else { throw malformed("[ENGRAM] step \(what) rows:\(rows)") }
            let windowDistinct = try count(try subfield(h, "distinct", what), "\(what) distinct")
            // `since_start:` from 2026-12-04, `run:` before (same meaning).
            let sinceStartKey = h[EngramLog.sinceStartKey] != nil ? EngramLog.sinceStartKey : EngramLog.legacySinceStartKey
            let runDistinct = try count(try subfield(h, sinceStartKey, what), "\(what) \(sinceStartKey)")
            guard windowDistinct <= rows, runDistinct <= rows, windowDistinct <= runDistinct else {
                throw malformed("[ENGRAM] step \(what) distinct:\(windowDistinct) \(sinceStartKey):\(runDistinct) rows:\(rows) "
                    + "is not distinct ≤ \(sinceStartKey) ≤ rows")
            }
            try displayFraction(used[0], of: windowDistinct, over: rows, "\(what) used window")
            try displayFraction(used[1], of: runDistinct, over: rows, "\(what) used \(sinceStartKey)")
            // A head touches at most one row per lookup, and only lookups
            // can fall outside its table.
            guard windowDistinct <= lookups else {
                throw malformed("[ENGRAM] step \(what) distinct:\(windowDistinct) is more than lookups=\(lookups)")
            }
            let outOfRange = try count(try subfield(h, "oob", what), "\(what) oob")
            guard outOfRange <= lookups else {
                throw malformed("[ENGRAM] step \(what) oob:\(outOfRange) is more than lookups=\(lookups)")
            }
            totalOutOfRange = try checkedSum(totalOutOfRange, outOfRange, "the heads' oob counts")
            usages.append(EngramBranchWindowReading.HeadUsage(
                rows: rows,
                windowDistinctRows: windowDistinct,
                runDistinctRows: runDistinct,
                windowLookups: lookups,
                windowOutOfRangeLookups: outOfRange))
            let normText = try subfield(h, "norm", what)
            if measured(normText) {
                var quantiles: [String: Double?] = [:]
                for part in normText.split(separator: "/", omittingEmptySubsequences: false) {
                    guard let colon = part.firstIndex(of: ":") else { throw malformed("[ENGRAM] step \(what) norm part \(part)") }
                    let value = String(part[part.index(after: colon)...])
                    var quantile: Double?
                    if measured(value) { quantile = try real(value, "\(what) norm") }
                    guard quantiles.updateValue(quantile, forKey: String(part[part.startIndex..<colon])) == nil else {
                        throw malformed("[ENGRAM] step \(what) norm repeats \(part)")
                    }
                }
                guard let p50 = quantiles["p50"], let p99 = quantiles["p99"], let max = quantiles["max"] else {
                    throw malformed("[ENGRAM] step \(what) norm: is not p50:…/p99:…/max:…")
                }
                let nonFiniteRows = try count(try subfield(h, "nonfinite", what), "\(what) nonfinite")
                guard nonFiniteRows <= rows else {
                    throw malformed("[ENGRAM] step \(what) nonfinite:\(nonFiniteRows) is more than rows:\(rows)")
                }
                norms.append(EngramRowNormSummary(rows: rows, nonFiniteRows: nonFiniteRows, p50: p50, p99: p99, max: max))
            } else {
                norms.append(nil)
            }
        }

        let valueText = try field("value_norm")
        let keyText = try field("key_norm")
        let tables: EngramBranchTableState?
        if measured(valueText) {
            let headNorms = norms.compactMap { $0 }
            guard headNorms.count == norms.count else {
                throw malformed("[ENGRAM] step value_norm measured but a head's norm:--")
            }
            var keyNorm: Double?
            if keyText != "none" { keyNorm = try real(keyText, "key_norm") }
            tables = EngramBranchTableState(
                branch: branch, heads: headNorms, valueWeightNorm: try real(valueText, "value_norm"),
                keyWeightNorm: keyNorm)
        } else {
            guard norms.allSatisfy({ $0 == nil }), !measured(keyText) else {
                throw malformed("[ENGRAM] step value_norm=-- but other table norms are measured")
            }
            tables = nil
        }
        return ParsedStep(
            trainerStep: trainerStep,
            window: EngramBranchWindowReading(branch: branch, heads: usages, distinctPositions: distinctPositions,
                                              gate: gate, gradientShare: share),
            tables: tables)
    }
}

extension EngramLog.ParsedConfig {
    /// The parsed config of a branch reading one feature set (every branch
    /// before format v14): all of `heads` are that set's.
    init(event: String, branch: String, featureSet: EngramBranchFeatureSet, heads: [EngramHead],
         tableInit: EngramTableInit, tableUpdate: EngramTableUpdate?, tableMomentum: Bool?) {
        self.init(event: event, branch: branch, featureSets: [(featureSet: featureSet, heads: heads.count)], heads: heads,
                  tableInit: tableInit, tableUpdate: tableUpdate, tableMomentum: tableMomentum)
    }
}
