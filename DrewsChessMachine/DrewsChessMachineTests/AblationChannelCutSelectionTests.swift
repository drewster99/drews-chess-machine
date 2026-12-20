import MetalPerformanceShadersGraph
import XCTest
@testable import DrewsChessMachine

/// R6's channel × rank / file units at scale (`AblationChannelCutSelection`,
/// `AblationSpatialUnits`): the `channelcuts` grammar, the choice of the
/// costliest channels, the units' names and their keep masks, the manifest
/// record and the flags' usage rules. No GPU: sites are built from bare
/// MPSGraph placeholders (never compiled or run).
final class AblationChannelCutSelectionTests: XCTestCase {
    private typealias S = AblationChannelCutSelection

    private static let channels = 4

    /// A spatial-select channel site of `channels` units, as `ChessNetwork`
    /// would list it (placeholders only: nothing here is compiled or run).
    private func site(_ id: AblationSiteID, channels: Int = AblationChannelCutSelectionTests.channels) -> AblationSite {
        let graph = MPSGraph()
        func placeholder() -> MPSGraphTensor {
            graph.placeholder(shape: [1, NSNumber(value: channels), 8, 8], dataType: .float32, name: nil)
        }
        return AblationSite(id: id, layout: .channels, unitCount: channels, unitGroups: [], dataType: .float32,
                            keepPlaceholder: placeholder(), fillPlaceholder: placeholder(), batchSum: placeholder(),
                            intervention: .spatialSelect)
    }

    private func cost(_ channel: Int, lost: Int, gained: Int) -> S.ChannelCost {
        S.ChannelCost(channel: channel, unit: AblationSiteID.blockState(block: 0).unitName(channel, unitCount: Self.channels),
                      lost: lost, gained: gained)
    }

    /// Protects: only `<site>.channelcuts<k>` with a positive decimal count is a costliest item; the bare keyword
    /// (every channel) and malformed counts are not.
    /// Fails if: `channelcuts` alone is read as a count, a sign or letters are accepted, or an item without a site
    /// is read as one.
    func testOnlyACountedChannelCutsItemChoosesByCost() {
        XCTAssertEqual(S.costliestItem("block0.state.channelcuts16"), S.CostliestItem(site: "block0.state", channelCount: 16))
        XCTAssertEqual(S.costliestItem("stem.channelcuts1"), S.CostliestItem(site: "stem", channelCount: 1))
        for item in ["block0.state.channelcuts", "block0.state.channelcutsx", "block0.state.channelcuts-1",
                     "block0.state.channelcuts+2", "channelcuts4", ".channelcuts4", "block0.state.rank1"] {
            XCTAssertNil(S.costliestItem(item), item)
        }
        XCTAssertTrue(AblationSpatialUnits.isSpatialItem("block0.state.channelcuts"))
        XCTAssertTrue(AblationSpatialUnits.isSpatialItem("block0.state.channelcuts16"))
        XCTAssertEqual(AblationSpatialUnits.channelCutsSite("block0.state.channelcuts"), "block0.state")
        XCTAssertNil(AblationSpatialUnits.channelCutsSite("block0.state.channelcuts16"))
    }

    /// Protects: the costliest channels are those with the most negative net solve change (gains offset losses),
    /// ties broken by the lower channel index; a count outside 1…channels is refused.
    /// Fails if: the ranking uses losses alone, ties come out in input order, or k = 0 / k > channels is clamped.
    func testTheCostliestChannelsRankByNetLossThenLowerIndex() throws {
        let costs = [cost(3, lost: 50, gained: 0), cost(0, lost: 90, gained: 60), cost(1, lost: 50, gained: 0),
                     cost(2, lost: 10, gained: 0)]
        let chosen = try S.costliest(costs, count: 3, site: "block0.state")
        XCTAssertEqual(chosen.map(\.channel), [1, 3, 0], "−50, −50 (lower index first), then −30")
        XCTAssertThrowsError(try S.costliest(costs, count: 0, site: "block0.state"))
        XCTAssertThrowsError(try S.costliest(costs, count: 5, site: "block0.state"))
        XCTAssertThrowsError(try S.costliest([], count: 1, site: "block0.state"))
    }

    /// Protects: a costliest item becomes exactly its chosen channels' `rank*` and `file*` patterns (a removal's
    /// `-` on each), other items pass through in order, and the choice is recorded with its costs.
    /// Fails if: an item is expanded without a cost source, a site the source did not cost is guessed, the
    /// removal sign is dropped, or the recorded choice differs from what was expanded.
    func testExpansionReplacesACostliestItemWithItsChannelsCutPatterns() throws {
        let source = S.CostSource(folder: URL(fileURLWithPath: "/maps/map4"), method: .mean,
                                  costsBySite: ["block0.state": [cost(0, lost: 5, gained: 0), cost(1, lost: 9, gained: 0),
                                                                 cost(2, lost: 1, gained: 0), cost(3, lost: 0, gained: 2)]])
        let expansion = try S.expand(["stem.rank*", "block0.state.channelcuts2", "-block0.state.channelcuts1"], source: source)
        XCTAssertEqual(expansion.items, ["stem.rank*",
                                         "block0.state.ch001.rank*", "block0.state.ch001.file*",
                                         "block0.state.ch000.rank*", "block0.state.ch000.file*",
                                         "-block0.state.ch001.rank*", "-block0.state.ch001.file*"])
        XCTAssertEqual(expansion.choices.map(\.item), ["block0.state.channelcuts2", "-block0.state.channelcuts1"])
        XCTAssertEqual(expansion.choices[0].chosen.map(\.netSolveChange), [-9, -5])
        XCTAssertEqual(expansion.choices[0].jsonObject["cost_method"] as? String, "mean")
        XCTAssertEqual(S.costedSites(["block0.state.channelcuts2", "-block0.state.channelcuts1", "stem.channelcuts"]),
                       ["block0.state"])
        XCTAssertThrowsError(try S.expand(["block0.state.channelcuts2"], source: nil))
        XCTAssertThrowsError(try S.expand(["stem.channelcuts2"], source: source))
        XCTAssertEqual(try S.expand(["stem.channelcuts", "stem.sq*"], source: nil).items, ["stem.channelcuts", "stem.sq*"])
    }

    /// Protects: a channel site offers each channel's 16 cuts named `<site>.ch<c>.rank<m>` / `.file<f>` beside its
    /// 80 every-channel cuts, `<site>.channelcuts` selects exactly that site's channel cuts, and an expansion's
    /// patterns select exactly the chosen channels' 16 each.
    /// Fails if: a channel cut is named without its channel, `channelcuts` leaks every-channel cuts or another
    /// site's units, or a pattern matches more than one channel.
    func testChannelCutsAreNamedPerChannelAndSelectedBySite() throws {
        let sites = [site(.stem), site(.blockState(block: 0))]
        let all = AblationMapCLI.everyUnit(of: sites)
        let spatial = all.filter(\.isSpatial)
        XCTAssertEqual(spatial.count, 2 * (80 + Self.channels * 16))
        let names = Set(spatial.map(\.name))
        for name in ["block0.state.ch002.rank3", "block0.state.ch002.filec", "block0.state.ch003.fileh", "stem.ch000.rank8"] {
            XCTAssertTrue(names.contains(name), name)
        }

        let every = try AblationMapCLI.selectUnits(["block0.state.channelcuts"], from: all)
        XCTAssertEqual(every.count, Self.channels * 16)
        XCTAssertTrue(every.allSatisfy { $0.site == .blockState(block: 0) && $0.spatial?.channel != nil })

        let chosen = try AblationMapCLI.selectUnits(["block0.state.ch001.rank*", "block0.state.ch001.file*"], from: all)
        XCTAssertEqual(chosen.count, 16)
        XCTAssertEqual(Set(chosen.compactMap(\.spatial?.channel)), [1])
        XCTAssertThrowsError(try AblationMapCLI.selectUnits(["input.channelcuts"], from: all), "no such site's channel cuts")
    }

    /// Protects: a channel cut's keep removes that one channel on exactly the cut's squares (rank m = tensor row
    /// 8 − m, file f = column f), the same squares the every-channel cut removes on every channel.
    /// Fails if: a channel cut removes every channel, the wrong channel, or other squares than its own.
    func testAChannelCutsKeepRemovesOneChannelOnTheCutsSquares() throws {
        let blockSite = site(.blockState(block: 0))
        let units = AblationSpatialUnits.units(of: [blockSite])
        func keep(_ name: String) throws -> [Float] {
            let unit = try XCTUnwrap(units.first { $0.name == name }, name)
            return try AblationSpatialUnits.keep(removing: [unit], site: blockSite, encoding: .basic25)
        }
        let squaresPerChannel = 64
        let rank3 = try keep("block0.state.ch002.rank3")
        let wholeRank3 = try keep("block0.state.rank3")
        for channel in 0..<Self.channels {
            for square in 0..<squaresPerChannel {
                let removed = channel == 2 && square / 8 == 8 - 3
                XCTAssertEqual(rank3[channel * squaresPerChannel + square], removed ? 0 : 1, "channel \(channel) square \(square)")
                XCTAssertEqual(wholeRank3[channel * squaresPerChannel + square], square / 8 == 8 - 3 ? 0 : 1)
            }
        }
        let fileC = try keep("block0.state.ch001.filec")
        XCTAssertEqual(fileC.enumerated().filter { $0.element == 0 }.map(\.offset),
                       (0..<8).map { 1 * squaresPerChannel + $0 * 8 + 2 })
    }

    /// Protects: the manifest's `channel_cut_selections` gains a resume's choices after the run's own, and a value
    /// that is not a list is refused rather than overwritten.
    /// Fails if: a widening resume replaces the run's earlier choices, or a corrupted value is silently dropped.
    func testTheManifestRecordAppendsChoicesAndRefusesANonList() throws {
        let choice = S.Choice(item: "block0.state.channelcuts1", site: "block0.state", sourceFolder: "/maps/map4",
                              method: .zero, chosen: [cost(1, lost: 3, gained: 1)])
        let first = try S.manifestValue(appending: [choice], to: nil)
        XCTAssertEqual(first.count, 1)
        let second = try S.manifestValue(appending: [choice], to: first)
        XCTAssertEqual(second.count, 2)
        XCTAssertEqual((second[0]["channels"] as? [[String: Any]])?.first?["net_solve_change"] as? Int, -2)
        XCTAssertThrowsError(try S.manifestValue(appending: [choice], to: "not a list"))
    }

    /// Protects: the cost source is given exactly when an item chooses by cost, both flags together, the method
    /// zero or mean; a summaries-only rebuild takes neither.
    /// Fails if: a costliest item runs without a source, a source no item reads is silently ignored, or half a
    /// source is accepted.
    func testTheCostSourceFlagsGoWithACostliestItem() throws {
        let base = [AblationMapCLI.flag, "m.safetensors", AblationMapCLI.outFlag, "/tmp/out", AblationMapCLI.unitsFlag]
        let source = [S.costMapFlag, "/maps/map4", S.costMethodFlag, "mean"]
        let parsed = try AblationMapCLI.parseOptions(base + ["block0.state.channelcuts16"] + source)
        XCTAssertEqual(parsed.cutCostMap, "/maps/map4")
        XCTAssertEqual(parsed.cutCostMethod, .mean)
        XCTAssertThrowsError(try AblationMapCLI.parseOptions(base + ["block0.state.channelcuts16"]))
        XCTAssertThrowsError(try AblationMapCLI.parseOptions(base + ["block0.state.channelcuts16", S.costMapFlag, "/maps/map4"]))
        XCTAssertThrowsError(try AblationMapCLI.parseOptions(base + ["block0.state.channelcuts"] + source))
        XCTAssertThrowsError(try AblationMapCLI.parseOptions(base + ["block0.state.channelcuts16", S.costMapFlag, "/m",
                                                                    S.costMethodFlag, "both"]))
        XCTAssertThrowsError(try AblationMapCLI.parseOptions(
            [AblationMapCLI.flag, "m.safetensors", AblationMapCLI.outFlag, "/tmp/out", AblationMapCLI.resumeFlag,
             AblationMapCLI.summariesOnlyFlag] + source))
    }
}
