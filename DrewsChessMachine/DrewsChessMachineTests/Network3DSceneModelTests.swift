import AppKit
import simd
import XCTest
@testable import DrewsChessMachine

/// The 3D view's scene (`Network3DSceneModel`, `NETWORK_INSIGHT_PLAN.md` R9,
/// V-R9): one instance per activation element of every site with a tensor,
/// laid out without overlap, and a click on any instance selecting the unit
/// the shown quantity is defined on; plus the fill rules and colour scale
/// that turn a quantity into instances, and the pass lookups a pick uses.
/// Pure: no GPU (the ID-buffer path is `Network3DRendererTests`).
final class Network3DSceneModelTests: XCTestCase {

    // MARK: - Fixtures

    /// R-mxrv's architecture (preset `v5_mini_3x3`, the model of map 4): 5
    /// pre-activation blocks of 128 channels, basic25 input, an intermediate
    /// policy head of 128, a value head of 24 conv channels and 128 hidden
    /// units, bf16.
    static func mxrv() -> NetworkArchitecture {
        NetworkArchitecture(
            inputEncoding: .basic25, channels: 128, numBlocks: 5, stemConvKernelSize: 5,
            activationFunction: .silu, blockActivationStyle: .pre,
            blockSkipMerge: .cleanAdd, blockUseRezero: false, rezeroAlphaInit: 1,
            blockConv1KernelSize: 3, blockConv2KernelSize: 3,
            blockSeStyle: .none, blockSeReductionRatio: 4,
            policyHeadStyle: .intermediateConv, policyPreConvChannels: 128,
            valueHeadStyle: .wdlSoftmax, valueHeadConvChannels: 24, valueHeadHiddenUnits: 128,
            computeDataType: .bFloat16)
    }

    /// A small tower with an ungated Engram branch after the stem and a
    /// gated one after block 0 (rows, value projection and gate sites).
    static func engram() throws -> NetworkArchitecture {
        var arch = NetworkArchitecture(
            inputEncoding: .basic25, channels: 16, numBlocks: 2, stemConvKernelSize: 3,
            activationFunction: .silu, blockActivationStyle: .pre,
            blockSkipMerge: .cleanAdd, blockUseRezero: false, rezeroAlphaInit: 1,
            blockConv1KernelSize: 3, blockConv2KernelSize: 3,
            blockSeStyle: .none, blockSeReductionRatio: 4,
            policyHeadStyle: .intermediateConv, policyPreConvChannels: 16,
            valueHeadStyle: .wdlSoftmax, valueHeadConvChannels: 4, valueHeadHiddenUnits: 16,
            computeDataType: .float32)
        arch.engram = EngramConfiguration(branches: [
            AblationSitesTests.engramBranch(name: "engram0", insertion: .afterStem, gate: .none, seed: 3),
            AblationSitesTests.engramBranch(name: "engram1", insertion: .afterBlock(index: 0), gate: .keyValueDot, seed: 5),
        ])
        try arch.validate()
        return arch
    }

    static func scene(_ arch: NetworkArchitecture) throws -> Network3DSceneModel {
        try Network3DSceneModel(entries: AblationSiteGlossary.entries(for: AblationSiteGlossary.sites(of: arch), architecture: arch),
                                inputPlanes: arch.inputEncoding.planes)
    }

    private func slab(_ scene: Network3DSceneModel, _ site: AblationSiteID) throws -> (index: Int, slab: Network3DSceneModel.Slab) {
        let index = try XCTUnwrap(scene.slabs.firstIndex { $0.site == site }, "\(site)")
        return (index, scene.slabs[index])
    }

    // MARK: - Instances

    /// Protects: the scene draws one instance per activation element of the
    /// network (V-R9: 191,680 for R-mxrv), counted from the sites' shapes.
    /// Fails if: a hidden-unit site is drawn with 64 squares per unit, a site
    /// is dropped or drawn twice, or the input planes are left out.
    func testInstanceCountIsTheNetworksElementTotal() throws {
        let arch = Self.mxrv()
        let scene = try Self.scene(arch)
        XCTAssertEqual(scene.instanceCount, 191_680)
        XCTAssertEqual(scene.slabs.count, 26)
        XCTAssertEqual(scene.positions.count, scene.instanceCount)
        let shapes = try AblationSiteGlossary.entries(for: AblationSiteGlossary.sites(of: arch), architecture: arch).map(\.shape)
        XCTAssertEqual(scene.instanceCount, shapes.reduce(0) { $0 + $1.reduce(1, *) })
        let fc1 = try slab(scene, .valueFC1).slab
        XCTAssertEqual(fc1.kind, .hiddenUnits)
        XCTAssertEqual(fc1.instanceCount, 128)
        XCTAssertEqual(try slab(scene, .inputPlanes).slab.instanceCount, 25 * 64)
        XCTAssertTrue(scene.undrawnSites.isEmpty)
    }

    /// Protects: a whole SE module (a bypass with no tensor of its own) is
    /// named as not drawn and adds no instance, while its fc1 hidden units
    /// are drawn as a row.
    /// Fails if: the bypass site's one "unit" is drawn as an element, or the
    /// SE fc1 site is dropped with it.
    func testAWholeSEModuleIsNotDrawn() throws {
        let arch = InitNeutralOptionsTests.architecture()
        let entries = try AblationSiteGlossary.entries(for: AblationSiteGlossary.sites(of: arch), architecture: arch)
        let scene = try Network3DSceneModel(entries: entries, inputPlanes: arch.inputEncoding.planes)
        let modules = entries.map(\.site).filter { if case .blockSE = $0 { return true } else { return false } }
        XCTAssertFalse(modules.isEmpty, "the fixture has SE modules")
        XCTAssertEqual(scene.undrawnSites, modules)
        XCTAssertEqual(scene.instanceCount,
                       entries.filter { $0.site.hasUnitTensor }.reduce(0) { $0 + $1.shape.reduce(1, *) })
        let fc1 = try XCTUnwrap(scene.slabs.first { if case .blockSEFC1 = $0.site { return true } else { return false } })
        XCTAssertEqual(fc1.kind, .hiddenUnits)
    }

    /// Protects: every instance maps to one element and back, and no two
    /// instances share a position, so a pick is never ambiguous; Engram
    /// sites sit beside the trunk card they join, off the path.
    /// Fails if: the instance order differs from the element order (a pick
    /// selects a neighbour), side slabs overlap the trunk or each other, or
    /// tiles overlap within a card.
    func testEveryInstanceRoundTripsAndNoTwoShareAPosition() throws {
        let scene = try Self.scene(try Self.engram())
        var seen = Set<SIMD3<Float>>()
        for index in 0..<scene.instanceCount {
            let element = try XCTUnwrap(scene.element(atInstance: index))
            XCTAssertEqual(scene.instance(of: element), index)
            XCTAssertTrue(seen.insert(scene.positions[index]).inserted, "instance \(index) shares a position")
        }
        XCTAssertNil(scene.element(atInstance: -1))
        XCTAssertNil(scene.element(atInstance: scene.instanceCount))
        let rows = try slab(scene, .engramRows(branch: "engram1", position: 0))
        let gate = try slab(scene, .engramGate(branch: "engram1", position: 0))
        let branch = try slab(scene, .blockBranch(block: 0))
        XCTAssertEqual(rows.slab.kind, .engramSide)
        XCTAssertEqual(gate.slab.kind, .engramSide)
        XCTAssertEqual(rows.slab.centre.x, branch.slab.centre.x, "beside the card the branch joins")
        XCTAssertGreaterThan(gate.slab.centre.z, rows.slab.centre.z)
        let state = try slab(scene, .blockState(block: 0))
        XCTAssertGreaterThan(state.slab.centre.x, branch.slab.centre.x, "the trunk moves on after the branch")
    }

    /// Protects: a click selects the unit the quantity is defined on, on each
    /// site kind (V-R9: a spatial site, a hidden-unit row, an Engram side
    /// slab): the unit for per-unit and per-element quantities, the square
    /// for R6's per-square cost, nothing per square on a row without squares.
    /// Fails if: the pick reads the square as the unit, ignores the
    /// granularity, or names the wrong site.
    func testPickingSelectsTheUnitOnEachSiteKind() throws {
        let scene = try Self.scene(try Self.engram())
        let state = try slab(scene, .blockState(block: 0))
        let onState = try XCTUnwrap(scene.instance(of: .init(slab: state.index, unit: 3, square: 37)))
        XCTAssertEqual(scene.pick(instance: onState, granularity: .unit), .unit(site: .blockState(block: 0), index: 3))
        XCTAssertEqual(scene.pick(instance: onState, granularity: .element), .unit(site: .blockState(block: 0), index: 3))
        XCTAssertEqual(scene.pick(instance: onState, granularity: .squareAcrossChannels),
                       .square(site: .blockState(block: 0), encoderSquare: 37))

        let fc1 = try slab(scene, .valueFC1)
        let onRow = try XCTUnwrap(scene.instance(of: .init(slab: fc1.index, unit: 5, square: nil)))
        XCTAssertEqual(scene.pick(instance: onRow, granularity: .unit), .unit(site: .valueFC1, index: 5))
        XCTAssertNil(scene.pick(instance: onRow, granularity: .squareAcrossChannels))
        XCTAssertNil(scene.instance(of: .init(slab: fc1.index, unit: 5, square: 0)), "a hidden unit has no square")

        let rows = try slab(scene, .engramRows(branch: "engram0", position: -1))
        let onSide = try XCTUnwrap(scene.instance(of: .init(slab: rows.index, unit: 2, square: 10)))
        XCTAssertEqual(scene.pick(instance: onSide, granularity: .unit), .unit(site: .engramRows(branch: "engram0", position: -1), index: 2))
        XCTAssertNil(scene.pick(instance: scene.instanceCount, granularity: .unit), "background")
    }

    // MARK: - Quantities

    /// Protects: each fill rule covers exactly its granularity: a unit's
    /// value on its every square, a square's value on every channel there,
    /// an element's value on its one instance; a statistics array of the
    /// wrong shape is named, not drawn.
    /// Fails if: a unit's value leaks into its neighbour, a square value
    /// lands on a hidden-unit row, or a mismatched array is drawn shifted.
    func testValuesFillTheirGranularity() throws {
        let scene = try Self.scene(try Self.engram())
        let stem = try slab(scene, .stem)
        let fc1 = try slab(scene, .valueFC1)
        let perUnit = Network3DValues.perUnit(["stem": [2: -0.05], "value.fc1": [1: 0.1]], scene: scene)
        XCTAssertEqual(perUnit.measuredCount, 64 + 1)
        for square in 0..<64 {
            XCTAssertEqual(perUnit.values[try XCTUnwrap(scene.instance(of: .init(slab: stem.index, unit: 2, square: square)))], -0.05)
        }
        XCTAssertEqual(perUnit.kinds[try XCTUnwrap(scene.instance(of: .init(slab: stem.index, unit: 3, square: 0)))], .unmeasured)
        XCTAssertEqual(perUnit.values[try XCTUnwrap(scene.instance(of: .init(slab: fc1.index, unit: 1, square: nil)))], 0.1, accuracy: 1e-7)

        let perSquare = Network3DValues.perSquare(["stem": [12: 0.2], "value.fc1": [0: 0.3]], scene: scene)
        XCTAssertEqual(perSquare.measuredCount, stem.slab.units, "every stem channel at square 12; none on the row")
        XCTAssertEqual(perSquare.kinds[try XCTUnwrap(scene.instance(of: .init(slab: stem.index, unit: 7, square: 12)))], .measured)

        var grid = Array(repeating: Array(repeating: 0.0, count: 64), count: stem.slab.units)
        grid[4][9] = 1.5
        let perElement = Network3DValues.perElement(["stem": grid, "value.fc1": [[1.0]]], scene: scene)
        XCTAssertEqual(perElement.mismatched, ["value.fc1"])
        XCTAssertEqual(perElement.values.values[try XCTUnwrap(scene.instance(of: .init(slab: stem.index, unit: 4, square: 9)))], 1.5)
        XCTAssertEqual(perElement.values.measuredCount, stem.slab.instanceCount)
    }

    /// The scene's palette: distinct pure colours, so a test can tell them
    /// apart after blending.
    private static let palette = Network3DPalette(
        background: SIMD4(0, 0, 0, 1), neutral: SIMD4(0.5, 0.5, 0.5, 1), selection: SIMD4(1, 1, 1, 1),
        positive: SIMD4(0, 0, 1, 1), negative: SIMD4(1, 0, 0, 1), constant: SIMD4(0, 1, 0, 1))

    /// Protects: colour and size follow the value (sign → hue, magnitude →
    /// weight and edge, saturating at the full scale), an unmeasured element
    /// is small and neutral, the selection wins, and a slice hides exactly
    /// what it leaves out (edge 0).
    /// Fails if: a negative value takes the positive hue, the strength keeps
    /// growing past full scale, an unmeasured element is drawn as a value of
    /// 0, or a channel slice shows another unit.
    func testColourAndSizeFollowTheValueAndTheSlice() throws {
        let scene = try Self.scene(try Self.engram())
        let stem = try slab(scene, .stem)
        func at(_ unit: Int, _ square: Int) throws -> Int { try XCTUnwrap(scene.instance(of: .init(slab: stem.index, unit: unit, square: square))) }
        var values = Network3DValues(instanceCount: scene.instanceCount)
        values.set(try at(0, 0), to: -0.2)
        values.set(try at(1, 0), to: 0.05)
        values.set(try at(2, 0), to: 0.4)
        values.set(try at(3, 0), to: 0.3, kind: .constant)
        let scale = Network3DColourScale(fullScale: 0.2, floorWeight: 0.1)
        let selected: Set<Int> = [try at(5, 0)]
        let all = scale.instances(scene: scene, values: values, palette: Self.palette, slice: .everything, selected: selected)
        XCTAssertEqual(all.count, scene.instanceCount)
        XCTAssertEqual(all[try at(0, 0)].colour, SIMD4(1, 0, 0, 1), "full strength: the negative hue")
        XCTAssertEqual(all[try at(0, 0)].positionAndScale.w, Network3DColourScale.largestEdge)
        XCTAssertEqual(all[try at(2, 0)], Network3DInstance(positionAndScale: SIMD4(scene.positions[try at(2, 0)], Network3DColourScale.largestEdge),
                                                            colour: SIMD4(0, 0, 1, 1)), "saturates past full scale")
        let half = all[try at(1, 0)]
        XCTAssertEqual(half.colour.z, 0.1 + 0.9 * 0.5, accuracy: 1e-6, "√(0.05 / 0.2) = 0.5")
        XCTAssertEqual(half.colour.x, 0)
        XCTAssertEqual(all[try at(3, 0)].colour, SIMD4(0, 1, 0, 1), "a constant value takes its own hue")
        XCTAssertEqual(all[try at(4, 0)], Network3DInstance(positionAndScale: SIMD4(scene.positions[try at(4, 0)], Network3DColourScale.unmeasuredEdge),
                                                            colour: Self.palette.neutral))
        XCTAssertEqual(all[try at(5, 0)].colour, Self.palette.selection)

        let channel = scale.instances(scene: scene, values: values, palette: Self.palette, slice: .channel(2), selected: [])
        let shown = channel.indices.filter { channel[$0].positionAndScale.w > 0 }
        XCTAssertEqual(shown.count, scene.slabs.filter { $0.units > 2 }.reduce(0) { $0 + $1.squaresPerUnit })
        XCTAssertTrue(shown.allSatisfy { scene.element(atInstance: $0)?.unit == 2 })
        let square = scale.instances(scene: scene, values: values, palette: Self.palette, slice: .square(10), selected: [])
        let onSquare = square.indices.filter { square[$0].positionAndScale.w > 0 }
        XCTAssertEqual(onSquare.count, scene.slabs.filter { $0.squaresPerUnit > 1 }.reduce(0) { $0 + $1.units })
        XCTAssertTrue(onSquare.allSatisfy { scene.element(atInstance: $0)?.square == 10 })
    }

    /// Protects: the statistics' full scale is the 99th percentile of the
    /// measured |values| (nearest rank), so one outlier cannot wash out the
    /// rest; a sparse statistic whose 99th percentile is 0 falls to its
    /// largest |value|, said so; unmeasured elements and an all-zero
    /// quantity give no scale.
    /// Fails if: the scale is the maximum, counts unmeasured zeros, calls a
    /// sparse non-zero statistic "no value above 0", or gives a 0 scale.
    func testTheStatisticsScaleIsThe99thPercentile() throws {
        var values = Network3DValues(instanceCount: 300)
        for index in 0..<200 { values.set(index, to: Double(index + 1)) }
        values.set(199, to: -1_000_000)
        XCTAssertEqual(Network3DColourScale.percentile99(of: values), 198, "rank ⌈0.99 × 200⌉ = 198 of 1…199, 10⁶")
        XCTAssertEqual(Network3DColourScale.statisticsScale(of: values)?.scale, 198)
        XCTAssertEqual(Network3DColourScale.largest(of: values), 1_000_000)
        var sparse = Network3DValues(instanceCount: 100)
        for index in 0..<99 { sparse.set(index, to: 0) }
        sparse.set(99, to: 0.01)
        XCTAssertEqual(Network3DColourScale.percentile99(of: sparse), 0)
        let fallback = try XCTUnwrap(Network3DColourScale.statisticsScale(of: sparse))
        XCTAssertEqual(fallback.scale, 0.01, accuracy: 1e-9)
        XCTAssertTrue(fallback.label.contains("largest"), fallback.label)
        var zeros = Network3DValues(instanceCount: 3)
        zeros.set(0, to: 0)
        XCTAssertNil(Network3DColourScale.statisticsScale(of: zeros))
        XCTAssertNil(Network3DColourScale.percentile99(of: Network3DValues(instanceCount: 3)))
    }

    // MARK: - Passes

    /// A `units.jsonl` line, decoded by the browser's own decoder.
    private func pass(_ unit: String, site: String, index: Int?, solved: Int, spatial: AblationSpatialCut? = nil,
                      members: [Int]? = nil) throws -> AblationRun.Pass {
        let line: [String: Any] = [
            "unit": unit, "site": site, "index": index ?? NSNull(), "members": members ?? NSNull(), "method": "zero",
            "puzzles": 100, "intactSolved": 50, "solved": solved, "lost": 0, "gained": 0, "mcnemarP": 1.0,
            "meanDeltaNLL": 0.0, "meanDeltaNLLInterval": ["low": 0.0, "high": 0.0], "deltaPElo": 0.0,
            "deltaPEloInterval": ["low": 0.0, "high": 0.0],
            "value": ["meanDelta": 0.0, "meanAbsoluteDelta": 0.0, "wilcoxonP": 1.0],
            "cells": [], "specialists": [],
            // The cut as `units.jsonl` holds it: the production encoder's form.
            "spatial": try spatial.map { try JSONSerialization.jsonObject(with: JSONEncoder().encode($0)) } ?? NSNull()]
        return try JSONDecoder().decode(AblationRun.Pass.self, from: JSONSerialization.data(withJSONObject: line))
    }

    /// Protects: a pick finds the pass of its unit (a single channel, or R6's
    /// every-channel square unit at the picked encoder square), the cost
    /// values are each pass's own rate keyed by its granularity, and a
    /// selected pass covers exactly the instances it removes.
    /// Fails if: a square is matched in another frame than the cut's own
    /// mapping, a one-channel spatial cut is taken for a square unit, a
    /// group's units are taken for one unit, or the rate is recomputed
    /// from other counts.
    func testPicksFindTheirPassAndAPassCoversWhatItRemoves() throws {
        let scene = try Self.scene(try Self.engram())
        let stem = try slab(scene, .stem)
        let e4 = AblationSpatialCut(squares: .square(file: 4, rank: 4), channel: nil).encoderSquares
        XCTAssertEqual(e4.count, 1)
        let passes = [
            try pass("stem.ch002", site: "stem", index: 2, solved: 40),
            try pass("stem.sqe4", site: "stem", index: nil, solved: 47,
                     spatial: AblationSpatialCut(squares: .square(file: 4, rank: 4), channel: nil)),
            try pass("stem.ch003.sqe4", site: "stem", index: nil, solved: 49,
                     spatial: AblationSpatialCut(squares: .square(file: 4, rank: 4), channel: 3)),
            // A group as the map writes it: the inclusive bounds [first, last].
            try pass("stem.g0", site: "stem", index: nil, solved: 30, members: [2, 7]),
            try pass("stem.bad", site: "stem", index: nil, solved: 30, members: [7, 2]),
        ]
        XCTAssertEqual(Network3DPassLookup.passID(for: .unit(site: .stem, index: 2), in: passes, method: "zero", scene: scene), "stem.ch002.zero")
        XCTAssertNil(Network3DPassLookup.passID(for: .unit(site: .stem, index: 2), in: passes, method: "mean", scene: scene))
        XCTAssertEqual(Network3DPassLookup.passID(for: .square(site: .stem, encoderSquare: e4[0]), in: passes, method: "zero", scene: scene),
                       "stem.sqe4.zero")
        XCTAssertEqual(Network3DPassLookup.costs(passes, method: "zero", perSquare: false, scene: scene) { $0.deltaSolveRate }, ["stem": [2: -0.10]])
        XCTAssertEqual(Network3DPassLookup.costs(passes, method: "zero", perSquare: true, scene: scene) { $0.deltaSolveRate }, ["stem": [e4[0]: -0.03]])
        XCTAssertEqual(Network3DPassLookup.squareNames[e4[0]], "e4")

        XCTAssertEqual(Network3DPassLookup.instances(of: passes[0], in: scene).instances,
                       Set((0..<64).map { stem.slab.firstInstance + 2 * 64 + $0 }))
        XCTAssertEqual(Network3DPassLookup.instances(of: passes[1], in: scene).instances,
                       Set((0..<stem.slab.units).map { stem.slab.firstInstance + $0 * 64 + e4[0] }))
        XCTAssertEqual(Network3DPassLookup.instances(of: passes[2], in: scene).instances, [stem.slab.firstInstance + 3 * 64 + e4[0]])
        XCTAssertEqual(Network3DPassLookup.instances(of: passes[3], in: scene).instances,
                       Set((2...7).flatMap { unit in (0..<64).map { stem.slab.firstInstance + unit * 64 + $0 } }))
        XCTAssertNil(Network3DPassLookup.instances(of: passes[3], in: scene).problem)
        for bad in [passes[4], try pass("stem.over", site: "stem", index: nil, solved: 30, members: [2, stem.slab.units])] {
            let coverage = Network3DPassLookup.instances(of: bad, in: scene)
            XCTAssertEqual(coverage.instances, [], "\(bad.unit): units the site does not have cover nothing")
            XCTAssertNotNil(coverage.problem, bad.unit)
        }
    }

    /// Protects: an Engram gate (one channel, mapped only as its whole-gate
    /// pass) is coloured by that pass's cost and a click on it selects that
    /// pass; a whole-site pass of a many-unit site is never taken for unit 0.
    /// Fails if: only indexed passes count as one unit (the gate's 64
    /// elements stay unmeasured and a click finds no pass), or every
    /// whole-site pass is read as its site's unit 0.
    func testAnEngramGateIsColouredAndPickedAsItsWholeGatePass() throws {
        let scene = try Self.scene(try Self.engram())
        let gateSite = AblationSiteID.engramGate(branch: "engram1", position: 0)
        let gate = try slab(scene, gateSite)
        XCTAssertEqual(gate.slab.units, 1)
        let passes = [try pass("engram.engram1.gate", site: gateSite.description, index: nil, solved: 44),
                      try pass("stem", site: "stem", index: nil, solved: 10)]
        let costs = Network3DPassLookup.costs(passes, method: "zero", perSquare: false, scene: scene) { $0.deltaSolveRate }
        XCTAssertEqual(costs, [gateSite.description: [0: -0.06]], "the whole stem pass is not stem unit 0")
        XCTAssertEqual(Network3DValues.perUnit(costs, scene: scene).measuredCount, 64)
        let onGate = try XCTUnwrap(scene.instance(of: .init(slab: gate.index, unit: 0, square: 20)))
        let pick = try XCTUnwrap(scene.pick(instance: onGate, granularity: .unit))
        XCTAssertEqual(Network3DPassLookup.passID(for: pick, in: passes, method: "zero", scene: scene), "engram.engram1.gate.zero")
        XCTAssertNil(Network3DPassLookup.passID(for: .unit(site: .stem, index: 0), in: passes, method: "zero", scene: scene))
        // A one-unit site with both an indexed and a whole-site pass: the
        // indexed one is the unit's, in colouring and picking alike.
        for order in [[0, 1], [1, 0]] {
            let both = [try pass("engram.engram1.gate", site: gateSite.description, index: nil, solved: 44),
                        try pass("engram.engram1.gate.g000", site: gateSite.description, index: 0, solved: 48)]
            let ordered = order.map { both[$0] }
            XCTAssertEqual(Network3DPassLookup.costs(ordered, method: "zero", perSquare: false, scene: scene) { $0.deltaSolveRate },
                           [gateSite.description: [0: -0.02]], "\(order)")
            XCTAssertEqual(Network3DPassLookup.passID(for: pick, in: ordered, method: "zero", scene: scene),
                           "engram.engram1.gate.g000.zero", "\(order)")
            // A filter with no rate for the unit's (indexed) pass leaves it
            // uncoloured, never coloured by the whole-site pass's rate.
            let onlyWhole = Network3DPassLookup.costs(ordered, method: "zero", perSquare: false, scene: scene) {
                $0.index == nil ? $0.deltaSolveRate : nil
            }
            XCTAssertEqual(onlyWhole, [:], "\(order)")
        }
    }

    /// Protects: at the input site a square cut without a channel removes
    /// only the per-square planes (the mask's rule,
    /// `AblationSpatialUnits.unitsCutOnEveryChannel`), so the 3D view
    /// colours, highlights and picks only those planes there.
    /// Fails if: a broadcast or constant plane at the cut square is coloured
    /// with the cut's cost, highlighted as removed, or picks the square unit.
    func testAnInputSquareCutCoversOnlyThePerSquarePlanes() throws {
        let arch = try Self.engram()
        let scene = try Self.scene(arch)
        let input = try slab(scene, .inputPlanes)
        let planes = arch.inputEncoding.planes
        let perSquare = try XCTUnwrap(planes.indices.first { planes[$0].fill == .perSquare })
        let whole = try XCTUnwrap(planes.indices.first { planes[$0].fill != .perSquare }, "basic25 has broadcast planes")
        let cut = AblationSpatialCut(squares: .square(file: 4, rank: 4), channel: nil)
        let square = cut.encoderSquares[0]
        let removed = Set(planes.indices.filter { planes[$0].fill == .perSquare })
        XCTAssertEqual(Set(scene.unitsCutOnEveryChannel(slab: input.index)), removed)

        let values = Network3DValues.perSquare(["input": [square: -0.04]], scene: scene)
        let onPlane = try XCTUnwrap(scene.instance(of: .init(slab: input.index, unit: perSquare, square: square)))
        let onWhole = try XCTUnwrap(scene.instance(of: .init(slab: input.index, unit: whole, square: square)))
        XCTAssertEqual(values.kinds[onPlane], .measured)
        XCTAssertEqual(values.kinds[onWhole], .unmeasured)
        XCTAssertEqual(values.measuredCount, removed.count)

        let pass = try pass("input.sqe4", site: "input", index: nil, solved: 40, spatial: cut)
        XCTAssertEqual(Network3DPassLookup.instances(of: pass, in: scene).instances,
                       Set(removed.map { input.slab.firstInstance + $0 * 64 + square }))
        XCTAssertEqual(scene.pick(instance: onPlane, granularity: .squareAcrossChannels),
                       .square(site: .inputPlanes, encoderSquare: square))
        XCTAssertNil(scene.pick(instance: onWhole, granularity: .squareAcrossChannels))
    }

    // MARK: - Camera

    /// Protects: a click's point becomes the drawable pixel under it (top-left
    /// origin, scaled by the backing scale) and a point outside the view
    /// none.
    /// Fails if: y is not flipped on an unflipped view, the scale is ignored,
    /// or the bottom or right edge maps one pixel outside the texture.
    @MainActor
    func testAClickMapsToTheDrawablePixelUnderIt() {
        let bounds = NSRect(x: 0, y: 0, width: 200, height: 100)
        func pixel(_ x: CGFloat, _ y: CGFloat, scale: CGFloat, flipped: Bool = false) -> [Int]? {
            Network3DMTKView.drawablePixel(of: NSPoint(x: x, y: y), bounds: bounds,
                                           drawableSize: CGSize(width: 200 * scale, height: 100 * scale), flipped: flipped)
                .map { [$0.x, $0.y] }
        }
        XCTAssertEqual(pixel(50, 75, scale: 1), [50, 25], "unflipped: y counts up from the bottom")
        XCTAssertEqual(pixel(50, 75, scale: 2), [100, 50])
        XCTAssertEqual(pixel(50, 75, scale: 1, flipped: true), [50, 75])
        XCTAssertEqual(pixel(0, 99.9, scale: 2), [0, 0])
        XCTAssertEqual(pixel(199.9, 0.1, scale: 2), [399, 199])
        XCTAssertNil(pixel(50, 0, scale: 1), "the bottom edge is outside an unflipped view")
        XCTAssertNil(pixel(200, 50, scale: 1))
        XCTAssertNil(pixel(-0.5, 50, scale: 1))
    }

    /// Protects: the camera projects the target to the image centre and a
    /// point to its right (as seen from the eye) to the right half, with
    /// the image's origin top-left as the ID buffer's; the overview holds
    /// the whole scene.
    /// Fails if: the view matrix is transposed or mirrored, or y is not
    /// flipped to the texture's origin.
    func testTheCameraProjectsAsTheTextureIsAddressed() throws {
        let camera = Network3DCamera(target: SIMD3(0, 0, 0), distance: 10, azimuth: 0, elevation: 0)
        let centre = try XCTUnwrap(camera.pixel(of: SIMD3(0, 0, 0), width: 200, height: 100, sceneRadius: 1))
        XCTAssertEqual(centre.x, 100, accuracy: 1e-3)
        XCTAssertEqual(centre.y, 50, accuracy: 1e-3)
        // The eye is on +z looking at -z: +x is to the right, +y up.
        let right = try XCTUnwrap(camera.pixel(of: SIMD3(1, 0, 0), width: 200, height: 100, sceneRadius: 1))
        XCTAssertGreaterThan(right.x, 100)
        let up = try XCTUnwrap(camera.pixel(of: SIMD3(0, 1, 0), width: 200, height: 100, sceneRadius: 1))
        XCTAssertLessThan(up.y, 50)
        XCTAssertNil(camera.pixel(of: SIMD3(0, 0, 20), width: 200, height: 100, sceneRadius: 1), "behind the eye")

        let scene = try Self.scene(Self.mxrv())
        let low = scene.boundsMinimum, high = scene.boundsMaximum
        let corners = (0..<8).map { bits in
            SIMD3(bits & 1 == 0 ? low.x : high.x, bits & 2 == 0 ? low.y : high.y, bits & 4 == 0 ? low.z : high.z)
        }
        // Landscape, square and a narrow portrait column.
        for (width, height) in [(1600, 900), (1000, 1000), (300, 1000)] {
            let overview = Network3DCamera.overview(minimum: scene.boundsMinimum, maximum: scene.boundsMaximum,
                                                    aspect: Float(width) / Float(height))
            for corner in corners {
                let pixel = try XCTUnwrap(overview.pixel(of: corner, width: width, height: height, sceneRadius: scene.boundsRadius))
                XCTAssertTrue((0...Float(width)).contains(pixel.x) && (0...Float(height)).contains(pixel.y),
                              "\(width)×\(height): \(corner) at \(pixel)")
            }
        }
    }

    /// Protects: from the default (overview) view a channel's board tile
    /// reads as the Board tab draws a board — file a (encoder column 0) on
    /// the left, the tensor's row 0 on top — and channels and hidden units
    /// count left to right.
    /// Fails if: the cards' z axis runs toward the viewer's left (every tile
    /// a mirror image, channel 0 on the right), or rows are flipped.
    func testTheOverviewShowsTilesUnmirroredAndUnitsLeftToRight() throws {
        let scene = try Self.scene(Self.mxrv())
        let (width, height) = (1600, 900)
        let camera = Network3DCamera.overview(minimum: scene.boundsMinimum, maximum: scene.boundsMaximum,
                                              aspect: Float(width) / Float(height))
        func pixel(_ site: AblationSiteID, unit: Int, square: Int?) throws -> SIMD2<Float> {
            let slab = try slab(scene, site)
            let instance = try XCTUnwrap(scene.instance(of: .init(slab: slab.index, unit: unit, square: square)))
            return try XCTUnwrap(camera.pixel(of: scene.positions[instance], width: width, height: height,
                                              sceneRadius: scene.boundsRadius))
        }
        let state = AblationSiteID.blockState(block: 2)
        XCTAssertLessThan(try pixel(state, unit: 0, square: 0).x, try pixel(state, unit: 0, square: 7).x,
                          "file a left of file h")
        XCTAssertLessThan(try pixel(state, unit: 0, square: 0).y, try pixel(state, unit: 0, square: 56).y,
                          "row 0 above row 7")
        XCTAssertLessThan(try pixel(state, unit: 0, square: 0).x, try pixel(state, unit: 1, square: 0).x,
                          "channel 0 left of channel 1")
        XCTAssertLessThan(try pixel(.valueFC1, unit: 0, square: nil).x, try pixel(.valueFC1, unit: 1, square: nil).x,
                          "hidden unit 0 left of unit 1")
    }
}
