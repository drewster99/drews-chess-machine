import Foundation
import simd

/// One instance as the renderer reads it (`Network3DShaders.metal`'s
/// `Network3DInstance`: two `float4`, 32 B): centre and edge length, and
/// colour. An edge of 0 hides the instance (it rasterizes nothing, so the
/// ID buffer never holds it).
struct Network3DInstance: Sendable, Equatable {
    var positionAndScale: SIMD4<Float>
    var colour: SIMD4<Float>
}

/// The values one quantity gives the scene's instances, before colouring
/// (`NETWORK_INSIGHT_PLAN.md` R9: colour and size come from one chosen
/// quantity). Pure; built off the main actor.
struct Network3DValues: Sendable, Equatable {
    enum Kind: UInt8, Sendable, Equatable {
        /// No value for this element (a site or unit the quantity does not
        /// cover): drawn small in the neutral tone.
        case unmeasured
        case measured
        /// A value on its own scale (R8's constant downstream unit: absolute
        /// |Δ|, never a ratio), drawn in its own hue.
        case constant
    }

    private(set) var values: [Float]
    private(set) var kinds: [Kind]

    init(instanceCount: Int) {
        values = Array(repeating: 0, count: instanceCount)
        kinds = Array(repeating: .unmeasured, count: instanceCount)
    }

    /// Gives every instance of `range` the value `value`.
    mutating func set(_ range: Range<Int>, to value: Double, kind: Kind = .measured) {
        for index in range {
            values[index] = Float(value)
            kinds[index] = kind
        }
    }

    mutating func set(_ index: Int, to value: Double, kind: Kind = .measured) {
        values[index] = Float(value)
        kinds[index] = kind
    }

    /// The measured values' count.
    var measuredCount: Int { kinds.reduce(0) { $0 + ($1 == .unmeasured ? 0 : 1) } }

    // MARK: - Fill rules (one per granularity)

    /// Per unit: every square of unit `unit` of the slab of `site` takes the
    /// unit's value. `values` is keyed by site name, then unit index.
    static func perUnit(_ values: [String: [Int: Double]], scene: Network3DSceneModel,
                        constant: [String: Set<Int>] = [:]) -> Network3DValues {
        var out = Network3DValues(instanceCount: scene.instanceCount)
        for (site, units) in values {
            guard let slabIndex = scene.slabIndex(site: site) else { continue }
            let slab = scene.slabs[slabIndex]
            for (unit, value) in units where (0..<slab.units).contains(unit) {
                let first = slab.firstInstance + unit * slab.squaresPerUnit
                let kind: Kind = constant[site]?.contains(unit) == true ? .constant : .measured
                out.set(first..<(first + slab.squaresPerUnit), to: value, kind: kind)
            }
        }
        return out
    }

    /// Per square across channels (R6): every channel the cut removes
    /// (`unitsCutOnEveryChannel`: at the input site, only the per-square
    /// planes) of the slab of `site` at encoder-frame square `square` takes
    /// the square's value. A hidden-unit site has no squares and takes none.
    static func perSquare(_ values: [String: [Int: Double]], scene: Network3DSceneModel) -> Network3DValues {
        var out = Network3DValues(instanceCount: scene.instanceCount)
        for (site, squares) in values {
            guard let slabIndex = scene.slabIndex(site: site) else { continue }
            let slab = scene.slabs[slabIndex]
            guard slab.squaresPerUnit > 1 else { continue }
            let units = scene.unitsCutOnEveryChannel(slab: slabIndex)
            for (square, value) in squares where (0..<slab.squaresPerUnit).contains(square) {
                for unit in units {
                    out.set(slab.firstInstance + unit * slab.squaresPerUnit + square, to: value)
                }
            }
        }
        return out
    }

    /// Per element: `values[site][unit][square]` (one entry per unit on a
    /// hidden-unit site). A site whose array does not match its slab's
    /// shape is left unmeasured and named in the result's second value.
    static func perElement(_ values: [String: [[Double]]], scene: Network3DSceneModel)
        -> (values: Network3DValues, mismatched: [String]) {
        var out = Network3DValues(instanceCount: scene.instanceCount)
        var mismatched: [String] = []
        for (site, units) in values.sorted(by: { $0.key < $1.key }) {
            guard let slabIndex = scene.slabIndex(site: site) else { continue }
            let slab = scene.slabs[slabIndex]
            guard units.count == slab.units, units.allSatisfy({ $0.count == slab.squaresPerUnit }) else {
                mismatched.append(site)
                continue
            }
            for (unit, squares) in units.enumerated() {
                for (square, value) in squares.enumerated() {
                    out.set(slab.firstInstance + unit * slab.squaresPerUnit + square, to: value)
                }
            }
        }
        return (out, mismatched)
    }
}

/// The resolved colours one quantity is drawn in (sRGB, alpha 1), read from
/// `AblationBrowserStyle` under the view's appearance, so light and dark
/// mode follow the system.
struct Network3DPalette: Sendable, Equatable {
    var background: SIMD4<Float>
    /// An unmeasured element.
    var neutral: SIMD4<Float>
    /// The selected unit.
    var selection: SIMD4<Float>
    /// A measured value ≥ 0 (every value of an unsigned quantity).
    var positive: SIMD4<Float>
    /// A measured value < 0.
    var negative: SIMD4<Float>
    /// A `.constant` value.
    var constant: SIMD4<Float>
}

/// How a quantity's values become colour and size.
struct Network3DColourScale: Sendable, Equatable {
    /// |value| drawn at full colour and size (> 0).
    let fullScale: Double
    /// The hue's weight at strength 0 (the style's floor: a measured value
    /// of 0 still differs from the background).
    let floorWeight: Float

    /// Edge lengths: an unmeasured element, a measured one at strength 0
    /// and at full strength, and the selected unit's.
    static let unmeasuredEdge: Float = 0.25
    static let smallestEdge: Float = 0.35
    static let largestEdge: Float = 0.9
    static let selectedEdge: Float = 0.95

    /// How strongly `value` is drawn, 0...1: the square root of |value| /
    /// full scale, saturating (the browser's heat maps' rule).
    func strength(_ value: Float) -> Float {
        guard value.isFinite, fullScale > 0 else { return 0 }
        return Float(min(1, Double(abs(value)) / fullScale).squareRoot())
    }

    /// The instances of `scene` coloured and sized by `values`: hidden
    /// outside `slice`, the selected elements drawn in the selection colour
    /// at the largest size. The hue is blended over the background by the
    /// value's weight (opaque, so no depth sorting is needed).
    func instances(scene: Network3DSceneModel, values: Network3DValues, palette: Network3DPalette,
                   slice: Network3DSceneModel.Slice, selected: Set<Int>) -> [Network3DInstance] {
        var out: [Network3DInstance] = []
        out.reserveCapacity(scene.instanceCount)
        for slab in scene.slabs {
            for unit in 0..<slab.units {
                for square in 0..<slab.squaresPerUnit {
                    let index = slab.firstInstance + unit * slab.squaresPerUnit + square
                    let shown = slice.shows(unit: unit, square: slab.squaresPerUnit > 1 ? square : nil)
                    out.append(instance(index: index, scene: scene, values: values, palette: palette, shown: shown,
                                        selected: selected.contains(index)))
                }
            }
        }
        return out
    }

    private func instance(index: Int, scene: Network3DSceneModel, values: Network3DValues, palette: Network3DPalette,
                          shown: Bool, selected: Bool) -> Network3DInstance {
        let position = scene.positions[index]
        guard shown else { return Network3DInstance(positionAndScale: SIMD4(position, 0), colour: palette.background) }
        if selected {
            return Network3DInstance(positionAndScale: SIMD4(position, Self.selectedEdge), colour: palette.selection)
        }
        let value = values.values[index]
        let hue: SIMD4<Float>
        switch values.kinds[index] {
        case .unmeasured:
            return Network3DInstance(positionAndScale: SIMD4(position, Self.unmeasuredEdge), colour: palette.neutral)
        case .constant: hue = palette.constant
        case .measured: hue = value < 0 ? palette.negative : palette.positive
        }
        let s = strength(value)
        let weight = floorWeight + (1 - floorWeight) * s
        let colour = simd_mix(palette.background, hue, SIMD4(repeating: weight))
        let edge = Self.smallestEdge + (Self.largestEdge - Self.smallestEdge) * s
        return Network3DInstance(positionAndScale: SIMD4(position, edge), colour: SIMD4(colour.x, colour.y, colour.z, 1))
    }

    /// The 99th percentile of the measured values' |value| (nearest rank):
    /// a full scale one outlier cannot wash out. 0 when most values are 0;
    /// nil when nothing is measured.
    static func percentile99(of values: Network3DValues) -> Double? {
        var magnitudes: [Float] = []
        for (value, kind) in zip(values.values, values.kinds) where kind == .measured && value.isFinite {
            magnitudes.append(abs(value))
        }
        guard !magnitudes.isEmpty else { return nil }
        magnitudes.sort()
        let rank = Int((0.99 * Double(magnitudes.count)).rounded(.up)) - 1
        return Double(magnitudes[max(0, min(magnitudes.count - 1, rank))])
    }

    /// The statistics' full scale and how it was chosen: the 99th
    /// percentile, or the largest |value| when a sparse statistic's 99th
    /// percentile is 0; nil when no measured value is above 0.
    static func statisticsScale(of values: Network3DValues) -> (scale: Double, label: String)? {
        if let percentile = percentile99(of: values), percentile > 0 { return (percentile, "the 99th percentile of |value|") }
        if let largest = largest(of: values) { return (largest, "the largest |value| (the 99th percentile is 0)") }
        return nil
    }

    /// The largest measured |value|, or nil when there is none above 0.
    static func largest(of values: Network3DValues) -> Double? {
        var largest: Float = 0
        for (value, kind) in zip(values.values, values.kinds) where kind == .measured && value.isFinite {
            largest = max(largest, abs(value))
        }
        return largest > 0 ? Double(largest) : nil
    }
}
