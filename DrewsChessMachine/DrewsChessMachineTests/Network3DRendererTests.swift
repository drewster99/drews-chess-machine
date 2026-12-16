import Metal
import simd
import XCTest
@testable import DrewsChessMachine

/// The 3D view's ID-buffer picking through the real renderer
/// (`Network3DRenderer`, `NETWORK_INSIGHT_PLAN.md` R9, V-R9): drawn offscreen
/// by the same encoder the display uses, the pixel at an element's projected
/// centre holds that element's instance on each site kind, and an empty
/// view holds none. GPU work: one small frame per case.
@MainActor
final class Network3DRendererTests: XCTestCase {

    /// A renderer of `scene` with every instance drawn at the largest edge.
    private func renderer(_ scene: Network3DSceneModel) throws -> Network3DRenderer {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
        let renderer = try Network3DRenderer(scene: scene)
        let instances = scene.positions.map {
            Network3DInstance(positionAndScale: SIMD4($0, Network3DColourScale.largestEdge), colour: SIMD4(0.5, 0.5, 0.5, 1))
        }
        try renderer.setInstances(instances)
        return renderer
    }

    /// Protects: a click reads back the instance drawn under the pointer on
    /// a spatial site, a hidden-unit row and an Engram side slab: the ID
    /// attachment holds instance + 1 and the projection the renderer draws
    /// with is the camera's.
    /// Fails if: the fragment writes the vertex ID or a 0-based ID (the
    /// background would read as instance 0), the uniforms are another
    /// matrix than `Network3DCamera.viewProjection`, or instances draw out
    /// of order.
    func testThePixelUnderAnElementHoldsItsInstanceOnEachSiteKind() async throws {
        let scene = try Network3DSceneModelTests.scene(try Network3DSceneModelTests.engram())
        let renderer = try renderer(scene)
        let width = 160, height = 120
        func slab(_ site: AblationSiteID) throws -> Int { try XCTUnwrap(scene.slabs.firstIndex { $0.site == site }) }
        let targets: [Network3DSceneModel.Element] = [
            .init(slab: try slab(.blockState(block: 1)), unit: 5, square: 27),
            .init(slab: try slab(.valueFC1), unit: 7, square: nil),
            .init(slab: try slab(.engramGate(branch: "engram1", position: 0)), unit: 0, square: 44),
            .init(slab: try slab(.engramRows(branch: "engram0", position: -1)), unit: 9, square: 3),
        ]
        for target in targets {
            let instance = try XCTUnwrap(scene.instance(of: target))
            // Three cubes in front of the element along the path (+x): no
            // other card is that close, so nothing can stand in between.
            renderer.camera = Network3DCamera(target: scene.positions[instance], distance: 3, azimuth: .pi / 2, elevation: 0)
            let frame = try await renderer.renderFrame(width: width, height: height, camera: renderer.camera)
            let pixel = try XCTUnwrap(renderer.camera.pixel(of: scene.positions[instance], width: width, height: height,
                                                            sceneRadius: renderer.sceneRadius))
            XCTAssertEqual(frame.instance(x: Int(pixel.x), y: Int(pixel.y)), instance, "\(scene.slabs[target.slab].site)")
            let picked = try XCTUnwrap(frame.instance(x: Int(pixel.x), y: Int(pixel.y)))
            XCTAssertEqual(scene.pick(instance: picked, granularity: .unit),
                           .unit(site: scene.slabs[target.slab].site, index: target.unit))
        }
        // Instance 0 (the first input plane's first square) off the image
        // centre: the target sits 1.5 cubes up and to the side of it.
        let zero = scene.positions[0]
        renderer.camera = Network3DCamera(target: zero + SIMD3(0, 1.5, 1.5), distance: 6, azimuth: .pi / 2, elevation: 0)
        let offCentre = try await renderer.renderFrame(width: width, height: height, camera: renderer.camera)
        let zeroPixel = try XCTUnwrap(renderer.camera.pixel(of: zero, width: width, height: height, sceneRadius: renderer.sceneRadius))
        XCTAssertGreaterThan(abs(zeroPixel.x - Float(width) / 2) + abs(zeroPixel.y - Float(height) / 2), 10, "off centre")
        XCTAssertEqual(offCentre.instance(x: Int(zeroPixel.x), y: Int(zeroPixel.y)), 0, "instance 0 is not the background")
        XCTAssertNil(Network3DRenderer.instance(stored: 0))
        XCTAssertEqual(Network3DRenderer.instance(stored: 1), 0)
        // Far behind the path, looking away from it: background everywhere.
        renderer.camera = Network3DCamera(target: SIMD3(-10_000, 0, 0), distance: 3, azimuth: .pi / 2, elevation: 0)
        let empty = try await renderer.renderFrame(width: width, height: height, camera: renderer.camera)
        XCTAssertTrue(empty.instances.allSatisfy { $0 == 0 })
        XCTAssertNil(empty.instance(x: width / 2, y: height / 2))
    }

    /// Protects: a hidden instance (edge 0, outside the slice) is never in
    /// the ID attachment, so a click cannot select what is not shown.
    /// Fails if: a zero-size cube still rasterizes a pixel.
    func testAHiddenInstanceIsNeverPicked() async throws {
        let scene = try Network3DSceneModelTests.scene(try Network3DSceneModelTests.engram())
        let renderer = try renderer(scene)
        let slab = try XCTUnwrap(scene.slabs.firstIndex { $0.site == .blockState(block: 1) })
        let instance = try XCTUnwrap(scene.instance(of: .init(slab: slab, unit: 5, square: 27)))
        var instances = scene.positions.map {
            Network3DInstance(positionAndScale: SIMD4($0, Network3DColourScale.largestEdge), colour: SIMD4(0.5, 0.5, 0.5, 1))
        }
        instances[instance].positionAndScale.w = 0
        try renderer.setInstances(instances)
        renderer.camera = Network3DCamera(target: scene.positions[instance], distance: 3, azimuth: .pi / 2, elevation: 0)
        let frame = try await renderer.renderFrame(width: 160, height: 120, camera: renderer.camera)
        XCTAssertFalse(frame.instances.contains(UInt32(instance + 1)))
        let image = try frame.image()
        XCTAssertEqual(image.width, 160)
    }
}
