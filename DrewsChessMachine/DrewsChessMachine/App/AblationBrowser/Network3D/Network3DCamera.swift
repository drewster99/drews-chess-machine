import Foundation
import simd

/// The 3D view's orbit camera: it circles `target` at `distance`, at
/// `azimuth` around +y and `elevation` above the xz plane. Pure, so the
/// projection the renderer draws with is the one tests project points with.
/// Matrices are column-major (`simd`), right-handed, with Metal's clip depth
/// 0…1.
struct Network3DCamera: Sendable, Equatable {
    var target: SIMD3<Float>
    var distance: Float
    /// Radians; 0 puts the eye on +z, π/2 on +x.
    var azimuth: Float
    /// Radians, kept inside ±`maximumElevation` so the up vector never
    /// lines up with the view direction.
    var elevation: Float

    static let fieldOfViewY: Float = .pi / 4
    static let maximumElevation: Float = 85 * .pi / 180
    static let minimumDistance: Float = 1

    /// The default view of a scene with bounds `minimum`…`maximum` in an
    /// image of `aspect` (width / height): oblique from the path's front
    /// side, so the cards show their faces and the path runs left to right,
    /// as close as keeps all eight bounds corners inside the image with a
    /// margin. It starts where the bounding sphere fits the narrower field of
    /// view (always inside) and moves in while every corner stays inside: a
    /// long, thin network fills the image instead of a sphere around it.
    static func overview(minimum: SIMD3<Float>, maximum: SIMD3<Float>, aspect: Float) -> Network3DCamera {
        let centre = (minimum + maximum) / 2
        let radius = simd_length(maximum - minimum) / 2
        let halfY = fieldOfViewY / 2
        let half = min(atan(tan(halfY) * aspect), halfY)
        var camera = Network3DCamera(target: centre, distance: max(minimumDistance, radius / sin(half) * 1.05),
                                     azimuth: 50 * .pi / 180, elevation: 20 * .pi / 180)
        let corners = (0..<8).map { bits in
            SIMD3(bits & 1 == 0 ? minimum.x : maximum.x, bits & 2 == 0 ? minimum.y : maximum.y,
                  bits & 4 == 0 ? minimum.z : maximum.z)
        }
        // In normalized device units: the corners stay within 90 % of the image.
        let margin: Float = 0.9
        func fits(_ candidate: Network3DCamera) -> Bool {
            let matrix = candidate.viewProjection(aspect: aspect, sceneRadius: radius)
            return corners.allSatisfy { corner in
                let clip = matrix * SIMD4(corner, 1)
                return clip.w > 0 && abs(clip.x / clip.w) <= margin && abs(clip.y / clip.w) <= margin
            }
        }
        var closer = camera
        closer.distance *= 0.95
        while closer.distance > minimumDistance, fits(closer) {
            camera = closer
            closer.distance *= 0.95
        }
        return camera
    }

    var eye: SIMD3<Float> {
        let horizontal = cos(elevation)
        return target + distance * SIMD3(horizontal * sin(azimuth), sin(elevation), horizontal * cos(azimuth))
    }

    /// Turns by `azimuth` and `elevation` radians, clamping the elevation.
    mutating func orbit(azimuth deltaAzimuth: Float, elevation deltaElevation: Float) {
        azimuth = (azimuth + deltaAzimuth).truncatingRemainder(dividingBy: 2 * .pi)
        elevation = min(Self.maximumElevation, max(-Self.maximumElevation, elevation + deltaElevation))
    }

    /// Moves toward (`factor` < 1) or away from (> 1) the target.
    mutating func zoom(by factor: Float) {
        guard factor.isFinite, factor > 0 else { return }
        distance = max(Self.minimumDistance, distance * factor)
    }

    /// Clip-space planes: near close enough for a camera a few cubes from
    /// its target, far beyond the scene seen from any orbit.
    func nearFar(sceneRadius: Float) -> (near: Float, far: Float) {
        (max(0.05, distance * 0.001), distance + 4 * max(1, sceneRadius))
    }

    func viewMatrix() -> simd_float4x4 {
        let forward = simd_normalize(target - eye)
        let right = simd_normalize(simd_cross(forward, SIMD3(0, 1, 0)))
        let up = simd_cross(right, forward)
        let eye = self.eye
        return simd_float4x4(columns: (
            SIMD4(right.x, up.x, -forward.x, 0),
            SIMD4(right.y, up.y, -forward.y, 0),
            SIMD4(right.z, up.z, -forward.z, 0),
            SIMD4(-simd_dot(right, eye), -simd_dot(up, eye), simd_dot(forward, eye), 1)))
    }

    func projectionMatrix(aspect: Float, sceneRadius: Float) -> simd_float4x4 {
        let (near, far) = nearFar(sceneRadius: sceneRadius)
        let y = 1 / tan(Self.fieldOfViewY / 2)
        let x = y / aspect
        let z = far / (near - far)
        return simd_float4x4(columns: (
            SIMD4(x, 0, 0, 0),
            SIMD4(0, y, 0, 0),
            SIMD4(0, 0, z, -1),
            SIMD4(0, 0, z * near, 0)))
    }

    func viewProjection(aspect: Float, sceneRadius: Float) -> simd_float4x4 {
        projectionMatrix(aspect: aspect, sceneRadius: sceneRadius) * viewMatrix()
    }

    /// `point`'s pixel in a `width` × `height` image (origin top-left, as
    /// Metal textures are), or nil behind the camera.
    func pixel(of point: SIMD3<Float>, width: Int, height: Int, sceneRadius: Float) -> SIMD2<Float>? {
        let clip = viewProjection(aspect: Float(width) / Float(height), sceneRadius: sceneRadius) * SIMD4(point, 1)
        guard clip.w > 0 else { return nil }
        let ndc = SIMD2(clip.x, clip.y) / clip.w
        return SIMD2((ndc.x + 1) / 2 * Float(width), (1 - ndc.y) / 2 * Float(height))
    }
}
