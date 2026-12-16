import CoreGraphics
import Foundation
import Metal
import MetalKit
import simd

/// The 3D view's Metal renderer (`NETWORK_INSIGHT_PLAN.md` R9): every
/// instance of the scene in one instanced draw of a cube, into a colour
/// attachment and an ID attachment (`Network3DShaders.metal`), so a click is
/// one pixel read of the ID attachment, never a ray test against 191,680
/// cubes.
///
/// It draws on demand (the view is paused and redrawn only when the camera,
/// the instances or the size change): the GPU is shared with training runs,
/// so an idle view costs nothing.
///
/// Command buffers here are render work, not MPSGraph work, so they do not go
/// through `GPUSubmission` (an MPSGraph encode descriptor type). What is read
/// back from the GPU — a pick, an exported image — is checked on its own
/// command buffer's status and error, and a failure is reported, never read
/// as a pixel. A failed display frame is logged (`[NETWORK-3D]`); the next
/// redraw replaces it.
@MainActor
final class Network3DRenderer: NSObject, MTKViewDelegate {
    enum RendererError: Error, LocalizedError {
        case noDevice
        case setup(String)
        case gpu(String)

        var errorDescription: String? {
            switch self {
            case .noDevice: return "no Metal device"
            case .setup(let detail): return "3D view setup failed: \(detail)"
            case .gpu(let detail): return "3D view GPU work failed: \(detail)"
            }
        }
    }

    /// One offscreen frame: its colours (BGRA, 4 B per pixel, rows top to
    /// bottom) and each pixel's instance (nil: background).
    struct Frame: Sendable {
        let width: Int
        let height: Int
        let bgra: [UInt8]
        let instances: [UInt32]

        /// The instance at pixel (`x`, `y`), or nil for the background or a
        /// point outside the frame.
        func instance(x: Int, y: Int) -> Int? {
            guard (0..<width).contains(x), (0..<height).contains(y) else { return nil }
            return Network3DRenderer.instance(stored: instances[y * width + x])
        }

        func image() throws -> CGImage {
            let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
            guard let provider = CGDataProvider(data: Data(bgra) as CFData), let space = CGColorSpace(name: CGColorSpace.sRGB),
                  let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                                                    bytesPerRow: width * 4, space: space,
                                                    bitmapInfo: info, provider: provider, decode: nil, shouldInterpolate: false,
                                                    intent: .defaultIntent) else {
                throw RendererError.gpu("the frame did not form an image")
            }
            return image
        }
    }

    /// The instance an ID-attachment value names: the shader writes
    /// instance + 1, so 0 is the background. The one decoder of that value
    /// (offscreen frames and live picks).
    nonisolated static func instance(stored: UInt32) -> Int? {
        stored == 0 ? nil : Int(stored - 1)
    }

    static let colourFormat: MTLPixelFormat = .bgra8Unorm
    static let idFormat: MTLPixelFormat = .r32Uint
    static let depthFormat: MTLPixelFormat = .depth32Float

    let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private let depthState: MTLDepthStencilState
    private var instanceBuffer: MTLBuffer?
    private var instanceCount = 0
    /// The display's ID attachment, sized to the drawable.
    private var idTexture: MTLTexture?
    /// Every change that alters the picture (instances, camera, size)
    /// advances `sceneVersion`. Each display draw is a submission with its
    /// own number; `latestSubmission` is the last one committed (with the
    /// scene version, camera and size it drew) and `succeededSubmission` the
    /// last that completed without error. The frame on screen is readable —
    /// a pick reads `idTexture`, an export copies its camera and size — only
    /// when the latest submission drew the current scene and succeeded: the
    /// attachment then holds exactly what is on screen, never a superseded,
    /// failed, repeated-and-failed or not-yet-drawn draw (a fresh texture
    /// after a resize included).
    private var sceneVersion = 0
    private var submissionCount = 0
    private var latestSubmission: (number: Int, version: Int, snapshot: DrawnFrame)?
    private var succeededSubmission = -1
    /// The last submission macOS presented on screen (its drawable's
    /// `presentedTime` > 0): a draw can complete before it replaces the
    /// picture on screen, and a pick must read what the person sees.
    private var presentedSubmission = -1
    /// Display draws that failed or were dropped in a row (`drawFailed`).
    private var consecutiveFailures = 0
    /// The last submission counted as failed: a draw can fail twice (its
    /// command buffer's error, then its frame never presented), and counts
    /// once against the retries.
    private var lastFailedSubmission = -1
    static let maximumDrawRetries = 3
    /// Whether the camera is the automatic overview (refitted to the view's
    /// aspect at the next draw, and again on every resize) rather than one
    /// the person moved.
    private var cameraIsOverview = true
    private var needsOverview = true
    private let sceneMinimum: SIMD3<Float>
    private let sceneMaximum: SIMD3<Float>

    var camera: Network3DCamera
    var sceneRadius: Float
    var background = SIMD4<Float>(0, 0, 0, 1)
    /// The view this renderer draws into (redrawn on every change).
    weak var view: MTKView?

    init(scene: Network3DSceneModel) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw RendererError.noDevice }
        guard let queue = device.makeCommandQueue() else { throw RendererError.setup("no command queue") }
        queue.label = "Network3DRenderer"
        let library: MTLLibrary
        do {
            library = try device.makeDefaultLibrary(bundle: Bundle(for: Network3DRenderer.self))
        } catch {
            throw RendererError.setup("the app's shader library: \(error.localizedDescription)")
        }
        guard let vertex = library.makeFunction(name: "network3DVertex"),
              let fragment = library.makeFunction(name: "network3DFragment") else {
            throw RendererError.setup("the shader library has no network3DVertex / network3DFragment")
        }
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.label = "Network3D"
        descriptor.vertexFunction = vertex
        descriptor.fragmentFunction = fragment
        descriptor.colorAttachments[0].pixelFormat = Self.colourFormat
        descriptor.colorAttachments[1].pixelFormat = Self.idFormat
        descriptor.depthAttachmentPixelFormat = Self.depthFormat
        do {
            pipeline = try device.makeRenderPipelineState(descriptor: descriptor)
        } catch {
            throw RendererError.setup("render pipeline: \(error.localizedDescription)")
        }
        let depth = MTLDepthStencilDescriptor()
        depth.depthCompareFunction = .less
        depth.isDepthWriteEnabled = true
        guard let depthState = device.makeDepthStencilState(descriptor: depth) else { throw RendererError.setup("depth state") }
        self.device = device
        self.queue = queue
        self.depthState = depthState
        camera = .overview(minimum: scene.boundsMinimum, maximum: scene.boundsMaximum, aspect: 1)
        sceneRadius = scene.boundsRadius
        sceneMinimum = scene.boundsMinimum
        sceneMaximum = scene.boundsMaximum
        super.init()
    }

    /// Replaces every instance (one buffer upload) and redraws.
    func setInstances(_ instances: [Network3DInstance]) throws {
        guard !instances.isEmpty else {
            instanceBuffer = nil
            instanceCount = 0
            redraw()
            return
        }
        let length = instances.count * MemoryLayout<Network3DInstance>.stride
        let made = instances.withUnsafeBytes { bytes -> MTLBuffer? in
            guard let base = bytes.baseAddress else { return nil }
            return device.makeBuffer(bytes: base, length: length, options: .storageModeShared)
        }
        guard let buffer = made else {
            throw RendererError.setup("an instance buffer of \(length) B")
        }
        buffer.label = "Network3D instances"
        instanceBuffer = buffer
        instanceCount = instances.count
        redraw()
    }

    func redraw() {
        sceneVersion += 1
        view?.needsDisplay = true
    }

    /// Fits the overview to the view at its next draw, and keeps it fitted
    /// on resize until the camera is moved.
    func resetCamera() {
        cameraIsOverview = true
        needsOverview = true
        redraw()
    }

    /// Orbits the camera (a person's move: the overview is no longer refitted).
    func orbit(azimuth: Float, elevation: Float) {
        cameraIsOverview = false
        camera.orbit(azimuth: azimuth, elevation: elevation)
        redraw()
    }

    /// Zooms the camera (a person's move: the overview is no longer refitted).
    func zoom(by factor: Float) {
        cameraIsOverview = false
        camera.zoom(by: factor)
        redraw()
    }

    /// What a successful display draw showed: its camera and drawable size.
    struct DrawnFrame: Sendable, Equatable {
        let camera: Network3DCamera
        let width: Int
        let height: Int
    }

    /// The frame on screen when it is a successful draw of the current
    /// scene, else nil (being drawn, failed, or not drawn yet).
    var drawnFrame: DrawnFrame? {
        guard let latest = latestSubmission, latest.version == sceneVersion, latest.number == succeededSubmission,
              latest.number == presentedSubmission else {
            return nil
        }
        return latest.snapshot
    }

    // MARK: - Drawing

    private func encode(into commandBuffer: MTLCommandBuffer, colour: MTLTexture, ids: MTLTexture, depth: MTLTexture,
                        width: Int, height: Int, camera: Network3DCamera) throws {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = colour
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: Double(background.x), green: Double(background.y),
                                                            blue: Double(background.z), alpha: 1)
        pass.colorAttachments[1].texture = ids
        pass.colorAttachments[1].loadAction = .clear
        pass.colorAttachments[1].storeAction = .store
        pass.colorAttachments[1].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare
        pass.depthAttachment.clearDepth = 1
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else {
            throw RendererError.gpu("no render encoder")
        }
        encoder.label = "Network3D scene"
        if let instanceBuffer, instanceCount > 0, width > 0, height > 0 {
            var uniforms = camera.viewProjection(aspect: Float(width) / Float(height), sceneRadius: sceneRadius)
            encoder.setRenderPipelineState(pipeline)
            encoder.setDepthStencilState(depthState)
            encoder.setCullMode(.none)
            encoder.setVertexBuffer(instanceBuffer, offset: 0, index: 0)
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<simd_float4x4>.stride, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 36, instanceCount: instanceCount)
        }
        encoder.endEncoding()
    }

    private func texture(_ format: MTLPixelFormat, width: Int, height: Int, usage: MTLTextureUsage,
                         storage: MTLStorageMode) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
        descriptor.usage = usage
        descriptor.storageMode = storage
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            throw RendererError.setup("a \(width) × \(height) \(format) texture")
        }
        return texture
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        idTexture = nil
        if cameraIsOverview { needsOverview = true }
        redraw()
    }

    func draw(in view: MTKView) {
        let width = Int(view.drawableSize.width), height = Int(view.drawableSize.height)
        guard width > 0, height > 0 else { return }
        view.clearColor = MTLClearColor(red: Double(background.x), green: Double(background.y), blue: Double(background.z), alpha: 1)
        do {
            if idTexture?.width != width || idTexture?.height != height {
                idTexture = try texture(Self.idFormat, width: width, height: height, usage: [.renderTarget],
                                        storage: .private)
            }
            guard let ids = idTexture, let depth = view.depthStencilTexture, let commandBuffer = queue.makeCommandBuffer() else {
                throw RendererError.setup("no ID texture, depth texture or command buffer for a \(width) × \(height) frame")
            }
            guard let drawable = view.currentDrawable else {
                // No drawable for now (the window is moving offscreen, or the
                // system is short of them): try again on the next turn.
                DispatchQueue.main.async { view.needsDisplay = true }
                return
            }
            if needsOverview {
                camera = .overview(minimum: sceneMinimum, maximum: sceneMaximum, aspect: Float(width) / Float(height))
                needsOverview = false
            }
            commandBuffer.label = "Network3D frame"
            try encode(into: commandBuffer, colour: drawable.texture, ids: ids, depth: depth, width: width, height: height,
                       camera: camera)
            submissionCount += 1
            let number = submissionCount
            latestSubmission = (number, sceneVersion, DrawnFrame(camera: camera, width: width, height: height))
            commandBuffer.addCompletedHandler { [weak self] buffer in
                let failure = buffer.status == .completed ? nil
                    : (buffer.error?.localizedDescription ?? "status \(buffer.status.rawValue)")
                Task { @MainActor in
                    guard let self else { return }
                    if let failure {
                        self.drawFailed(number: number, reason: failure)
                    } else {
                        if number > self.succeededSubmission { self.succeededSubmission = number }
                        self.resetRetriesIfShown(number: number)
                    }
                }
            }
            drawable.addPresentedHandler { [weak self] presented in
                let shown = presented.presentedTime > 0
                Task { @MainActor in
                    guard let self else { return }
                    guard shown else {
                        self.drawFailed(number: number, reason: "the frame was not presented (dropped)")
                        return
                    }
                    if number > self.presentedSubmission { self.presentedSubmission = number }
                    self.resetRetriesIfShown(number: number)
                }
            }
            commandBuffer.present(drawable)
            commandBuffer.commit()
        } catch {
            drawFailed(number: nil, reason: "not drawn: \(error.localizedDescription)")
        }
    }

    /// A display draw failed or was dropped (`number` nil: it failed before
    /// submission). The latest one is drawn again, at most
    /// `maximumDrawRetries` times in a row, so a transient failure does not
    /// leave the on-demand view unreadable; an older submission's failure
    /// needs no retry (a newer draw replaces it), and a submission's second
    /// report of the same failure none either.
    private func drawFailed(number: Int?, reason: String) {
        SessionLogger.shared.log("[NETWORK-3D] a display frame failed: \(reason)")
        if let number {
            guard number == latestSubmission?.number, number != lastFailedSubmission else { return }
            lastFailedSubmission = number
        }
        consecutiveFailures += 1
        if consecutiveFailures <= Self.maximumDrawRetries { redraw() }
    }

    /// The retry budget refills once a submission both completed and was
    /// presented.
    private func resetRetriesIfShown(number: Int) {
        if number == succeededSubmission, number == presentedSubmission { consecutiveFailures = 0 }
    }

    // MARK: - Reading back

    /// The instance under drawable pixel (`x`, `y`) of the frame on screen
    /// (nil: background), delivered on the main actor. Fails when no frame
    /// has been drawn since the last change, or when the read fails.
    func pick(x: Int, y: Int, completion: @escaping @MainActor (Result<Int?, Error>) -> Void) {
        guard let ids = idTexture, drawnFrame != nil else {
            completion(.failure(RendererError.gpu("the frame on screen is still drawing (or its draw failed); click again")))
            return
        }
        guard (0..<ids.width).contains(x), (0..<ids.height).contains(y) else {
            completion(.success(nil))
            return
        }
        guard let buffer = device.makeBuffer(length: 4, options: .storageModeShared),
              let commandBuffer = queue.makeCommandBuffer(), let blit = commandBuffer.makeBlitCommandEncoder() else {
            completion(.failure(RendererError.gpu("no pick buffer")))
            return
        }
        commandBuffer.label = "Network3D pick"
        // Queue order puts this after the frame that drew `ids`; a change
        // meanwhile makes the result stale (checked below).
        let version = sceneVersion
        blit.copy(from: ids, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: x, y: y, z: 0),
                  sourceSize: MTLSize(width: 1, height: 1, depth: 1), to: buffer, destinationOffset: 0,
                  destinationBytesPerRow: 4, destinationBytesPerImage: 4)
        blit.endEncoding()
        let readBuffer = SendableBuffer(buffer)
        commandBuffer.addCompletedHandler { [weak self] finished in
            let outcome: Result<Int?, Error>
            if finished.status == .completed {
                outcome = .success(Network3DRenderer.instance(stored: readBuffer.buffer.contents().load(as: UInt32.self)))
            } else {
                outcome = .failure(RendererError.gpu("pick read: \(finished.error?.localizedDescription ?? "status \(finished.status.rawValue)")"))
            }
            Task { @MainActor in
                guard let self, self.sceneVersion == version else {
                    completion(.failure(RendererError.gpu("the view changed during the click; click again")))
                    return
                }
                completion(outcome)
            }
        }
        commandBuffer.commit()
    }

    /// Draws the scene offscreen at `width` × `height` with `camera` and the
    /// current instances (the PNG export and the picking tests read this
    /// path, the display's own encoder).
    func renderFrame(width: Int, height: Int, camera: Network3DCamera) async throws -> Frame {
        guard width > 0, height > 0 else { throw RendererError.gpu("an empty frame (\(width) × \(height))") }
        let colour = try texture(Self.colourFormat, width: width, height: height, usage: [.renderTarget], storage: .private)
        let ids = try texture(Self.idFormat, width: width, height: height, usage: [.renderTarget], storage: .private)
        let depth = try texture(Self.depthFormat, width: width, height: height, usage: [.renderTarget], storage: .private)
        let pixels = width * height
        guard let colourBuffer = device.makeBuffer(length: pixels * 4, options: .storageModeShared),
              let idBuffer = device.makeBuffer(length: pixels * 4, options: .storageModeShared),
              let commandBuffer = queue.makeCommandBuffer() else {
            throw RendererError.setup("frame buffers of \(pixels * 4) B")
        }
        commandBuffer.label = "Network3D offscreen frame"
        try encode(into: commandBuffer, colour: colour, ids: ids, depth: depth, width: width, height: height, camera: camera)
        guard let blit = commandBuffer.makeBlitCommandEncoder() else { throw RendererError.gpu("no blit encoder") }
        for (texture, buffer) in [(colour, colourBuffer), (ids, idBuffer)] {
            blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                      sourceSize: MTLSize(width: width, height: height, depth: 1), to: buffer, destinationOffset: 0,
                      destinationBytesPerRow: width * 4, destinationBytesPerImage: pixels * 4)
        }
        blit.endEncoding()
        let buffers = (SendableBuffer(colourBuffer), SendableBuffer(idBuffer))
        return try await withCheckedThrowingContinuation { continuation in
            commandBuffer.addCompletedHandler { finished in
                guard finished.status == .completed else {
                    continuation.resume(throwing: RendererError.gpu(
                        "offscreen frame: \(finished.error?.localizedDescription ?? "status \(finished.status.rawValue)")"))
                    return
                }
                let bgra = Array(UnsafeBufferPointer(start: buffers.0.buffer.contents().assumingMemoryBound(to: UInt8.self),
                                                     count: pixels * 4))
                let instances = Array(UnsafeBufferPointer(start: buffers.1.buffer.contents().assumingMemoryBound(to: UInt32.self),
                                                          count: pixels))
                continuation.resume(returning: Frame(width: width, height: height, bgra: bgra, instances: instances))
            }
            commandBuffer.commit()
        }
    }
}

/// A shared-storage buffer handed to a command buffer's completion handler,
/// which reads it only after the GPU finished writing it.
private struct SendableBuffer: @unchecked Sendable {
    let buffer: MTLBuffer
    init(_ buffer: MTLBuffer) { self.buffer = buffer }
}
