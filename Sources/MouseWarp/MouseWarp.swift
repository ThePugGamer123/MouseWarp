import SwiftUI
import Combine
import Vision
import AppKit
import CoreGraphics
import UniformTypeIdentifiers
import ScreenCaptureKit
 
struct OCRTarget: Identifiable, Hashable {
    let id = UUID()
    let text: String
}
 
struct RecognizedLine: Sendable {
    let text: String
    let confidence: Float
    let center: CGPoint
}
 
struct MatchResult: Sendable {
    var point: CGPoint?   // Vision coordinates (0...1, origin bottom-left)
    var score: Double
    var skipped = false   // true when the expensive size sweep was deliberately postponed
}
 
/// Lets CGImages cross into a detached task without Swift 6 Sendable warnings.
struct UncheckedBox<T>: @unchecked Sendable {
    let value: T
}
 
// MARK: - Template Matcher (runs off the main thread)
 
enum TemplateMatcher {
    typealias Hit = (score: Double, x: Int, y: Int)
 
    struct Gray {
        let w: Int
        let h: Int
        let data: [UInt8]
    }
 
    static func gray(_ image: CGImage, width: Int, height: Int) -> Gray? {
        guard width > 0, height > 0 else { return nil }
        var data = [UInt8](repeating: 0, count: width * height)
        let ok = data.withUnsafeMutableBytes { buf -> Bool in
            guard let ctx = CGContext(
                data: buf.baseAddress,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: width,
                space: CGColorSpaceCreateDeviceGray(),
                bitmapInfo: CGImageAlphaInfo.none.rawValue
            ) else { return false }
            // .high averages pixels when shrinking, which keeps thin lines stable.
            ctx.interpolationQuality = .high
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        return ok ? Gray(w: width, h: height, data: data) : nil
    }
 
    /// Pass 1: fast, low-resolution search of the whole screen.
    /// Returns the best center in screen pixels (top-left origin).
    static func coarse(template: CGImage, in screen: CGImage, rel: Double, work: Double = 24) -> (score: Double, x: Double, y: Double)? {
        let tsw = Double(template.width) * rel
        let tsh = Double(template.height) * rel
        let maxSide = max(tsw, tsh)
        let minSide = min(tsw, tsh)
        guard minSide >= 4 else { return nil }
 
        let k = min(1.0, max(work / maxSide, 10.0 / minSide))
        let tw = max(8, Int((tsw * k).rounded()))
        let th = max(8, Int((tsh * k).rounded()))
        let iw = Int((Double(screen.width) * k).rounded())
        let ih = Int((Double(screen.height) * k).rounded())
 
        guard iw > tw, ih > th,
              let img = gray(screen, width: iw, height: ih),
              let tpl = gray(template, width: tw, height: th),
              let hit = search(img, tpl, step: 2) else { return nil }
 
        let sx = Double(iw) / Double(screen.width)
        let sy = Double(ih) / Double(screen.height)
        return (
            hit.score,
            (Double(hit.x) + Double(tw) / 2) / sx,
            (Double(hit.y) + Double(th) / 2) / sy
        )
    }
 
    /// Pass 2: precise, higher-resolution search in a small window around a rough position.
    /// Returns the center in screen pixels (top-left origin).
    static func refine(template: CGImage, in screen: CGImage, rel: Double,
                       cx: Double, cy: Double, margin: Double) -> (score: Double, x: Double, y: Double)? {
        let tsw = Double(template.width) * rel
        let tsh = Double(template.height) * rel
        let maxSide = max(tsw, tsh)
        let minSide = min(tsw, tsh)
        guard minSide >= 6 else { return nil }
 
        let k2 = min(1.0, max(48.0 / maxSide, 16.0 / minSide))
        let bounds = CGRect(x: 0, y: 0, width: screen.width, height: screen.height)
        let want = CGRect(x: cx - tsw / 2 - margin,
                          y: cy - tsh / 2 - margin,
                          width: tsw + 2 * margin,
                          height: tsh + 2 * margin)
        let cropRect = want.integral.intersection(bounds)
        guard !cropRect.isNull, cropRect.width > 0, cropRect.height > 0,
              let crop = screen.cropping(to: cropRect) else { return nil }
 
        let tw = max(8, Int((tsw * k2).rounded()))
        let th = max(8, Int((tsh * k2).rounded()))
        let cw = Int((Double(crop.width) * k2).rounded())
        let ch = Int((Double(crop.height) * k2).rounded())
 
        guard cw >= tw, ch >= th,
              let img = gray(crop, width: cw, height: ch),
              let tpl = gray(template, width: tw, height: th),
              let hit = search(img, tpl, step: 1) else { return nil }
 
        let sx = Double(cw) / Double(crop.width)
        let sy = Double(ch) / Double(crop.height)
        return (
            hit.score,
            Double(cropRect.minX) + (Double(hit.x) + Double(tw) / 2) / sx,
            Double(cropRect.minY) + (Double(hit.y) + Double(th) / 2) / sy
        )
    }
 
    /// Normalized cross-correlation search. `step` > 1 = coarse grid plus a local refine.
    private static func search(_ img: Gray, _ tpl: Gray, step: Int) -> Hit? {
        let iw = img.w, ih = img.h, tw = tpl.w, th = tpl.h
        guard iw >= tw, ih >= th, tw >= 8, th >= 8 else { return nil }
        let n = Double(tw * th)
 
        var tSum = 0.0, tSumSq = 0.0
        for v in tpl.data {
            let d = Double(v)
            tSum += d
            tSumSq += d * d
        }
        let tVar = tSumSq - tSum * tSum / n
        guard tVar > 1 else { return nil } // flat template
        let tMean = tSum / n
        let tz = tpl.data.map { Double($0) - tMean } // zero-mean template
 
        // Integral images for fast window sum / sum of squares
        let W = iw + 1
        var s1 = [Int](repeating: 0, count: W * (ih + 1))
        var s2 = [Int](repeating: 0, count: W * (ih + 1))
        for y in 0..<ih {
            var r1 = 0, r2 = 0
            for x in 0..<iw {
                let v = Int(img.data[y * iw + x])
                r1 += v
                r2 += v * v
                s1[(y + 1) * W + x + 1] = s1[y * W + x + 1] + r1
                s2[(y + 1) * W + x + 1] = s2[y * W + x + 1] + r2
            }
        }
 
        let result: Hit? = img.data.withUnsafeBufferPointer { (ip) -> Hit? in
            tz.withUnsafeBufferPointer { (tp) -> Hit? in
                s1.withUnsafeBufferPointer { (a1) -> Hit? in
                    s2.withUnsafeBufferPointer { (a2) -> Hit? in
 
                        func score(_ x: Int, _ y: Int) -> Double {
                            let a = (y + th) * W + x + tw
                            let b = y * W + x + tw
                            let c = (y + th) * W + x
                            let d = y * W + x
                            let sum = Double(a1[a] - a1[b] - a1[c] + a1[d])
                            let sq = Double(a2[a] - a2[b] - a2[c] + a2[d])
                            let iVar = sq - sum * sum / n
                            guard iVar > n * 4 else { return -1 }
                            var cross = 0.0
                            for j in 0..<th {
                                let iRow = (y + j) * iw + x
                                let tRow = j * tw
                                for i in 0..<tw {
                                    cross += Double(ip[iRow + i]) * tp[tRow + i]
                                }
                            }
                            return cross / sqrt(iVar * tVar)
                        }
 
                        var best: Hit = (-2.0, 0, 0)
                        for y in stride(from: 0, through: ih - th, by: step) {
                            for x in stride(from: 0, through: iw - tw, by: step) {
                                let s = score(x, y)
                                if s > best.score { best = (s, x, y) }
                            }
                        }
                        if step > 1 {
                            for y in max(0, best.y - 1)...min(ih - th, best.y + 1) {
                                for x in max(0, best.x - 1)...min(iw - tw, best.x + 1) {
                                    let s = score(x, y)
                                    if s > best.score { best = (s, x, y) }
                                }
                            }
                        }
                        return best.score > -2 ? best : nil
                    }
                }
            }
        }
        return result
    }
}
 
/// Finds the target in two passes (coarse, then precise) and remembers its on-screen size.
final class VisualMatcher: @unchecked Sendable {
    private let lock = NSLock()
    private var calibratedRel: Double?
    private var misses = 0
    private var lastSweep = Date.distantPast
    private var lastScore = 0.0
 
    private static let sweep: [Double] = [0.2, 0.27, 0.36, 0.48, 0.64, 0.85, 1.1, 1.5, 2.0]
    private static let acceptScore = 0.7
 
    func reset() {
        lock.lock()
        calibratedRel = nil
        misses = 0
        lastSweep = .distantPast
        lastScore = 0
        lock.unlock()
    }
 
    func find(template: CGImage, in screen: CGImage) -> MatchResult {
        lock.lock()
        let cached = calibratedRel
        let missCount = misses
        let sinceSweep = Date().timeIntervalSince(lastSweep)
        let previousScore = lastScore
        lock.unlock()
 
        // Trying every size is the expensive part, so it runs at most twice a second.
        let needsSweep = (cached == nil) || missCount >= 30
        if needsSweep && sinceSweep < 0.5 {
            return MatchResult(point: nil, score: previousScore, skipped: true)
        }
 
        let candidates: [Double]
        let work: Double
        if needsSweep {
            candidates = Self.sweep
            work = 14
        } else {
            candidates = [cached ?? 1.0] // known size: one cheap pass
            work = 16
        }
 
        // Pass 1: rough location (and size, when sweeping)
        var bestCoarse: (score: Double, rel: Double, x: Double, y: Double)?
        for rel in candidates {
            guard let c = TemplateMatcher.coarse(template: template, in: screen, rel: rel, work: work) else { continue }
            if c.score > (bestCoarse?.score ?? -1) {
                bestCoarse = (c.score, rel, c.x, c.y)
            }
            if c.score > 0.8 { break }
        }
 
        var result = MatchResult(point: nil, score: bestCoarse?.score ?? 0)
        var acceptedRel: Double?
 
        // Pass 2: precise position, with a little size tuning
        if let bc = bestCoarse, bc.score >= 0.4 {
            let tsw = Double(template.width) * bc.rel
            let tsh = Double(template.height) * bc.rel
            let margin = max(tsw, tsh) / 6 + 4
 
            var bestFine: (score: Double, rel: Double, x: Double, y: Double)?
            for f in [1.0, 1.09, 0.92, 0.85, 1.18] {
                let rel = bc.rel * f
                guard let r = TemplateMatcher.refine(template: template, in: screen, rel: rel,
                                                     cx: bc.x, cy: bc.y, margin: margin) else { continue }
                if r.score > (bestFine?.score ?? -1) {
                    bestFine = (r.score, rel, r.x, r.y)
                }
                if r.score > 0.85 { break }
            }
 
            if let bf = bestFine {
                result.score = bf.score
                if bf.score >= Self.acceptScore {
                    result.point = CGPoint(
                        x: bf.x / Double(screen.width),
                        y: 1.0 - bf.y / Double(screen.height) // flip to bottom-left origin
                    )
                    acceptedRel = bf.rel
                }
            }
        }
 
        lock.lock()
        if needsSweep { lastSweep = Date() }
        lastScore = result.score
        if let r = acceptedRel {
            calibratedRel = r
            misses = 0
        } else {
            misses = needsSweep ? 0 : misses + 1
        }
        lock.unlock()
 
        return result
    }
}
 
// MARK: - Model
 
@MainActor
final class MouseWarpModel: ObservableObject {
    @Published var targetText = "Continue"
    @Published var scanStatus = "Ready"
    @Published var isRunning = false
    @Published var lastFound = "Nothing scanned yet"
    @Published var trainingTargets: [String] = []
    @Published var selectedTrainingTarget = ""
    @Published var scanInterval = 0.0 // 0 = scan as fast as possible
    @Published var confidence = 0.85
    @Published var clickEnabled = false // off by default for safety
    @Published var screenshotName = "No screenshot loaded"
    @Published var lastPreview: NSImage?
    @Published var visualTemplate: CGImage?
    @Published var isSelectingVisualTarget = false
    @Published var visualTargetName = "No visual target selected"
    @Published var permissionsFulfilled = false
 
    private var scanTask: Task<Void, Never>?
    private var globalKeyMonitor: Any?
    private var localKeyMonitor: Any?
 
    private let matcher = VisualMatcher()
    private var cachedDisplay: SCDisplay?
    private var cachedFilter: SCContentFilter?
    private var lastClick = Date.distantPast
    private var lastClickPoint: CGPoint?
    private var scanStartedAt = CFAbsoluteTimeGetCurrent()
    private var avgScanMs = 0.0
    private let clickCooldown: TimeInterval = 0.1
 
    // MARK: - Permissions
    private func hasScreenRecordingPermission() -> Bool {
        return CGPreflightScreenCaptureAccess()
    }
 
    private func requestScreenRecordingPermissionIfNeeded() -> Bool {
        if CGPreflightScreenCaptureAccess() { return true }
        return CGRequestScreenCaptureAccess()
    }
 
    private func hasAccessibilityPermission() -> Bool {
        return AXIsProcessTrusted()
    }
 
    func checkAndReportPermissions(requestIfNeeded: Bool = false) {
        let screenOK = requestIfNeeded ? requestScreenRecordingPermissionIfNeeded() : hasScreenRecordingPermission()
        let axOK = hasAccessibilityPermission()
        permissionsFulfilled = (screenOK && axOK)
 
        switch (screenOK, axOK) {
        case (true, true):
            scanStatus = "Permissions OK."
        case (false, true):
            scanStatus = "Allow Screen Recording for MouseWarp in System Settings, then try again."
        case (true, false):
            scanStatus = "Allow Accessibility for MouseWarp in System Settings, then try again."
        case (false, false):
            scanStatus = "Allow Screen Recording and Accessibility for MouseWarp in System Settings, then try again."
        }
    }
 
    // MARK: - Settings Helpers
    func openScreenRecordingSettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture") {
            NSWorkspace.shared.open(url)
        }
    }
 
    func openAccessibilitySettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
    }
 
    func refreshPermissionStatus() {
        checkAndReportPermissions(requestIfNeeded: false)
    }
 
    func relaunchApp() {
        let task = Process()
        task.launchPath = "/usr/bin/open"
        task.arguments = ["-n", Bundle.main.bundlePath]
        do {
            try task.run()
            NSApplication.shared.terminate(nil)
        } catch {
            scanStatus = "Couldn't relaunch app. Please quit and reopen manually."
        }
    }
 
    // MARK: - Visual target
 
    /// `rect` is normalized (0...1) with a top-left origin, relative to the displayed image.
    func saveVisualTarget(rect: CGRect) {
        guard let preview = lastPreview,
              let image = preview.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            scanStatus = "No screenshot available."
            return
        }
 
        let cropRect = CGRect(
            x: rect.minX * CGFloat(image.width),
            y: rect.minY * CGFloat(image.height),
            width: rect.width * CGFloat(image.width),
            height: rect.height * CGFloat(image.height)
        ).integral
 
        guard cropRect.width > 10,
              cropRect.height > 10,
              let cropped = image.cropping(to: cropRect) else {
            scanStatus = "Invalid selection."
            return
        }
 
        visualTemplate = cropped
        matcher.reset()
        targetText = "" // switch to visual-only mode
        visualTargetName = "Visual target saved"
        scanStatus = "Visual target saved. Press Start watching."
    }
 
    // MARK: - Init / hotkey
 
    init() {
        installHotKey()
        checkAndReportPermissions(requestIfNeeded: false)
    }
 
    private func installHotKey() {
        let matchesHotKey: (NSEvent) -> Bool = { event in
            let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
            return event.keyCode == 46 && flags.contains([.command, .shift])
        }
 
        globalKeyMonitor = NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard matchesHotKey(event) else { return }
            Task { @MainActor in
                self?.toggleWatching()
            }
        }
 
        localKeyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard matchesHotKey(event) else { return event }
            Task { @MainActor in
                self?.toggleWatching()
            }
            return nil
        }
    }
 
    func toggleWatching() {
        if isRunning { stop() } else { start() }
    }
 
    // MARK: - Screenshot training
 
    func chooseTrainingScreenshot() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.png, .jpeg, .heic, .tiff]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.begin { [weak self] response in
            guard response == .OK, let url = panel.url else { return }
            Task { @MainActor in
                self?.loadTrainingScreenshot(url)
            }
        }
    }
 
    func loadTrainingScreenshot(_ url: URL) {
        checkAndReportPermissions(requestIfNeeded: false)
 
        guard let data = try? Data(contentsOf: url),
              let image = NSImage(data: data) else {
            scanStatus = "Couldn't open that image."
            return
        }
 
        screenshotName = url.lastPathComponent
        lastPreview = image
        visualTemplate = nil
        visualTargetName = "No visual target selected"
        scanStatus = "Screenshot loaded. Select the button you want to find."
 
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) {
            self.isSelectingVisualTarget = true
        }
    }
 
    // MARK: - Start / stop
 
    func start() {
        let hasTextTarget = !targetText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let hasVisualTarget = visualTemplate != nil
 
        guard hasTextTarget || hasVisualTarget else {
            scanStatus = "Enter a text label or select a visual target."
            return
        }
        let screenOK = requestScreenRecordingPermissionIfNeeded()
        let axOK = hasAccessibilityPermission()
        guard screenOK && axOK else {
            switch (screenOK, axOK) {
            case (false, true):
                scanStatus = "Allow Screen Recording for MouseWarp in System Settings, then try again."
            case (true, false):
                scanStatus = "Allow Accessibility for MouseWarp in System Settings, then try again."
            default:
                scanStatus = "Allow Screen Recording and Accessibility for MouseWarp in System Settings, then try again."
            }
            refreshPermissionStatus()
            return
        }
        permissionsFulfilled = true
        cachedDisplay = nil
        cachedFilter = nil
        lastClickPoint = nil
        matcher.reset()
        isRunning = true
        scanStatus = hasTextTarget ? "Watching for “\(targetText)”…" : "Watching for visual target…"
        startLoop()
    }
 
    func stop() {
        scanTask?.cancel()
        scanTask = nil
        isRunning = false
        scanStatus = "Stopped."
    }
 
    /// Back-to-back scanning: the next scan starts the moment the last one finishes.
    private func startLoop() {
        scanTask?.cancel()
        scanTask = Task { @MainActor [weak self] in
            while true {
                guard let self, !Task.isCancelled, self.isRunning else { return }
                await self.scanStep()
                let delay = self.scanInterval
                if delay > 0 {
                    try? await Task.sleep(nanoseconds: UInt64(delay * 1_000_000_000))
                } else {
                    await Task.yield()
                }
            }
        }
    }
 
    // MARK: - Capture
 
    /// `maxWidth` limits the capture width in pixels (smaller = faster). nil = full Retina resolution.
    private func captureMainDisplayImage(maxWidth: Int?) async throws -> CGImage {
        if cachedDisplay == nil || cachedFilter == nil {
            let content = try await SCShareableContent.excludingDesktopWindows(
                false,
                onScreenWindowsOnly: true
            )
            guard let display = content.displays.first(where: {
                $0.displayID == CGMainDisplayID()
            }) else {
                throw NSError(
                    domain: "MouseWarp",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "No main display found."]
                )
            }
            cachedDisplay = display
            cachedFilter = SCContentFilter(display: display, excludingWindows: [])
        }
 
        guard let display = cachedDisplay, let filter = cachedFilter else {
            throw NSError(
                domain: "MouseWarp",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Display not ready."]
            )
        }
 
        let scale = NSScreen.main?.backingScaleFactor ?? 2
        var pixelW = CGFloat(display.width) * scale
        var pixelH = CGFloat(display.height) * scale
        if let maxWidth, pixelW > CGFloat(maxWidth) {
            let down = CGFloat(maxWidth) / pixelW
            pixelW *= down
            pixelH *= down
        }
 
        let configuration = SCStreamConfiguration()
        configuration.width = max(1, Int(pixelW))
        configuration.height = max(1, Int(pixelH))
        configuration.capturesAudio = false
        configuration.showsCursor = false
 
        return try await SCScreenshotManager.captureImage(
            contentFilter: filter,
            configuration: configuration
        )
    }
 
    // MARK: - Scanning
 
    private func report(status: String? = nil, found: String? = nil) {
        // Only publish real changes so SwiftUI isn't re-rendered on every scan.
        if let status, scanStatus != status { scanStatus = status }
        if let found, lastFound != found { lastFound = found }
    }
 
    private func scanStep() async {
        let wanted = targetText
        let hasTextTarget = !wanted.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let template = visualTemplate
        guard hasTextTarget || template != nil else { return }
 
        let visualOnly = (template != nil) && !hasTextTarget
        let minConfidence = Float(confidence)
        scanStartedAt = CFAbsoluteTimeGetCurrent()
 
        do {
            // Visual-only mode doesn't need full resolution; text OCR does.
            let image = try await captureMainDisplayImage(maxWidth: visualOnly ? 1280 : nil)
            guard isRunning else { return }
 
            if visualOnly, let template {
                await handleVisual(image: image, template: template)
                return
            }
 
            let lines = await recognize(in: image)
            guard isRunning else { return }
 
            if let match = lines.first(where: {
                $0.text.localizedCaseInsensitiveContains(wanted) &&
                $0.confidence >= minConfidence
            }) {
                report(found: "Found “\(match.text)”")
                if clickEnabled {
                    if await clickIfAllowed(at: match.center) {
                        report(status: "Clicked “\(match.text)”.")
                    }
                } else {
                    report(status: "Found “\(match.text)”. Auto-click is off.")
                }
                return
            }
 
            if let template {
                await handleVisual(image: image, template: template)
                return
            }
 
            report(status: "Looking for “\(wanted)”…", found: "“\(wanted)” not visible")
        } catch {
            report(status: "Couldn't capture display: \(error.localizedDescription)")
            cachedDisplay = nil
            cachedFilter = nil
            try? await Task.sleep(nanoseconds: 500_000_000)
        }
    }
 
    private func handleVisual(image: CGImage, template: CGImage) async {
        let img = UncheckedBox(value: image)
        let tpl = UncheckedBox(value: template)
        let m = matcher
        let result = await Task.detached(priority: .userInitiated) { () -> MatchResult in
            m.find(template: tpl.value, in: img.value)
        }.value
 
        guard isRunning else { return }
 
        // The size sweep was postponed: throttle capturing instead of spinning.
        if result.skipped {
            report(status: "Looking for visual target…", found: "Calibrating size…")
            try? await Task.sleep(nanoseconds: 100_000_000)
            return
        }
 
        // Track how long capture + matching takes (clicks excluded).
        let ms = (CFAbsoluteTimeGetCurrent() - scanStartedAt) * 1000
        avgScanMs = (avgScanMs == 0) ? ms : (avgScanMs * 0.9 + ms * 0.1)
        let rounded = Int((avgScanMs / 10).rounded()) * 10
        let speed = "~\(rounded) ms/scan"
 
        if let p = result.point {
            let s = String(format: "%.2f", result.score)
            report(found: "Found visual target (match \(s), \(speed))")
            if clickEnabled {
                if await clickIfAllowed(at: p) {
                    report(status: "Clicked visual target.")
                }
            } else {
                report(status: "Found visual target. Auto-click is off.")
            }
        } else {
            let s = String(format: "%.1f", result.score)
            report(status: "Looking for visual target…",
                   found: "Visual target not visible (best match \(s), \(speed))")
        }
    }
 
    private func recognize(in image: CGImage) async -> [RecognizedLine] {
        let box = UncheckedBox(value: image)
        return await Task.detached(priority: .userInitiated) { () -> [RecognizedLine] in
            let request = VNRecognizeTextRequest()
            request.recognitionLevel = .accurate
            request.usesLanguageCorrection = false
            do {
                try VNImageRequestHandler(cgImage: box.value).perform([request])
                return (request.results ?? []).compactMap { item -> RecognizedLine? in
                    guard let candidate = item.topCandidates(1).first else { return nil }
                    let b = item.boundingBox
                    return RecognizedLine(
                        text: candidate.string,
                        confidence: candidate.confidence,
                        center: CGPoint(x: b.midX, y: b.midY)
                    )
                }
            } catch {
                return []
            }
        }.value
    }
 
    // MARK: - Clicking
 
    /// Returns true if a click was actually performed.
    /// Skips a click if one just happened, or if the match is the spot we just clicked
    /// (the screen capture can lag a moment behind, so the old target may still appear).
    private func clickIfAllowed(at point: CGPoint) async -> Bool {
        let now = Date()
        guard now.timeIntervalSince(lastClick) >= clickCooldown else { return false }
        if let last = lastClickPoint,
           now.timeIntervalSince(lastClick) < 0.45,
           hypot(point.x - last.x, point.y - last.y) < 0.03 {
            return false
        }
 
        lastClickPoint = point
        lastClick = now
        await performClick(atVisionPoint: point)
        lastClick = Date()
 
        // Give the page a moment to react before the next capture.
        try? await Task.sleep(nanoseconds: 70_000_000)
        return true
    }
 
    private func postMouse(_ type: CGEventType, at location: CGPoint, source: CGEventSource?) {
        guard let event = CGEvent(mouseEventSource: source, mouseType: type,
                                  mouseCursorPosition: location, mouseButton: .left) else { return }
        if type == .leftMouseDown || type == .leftMouseUp {
            event.setIntegerValueField(.mouseEventClickState, value: 1)
        }
        event.post(tap: .cghidEventTap)
    }
 
    /// `point` is normalized with a bottom-left origin (Vision convention).
    /// Moves the cursor first, lets the app see the move, then presses and releases.
    private func performClick(atVisionPoint point: CGPoint) async {
        let bounds = CGDisplayBounds(CGMainDisplayID())
        let location = CGPoint(
            x: bounds.minX + point.x * bounds.width,
            y: bounds.minY + (1 - point.y) * bounds.height
        )
        let source = CGEventSource(stateID: .hidSystemState)
 
        _ = CGWarpMouseCursorPosition(location)
        postMouse(.mouseMoved, at: location, source: source)
        try? await Task.sleep(nanoseconds: 15_000_000)
 
        postMouse(.leftMouseDown, at: location, source: source)
        try? await Task.sleep(nanoseconds: 25_000_000)
        postMouse(.leftMouseUp, at: location, source: source)
    }
}
 
// MARK: - Main View
 
struct ContentView: View {
    @StateObject private var model = MouseWarpModel()
 
    var body: some View {
        VStack(spacing: 18) {
            HStack(spacing: 12) {
                Image(systemName: "scope").font(.system(size: 34, weight: .bold)).foregroundStyle(.cyan)
                VStack(alignment: .leading, spacing: 2) {
                    Text("MouseWarp").font(.system(size: 28, weight: .bold, design: .rounded))
                    Text("Find it. Aim. Click.").foregroundStyle(.secondary)
                }
                Spacer()
                Circle().fill(model.isRunning ? .green : .gray).frame(width: 10, height: 10)
                Text(model.isRunning ? "WATCHING" : "IDLE")
                    .font(.caption.weight(.bold)).foregroundStyle(.secondary)
            }
 
            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    Label("What should I look for?", systemImage: "text.viewfinder")
                        .font(.headline)
                    TextField("Button label, e.g. Continue (leave empty for visual target)", text: $model.targetText)
                        .textFieldStyle(.roundedBorder)
                    HStack {
                        Button {
                            model.chooseTrainingScreenshot()
                        } label: {
                            Label("Train from screenshot…", systemImage: "photo")
                        }
                        Spacer()
                        Text(model.screenshotName).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                    }
                    if !model.trainingTargets.isEmpty {
                        HStack {
                            Text("Text found in screenshot:")
                                .font(.caption).foregroundStyle(.secondary)
                            Picker("Training target", selection: $model.selectedTrainingTarget) {
                                ForEach(model.trainingTargets, id: \.self) { Text($0).tag($0) }
                            }
                            .labelsHidden()
                            .onChange(of: model.selectedTrainingTarget) { value in
                                model.targetText = value
                            }
                        }
                    }
                    Text("Load an example screenshot, then drag a box around the button or icon you want to find on screen. Center the box on the target with equal margin on every side.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                .padding(6)
            }
 
            GroupBox {
                VStack(alignment: .leading, spacing: 14) {
                    Toggle("Automatically click when found", isOn: $model.clickEnabled)
                    HStack {
                        Text("Scan delay")
                        Slider(value: $model.scanInterval, in: 0...2, step: 0.05)
                        Text(model.scanInterval == 0 ? "Max" : "\(model.scanInterval, specifier: "%.2f")s")
                            .monospacedDigit().frame(width: 48)
                    }
                    HStack {
                        Text("Text confidence")
                        Slider(value: $model.confidence, in: 0.3...0.95, step: 0.05)
                        Text("\(Int(model.confidence * 100))%")
                            .monospacedDigit().frame(width: 48)
                    }
                    Text("For safety, auto-click is off by default. The app only targets the label or visual target you specify.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                .padding(6)
            }
 
            if !model.permissionsFulfilled {
                GroupBox {
                    VStack(alignment: .leading, spacing: 10) {
                        Label("Permissions", systemImage: "lock.shield")
                            .font(.headline)
 
                        HStack(spacing: 12) {
                            Circle()
                                .fill(AXIsProcessTrusted() ? Color.green : Color.red)
                                .frame(width: 10, height: 10)
                            Text(AXIsProcessTrusted() ? "Accessibility: Granted" : "Accessibility: Missing")
                            Spacer()
                            Button("Open Settings") {
                                model.openAccessibilitySettings()
                            }
                        }
 
                        HStack(spacing: 12) {
                            Circle()
                                .fill(CGPreflightScreenCaptureAccess() ? Color.green : Color.red)
                                .frame(width: 10, height: 10)
                            Text(CGPreflightScreenCaptureAccess() ? "Screen Recording: Granted" : "Screen Recording: Missing")
                            Spacer()
                            Button(CGPreflightScreenCaptureAccess() ? "Open Settings" : "Request Access") {
                                if CGPreflightScreenCaptureAccess() {
                                    model.openScreenRecordingSettings()
                                } else {
                                    model.checkAndReportPermissions(requestIfNeeded: true)
                                    model.refreshPermissionStatus()
                                }
                            }
                        }
 
                        HStack {
                            Button("Refresh") {
                                model.refreshPermissionStatus()
                            }
                            Spacer()
                            Button("Relaunch App") {
                                model.relaunchApp()
                            }
                        }
 
                        Text("If you change permissions in System Settings, you may need to quit and relaunch the app for changes to take effect.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(6)
                }
            }
 
            VStack(alignment: .leading, spacing: 7) {
                Label("Activity", systemImage: "waveform.path")
                    .font(.headline)
                Text(model.scanStatus).font(.callout)
                Text(model.lastFound).font(.caption).foregroundStyle(.secondary)
                    .lineLimit(2)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(14)
            .background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 12))
 
            HStack {
                Button {
                    model.stop()
                } label: {
                    Label("Stop", systemImage: "stop.fill")
                }
                .keyboardShortcut(.escape, modifiers: [])
                .disabled(!model.isRunning)
 
                Spacer()
 
                Button {
                    model.isRunning ? model.stop() : model.start()
                } label: {
                    Label(model.isRunning ? "Pause watching" : "Start watching",
                          systemImage: model.isRunning ? "pause.fill" : "play.fill")
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
                .disabled(model.isRunning)
            }
 
            Text("⌘ + ⇧ + M  Start / Stop  •  Escape  Emergency Stop")
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text("Screenshots never leave your Mac and are processed locally. Permissions are only requested when needed.")
                .font(.caption2).foregroundStyle(.tertiary)
            Text(model.visualTargetName)
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(22)
        .background(Color(nsColor: .windowBackgroundColor))
        .sheet(isPresented: $model.isSelectingVisualTarget) {
            if let image = model.lastPreview {
                VisualTargetSelector(image: image) { rect in
                    DispatchQueue.main.async {
                        model.saveVisualTarget(rect: rect)
                    }
                }
            }
        }
        .onAppear {
            model.refreshPermissionStatus()
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            model.refreshPermissionStatus()
        }
        .onDisappear {
            model.stop()
        }
    }
}
 
// MARK: - Visual Target Selector
 
struct VisualTargetSelector: View {
    let image: NSImage
    let onSave: (CGRect) -> Void
 
    @Environment(\.dismiss) private var dismiss
    @State private var selection: CGRect?
    @State private var displayFrame: CGRect = .zero
 
    private func fit(_ size: CGSize) -> CGRect {
        let s = min(size.width / image.size.width, size.height / image.size.height)
        let w = image.size.width * s
        let h = image.size.height * s
        return CGRect(x: (size.width - w) / 2, y: (size.height - h) / 2, width: w, height: h)
    }
 
    var body: some View {
        VStack(spacing: 12) {
            Text("Select your visual target").font(.title2.bold())
            Text("Drag a rectangle around the button.").foregroundStyle(.secondary)
 
            GeometryReader { geo in
                let frame = fit(geo.size)
 
                ZStack {
                    Image(nsImage: image)
                        .resizable()
                        .frame(width: frame.width, height: frame.height)
                        .position(x: frame.midX, y: frame.midY)
 
                    if let s = selection {
                        Rectangle()
                            .fill(.cyan.opacity(0.2))
                            .overlay { Rectangle().stroke(.cyan, lineWidth: 2) }
                            .frame(width: s.width, height: s.height)
                            .position(x: s.midX, y: s.midY)
                    }
                }
                .frame(width: geo.size.width, height: geo.size.height)
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { value in
                            func clamp(_ p: CGPoint) -> CGPoint {
                                CGPoint(x: min(max(p.x, frame.minX), frame.maxX),
                                        y: min(max(p.y, frame.minY), frame.maxY))
                            }
                            let a = clamp(value.startLocation)
                            let b = clamp(value.location)
                            displayFrame = frame
                            selection = CGRect(x: min(a.x, b.x), y: min(a.y, b.y),
                                               width: abs(a.x - b.x), height: abs(a.y - b.y))
                        }
                )
            }
            .frame(minHeight: 300)
 
            HStack {
                Button("Cancel") { dismiss() }
                Spacer()
                Button("Save visual target") {
                    guard let s = selection, displayFrame.width > 0 else { return }
                    onSave(CGRect(x: (s.minX - displayFrame.minX) / displayFrame.width,
                                  y: (s.minY - displayFrame.minY) / displayFrame.height,
                                  width: s.width / displayFrame.width,
                                  height: s.height / displayFrame.height))
                    dismiss()
                }
                .buttonStyle(.borderedProminent)
                .disabled((selection?.width ?? 0) < 4 || (selection?.height ?? 0) < 4)
            }
        }
        .padding()
        .frame(minWidth: 550, minHeight: 450)
    }
}
 
