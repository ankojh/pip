// Local Apple Vision OCR text-box collector (M4·1).
//
// Runs the on-device `VNRecognizeTextRequest` against one captured image and
// returns recognized text observations whose normalized vision boxes are
// converted into top-left-origin desktop-point rectangles using the capture
// origin and Retina backing scale. No network call is made and no permission is
// requested; unsupported platforms or missing images produce an explicit
// unavailable payload with `TrustLabel.untrustedScreen`.

import CoreGraphics
import Foundation
import PipSchema

#if canImport(Vision)
import Vision
#endif

public struct OCRCoordinateMapper: Equatable, Sendable {
    /// CoreGraphics global desktop origin (top-left, y down) of the capture.
    public let originDesktopPoints: ChannelPoint
    /// Native pixels per desktop point for the captured display/window.
    public let backingScale: Double

    public init(originDesktopPoints: ChannelPoint, backingScale: Double) {
        self.originDesktopPoints = originDesktopPoints
        self.backingScale = backingScale
    }
}

public struct VisionOCRConfiguration: Equatable, Sendable {
    public let recognitionLevel: RecognitionLevel
    public let usesLanguageCorrection: Bool
    public let minimumConfidence: Float
    public let maximumObservations: Int
    public let recognitionLanguages: [String]

    public enum RecognitionLevel: String, Codable, Sendable {
        case accurate
        case fast
    }

    public init(
        recognitionLevel: RecognitionLevel = .accurate,
        usesLanguageCorrection: Bool = false,
        minimumConfidence: Float = 0.2,
        maximumObservations: Int = 512,
        recognitionLanguages: [String] = []
    ) {
        self.recognitionLevel = recognitionLevel
        self.usesLanguageCorrection = usesLanguageCorrection
        self.minimumConfidence = minimumConfidence
        self.maximumObservations = max(1, maximumObservations)
        self.recognitionLanguages = recognitionLanguages
    }
}

public final class VisionOCRCollector {
    /// OCR text is screen-derived data, always tagged `TrustLabel.untrustedScreen`.
    public static let payloadTrustLabel: TrustLabel = TrustLabel.untrustedScreen

    private let configuration: VisionOCRConfiguration
    private let clock: () -> Int

    public init(
        configuration: VisionOCRConfiguration = VisionOCRConfiguration(),
        clock: @escaping () -> Int = VisionOCRCollector.monotonicMS
    ) {
        self.configuration = configuration
        self.clock = clock
    }

    public static func monotonicMS() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }

    /// Collect local OCR text boxes. Never prompts and never touches the network.
    public func collect(
        image: CGImage?,
        mapper: OCRCoordinateMapper,
        geometryEpoch: GeometryEpoch,
        maxChannelAgeMs: Int,
        nowMonotonicMs: Int? = nil
    ) -> PerceptionChannelPayload {
        let capturedAt = nowMonotonicMs ?? clock()
        guard let image else {
            return PerceptionChannelPayload.unavailable(
                channel: .ocr,
                capturedAtMonotonicMs: capturedAt,
                geometryEpoch: geometryEpoch,
                maxChannelAgeMs: maxChannelAgeMs,
                reason: .missing
            )
        }
        guard mapper.backingScale > 0, mapper.backingScale <= 8 else {
            return PerceptionChannelPayload.unavailable(
                channel: .ocr,
                capturedAtMonotonicMs: capturedAt,
                geometryEpoch: geometryEpoch,
                maxChannelAgeMs: maxChannelAgeMs,
                reason: .error
            )
        }

        #if canImport(Vision)
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = configuration.recognitionLevel == .fast ? .fast : .accurate
        request.usesLanguageCorrection = configuration.usesLanguageCorrection
        if !configuration.recognitionLanguages.isEmpty {
            request.recognitionLanguages = configuration.recognitionLanguages
        }
        let handler = VNImageRequestHandler(cgImage: image, options: [:])
        do {
            try handler.perform([request])
        } catch {
            return PerceptionChannelPayload.unavailable(
                channel: .ocr,
                capturedAtMonotonicMs: capturedAt,
                geometryEpoch: geometryEpoch,
                maxChannelAgeMs: maxChannelAgeMs,
                reason: .error
            )
        }
        let observations = request.results ?? []
        let width = Double(image.width)
        let height = Double(image.height)
        var elements: [ChannelElement] = []
        for observation in observations {
            if elements.count >= configuration.maximumObservations { break }
            guard let candidate = observation.topCandidates(1).first else { continue }
            guard candidate.confidence >= configuration.minimumConfidence else { continue }
            let text = candidate.string.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { continue }
            let box = observation.boundingBox
            // Vision boxes are normalized with a bottom-left origin; convert to
            // top-left capture pixels, then to desktop points via the capture mapper.
            let minXPx = Double(box.minX) * width
            let maxYPx = (1.0 - Double(box.maxY)) * height
            let rect = ChannelRect(
                x: mapper.originDesktopPoints.x + minXPx / mapper.backingScale,
                y: mapper.originDesktopPoints.y + maxYPx / mapper.backingScale,
                width: Double(box.width) * width / mapper.backingScale,
                height: Double(box.height) * height / mapper.backingScale
            )
            guard rect.isValid else { continue }
            elements.append(
                ChannelElement(
                    elementId: "ocr-\(elements.count + 1)",
                    channel: .ocr,
                    role: "text",
                    label: text,
                    boundsDesktopPoints: rect,
                    confidence: Double(candidate.confidence)
                )
            )
        }
        return PerceptionChannelPayload.fresh(
            channel: .ocr,
            capturedAtMonotonicMs: capturedAt,
            geometryEpoch: geometryEpoch,
            maxChannelAgeMs: maxChannelAgeMs,
            elements: elements
        )
        #else
        return PerceptionChannelPayload.unavailable(
            channel: .ocr,
            capturedAtMonotonicMs: capturedAt,
            geometryEpoch: geometryEpoch,
            maxChannelAgeMs: maxChannelAgeMs,
            reason: .unsupported
        )
        #endif
    }
}
