// Sensitive-region masking for M3·1.
//
// Protection happens inside the native capture boundary: user-excluded regions and
// detected secure/password fields are filled with solid opaque black in the RGBA
// buffer before a frame is returned to the operator, hashed, or written anywhere.
//
// AX honesty:
//
// * `SensitiveMaskPolicy` never calls an AX permission API and never prompts.
//   `AccessibilityAvailability` is supplied by the caller.
// * With AX unavailable, automatic secure-field detection is explicitly degraded.
//   Capture still works for ordinary screens, because pixels are the universal
//   baseline. If macOS reports secure input (`IsSecureEventInputEnabled`) and Pip
//   cannot locate the secure field (or AX is unavailable), capture pauses instead of
//   returning an unprotected frame.
// * `PipAXSecureTextFieldLocator` is a bounded, read-only scan for `AXSecureTextField`
//   elements in the frontmost window. It is only consulted when AX is authorized.

import CoreGraphics
import Foundation

#if canImport(ApplicationServices)
import ApplicationServices
#if canImport(AppKit)
import AppKit
#endif
#endif

#if canImport(Carbon)
import Carbon
#endif

public enum AccessibilityAvailability: String, Codable, CaseIterable {
    case authorized
    case denied
    case notDetermined = "not_determined"
    case unavailable

    public var isAuthorized: Bool {
        self == .authorized
    }
}

public enum SensitiveRegionSource: String, Codable, CaseIterable {
    case userExcludedRegion = "user_excluded_region"
    case secureTextField = "secure_text_field"
    case secureEventInput = "secure_event_input"
}

public struct SensitiveRegionMask: Codable, Equatable {
    public let source: SensitiveRegionSource
    /// Whole-pixel rect in capture coordinates, expanded outward and clipped.
    public let rectNativePx: CGRect
    public let windowId: String?
    public let note: String

    public init(
        source: SensitiveRegionSource,
        rectNativePx: CGRect,
        windowId: String?,
        note: String
    ) {
        self.source = source
        self.rectNativePx = rectNativePx
        self.windowId = windowId
        self.note = note
    }

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case source
        case rectNativePx = "rect_native_px"
        case windowId = "window_id"
        case note
    }
}

public struct SensitiveFieldObservation: Equatable {
    public let role: String
    /// AX frame in CoreGraphics global desktop points (top-left origin).
    public let rectGlobalPt: CGRect
    public let windowId: String?

    public init(role: String, rectGlobalPt: CGRect, windowId: String? = nil) {
        self.role = role
        self.rectGlobalPt = rectGlobalPt
        self.windowId = windowId
    }

    public var isSecureTextField: Bool {
        role == SensitiveRegionPolicy.secureTextFieldRole
    }
}

public enum SensitiveRegionPolicy {
    public static let maskVersion = "mask-v1"
    public static let secureTextFieldRole = "AXSecureTextField"
    public static let maskPixel = PipRGBAPixel.opaqueBlack
    public static let boundaryNote =
        "solid opaque masks are applied before captured pixels leave the native boundary"
}

public struct SensitiveMaskRequest: Equatable {
    public let captureOriginGlobalPt: CGPoint
    public let backingScale: CGFloat
    /// Pixel dimensions of the cropped capture image.
    public let captureSizePx: CGSize
    public let accessibility: AccessibilityAvailability
    public let secureEventInputActive: Bool
    public let secureFields: [SensitiveFieldObservation]
    /// User-chosen exclusions in CoreGraphics global desktop points.
    public let userExcludedGlobalPt: [CGRect]

    public init(
        captureOriginGlobalPt: CGPoint,
        backingScale: CGFloat,
        captureSizePx: CGSize,
        accessibility: AccessibilityAvailability,
        secureEventInputActive: Bool,
        secureFields: [SensitiveFieldObservation] = [],
        userExcludedGlobalPt: [CGRect] = []
    ) {
        self.captureOriginGlobalPt = captureOriginGlobalPt
        self.backingScale = backingScale
        self.captureSizePx = captureSizePx
        self.accessibility = accessibility
        self.secureEventInputActive = secureEventInputActive
        self.secureFields = secureFields
        self.userExcludedGlobalPt = userExcludedGlobalPt
    }

    public var captureBoundsGlobalPt: CGRect {
        guard backingScale > 0 else { return .zero }
        return CGRect(
            origin: captureOriginGlobalPt,
            size: CGSize(
                width: captureSizePx.width / backingScale,
                height: captureSizePx.height / backingScale
            )
        )
    }
}

public enum SensitiveMaskPauseCode: String, Codable, CaseIterable {
    case secureInputWithoutLocatableField = "secure_input_without_locatable_field"
    case invalidCaptureGeometry = "invalid_capture_geometry"
}

public struct SensitiveMaskPause: Equatable {
    public let code: SensitiveMaskPauseCode
    public let message: String
    public let guidance: String

    public init(code: SensitiveMaskPauseCode, message: String, guidance: String) {
        self.code = code
        self.message = message
        self.guidance = guidance
    }
}

public struct SensitiveMaskPlan: Equatable {
    public let maskVersion: String
    public let regions: [SensitiveRegionMask]
    public let maskPlanHash: String
    public let accessibility: AccessibilityAvailability
    public let secureInputActive: Bool
    public let degradedSecureFieldDetection: Bool
    public let explanation: String

    public var maskedPixelRects: [CGRect] {
        regions.map(\.rectNativePx)
    }
}

public enum SensitiveMaskDecision: Equatable {
    case mask(SensitiveMaskPlan)
    case pauseCapture(SensitiveMaskPause)
}

public enum SensitiveMaskPolicy {
    public static func decide(_ request: SensitiveMaskRequest) -> SensitiveMaskDecision {
        guard request.backingScale > 0, request.backingScale <= 8,
              request.captureSizePx.width > 0, request.captureSizePx.height > 0 else {
            return .pauseCapture(
                SensitiveMaskPause(
                    code: .invalidCaptureGeometry,
                    message: "capture geometry is invalid, so sensitive regions cannot be masked reliably",
                    guidance: "Retry with a valid display/window geometry. No frame was returned."
                )
            )
        }

        var regions: [SensitiveRegionMask] = []
        for rect in request.userExcludedGlobalPt {
            guard let pixelRect = pixelRect(globalRect: rect, request: request) else { continue }
            regions.append(
                SensitiveRegionMask(
                    source: .userExcludedRegion,
                    rectNativePx: pixelRect,
                    windowId: nil,
                    note: "user-excluded region"
                )
            )
        }

        let captureBounds = request.captureBoundsGlobalPt
        let secureFields: [SensitiveFieldObservation]
        if request.accessibility.isAuthorized {
            secureFields = request.secureFields.filter {
                $0.isSecureTextField && captureBounds.intersects($0.rectGlobalPt)
            }
        } else {
            secureFields = []
        }

        var secureMaskCount = 0

        if request.secureEventInputActive {
            guard request.accessibility.isAuthorized else {
                return .pauseCapture(
                    SensitiveMaskPause(
                        code: .secureInputWithoutLocatableField,
                        message:
                            "Secure input is active and Accessibility is not authorized. Pip does not "
                            + "request Accessibility implicitly, so it cannot locate the secure field to mask it.",
                        guidance: serviceGuidance
                    )
                )
            }
            for field in secureFields {
                guard let pixelRect = pixelRect(globalRect: field.rectGlobalPt, request: request) else {
                    continue
                }
                regions.append(
                    SensitiveRegionMask(
                        source: .secureTextField,
                        rectNativePx: pixelRect,
                        windowId: field.windowId,
                        note: "detected AXSecureTextField while secure input is active"
                    )
                )
                secureMaskCount += 1
            }
            guard secureMaskCount > 0 else {
                return .pauseCapture(
                    SensitiveMaskPause(
                        code: .secureInputWithoutLocatableField,
                        message:
                            "Secure input is active but no AXSecureTextField was found inside this capture. "
                            + "Pip cannot prove the secret field is masked.",
                        guidance: serviceGuidance
                    )
                )
            }
        } else if request.accessibility.isAuthorized {
            // Defensive masking even when secure input is not currently reported.
            for field in secureFields {
                guard let pixelRect = pixelRect(globalRect: field.rectGlobalPt, request: request) else {
                    continue
                }
                regions.append(
                    SensitiveRegionMask(
                        source: .secureTextField,
                        rectNativePx: pixelRect,
                        windowId: field.windowId,
                        note: "detected AXSecureTextField"
                    )
                )
                secureMaskCount += 1
            }
        }

        regions.sort {
            if $0.rectNativePx.minY != $1.rectNativePx.minY {
                return $0.rectNativePx.minY < $1.rectNativePx.minY
            }
            if $0.rectNativePx.minX != $1.rectNativePx.minX {
                return $0.rectNativePx.minX < $1.rectNativePx.minX
            }
            return $0.source.rawValue < $1.source.rawValue
        }

        let degraded = !request.accessibility.isAuthorized
        let explanation: String
        if degraded {
            explanation =
                "Accessibility is not authorized; automatic secure-field detection is degraded. "
                + "User-excluded regions are masked and capture pauses if secure input becomes active. "
                + "Pip never requests Accessibility implicitly."
        } else if request.secureEventInputActive {
            explanation =
                "Accessibility is authorized and secure input is active; every located AXSecureTextField "
                + "inside this capture is masked."
        } else {
            explanation =
                "Accessibility is authorized; user-excluded regions and any located secure fields are masked."
        }

        return .mask(
            SensitiveMaskPlan(
                maskVersion: SensitiveRegionPolicy.maskVersion,
                regions: regions,
                maskPlanHash: planHash(regions),
                accessibility: request.accessibility,
                secureInputActive: request.secureEventInputActive,
                degradedSecureFieldDetection: degraded,
                explanation: explanation
            )
        )
    }

    private static let serviceGuidance =
        "Do not type secrets while capture is paused. Accessibility is a separate, optional permission; "
        + "Pip never asks for it automatically."

    private static func pixelRect(
        globalRect: CGRect,
        request: SensitiveMaskRequest
    ) -> CGRect? {
        let native = CGRect(
            x: (globalRect.minX - request.captureOriginGlobalPt.x) * request.backingScale,
            y: (globalRect.minY - request.captureOriginGlobalPt.y) * request.backingScale,
            width: globalRect.width * request.backingScale,
            height: globalRect.height * request.backingScale
        )
        return PipPixelRegionMath.integralRect(
            native,
            clippedTo: CGRect(origin: .zero, size: request.captureSizePx)
        )
    }

    private static func planHash(_ regions: [SensitiveRegionMask]) -> String {
        let descriptors = regions
            .map { region in
                let rect = region.rectNativePx
                return "\(region.source.rawValue):\(rect.minX),\(rect.minY),"
                    + "\(rect.width),\(rect.height):\(region.windowId ?? "-")"
            }
            .sorted()
        return PipDigest.sha256Hex([SensitiveRegionPolicy.maskVersion] + descriptors)
    }
}

// MARK: - Applying masks

public struct MaskedCapture {
    public let image: CGImage
    public let raster: PipRGBAImage
    public let maskVersion: String
    public let maskPlanHash: String
    public let maskedRegions: [SensitiveRegionMask]
    public let maskedPixelCount: Int
}

public enum SensitiveRegionMasker {
    /// Apply the plan to the captured pixels. A failure to build the masked image is
    /// thrown; an unmasked frame is never returned as a fallback.
    public static func apply(
        plan: SensitiveMaskPlan,
        to image: CGImage
    ) throws -> MaskedCapture {
        var raster = try PipRGBAImage.from(image: image)
        let rects = plan.maskedPixelRects
        for rect in rects {
            raster.fill(rect: rect, with: SensitiveRegionPolicy.maskPixel)
        }
        let area = PipPixelRegionMath.pixelArea(of: rects, clippedTo: raster.bounds)
        return MaskedCapture(
            image: try raster.makeCGImage(),
            raster: raster,
            maskVersion: plan.maskVersion,
            maskPlanHash: plan.maskPlanHash,
            maskedRegions: plan.regions,
            maskedPixelCount: area
        )
    }
}

// MARK: - Secure input and AX seams

public protocol SecureEventInputProbing {
    func isSecureEventInputEnabled() -> Bool
}

public struct SystemSecureEventInputProbe: SecureEventInputProbing {
    public init() {}

    public func isSecureEventInputEnabled() -> Bool {
        #if canImport(Carbon)
        return IsSecureEventInputEnabled()
        #else
        return false
        #endif
    }
}

public protocol SecureFieldLocating {
    /// Read-only lookup. Implementations must return an empty list when AX is not
    /// authorized and must never show an AX permission prompt.
    func secureFields(
        inGlobalBounds bounds: CGRect,
        accessibility: AccessibilityAvailability
    ) -> [SensitiveFieldObservation]
}

public struct PipUnavailableSecureFieldLocator: SecureFieldLocating {
    public init() {}

    public func secureFields(
        inGlobalBounds bounds: CGRect,
        accessibility: AccessibilityAvailability
    ) -> [SensitiveFieldObservation] {
        []
    }
}

#if canImport(ApplicationServices)
/// Bounded, read-only scan of the frontmost window for `AXSecureTextField` roles.
/// It never calls a prompting AX trust API.
public struct PipAXSecureTextFieldLocator: SecureFieldLocating {
    public static let maximumScannedElements = 400
    public static let maximumDepth = 8

    public init() {}

    public func secureFields(
        inGlobalBounds bounds: CGRect,
        accessibility: AccessibilityAvailability
    ) -> [SensitiveFieldObservation] {
        guard accessibility.isAuthorized else { return [] }
        #if canImport(AppKit)
        guard let application = NSWorkspace.shared.frontmostApplication else { return [] }
        let applicationElement = AXUIElementCreateApplication(application.processIdentifier)
        var focusedWindowValue: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            applicationElement,
            kAXFocusedWindowAttribute as CFString,
            &focusedWindowValue
        ) == .success, let focusedWindowValue else {
            return []
        }
        let focusedWindow = focusedWindowValue as! AXUIElement
        var queue: [(element: AXUIElement, depth: Int)] = [(focusedWindow, 0)]
        var results: [SensitiveFieldObservation] = []
        var scanned = 0
        while !queue.isEmpty, scanned < Self.maximumScannedElements {
            let entry = queue.removeFirst()
            scanned += 1
            if role(of: entry.element) == SensitiveRegionPolicy.secureTextFieldRole,
               let frame = frame(of: entry.element),
               bounds.intersects(frame) {
                results.append(
                    SensitiveFieldObservation(
                        role: SensitiveRegionPolicy.secureTextFieldRole,
                        rectGlobalPt: frame,
                        windowId: nil
                    )
                )
            }
            guard entry.depth < Self.maximumDepth else { continue }
            for child in children(of: entry.element) {
                queue.append((child, entry.depth + 1))
            }
        }
        return results
        #else
        return []
        #endif
    }

    private func role(of element: AXUIElement) -> String? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            element,
            kAXRoleAttribute as CFString,
            &value
        ) == .success else {
            return nil
        }
        return value as? String
    }

    private func children(of element: AXUIElement) -> [AXUIElement] {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            element,
            kAXChildrenAttribute as CFString,
            &value
        ) == .success else {
            return []
        }
        return value as? [AXUIElement] ?? []
    }

    private func frame(of element: AXUIElement) -> CGRect? {
        var positionValue: CFTypeRef?
        var sizeValue: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            element,
            kAXPositionAttribute as CFString,
            &positionValue
        ) == .success,
            AXUIElementCopyAttributeValue(
                element,
                kAXSizeAttribute as CFString,
                &sizeValue
            ) == .success,
            let positionRef = positionValue,
            let sizeRef = sizeValue,
            // `as? AXValue` is an unconditional bridge on current SDKs, so the only
            // real guard that the attribute is an AXValue is its CFTypeID. Without
            // it, AXValueGetValue could be handed an unrelated CF object.
            CFGetTypeID(positionRef) == AXValueGetTypeID(),
            CFGetTypeID(sizeRef) == AXValueGetTypeID() else {
            return nil
        }
        let positionAX = positionRef as! AXValue
        let sizeAX = sizeRef as! AXValue
        var position = CGPoint.zero
        var size = CGSize.zero
        guard AXValueGetValue(positionAX, .cgPoint, &position),
              AXValueGetValue(sizeAX, .cgSize, &size) else {
            return nil
        }
        return CGRect(origin: position, size: size)
    }
}
#endif
