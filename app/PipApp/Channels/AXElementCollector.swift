// Native macOS Accessibility (AXUIElement) channel collector (M4·1).
//
// The collector reads a bounded, pruned AX tree for the frontmost application
// with bounding boxes, roles and labels. It is strictly opt-in: trust is only
// *checked* with the non-prompting `kAXTrustedCheckOptionPrompt: false` query
// and no code in this file ever asks macOS to show an Accessibility prompt.
// When AX is denied or revoked the collector returns an explicit unavailable
// payload and pixels remain the sole perception channel; a later call never
// repeats a prompt.
//
// Secure fields (`AXSecureTextField`) are listed by role and bounds only; their
// labels and values are never read and are replaced with `[redacted]`.

import CoreGraphics
import Foundation
import PipSchema

#if canImport(ApplicationServices)
import ApplicationServices
#endif

#if canImport(AppKit)
import AppKit
#endif

public protocol AXTrustChecking: AnyObject {
    func isAccessibilityTrustedWithoutPrompting() -> Bool
}

/// Non-prompting AX trust query. This is the only trust check used by collection.
public final class SystemAXTrustChecker: AXTrustChecking {
    public init() {}

    public func isAccessibilityTrustedWithoutPrompting() -> Bool {
        #if canImport(ApplicationServices)
        let options = [
            kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: false
        ] as CFDictionary
        return AXIsProcessTrustedWithOptions(options)
        #else
        return false
        #endif
    }
}

public struct AXElementCollectorConfig: Equatable, Sendable {
    public let maxElements: Int
    public let maxDepth: Int
    public let maxChildrenPerNode: Int

    public init(
        maxElements: Int = 400,
        maxDepth: Int = 8,
        maxChildrenPerNode: Int = 64
    ) {
        self.maxElements = max(1, maxElements)
        self.maxDepth = max(0, maxDepth)
        self.maxChildrenPerNode = max(0, maxChildrenPerNode)
    }
}

public final class AXElementCollector {
    public static let secureTextFieldRole = "AXSecureTextField"
    /// Every AX payload carries screen-derived data, never user/system authority.
    public static let payloadTrustLabel: TrustLabel = TrustLabel.untrustedScreen

    private let trustChecker: AXTrustChecking
    private let config: AXElementCollectorConfig
    private let clock: () -> Int
    private let lock = NSLock()
    private var wasAuthorized = false

    public init(
        trustChecker: AXTrustChecking = SystemAXTrustChecker(),
        config: AXElementCollectorConfig = AXElementCollectorConfig(),
        clock: @escaping () -> Int = AXElementCollector.monotonicMS
    ) {
        self.trustChecker = trustChecker
        self.config = config
        self.clock = clock
    }

    public static func monotonicMS() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }

    /// Collect one AX snapshot. Never prompts; denied/revoked returns unavailable.
    public func collect(
        geometryEpoch: GeometryEpoch,
        maxChannelAgeMs: Int,
        nowMonotonicMs: Int? = nil
    ) -> PerceptionChannelPayload {
        let capturedAt = nowMonotonicMs ?? clock()
        let trusted = trustChecker.isAccessibilityTrustedWithoutPrompting()
        lock.lock()
        let previouslyAuthorized = wasAuthorized
        if trusted { wasAuthorized = true }
        lock.unlock()
        guard trusted else {
            let reason: ChannelUnavailableReason = previouslyAuthorized ? .revoked : .denied
            return PerceptionChannelPayload.unavailable(
                channel: .ax,
                capturedAtMonotonicMs: capturedAt,
                geometryEpoch: geometryEpoch,
                maxChannelAgeMs: maxChannelAgeMs,
                reason: reason
            )
        }

        #if canImport(ApplicationServices) && canImport(AppKit)
        guard let application = NSWorkspace.shared.frontmostApplication else {
            return PerceptionChannelPayload.unavailable(
                channel: .ax,
                capturedAtMonotonicMs: capturedAt,
                geometryEpoch: geometryEpoch,
                maxChannelAgeMs: maxChannelAgeMs,
                reason: .missing
            )
        }
        let applicationElement = AXUIElementCreateApplication(application.processIdentifier)
        var focusedWindowValue: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            applicationElement,
            kAXFocusedWindowAttribute as CFString,
            &focusedWindowValue
        ) == .success, let focusedWindowValue else {
            return PerceptionChannelPayload.unavailable(
                channel: .ax,
                capturedAtMonotonicMs: capturedAt,
                geometryEpoch: geometryEpoch,
                maxChannelAgeMs: maxChannelAgeMs,
                reason: .missing
            )
        }
        let root = focusedWindowValue as! AXUIElement
        var elements: [ChannelElement] = []
        var secureRedacted = 0
        var queue: [(element: AXUIElement, depth: Int)] = [(root, 0)]
        var scanned = 0
        while !queue.isEmpty, scanned < config.maxElements {
            let entry = queue.removeFirst()
            scanned += 1
            let role = Self.stringAttribute(entry.element, kAXRoleAttribute as CFString) ?? ""
            let subrole = Self.stringAttribute(entry.element, kAXSubroleAttribute as CFString)
            let isSecure = role == Self.secureTextFieldRole || subrole == Self.secureTextFieldRole
            let frame = Self.frame(of: entry.element)
            if !role.isEmpty, let frame, frame.width > 0, frame.height > 0 {
                let identifier = Self.stringAttribute(
                    entry.element,
                    kAXIdentifierAttribute as CFString
                )
                let elementId = (identifier?.isEmpty == false)
                    ? "ax-\(identifier!)"
                    : "ax-\(elements.count + 1)"
                if isSecure {
                    secureRedacted += 1
                    elements.append(
                        ChannelElement(
                            elementId: elementId,
                            channel: .ax,
                            role: role,
                            label: "[redacted]",
                            boundsDesktopPoints: ChannelRect(
                                x: Double(frame.origin.x),
                                y: Double(frame.origin.y),
                                width: Double(frame.size.width),
                                height: Double(frame.size.height)
                            ),
                            secureRedacted: true
                        )
                    )
                } else {
                    let label = Self.stringAttribute(
                        entry.element,
                        kAXTitleAttribute as CFString
                    ) ?? Self.stringAttribute(
                        entry.element,
                        kAXDescriptionAttribute as CFString
                    ) ?? ""
                    elements.append(
                        ChannelElement(
                            elementId: elementId,
                            channel: .ax,
                            role: role,
                            label: label,
                            boundsDesktopPoints: ChannelRect(
                                x: Double(frame.origin.x),
                                y: Double(frame.origin.y),
                                width: Double(frame.size.width),
                                height: Double(frame.size.height)
                            )
                        )
                    )
                }
            }
            guard entry.depth < config.maxDepth else { continue }
            for child in Self.children(of: entry.element, limit: config.maxChildrenPerNode) {
                queue.append((child, entry.depth + 1))
            }
        }
        return PerceptionChannelPayload.fresh(
            channel: .ax,
            capturedAtMonotonicMs: capturedAt,
            geometryEpoch: geometryEpoch,
            maxChannelAgeMs: maxChannelAgeMs,
            elements: elements,
            secureRedactedCount: secureRedacted
        )
        #else
        return PerceptionChannelPayload.unavailable(
            channel: .ax,
            capturedAtMonotonicMs: capturedAt,
            geometryEpoch: geometryEpoch,
            maxChannelAgeMs: maxChannelAgeMs,
            reason: .unsupported
        )
        #endif
    }

    #if canImport(ApplicationServices)
    private static func stringAttribute(
        _ element: AXUIElement,
        _ attribute: CFString
    ) -> String? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute, &value) == .success else {
            return nil
        }
        return value as? String
    }

    private static func children(of element: AXUIElement, limit: Int) -> [AXUIElement] {
        guard limit > 0 else { return [] }
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            element,
            kAXChildrenAttribute as CFString,
            &value
        ) == .success else {
            return []
        }
        let all = value as? [AXUIElement] ?? []
        return Array(all.prefix(limit))
    }

    private static func frame(of element: AXUIElement) -> CGRect? {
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
    #endif
}
