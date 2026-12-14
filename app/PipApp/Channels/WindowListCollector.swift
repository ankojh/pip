// Active window-list metadata collector (M4·1).
//
// Reads on-screen window metadata through `CGWindowListCopyWindowInfo` and
// returns untrusted window elements in desktop-point bounds. Pip's own windows
// are excluded by process identifier, bundle ownership, and the shared
// `PipCaptureExclusionRegistry` window-number set. Collection never prompts for
// a permission and falls back to an explicit unavailable payload when the window
// list cannot be read.

import CoreGraphics
import Foundation
import PipSchema

#if canImport(AppKit)
import AppKit
#endif

public final class WindowListCollector {
    /// Window titles and metadata are screen-derived, always `TrustLabel.untrustedScreen`.
    public static let payloadTrustLabel: TrustLabel = TrustLabel.untrustedScreen

    private let exclusionRegistry: PipCaptureExclusionRegistry?
    private let clock: () -> Int

    public init(
        exclusionRegistry: PipCaptureExclusionRegistry? = nil,
        clock: @escaping () -> Int = WindowListCollector.monotonicMS
    ) {
        self.exclusionRegistry = exclusionRegistry
        self.clock = clock
    }

    public static func monotonicMS() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }

    /// Collect active window metadata excluding Pip's own windows.
    public func collect(
        geometryEpoch: GeometryEpoch,
        maxChannelAgeMs: Int,
        nowMonotonicMs: Int? = nil
    ) -> PerceptionChannelPayload {
        let capturedAt = nowMonotonicMs ?? clock()
        #if canImport(CoreGraphics) && canImport(AppKit)
        let options: CGWindowListOption = [.optionOnScreenOnly, .excludeDesktopElements]
        guard let rawList = CGWindowListCopyWindowInfo(
            options,
            kCGNullWindowID
        ) as? [[String: Any]] else {
            return PerceptionChannelPayload.unavailable(
                channel: .windowList,
                capturedAtMonotonicMs: capturedAt,
                geometryEpoch: geometryEpoch,
                maxChannelAgeMs: maxChannelAgeMs,
                reason: .missing
            )
        }
        let ownPID = ProcessInfo.processInfo.processIdentifier
        let frontmostPID = NSWorkspace.shared.frontmostApplication?.processIdentifier
        var elements: [ChannelElement] = []
        for info in rawList {
            let ownerPID = (info[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value ?? -1
            let windowNumber = (info[kCGWindowNumber as String] as? NSNumber)?.uint32Value ?? 0
            if ownerPID == ownPID { continue }
            if let exclusionRegistry,
               windowNumber != 0,
               exclusionRegistry.isRegistered(windowNumber: windowNumber) {
                continue
            }
            let alpha = (info[kCGWindowAlpha as String] as? NSNumber)?.doubleValue ?? 1.0
            guard alpha > 0 else { continue }
            guard let boundsDict = info[kCGWindowBounds as String] as? [String: Any],
                  let x = (boundsDict["X"] as? NSNumber)?.doubleValue,
                  let y = (boundsDict["Y"] as? NSNumber)?.doubleValue,
                  let width = (boundsDict["Width"] as? NSNumber)?.doubleValue,
                  let height = (boundsDict["Height"] as? NSNumber)?.doubleValue,
                  width > 0,
                  height > 0 else {
                continue
            }
            let title = info[kCGWindowName as String] as? String ?? ""
            let ownerName = info[kCGWindowOwnerName as String] as? String ?? ""
            let layer = (info[kCGWindowLayer as String] as? NSNumber)?.intValue ?? 0
            let label = title.isEmpty ? ownerName : title
            let isFrontmost = frontmostPID != nil && frontmostPID == ownerPID
            elements.append(
                ChannelElement(
                    elementId: "window-\(windowNumber)",
                    channel: .windowList,
                    role: "window",
                    label: label,
                    boundsDesktopPoints: ChannelRect(
                        x: x,
                        y: y,
                        width: width,
                        height: height
                    ),
                    attributes: [
                        "owner": ownerName,
                        "layer": "\(layer)",
                        "window_number": "\(windowNumber)",
                        "is_frontmost_app": isFrontmost ? "true" : "false"
                    ]
                )
            )
        }
        return PerceptionChannelPayload.fresh(
            channel: .windowList,
            capturedAtMonotonicMs: capturedAt,
            geometryEpoch: geometryEpoch,
            maxChannelAgeMs: maxChannelAgeMs,
            elements: elements
        )
        #else
        return PerceptionChannelPayload.unavailable(
            channel: .windowList,
            capturedAtMonotonicMs: capturedAt,
            geometryEpoch: geometryEpoch,
            maxChannelAgeMs: maxChannelAgeMs,
            reason: .unsupported
        )
        #endif
    }
}
