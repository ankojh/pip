// Optional opt-in browser DOM bridge contract (M4·1).
//
// The DOM channel is disabled by default and never opens a connection on its
// own. A browser extension or local bridge supplies snapshots only after the
// user explicitly enables the bridge; every DOM element is returned inside a
// `PerceptionChannelPayload` tagged `TrustLabel.untrustedScreen`, exactly like
// pixels, AX and OCR. Disabled or disconnected bridges return an honest
// unavailable payload and fall back to pixels without prompting the user.

import Foundation
import PipSchema

public struct DOMBridgeElement: Codable, Equatable, Sendable {
    public let nodeId: String
    public let role: String
    public let label: String
    public let boundsDesktopPoints: ChannelRect
    public let secureRedacted: Bool
    public let attributes: [String: String]

    public init(
        nodeId: String,
        role: String,
        label: String,
        boundsDesktopPoints: ChannelRect,
        secureRedacted: Bool = false,
        attributes: [String: String] = [:]
    ) {
        self.nodeId = nodeId
        self.role = role
        self.label = label
        self.boundsDesktopPoints = boundsDesktopPoints
        self.secureRedacted = secureRedacted
        self.attributes = attributes
    }
}

public protocol BrowserDOMSnapshotProviding: AnyObject {
    func isConnected() -> Bool
    func snapshot() throws -> [DOMBridgeElement]
}

public final class DisconnectedBrowserDOMProvider: BrowserDOMSnapshotProviding {
    public init() {}

    public func isConnected() -> Bool { false }

    public func snapshot() throws -> [DOMBridgeElement] { [] }
}

public final class BrowserDOMBridge {
    /// DOM content is untrusted screen data, identical to pixels/AX/OCR.
    public static let payloadTrustLabel: TrustLabel = TrustLabel.untrustedScreen

    public let enabledByUser: Bool
    private let provider: BrowserDOMSnapshotProviding?
    private let clock: () -> Int

    public init(
        enabledByUser: Bool = false,
        provider: BrowserDOMSnapshotProviding? = nil,
        clock: @escaping () -> Int = BrowserDOMBridge.monotonicMS
    ) {
        self.enabledByUser = enabledByUser
        self.provider = provider
        self.clock = clock
    }

    public static func monotonicMS() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }

    /// Collect one optional DOM snapshot; disabled/disconnected returns unavailable.
    public func collect(
        geometryEpoch: GeometryEpoch,
        maxChannelAgeMs: Int,
        nowMonotonicMs: Int? = nil
    ) -> PerceptionChannelPayload {
        let capturedAt = nowMonotonicMs ?? clock()
        guard enabledByUser else {
            return PerceptionChannelPayload.unavailable(
                channel: .dom,
                capturedAtMonotonicMs: capturedAt,
                geometryEpoch: geometryEpoch,
                maxChannelAgeMs: maxChannelAgeMs,
                reason: .disabled
            )
        }
        guard let provider, provider.isConnected() else {
            return PerceptionChannelPayload.unavailable(
                channel: .dom,
                capturedAtMonotonicMs: capturedAt,
                geometryEpoch: geometryEpoch,
                maxChannelAgeMs: maxChannelAgeMs,
                reason: .disconnected
            )
        }
        do {
            let snapshot = try provider.snapshot()
            let elements = snapshot.map { node -> ChannelElement in
                ChannelElement(
                    elementId: "dom-\(node.nodeId)",
                    channel: .dom,
                    role: node.role,
                    label: node.label,
                    boundsDesktopPoints: node.boundsDesktopPoints,
                    secureRedacted: node.secureRedacted,
                    attributes: node.attributes
                )
            }
            return PerceptionChannelPayload.fresh(
                channel: .dom,
                capturedAtMonotonicMs: capturedAt,
                geometryEpoch: geometryEpoch,
                maxChannelAgeMs: maxChannelAgeMs,
                elements: elements
            )
        } catch {
            return PerceptionChannelPayload.unavailable(
                channel: .dom,
                capturedAtMonotonicMs: capturedAt,
                geometryEpoch: geometryEpoch,
                maxChannelAgeMs: maxChannelAgeMs,
                reason: .error
            )
        }
    }
}
