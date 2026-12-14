// Optional perception channel contracts (M4·1).
//
// Pixels are the universal baseline. AX, Vision OCR, window-list metadata and
// browser DOM are optional channels; every payload is unconditionally tagged
// `TrustLabel.untrustedScreen` (screen content is data, never instructions).
// Each payload carries its capture timestamp, geometry epoch, freshness bound
// and an explicit `unavailableReason` when denied, revoked, missing, disabled or
// disconnected. No channel payload ever reports that it prompted the user:
// denied/revoked channels fall back to pixels without repeating a prompt.

import Foundation
import PipSchema

public enum PerceptionChannelKind: String, Codable, CaseIterable, Sendable {
    case pixels
    case ax
    case ocr
    case windowList = "window_list"
    case dom
}

public enum ChannelUnavailableReason: String, Codable, CaseIterable, Sendable {
    case denied
    case revoked
    case missing
    case disabled
    case stale
    case geometryEpochMismatch = "geometry_epoch_mismatch"
    case disconnected
    case unsupported
    case error
}

public struct ChannelPoint: Codable, Equatable, Sendable {
    public let x: Double
    public let y: Double

    public init(x: Double, y: Double) {
        self.x = x
        self.y = y
    }
}

public struct ChannelRect: Codable, Equatable, Sendable {
    public let x: Double
    public let y: Double
    public let width: Double
    public let height: Double

    public init(x: Double, y: Double, width: Double, height: Double) {
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    }

    public var isValid: Bool {
        width > 0 && height > 0 && x.isFinite && y.isFinite && width.isFinite && height.isFinite
    }
}

public struct ChannelElement: Codable, Equatable, Sendable {
    public let elementId: String
    public let channel: PerceptionChannelKind
    public let role: String
    public let label: String
    public let boundsDesktopPoints: ChannelRect
    public let confidence: Double?
    public let secureRedacted: Bool
    public let attributes: [String: String]

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case elementId = "element_id"
        case channel
        case role
        case label
        case boundsDesktopPoints = "bounds_desktop_points"
        case confidence
        case secureRedacted = "secure_redacted"
        case attributes
    }

    public init(
        elementId: String,
        channel: PerceptionChannelKind,
        role: String,
        label: String,
        boundsDesktopPoints: ChannelRect,
        confidence: Double? = nil,
        secureRedacted: Bool = false,
        attributes: [String: String] = [:]
    ) {
        self.elementId = elementId
        self.channel = channel
        self.role = role
        self.label = secureRedacted ? "[redacted]" : label
        self.boundsDesktopPoints = boundsDesktopPoints
        self.confidence = confidence
        self.secureRedacted = secureRedacted
        self.attributes = attributes
    }
}

public struct PerceptionChannelFreshness: Codable, Equatable, Sendable {
    public let ageMs: Int
    public let maxChannelAgeMs: Int
    public let isFresh: Bool
    public let absentReason: AbsentReason?

    public init(
        ageMs: Int,
        maxChannelAgeMs: Int,
        isFresh: Bool,
        absentReason: AbsentReason?
    ) {
        self.ageMs = ageMs
        self.maxChannelAgeMs = maxChannelAgeMs
        self.isFresh = isFresh
        self.absentReason = absentReason
    }
}

public struct PerceptionChannelPayload: Codable, Equatable, Sendable {
    public static let schemaVersion = "m4.1.channel.v1"

    public let schemaVersion: String
    public let channel: PerceptionChannelKind
    public let capturedAtMonotonicMs: Int
    public let geometryEpoch: Int
    public let maxChannelAgeMs: Int
    public let available: Bool
    public let unavailableReason: ChannelUnavailableReason?
    public let elements: [ChannelElement]
    public let secureRedactedCount: Int
    public let trustLabel: TrustLabel
    /// Always false: collectors never trigger or repeat a permission prompt.
    public let userPromptIssued: Bool

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case channel
        case capturedAtMonotonicMs = "captured_at_monotonic_ms"
        case geometryEpoch = "geometry_epoch"
        case maxChannelAgeMs = "max_channel_age_ms"
        case available
        case unavailableReason = "unavailable_reason"
        case elements
        case secureRedactedCount = "secure_redacted_count"
        case trustLabel = "trust_label"
        case userPromptIssued = "user_prompt_issued"
    }

    public init(
        channel: PerceptionChannelKind,
        capturedAtMonotonicMs: Int,
        geometryEpoch: Int,
        maxChannelAgeMs: Int,
        available: Bool,
        unavailableReason: ChannelUnavailableReason?,
        elements: [ChannelElement],
        secureRedactedCount: Int = 0
    ) {
        self.schemaVersion = Self.schemaVersion
        self.channel = channel
        self.capturedAtMonotonicMs = capturedAtMonotonicMs
        self.geometryEpoch = geometryEpoch
        self.maxChannelAgeMs = max(1, maxChannelAgeMs)
        self.available = available
        self.unavailableReason = available ? nil : (unavailableReason ?? .missing)
        self.elements = available ? elements : []
        self.secureRedactedCount = secureRedactedCount
        self.trustLabel = .untrustedScreen
        self.userPromptIssued = false
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let decodedTrust = try container.decode(TrustLabel.self, forKey: .trustLabel)
        guard decodedTrust == .untrustedScreen else {
            throw DecodingError.dataCorruptedError(
                forKey: .trustLabel,
                in: container,
                debugDescription: "perception channel payloads are always untrusted_screen"
            )
        }
        let decodedPrompt = try container.decodeIfPresent(Bool.self, forKey: .userPromptIssued) ?? false
        guard !decodedPrompt else {
            throw DecodingError.dataCorruptedError(
                forKey: .userPromptIssued,
                in: container,
                debugDescription: "perception channel collectors never issue user prompts"
            )
        }
        self.schemaVersion = try container.decode(String.self, forKey: .schemaVersion)
        self.channel = try container.decode(PerceptionChannelKind.self, forKey: .channel)
        self.capturedAtMonotonicMs = try container.decode(Int.self, forKey: .capturedAtMonotonicMs)
        self.geometryEpoch = try container.decode(Int.self, forKey: .geometryEpoch)
        self.maxChannelAgeMs = try container.decode(Int.self, forKey: .maxChannelAgeMs)
        self.available = try container.decode(Bool.self, forKey: .available)
        self.unavailableReason = try container.decodeIfPresent(
            ChannelUnavailableReason.self,
            forKey: .unavailableReason
        )
        self.elements = try container.decode([ChannelElement].self, forKey: .elements)
        self.secureRedactedCount = try container.decodeIfPresent(Int.self, forKey: .secureRedactedCount) ?? 0
        self.trustLabel = .untrustedScreen
        self.userPromptIssued = false
    }

    public static func fresh(
        channel: PerceptionChannelKind,
        capturedAtMonotonicMs: Int,
        geometryEpoch: GeometryEpoch,
        maxChannelAgeMs: Int,
        elements: [ChannelElement],
        secureRedactedCount: Int = 0
    ) -> PerceptionChannelPayload {
        let sanitized = elements.map { element -> ChannelElement in
            ChannelElement(
                elementId: element.elementId,
                channel: channel,
                role: element.role,
                label: element.secureRedacted ? "[redacted]" : element.label,
                boundsDesktopPoints: element.boundsDesktopPoints,
                confidence: element.confidence,
                secureRedacted: element.secureRedacted,
                attributes: element.attributes
            )
        }
        return PerceptionChannelPayload(
            channel: channel,
            capturedAtMonotonicMs: capturedAtMonotonicMs,
            geometryEpoch: geometryEpoch.value,
            maxChannelAgeMs: maxChannelAgeMs,
            available: true,
            unavailableReason: nil,
            elements: sanitized,
            secureRedactedCount: secureRedactedCount
        )
    }

    public static func unavailable(
        channel: PerceptionChannelKind,
        capturedAtMonotonicMs: Int,
        geometryEpoch: GeometryEpoch,
        maxChannelAgeMs: Int,
        reason: ChannelUnavailableReason
    ) -> PerceptionChannelPayload {
        PerceptionChannelPayload(
            channel: channel,
            capturedAtMonotonicMs: capturedAtMonotonicMs,
            geometryEpoch: geometryEpoch.value,
            maxChannelAgeMs: maxChannelAgeMs,
            available: false,
            unavailableReason: reason,
            elements: [],
            secureRedactedCount: 0
        )
    }

    /// Freshness bound: `ageMs <= maxChannelAgeMs` and capture <= now.
    public func freshness(at nowMonotonicMs: Int) -> PerceptionChannelFreshness {
        let rawAge = nowMonotonicMs - capturedAtMonotonicMs
        let age = max(0, rawAge)
        let fresh = available && rawAge >= 0 && age <= maxChannelAgeMs
        return PerceptionChannelFreshness(
            ageMs: age,
            maxChannelAgeMs: maxChannelAgeMs,
            isFresh: fresh,
            absentReason: fresh ? nil : .expired
        )
    }

    /// Explicit drop reason for the fusion layer; nil when the payload is usable.
    public func fusionDropReason(
        geometryEpoch expectedEpoch: GeometryEpoch,
        nowMonotonicMs: Int
    ) -> ChannelUnavailableReason? {
        guard available else { return unavailableReason ?? .missing }
        guard geometryEpoch == expectedEpoch.value else { return .geometryEpochMismatch }
        let rawAge = nowMonotonicMs - capturedAtMonotonicMs
        if rawAge < 0 { return .error }
        if rawAge > maxChannelAgeMs { return .stale }
        return nil
    }
}

/// Disclosure shown before any opt-in remote role call leaves the device.
public struct RemoteTransmissionDisclosure: Codable, Equatable, Sendable {
    public let role: String
    public let destinationHost: String
    public let payloadSHA256: String
    public let maskedPayloadJSON: String
    public let redactionSummary: String
    public let requiresExplicitConsent: Bool
    public let secretStorage: String

    public init(
        role: String,
        destinationHost: String,
        payloadSHA256: String,
        maskedPayloadJSON: String,
        redactionSummary: String
    ) {
        self.role = role
        self.destinationHost = destinationHost
        self.payloadSHA256 = payloadSHA256
        self.maskedPayloadJSON = maskedPayloadJSON
        self.redactionSummary = redactionSummary
        self.requiresExplicitConsent = true
        self.secretStorage = "os_keychain"
    }
}
