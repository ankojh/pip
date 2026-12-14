// Secret-entry protection for typed text.
//
// Pip must never log, persist or audit key identity or typed characters. Text exists
// in memory only for the duration of the Unicode/paste dispatch and is never copied
// into the audit trail. On top of that default, this guard pauses text entry when
// macOS reports secure event input (the same state password fields use) or when an AX
// probe proves the focused control is a secure text field.
//
// An unknown AX state does not silently claim "safe": it forces redaction-required
// mode and the text is still never recorded. Pixels-first operation therefore keeps
// typing available without falsely claiming secure-field detection.

import Foundation
import PipSchema

#if canImport(Carbon)
import Carbon
#endif

public enum SecureFieldState: String, Codable, CaseIterable, Sendable {
    case secure
    case notSecure = "not_secure"
    case unknown
}

public protocol SecureFieldProbing: AnyObject {
    func focusedFieldState() -> SecureFieldState
}

/// Default when AX is not enabled: the global secure-input state is still checked,
/// but the focused control's role is unknown.
public final class UnknownSecureFieldProbe: SecureFieldProbing {
    public init() {}
    public func focusedFieldState() -> SecureFieldState { .unknown }
}

public struct SecureFieldDecision: Equatable, Sendable {
    public let allowed: Bool
    public let reason: String?
    public let redactionRequired: Bool

    public static func allow(redactionRequired: Bool) -> SecureFieldDecision {
        SecureFieldDecision(allowed: true, reason: nil, redactionRequired: redactionRequired)
    }

    public static func refuse(_ reason: String) -> SecureFieldDecision {
        SecureFieldDecision(allowed: false, reason: reason, redactionRequired: true)
    }
}

public final class SecureFieldGuard {
    private let probe: SecureFieldProbing
    private let secureEventInput: () -> Bool

    public init(
        probe: SecureFieldProbing = UnknownSecureFieldProbe(),
        secureEventInput: @escaping () -> Bool = SecureFieldGuard.systemSecureEventInput
    ) {
        self.probe = probe
        self.secureEventInput = secureEventInput
    }

    /// Real system state. If the platform cannot answer, fail closed.
    public static func systemSecureEventInput() -> Bool {
        #if canImport(Carbon)
        return IsSecureEventInputEnabled()
        #else
        return true
        #endif
    }

    public func evaluate() -> SecureFieldDecision {
        if secureEventInput() {
            return .refuse("secure event input is active; text entry is paused")
        }
        switch probe.focusedFieldState() {
        case .secure:
            return .refuse("the focused control is a secure text field")
        case .notSecure:
            return .allow(redactionRequired: true)
        case .unknown:
            return .allow(redactionRequired: true)
        }
    }
}

// MARK: - Text bounds

public enum TextInjectionPolicy {
    /// Schema cap for a typed payload.
    public static let maxCharacters = SchemaV1.maxTextPayloadChars
    /// Above this many UTF-16 units, paste is used so a large block does not become
    /// thousands of individual key events.
    public static let directUnicodeLimit = 200

    public static func isWithinBounds(_ text: String) -> Bool {
        !text.isEmpty && text.count <= maxCharacters
    }

    public static func shouldPaste(_ text: String) -> Bool {
        let units = text.utf16.count
        return units > directUnicodeLimit || text.contains("\n") || text.contains("\t")
    }
}
