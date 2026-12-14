// Accessibility permission (posting mouse/keyboard events).
//
// macOS exposes only "trusted" vs "not trusted" for Accessibility; a precise
// not-determined state is not public. This controller never prompts while merely
// reporting status. The single prompting call is `requestIfUserInitiated()`, which
// only the user-facing permission flow may call. Revocation is detected by polling
// status; the registry owns the transition notification.

import Foundation

#if canImport(ApplicationServices)
import ApplicationServices
#endif

public protocol AccessibilityPermissionProviding: AnyObject {
    func accessibilityStatus() -> PermissionStatus
    @discardableResult
    func requestAccessibilityIfUserInitiated() -> PermissionStatus
}

public final class AccessibilityPermissionController: AccessibilityPermissionProviding {
    public init() {}

    /// Non-prompting status. `AXIsProcessTrustedWithOptions` with the prompt option
    /// disabled is the only public way to ask "is Accessibility trusted?" without a
    /// dialog. macOS does not expose not-determined separately, so an untrusted
    /// process is reported `.denied` with the recovery text the registry renders.
    public func accessibilityStatus() -> PermissionStatus {
        #if canImport(ApplicationServices)
        let options = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: false] as CFDictionary
        return AXIsProcessTrustedWithOptions(options) ? .granted : .denied
        #else
        return .unknown
        #endif
    }

    /// User-initiated request only. This is the one Accessibility call that may show
    /// the system prompt; tests and startup paths never call it.
    @discardableResult
    public func requestAccessibilityIfUserInitiated() -> PermissionStatus {
        #if canImport(ApplicationServices)
        let options = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
        return AXIsProcessTrustedWithOptions(options) ? .granted : .denied
        #else
        return .unknown
        #endif
    }
}
