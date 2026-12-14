// Input Monitoring permission (the listen-only takeover tap).
//
// Input Monitoring is deliberately separate from Screen Recording and
// Accessibility. Listening for the emergency chord and physical take-over must not
// be implied by either of the other grants, and it must be visible on its own.
//
// Status checks never prompt. `requestIfUserInitiated` is the only prompting call
// and is reserved for the user-facing permission flow.

import Foundation
import CoreGraphics
import IOKit.hid

public protocol InputMonitoringPermissionProviding: AnyObject {
    func listenStatus() -> PermissionStatus
    func postStatus() -> PermissionStatus
    @discardableResult
    func requestListenAccessIfUserInitiated() -> PermissionStatus
}

public final class InputMonitoringPermissionController: InputMonitoringPermissionProviding {
    public init() {}

    /// `IOHIDCheckAccess` distinguishes granted/denied/unknown without prompting;
    /// `CGPreflightListenEventAccess` is cross-checked because CoreGraphics event
    /// taps use the same TCC service.
    public func listenStatus() -> PermissionStatus {
        let hid = IOHIDCheckAccess(kIOHIDRequestTypeListenEvent)
        if hid == kIOHIDAccessTypeGranted {
            return CGPreflightListenEventAccess() ? .granted : .denied
        }
        if hid == kIOHIDAccessTypeDenied {
            return .denied
        }
        if hid == kIOHIDAccessTypeUnknown {
            return CGPreflightListenEventAccess() ? .granted : .notDetermined
        }
        return CGPreflightListenEventAccess() ? .granted : .unknown
    }

    /// Posting mouse/keyboard events is covered by Accessibility, but the
    /// CoreGraphics preflight is reported separately so the runtime can show an
    /// honest "can we post?" answer.
    public func postStatus() -> PermissionStatus {
        CGPreflightPostEventAccess() ? .granted : .denied
    }

    /// User-initiated only. `IOHIDRequestAccess` may show the system prompt; it is
    /// never called from status polling, the pre-dispatch gate or tests.
    @discardableResult
    public func requestListenAccessIfUserInitiated() -> PermissionStatus {
        let granted = IOHIDRequestAccess(kIOHIDRequestTypeListenEvent)
        return granted ? .granted : .denied
    }
}
