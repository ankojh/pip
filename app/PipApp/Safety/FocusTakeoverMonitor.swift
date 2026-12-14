// Focus expectations and the frontmost-application probe.
//
// A scoped `focus_window` / `raise_app` is an expected focus transition and must not
// be mistaken for a steal. The actuator registers the expected frontmost bundle and
// an expiry before posting the transition; the takeover tap treats only a mismatch
// outside that expectation as `unexpected_focus_steal`.

import Foundation
import CoreGraphics

#if canImport(AppKit)
import AppKit
#endif

public struct FocusExpectation: Equatable, Sendable {
    public let bundleIdentifier: String
    public let windowIdentifier: String?
    public let untilMS: Int

    public init(bundleIdentifier: String, windowIdentifier: String?, untilMS: Int) {
        self.bundleIdentifier = bundleIdentifier
        self.windowIdentifier = windowIdentifier
        self.untilMS = untilMS
    }
}

public protocol FocusExpectationRegistering: AnyObject {
    func expectFrontmost(bundleIdentifier: String, windowIdentifier: String?, untilMS: Int)
    func clearFocusExpectation()
}

public protocol FrontmostApplicationProbing: AnyObject {
    func frontmostBundleIdentifier() -> String?
    func frontmostWindowIdentifier() -> String?
}

#if canImport(AppKit)
/// Real probe. Bundle identity is enough to distinguish a scoped app switch from a
/// focus steal; window identity is left to M3·1's window-list snapshot.
public final class WorkspaceFrontmostApplicationProbe: FrontmostApplicationProbing {
    public init() {}

    public func frontmostBundleIdentifier() -> String? {
        NSWorkspace.shared.frontmostApplication?.bundleIdentifier
    }

    public func frontmostWindowIdentifier() -> String? {
        nil
    }
}
#else
public final class WorkspaceFrontmostApplicationProbe: FrontmostApplicationProbing {
    public init() {}
    public func frontmostBundleIdentifier() -> String? { nil }
    public func frontmostWindowIdentifier() -> String? { nil }
}
#endif

public enum FocusStealEvaluator {
    /// True only when attention is active, the frontmost app is known, it differs from
    /// the expected app, and no still-valid expectation covers the transition.
    public static func isUnexpectedSteal(
        frontmostBundleIdentifier: String?,
        expectedBundleIdentifier: String?,
        expectation: FocusExpectation?,
        nowMS: Int,
        attentionActive: Bool
    ) -> Bool {
        guard attentionActive else { return false }
        guard let frontmost = frontmostBundleIdentifier else { return false }
        if let expectedBundleIdentifier, frontmost == expectedBundleIdentifier {
            return false
        }
        if let expectation, nowMS <= expectation.untilMS, frontmost == expectation.bundleIdentifier {
            return false
        }
        return expectedBundleIdentifier != nil || expectation != nil
    }
}
