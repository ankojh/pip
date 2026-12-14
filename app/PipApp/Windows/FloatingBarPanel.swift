// Floating, non-activating L0 panel plus the focus rules around it (M1·1).
//
// PLAN §02 requires an `NSPanel` that joins every Space, floats above normal
// windows, and does not activate Pip when the user clicks its controls. Two
// deliberate exceptions exist:
//
// 1. `beginGoalEditing()` is called only when the user clicks the Idle goal field
//    (or presses a shortcut that asks to type a goal). The panel becomes key so the
//    field accepts text, after remembering which application owned focus.
// 2. `endGoalEditing(restoreTargetFocus: true)` runs on Start and returns focus to
//    the remembered application only when its identity still matches. A vanished or
//    different app is reported as `skipped`, never activated blindly.
//
// Clicking Pause, Stop, Take Over, the profile pill or any other Pip control does
// not restore target focus: those clicks belong to Pip's UI and are not a desktop
// takeover. M3·2 owns the real native takeover/dispatch boundary; nothing here posts
// input or grants permission.

import AppKit
import CoreGraphics
import Foundation
import SwiftUI

// MARK: - Panel

public final class PipFloatingBarPanel: NSPanel {
    /// Flipped only while the Idle goal field deliberately wants keyboard focus.
    public var allowsDeliberateFocus = false

    public init(contentRect: NSRect) {
        super.init(
            contentRect: contentRect,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        isFloatingPanel = true
        level = .floating
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle, .stationary]
        hidesOnDeactivate = false
        becomesKeyOnlyIfNeeded = true
        isMovableByWindowBackground = true
        isOpaque = false
        backgroundColor = .clear
        hasShadow = true
        isReleasedWhenClosed = false
        animationBehavior = .utilityWindow
        titleVisibility = .hidden
        titlebarAppearsTransparent = true
        // Registration-level sharing hint only; M3·1 proves ScreenCaptureKit
        // exclusion with real captured pixels.
        sharingType = .none
    }

    public override var canBecomeKey: Bool {
        allowsDeliberateFocus
    }

    public override var canBecomeMain: Bool {
        false
    }

    public override var acceptsFirstResponder: Bool {
        allowsDeliberateFocus
    }
}

// MARK: - Focus restoration

public struct PipTargetFocusSnapshot: Equatable {
    public let processIdentifier: Int32
    public let bundleIdentifier: String?
    public let localizedName: String?
    public let capturedAtMonotonicMS: Int

    public init(
        processIdentifier: Int32,
        bundleIdentifier: String?,
        localizedName: String?,
        capturedAtMonotonicMS: Int
    ) {
        self.processIdentifier = processIdentifier
        self.bundleIdentifier = bundleIdentifier
        self.localizedName = localizedName
        self.capturedAtMonotonicMS = capturedAtMonotonicMS
    }
}

public enum PipFocusRestorationResult: Equatable {
    case restored(String)
    case skipped(String)

    public var didRestore: Bool {
        if case .restored = self { return true }
        return false
    }
}

/// Remembers the scoped target application across deliberate goal editing and
/// restores it only when the identity still matches.
@MainActor
public final class PipTargetFocusRestorer {
    public private(set) var snapshot: PipTargetFocusSnapshot?

    public init() {}

    @discardableResult
    public func captureFrontmostApplication() -> PipTargetFocusSnapshot? {
        guard let application = NSWorkspace.shared.frontmostApplication else {
            snapshot = nil
            return nil
        }
        // Never restore Pip itself as the "target" application.
        if application.processIdentifier == ProcessInfo.processInfo.processIdentifier {
            snapshot = nil
            return nil
        }
        let captured = PipTargetFocusSnapshot(
            processIdentifier: application.processIdentifier,
            bundleIdentifier: application.bundleIdentifier,
            localizedName: application.localizedName,
            capturedAtMonotonicMS: PipCaptureExclusionRegistry.monotonicMS()
        )
        snapshot = captured
        return captured
    }

    public func clear() {
        snapshot = nil
    }

    /// Restore only the exact application captured before Pip took focus.
    public func restore() -> PipFocusRestorationResult {
        guard let snapshot else {
            return .skipped("no scoped target application was captured before goal editing")
        }
        guard let application = NSRunningApplication(
            processIdentifier: snapshot.processIdentifier
        ), !application.isTerminated else {
            return .skipped("the scoped target application is no longer running")
        }
        if let expected = snapshot.bundleIdentifier,
           let actual = application.bundleIdentifier,
           expected != actual {
            return .skipped("the scoped target process no longer matches bundle \(expected)")
        }
        let name = application.localizedName ?? snapshot.bundleIdentifier ?? "target application"
        application.activate()
        return .restored(name)
    }
}

// MARK: - Controller

@MainActor
public final class PipFloatingBarController {
    public let panel: PipFloatingBarPanel
    public let exclusionRegistry: PipCaptureExclusionRegistry
    public let edgeMemory: PipBarEdgeMemory
    public let focusRestorer: PipTargetFocusRestorer

    public private(set) var placement: PipBarPlacement
    public private(set) var lastDodge: PipBarDodgeDecision?
    public var animatesDodges: Bool = true
    public var dodgeAnimationSeconds: Double = PipMotion.standardSeconds

    private let screenFrameProvider: @MainActor () -> CGRect

    public init(
        exclusionRegistry: PipCaptureExclusionRegistry = PipCaptureExclusionRegistry(),
        edgeMemory: PipBarEdgeMemory = PipBarEdgeMemory(),
        focusRestorer: PipTargetFocusRestorer? = nil,
        screenFrameProvider: (@MainActor () -> CGRect)? = nil
    ) {
        let resolvedProvider: @MainActor () -> CGRect = screenFrameProvider ?? {
            NSScreen.main?.visibleFrame ?? CGRect(x: 0, y: 0, width: 1440, height: 900)
        }
        let visibleFrame = resolvedProvider()
        self.panel = PipFloatingBarPanel(
            contentRect: CGRect(origin: .zero, size: PipBarGeometry.defaultBarSize)
        )
        self.exclusionRegistry = exclusionRegistry
        self.edgeMemory = edgeMemory
        self.focusRestorer = focusRestorer ?? PipTargetFocusRestorer()
        self.screenFrameProvider = resolvedProvider
        self.placement = PipBarGeometry.contentPlacement(
            edge: edgeMemory.preferredEdge,
            screenVisibleFrame: visibleFrame,
            contentSize: PipBarGeometry.defaultBarSize,
            horizontalOffset: edgeMemory.horizontalOffset
        )
        applyPlacement(placement, animated: false)
    }

    public var currentScreenVisibleFrame: CGRect {
        screenFrameProvider()
    }

    /// Recompute a centered placement for the current display and preference.
    public func recenter(contentSize: CGSize? = nil) {
        let size = contentSize
            ?? panel.contentView?.frame.size
            ?? PipBarGeometry.defaultBarSize
        placement = PipBarGeometry.contentPlacement(
            edge: edgeMemory.preferredEdge,
            screenVisibleFrame: screenFrameProvider(),
            contentSize: size,
            horizontalOffset: edgeMemory.horizontalOffset
        )
        applyPlacement(placement, animated: false)
    }

    public func install<Content: View>(content: Content) {
        let host = NSHostingView(rootView: content)
        host.autoresizingMask = [.width, .height]
        host.frame = CGRect(origin: .zero, size: placement.frame.size)
        panel.contentView = host
        panel.setContentSize(placement.frame.size)
        applyPlacement(placement, animated: false)
    }

    public func show() {
        applyPlacement(placement, animated: false)
        panel.orderFrontRegardless()
        exclusionRegistry.register(window: panel, role: .l0Bar)
    }

    public func hide() {
        exclusionRegistry.unregister(windowNumber: UInt32(panel.windowNumber))
        panel.orderOut(nil)
    }

    /// Ask for keyboard focus deliberately (Idle goal entry only).
    public func beginGoalEditing() {
        focusRestorer.captureFrontmostApplication()
        panel.allowsDeliberateFocus = true
        panel.makeKeyAndOrderFront(nil)
        _ = panel.makeFirstResponder(panel.contentView)
    }

    /// Deliberate focus for deeper surfaces opened by the user (L1/L2 keyboard
    /// traversal). This does not capture or restore target-app focus: only Start or
    /// Take Over may hand control back.
    public func beginDeliberateUIFocus() {
        panel.allowsDeliberateFocus = true
        panel.makeKeyAndOrderFront(nil)
    }

    public func endDeliberateUIFocus() {
        guard panel.allowsDeliberateFocus else { return }
        panel.allowsDeliberateFocus = false
        _ = panel.makeFirstResponder(nil)
        panel.resignKey()
        panel.orderFrontRegardless()
    }

    /// Leave deliberate focus. Target focus returns only on Start/Take Over.
    @discardableResult
    public func endGoalEditing(restoreTargetFocus: Bool) -> PipFocusRestorationResult {
        panel.allowsDeliberateFocus = false
        _ = panel.makeFirstResponder(nil)
        panel.resignKey()
        panel.orderFrontRegardless()
        guard restoreTargetFocus else {
            focusRestorer.clear()
            return .skipped("goal editing ended without a start; target focus was left untouched")
        }
        defer { focusRestorer.clear() }
        return focusRestorer.restore()
    }

    /// Size the panel to its SwiftUI content, clamped so an accessibility text size
    /// can grow the L0 bar without letting a bug create an unbounded window.
    public func fitToContent(
        minimumSize: CGSize = CGSize(width: 444, height: 56),
        maximumWidth: CGFloat = 600,
        maximumHeight: CGFloat = 420
    ) {
        guard let contentView = panel.contentView else { return }
        let fitting = contentView.fittingSize
        let width = min(maximumWidth, max(minimumSize.width, fitting.width))
        let height = min(maximumHeight, max(minimumSize.height, fitting.height))
        let size = CGSize(width: width, height: height)
        panel.setContentSize(size)
        recenter(contentSize: size)
    }

    /// Called before a planned click. Returns the placement decision and moves the
    /// panel when the target overlaps it.
    @discardableResult
    public func prepare(forTarget targetFrame: CGRect) -> PipBarDodgeDecision {
        let decision = PipBarGeometry.dodge(
            targetFrame: targetFrame,
            currentPlacement: placement,
            screenVisibleFrame: screenFrameProvider()
        )
        lastDodge = decision
        guard decision.didDodge else { return decision }
        placement = decision.placement
        applyPlacement(placement, animated: animatesDodges)
        exclusionRegistry.updateFrame(of: panel)
        return decision
    }

    public func applyPlacement(_ placement: PipBarPlacement, animated: Bool) {
        panel.setFrame(placement.frame, display: true, animate: animated && animatesDodges)
    }

    /// Called after a user drag: remember the edge nearest the panel's center and a
    /// horizontal offset from the screen center.
    public func rememberDrag() {
        let visible = screenFrameProvider()
        let midY = panel.frame.midY
        let edge: PipBarEdge = midY >= visible.midY ? .top : .bottom
        let offset = panel.frame.midX - visible.midX
        edgeMemory.remember(edge: edge, horizontalOffset: offset)
        placement = PipBarPlacement(edge: edge, frame: panel.frame)
        exclusionRegistry.updateFrame(of: panel)
    }
}
