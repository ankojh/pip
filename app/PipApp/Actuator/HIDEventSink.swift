// CoreGraphics HID event posting.
//
// `HIDEventPosting` is one narrow seam: the actuator composes bounded events, and the
// sink posts them. Every task event is admitted through the native safety latch
// immediately before posting; a suppressed admission stops the rest of the atomic
// action. Cleanup releases never go through this sink's task admission path; they
// use `CoreGraphicsHeldInputReleasePoster`.
//
// No sink implementation retains the events it posts. Typed text is passed to the
// Unicode event chunker and dropped; the audit trail only ever sees counts.

import CoreGraphics
import Foundation

#if canImport(Carbon)
import Carbon
#endif

#if canImport(AppKit)
import AppKit
#endif

public enum HIDPostEvent: Equatable {
    case move(DesktopLocation)
    case mouseDown(HeldMouseButton, DesktopLocation, clickCount: Int)
    case mouseUp(HeldMouseButton, DesktopLocation, clickCount: Int)
    case scroll(DesktopLocation, deltaX: Double, deltaY: Double, smooth: Bool)
    case unicodeText(String)
    case keyDown(UInt16, Set<HeldModifier>)
    case keyUp(UInt16, Set<HeldModifier>)
    case modifierDown(HeldModifier, otherModifiers: Set<HeldModifier>)
    case modifierUp(HeldModifier, otherModifiers: Set<HeldModifier>)
    case pasteShortcut
    case focusWindow(windowId: String, appBundleId: String?)
    case raiseApp(appBundleId: String)
}

public struct HIDPostResult: Equatable, Sendable {
    public let postedEventCount: Int
    public let suppressed: Bool
    public let failed: Bool

    public init(postedEventCount: Int, suppressed: Bool = false, failed: Bool = false) {
        self.postedEventCount = postedEventCount
        self.suppressed = suppressed
        self.failed = failed
    }

    public static let failure = HIDPostResult(postedEventCount: 0, failed: true)
    public static let suppressedResult = HIDPostResult(postedEventCount: 0, suppressed: true)

    func combining(_ other: HIDPostResult) -> HIDPostResult {
        HIDPostResult(
            postedEventCount: postedEventCount + other.postedEventCount,
            suppressed: suppressed || other.suppressed,
            failed: failed || other.failed
        )
    }
}

public protocol HIDEventPosting: AnyObject {
    /// `admission` is called immediately before each underlying event. Returning
    /// false must stop the remaining events of this atomic action.
    func post(_ event: HIDPostEvent, admission: () -> Bool) -> HIDPostResult
    func isSecureEventInputEnabled() -> Bool
    var stamp: HIDEventStamp { get }
}

// MARK: - CoreGraphics sink

public final class CoreGraphicsEventSink: HIDEventPosting {
    public let stamp: HIDEventStamp
    private let tapLocation: CGEventTapLocation
    private let maximumUnicodeUnitsPerEvent = 20

    public init(
        stamp: HIDEventStamp = .random(origin: .actuator),
        tapLocation: CGEventTapLocation = .cghidEventTap
    ) {
        self.stamp = stamp
        self.tapLocation = tapLocation
    }

    public func post(_ event: HIDPostEvent, admission: () -> Bool) -> HIDPostResult {
        switch event {
        case .move(let point):
            return postMouse(.mouseMoved, button: .left, at: point, clickCount: 0, admission: admission)
        case .mouseDown(let button, let point, let clickCount):
            return postMouse(downType(for: button), button: button, at: point, clickCount: clickCount, admission: admission)
        case .mouseUp(let button, let point, let clickCount):
            return postMouse(button.upEventType, button: button, at: point, clickCount: clickCount, admission: admission)
        case .scroll(let point, let deltaX, let deltaY, let smooth):
            return postScroll(at: point, deltaX: deltaX, deltaY: deltaY, smooth: smooth, admission: admission)
        case .unicodeText(let text):
            return postUnicode(text: text, admission: admission)
        case .keyDown(let keyCode, let modifiers):
            return postKey(keyCode: keyCode, modifiers: modifiers, down: true, admission: admission)
        case .keyUp(let keyCode, let modifiers):
            return postKey(keyCode: keyCode, modifiers: modifiers, down: false, admission: admission)
        case .modifierDown(let modifier, let others):
            return postModifier(modifier, others: others, down: true, admission: admission)
        case .modifierUp(let modifier, let others):
            return postModifier(modifier, others: others, down: false, admission: admission)
        case .pasteShortcut:
            return postPaste(admission: admission)
        case .focusWindow(let windowId, let appBundleId):
            return focus(windowId: windowId, appBundleId: appBundleId, admission: admission)
        case .raiseApp(let appBundleId):
            return focus(windowId: nil, appBundleId: appBundleId, admission: admission)
        }
    }

    public func isSecureEventInputEnabled() -> Bool {
        #if canImport(Carbon)
        return IsSecureEventInputEnabled()
        #else
        return true
        #endif
    }

    // MARK: Mouse

    private func downType(for button: HeldMouseButton) -> CGEventType {
        switch button {
        case .left: return .leftMouseDown
        case .right: return .rightMouseDown
        case .middle: return .otherMouseDown
        }
    }

    private func postMouse(
        _ type: CGEventType,
        button: HeldMouseButton,
        at point: DesktopLocation,
        clickCount: Int,
        admission: () -> Bool
    ) -> HIDPostResult {
        guard admission() else { return HIDPostResult.suppressedResult }
        let source = makeSource()
        guard let event = CGEvent(
            mouseEventSource: source,
            mouseType: type,
            mouseCursorPosition: CGPoint(x: point.x, y: point.y),
            mouseButton: button.cgButton
        ) else {
            return HIDPostResult.failure
        }
        if clickCount > 1 {
            event.setIntegerValueField(.mouseEventClickState, value: Int64(clickCount))
        }
        applyStamp(event)
        event.post(tap: tapLocation)
        return HIDPostResult(postedEventCount: 1)
    }

    private func postScroll(
        at point: DesktopLocation,
        deltaX: Double,
        deltaY: Double,
        smooth: Bool,
        admission: () -> Bool
    ) -> HIDPostResult {
        let boundedX = min(max(deltaX, -1_000), 1_000)
        let boundedY = min(max(deltaY, -1_000), 1_000)
        guard boundedX != 0 || boundedY != 0 else { return HIDPostResult(postedEventCount: 0) }

        // Smooth scroll is posted in bounded steps; discrete scroll in one event.
        let steps = smooth ? min(8, max(1, Int((abs(boundedY) / 40).rounded(.up)))) : 1
        let stepX = boundedX / Double(steps)
        let stepY = boundedY / Double(steps)
        var posted = 0
        for index in 1...steps {
            guard admission() else {
                return HIDPostResult(postedEventCount: posted, suppressed: true)
            }
            let source = makeSource()
            guard let event = CGEvent(
                scrollWheelEvent2Source: source,
                units: .pixel,
                wheelCount: 2,
                wheel1: Int32((stepY).rounded()),
                wheel2: Int32((stepX).rounded()),
                wheel3: 0
            ) else {
                return HIDPostResult(postedEventCount: posted, failed: true)
            }
            event.location = CGPoint(x: point.x, y: point.y)
            if index == steps {
                event.setIntegerValueField(.scrollWheelEventIsContinuous, value: smooth ? 1 : 0)
            }
            applyStamp(event)
            event.post(tap: tapLocation)
            posted += 1
        }
        return HIDPostResult(postedEventCount: posted)
    }

    // MARK: Keyboard

    private func postKey(
        keyCode: UInt16,
        modifiers: Set<HeldModifier>,
        down: Bool,
        admission: () -> Bool
    ) -> HIDPostResult {
        guard admission() else { return HIDPostResult.suppressedResult }
        let source = makeSource()
        guard let event = CGEvent(
            keyboardEventSource: source,
            virtualKey: CGKeyCode(keyCode),
            keyDown: down
        ) else {
            return HIDPostResult.failure
        }
        event.flags = flags(for: modifiers)
        applyStamp(event)
        event.post(tap: tapLocation)
        return HIDPostResult(postedEventCount: 1)
    }

    private func postModifier(
        _ modifier: HeldModifier,
        others: Set<HeldModifier>,
        down: Bool,
        admission: () -> Bool
    ) -> HIDPostResult {
        guard admission() else { return HIDPostResult.suppressedResult }
        let source = makeSource()
        guard let event = CGEvent(
            keyboardEventSource: source,
            virtualKey: modifier.virtualKeyCode,
            keyDown: down
        ) else {
            return HIDPostResult.failure
        }
        var active = others
        if down {
            active.insert(modifier)
        } else {
            active.remove(modifier)
        }
        event.flags = flags(for: active)
        applyStamp(event)
        event.post(tap: tapLocation)
        return HIDPostResult(postedEventCount: 1)
    }

    private func postPaste(admission: () -> Bool) -> HIDPostResult {
        guard admission() else { return HIDPostResult.suppressedResult }
        let source = makeSource()
        guard let down = CGEvent(
            keyboardEventSource: source,
            virtualKey: 9,
            keyDown: true
        ) else {
            return HIDPostResult.failure
        }
        down.flags = [.maskCommand]
        applyStamp(down)
        down.post(tap: tapLocation)

        guard admission() else {
            return HIDPostResult(postedEventCount: 1, suppressed: true)
        }
        guard let up = CGEvent(
            keyboardEventSource: source,
            virtualKey: 9,
            keyDown: false
        ) else {
            return HIDPostResult(postedEventCount: 1, failed: true)
        }
        up.flags = [.maskCommand]
        applyStamp(up)
        up.post(tap: tapLocation)
        return HIDPostResult(postedEventCount: 2)
    }

    private func postUnicode(text: String, admission: () -> Bool) -> HIDPostResult {
        let units = Array(text.utf16)
        guard !units.isEmpty else { return HIDPostResult(postedEventCount: 0) }
        var offset = 0
        var posted = 0
        while offset < units.count {
            let count = min(maximumUnicodeUnitsPerEvent, units.count - offset)
            guard admission() else {
                return HIDPostResult(postedEventCount: posted, suppressed: true)
            }
            let chunk = Array(units[offset..<(offset + count)])
            guard let event = CGEvent(
                keyboardEventSource: makeSource(),
                virtualKey: 0,
                keyDown: true
            ) else {
                return HIDPostResult(postedEventCount: posted, failed: true)
            }
            chunk.withUnsafeBufferPointer { buffer in
                event.keyboardSetUnicodeString(
                    stringLength: chunk.count,
                    unicodeString: buffer.baseAddress
                )
            }
            applyStamp(event)
            event.post(tap: tapLocation)
            posted += 1

            guard admission() else {
                return HIDPostResult(postedEventCount: posted, suppressed: true)
            }
            guard let up = CGEvent(
                keyboardEventSource: makeSource(),
                virtualKey: 0,
                keyDown: false
            ) else {
                return HIDPostResult(postedEventCount: posted, failed: true)
            }
            chunk.withUnsafeBufferPointer { buffer in
                up.keyboardSetUnicodeString(
                    stringLength: chunk.count,
                    unicodeString: buffer.baseAddress
                )
            }
            applyStamp(up)
            up.post(tap: tapLocation)
            posted += 1
            offset += count
        }
        return HIDPostResult(postedEventCount: posted)
    }

    // MARK: Focus

    private func focus(
        windowId: String?,
        appBundleId: String?,
        admission: () -> Bool
    ) -> HIDPostResult {
        #if canImport(AppKit)
        guard admission() else { return HIDPostResult.suppressedResult }
        guard let bundle = appBundleId,
              let application = NSRunningApplication
                .runningApplications(withBundleIdentifier: bundle)
                .first else {
            return HIDPostResult.failure
        }
        let activated = application.activate(options: [.activateAllWindows])
        return activated
            ? HIDPostResult(postedEventCount: 1)
            : HIDPostResult(postedEventCount: 0, failed: true)
        #else
        _ = windowId
        _ = appBundleId
        _ = admission
        return HIDPostResult.failure
        #endif
    }

    // MARK: Support

    private func makeSource() -> CGEventSource? {
        let source = CGEventSource(stateID: .hidSystemState)
        if let source {
            source.userData = stamp.userData
        }
        return source
    }

    private func applyStamp(_ event: CGEvent) {
        event.setIntegerValueField(.eventSourceUserData, value: stamp.userData)
    }

    private func flags(for modifiers: Set<HeldModifier>) -> CGEventFlags {
        modifiers.reduce(CGEventFlags(rawValue: 0)) { $0.union($1.cgFlag) }
    }
}
