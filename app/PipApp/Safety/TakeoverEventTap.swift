// Dedicated listen-only takeover event tap (PLAN §10).
//
// The tap runs on its own native thread and `CFRunLoop`, independent of the UI main
// thread and the IPC/socket threads. Its callback does bounded O(1) work:
//
//   * classify the event coarsely (move/button/key/scroll/chord)
//   * decide whether it is Pip-generated from the user-data stamp
//   * hand a coarse trigger to the safety latch
//
// Privacy is structural: `TakeoverObservation` carries only a timestamp, a coarse
// class and a coarse origin. Keycodes, characters, raw events and tap streams are
// never retained or logged. Emergency-chord matching is ephemeral inside the
// callback and never records which key matched.
//
// Tap health:
//   * `tapDisabledByTimeout` / `tapDisabledByUserInput` immediately inhibit dispatch
//   * re-enable is attempted only while Input Monitoring is still granted and the run
//     scope is valid; an intentional revocation is never overridden
//   * missing or stale tap health always inhibits automation
//   * a separate watchdog detects a dead tap thread even when no disable event arrives

import CoreGraphics
import Foundation
import os

// MARK: - Health

public enum TapHealthStatus: String, Codable, CaseIterable, Sendable {
    case unknown
    case healthy
    case disabledByTimeout = "disabled_by_timeout"
    case disabledByUserInput = "disabled_by_user_input"
    case permissionRevoked = "permission_revoked"
    case unavailable
}

public struct TapHealth: Codable, Equatable, Sendable {
    public let status: TapHealthStatus
    public let lastHeartbeatMS: Int?
    public let lastChangeMS: Int
    public let reenableAttempts: Int
    public let lastReenableMS: Int?

    public init(
        status: TapHealthStatus,
        lastHeartbeatMS: Int?,
        lastChangeMS: Int,
        reenableAttempts: Int,
        lastReenableMS: Int?
    ) {
        self.status = status
        self.lastHeartbeatMS = lastHeartbeatMS
        self.lastChangeMS = lastChangeMS
        self.reenableAttempts = reenableAttempts
        self.lastReenableMS = lastReenableMS
    }

    /// Missing health is never treated as healthy.
    public func isAutomationAllowed(nowMS: Int, maxAgeMS: Int) -> Bool {
        guard status == .healthy, let lastHeartbeatMS else { return false }
        return nowMS >= lastHeartbeatMS && nowMS - lastHeartbeatMS <= maxAgeMS
    }
}

public struct TakeoverTapConfiguration: Equatable, Sendable {
    public let maxHeartbeatAgeMS: Int
    public let heartbeatIntervalMS: Double
    public let minReenableIntervalMS: Int
    public let focusPollIntervalMS: Double
    public let focusExpectationGraceMS: Int

    public init(
        maxHeartbeatAgeMS: Int = 1_500,
        heartbeatIntervalMS: Double = 250,
        minReenableIntervalMS: Int = 1_000,
        focusPollIntervalMS: Double = 250,
        focusExpectationGraceMS: Int = 2_000
    ) {
        self.maxHeartbeatAgeMS = maxHeartbeatAgeMS
        self.heartbeatIntervalMS = heartbeatIntervalMS
        self.minReenableIntervalMS = minReenableIntervalMS
        self.focusPollIntervalMS = focusPollIntervalMS
        self.focusExpectationGraceMS = focusExpectationGraceMS
    }

    public static let `default` = TakeoverTapConfiguration()
}

public protocol TapHealthProviding: AnyObject {
    func tapHealth(nowMS: Int) -> TapHealth
}

public protocol TapRecoveryAuthorization: AnyObject {
    func listenAccessGranted() -> Bool
    func canReenableTap() -> Bool
}

public protocol TapReenabling: AnyObject {
    /// Must only be called after authorization was checked.
    func reenableTap() -> Bool
}

// MARK: - Coarse observations

public enum TakeoverEventClass: String, Codable, CaseIterable, Sendable {
    case mouseMove = "mouse_move"
    case mouseButton = "mouse_button"
    case keyDown = "key_down"
    case scroll
    case emergencyChord = "emergency_chord"
}

public enum TakeoverOrigin: String, Codable, CaseIterable, Sendable {
    case physicalUser = "physical_user"
    case pipGenerated = "pip_generated"
    case pipUI = "pip_ui"
}

/// The only per-event record type. It deliberately has three fields and no room for
/// key identity, characters, window titles or raw event data.
public struct TakeoverObservation: Codable, Equatable, Sendable {
    public let timestampMS: Int
    public let eventClass: TakeoverEventClass
    public let origin: TakeoverOrigin
}

public struct TakeoverTrigger: Equatable, Sendable {
    public let reason: TakeoverReason
    public let eventClass: TakeoverEventClass?
    public let origin: TakeoverOrigin?

    public init(
        reason: TakeoverReason,
        eventClass: TakeoverEventClass? = nil,
        origin: TakeoverOrigin? = nil
    ) {
        self.reason = reason
        self.eventClass = eventClass
        self.origin = origin
    }
}

public protocol TakeoverTriggerSink: AnyObject {
    /// Called synchronously on the tap thread. Implementations must do bounded work
    /// and never wait for Python, sockets, the UI main thread or tensor transfer.
    func takeoverTriggered(_ trigger: TakeoverTrigger, detectedAtMS: Int)
}

// MARK: - Testable classifier

/// A synthetic event descriptor for the classifier. It has no keycode or character
/// member; the live tap compares the chord ephemerally before constructing this.
public struct TapInputEvent: Equatable, Sendable {
    public let timestampMS: Int
    public let eventClass: TakeoverEventClass
    public let pipOrigin: HIDEventOrigin?
    public let isEmergencyChord: Bool

    public init(
        timestampMS: Int,
        eventClass: TakeoverEventClass,
        pipOrigin: HIDEventOrigin?,
        isEmergencyChord: Bool = false
    ) {
        self.timestampMS = timestampMS
        self.eventClass = eventClass
        self.pipOrigin = pipOrigin
        self.isEmergencyChord = isEmergencyChord
    }
}

public struct TakeoverEventClassifier: Sendable {
    public init() {}

    public func observation(for event: TapInputEvent) -> TakeoverObservation {
        let origin: TakeoverOrigin
        switch event.pipOrigin {
        case .actuator: origin = .pipGenerated
        case .ui: origin = .pipUI
        case nil: origin = .physicalUser
        }
        let eventClass: TakeoverEventClass
        if origin == .physicalUser && event.isEmergencyChord {
            eventClass = .emergencyChord
        } else {
            eventClass = event.eventClass
        }
        return TakeoverObservation(
            timestampMS: event.timestampMS,
            eventClass: eventClass,
            origin: origin
        )
    }

    /// Physical user input always yields control. Pip's own actuator/UI events never
    /// do, which is what prevents a feedback loop from stopping the run.
    public func trigger(for observation: TakeoverObservation) -> TakeoverTrigger? {
        guard observation.origin == .physicalUser else { return nil }
        let reason: TakeoverReason
        switch observation.eventClass {
        case .mouseMove, .mouseButton, .scroll:
            reason = .physicalMouse
        case .keyDown:
            reason = .physicalKeyboard
        case .emergencyChord:
            reason = .emergencyChord
        }
        return TakeoverTrigger(
            reason: reason,
            eventClass: observation.eventClass,
            origin: observation.origin
        )
    }
}

// MARK: - Health monitor

public final class TakeoverTapHealthMonitor: TapHealthProviding {
    private struct State {
        var status: TapHealthStatus = .unknown
        var lastHeartbeatMS: Int?
        var lastChangeMS: Int = 0
        var reenableAttempts: Int = 0
        var lastReenableMS: Int?
    }

    private let lock = OSAllocatedUnfairLock(uncheckedState: State())
    fileprivate let triggerSink: TakeoverTriggerSink
    private let authorization: TapRecoveryAuthorization
    private let reenabler: TapReenabling?
    private let clock: () -> Int
    public let configuration: TakeoverTapConfiguration
    private let healthLog: SafetyHealthLog

    public init(
        triggerSink: TakeoverTriggerSink,
        authorization: TapRecoveryAuthorization,
        reenabler: TapReenabling?,
        configuration: TakeoverTapConfiguration = .default,
        healthLog: SafetyHealthLog = SafetyHealthLog(),
        clock: @escaping () -> Int = TakeoverTapHealthMonitor.monotonicMS
    ) {
        self.triggerSink = triggerSink
        self.authorization = authorization
        self.reenabler = reenabler
        self.configuration = configuration
        self.healthLog = healthLog
        self.clock = clock
        lock.withLockUnchecked { $0.lastChangeMS = clock() }
    }

    public static func monotonicMS() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }

    public func tapHealth(nowMS: Int) -> TapHealth {
        lock.withLockUnchecked { state in
            TapHealth(
                status: state.status,
                lastHeartbeatMS: state.lastHeartbeatMS,
                lastChangeMS: state.lastChangeMS,
                reenableAttempts: state.reenableAttempts,
                lastReenableMS: state.lastReenableMS
            )
        }
    }

    public var status: TapHealthStatus {
        lock.withLockUnchecked { $0.status }
    }

    /// Called by the dedicated run-loop timer. This is the liveness proof: an idle
    /// desktop produces no input events, so event arrival alone cannot prove health.
    public func noteTapAlive(atMS: Int? = nil) {
        let now = atMS ?? clock()
        lock.withLockUnchecked { state in
            if state.status == .unknown || state.status == .healthy {
                state.status = .healthy
                state.lastHeartbeatMS = now
                state.lastChangeMS = now
            }
        }
    }

    public func noteDisabled(_ status: TapHealthStatus, atMS: Int? = nil) {
        guard status == .disabledByTimeout
            || status == .disabledByUserInput
            || status == .unavailable else {
            return
        }
        let now = atMS ?? clock()
        lock.withLockUnchecked { state in
            state.status = status
            state.lastChangeMS = now
        }
        healthLog.record(.tapDisabled, reason: reason(for: status), atMS: now)
        triggerSink.takeoverTriggered(
            TakeoverTrigger(reason: reason(for: status)),
            detectedAtMS: now
        )
        attemptRecovery(atMS: now)
    }

    public func markUnavailable(atMS: Int? = nil) {
        let now = atMS ?? clock()
        lock.withLockUnchecked { state in
            state.status = .unavailable
            state.lastChangeMS = now
        }
        healthLog.record(.tapUnavailable, atMS: now)
        triggerSink.takeoverTriggered(
            TakeoverTrigger(reason: .tapDisabledByTimeout),
            detectedAtMS: now
        )
    }

    public func markWatchdogLoss(atMS: Int? = nil) {
        let now = atMS ?? clock()
        lock.withLockUnchecked { state in
            state.status = .unavailable
            state.lastChangeMS = now
        }
        healthLog.record(.tapWatchdogLoss, reason: .tapWatchdogLoss, atMS: now)
        triggerSink.takeoverTriggered(
            TakeoverTrigger(reason: .tapWatchdogLoss),
            detectedAtMS: now
        )
    }

    public func reportPermissionRevoked(atMS: Int? = nil) {
        let now = atMS ?? clock()
        let alreadyRevoked = lock.withLockUnchecked { state -> Bool in
            if state.status == .permissionRevoked { return true }
            state.status = .permissionRevoked
            state.lastChangeMS = now
            return false
        }
        guard !alreadyRevoked else { return }
        healthLog.record(.permissionLost, reason: .permissionRevoked, atMS: now)
        triggerSink.takeoverTriggered(
            TakeoverTrigger(reason: .permissionRevoked),
            detectedAtMS: now
        )
    }

    /// Periodic authorization probe used by the dedicated tap run-loop timer. A
    /// permission revoked while the tap is running is reported once and never
    /// auto-re-enabled.
    @discardableResult
    public func refreshAuthorization(atMS: Int? = nil) -> Bool {
        let now = atMS ?? clock()
        guard authorization.listenAccessGranted() else {
            reportPermissionRevoked(atMS: now)
            return false
        }
        return true
    }

    public func reportUnexpectedFocusSteal(atMS: Int? = nil) {
        let now = atMS ?? clock()
        triggerSink.takeoverTriggered(
            TakeoverTrigger(reason: .unexpectedFocusSteal),
            detectedAtMS: now
        )
    }

    public func reportScreenLocked(atMS: Int? = nil) {
        let now = atMS ?? clock()
        healthLog.record(.screenLocked, reason: .screenLocked, atMS: now)
        triggerSink.takeoverTriggered(
            TakeoverTrigger(reason: .screenLocked),
            detectedAtMS: now
        )
    }

    /// Re-enable is attempted only when Input Monitoring is still granted and the
    /// scope is valid. A revocation intentionally made by the user is never
    /// overridden; the monitor also refuses to re-enable from `.permissionRevoked`.
    public func attemptRecovery(atMS: Int? = nil) {
        let now = atMS ?? clock()
        guard authorization.listenAccessGranted() else {
            reportPermissionRevoked(atMS: now)
            return
        }
        let current = lock.withLockUnchecked { $0.status }
        guard current != .permissionRevoked else { return }
        guard authorization.canReenableTap(), let reenabler else { return }

        let allowed = lock.withLockUnchecked { state -> Bool in
            if let last = state.lastReenableMS, now - last < configuration.minReenableIntervalMS {
                return false
            }
            state.reenableAttempts += 1
            state.lastReenableMS = now
            return true
        }
        guard allowed else { return }

        if reenabler.reenableTap() {
            lock.withLockUnchecked { state in
                state.status = .unknown
                state.lastChangeMS = now
            }
            healthLog.record(.tapReenabled, atMS: now)
        } else {
            lock.withLockUnchecked { state in
                state.status = .unavailable
                state.lastChangeMS = now
            }
            healthLog.record(.tapUnavailable, atMS: now)
        }
    }

    private func reason(for status: TapHealthStatus) -> TakeoverReason {
        switch status {
        case .disabledByTimeout: return .tapDisabledByTimeout
        case .disabledByUserInput: return .tapDisabledByUserInput
        default: return .tapWatchdogLoss
        }
    }
}

// MARK: - Watchdog

/// Independent watchdog for a dead or wedged tap thread. It only acts while a run is
/// actively executing; a stale heartbeat outside a run is not a takeover event.
public final class TakeoverTapWatchdog {
    private let monitor: TakeoverTapHealthMonitor
    private let configuration: TakeoverTapConfiguration
    private let isAttentionActive: () -> Bool
    private let clock: () -> Int
    private let queue = DispatchQueue(label: "pip.takeover.watchdog", qos: .utility)
    private var timer: DispatchSourceTimer?

    public init(
        monitor: TakeoverTapHealthMonitor,
        configuration: TakeoverTapConfiguration = .default,
        isAttentionActive: @escaping () -> Bool,
        clock: @escaping () -> Int = TakeoverTapHealthMonitor.monotonicMS
    ) {
        self.monitor = monitor
        self.configuration = configuration
        self.isAttentionActive = isAttentionActive
        self.clock = clock
    }

    public func start() {
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(
            deadline: .now() + .milliseconds(configuration.maxHeartbeatAgeMS),
            repeating: .milliseconds(max(50, configuration.maxHeartbeatAgeMS / 2))
        )
        timer.setEventHandler { [weak self] in
            _ = self?.tick()
        }
        self.timer = timer
        timer.resume()
    }

    public func stop() {
        timer?.cancel()
        timer = nil
    }

    /// Returns true when this tick declared the tap lost.
    @discardableResult
    public func tick(nowMS: Int? = nil) -> Bool {
        guard isAttentionActive() else { return false }
        let now = nowMS ?? clock()
        let health = monitor.tapHealth(nowMS: now)
        guard health.status == .healthy else { return false }
        guard !health.isAutomationAllowed(
            nowMS: now,
            maxAgeMS: configuration.maxHeartbeatAgeMS
        ) else {
            return false
        }
        monitor.markWatchdogLoss(atMS: now)
        return true
    }
}

// MARK: - Live tap

public final class TakeoverEventTap: TapHealthProviding, FocusExpectationRegistering {
    private struct State {
        var started = false
        var attentionActive = false
        var expectedBundleIdentifier: String?
        var expectation: FocusExpectation?
        var runLoop: CFRunLoop?
        var timer: CFRunLoopTimer?
        var screenLockObserver: NSObjectProtocol?
    }

    public let configuration: TakeoverTapConfiguration
    public let healthMonitor: TakeoverTapHealthMonitor
    public let classifier = TakeoverEventClassifier()
    public let emergencyChordMatcher: EmergencyChordMatching

    private let clock: () -> Int
    private let tracker: ModifierAndButtonTracker?
    private let frontmostProbe: FrontmostApplicationProbing
    private let tapHandle: TapHandle
    private let lock = OSAllocatedUnfairLock(uncheckedState: State())

    public init(
        triggerSink: TakeoverTriggerSink,
        authorization: TapRecoveryAuthorization,
        tracker: ModifierAndButtonTracker?,
        healthLog: SafetyHealthLog = SafetyHealthLog(),
        configuration: TakeoverTapConfiguration = .default,
        emergencyChordMatcher: EmergencyChordMatching = EmergencyChordMatcher(),
        frontmostProbe: FrontmostApplicationProbing = WorkspaceFrontmostApplicationProbe(),
        clock: @escaping () -> Int = TakeoverEventTap.monotonicMS
    ) {
        let handle = TapHandle()
        self.tapHandle = handle
        self.configuration = configuration
        self.clock = clock
        self.tracker = tracker
        self.frontmostProbe = frontmostProbe
        self.emergencyChordMatcher = emergencyChordMatcher
        self.healthMonitor = TakeoverTapHealthMonitor(
            triggerSink: triggerSink,
            authorization: authorization,
            reenabler: handle,
            configuration: configuration,
            healthLog: healthLog,
            clock: clock
        )
    }

    public static func monotonicMS() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }

    public func tapHealth(nowMS: Int) -> TapHealth {
        healthMonitor.tapHealth(nowMS: nowMS)
    }

    // MARK: Attention and scoped focus

    public func setAttentionActive(_ active: Bool, expectedBundleIdentifier: String? = nil) {
        lock.withLockUnchecked { state in
            state.attentionActive = active
            if active {
                state.expectedBundleIdentifier = expectedBundleIdentifier
            } else {
                state.expectedBundleIdentifier = nil
                state.expectation = nil
            }
        }
    }

    public var isAttentionActive: Bool {
        lock.withLockUnchecked { $0.attentionActive }
    }

    public func expectFrontmost(
        bundleIdentifier: String,
        windowIdentifier: String?,
        untilMS: Int
    ) {
        lock.withLockUnchecked { state in
            state.expectation = FocusExpectation(
                bundleIdentifier: bundleIdentifier,
                windowIdentifier: windowIdentifier,
                untilMS: untilMS
            )
        }
    }

    public func clearFocusExpectation() {
        lock.withLockUnchecked { $0.expectation = nil }
    }

    /// Evaluates one observed frontmost app. Returns true when it was an unexpected
    /// steal and the safety sink was notified.
    @discardableResult
    public func noteFocusChange(
        frontmostBundleIdentifier: String?,
        windowIdentifier: String?,
        atMS: Int
    ) -> Bool {
        let (attention, expected, expectation) = lock.withLockUnchecked { state in
            (state.attentionActive, state.expectedBundleIdentifier, state.expectation)
        }
        let steal = FocusStealEvaluator.isUnexpectedSteal(
            frontmostBundleIdentifier: frontmostBundleIdentifier,
            expectedBundleIdentifier: expected,
            expectation: expectation,
            nowMS: atMS,
            attentionActive: attention
        )
        guard steal else { return false }
        healthMonitor.reportUnexpectedFocusSteal(atMS: atMS)
        return true
    }

    // MARK: Lifecycle

    public func start() {
        let shouldStart = lock.withLockUnchecked { state -> Bool in
            guard !state.started else { return false }
            state.started = true
            return true
        }
        guard shouldStart else { return }

        let observer = DistributedNotificationCenter.default.addObserver(
            forName: Notification.Name("com.apple.screenIsLocked"),
            object: nil,
            queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            self.healthMonitor.reportScreenLocked(atMS: self.clock())
        }
        lock.withLockUnchecked { $0.screenLockObserver = observer }

        let thread = Thread { [weak self] in
            self?.runTapLoop()
        }
        thread.name = "pip.takeover.tap"
        thread.qualityOfService = .userInteractive
        thread.stackSize = 512 * 1_024
        thread.start()
    }

    public func stop() {
        let (loop, observer) = lock.withLockUnchecked { state -> (CFRunLoop?, NSObjectProtocol?) in
            let loop = state.runLoop
            let observer = state.screenLockObserver
            state.started = false
            state.screenLockObserver = nil
            state.runLoop = nil
            return (loop, observer)
        }
        if let observer {
            DistributedNotificationCenter.default.removeObserver(observer)
        }
        if let loop {
            CFRunLoopStop(loop)
        }
    }

    private func runTapLoop() {
        autoreleasepool {
            guard let tap = CGEvent.tapCreate(
                tap: .cgSessionEventTap,
                place: .headInsertEventTap,
                options: .listenOnly,
                eventsOfInterest: Self.eventMask,
                callback: takeoverTapCallback,
                userInfo: Unmanaged.passUnretained(self).toOpaque()
            ) else {
                healthMonitor.markUnavailable(atMS: clock())
                return
            }
            tapHandle.set(tap)
            guard let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0) else {
                healthMonitor.markUnavailable(atMS: clock())
                return
            }
            let loop = CFRunLoopGetCurrent()
            lock.withLockUnchecked { state in
                state.runLoop = loop
            }
            CFRunLoopAddSource(loop, source, .commonModes)

            let interval = max(0.05, configuration.heartbeatIntervalMS / 1_000)
            let timer = CFRunLoopTimerCreateWithHandler(
                kCFAllocatorDefault,
                CFAbsoluteTimeGetCurrent() + interval,
                interval,
                0,
                0
            ) { [weak self] _ in
                guard let self else { return }
                let now = self.clock()
                guard self.healthMonitor.refreshAuthorization(atMS: now) else { return }
                self.healthMonitor.noteTapAlive(atMS: now)
                self.pollFocus(nowMS: now)
            }
            lock.withLockUnchecked { state in
                state.timer = timer
            }
            if let timer {
                CFRunLoopAddTimer(loop, timer, .commonModes)
            }

            CGEvent.tapEnable(tap: tap, enable: true)
            healthMonitor.noteTapAlive(atMS: clock())
            CFRunLoopRun()

            if let timer {
                CFRunLoopTimerInvalidate(timer)
            }
            CFRunLoopRemoveSource(loop, source, .commonModes)
            CGEvent.tapEnable(tap: tap, enable: false)
            tapHandle.set(nil)
            lock.withLockUnchecked { state in
                state.timer = nil
            }
        }
    }

    private func pollFocus(nowMS: Int) {
        guard isAttentionActive else { return }
        let frontmost = frontmostProbe.frontmostBundleIdentifier()
        _ = noteFocusChange(
            frontmostBundleIdentifier: frontmost,
            windowIdentifier: frontmostProbe.frontmostWindowIdentifier(),
            atMS: nowMS
        )
    }

    // MARK: Callback

    /// Bounded callback. It allocates at most one small observation and performs no
    /// I/O, no waiting and no recording of the event stream.
    fileprivate func handleTapEvent(type: CGEventType, event: CGEvent, atMS now: Int) {
        switch type {
        case .tapDisabledByTimeout:
            healthMonitor.noteDisabled(.disabledByTimeout, atMS: now)
            return
        case .tapDisabledByUserInput:
            healthMonitor.noteDisabled(.disabledByUserInput, atMS: now)
            return
        default:
            break
        }

        let stampedOrigin = HIDEventStamp.decode(
            event.getIntegerValueField(.eventSourceUserData)
        )
        let attention = isAttentionActive

        // Keep physical held-input observation bounded and independent of the task
        // admission latch. It only stores modifier/button identity, never characters.
        if stampedOrigin == nil, attention, let tracker {
            updatePhysicalHeldInput(type: type, event: event, tracker: tracker)
        }

        guard attention else { return }
        guard let eventClass = Self.eventClass(for: type) else { return }

        let isEmergencyChord: Bool
        if stampedOrigin == nil, type == .keyDown {
            isEmergencyChord = emergencyChordMatcher.matches(
                flags: event.flags,
                keyIdentity: UInt16(
                    truncatingIfNeeded: event.getIntegerValueField(.keyboardEventKeycode)
                )
            )
        } else {
            isEmergencyChord = false
        }

        let input = TapInputEvent(
            timestampMS: now,
            eventClass: eventClass,
            pipOrigin: stampedOrigin,
            isEmergencyChord: isEmergencyChord
        )
        let observation = classifier.observation(for: input)
        guard let trigger = classifier.trigger(for: observation) else { return }
        // `observation` is intentionally not stored anywhere; only the coarse trigger
        // reaches the safety latch.
        route(trigger: trigger, atMS: now)
    }

    private func route(trigger: TakeoverTrigger, atMS: Int) {
        healthMonitor.triggerSinkForward(trigger, detectedAtMS: atMS)
    }

    private func updatePhysicalHeldInput(
        type: CGEventType,
        event: CGEvent,
        tracker: ModifierAndButtonTracker
    ) {
        switch type {
        case .flagsChanged:
            tracker.observePhysicalModifiers(flags: event.flags)
        case .leftMouseDown, .leftMouseUp, .leftMouseDragged:
            tracker.observePhysicalButton(
                .left,
                isDown: type != .leftMouseUp,
                at: DesktopLocation(x: Double(event.location.x), y: Double(event.location.y))
            )
        case .rightMouseDown, .rightMouseUp, .rightMouseDragged:
            tracker.observePhysicalButton(
                .right,
                isDown: type != .rightMouseUp,
                at: DesktopLocation(x: Double(event.location.x), y: Double(event.location.y))
            )
        case .otherMouseDown, .otherMouseUp, .otherMouseDragged:
            tracker.observePhysicalButton(
                .middle,
                isDown: type != .otherMouseUp,
                at: DesktopLocation(x: Double(event.location.x), y: Double(event.location.y))
            )
        default:
            break
        }
    }

    private static func eventClass(for type: CGEventType) -> TakeoverEventClass? {
        switch type {
        case .keyDown, .flagsChanged:
            return .keyDown
        case .leftMouseDown, .leftMouseUp, .rightMouseDown, .rightMouseUp,
             .otherMouseDown, .otherMouseUp:
            return .mouseButton
        case .mouseMoved, .leftMouseDragged, .rightMouseDragged, .otherMouseDragged:
            return .mouseMove
        case .scrollWheel:
            return .scroll
        default:
            return nil
        }
    }

    private static let eventMask: CGEventMask = {
        let types: [CGEventType] = [
            .keyDown, .keyUp, .flagsChanged,
            .leftMouseDown, .leftMouseUp, .leftMouseDragged,
            .rightMouseDown, .rightMouseUp, .rightMouseDragged,
            .otherMouseDown, .otherMouseUp, .otherMouseDragged,
            .mouseMoved, .scrollWheel,
            .tapDisabledByTimeout, .tapDisabledByUserInput
        ]
        return types.reduce(CGEventMask(0)) { mask, type in
            mask | (CGEventMask(1) << CGEventMask(type.rawValue))
        }
    }()
}

// MARK: - C callback

private func takeoverTapCallback(
    _ proxy: CGEventTapProxy,
    _ type: CGEventType,
    _ event: CGEvent,
    _ refcon: UnsafeMutableRawPointer?
) -> Unmanaged<CGEvent>? {
    _ = proxy
    guard let refcon else { return Unmanaged.passUnretained(event) }
    let tap = Unmanaged<TakeoverEventTap>.fromOpaque(refcon).takeUnretainedValue()
    tap.handleTapEvent(
        type: type,
        event: event,
        atMS: Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    )
    return Unmanaged.passUnretained(event)
}

// MARK: - Tap handle

/// Owns the `CFMachPort` used for recovery. The health monitor holds this stable
/// object, so re-enable never needs a reference cycle back to the tap class.
private final class TapHandle: TapReenabling {
    private let lock = OSAllocatedUnfairLock<CFMachPort?>(uncheckedState: nil)

    func set(_ tap: CFMachPort?) {
        lock.withLockUnchecked { $0 = tap }
    }

    func reenableTap() -> Bool {
        let current = lock.withLockUnchecked { $0 }
        guard let current else { return false }
        CGEvent.tapEnable(tap: current, enable: true)
        return true
    }
}

// MARK: - Health monitor trigger forwarding

extension TakeoverTapHealthMonitor {
    /// Keeps the monitor's sink private while letting the tap route classified input
    /// triggers through the same path as health triggers.
    fileprivate func triggerSinkForward(_ trigger: TakeoverTrigger, detectedAtMS: Int) {
        triggerSink.takeoverTriggered(trigger, detectedAtMS: detectedAtMS)
    }
}
