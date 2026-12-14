// Shared synthetic fixtures for the M3·2 actuator/safety tests.
//
// Nothing here captures a screen, requests a permission, opens a window, posts a real
// HID event or calls a model. A recording sink stands in for CoreGraphics, a fake
// pasteboard stands in for NSPasteboard, and every timestamp is controlled.

import Foundation
import XCTest
import PipSchema
@testable import PipShell

// MARK: - Clock

final class TestClock {
    private let lock = NSLock()
    private var value: Int

    init(_ start: Int = 1_000) {
        self.value = start
    }

    var nowMS: Int {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    func advance(_ milliseconds: Int) {
        lock.lock()
        defer { lock.unlock() }
        value += milliseconds
    }

    func set(_ milliseconds: Int) {
        lock.lock()
        defer { lock.unlock() }
        value = milliseconds
    }
}

// MARK: - Permissions and tap health

final class FakePermissionProvider: ActuatorPermissionProviding {
    var snapshot: ActuatorPermissionSnapshot

    init(
        accessibility: PermissionStatus = .granted,
        listen: PermissionStatus = .granted,
        post: PermissionStatus = .granted,
        screen: PermissionStatus = .granted,
        atMS: Int = 1_000
    ) {
        self.snapshot = ActuatorPermissionSnapshot(
            capturedAtMS: atMS,
            screenRecording: screen,
            accessibility: accessibility,
            inputMonitoringListen: listen,
            inputMonitoringPost: post
        )
    }

    func actuatorPermissions(nowMS: Int) -> ActuatorPermissionSnapshot {
        snapshot
    }
}

final class FakeTapHealthProvider: TapHealthProviding {
    var health: TapHealth

    init(health: TapHealth = FakeTapHealthProvider.healthy(atMS: 990)) {
        self.health = health
    }

    func tapHealth(nowMS: Int) -> TapHealth {
        health
    }

    static func healthy(atMS: Int) -> TapHealth {
        TapHealth(
            status: .healthy,
            lastHeartbeatMS: atMS,
            lastChangeMS: atMS,
            reenableAttempts: 0,
            lastReenableMS: nil
        )
    }
}

// MARK: - Release poster / pasteboard / secure field

final class RecordingReleasePoster: HeldInputReleasePosting {
    private let lock = NSLock()
    private var _modifiers: [HeldModifier] = []
    private var _buttons: [HeldMouseButton] = []

    var modifiers: [HeldModifier] {
        lock.lock()
        defer { lock.unlock() }
        return _modifiers
    }

    var buttons: [HeldMouseButton] {
        lock.lock()
        defer { lock.unlock() }
        return _buttons
    }

    func postModifierRelease(_ modifier: HeldModifier) {
        lock.lock()
        defer { lock.unlock() }
        _modifiers.append(modifier)
    }

    func postMouseButtonRelease(_ button: HeldMouseButton, at point: DesktopLocation?) {
        lock.lock()
        defer { lock.unlock() }
        _buttons.append(button)
    }
}

final class FakePasteboard: PasteboardAccess {
    private let lock = NSLock()
    private var storedSnapshot: PasteboardSnapshot
    private var changeCount: Int = 1
    private var text: String?
    var failWrites = false
    var failRestore = false

    init(initialText: String = "invented prior clipboard content") {
        self.text = initialText
        self.storedSnapshot = PasteboardSnapshot(
            changeCount: 0,
            items: [PasteboardItemSnapshot(values: ["public.utf8-plain-text": Data(initialText.utf8)])]
        )
    }

    var currentText: String? {
        lock.lock()
        defer { lock.unlock() }
        return text
    }

    func currentChangeCount() -> Int {
        lock.lock()
        defer { lock.unlock() }
        return changeCount
    }

    func snapshot() -> PasteboardSnapshot? {
        lock.lock()
        defer { lock.unlock() }
        return PasteboardSnapshot(changeCount: changeCount, items: storedSnapshot.items)
    }

    func writeText(_ text: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !failWrites else { return false }
        self.text = text
        changeCount += 1
        return true
    }

    func restore(_ snapshot: PasteboardSnapshot) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !failRestore else { return false }
        storedSnapshot = snapshot
        text = String(
            data: snapshot.items.first?.values["public.utf8-plain-text"] ?? Data(),
            encoding: .utf8
        )
        changeCount += 1
        return true
    }

    func clearContents() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        text = nil
        changeCount += 1
        return true
    }
}

final class FakeSecureFieldProbe: SecureFieldProbing {
    var state: SecureFieldState = .unknown
    func focusedFieldState() -> SecureFieldState { state }
}

// MARK: - Recording HID sink

/// Records only coarse event classes, counts and click counts. It deliberately does
/// not store typed text; the privacy fixture asserts that the text never survives in
/// the sink, the audit log or its export.
final class RecordingEventSink: HIDEventPosting {
    let stamp: HIDEventStamp
    private let lock = NSLock()

    private var _classes: [String] = []
    private var _postedEventCount = 0
    private var _textUnits: [Int] = []
    private var _failed = false

    var onEvent: ((Int) -> Void)?
    var failOnEvent: Int?

    init(stamp: HIDEventStamp = HIDEventStamp(origin: .actuator, nonce: 42)) {
        self.stamp = stamp
    }

    var classes: [String] {
        lock.lock()
        defer { lock.unlock() }
        return _classes
    }

    var postedEventCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _postedEventCount
    }

    var textUnits: [Int] {
        lock.lock()
        defer { lock.unlock() }
        return _textUnits
    }

    var didFail: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _failed
    }

    func post(_ event: HIDPostEvent, admission: () -> Bool) -> HIDPostResult {
        switch event {
        case .unicodeText(let text):
            return postUnicode(units: Array(text.utf16), admission: admission)
        case .scroll:
            return postOne(label: "scroll", admission: admission)
        case .move:
            return postOne(label: "move", admission: admission)
        case .mouseDown(let button, _, let clickCount):
            return postOne(label: "mouse_down_\(button.rawValue)_\(clickCount)", admission: admission)
        case .mouseUp(let button, _, let clickCount):
            return postOne(label: "mouse_up_\(button.rawValue)_\(clickCount)", admission: admission)
        case .keyDown(_, let modifiers):
            return postOne(label: "key_down_\(modifierLabel(modifiers))", admission: admission)
        case .keyUp(_, let modifiers):
            return postOne(label: "key_up_\(modifierLabel(modifiers))", admission: admission)
        case .modifierDown(let modifier, _):
            return postOne(label: "modifier_down_\(modifier.rawValue)", admission: admission)
        case .modifierUp(let modifier, _):
            return postOne(label: "modifier_up_\(modifier.rawValue)", admission: admission)
        case .pasteShortcut:
            return postOne(label: "paste_shortcut", admission: admission)
        case .focusWindow:
            return postOne(label: "focus_window", admission: admission)
        case .raiseApp:
            return postOne(label: "raise_app", admission: admission)
        }
    }

    func isSecureEventInputEnabled() -> Bool { false }

    // MARK: Internals

    private func postUnicode(units: [UInt16], admission: () -> Bool) -> HIDPostResult {
        guard !units.isEmpty else { return HIDPostResult(postedEventCount: 0) }
        var offset = 0
        var posted = 0
        while offset < units.count {
            let count = min(20, units.count - offset)
            guard admission() else {
                return HIDPostResult(postedEventCount: posted, suppressed: true)
            }
            if let result = maybeFail(posted: posted) { return result }
            record(label: "unicode_text", textUnits: count)
            posted += 1
            offset += count

            guard admission() else {
                return HIDPostResult(postedEventCount: posted, suppressed: true)
            }
            if let result = maybeFail(posted: posted) { return result }
            record(label: "unicode_text_up", textUnits: 0)
            posted += 1
        }
        return HIDPostResult(postedEventCount: posted)
    }

    private func postOne(label: String, admission: () -> Bool) -> HIDPostResult {
        guard admission() else {
            return HIDPostResult(postedEventCount: 0, suppressed: true)
        }
        lock.lock()
        let next = _postedEventCount + 1
        lock.unlock()
        if let result = maybeFail(posted: next - 1) { return result }
        record(label: label, textUnits: nil)
        return HIDPostResult(postedEventCount: 1)
    }

    private func maybeFail(posted: Int) -> HIDPostResult? {
        lock.lock()
        let failAt = failOnEvent
        lock.unlock()
        guard let failAt, posted + 1 >= failAt else { return nil }
        lock.lock()
        _failed = true
        lock.unlock()
        return HIDPostResult(postedEventCount: 0, failed: true)
    }

    private func record(label: String, textUnits: Int?) {
        var count = 0
        lock.lock()
        _classes.append(label)
        _postedEventCount += 1
        count = _postedEventCount
        if let textUnits, textUnits > 0 {
            _textUnits.append(textUnits)
        }
        lock.unlock()
        onEvent?(count)
    }

    private func modifierLabel(_ modifiers: Set<HeldModifier>) -> String {
        modifiers.map(\.rawValue).sorted().joined(separator: "+")
    }
}

// MARK: - Drag / focus expectations

final class StaticDragResolver: DragPlanResolving {
    var plan: DragPlan?
    func dragPlan(for intent: DispatchIntent, start: DesktopLocation) -> DragPlan? {
        plan
    }
}

final class FakeFocusExpectations: FocusExpectationRegistering {
    private let lock = NSLock()
    private var _last: FocusExpectation?
    private var _cleared = 0

    var last: FocusExpectation? {
        lock.lock()
        defer { lock.unlock() }
        return _last
    }

    var clearCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _cleared
    }

    func expectFrontmost(bundleIdentifier: String, windowIdentifier: String?, untilMS: Int) {
        lock.lock()
        defer { lock.unlock() }
        _last = FocusExpectation(
            bundleIdentifier: bundleIdentifier,
            windowIdentifier: windowIdentifier,
            untilMS: untilMS
        )
    }

    func clearFocusExpectation() {
        lock.lock()
        defer { lock.unlock() }
        _last = nil
        _cleared += 1
    }
}

// MARK: - Harness

final class ActuatorHarness {
    static let sessionId = "ses_m3_test"
    static let observationId = "obs_m3_test"
    static let displayId = "disp_m3_main"
    static let windowId = "win_m3_test"
    static let bundleId = "com.example.invented"
    static let geometryEpoch = 7
    static let observationHash = String(repeating: "a", count: 64)

    let clock: TestClock
    let releasePoster: RecordingReleasePoster
    let tracker: ModifierAndButtonTracker
    let permissions: FakePermissionProvider
    let tapHealth: FakeTapHealthProvider
    let displayed: InMemoryDisplayedApprovalRegistry
    let dispatchRegistry: SingleUseDispatchRegistry
    let modeGuard: ExecutionModeGuard
    let sink: RecordingEventSink
    let pasteboard: FakePasteboard
    let clipboard: ClipboardCoordinator
    let secureProbe: FakeSecureFieldProbe
    let secureGuard: SecureFieldGuard
    let dragResolver: StaticDragResolver
    let focusExpectations: FakeFocusExpectations
    let audit: ActuatorAuditLog
    let safety: NativeSafetyController
    let stability: StaticStabilityCheckProvider
    let gate: PreDispatchGate
    let actuator: HIDActuator

    init() {
        let clock = TestClock(1_000)
        self.clock = clock
        let releasePoster = RecordingReleasePoster()
        self.releasePoster = releasePoster
        let tracker = ModifierAndButtonTracker(
            poster: releasePoster,
            clock: { clock.nowMS }
        )
        self.tracker = tracker
        let permissions = FakePermissionProvider()
        self.permissions = permissions
        let tapHealth = FakeTapHealthProvider()
        self.tapHealth = tapHealth
        let displayed = InMemoryDisplayedApprovalRegistry()
        self.displayed = displayed
        let dispatchRegistry = SingleUseDispatchRegistry()
        self.dispatchRegistry = dispatchRegistry
        let modeGuard = ExecutionModeGuard()
        self.modeGuard = modeGuard
        let sink = RecordingEventSink()
        self.sink = sink
        let pasteboard = FakePasteboard()
        self.pasteboard = pasteboard
        let clipboard = ClipboardCoordinator(pasteboard: pasteboard, restoreDelayMS: 0)
        self.clipboard = clipboard
        let secureProbe = FakeSecureFieldProbe()
        self.secureProbe = secureProbe
        let secureGuard = SecureFieldGuard(
            probe: secureProbe,
            secureEventInput: { false }
        )
        self.secureGuard = secureGuard
        let dragResolver = StaticDragResolver()
        self.dragResolver = dragResolver
        let focusExpectations = FakeFocusExpectations()
        self.focusExpectations = focusExpectations
        let audit = ActuatorAuditLog()
        self.audit = audit
        let safety = NativeSafetyController(
            heldInputCleanup: tracker,
            additionalCleanup: [clipboard],
            telemetry: CutoffLatencyTelemetry(),
            healthLog: SafetyHealthLog(),
            clock: { clock.nowMS }
        )
        self.safety = safety
        let stability = StaticStabilityCheckProvider(
            snapshot: StabilitySnapshot(
                capturedAtMS: 990,
                frontmostBundleIdentifier: ActuatorHarness.bundleId,
                frontmostWindowId: ActuatorHarness.windowId,
                activeDisplayId: ActuatorHarness.displayId,
                geometryEpoch: ActuatorHarness.geometryEpoch,
                scopedWindowVisible: true,
                scopedWindowIsFrontmost: true,
                localPatchShiftPoints: 0
            )
        )
        self.stability = stability
        let gate = PreDispatchGate(
            safety: safety,
            tapHealth: tapHealth,
            permissions: permissions,
            modeGuard: modeGuard,
            stability: stability,
            displayedContent: displayed,
            dispatchRegistry: dispatchRegistry,
            clock: { clock.nowMS }
        )
        self.gate = gate
        let actuator = HIDActuator(
            safety: safety,
            gate: gate,
            sink: sink,
            tracker: tracker,
            clipboard: clipboard,
            secureFieldGuard: secureGuard,
            dragResolver: dragResolver,
            focusExpectation: focusExpectations,
            auditLog: audit,
            clock: { clock.nowMS }
        )
        self.actuator = actuator
        modeGuard.setMode(.step)
        _ = safety.rearm(permissionsValid: true, freshObservation: true)
        modeGuard.bindSession(sessionId: Self.sessionId, generation: safety.generation)
        refreshLiveHealth()
    }

    var runtime: ActuatorRuntimeContext {
        ActuatorRuntimeContext(
            sessionId: Self.sessionId,
            generation: safety.generation,
            geometryEpoch: Self.geometryEpoch,
            expectedFrontmostBundleIdentifier: Self.bundleId
        )
    }

    func issueHandle(mode: ActuatorExecutionMode = .step) -> ActuatorHandle? {
        modeGuard.setMode(mode)
        modeGuard.bindSession(sessionId: Self.sessionId, generation: safety.generation)
        return modeGuard.issueHandle(
            for: mode,
            sessionId: Self.sessionId,
            generation: safety.generation
        )
    }

    func refreshLiveHealth() {
        tapHealth.health = FakeTapHealthProvider.healthy(atMS: clock.nowMS - 10)
        permissions.snapshot = ActuatorPermissionSnapshot(
            capturedAtMS: clock.nowMS,
            screenRecording: .granted,
            accessibility: .granted,
            inputMonitoringListen: .granted,
            inputMonitoringPost: .granted
        )
        stability.result = StabilityCheckResult(
            snapshot: StabilitySnapshot(
                capturedAtMS: clock.nowMS - 10,
                frontmostBundleIdentifier: Self.bundleId,
                frontmostWindowId: Self.windowId,
                activeDisplayId: Self.displayId,
                geometryEpoch: Self.geometryEpoch,
                scopedWindowVisible: true,
                scopedWindowIsFrontmost: true,
                localPatchShiftPoints: 0
            ),
            verdict: .stable
        )
    }

    /// Re-arm after a cutoff and bind a fresh generation, as the app does after a
    /// fresh observation.
    func rearm() {
        _ = safety.rearm(permissionsValid: true, freshObservation: true)
        modeGuard.bindSession(sessionId: Self.sessionId, generation: safety.generation)
        refreshLiveHealth()
    }

    // MARK: Intent factory

    func makeIntent(
        actionType: ActionType,
        target: [String: JSONValue]? = nil,
        payload: [String: JSONValue]? = nil,
        dispatchId: String = "dsp_m3_test",
        withApproval: Bool = true
    ) throws -> DispatchIntent {
        let generation = safety.generation
        let targetValue = target.map { JSONValue.object($0) } ?? .null
        let payloadValue = payload.map { JSONValue.object($0) } ?? .null
        let proposalWire: [String: JSONValue] = [
            "schema_version": .string(SchemaV1.version),
            "proposal_id": .string("prop_m3_test"),
            "run_id": .string("run_m3_test"),
            "step_id": .string("step_m3_test"),
            "observation_id": .string(Self.observationId),
            "observation_hash": .string(Self.observationHash),
            "generation": .int(generation),
            "action_type": .string(actionType.rawValue),
            "target": targetValue,
            "payload": payloadValue,
            "expected_visible_change": .string("the invented fixture changes visibly"),
            "rationale": Self.absentNotApplicable
        ]
        let proposal = try Self.decode(Proposal.self, from: proposalWire)
        let targetHash = try CanonicalProposalHash.targetHash(proposal.target)
        let payloadHash = try CanonicalProposalHash.payloadHash(proposal.payload)

        var grantValue: JSONValue = .null
        if withApproval {
            let presentation = try ApprovalPresentation(
                proposalId: proposal.proposalId,
                observationId: proposal.observationId,
                observationHash: Self.observationHash,
                sessionId: Self.sessionId,
                generation: generation,
                dispatchId: dispatchId,
                boundTargetHash: targetHash,
                boundPayloadHash: payloadHash,
                destination: "Invented app · target",
                payload: Self.displayedPayload(proposal: proposal),
                safeDetail: "invented fixture",
                ruleId: "test.rule",
                ruleSummary: "the invented fixture asks for approval",
                policyVersion: "test-1",
                policyVerdict: .ask,
                grantedAtMS: 900,
                expiresAtMS: 60_000
            )
            let grant = try presentation.mintGrant(nowMS: 1_000, grantId: "grant_m3_test")
            displayed.record(
                dispatchId: dispatchId,
                fingerprint: presentation.displayedContentFingerprint
            )
            grantValue = try Self.jsonValue(grant)
        }

        let intentWire: [String: JSONValue] = [
            "schema_version": .string(SchemaV1.version),
            "intent_id": .string("intent_m3_test"),
            "dispatch_id": .string(dispatchId),
            "session_id": .string(Self.sessionId),
            "run_id": .string("run_m3_test"),
            "step_id": .string("step_m3_test"),
            "generation": .int(generation),
            "proposal": try Self.jsonValue(proposal),
            "observation_hash": .string(Self.observationHash),
            "observation_age_ms": .int(100),
            "geometry_epoch": .int(Self.geometryEpoch),
            "scoped_window_id": .string(Self.windowId),
            "focus_state": .string(FocusState.focused.rawValue),
            "target_hash": .string(targetHash),
            "payload_hash": .string(payloadHash),
            "approval_grant": grantValue,
            "created_at_monotonic_ms": .int(1_000)
        ]
        let intent = try Self.decode(DispatchIntent.self, from: intentWire)
        try intent.validate()
        return intent
    }

    func dispatch(
        _ intent: DispatchIntent,
        mode: ActuatorExecutionMode = .step
    ) throws -> DispatchAck {
        guard let handle = issueHandle(mode: mode) else {
            throw NSError(
                domain: "ActuatorHarness",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "mode \(mode.rawValue) issued no handle"]
            )
        }
        return try actuator.dispatch(intent, handle: handle, runtime: runtime)
    }

    // MARK: Mutation helpers

    func mutatingIntent(
        _ intent: DispatchIntent,
        _ mutate: (inout [String: JSONValue]) -> Void
    ) throws -> DispatchIntent {
        var wire = try Self.jsonObject(intent)
        mutate(&wire)
        return try Self.decode(DispatchIntent.self, from: wire)
    }

    func mutatingGrant(
        _ intent: DispatchIntent,
        _ mutate: (inout [String: JSONValue]) -> Void
    ) throws -> DispatchIntent {
        var wire = try Self.jsonObject(intent)
        guard let grantValue = wire["approval_grant"],
              case .object(var grant) = grantValue else {
            throw NSError(domain: "ActuatorHarness", code: 2)
        }
        mutate(&grant)
        wire["approval_grant"] = .object(grant)
        return try Self.decode(DispatchIntent.self, from: wire)
    }

    func mutatingProposal(
        _ intent: DispatchIntent,
        _ mutate: (inout [String: JSONValue]) -> Void
    ) throws -> DispatchIntent {
        var wire = try Self.jsonObject(intent)
        guard let proposalValue = wire["proposal"],
              case .object(var proposal) = proposalValue else {
            throw NSError(domain: "ActuatorHarness", code: 3)
        }
        mutate(&proposal)
        wire["proposal"] = .object(proposal)
        return try Self.decode(DispatchIntent.self, from: wire)
    }

    // MARK: Wire helpers

    static var absentNotApplicable: JSONValue {
        .object([
            "absent_reason": .string(AbsentReason.notApplicable.rawValue),
            "field_hint": .null,
            "type_hint": .null
        ])
    }

    static func desktopPointTarget(
        x: Double = 420,
        y: Double = 318,
        displayId: String = ActuatorHarness.displayId
    ) -> [String: JSONValue] {
        [
            "coordinates": .object([
                "display_id": .string(displayId),
                "space": .string(CoordinateSpace.desktopPoints.rawValue),
                "point": .object(["x": .double(x), "y": .double(y)]),
                "display_bounds": .object([
                    "x": .double(0),
                    "y": .double(0),
                    "width": .double(1_512),
                    "height": .double(982)
                ])
            ]),
            "region": .null,
            "element_ref": .null
        ]
    }

    static func regionTarget(
        x: Double = 100,
        y: Double = 100,
        width: Double = 40,
        height: Double = 20
    ) -> [String: JSONValue] {
        [
            "coordinates": .null,
            "region": .object([
                "x": .double(x),
                "y": .double(y),
                "width": .double(width),
                "height": .double(height)
            ]),
            "element_ref": .null
        ]
    }

    static func textPayload(_ text: String) -> [String: JSONValue] {
        [
            "text": .string(text),
            "keys": .null,
            "duration_ms": absentNotApplicable,
            "scroll_dx": absentNotApplicable,
            "scroll_dy": absentNotApplicable
        ]
    }

    static func keysPayload(_ keys: [String]) -> [String: JSONValue] {
        [
            "text": absentNotApplicable,
            "keys": .array(keys.map { .string($0) }),
            "duration_ms": absentNotApplicable,
            "scroll_dx": absentNotApplicable,
            "scroll_dy": absentNotApplicable
        ]
    }

    static func scrollPayload(dx: Double = 0, dy: Double = -120) -> [String: JSONValue] {
        [
            "text": absentNotApplicable,
            "keys": .null,
            "duration_ms": absentNotApplicable,
            "scroll_dx": .double(dx),
            "scroll_dy": .double(dy)
        ]
    }

    static func displayedPayload(proposal: Proposal) -> String {
        if let text = proposal.payload?.text.resolved {
            return text
        }
        if let keys = proposal.payload?.keys {
            return keys.joined(separator: "+")
        }
        return proposal.actionType.rawValue
    }

    private static func decode<T: Decodable>(_ type: T.Type, from wire: [String: JSONValue]) throws -> T {
        let data = try JSONEncoder().encode(JSONValue.object(wire))
        return try JSONDecoder().decode(T.self, from: data)
    }

    static func jsonValue<T: Encodable>(_ value: T) throws -> JSONValue {
        let data = try JSONEncoder().encode(value)
        return try JSONDecoder().decode(JSONValue.self, from: data)
    }

    static func jsonObject<T: Encodable>(_ value: T) throws -> [String: JSONValue] {
        let data = try JSONEncoder().encode(value)
        guard case .object(let object) = try JSONDecoder().decode(JSONValue.self, from: data) else {
            throw NSError(domain: "ActuatorHarness", code: 4)
        }
        return object
    }
}
