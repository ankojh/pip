// Synthetic capture+dispatch integration scaffold for M3·2.
//
// It wires the production safety latch, gate, tracker, actuator and telemetry around
// an in-memory sink and a synthetic capture frame counter. No real screen capture,
// permission, window or desktop effect happens here. Native macOS evidence still
// requires the hardware fault suite; these tests exercise merged contracts.

import Foundation
import XCTest
import PipSchema
@testable import PipShell

final class IntegrationClock {
    private let lock = NSLock()
    private var value: Int

    init(_ start: Int = 1_000) { value = start }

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
}

final class IntegrationReleasePoster: HeldInputReleasePosting {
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

final class IntegrationSink: HIDEventPosting {
    let stamp = HIDEventStamp(origin: .actuator, nonce: 7)
    private let lock = NSLock()
    private var _classes: [String] = []
    private var _count = 0
    var onEvent: ((Int) -> Void)?

    var classes: [String] {
        lock.lock()
        defer { lock.unlock() }
        return _classes
    }

    var postedEventCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _count
    }

    func post(_ event: HIDPostEvent, admission: () -> Bool) -> HIDPostResult {
        guard admission() else {
            return HIDPostResult(postedEventCount: 0, suppressed: true)
        }
        let label: String
        switch event {
        case .move: label = "move"
        case .mouseDown: label = "mouse_down"
        case .mouseUp: label = "mouse_up"
        case .scroll: label = "scroll"
        case .unicodeText: label = "unicode_text"
        case .keyDown: label = "key_down"
        case .keyUp: label = "key_up"
        case .modifierDown: label = "modifier_down"
        case .modifierUp: label = "modifier_up"
        case .pasteShortcut: label = "paste"
        case .focusWindow: label = "focus_window"
        case .raiseApp: label = "raise_app"
        }
        var next = 0
        lock.lock()
        _classes.append(label)
        _count += 1
        next = _count
        lock.unlock()
        onEvent?(next)
        return HIDPostResult(postedEventCount: 1)
    }

    func isSecureEventInputEnabled() -> Bool { false }
}

final class IntegrationPermissionProvider: ActuatorPermissionProviding {
    var accessibility: PermissionStatus = .granted
    var listen: PermissionStatus = .granted

    func actuatorPermissions(nowMS: Int) -> ActuatorPermissionSnapshot {
        ActuatorPermissionSnapshot(
            capturedAtMS: nowMS,
            screenRecording: .granted,
            accessibility: accessibility,
            inputMonitoringListen: listen,
            inputMonitoringPost: accessibility
        )
    }
}

final class IntegrationTapHealth: TapHealthProviding {
    var health: TapHealth

    init(atMS: Int) {
        self.health = TapHealth(
            status: .healthy,
            lastHeartbeatMS: atMS,
            lastChangeMS: atMS,
            reenableAttempts: 0,
            lastReenableMS: nil
        )
    }

    func tapHealth(nowMS: Int) -> TapHealth { health }

    func refresh(atMS: Int) {
        health = TapHealth(
            status: .healthy,
            lastHeartbeatMS: atMS,
            lastChangeMS: atMS,
            reenableAttempts: 0,
            lastReenableMS: nil
        )
    }
}

final class IntegrationPasteboard: PasteboardAccess {
    var text: String? = "prior"
    var count = 1
    func currentChangeCount() -> Int { count }
    func snapshot() -> PasteboardSnapshot? {
        PasteboardSnapshot(
            changeCount: count,
            items: [PasteboardItemSnapshot(values: ["public.utf8-plain-text": Data((text ?? "").utf8)])]
        )
    }
    func writeText(_ text: String) -> Bool {
        self.text = text
        count += 1
        return true
    }
    func restore(_ snapshot: PasteboardSnapshot) -> Bool {
        text = String(
            data: snapshot.items.first?.values["public.utf8-plain-text"] ?? Data(),
            encoding: .utf8
        )
        count += 1
        return true
    }
    func clearContents() -> Bool {
        text = nil
        count += 1
        return true
    }
}

final class IntegrationDragResolver: DragPlanResolving {
    var plan: DragPlan?
    func dragPlan(for intent: DispatchIntent, start: DesktopLocation) -> DragPlan? { plan }
}

final class NativeIntegrationHarness {
    static let displayId = "disp_integration"
    static let windowId = "win_integration"
    static let bundleId = "com.example.integration"
    static let observationHash = String(repeating: "c", count: 64)
    static let geometryEpoch = 3

    let clock: IntegrationClock
    let poster: IntegrationReleasePoster
    let tracker: ModifierAndButtonTracker
    let sink: IntegrationSink
    let permissions: IntegrationPermissionProvider
    let tapHealth: IntegrationTapHealth
    let safety: NativeSafetyController
    let stability: StaticStabilityCheckProvider
    let registry: SingleUseDispatchRegistry
    let displayed: InMemoryDisplayedApprovalRegistry
    let modeGuard: ExecutionModeGuard
    let clipboard: ClipboardCoordinator
    let pasteboard: IntegrationPasteboard
    let dragResolver: IntegrationDragResolver
    let audit: ActuatorAuditLog
    let gate: PreDispatchGate
    let actuator: HIDActuator

    var sessionId: String

    init(sessionId: String = "ses_integration_a") {
        self.sessionId = sessionId
        let clock = IntegrationClock(1_000)
        self.clock = clock
        let poster = IntegrationReleasePoster()
        self.poster = poster
        let tracker = ModifierAndButtonTracker(poster: poster, clock: { clock.nowMS })
        self.tracker = tracker
        let sink = IntegrationSink()
        self.sink = sink
        let permissions = IntegrationPermissionProvider()
        self.permissions = permissions
        let tapHealth = IntegrationTapHealth(atMS: 990)
        self.tapHealth = tapHealth
        let pasteboard = IntegrationPasteboard()
        self.pasteboard = pasteboard
        let clipboard = ClipboardCoordinator(pasteboard: pasteboard, restoreDelayMS: 0)
        self.clipboard = clipboard
        let dragResolver = IntegrationDragResolver()
        self.dragResolver = dragResolver
        let displayed = InMemoryDisplayedApprovalRegistry()
        self.displayed = displayed
        let registry = SingleUseDispatchRegistry()
        self.registry = registry
        let modeGuard = ExecutionModeGuard()
        self.modeGuard = modeGuard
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
                frontmostBundleIdentifier: Self.bundleId,
                frontmostWindowId: Self.windowId,
                activeDisplayId: Self.displayId,
                geometryEpoch: Self.geometryEpoch,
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
            dispatchRegistry: registry,
            clock: { clock.nowMS }
        )
        self.gate = gate
        let actuator = HIDActuator(
            safety: safety,
            gate: gate,
            sink: sink,
            tracker: tracker,
            clipboard: clipboard,
            dragResolver: dragResolver,
            auditLog: audit,
            clock: { clock.nowMS }
        )
        self.actuator = actuator
        arm()
    }

    func arm() {
        _ = safety.rearm(permissionsValid: true, freshObservation: true)
        modeGuard.setMode(.boundedAutonomy)
        modeGuard.bindSession(sessionId: sessionId, generation: safety.generation)
        refresh()
    }

    func refresh() {
        tapHealth.refresh(atMS: clock.nowMS - 5)
        permissions.accessibility = .granted
        permissions.listen = .granted
        stability.result = StabilityCheckResult(
            snapshot: StabilitySnapshot(
                capturedAtMS: clock.nowMS - 5,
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

    var runtime: ActuatorRuntimeContext {
        ActuatorRuntimeContext(
            sessionId: sessionId,
            generation: safety.generation,
            geometryEpoch: Self.geometryEpoch,
            expectedFrontmostBundleIdentifier: Self.bundleId
        )
    }

    func makeIntent(
        actionType: ActionType,
        target: [String: JSONValue]? = nil,
        payload: [String: JSONValue]? = nil,
        dispatchId: String
    ) throws -> DispatchIntent {
        let generation = safety.generation
        let proposalWire: [String: JSONValue] = [
            "schema_version": .string(SchemaV1.version),
            "proposal_id": .string("prop_integration"),
            "run_id": .string("run_integration"),
            "step_id": .string("step_integration"),
            "observation_id": .string("obs_integration"),
            "observation_hash": .string(Self.observationHash),
            "generation": .int(generation),
            "action_type": .string(actionType.rawValue),
            "target": target.map { .object($0) } ?? .null,
            "payload": payload.map { .object($0) } ?? .null,
            "expected_visible_change": .string("integration fixture change"),
            "rationale": Self.absent
        ]
        let proposal: Proposal = try Self.decode(Proposal.self, proposalWire)
        let targetHash = try CanonicalProposalHash.targetHash(proposal.target)
        let payloadHash = try CanonicalProposalHash.payloadHash(proposal.payload)
        let intentWire: [String: JSONValue] = [
            "schema_version": .string(SchemaV1.version),
            "intent_id": .string("intent_integration"),
            "dispatch_id": .string(dispatchId),
            "session_id": .string(sessionId),
            "run_id": .string("run_integration"),
            "step_id": .string("step_integration"),
            "generation": .int(generation),
            "proposal": try Self.jsonValue(proposal),
            "observation_hash": .string(Self.observationHash),
            "observation_age_ms": .int(80),
            "geometry_epoch": .int(Self.geometryEpoch),
            "scoped_window_id": .string(Self.windowId),
            "focus_state": .string(FocusState.focused.rawValue),
            "target_hash": .string(targetHash),
            "payload_hash": .string(payloadHash),
            "approval_grant": .null,
            "created_at_monotonic_ms": .int(1_000)
        ]
        return try Self.decode(DispatchIntent.self, intentWire)
    }

    func handle() -> ActuatorHandle? {
        modeGuard.bindSession(sessionId: sessionId, generation: safety.generation)
        return modeGuard.issueHandle(
            for: .boundedAutonomy,
            sessionId: sessionId,
            generation: safety.generation
        )
    }

    func dispatch(_ intent: DispatchIntent) throws -> DispatchAck {
        guard let handle = handle() else {
            throw NSError(domain: "NativeIntegrationHarness", code: 1)
        }
        return try actuator.dispatch(intent, handle: handle, runtime: runtime)
    }

    static var absent: JSONValue {
        .object([
            "absent_reason": .string(AbsentReason.notApplicable.rawValue),
            "field_hint": .null,
            "type_hint": .null
        ])
    }

    static func pointTarget(x: Double = 200, y: Double = 180) -> [String: JSONValue] {
        [
            "coordinates": .object([
                "display_id": .string(displayId),
                "space": .string(CoordinateSpace.desktopPoints.rawValue),
                "point": .object(["x": .double(x), "y": .double(y)]),
                "display_bounds": .object([
                    "x": .double(0), "y": .double(0),
                    "width": .double(1_512), "height": .double(982)
                ])
            ]),
            "region": .null,
            "element_ref": .null
        ]
    }

    static func decode<T: Decodable>(_ type: T.Type, _ wire: [String: JSONValue]) throws -> T {
        let data = try JSONEncoder().encode(JSONValue.object(wire))
        return try JSONDecoder().decode(T.self, from: data)
    }

    static func jsonValue<T: Encodable>(_ value: T) throws -> JSONValue {
        let data = try JSONEncoder().encode(value)
        return try JSONDecoder().decode(JSONValue.self, from: data)
    }
}
