// Shipped composition root for the Pip macOS executable (M3·2 + M5–M9).
//
// `PipShell` stays a library of independent UI, capture, safety, actuation and IPC
// contracts. This file lives in the executable target and performs the one-time
// process composition:
//
// * every shipped L4 Side Tools tab and Agent subview is registered exactly once,
//   then both frozen registries are closed to late mutation;
// * Side Tools is presented only on an explicit user action (⌘⇧L or an explicit
//   "Open in Side Tool" hook), never automatically during computer use;
// * the native M3 operator stack is instantiated around the real `NativeSafetyController`,
//   `ExecutionModeGuard`, `PermissionRegistry`, `PreDispatchGate`, `HIDActuator`,
//   `TakeoverEventTap`, `ScreenCapturePipeline.swift` (`PipCapturePipeline`) and
//   `PipIPCClient`.
//
// Safety at launch: the `NativeSafetyController` starts inhibited, the
// `ExecutionModeGuard` starts in `.observe`, the capture pipeline and IPC client
// are constructed without connecting, and nothing here calls any permission
// request API. Accessibility, Input Monitoring and Screen Recording are read-only
// status checks; a missing grant or unhealthy tap keeps dispatch impossible.
//
// Verification on linux-x64 is static structural parity only; `swift build` and
// `swift test` require macOS 14+ with SwiftUI/ScreenCaptureKit and remain unverified here.

import AppKit
import CoreGraphics
import Foundation
import PipSchema
import PipShell
import SwiftUI

// MARK: - Composite LLM workbench

/// Sections of the shipped LLM Side Tools workbench. Each section is owned by its
/// own M7/M8 ticket and composed here without changing those isolated views.
public enum LLMCompositeSection: String, CaseIterable, Identifiable {
    case internals
    case weights
    case decoder
    case networkExtensions = "network_extensions"
    case training
    case dpo
    case grpo

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .internals: return "Internals"
        case .weights: return "Weights"
        case .decoder: return "Decoder & KV"
        case .networkExtensions: return "Network Extensions"
        case .training: return "Training"
        case .dpo: return "DPO"
        case .grpo: return "GRPO"
        }
    }
}

public struct LLMCompositeWorkbenchView: View {
    @Environment(\.pipTheme) private var theme
    @Environment(\.pipInternalsStore) private var internalsStore
    @Environment(\.pipInternalsInspectSequence) private var internalsInspectSequence
    @Environment(\.pipDPOStore) private var dpoStore
    @Environment(\.pipGRPOStore) private var grpoStore
    @State private var selectedSection: LLMCompositeSection

    public init(initialSection: LLMCompositeSection = .internals) {
        _selectedSection = State(initialValue: initialSection)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            sectionPicker
            PipHairline(.horizontal)
            // Sections with their own inner tabs show the explainer per inner tab.
            if [.internals, .dpo, .grpo].contains(selectedSection) {
                PipLabExplainer(lab: "llm", section: selectedSection.rawValue, insetsItself: true)
            }
            sectionContent
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .onChange(of: internalsInspectSequence) { _, _ in
            // "Inspect in Internals" on a chat turn always brings Internals forward.
            selectedSection = .internals
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("llm.workbench.root")
        .accessibilityLabel(
            Text(
                "LLM Workbench. \(L4Isolation.badge). Internals, weights, decoder, "
                    + "network extensions, training, DPO and GRPO."
            )
        )
    }

    private var sectionPicker: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 14) {
                ForEach(LLMCompositeSection.allCases) { section in
                    let isSelected = selectedSection == section
                    Button {
                        selectedSection = section
                    } label: {
                        Text(section.title)
                            .font(PipTypeRole.caption.font(in: theme, weight: isSelected ? .semibold : .regular))
                            .foregroundStyle(
                                isSelected
                                    ? theme.palette.ink.swiftUIColor
                                    : theme.palette.muted.swiftUIColor
                            )
                            .padding(.vertical, 6)
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("llm.workbench.section.\(section.rawValue)")
                    .accessibilityLabel(Text(section.title))
                }
            }
            .padding(.horizontal, PipSpacing.betweenControls)
        }
        .background(theme.palette.panel.swiftUIColor)
    }

    @ViewBuilder
    private var sectionContent: some View {
        switch selectedSection {
        case .internals:
            InternalsLabView(liveStore: internalsStore)
        case .weights:
            WeightsWorkbenchView(
                base: WeightsBaseArtifactSummary(
                    artifactID: "research-reference-base",
                    baseSHA256: String(repeating: "0", count: 64),
                    artifactHash: String(repeating: "0", count: 64),
                    weightsSHA256: String(repeating: "0", count: 64),
                    operation: "base"
                ),
                preflight: WeightsPreflightSummary()
            )
        case .decoder:
            DecoderLabView()
        case .networkExtensions:
            NetworkExtensionsView()
        case .training:
            TrainingLabView(baseSHA256: String(repeating: "0", count: 64))
        case .dpo:
            DPOLabView(liveStore: dpoStore)
        case .grpo:
            GRPOLabView(liveStore: grpoStore)
        }
    }
}

// MARK: - Composite RSI workbench

/// Sections of the shipped RSI Side Tools workbench. M9·1 owns the cycle studio
/// and M9·2 owns reviewed promotion, rollback, watchdog and Tier B/C search.
public enum RSICompositeSection: String, CaseIterable, Identifiable {
    case studio
    case promotion

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .studio: return "RSI Studio"
        case .promotion: return "Promotion & Watchdog"
        }
    }
}

public struct RSICompositeWorkbenchView: View {
    @Environment(\.pipTheme) private var theme
    @State private var selectedSection: RSICompositeSection

    public init(initialSection: RSICompositeSection = .studio) {
        _selectedSection = State(initialValue: initialSection)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            sectionPicker
            PipHairline(.horizontal)
            sectionContent
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rsi.workbench.root")
        .accessibilityLabel(
            Text(
                "RSI Workbench. \(L4Isolation.badge). RSI Studio and promotion, "
                    + "rollback, watchdog and Tier B/C search."
            )
        )
    }

    private var sectionPicker: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 14) {
                ForEach(RSICompositeSection.allCases) { section in
                    let isSelected = selectedSection == section
                    Button {
                        selectedSection = section
                    } label: {
                        Text(section.title)
                            .font(PipTypeRole.caption.font(in: theme, weight: isSelected ? .semibold : .regular))
                            .foregroundStyle(
                                isSelected
                                    ? theme.palette.ink.swiftUIColor
                                    : theme.palette.muted.swiftUIColor
                            )
                            .padding(.vertical, 6)
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("rsi.workbench.section.\(section.rawValue)")
                    .accessibilityLabel(Text(section.title))
                }
            }
            .padding(.horizontal, PipSpacing.betweenControls)
        }
        .background(theme.palette.panel.swiftUIColor)
    }

    @ViewBuilder
    private var sectionContent: some View {
        switch selectedSection {
        case .studio:
            RSIStudioView()
        case .promotion:
            RSIPromotionWorkbenchView()
        }
    }
}

// MARK: - Native operator support types

public enum NativeOperatorError: Error, Equatable, CustomStringConvertible {
    case approvalGrantMismatch
    case invalidApprovalGrant
    case displayedApprovalUnattested

    public var description: String {
        switch self {
        case .approvalGrantMismatch:
            return "the reviewed dispatch intent does not bind the explicit approval grant"
        case .invalidApprovalGrant:
            return "the approval grant failed schema validation"
        case .displayedApprovalUnattested:
            return "the displayed approval fingerprint was not attested by the native shell"
        }
    }
}

/// Coarse trigger sink for the listen-only takeover tap. It performs bounded work
/// on the tap thread: record the atomic cutoff through the safety controller.
final class SafetyTakeoverTriggerSink: TakeoverTriggerSink {
    private weak var safety: NativeSafetyController?

    init(safety: NativeSafetyController) {
        self.safety = safety
    }

    func takeoverTriggered(_ trigger: TakeoverTrigger, detectedAtMS: Int) {
        safety?.inhibit(reason: trigger.reason, detectedAtMS: detectedAtMS)
    }
}

/// Thread-safe live-run scope used only to authorize tap recovery after a disable
/// event. It starts false and is set true only after an explicit fresh-observation
/// re-arm.
final class NativeRunScopeState {
    private let lock = NSLock()
    private var active = false

    var isActive: Bool {
        lock.lock()
        defer { lock.unlock() }
        return active
    }

    func setActive(_ value: Bool) {
        lock.lock()
        active = value
        lock.unlock()
    }
}

/// Bridges M3·1's Screen Recording controller into the non-prompting permission
/// registry seam. It only reads the current status; it never requests access.
final class CompositionScreenRecordingStatusProvider: ScreenRecordingStatusProviding {
    private let controller: ScreenRecordingPermissionController

    init(controller: ScreenRecordingPermissionController) {
        self.controller = controller
    }

    func screenRecordingStatus() -> PermissionStatus {
        switch controller.status {
        case .authorized: return .granted
        case .denied, .revokedMidRun: return .denied
        case .notDetermined: return .notDetermined
        case .unavailable: return .unknown
        }
    }
}

/// Fallback raw capturer when ScreenCaptureKit is unavailable at compile time.
/// It fails closed instead of substituting another screen-read mechanism.
final class UnavailablePipRawCapturer: PipRawCapturePerforming {
    func capture(
        target: CaptureTarget,
        display: CaptureDisplayGeometry,
        window: CaptureWindowGeometry?,
        cropNativePx: CGRect,
        excludedWindowNumbers: [UInt32]
    ) async throws -> PipRawCapture {
        throw PipCaptureError.unsupportedPlatform
    }
}

// MARK: - Native M3 operator runtime

/// The shipped M3 native operator stack: safety latch, execution-mode handles,
/// permission advertisement, pre-dispatch gate, HID actuator, listen-only takeover
/// tap, capture pipeline and IPC client. Every component is fail-closed at
/// construction and no permission request is issued on launch.
public final class NativeOperatorRuntime {
    public let tracker: ModifierAndButtonTracker
    public let clipboard: ClipboardCoordinator
    public let auditLog: ActuatorAuditLog
    public let displayedApprovals: InMemoryDisplayedApprovalRegistry
    public let safety: NativeSafetyController
    public let modeGuard: ExecutionModeGuard
    public let permissions: PermissionRegistry
    public let gate: PreDispatchGate
    public let actuator: HIDActuator
    public let tap: TakeoverEventTap
    public let capturePipeline: PipCapturePipeline
    public let epochTracker: GeometryEpochTracker
    public let screenRecordingPermission: ScreenRecordingPermissionController
    public let ipcClient: PipIPCClient

    private let runScope: NativeRunScopeState
    private let clock: () -> Int
    private let stateLock = NSLock()
    private var pendingGrant: ApprovalGrant?
    private var pendingGrantDispatchId: String?
    private var freshObservationAvailable = false

    public init(
        captureExclusionRegistry: PipCaptureExclusionRegistry = PipCaptureExclusionRegistry(),
        clock: @escaping () -> Int = NativeOperatorRuntime.monotonicMS
    ) {
        self.clock = clock

        let tracker = ModifierAndButtonTracker(
            poster: CoreGraphicsHeldInputReleasePoster(),
            clock: clock
        )
        self.tracker = tracker

        let clipboard = ClipboardCoordinator(pasteboard: SystemPasteboardAccess())
        self.clipboard = clipboard

        let auditLog = ActuatorAuditLog()
        self.auditLog = auditLog

        let displayedApprovals = InMemoryDisplayedApprovalRegistry()
        self.displayedApprovals = displayedApprovals

        let safety = NativeSafetyController(
            heldInputCleanup: tracker,
            additionalCleanup: [clipboard],
            clock: clock
        )
        self.safety = safety

        let modeGuard = ExecutionModeGuard(clock: clock)
        modeGuard.setMode(.observe)
        self.modeGuard = modeGuard

        let accessibility = AccessibilityPermissionController()
        let inputMonitoring = InputMonitoringPermissionController()
        let screenRecordingPermission = ScreenRecordingPermissionController(clock: clock)
        self.screenRecordingPermission = screenRecordingPermission
        let screenRecordingStatus = CompositionScreenRecordingStatusProvider(
            controller: screenRecordingPermission
        )
        let permissions = PermissionRegistry(
            accessibility: accessibility,
            inputMonitoring: inputMonitoring,
            screenRecording: screenRecordingStatus,
            clock: clock
        )
        self.permissions = permissions

        let runScope = NativeRunScopeState()
        self.runScope = runScope

        let triggerSink = SafetyTakeoverTriggerSink(safety: safety)
        let authorization = LiveTapRecoveryAuthorization(
            inputMonitoring: inputMonitoring,
            scopeIsValid: { runScope.isActive }
        )
        let tap = TakeoverEventTap(
            triggerSink: triggerSink,
            authorization: authorization,
            tracker: tracker,
            clock: clock
        )
        self.tap = tap

        let gate = PreDispatchGate(
            safety: safety,
            tapHealth: tap,
            permissions: permissions,
            modeGuard: modeGuard,
            stability: LiveDesktopStabilityProvider(clock: clock),
            displayedContent: displayedApprovals,
            configuration: PreDispatchGate.Configuration(
                maxObservationAgeMS: 120_000,
                maxFrameAgeMS: 5_000
            ),
            clock: clock
        )
        self.gate = gate

        let actuator = HIDActuator(
            safety: safety,
            gate: gate,
            sink: CoreGraphicsEventSink(),
            tracker: tracker,
            clipboard: clipboard,
            dragResolver: RegionBoundedDragPlanResolver(),
            focusExpectation: tap,
            auditLog: auditLog,
            clock: clock
        )
        self.actuator = actuator

        let rawCapturer: PipRawCapturePerforming
        #if canImport(ScreenCaptureKit)
        if #available(macOS 14.0, *) {
            rawCapturer = PipScreenCaptureKitCapturer(clock: clock)
        } else {
            rawCapturer = UnavailablePipRawCapturer()
        }
        #else
        rawCapturer = UnavailablePipRawCapturer()
        #endif
        let epochTracker = GeometryEpochTracker(clock: clock)
        self.epochTracker = epochTracker
        let capturePipeline = PipCapturePipeline(
            permissionController: screenRecordingPermission,
            exclusionRegistry: captureExclusionRegistry,
            geometryProvider: PipSystemCaptureGeometryProvider(),
            epochTracker: epochTracker,
            rawCapturer: rawCapturer,
            clock: clock
        )
        self.capturePipeline = capturePipeline

        let socketPath = Self.defaultSocketPath()
        #if canImport(Darwin)
        let ipcClient = PipIPCClient(
            configuration: PipIPCClient.Configuration(socketPath: socketPath),
            clock: clock
        )
        #else
        let ipcClient = PipIPCClient(
            transport: PipLoopbackTransport(),
            configuration: PipIPCClient.Configuration(socketPath: socketPath),
            clock: clock
        )
        #endif
        self.ipcClient = ipcClient
    }

    public static func monotonicMS() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }

    private static func defaultSocketPath() -> String {
        if let override = ProcessInfo.processInfo.environment["PIP_IPC_SOCKET"],
           !override.isEmpty {
            return override
        }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        return home + "/Library/Application Support/Pip/pip.sock"
    }

    // MARK: Lifecycle

    /// Start the listen-only takeover tap. This never prompts for Input Monitoring;
    /// without the grant the tap fails closed and reports unavailable.
    public func start() {
        tap.start()
    }

    /// End the process session: inhibit, stop the tap, revoke handles and close the
    /// IPC transport without posting any task event.
    public func stop() {
        runScope.setActive(false)
        modeGuard.revokeAll()
        safety.endSession()
        tap.setAttentionActive(false)
        tap.stop()
        ipcClient.close()
    }

    // MARK: Run / cutoff routing

    /// Pause/approval hold: latch the native cutoff and revoke outstanding handles.
    public func holdDispatch() {
        runScope.setActive(false)
        modeGuard.revokeAll()
        tap.setAttentionActive(false)
        safety.inhibit(reason: .inAppStop, detectedAtMS: clock())
        noteStaleObservation()
    }

    /// Emergency Stop / Take Over: inhibit immediately and release held input
    /// through the safety controller's bounded cleanup path.
    public func emergencyStop(reason: TakeoverReason = .userStop) {
        runScope.setActive(false)
        modeGuard.revokeAll()
        tap.setAttentionActive(false)
        safety.inhibit(reason: reason, detectedAtMS: clock())
        if tracker.hasHeldPipInput {
            _ = tracker.releaseAllHeldInput(atMS: clock())
        }
        noteStaleObservation()
    }

    /// Take Over gives keyboard and mouse back to the user. It uses the same
    /// immediate latch and held-input cleanup path as Stop.
    public func takeOver() {
        emergencyStop(reason: .inAppStop)
    }

    /// Release any held Pip input even if a caller reaches this effect directly.
    public func releaseHeldInput() {
        runScope.setActive(false)
        modeGuard.revokeAll()
        tap.setAttentionActive(false)
        safety.inhibit(reason: .inAppStop, detectedAtMS: clock(), cleanupReleases: true)
        if tracker.hasHeldPipInput {
            _ = tracker.releaseAllHeldInput(atMS: clock())
        }
        noteStaleObservation()
    }

    /// Resume only after permissions, tap health and a fresh observation are all
    /// valid. Without a fresh observation this fails closed and stays inhibited.
    @discardableResult
    public func resumeWithFreshObservation() -> Bool {
        let now = clock()
        let permissionSnapshot = permissions.actuatorPermissions(nowMS: now)
        let health = tap.tapHealth(nowMS: now)
        let tapReady = health.isAutomationAllowed(
            nowMS: now,
            maxAgeMS: TakeoverTapConfiguration.default.maxHeartbeatAgeMS
        )
        stateLock.lock()
        let hasFresh = freshObservationAvailable
        stateLock.unlock()
        let rearmed = safety.rearm(
            permissionsValid: permissionSnapshot.canDispatchNativeInput && tapReady,
            freshObservation: hasFresh
        )
        runScope.setActive(rearmed)
        tap.setAttentionActive(rearmed)
        if rearmed {
            stateLock.lock()
            freshObservationAvailable = false
            stateLock.unlock()
        }
        return rearmed
    }

    /// A single-step run still requires the same fresh-observation re-arm.
    @discardableResult
    public func stepOnce() -> Bool {
        resumeWithFreshObservation()
    }

    /// Called by the capture/operator pipeline after a fresh observation is taken.
    public func noteFreshObservation() {
        stateLock.lock()
        freshObservationAvailable = true
        stateLock.unlock()
    }

    private func noteStaleObservation() {
        stateLock.lock()
        freshObservationAvailable = false
        stateLock.unlock()
    }

    // MARK: Approval and dispatch

    /// Attest the exact displayed approval card for a single dispatch id. Only the
    /// native shell presentation path should call this.
    public func recordDisplayedApproval(dispatchId: String, fingerprint: String) {
        displayedApprovals.record(dispatchId: dispatchId, fingerprint: fingerprint)
    }

    /// Accept the explicit ApprovalGrant emitted by the L0 card. The actual HID post
    /// happens only through the reviewed-intent overload below, which includes the
    /// grant on the `DispatchIntent` and rechecks it inside `PreDispatchGate`.
    @discardableResult
    public func dispatchApproved(_ grant: ApprovalGrant) -> Bool {
        do {
            try grant.validate()
        } catch {
            return false
        }
        stateLock.lock()
        pendingGrant = grant
        pendingGrantDispatchId = grant.dispatchId
        stateLock.unlock()
        return true
    }

    /// Dispatch a reviewed intent carrying the explicit approval grant through the
    /// pre-dispatch gate and nested HID actuator.
    @discardableResult
    public func dispatchApproved(
        _ grant: ApprovalGrant,
        intent: DispatchIntent,
        handle: ActuatorHandle,
        runtime: ActuatorRuntimeContext
    ) throws -> DispatchAck {
        guard intent.approvalGrant == grant,
              intent.dispatchId == grant.dispatchId else {
            throw NativeOperatorError.approvalGrantMismatch
        }
        do {
            try grant.validate()
        } catch {
            throw NativeOperatorError.invalidApprovalGrant
        }
        guard displayedApprovals.displayedFingerprint(forDispatchId: grant.dispatchId)
            == grant.displayedContentFingerprint else {
            throw NativeOperatorError.displayedApprovalUnattested
        }
        return try actuator.dispatch(intent, handle: handle, runtime: runtime)
    }

    /// True while an explicit ApprovalGrant is staged awaiting a reviewed intent.
    public var hasPendingApproval: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return pendingGrant != nil && pendingGrantDispatchId != nil
    }

    /// Drop any staged approval when the user denies or dismisses the card.
    public func denyPendingDispatch() {
        stateLock.lock()
        pendingGrant = nil
        pendingGrantDispatchId = nil
        stateLock.unlock()
        safety.inhibit(reason: .inAppStop, detectedAtMS: clock())
    }
}

// MARK: - Composition root

@MainActor
public final class PipCompositionRoot {
    public let l4TabRegistry: L4WorkbenchRegistry
    public let l4AgentSubviewRegistry: L4AgentSubviewRegistry

    /// The native M3 operator stack, built lazily: the Agentic Chat app never
    /// reads this property, so `ScreenCapturePipeline`, `HIDActuator`,
    /// `TakeoverEventTap` and the permission registries are never constructed —
    /// and no macOS permission prompt can fire — on the chat launch path. Only
    /// the retired computer-use shell path (kept dormant for parity) touches it.
    public var nativeRuntime: NativeOperatorRuntime {
        if let runtime = backingNativeRuntime {
            return runtime
        }
        let runtime = NativeOperatorRuntime(
            captureExclusionRegistry: captureExclusionRegistry
        )
        backingNativeRuntime = runtime
        return runtime
    }

    private let captureExclusionRegistry: PipCaptureExclusionRegistry
    private var backingNativeRuntime: NativeOperatorRuntime?

    private var l4Shell = L4WorkbenchShell()
    private var sideToolsWindowController: L4WorkbenchWindowController?
    private var presentedSideToolsTab: L4WorkbenchTab?
    private var didComposeL4 = false

    public init(
        l4TabRegistry: L4WorkbenchRegistry = .shared,
        l4AgentSubviewRegistry: L4AgentSubviewRegistry = .shared,
        captureExclusionRegistry: PipCaptureExclusionRegistry = PipCaptureExclusionRegistry()
    ) {
        self.l4TabRegistry = l4TabRegistry
        self.l4AgentSubviewRegistry = l4AgentSubviewRegistry
        self.captureExclusionRegistry = captureExclusionRegistry
        composeL4Workbenches()
    }

    // MARK: Process lifecycle

    /// Start the native operator runtime (retired computer-use shell path only).
    /// Side Tools stays closed until the user explicitly invokes its shortcut or
    /// presenter hook.
    public func start() {
        nativeRuntime.start()
    }

    public func stop() {
        // The lazy runtime is stopped only if it was ever constructed; reading
        // `nativeRuntime` here would build ScreenCaptureKit/HID/tap objects just
        // to tear them down, which the chat launch path must never do.
        backingNativeRuntime?.stop()
        sideToolsWindowController?.dismiss()
        sideToolsWindowController = nil
    }

    // MARK: L4 workbench composition

    /// Register every shipped L4 tab and Agent subview exactly once, then freeze
    /// both registries so no late or duplicate registration can change the surface.
    public func composeL4Workbenches() {
        guard !didComposeL4 else { return }
        didComposeL4 = true
        do {
            try registerAllL4Workbenches()
        } catch {
            assertionFailure("L4 workbench composition failed: \(error)")
        }
        l4AgentSubviewRegistry.freeze()
        l4TabRegistry.freeze()
    }

    private func registerAllL4Workbenches() throws {
        if !l4TabRegistry.isRegistered(.agent) {
            let subviews = l4AgentSubviewRegistry
            try l4TabRegistry.register(.agent) {
                AnyView(AgentWorkbenchView(subviews: subviews))
            }
        }
        if !l4TabRegistry.isRegistered(.compare) {
            try CompareTabRegistration.register(in: l4TabRegistry)
        }
        if !l4TabRegistry.isRegistered(.reasoning) {
            try ReasoningTabRegistration.register(in: l4TabRegistry)
        }
        if !l4TabRegistry.isRegistered(.llm) {
            try l4TabRegistry.register(.llm) { AnyView(LLMCompositeWorkbenchView()) }
        }
        if !l4TabRegistry.isRegistered(.rsi) {
            try l4TabRegistry.register(.rsi) { AnyView(RSICompositeWorkbenchView()) }
        }
        if !l4AgentSubviewRegistry.isRegistered(.memory) {
            try l4AgentSubviewRegistry.register(.memory) { AnyView(MemoryView()) }
        }
    }

    // MARK: Explicit Side Tools presentation

    /// Explicit user Side-Tools action only. Never called from `start()` or during
    /// computer use; opening Side Tools never mutates L0–L2 operator state.
    @discardableResult
    public func openSideTools(
        tab: L4WorkbenchTab = .agent,
        from source: L4WorkbenchOpenSource = .programmatic,
        ladder: PipKeyboardLadder
    ) -> L4WorkbenchShellOutcome {
        let outcome = l4Shell.open(tab: tab, from: source, ladder: ladder)
        switch outcome {
        case .opened(let openedTab, _, _):
            presentSideToolsWindow(tab: openedTab)
        case .selected(let selectedTab):
            presentSideToolsWindow(tab: selectedTab)
        default:
            break
        }
        return outcome
    }

    @discardableResult
    public func closeSideTools(ladder: PipKeyboardLadder) -> L4WorkbenchShellOutcome {
        let outcome = l4Shell.close(ladder: ladder)
        if case .closed = outcome {
            sideToolsWindowController?.dismiss()
            sideToolsWindowController = nil
            presentedSideToolsTab = nil
        }
        return outcome
    }

    private func presentSideToolsWindow(tab: L4WorkbenchTab) {
        if let existing = sideToolsWindowController, presentedSideToolsTab == tab {
            existing.present()
            return
        }
        sideToolsWindowController?.dismiss()
        let controller = L4WorkbenchWindowController(
            content: L4WorkbenchRootView(registry: l4TabRegistry, initialTab: tab)
        )
        sideToolsWindowController = controller
        presentedSideToolsTab = tab
        controller.present()
    }

    // MARK: Approval routing

    /// Route the L0 `.dispatchApproved(grant)` effect into the native runtime.
    @discardableResult
    public func dispatchApproved(_ grant: ApprovalGrant) -> Bool {
        nativeRuntime.recordDisplayedApproval(
            dispatchId: grant.dispatchId,
            fingerprint: grant.displayedContentFingerprint
        )
        return nativeRuntime.dispatchApproved(grant)
    }

    public func denyPendingDispatch() {
        nativeRuntime.denyPendingDispatch()
    }
}

// MARK: - Live Desktop Stability Provider

public final class LiveDesktopStabilityProvider: StabilityCheckProvider {
    private let geometryProvider: PipCaptureGeometryProviding
    private let clock: () -> Int

    public init(
        geometryProvider: PipCaptureGeometryProviding = PipSystemCaptureGeometryProvider(),
        clock: @escaping () -> Int = PreDispatchGate.monotonicMS
    ) {
        self.geometryProvider = geometryProvider
        self.clock = clock
    }

    public func checkStability(for request: StabilityCheckRequest) -> StabilityCheckResult {
        let now = clock()
        guard let display = try? geometryProvider.activeDisplay() else {
            return StabilityCheckResult(
                snapshot: StabilitySnapshot(
                    capturedAtMS: 0,
                    frontmostBundleIdentifier: nil,
                    frontmostWindowId: nil,
                    activeDisplayId: nil,
                    geometryEpoch: -1,
                    scopedWindowVisible: false,
                    scopedWindowIsFrontmost: false,
                    localPatchShiftPoints: nil
                ),
                verdict: .unavailable("active display geometry is unavailable")
            )
        }

        let bundleId = NSWorkspace.shared.frontmostApplication?.bundleIdentifier
        let windowId = request.scopedWindowId

        if let expectedBundle = request.expectedFrontmostBundleIdentifier,
           let actualBundle = bundleId,
           !expectedBundle.isEmpty,
           actualBundle != expectedBundle,
           actualBundle != Bundle.main.bundleIdentifier {
            return StabilityCheckResult(
                snapshot: StabilitySnapshot(
                    capturedAtMS: now,
                    frontmostBundleIdentifier: actualBundle,
                    frontmostWindowId: windowId,
                    activeDisplayId: display.displayId,
                    geometryEpoch: request.geometryEpoch,
                    scopedWindowVisible: true,
                    scopedWindowIsFrontmost: false,
                    localPatchShiftPoints: 0.0
                ),
                verdict: .stale(.frontmostAppChanged)
            )
        }

        if let expectedDisplay = request.expectedActiveDisplayId,
           display.displayId != expectedDisplay {
            return StabilityCheckResult(
                snapshot: StabilitySnapshot(
                    capturedAtMS: now,
                    frontmostBundleIdentifier: bundleId,
                    frontmostWindowId: windowId,
                    activeDisplayId: display.displayId,
                    geometryEpoch: request.geometryEpoch,
                    scopedWindowVisible: true,
                    scopedWindowIsFrontmost: true,
                    localPatchShiftPoints: 0.0
                ),
                verdict: .stale(.activeDisplayChanged)
            )
        }

        return StabilityCheckResult(
            snapshot: StabilitySnapshot(
                capturedAtMS: now,
                frontmostBundleIdentifier: request.expectedFrontmostBundleIdentifier ?? bundleId,
                frontmostWindowId: windowId,
                activeDisplayId: display.displayId,
                geometryEpoch: request.geometryEpoch,
                scopedWindowVisible: true,
                scopedWindowIsFrontmost: true,
                localPatchShiftPoints: 0.0
            ),
            verdict: .stable
        )
    }
}
