// Live end-to-end operator loop connecting:
//   ScreenCaptureKit (`PipCapturePipeline`)
//     → Private 0o700 PNG+JSON staging
//     → Frozen Schema v1 Unix-socket IPC (`PipIPCClient` → Python VLM daemon)
//     → L2 step presentation + auto-dodge
//     → L0 Approval Card (Step mode / high-consequence) or bounded Auto dispatch
//     → `PreDispatchGate` + `HIDActuator` (`CoreGraphicsEventSink`)

import CoreGraphics
import CryptoKit
import Foundation
import PipSchema
import PipShell

private struct StagedObservationMeta: Encodable {
    struct PointObj: Encodable {
        let x: Double
        let y: Double
    }
    struct SizeObj: Encodable {
        let width: Double
        let height: Double
    }

    let runId: String
    let stepId: String
    let displayId: String
    let origin: PointObj
    let frameSizePx: SizeObj
    let logicalSizePt: SizeObj
    let backingScale: Double
    let capturedAtMs: Int
    let geometryEpoch: Int
    let goalId: String
    let goalText: String
    let mode: String
    let modelId: String
    let frontmostApp: String?
    let priorActions: [String]

    enum CodingKeys: String, CodingKey {
        case runId = "run_id"
        case stepId = "step_id"
        case displayId = "display_id"
        case origin
        case frameSizePx = "frame_size_px"
        case logicalSizePt = "logical_size_pt"
        case backingScale = "backing_scale"
        case capturedAtMs = "captured_at_ms"
        case geometryEpoch = "geometry_epoch"
        case goalId = "goal_id"
        case goalText = "goal_text"
        case mode
        case modelId = "model_id"
        case frontmostApp = "frontmost_app"
        case priorActions = "prior_actions"
    }
}

private struct PendingExecution {
    let runId: String
    let stepId: String
    let stepIndex: Int
    let dispatchId: String
    let observationId: String
    let observationHash: String
    let capturedAtMS: Int
    let geometryEpoch: Int
    let scopedWindowId: String
    let expectedFrontmostBundleId: String?
    let proposal: Proposal
    let stepPresentation: L2StepPresentation
}

@MainActor
public final class PipLiveSessionController {
    private let store: PipShellStore
    private let compositionRoot: PipCompositionRoot
    private let engineManager: PipEngineProcessManager
    private let prepareForTarget: (CGRect) -> Void
    private let encodePNG: (CGImage) -> Data?
    private let frontmostAppInfo: () -> (name: String?, bundleId: String?)

    private var activeTask: Task<Void, Never>?
    private var currentRunId: String = ""
    private var stepCounter: Int = 0
    private var priorActionSummaries: [String] = []
    private var pendingExecution: PendingExecution?

    public init(
        store: PipShellStore,
        compositionRoot: PipCompositionRoot,
        engineManager: PipEngineProcessManager,
        prepareForTarget: @escaping (CGRect) -> Void,
        encodePNG: @escaping (CGImage) -> Data?,
        frontmostAppInfo: @escaping () -> (name: String?, bundleId: String?)
    ) {
        self.store = store
        self.compositionRoot = compositionRoot
        self.engineManager = engineManager
        self.prepareForTarget = prepareForTarget
        self.encodePNG = encodePNG
        self.frontmostAppInfo = frontmostAppInfo
    }

    // MARK: - Lifecycle entrypoints from PipShellCoordinator

    public func beginNewRun() {
        cancelActiveTask()
        currentRunId = "run_\(UUID().uuidString.prefix(8).lowercased())"
        stepCounter = 0
        priorActionSummaries = []
        pendingExecution = nil
        scheduleNextStep(singleStep: store.state.mode == .step || store.state.mode == .observe)
    }

    public func runOneStep() {
        cancelActiveTask()
        if currentRunId.isEmpty {
            currentRunId = "run_\(UUID().uuidString.prefix(8).lowercased())"
        }
        pendingExecution = nil
        scheduleNextStep(singleStep: true)
    }

    public func resumeRun() {
        cancelActiveTask()
        if currentRunId.isEmpty {
            currentRunId = "run_\(UUID().uuidString.prefix(8).lowercased())"
        }
        pendingExecution = nil
        scheduleNextStep(singleStep: store.state.mode == .step || store.state.mode == .observe)
    }

    public func pauseOrCancel() {
        cancelActiveTask()
        if let pending = pendingExecution {
            pendingExecution = nil
            let dispatchId = pending.dispatchId
            Task {
                _ = try? await engineManager.performIPC { client, _, _ in
                    try client.cancel(dispatchId: dispatchId, reason: "user_stopped_or_paused")
                }
            }
        }
    }

    public func denyPendingApproval() {
        if let pending = pendingExecution {
            pendingExecution = nil
            let dispatchId = pending.dispatchId
            Task {
                _ = try? await engineManager.performIPC { client, _, _ in
                    try client.cancel(dispatchId: dispatchId, reason: "user_denied_approval")
                }
            }
        }
    }

    public func executeApprovedGrant(_ grant: ApprovalGrant) {
        guard let pending = pendingExecution, pending.dispatchId == grant.dispatchId else {
            store.send(.notice("No matching pending action for approval \(grant.dispatchId)."))
            return
        }
        pendingExecution = nil
        activeTask?.cancel()
        activeTask = Task { [weak self] in
            guard let self else { return }
            await self.performNativeDispatch(pending: pending, grant: grant, continueAfter: false)
        }
    }

    // MARK: - Capture → Stage → Predict

    private func cancelActiveTask() {
        activeTask?.cancel()
        activeTask = nil
    }

    private func scheduleNextStep(singleStep: Bool) {
        activeTask?.cancel()
        activeTask = Task { [weak self] in
            guard let self else { return }
            await self.runStepCycle(singleStep: singleStep)
        }
    }

    private func runStepCycle(singleStep: Bool) async {
        guard !Task.isCancelled else { return }
        guard store.state.phase == .running else { return }

        guard engineManager.status.isReady else {
            let reason = engineManager.status.shortLabel
            store.send(.stop(reason: "\(reason). Start Ollama or click Restart Engine in the Pip menu bar."))
            return
        }

        let budget = store.state.actionBudget
        if stepCounter >= budget {
            store.send(.complete(verdict: .unknown))
            store.send(.notice("Reached action budget (\(budget) steps)."))
            return
        }

        let goalText = store.state.goal.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !goalText.isEmpty else {
            store.send(.stop(reason: "Empty goal"))
            return
        }

        let mode = store.state.mode
        let activeModel = store.state.activeModelName.isEmpty || store.state.activeModelName == "unloaded"
            ? engineManager.activeModel
            : store.state.activeModelName

        stepCounter += 1
        let stepIdx = stepCounter
        let stepId = String(format: "step_%03d_%@", stepIdx, String(UUID().uuidString.prefix(4).lowercased()))
        let obsId = "obs_\(UUID().uuidString.prefix(12).lowercased())"

        // 1. Live ScreenCaptureKit capture (Pip windows automatically excluded)
        store.send(.updateStatusVerb("Capturing screen"))
        let runtime = compositionRoot.nativeRuntime
        let epoch = runtime.epochTracker.current
        let capturedFrame: PipCapturedFrame
        do {
            capturedFrame = try await runtime.capturePipeline.capture(
                PipCaptureRequest(
                    target: .activeDisplay,
                    geometryEpoch: epoch,
                    maxFrameAgeMs: 10_000
                )
            )
            runtime.noteFreshObservation()
        } catch let capError as PipCaptureError {
            if case .unauthorized = capError {
                store.send(
                    .stop(
                        reason: "Screen Recording permission required — open Pip menu bar → Permissions → Screen Recording"
                    )
                )
            } else {
                store.send(.stop(reason: "Screen capture failed: \(capError)"))
            }
            return
        } catch {
            store.send(.stop(reason: "Screen capture failed: \(error.localizedDescription)"))
            return
        }

        guard !Task.isCancelled, store.state.phase == .running else { return }

        // 2. Encode CGImage to PNG + SHA-256 and write to private 0o700 staging dir
        guard let pngData = encodePNG(capturedFrame.image) else {
            store.send(.stop(reason: "Failed to encode captured frame as PNG"))
            return
        }
        let pngHash = sha256Hex(pngData)
        let frontmost = frontmostAppInfo()
        let frontmostName = frontmost.name
        let frontmostBundle = frontmost.bundleId
        let logicalWidth = Double(capturedFrame.nativeSizePx.width) / Double(capturedFrame.display.backingScale)
        let logicalHeight = Double(capturedFrame.nativeSizePx.height) / Double(capturedFrame.display.backingScale)
        let ipcMode = (mode == .observe) ? "predict" : "step"

        let meta = StagedObservationMeta(
            runId: currentRunId,
            stepId: stepId,
            displayId: capturedFrame.display.displayId,
            origin: .init(
                x: Double(capturedFrame.captureOriginGlobalPt.x),
                y: Double(capturedFrame.captureOriginGlobalPt.y)
            ),
            frameSizePx: .init(
                width: Double(capturedFrame.nativeSizePx.width),
                height: Double(capturedFrame.nativeSizePx.height)
            ),
            logicalSizePt: .init(width: logicalWidth, height: logicalHeight),
            backingScale: Double(capturedFrame.display.backingScale),
            capturedAtMs: capturedFrame.capturedAtMonotonicMs,
            geometryEpoch: capturedFrame.geometryEpoch.value,
            goalId: "goal_\(currentRunId)",
            goalText: goalText,
            mode: mode == .auto ? "autonomy" : mode.rawValue,
            modelId: activeModel,
            frontmostApp: frontmostName,
            priorActions: priorActionSummaries
        )

        // 3. Send frozen Schema v1 `predict` over Unix socket to Python VLM daemon
        store.send(.updateStatusVerb("Thinking (\(activeModel))"))
        let predictionId = "pred_\(UUID().uuidString.prefix(12).lowercased())"
        let result: ResultPayload
        let sessionId: String
        do {
            let pair = try await engineManager.performIPC { client, sesId, stagingDir -> (ResultPayload, String) in
                let imageURL = stagingDir.appendingPathComponent("\(obsId).png")
                let metaURL = stagingDir.appendingPathComponent("\(obsId).json")
                let metaData = try JSONEncoder().encode(meta)
                try pngData.write(to: imageURL, options: .atomic)
                try metaData.write(to: metaURL, options: .atomic)

                let request = PipPredictRequest(
                    predictionId: predictionId,
                    observationId: obsId,
                    observationHash: pngHash,
                    mode: ipcMode,
                    modelId: activeModel
                )
                let res = try client.predict(request)
                return (res, sesId)
            }
            result = pair.0
            sessionId = pair.1
        } catch {
            if Task.isCancelled || store.state.phase != .running { return }
            store.send(.stop(reason: "VLM prediction error: \(error)"))
            return
        }

        guard !Task.isCancelled, store.state.phase == .running else { return }

        // 4. Record live step in L2 Step Drawer
        let proposal = result.proposal
        let summary = formatActionSummary(proposal)
        let reasoningPresentation = buildReasoningPresentation(from: result.reasoningTrace)
        let stepPresentation = L2StepPresentation(
            stepId: stepId,
            index: stepIdx,
            state: "proposed",
            actionSummary: summary,
            expectedChange: proposal.expectedVisibleChange,
            verdict: nil,
            elapsedMS: result.timings.totalMS,
            generation: proposal.generation,
            before: .retained(artifactId: "live:\(obsId)", sha256: pngHash),
            after: .unavailable(.notApplicable),
            target: proposal.target,
            coordinateTransform: nil,
            backingScale: Double(capturedFrame.display.backingScale),
            promptAnchor: L2PromptAnchor(goalText: goalText, constraints: []),
            reasoning: reasoningPresentation,
            proposal: proposal,
            outcome: nil,
            unavailableNote: nil
        )
        store.send(.recordStep(stepPresentation))

        // 5. Handle non-desktop operator actions (finish, abort, wait)
        switch proposal.actionType {
        case .finish:
            let doneStep = withVerdict(stepPresentation, state: "completed", verdict: .confirmed)
            store.send(.recordStep(doneStep))
            store.send(.complete(verdict: .confirmed))
            store.send(.notice("Done: \(proposal.expectedVisibleChange)"))
            return

        case .abort:
            let abortedStep = withVerdict(stepPresentation, state: "aborted", verdict: .contradicted)
            store.send(.recordStep(abortedStep))
            store.send(.stop(reason: proposal.expectedVisibleChange))
            return

        case .wait:
            let waitMS = max(200, min(proposal.payload?.durationMS.resolved ?? 1_000, 5_000))
            store.send(.updateStatusVerb("Waiting \(waitMS) ms"))
            try? await Task.sleep(nanoseconds: UInt64(waitMS) * 1_000_000)
            guard !Task.isCancelled, store.state.phase == .running else { return }
            priorActionSummaries.append(summary)
            if singleStep {
                store.send(.pause)
                store.send(.notice("Waited \(waitMS) ms — click Step or Resume to continue."))
            } else {
                scheduleNextStep(singleStep: false)
            }
            return

        default:
            break
        }

        // 6. Auto-dodge floating bar away from target coordinates
        if let point = proposal.target?.coordinates?.point {
            let targetRect = CGRect(x: point.x - 24, y: point.y - 24, width: 48, height: 48)
            prepareForTarget(targetRect)
        }

        // 7. Observe mode: predict-only, never dispatch HID input
        if mode == .observe {
            let observedStep = withVerdict(stepPresentation, state: "predicted", verdict: .unknown)
            store.send(.recordStep(observedStep))
            store.send(.pause)
            store.send(
                .notice(
                    "Observe mode (no input posted): \(summary). Switch to Step or Auto in Quick Controls (⌘,) or the Pip menu bar to execute."
                )
            )
            return
        }

        // 8. Build pending execution record
        let dispatchId = "disp_\(UUID().uuidString.prefix(12).lowercased())"
        let pending = PendingExecution(
            runId: currentRunId,
            stepId: stepId,
            stepIndex: stepIdx,
            dispatchId: dispatchId,
            observationId: obsId,
            observationHash: pngHash,
            capturedAtMS: capturedFrame.capturedAtMonotonicMs,
            geometryEpoch: capturedFrame.geometryEpoch.value,
            scopedWindowId: "active_display_\(capturedFrame.display.displayId)",
            expectedFrontmostBundleId: frontmostBundle == Bundle.main.bundleIdentifier ? nil : frontmostBundle,
            proposal: proposal,
            stepPresentation: stepPresentation
        )

        // 9. Step mode (or sensitive action in Auto mode): present real L0 Approval Card
        let requiresApproval = (mode == .step) || isSensitiveAction(proposal)
        if requiresApproval {
            do {
                let targetHash = try CanonicalProposalHash.targetHash(proposal.target)
                let payloadHash = try CanonicalProposalHash.payloadHash(proposal.payload)
                let now = PipShellClock.monotonicMS()
                let presentation = try ApprovalPresentation(
                    proposalId: proposal.proposalId,
                    observationId: obsId,
                    observationHash: pngHash,
                    sessionId: sessionId,
                    generation: proposal.generation,
                    dispatchId: dispatchId,
                    boundTargetHash: targetHash,
                    boundPayloadHash: payloadHash,
                    destination: formatDestination(proposal, appName: frontmostName),
                    payload: formatPayload(proposal),
                    safeDetail: proposal.expectedVisibleChange,
                    ruleId: mode == .step ? "step_mode_confirm" : "auto_high_consequence",
                    ruleSummary: mode == .step
                        ? "Step mode confirms each desktop action before posting HID input."
                        : "High-consequence keyboard/shortcut action requires confirmation.",
                    policyVersion: "live-v1",
                    policyVerdict: .ask,
                    grantedAtMS: now,
                    expiresAtMS: now + 120_000
                )
                pendingExecution = pending
                store.send(.requestApproval(presentation))
            } catch {
                store.send(.stop(reason: "Could not build approval prompt: \(error)"))
            }
            return
        }

        // 10. Auto mode (low-consequence desktop action): dispatch through PreDispatchGate + HIDActuator
        await performNativeDispatch(pending: pending, grant: nil, continueAfter: !singleStep)
    }

    // MARK: - Native Dispatch (PreDispatchGate + HIDActuator)

    private func performNativeDispatch(
        pending: PendingExecution,
        grant: ApprovalGrant?,
        continueAfter: Bool
    ) async {
        let runtime = compositionRoot.nativeRuntime
        let now = NativeOperatorRuntime.monotonicMS()

        // Ensure listen-only takeover tap is started if user recently granted Input Monitoring.
        runtime.tap.start()

        // Check permissions upfront so we give an actionable macOS Settings message.
        let perms = runtime.permissions.actuatorPermissions(nowMS: now)
        guard perms.canDispatchNativeInput else {
            var missing: [String] = []
            if perms.accessibility != .granted { missing.append("Accessibility") }
            if perms.inputMonitoringListen != .granted { missing.append("Input Monitoring") }
            let msg = "Missing macOS permissions: \(missing.joined(separator: " + ")). "
                + "Open Pip menu bar → Permissions to grant them."
            store.send(.pause)
            store.send(.notice(msg))
            return
        }

        // Re-arm safety latch with the fresh observation.
        runtime.noteFreshObservation()
        let rearmed = runtime.resumeWithFreshObservation()
        guard rearmed else {
            store.send(.pause)
            store.send(
                .notice(
                    "Native safety gate did not arm (check Input Monitoring permission & takeover tap in Pip menu bar → Permissions)."
                )
            )
            return
        }

        guard let sessionId = engineManager.sessionId else {
            store.send(.stop(reason: "Engine IPC session disconnected"))
            return
        }

        let actuatorMode: ActuatorExecutionMode = (store.state.mode == .auto) ? .boundedAutonomy : .step
        let generation = pending.proposal.generation
        runtime.modeGuard.setMode(actuatorMode)
        runtime.modeGuard.bindSession(sessionId: sessionId, generation: generation)
        guard let handle = runtime.modeGuard.issueHandle(
            for: actuatorMode,
            sessionId: sessionId,
            generation: generation
        ) else {
            store.send(.pause)
            store.send(.notice("Actuator handle refused for mode \(actuatorMode.displayName)."))
            return
        }

        let targetHash: String
        let payloadHash: String
        do {
            targetHash = try CanonicalProposalHash.targetHash(pending.proposal.target)
            payloadHash = try CanonicalProposalHash.payloadHash(pending.proposal.payload)
        } catch {
            store.send(.pause)
            store.send(.notice("Proposal hash error: \(error)"))
            return
        }

        let obsAgeMS = max(0, now - pending.capturedAtMS)
        guard let intent = buildDispatchIntent(
            pending: pending,
            sessionId: sessionId,
            targetHash: targetHash,
            payloadHash: payloadHash,
            observationAgeMS: obsAgeMS,
            approvalGrant: grant,
            createdAtMS: now
        ) else {
            store.send(.pause)
            store.send(.notice("Could not encode DispatchIntent."))
            return
        }

        // Record intent on Python IPC dispatch ledger before posting native HID event.
        _ = try? await engineManager.performIPC { client, _, _ in
            try client.prepareDispatch(intent)
        }

        let summary = formatActionSummary(pending.proposal)
        store.send(.updateStatusVerb(summary))

        let actuatorContext = ActuatorRuntimeContext(
            sessionId: sessionId,
            generation: generation,
            geometryEpoch: pending.geometryEpoch,
            expectedFrontmostBundleIdentifier: pending.expectedFrontmostBundleId
        )

        let ack: DispatchAck
        do {
            if let grant {
                ack = try compositionRoot.nativeRuntime.dispatchApproved(
                    grant,
                    intent: intent,
                    handle: handle,
                    runtime: actuatorContext
                )
            } else {
                ack = try runtime.actuator.dispatch(
                    intent,
                    handle: handle,
                    runtime: actuatorContext
                )
            }
        } catch {
            store.send(.pause)
            store.send(.notice("Dispatch refused: \(error)"))
            return
        }

        if ack.status == .posted {
            priorActionSummaries.append(summary)
            let updated = withVerdict(pending.stepPresentation, state: "posted", verdict: .confirmed)
            store.send(.recordStep(updated))

            // Give the target app a brief moment to visually react before next capture.
            try? await Task.sleep(nanoseconds: 450_000_000)

            if continueAfter && !Task.isCancelled && store.state.phase == .running && !runtime.safety.isInhibited {
                scheduleNextStep(singleStep: false)
            } else if store.state.phase == .running {
                store.send(.pause)
                store.send(.notice("Executed: \(summary). Click Step or Resume for the next action."))
            }
        } else {
            let reason = ack.detail.resolved ?? ack.status.rawValue
            let rejected = withVerdict(pending.stepPresentation, state: "rejected", verdict: .contradicted)
            store.send(.recordStep(rejected))
            store.send(.pause)
            store.send(.notice("Gate blocked dispatch: \(reason)"))
        }
    }

    // MARK: - Helpers

    private func sha256Hex(_ data: Data) -> String {
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    private func isSensitiveAction(_ proposal: Proposal) -> Bool {
        switch proposal.actionType {
        case .hotkey:
            return true
        case .typeText:
            let text = (proposal.payload?.text.resolved ?? "").lowercased()
            return text.contains("sudo") || text.contains("rm ") || text.contains("delete")
        default:
            return false
        }
    }

    private func formatActionSummary(_ proposal: Proposal) -> String {
        let verb = proposal.actionType.rawValue.replacingOccurrences(of: "_", with: " ").capitalized
        if let pt = proposal.target?.coordinates?.point {
            return "\(verb) (\(Int(pt.x.rounded())), \(Int(pt.y.rounded())))"
        }
        if let text = proposal.payload?.text.resolved, !text.isEmpty {
            return "\(verb) \"\(text.prefix(32))\""
        }
        if let keys = proposal.payload?.keys, !keys.isEmpty {
            return "\(verb) \(keys.joined(separator: "+"))"
        }
        return verb
    }

    private func formatDestination(_ proposal: Proposal, appName: String?) -> String {
        let appPrefix = appName.map { "\($0) · " } ?? ""
        if let pt = proposal.target?.coordinates?.point {
            return "\(appPrefix)desktop (\(Int(pt.x.rounded())), \(Int(pt.y.rounded())))"
        }
        return "\(appPrefix)\(proposal.actionType.rawValue)"
    }

    private func formatPayload(_ proposal: Proposal) -> String {
        if let text = proposal.payload?.text.resolved, !text.isEmpty {
            return "Type: \(text)"
        }
        if let keys = proposal.payload?.keys, !keys.isEmpty {
            return "Keys: \(keys.joined(separator: " + "))"
        }
        return "\(formatActionSummary(proposal)) — \(proposal.expectedVisibleChange)"
    }

    private func buildReasoningPresentation(from trace: ReasoningTrace) -> L2ReasoningPresentation {
        L2ReasoningPresentation(
            provenance: trace.provenance,
            flowType: trace.flowType,
            rawText: trace.rawText.resolved,
            summaryText: trace.summaryText.resolved,
            editedText: trace.editedText.resolved,
            thinkingTokenCount: trace.thinkingTokenCount.resolved
        )
    }

    private func withVerdict(
        _ step: L2StepPresentation,
        state: String,
        verdict: OutcomeVerdict
    ) -> L2StepPresentation {
        L2StepPresentation(
            stepId: step.stepId,
            index: step.index,
            state: state,
            actionSummary: step.actionSummary,
            expectedChange: step.expectedChange,
            verdict: verdict,
            elapsedMS: step.elapsedMS,
            generation: step.generation,
            before: step.before,
            after: step.after,
            target: step.target,
            coordinateTransform: step.coordinateTransform,
            backingScale: step.backingScale,
            promptAnchor: step.promptAnchor,
            reasoning: step.reasoning,
            proposal: step.proposal,
            outcome: step.outcome,
            unavailableNote: step.unavailableNote
        )
    }

    private func buildDispatchIntent(
        pending: PendingExecution,
        sessionId: String,
        targetHash: String,
        payloadHash: String,
        observationAgeMS: Int,
        approvalGrant: ApprovalGrant?,
        createdAtMS: Int
    ) -> DispatchIntent? {
        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        guard let proposalData = try? encoder.encode(pending.proposal),
              let proposalJSON = try? decoder.decode(JSONValue.self, from: proposalData) else {
            return nil
        }
        var dict: [String: JSONValue] = [
            "schema_version": .string(SchemaV1.version),
            "intent_id": .string("int_\(UUID().uuidString.prefix(12).lowercased())"),
            "dispatch_id": .string(pending.dispatchId),
            "session_id": .string(sessionId),
            "run_id": .string(pending.runId),
            "step_id": .string(pending.stepId),
            "generation": .int(pending.proposal.generation),
            "proposal": proposalJSON,
            "observation_hash": .string(pending.observationHash),
            "observation_age_ms": .int(observationAgeMS),
            "geometry_epoch": .int(pending.geometryEpoch),
            "scoped_window_id": .string(pending.scopedWindowId),
            "focus_state": .string("focused"),
            "target_hash": .string(targetHash),
            "payload_hash": .string(payloadHash),
            "created_at_monotonic_ms": .int(createdAtMS),
        ]
        if let approvalGrant,
           let grantData = try? encoder.encode(approvalGrant),
           let grantJSON = try? decoder.decode(JSONValue.self, from: grantData) {
            dict["approval_grant"] = grantJSON
        } else {
            dict["approval_grant"] = .null
        }
        guard let encoded = try? encoder.encode(JSONValue.object(dict)) else { return nil }
        return try? decoder.decode(DispatchIntent.self, from: encoded)
    }
}
