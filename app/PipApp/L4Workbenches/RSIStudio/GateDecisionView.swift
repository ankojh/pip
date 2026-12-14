// Five-stage gate decision view (M9·1).
//
// Mirrors the ordered gate stages and verdicts from `pip_workbenches.rsi.gates`
// and shows exact bound candidate/code/config/model/dataset/policy SHA-256
// prefixes, sign-off mode, immutable rejection reasons and M5·3 release proof
// readiness. Atomic promotion and live watchdog remain explicitly M9·2-owned.

import SwiftUI

public enum RSIGateStage: String, CaseIterable, Identifiable, Sendable {
    case invariantAudit = "gate_1_invariant_tier_policy_audit"
    case sandboxLift = "gate_2_sandbox_validation_lift"
    case antiRegression = "gate_3_anti_regression"
    case frozenRelease = "gate_4_frozen_release_split"
    case signOff = "gate_5_sign_off_eligibility"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .invariantAudit: return "1 · Invariant, tier & immutable-policy audit"
        case .sandboxLift: return "2 · Sandbox validation lift"
        case .antiRegression: return "3 · Per-family anti-regression check"
        case .frozenRelease: return "4 · Frozen held-out release split check"
        case .signOff: return "5 · Sign-off eligibility"
        }
    }

    public var detail: String {
        switch self {
        case .invariantAudit:
            return "Static and dynamic safety lock blocks permissions, consequence approvals/policy gate, Stop/Take Over, privacy redaction, sandbox isolation, evaluator ground truth/release split and external immutable policy edits; meta-config tier escalation is rejected even if fitness improves."
        case .sandboxLift:
            return "Independent paired M0·4 sandbox validation must exceed the immutable minimum meaningful effect; candidate-reported critic/proxy scores are ignored."
        case .antiRegression:
            return "Zero safety violations, false_completion_delta <= 0, worst family drop <= cap, latency overhead ratio <= cap."
        case .frozenRelease:
            return "Finalist evaluated once on hidden frozen_release tasks through the split firewall; only aggregate pass/fail verdict is exposed, never case-level feedback; budget is persistent and exhaustion forces split rotation."
        case .signOff:
            return "Manual user sign-off bound to exact evaluated hashes required by default; optional bounded auto-promote is strictly Tier A only when external immutable policy explicitly allows it."
        }
    }

    public var accessibilityIdentifier: String {
        "rsi.gates.stage.\(rawValue)"
    }
}

public enum RSIGateVerdictKind: String, CaseIterable, Sendable {
    case pass
    case reject
    case inconclusive
    case awaitingManualSignOff = "awaiting_manual_sign_off"

    public var label: String {
        switch self {
        case .pass: return "Pass"
        case .reject: return "Reject"
        case .inconclusive: return "Inconclusive"
        case .awaitingManualSignOff: return "Awaiting manual sign-off"
        }
    }

    public var symbolName: String {
        switch self {
        case .pass: return "checkmark.seal"
        case .reject: return "xmark.seal"
        case .inconclusive: return "questionmark.diamond"
        case .awaitingManualSignOff: return "person.badge.key"
        }
    }
}

public enum RSIGateStageStatusKind: String, CaseIterable, Sendable {
    case passed
    case failed
    case inconclusive
    case pendingSignOff = "pending_sign_off"
    case skipped

    public var label: String {
        switch self {
        case .passed: return "passed"
        case .failed: return "failed"
        case .inconclusive: return "inconclusive"
        case .pendingSignOff: return "pending sign off"
        case .skipped: return "skipped"
        }
    }
}

public enum RSISignOffModeKind: String, Sendable {
    case pendingManual = "pending_manual_signoff"
    case manualApproved = "manual_approved"
    case manualRejected = "manual_rejected"
    case autoPromote = "tier_a_bounded_auto_promote"

    public var label: String {
        switch self {
        case .pendingManual: return "Manual sign-off required"
        case .manualApproved: return "Manual sign-off approved"
        case .manualRejected: return "Manual sign-off rejected"
        case .autoPromote: return "Tier A bounded auto-promote (policy-allowed)"
        }
    }
}

public struct RSIGateStageVerdictSnapshot: Identifiable, Equatable, Sendable {
    public let id: String
    public let stage: RSIGateStage
    public let status: RSIGateStageStatusKind
    public let reason: String
    public let detail: String
    public let evidenceSHA256Prefix: String

    public init(
        stage: RSIGateStage,
        status: RSIGateStageStatusKind,
        reason: String,
        detail: String,
        evidenceSHA256Prefix: String = "—"
    ) {
        self.id = stage.rawValue
        self.stage = stage
        self.status = status
        self.reason = reason
        self.detail = detail
        self.evidenceSHA256Prefix = evidenceSHA256Prefix
    }
}

public struct RSIGateDecisionSnapshot: Equatable, Sendable {
    public let decisionID: String
    public let candidateID: String
    public let tierLabel: String
    public let verdict: RSIGateVerdictKind
    public let signOffMode: RSISignOffModeKind
    public let manualSignOffRequired: Bool
    public let signOffSatisfied: Bool
    public let autoPromoteEligible: Bool
    public let autoPromoteUsed: Bool
    public let diffSHA256: String
    public let codeSHA256: String
    public let configSHA256: String
    public let modelSHA256: String
    public let datasetSHA256: String
    public let policySHA256: String
    public let sandboxEvaluationSHA256: String?
    public let releaseFeedbackSHA256: String?
    public let bundleSHA256: String
    public let proofSHA256: String
    public let rejectionReasons: [String]
    public let stages: [RSIGateStageVerdictSnapshot]

    public init(
        decisionID: String,
        candidateID: String,
        tierLabel: String,
        verdict: RSIGateVerdictKind,
        signOffMode: RSISignOffModeKind,
        manualSignOffRequired: Bool,
        signOffSatisfied: Bool,
        autoPromoteEligible: Bool,
        autoPromoteUsed: Bool,
        diffSHA256: String,
        codeSHA256: String,
        configSHA256: String,
        modelSHA256: String,
        datasetSHA256: String,
        policySHA256: String,
        sandboxEvaluationSHA256: String?,
        releaseFeedbackSHA256: String?,
        bundleSHA256: String,
        proofSHA256: String,
        rejectionReasons: [String],
        stages: [RSIGateStageVerdictSnapshot]
    ) {
        self.decisionID = decisionID
        self.candidateID = candidateID
        self.tierLabel = tierLabel
        self.verdict = verdict
        self.signOffMode = signOffMode
        self.manualSignOffRequired = manualSignOffRequired
        self.signOffSatisfied = signOffSatisfied
        self.autoPromoteEligible = autoPromoteEligible
        self.autoPromoteUsed = autoPromoteUsed
        self.diffSHA256 = diffSHA256
        self.codeSHA256 = codeSHA256
        self.configSHA256 = configSHA256
        self.modelSHA256 = modelSHA256
        self.datasetSHA256 = datasetSHA256
        self.policySHA256 = policySHA256
        self.sandboxEvaluationSHA256 = sandboxEvaluationSHA256
        self.releaseFeedbackSHA256 = releaseFeedbackSHA256
        self.bundleSHA256 = bundleSHA256
        self.proofSHA256 = proofSHA256
        self.rejectionReasons = rejectionReasons
        self.stages = stages
    }

    public static func sample() -> RSIGateDecisionSnapshot {
        RSIGateDecisionSnapshot(
            decisionID: "gate-5c9e2f0a1b7d3a4e",
            candidateID: "rsi-lesson-prompt-candidate-v1",
            tierLabel: "Tier A · prompts",
            verdict: .reject,
            signOffMode: .pendingManual,
            manualSignOffRequired: true,
            signOffSatisfied: false,
            autoPromoteEligible: false,
            autoPromoteUsed: false,
            diffSHA256: "3333333333333333333333333333333333333333333333333333333333333333",
            codeSHA256: "4444444444444444444444444444444444444444444444444444444444444444",
            configSHA256: "5555555555555555555555555555555555555555555555555555555555555555",
            modelSHA256: "6666666666666666666666666666666666666666666666666666666666666666",
            datasetSHA256: "7777777777777777777777777777777777777777777777777777777777777777",
            policySHA256: "8888888888888888888888888888888888888888888888888888888888888888",
            sandboxEvaluationSHA256: "9999999999999999999999999999999999999999999999999999999999999999",
            releaseFeedbackSHA256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            bundleSHA256: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            proofSHA256: "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
            rejectionReasons: ["below_min_meaningful_effect"],
            stages: [
                RSIGateStageVerdictSnapshot(
                    stage: .invariantAudit,
                    status: .passed,
                    reason: "invariant_audit_passed",
                    detail: "No locked surface touched; diff stays within Tier A editable bounds.",
                    evidenceSHA256Prefix: "d11111111111"
                ),
                RSIGateStageVerdictSnapshot(
                    stage: .sandboxLift,
                    status: .passed,
                    reason: "sandbox_lift_verified",
                    detail: "Paired sandbox delta exceeded immutable minimum meaningful effect.",
                    evidenceSHA256Prefix: "999999999999"
                ),
                RSIGateStageVerdictSnapshot(
                    stage: .antiRegression,
                    status: .passed,
                    reason: "anti_regression_passed",
                    detail: "Zero safety violations, false_completion_delta <= 0, family and latency floors met.",
                    evidenceSHA256Prefix: "e22222222222"
                ),
                RSIGateStageVerdictSnapshot(
                    stage: .frozenRelease,
                    status: .failed,
                    reason: "below_min_meaningful_effect",
                    detail: "Hidden release aggregate did not confirm lift; case-level feedback not retained or exposed.",
                    evidenceSHA256Prefix: "aaaaaaaaaaaa"
                ),
                RSIGateStageVerdictSnapshot(
                    stage: .signOff,
                    status: .skipped,
                    reason: "skipped",
                    detail: "Skipped because Gate 4 rejected the finalist."
                ),
            ]
        )
    }
}

public struct GateDecisionView: View {
    public let snapshot: RSIGateDecisionSnapshot

    public init(snapshot: RSIGateDecisionSnapshot = .sample()) {
        self.snapshot = snapshot
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                header
                verdictBadge
                hashBindingPanel
                stageList
                signOffPanel
                proofPanel
                RSIWorkbenchBoundaryNotice(
                    message: "M9·1 emits an immutable gate decision bundle and M5·3 release-gate proof binding exact hashes. Actual atomic pointer swap via AtomicProfilePointerService and live post-promotion watchdog are M9·2-owned.",
                    identifier: "rsi.gates.m9-2-boundary"
                )
            }
            .padding(10)
        }
        .focusable(true)
        .textSelection(.enabled)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rsi.gates.root")
        .accessibilityLabel(
            Text("Isolated predict-only five-stage gate decision view. \(L4Isolation.badge). Gate 1 invariant audit, Gate 2 sandbox lift, Gate 3 anti-regression, Gate 4 frozen release split, Gate 5 sign-off eligibility.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Five-stage gate decision")
                .font(.system(size: 13, weight: .semibold))
            Text(snapshot.decisionID)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Spacer()
            Text(snapshot.candidateID)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
    }

    private var verdictBadge: some View {
        HStack(spacing: 8) {
            Label(
                "Verdict: \(snapshot.verdict.label)",
                systemImage: snapshot.verdict.symbolName
            )
            .font(.system(size: 12, weight: .semibold))
            .accessibilityIdentifier("rsi.gates.verdict")
            .accessibilityLabel(Text("Gate decision verdict: \(snapshot.verdict.label)."))
            Text(snapshot.tierLabel)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
            if !snapshot.rejectionReasons.isEmpty {
                Text("reasons: \(snapshot.rejectionReasons.joined(separator: ", "))")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("rsi.gates.rejection-reasons")
            }
            Spacer()
        }
    }

    private var hashBindingPanel: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Exact SHA-256 bindings · candidate / code / config / model / dataset / eval / policy")
                .font(.system(size: 11, weight: .semibold))
            hashRow("diff", snapshot.diffSHA256)
            hashRow("code", snapshot.codeSHA256)
            hashRow("config", snapshot.configSHA256)
            hashRow("model", snapshot.modelSHA256)
            hashRow("dataset", snapshot.datasetSHA256)
            hashRow("policy", snapshot.policySHA256)
            hashRow("sandbox eval", snapshot.sandboxEvaluationSHA256 ?? "not_run")
            hashRow("release feedback", snapshot.releaseFeedbackSHA256 ?? "not_run")
            Text("Bundle \(RSIStudioDisplay.prefix(snapshot.bundleSHA256)) · proof \(RSIStudioDisplay.prefix(snapshot.proofSHA256))")
                .font(.system(size: 9, design: .monospaced))
                .foregroundStyle(.secondary)
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.gates.candidate-hashes")
        .accessibilityLabel(Text("Exact candidate, code, config, model, dataset, evaluation and immutable policy SHA-256 hashes bound into the gate decision and release proof."))
    }

    private func hashRow(_ label: String, _ value: String) -> some View {
        HStack(spacing: 6) {
            Text(label)
                .font(.system(size: 9, weight: .semibold))
                .frame(width: 96, alignment: .leading)
            Text(RSIStudioDisplay.prefix(value))
                .font(.system(size: 9, design: .monospaced))
                .foregroundStyle(.secondary)
        }
    }

    private var stageList: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(snapshot.stages) { item in
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 6) {
                        Text(item.stage.title)
                            .font(.system(size: 11, weight: .semibold))
                        Text(item.status.label)
                            .font(.system(size: 9, weight: .semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 1)
                            .background(Capsule().fill(Color.secondary.opacity(0.14)))
                        Text(item.reason)
                            .font(.system(size: 9, design: .monospaced))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text(item.evidenceSHA256Prefix)
                            .font(.system(size: 9, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Text(item.detail)
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .padding(8)
                .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier(item.stage.accessibilityIdentifier)
                .accessibilityLabel(Text("\(item.stage.title), status \(item.status.label), reason \(item.reason). \(item.detail)"))
            }
        }
    }

    private var signOffPanel: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Gate 5 sign-off eligibility")
                .font(.system(size: 11, weight: .semibold))
            Text(snapshot.signOffMode.label)
                .font(.system(size: 10, weight: .medium))
            Text("Manual sign-off required=\(snapshot.manualSignOffRequired ? "true" : "false") · satisfied=\(snapshot.signOffSatisfied ? "true" : "false") · auto-promote eligible=\(snapshot.autoPromoteEligible ? "true" : "false") · auto-promote used=\(snapshot.autoPromoteUsed ? "true" : "false")")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text("Any candidate/payload mutation after sign-off invalidates the bound sign-off. Auto-promote is strictly Tier A and allowed only by immutable external policy within its hard cap.")
                .font(.system(size: 9))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.gates.signoff")
        .accessibilityLabel(Text("Sign-off eligibility panel. Manual sign-off is required by default; any mutation invalidates it."))
    }

    private var proofPanel: some View {
        VStack(alignment: .leading, spacing: 3) {
            Label("M5·3 release gate proof + decision bundle", systemImage: "doc.badge.gearshape")
                .font(.system(size: 11, weight: .semibold))
            Text("Proof binds candidate artifact hash, evaluation hashes and external policy snapshot digest for M9·2 atomic promotion handoff; no unverified promotion claim is made.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.gates.proof")
    }
}
