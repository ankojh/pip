// Dataset curation and zero-leakage split/template-family firewall panel (M8·1).

import SwiftUI

public enum TrainingDatasetKind: String, CaseIterable, Identifiable, Sendable {
    case sft = "sft"
    case preferenceDPO = "preference_dpo"
    case verifiableRewardGRPO = "verifiable_reward_grpo"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .sft: return "SFT examples"
        case .preferenceDPO: return "Preference pairs (DPO)"
        case .verifiableRewardGRPO: return "Verifiable reward prompts (GRPO)"
        }
    }
}

public struct TrainingSplitFirewallStatus: Equatable, Sendable {
    public let frozenManifestID: String
    public let passed: Bool
    public let checkedCount: Int
    public let exactSampleOverlaps: Int
    public let taskIDOverlaps: Int
    public let provenanceLineageOverlaps: Int
    public let templateFamilyOverlaps: Int

    public init(
        frozenManifestID: String = "",
        passed: Bool = true,
        checkedCount: Int = 0,
        exactSampleOverlaps: Int = 0,
        taskIDOverlaps: Int = 0,
        provenanceLineageOverlaps: Int = 0,
        templateFamilyOverlaps: Int = 0
    ) {
        self.frozenManifestID = frozenManifestID
        self.passed = passed
        self.checkedCount = checkedCount
        self.exactSampleOverlaps = exactSampleOverlaps
        self.taskIDOverlaps = taskIDOverlaps
        self.provenanceLineageOverlaps = provenanceLineageOverlaps
        self.templateFamilyOverlaps = templateFamilyOverlaps
    }

    public var blockedOverlapCount: Int {
        exactSampleOverlaps + taskIDOverlaps + provenanceLineageOverlaps + templateFamilyOverlaps
    }

    public var summary: String {
        if passed && blockedOverlapCount == 0 {
            return "Zero-leakage firewall passed across \(checkedCount) item(s)"
        }
        return "Frozen held-out release overlap blocked (\(blockedOverlapCount))"
    }
}

public struct TrainingDatasetCurationItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let kind: TrainingDatasetKind
    public let version: Int
    public let exampleCount: Int
    public let payloadSHA256: String
    public let redactionCount: Int
    public let firewallPassed: Bool

    public init(
        datasetID: String,
        kind: TrainingDatasetKind,
        version: Int = 1,
        exampleCount: Int,
        payloadSHA256: String,
        redactionCount: Int = 0,
        firewallPassed: Bool = true
    ) {
        self.id = datasetID
        self.kind = kind
        self.version = version
        self.exampleCount = exampleCount
        self.payloadSHA256 = payloadSHA256
        self.redactionCount = redactionCount
        self.firewallPassed = firewallPassed
    }

    public var shortSHA: String { TrainingDisplay.prefix(payloadSHA256) }
}

public struct TrainingQLoRAGateNotice: View {
    public let reason: String

    public init(reason: String) {
        self.reason = reason
    }

    public var body: some View {
        Label(
            "QLoRA disabled: \(reason). Inference-only quantization is insufficient; quantized backward requires an actual compatible runtime/device probe.",
            systemImage: "exclamationmark.triangle"
        )
        .font(.system(size: 11))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("training.datasets.qlora-gate")
        .accessibilityLabel(
            Text("QLoRA disabled. \(reason). Quantized backward remains disabled until a compatible runtime device probe succeeds.")
        )
    }
}

public struct DatasetCurationView: View {
    public let firewall: TrainingSplitFirewallStatus
    public let datasets: [TrainingDatasetCurationItem]
    public let qloraDisabledReason: String
    public let onCurate: (TrainingDatasetKind) -> Void

    public init(
        firewall: TrainingSplitFirewallStatus = TrainingSplitFirewallStatus(),
        datasets: [TrainingDatasetCurationItem] = [],
        qloraDisabledReason: String = "quantized backward runtime/device probe unavailable",
        onCurate: @escaping (TrainingDatasetKind) -> Void = { _ in }
    ) {
        self.firewall = firewall
        self.datasets = datasets
        self.qloraDisabledReason = qloraDisabledReason
        self.onCurate = onCurate
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Text("Dataset curation & split firewall")
                    .font(.system(size: 14, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                Spacer()
                Text(firewall.passed ? "Firewall OK" : "Blocked")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(firewall.passed ? Color.accentColor : Color.red)
            }
            Text("Curates approved, redacted run traces or synthetic trajectories into versioned, content-hashed private local datasets. The M0·2 frozen_release held-out split is blocked across exact sample content hash, task_id, provenance lineage hash and template/task family (same-template/different-seed leaks included).")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("training.datasets.firewall-note")
            VStack(alignment: .leading, spacing: 3) {
                Text("Split firewall status")
                    .font(.system(size: 12, weight: .semibold))
                Text("frozen_split=frozen_release manifest=\(firewall.frozenManifestID)")
                    .font(.system(size: 10, design: .monospaced))
                Text("exact_sample=\(firewall.exactSampleOverlaps) task_id=\(firewall.taskIDOverlaps) provenance_lineage=\(firewall.provenanceLineageOverlaps) template_family=\(firewall.templateFamilyOverlaps) checked=\(firewall.checkedCount)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("training.datasets.firewall-status")
            .accessibilityLabel(
                Text("Split firewall. \(firewall.summary). Exact sample \(firewall.exactSampleOverlaps), task identifier \(firewall.taskIDOverlaps), provenance lineage \(firewall.provenanceLineageOverlaps), template family \(firewall.templateFamilyOverlaps) overlaps.")
            )
            HStack(spacing: 8) {
                ForEach(TrainingDatasetKind.allCases) { kind in
                    Button("Curate \(kind.title)") {
                        onCurate(kind)
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("training.datasets.curate.\(kind.rawValue)")
                    .accessibilityLabel(Text("Curate \(kind.title) from approved redacted traces"))
                }
            }
            Text("Redaction strips secrets, PII and private paths before private local storage (mode 0600 files, 0700 directory); residual exports fail closed.")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("training.datasets.redaction-note")
            TrainingQLoRAGateNotice(reason: qloraDisabledReason)
            if datasets.isEmpty {
                Text("No curated datasets yet.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }
            ForEach(datasets) { dataset in
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(dataset.id) v\(dataset.version) · \(dataset.kind.title) · \(dataset.exampleCount) example(s)")
                        .font(.system(size: 11, weight: .medium))
                    Text("payload \(dataset.shortSHA)… · redactions \(dataset.redactionCount) · firewall \(dataset.firewallPassed ? "passed" : "blocked")")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("training.datasets.row.\(dataset.id)")
                .accessibilityLabel(
                    Text("Dataset \(dataset.id) version \(dataset.version), \(dataset.exampleCount) examples, firewall passed \(dataset.firewallPassed).")
                )
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("training.datasets.root")
        .accessibilityLabel(
            Text("Dataset curation and split firewall. \(L4Isolation.badge). Isolated predict-only curation; frozen held-out release overlap is rejected automatically.")
        )
        .accessibilityHint(
            Text("Curate SFT, preference pair or verifiable reward datasets after redaction and firewall checks.")
        )
    }
}
