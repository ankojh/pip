// Checkpoint lineage browser (M8·1): atomic checkpoints recording trainable
// parameters, loss definition, sequence/mask axes, optimizer/RNG/sampler state,
// code/config hash and resumability limits; base weights stay immutable.

import SwiftUI

public struct TrainingBaseImmutableBadge: View {
    public let baseSHA256: String

    public init(baseSHA256: String) {
        self.baseSHA256 = baseSHA256
    }

    public var body: some View {
        HStack(spacing: 6) {
            Image(systemName: "lock.fill")
                .accessibilityHidden(true)
            Text("Read-only base")
                .font(.system(size: 10, weight: .semibold))
            Text("SHA-256 \(TrainingDisplay.prefix(baseSHA256))…")
                .font(.system(size: 10, design: .monospaced))
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(Capsule().fill(Color.accentColor.opacity(0.12)))
        .accessibilityIdentifier("training.checkpoints.base-badge")
        .accessibilityLabel(
            Text("Read-only immutable base weights SHA-256 \(baseSHA256). Training never mutates base weights.")
        )
    }
}

public struct TrainingCheckpointLineageItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let step: Int
    public let methodID: String
    public let status: String
    public let trainableParameterNames: [String]
    public let trainableParameterCount: Int
    public let lossDefinition: String
    public let sequenceAxes: [String]
    public let maskAxes: [String]
    public let optimizerState: String
    public let rngState: String
    public let samplerCursor: String
    public let codeConfigHash: String
    public let resumabilityLimits: [String]
    public let atomicWriteVerified: Bool
    public let baseSHA256: String

    public init(
        checkpointID: String,
        step: Int,
        methodID: String = "sft",
        status: String = "completed",
        trainableParameterNames: [String] = [],
        trainableParameterCount: Int = 0,
        lossDefinition: String = "masked_cross_entropy_response_tokens_only",
        sequenceAxes: [String] = ["batch", "sequence"],
        maskAxes: [String] = ["batch", "sequence"],
        optimizerState: String = "adamw",
        rngState: String = "PCG64",
        samplerCursor: String = "epoch=0 cursor=0",
        codeConfigHash: String = "",
        resumabilityLimits: [String] = [],
        atomicWriteVerified: Bool = true,
        baseSHA256: String = ""
    ) {
        self.id = checkpointID
        self.step = step
        self.methodID = methodID
        self.status = status
        self.trainableParameterNames = trainableParameterNames
        self.trainableParameterCount = trainableParameterCount
        self.lossDefinition = lossDefinition
        self.sequenceAxes = sequenceAxes
        self.maskAxes = maskAxes
        self.optimizerState = optimizerState
        self.rngState = rngState
        self.samplerCursor = samplerCursor
        self.codeConfigHash = codeConfigHash
        self.resumabilityLimits = resumabilityLimits
        self.atomicWriteVerified = atomicWriteVerified
        self.baseSHA256 = baseSHA256
    }

    public var shortConfigHash: String { TrainingDisplay.prefix(codeConfigHash) }
    public var shortBaseHash: String { TrainingDisplay.prefix(baseSHA256) }
    public var axesSummary: String {
        "sequence_axes=\(sequenceAxes.joined(separator: ",")) mask_axes=\(maskAxes.joined(separator: ","))"
    }
    public var trainableSummary: String {
        if trainableParameterNames.isEmpty {
            return "\(trainableParameterCount) trainable parameter(s)"
        }
        return "\(trainableParameterCount) trainable parameter(s): \(trainableParameterNames.prefix(4).joined(separator: ", "))"
    }
}

public struct CheckpointLineageView: View {
    public let baseSHA256: String
    public let checkpoints: [TrainingCheckpointLineageItem]

    public init(
        baseSHA256: String,
        checkpoints: [TrainingCheckpointLineageItem] = []
    ) {
        self.baseSHA256 = baseSHA256
        self.checkpoints = checkpoints
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Text("Checkpoint lineage")
                    .font(.system(size: 14, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                Spacer()
                TrainingBaseImmutableBadge(baseSHA256: baseSHA256)
            }
            Text("Every checkpoint is written atomically and records trainable parameters, loss definition, sequence/mask axes, optimizer state, RNG state, sampler cursor, code/config hash and resumability limits. Base weights stay byte-identical.")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("training.checkpoints.atomic-note")
            if checkpoints.isEmpty {
                Text("No checkpoints recorded yet.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }
            ForEach(checkpoints) { checkpoint in
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 8) {
                        Text("step \(checkpoint.step) · \(checkpoint.methodID) · \(checkpoint.status)")
                            .font(.system(size: 11, weight: .medium))
                        Spacer()
                        Text(checkpoint.atomicWriteVerified ? "Atomic" : "Unverified")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(checkpoint.atomicWriteVerified ? Color.accentColor : Color.red)
                    }
                    Text(checkpoint.trainableSummary)
                        .font(.system(size: 10, design: .monospaced))
                    Text("loss=\(checkpoint.lossDefinition) · \(checkpoint.axesSummary)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Text("optimizer=\(checkpoint.optimizerState) · rng=\(checkpoint.rngState) · sampler=\(checkpoint.samplerCursor)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Text("code_config \(checkpoint.shortConfigHash)… · base \(checkpoint.shortBaseHash)…")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                    if !checkpoint.resumabilityLimits.isEmpty {
                        Text("resumability limits: \(checkpoint.resumabilityLimits.joined(separator: " | "))")
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .padding(.vertical, 2)
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("training.checkpoints.row.\(checkpoint.id)")
                .accessibilityLabel(
                    Text("Training checkpoint step \(checkpoint.step), method \(checkpoint.methodID), status \(checkpoint.status), atomic verified \(checkpoint.atomicWriteVerified), \(checkpoint.trainableSummary), loss definition \(checkpoint.lossDefinition), \(checkpoint.axesSummary).")
                )
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("training.checkpoints.root")
        .accessibilityLabel(
            Text("Checkpoint lineage. \(L4Isolation.badge). Isolated predict-only training. Atomic checkpoints over immutable base weights \(TrainingDisplay.prefix(baseSHA256)).")
        )
        .accessibilityHint(
            Text("Inspect checkpoint contents, optimizer and RNG state, sampler cursor and resumability limits.")
        )
    }
}
