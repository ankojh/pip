// No-code Compare setup: frozen input selection, baseline/variant/control arms,
// predeclared hypothesis, primary metric, minimum effect, requested vs effective
// settings and explicit missing-retained-data / cross-model limits (M5·4).

import SwiftUI

public struct CompareFrozenInputItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let kind: String
    public let sha256: String
    public let label: String
    public var retained: Bool
    public var missingReason: String?

    public init(
        id: String,
        kind: String,
        sha256: String,
        label: String,
        retained: Bool = true,
        missingReason: String? = nil
    ) {
        self.id = id
        self.kind = kind
        self.sha256 = sha256
        self.label = label
        self.retained = retained
        self.missingReason = missingReason
    }
}

public struct CompareArmChoice: Identifiable, Equatable, Sendable {
    public let id: String
    public let role: String
    public let label: String
    public let adapterID: String

    public init(id: String, role: String, label: String, adapterID: String) {
        self.id = id
        self.role = role
        self.label = label
        self.adapterID = adapterID
    }
}

public struct CompareSettingRow: Identifiable, Equatable, Sendable {
    public var id: String { key }
    public let key: String
    public let requested: String
    public let effective: String

    public var changed: Bool { requested != effective }

    public init(key: String, requested: String, effective: String) {
        self.key = key
        self.requested = requested
        self.effective = effective
    }
}

public final class CompareSetupModel: ObservableObject {
    @Published public var hypothesis: String
    @Published public var primaryMetric: String
    @Published public var primaryMetricDefinition: String
    @Published public var minimumMeaningfulEffect: Double
    @Published public var frozenInputs: [CompareFrozenInputItem]
    @Published public var arms: [CompareArmChoice]
    @Published public var baselineArmID: String
    @Published public var variantArmID: String
    @Published public var selectedControlArmIDs: [String]
    @Published public var settingRows: [CompareSettingRow]
    @Published public var baselineHash: String
    @Published public var inputHash: String
    @Published public var determinismLimits: [String]
    @Published public var stochastic: Bool
    @Published public var crossModel: Bool
    @Published public var crossModelStatement: String?
    @Published public var preflightBlockedReason: String?

    public init(
        hypothesis: String,
        primaryMetric: String,
        primaryMetricDefinition: String,
        minimumMeaningfulEffect: Double,
        frozenInputs: [CompareFrozenInputItem],
        arms: [CompareArmChoice],
        baselineArmID: String,
        variantArmID: String,
        selectedControlArmIDs: [String],
        settingRows: [CompareSettingRow],
        baselineHash: String,
        inputHash: String,
        determinismLimits: [String],
        stochastic: Bool,
        crossModel: Bool,
        crossModelStatement: String?,
        preflightBlockedReason: String? = nil
    ) {
        self.hypothesis = hypothesis
        self.primaryMetric = primaryMetric
        self.primaryMetricDefinition = primaryMetricDefinition
        self.minimumMeaningfulEffect = minimumMeaningfulEffect
        self.frozenInputs = frozenInputs
        self.arms = arms
        self.baselineArmID = baselineArmID
        self.variantArmID = variantArmID
        self.selectedControlArmIDs = selectedControlArmIDs
        self.settingRows = settingRows
        self.baselineHash = baselineHash
        self.inputHash = inputHash
        self.determinismLimits = determinismLimits
        self.stochastic = stochastic
        self.crossModel = crossModel
        self.crossModelStatement = crossModelStatement
        self.preflightBlockedReason = preflightBlockedReason
    }

    public var controlArms: [CompareArmChoice] {
        arms.filter { $0.role == "no_op_control" || $0.role == "matched_control" }
    }

    public var variantArms: [CompareArmChoice] {
        arms.filter { $0.role == "variant" }
    }

    public var missingRetainedInputs: [CompareFrozenInputItem] {
        frozenInputs.filter { !$0.retained }
    }

    public var blockingReasons: [String] {
        var reasons: [String] = []
        if hypothesis.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            reasons.append("A predeclared hypothesis is required before Run.")
        }
        if minimumMeaningfulEffect <= 0 {
            reasons.append("Minimum meaningful effect must be positive.")
        }
        if baselineArmID.isEmpty || variantArmID.isEmpty {
            reasons.append("Select one baseline arm and one variant/intervention arm.")
        }
        if selectedControlArmIDs.isEmpty {
            reasons.append("Select at least one no-op or matched unrelated control arm.")
        }
        for input in missingRetainedInputs {
            let reason = input.missingReason ?? "not retained"
            reasons.append("Missing retained data blocks rerun for \(input.kind) \(input.id): \(reason). Reconstruction is forbidden.")
        }
        if stochastic && !determinismLimits.contains(where: { $0.lowercased().contains("seed") || $0.lowercased().contains("sampling") }) {
            reasons.append("A stochastic comparison must name its seed/sampling limit.")
        }
        if crossModel && (crossModelStatement ?? "").isEmpty {
            reasons.append("A cross-model comparison must name both models and its limits.")
        }
        if let blocked = preflightBlockedReason {
            reasons.append(blocked)
        }
        return reasons
    }

    public var isReadyToRun: Bool {
        blockingReasons.isEmpty
    }

    public static func sample() -> CompareSetupModel {
        let arms = [
            CompareArmChoice(id: "baseline", role: "baseline", label: "Frozen baseline", adapterID: "compare.reference-context-ablation"),
            CompareArmChoice(id: "noop", role: "no_op_control", label: "No-op control", adapterID: "compare.reference-context-ablation"),
            CompareArmChoice(id: "matched_control", role: "matched_control", label: "Matched unrelated control", adapterID: "compare.reference-context-ablation"),
            CompareArmChoice(id: "intervention", role: "variant", label: "Drop targeted context block", adapterID: "compare.reference-context-ablation"),
            CompareArmChoice(id: "other_variant", role: "variant", label: "Second variant arm", adapterID: "compare.reference-context-ablation"),
            CompareArmChoice(id: "other_control", role: "matched_control", label: "Second matched control", adapterID: "compare.reference-context-ablation")
        ]
        let inputs = [
            CompareFrozenInputItem(
                id: "context-primary-context-case",
                kind: "context_case",
                sha256: "6ad9110b5a5f8f4e3e2d1c0b9a8f7e6d5c4b3a291807162534435261708f9e0d",
                label: "Frozen M5·1 context case"
            ),
            CompareFrozenInputItem(
                id: "context-primary-baseline",
                kind: "baseline_hash",
                sha256: "1111111111111111111111111111111111111111111111111111111111111111",
                label: "Frozen baseline prediction hash"
            )
        ]
        return CompareSetupModel(
            hypothesis: "Dropping the targeted compressible context block flips the reference decision while controls preserve it.",
            primaryMetric: "verified_completion_rate",
            primaryMetricDefinition: "Independently verified completions divided by attempted tasks.",
            minimumMeaningfulEffect: 0.5,
            frozenInputs: inputs,
            arms: arms,
            baselineArmID: "baseline",
            variantArmID: "intervention",
            selectedControlArmIDs: ["noop", "matched_control"],
            settingRows: [
                CompareSettingRow(key: "temperature", requested: "0.0", effective: "0.0"),
                CompareSettingRow(key: "seed", requested: "0", effective: "0"),
                CompareSettingRow(key: "max_seq_len", requested: "1024", effective: "512"),
                CompareSettingRow(key: "bootstrap_resamples", requested: "100", effective: "100")
            ],
            baselineHash: "1111111111111111111111111111111111111111111111111111111111111111",
            inputHash: "6ad9110b5a5f8f4e3e2d1c0b9a8f7e6d5c4b3a291807162534435261708f9e0d",
            determinismLimits: [
                "CPU NumPy deterministic reference repeats exactly for fixed seed, weights, input and dtype.",
                "Requested max_seq_len 1024 clamped to effective backend limit 512.",
                "Synthetic file-dialog worlds only; no live desktop input."
            ],
            stochastic: false,
            crossModel: true,
            crossModelStatement: "Inspecting or editing research model deterministic_ref_model exposes only that model. It does not reveal everyday VLM closed_vlm_v1's hidden internals.",
            preflightBlockedReason: nil
        )
    }
}

public struct CompareSetupView: View {
    @Environment(\.pipComparePromotionStore) private var liveStore
    @ObservedObject private var model: CompareSetupModel

    public init(model: CompareSetupModel = .sample()) {
        self.model = model
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                if let liveStore {
                    PipCompareLiveSetupPanel(store: liveStore)
                }
                header
                frozenInputsSection
                armsSection
                hypothesisSection
                settingsSection
                limitsSection
                if model.crossModel {
                    crossModelBadge
                }
                if !model.missingRetainedInputs.isEmpty {
                    missingDataBanner
                }
                runBar
            }
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("compare.setup.root")
        .accessibilityLabel(
            Text("Isolated predict-only Compare setup. \(L4Isolation.badge). Select frozen inputs, arms, hypothesis, metric and minimum effect before Run.")
        )
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("1 · Frame the test (no code)")
                .font(.system(size: 13, weight: .semibold))
            Text("Declare frozen inputs, baseline/variant/control arms, hypothesis, primary metric and minimum effect before any trial runs.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var frozenInputsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Frozen inputs & world snapshots")
                .font(.system(size: 11, weight: .semibold))
            ForEach($model.frozenInputs) { $input in
                HStack(spacing: 8) {
                    Image(systemName: input.retained ? "checkmark.circle" : "exclamationmark.triangle")
                        .foregroundStyle(input.retained ? Color.green : Color.orange)
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 1) {
                        Text("\(input.kind) · \(input.id)")
                            .font(.system(size: 11, weight: .medium))
                        Text(input.label)
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                        Text("sha256 \(CompareDisplay.prefix(input.sha256, length: 16))")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Toggle("Retained", isOn: $input.retained)
                        .toggleStyle(.checkbox)
                        .font(.system(size: 10))
                        .accessibilityLabel(Text("Retain frozen input \(input.id)"))
                }
                .padding(8)
                .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("compare.setup.frozen-input.\(input.id)")
                .accessibilityLabel(
                    Text("Frozen input \(input.id), kind \(input.kind), hash \(CompareDisplay.prefix(input.sha256)), retained \(input.retained ? "yes" : "no")")
                )
            }
            Text("Baseline hash: \(CompareDisplay.prefix(model.baselineHash, length: 16)) · Input hash: \(CompareDisplay.prefix(model.inputHash, length: 16))")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("compare.setup.hashes")
        }
    }

    private var armsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Baseline / variant / control arms")
                .font(.system(size: 11, weight: .semibold))
            HStack(spacing: 12) {
                Picker("Baseline arm", selection: $model.baselineArmID) {
                    ForEach(model.arms.filter { $0.role == "baseline" }) { arm in
                        Text(arm.label).tag(arm.id)
                    }
                }
                .accessibilityIdentifier("compare.setup.baseline-arm")
                .accessibilityLabel(Text("Baseline arm"))
                Picker("Variant arm", selection: $model.variantArmID) {
                    ForEach(model.variantArms) { arm in
                        Text(arm.label).tag(arm.id)
                    }
                }
                .accessibilityIdentifier("compare.setup.variant-arm")
                .accessibilityLabel(Text("Variant or intervention arm"))
            }
            HStack(spacing: 8) {
                Text("Controls:")
                    .font(.system(size: 10, weight: .semibold))
                ForEach(model.controlArms) { arm in
                    let isSelected = model.selectedControlArmIDs.contains(arm.id)
                    Button {
                        if isSelected {
                            model.selectedControlArmIDs.removeAll { $0 == arm.id }
                        } else {
                            model.selectedControlArmIDs.append(arm.id)
                        }
                    } label: {
                        Label(arm.label, systemImage: isSelected ? "checkmark.circle.fill" : "circle")
                            .font(.system(size: 10))
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("compare.setup.control.\(arm.id)")
                    .accessibilityLabel(Text("\(arm.label), \(isSelected ? "selected" : "not selected")"))
                }
            }
        }
    }

    private var hypothesisSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Predeclared hypothesis, primary metric & minimum effect")
                .font(.system(size: 11, weight: .semibold))
            TextField("Hypothesis", text: $model.hypothesis, axis: .vertical)
                .textFieldStyle(.roundedBorder)
                .accessibilityIdentifier("compare.setup.hypothesis")
                .accessibilityLabel(Text("Predeclared hypothesis"))
            HStack(spacing: 12) {
                Picker("Primary metric", selection: $model.primaryMetric) {
                    Text("verified_completion_rate").tag("verified_completion_rate")
                    Text("false_completion_rate").tag("false_completion_rate")
                    Text("mean_steps").tag("mean_steps")
                }
                .accessibilityIdentifier("compare.setup.metric")
                .accessibilityLabel(Text("Primary metric"))
                Stepper(
                    "Minimum effect \(model.minimumMeaningfulEffect)",
                    value: $model.minimumMeaningfulEffect,
                    in: 0.05...10.0,
                    step: 0.05
                )
                .accessibilityIdentifier("compare.setup.minimum-effect")
                .accessibilityLabel(Text("Minimum meaningful effect"))
            }
            Text(model.primaryMetricDefinition)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var settingsSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Requested vs effective settings")
                .font(.system(size: 11, weight: .semibold))
            ForEach(model.settingRows) { row in
                HStack(spacing: 8) {
                    Text(row.key)
                        .font(.system(size: 10, design: .monospaced))
                    Text("requested \(row.requested)")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                    Text("effective \(row.effective)")
                        .font(.system(size: 10))
                        .foregroundStyle(row.changed ? Color.orange : Color.secondary)
                    if row.changed {
                        Text("changed")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundStyle(.orange)
                    }
                    Spacer()
                }
                .accessibilityElement(children: .combine)
                .accessibilityLabel(
                    Text("Setting \(row.key), requested \(row.requested), effective \(row.effective)\(row.changed ? ", changed" : "")")
                )
            }
        }
    }

    private var limitsSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Determinism, stochasticity & cross-model limits")
                .font(.system(size: 11, weight: .semibold))
            if model.stochastic {
                Label("Stochastic comparison: seed/sampling limits apply", systemImage: "die.face.5")
                    .font(.system(size: 10))
                    .foregroundStyle(.orange)
                    .accessibilityIdentifier("compare.setup.stochastic-badge")
            }
            ForEach(model.determinismLimits, id: \.self) { limit in
                Text("• \(limit)")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var crossModelBadge: some View {
        let statement = model.crossModelStatement ?? "Cross-model limits apply; one model does not reveal the other's hidden internals."
        return Label(statement, systemImage: "exclamationmark.triangle")
            .font(.system(size: 10, weight: .medium))
            .foregroundStyle(.orange)
            .padding(8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 8).fill(Color.orange.opacity(0.10)))
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityIdentifier("compare.setup.cross-model-badge")
            .accessibilityLabel(Text("Cross-model limit badge. \(statement)"))
    }

    private var missingDataBanner: some View {
        VStack(alignment: .leading, spacing: 3) {
            Label("Missing retained data blocks rerun", systemImage: "externaldrive.badge.xmark")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(.red)
            ForEach(model.missingRetainedInputs) { input in
                Text("\(input.kind) \(input.id): \(input.missingReason ?? "missing retained data"). Never reconstructed.")
                    .font(.system(size: 10))
                    .foregroundStyle(.red)
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.red.opacity(0.08)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("compare.setup.missing-data")
        .accessibilityLabel(Text("Missing retained data blocks rerun. Reconstruction is forbidden."))
    }

    private var runBar: some View {
        HStack(spacing: 10) {
            Button("Run paired comparison") {}
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.return, modifiers: [.command])
                .disabled(!model.isReadyToRun)
                .help(model.isReadyToRun ? "Run through the M0·4 paired experiment runner." : model.blockingReasons.joined(separator: " "))
                .accessibilityIdentifier("compare.setup.run")
                .accessibilityLabel(Text("Run paired comparison"))
                .accessibilityHint(Text(model.isReadyToRun ? "Runs all frozen trials and clustered statistics." : model.blockingReasons.joined(separator: " ")))
            Button("Export reproducible manifest") {}
                .keyboardShortcut("e", modifiers: [.command, .shift])
                .disabled(!model.isReadyToRun)
                .accessibilityIdentifier("compare.setup.export")
                .accessibilityLabel(Text("Export reproducible manifest"))
            if let reason = model.blockingReasons.first {
                Text("Blocked: \(reason)")
                    .font(.system(size: 10))
                    .foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("compare.setup.blocking-reason")
            }
            Spacer()
        }
    }
}

struct CompareSetupView_Previews: PreviewProvider {
    static var previews: some View {
        CompareSetupView()
    }
}
