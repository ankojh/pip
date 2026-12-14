// L3 Stage Tuning Inspector (M1·3, PLAN §02 L3 and §06 Customization).
//
// Layout contract:
// * a stage picker over the stages that actually have controls;
// * at most five common controls, each with units, bounds, default, requested and
//   effective values, keyboard numeric entry beside a slider, and a per-field
//   Reset;
// * every advanced control behind a collapsed `Advanced / Raw (N more)` fold;
// * a disabled control shows the exact capability reason instead of silently
//   ignoring the value;
// * a live `Modified` badge and a diff preview against the active profile;
// * a footer that strictly separates Predict Only (No Desktop Input), Apply Next
//   Step (paused only), Save Profile, Reset Field and Reset Stage.
//
// The view edits a draft. It never mutates the active profile and never posts
// desktop input; the engine fork/profile binding lands with M1·4.

import Foundation
import PipSchema
import SwiftUI

public struct L3StageTuningInspectorView: View {
    @ObservedObject private var store: PipShellStore
    @Environment(\.pipTheme) private var theme
    @State private var model: L3CatalogModel
    @State private var advancedExpanded = false
    @State private var lastEditedControlId: String?
    @State private var forkPreview: L3ForkPreviewState?

    public init(store: PipShellStore) {
        self.store = store
        _model = State(initialValue: L3CatalogModel.builtIn())
    }

    private var isRunPaused: Bool {
        store.state.phase == .paused
    }

    public var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
                .overlay(theme.palette.hairline.swiftUIColor)
            if model.isAvailable {
                ScrollView {
                    content
                }
                Divider()
                    .overlay(theme.palette.hairline.swiftUIColor)
                footer
            } else {
                unavailableState
            }
        }
        .frame(minWidth: 380, idealWidth: 440, maxWidth: 470)
        .background(PipSurfaceBackground(cornerRadius: PipRadius.large))
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.large, style: .continuous))
        .sheet(item: $forkPreview) { state in
            ForkPreviewView(
                state: state,
                onSwitchToInspect: {
                    store.send(.setRecordingDepth(.inspect))
                    forkPreview = nil
                },
                onDismiss: { forkPreview = nil }
            )
            .pipThemeProvider()
        }
        .onAppear {
            _ = model.selectStage(store.state.l3Stage)
        }
        .onChange(of: store.state.l3Stage) { _, newStage in
            _ = model.selectStage(newStage)
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("Stage tuning inspector"))
    }

    // MARK: Header

    private var header: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            HStack(spacing: PipSpacing.withinGroup) {
                Button {
                    store.send(.escape)
                } label: {
                    Label("Back", systemImage: "chevron.left")
                        .labelStyle(.iconOnly)
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(Text("Back one level"))

                Text("Stage Tuning")
                    .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Text("L3")
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Spacer(minLength: PipSpacing.withinGroup)
                if model.isModified {
                    modifiedBadge
                }
                PipMonoReadout("catalog \(model.catalogVersion)")
            }
            Picker("Stage", selection: stageBinding) {
                ForEach(model.stages) { descriptor in
                    Text(descriptor.label).tag(descriptor.stage)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .accessibilityLabel(Text("Stage"))
            .accessibilityHint(Text("Choose which pipeline stage to tune at L3."))
        }
        .padding(.horizontal, PipSpacing.drawerHorizontal)
        .padding(.vertical, PipSpacing.withinGroup)
    }

    private var stageBinding: Binding<ConfigStage> {
        Binding(
            get: { model.selectedStage },
            set: { newStage in
                if model.selectStage(newStage) {
                    // Persist the stage in the shell so ⌘⇧I and Esc return to it.
                    store.send(.selectL3Stage(newStage))
                }
            }
        )
    }

    private var modifiedBadge: some View {
        Text(model.modifiedBadge)
            .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
            .foregroundStyle(theme.palette.accentInk.swiftUIColor)
            .padding(.horizontal, 8)
            .padding(.vertical, 2)
            .background(Capsule().fill(theme.palette.accent.swiftUIColor))
            .accessibilityLabel(
                Text("\(model.modifiedCount) fields differ from the active profile")
            )
    }

    // MARK: Content

    private var content: some View {
        VStack(alignment: .leading, spacing: PipSpacing.betweenSections) {
            stageSummary
            VStack(spacing: 0) {
                ForEach(model.commonControls) { control in
                    controlRow(control)
                    if control.id != model.commonControls.last?.id {
                        Divider()
                            .overlay(theme.palette.hairline.swiftUIColor)
                    }
                }
            }
            if model.advancedCount > 0 {
                advancedFold
            }
            diffPreview
        }
        .padding(PipSpacing.drawerHorizontal)
    }

    private var stageSummary: some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            HStack(spacing: PipSpacing.withinGroup) {
                Text(model.stageLabel)
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Text("\(model.commonControls.count) common")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                if model.advancedCount > 0 {
                    Text("· \(model.advancedCount) advanced")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
                Spacer(minLength: 0)
            }
            Text(
                "Draft values are measured against the active profile. "
                    + "Unsupported knobs stay visible and disabled with the exact reason."
            )
            .font(PipTypeRole.caption.font(in: theme))
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text("\(model.stageLabel) stage tuning"))
    }

    private func controlRow(_ control: L3Control) -> some View {
        let enabled = model.isEnabled(control.itemId)
        return VStack(alignment: .leading, spacing: PipSpacing.base) {
            HStack(spacing: PipSpacing.withinGroup) {
                Text(control.label)
                    .font(PipTypeRole.body.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                if model.controlIsModified(control.itemId) {
                    Text("Modified")
                        .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.accent.swiftUIColor)
                }
                Spacer(minLength: PipSpacing.withinGroup)
                Text(effectLabel(control.effectScope))
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }

            if let reason = model.disabledReason(for: control.itemId) {
                Label(reason, systemImage: "exclamationmark.triangle")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.warning.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
            }

            controlEditor(control)

            HStack(spacing: PipSpacing.betweenControls) {
                Text(effectiveLabel(control))
                Text("Requested \(L3ValueFormatter.text(model.value(for: control.itemId), control: control))")
                Text("Default \(L3ValueFormatter.text(control.defaultValue, control: control))")
                Spacer(minLength: 0)
                if model.controlIsModified(control.itemId) {
                    Button("Reset") {
                        model.resetField(control.itemId)
                    }
                    .buttonStyle(.plain)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .accessibilityLabel(Text("Reset \(control.label) to the active profile"))
                }
            }
            .font(PipTypeRole.caption.font(in: theme))
            .foregroundStyle(theme.palette.muted.swiftUIColor)

            Text(control.tooltip)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.vertical, PipSpacing.withinGroup)
        .opacity(enabled ? 1 : 0.6)
        .help(model.disabledReason(for: control.itemId) ?? control.tooltip)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text(control.label))
        .accessibilityValue(
            Text(
                "\(L3ValueFormatter.text(model.value(for: control.itemId), control: control)); "
                    + "\(effectiveLabel(control)); "
                    + "default \(L3ValueFormatter.text(control.defaultValue, control: control))"
            )
        )
        .accessibilityHint(
            Text(model.disabledReason(for: control.itemId) ?? control.tooltip)
        )
    }

    @ViewBuilder
    private func controlEditor(_ control: L3Control) -> some View {
        let enabled = model.isEnabled(control.itemId)
        switch control.valueType {
        case .bool:
            Toggle(
                "On",
                isOn: Binding(
                    get: { model.value(for: control.itemId) == .bool(true) },
                    set: { commit(.bool($0), control: control) }
                )
            )
            .toggleStyle(.switch)
            .labelsHidden()
            .disabled(!enabled)
            .accessibilityLabel(Text(control.label))

        case .enumeration:
            enumMenu(control)

        case .int, .float:
            L3NumericControlRow(
                control: control,
                value: model.value(for: control.itemId).l3DoubleValue
                    ?? control.bounds?.minimum
                    ?? 0,
                enabled: enabled,
                onCommit: { commit(.double($0), control: control) }
            )

        case .string:
            TextField(
                control.label,
                text: Binding(
                    get: { model.value(for: control.itemId).l3StringValue ?? "" },
                    set: { commit(.string($0), control: control) }
                )
            )
            .textFieldStyle(.roundedBorder)
            .disabled(!enabled)
            .accessibilityLabel(Text(control.label))
        }
    }

    private func enumMenu(_ control: L3Control) -> some View {
        let choices = (control.choices ?? []).compactMap(\.l3StringValue)
        let current = model.value(for: control.itemId).l3StringValue ?? ""
        return Menu {
            ForEach(choices, id: \.self) { choice in
                if let reason = model.unavailableChoiceReason(
                    for: control.itemId,
                    choice: choice
                ) {
                    Button("\(choice) — \(reason)") {}
                        .disabled(true)
                } else {
                    Button(choice) { commit(.string(choice), control: control) }
                }
            }
        } label: {
            HStack(spacing: 4) {
                Text(current)
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Image(systemName: "chevron.up.chevron.down")
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(
                RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                    .fill(theme.palette.canvas.swiftUIColor.opacity(0.5))
            )
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .fixedSize()
        .disabled(!model.isEnabled(control.itemId))
        .accessibilityLabel(Text(control.label))
        .accessibilityValue(Text(current))
    }

    private var advancedFold: some View {
        DisclosureGroup(isExpanded: $advancedExpanded) {
            VStack(spacing: 0) {
                ForEach(model.advancedControls) { control in
                    controlRow(control)
                    if control.id != model.advancedControls.last?.id {
                        Divider()
                            .overlay(theme.palette.hairline.swiftUIColor)
                    }
                }
            }
        } label: {
            HStack {
                Text("Advanced / Raw (\(model.advancedCount) more)")
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Spacer()
                Text("Collapsed by default")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
        }
        .accessibilityLabel(
            Text("Advanced or raw controls, \(model.advancedCount) more, collapsed")
        )
    }

    private var diffPreview: some View {
        let diff = model.diff()
        return VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            HStack {
                Text("Diff vs active profile")
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Spacer()
                Text(diff.isModified ? model.modifiedBadge : "No changes")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            if diff.isModified {
                ForEach(diff.changes, id: \.itemId) { change in
                    Text(change.summary)
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                        .textSelection(.enabled)
                }
            } else {
                Text("Draft matches the active profile; nothing will be applied or saved.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
        }
        .padding(PipSpacing.withinGroup)
        .background(theme.palette.canvas.swiftUIColor.opacity(0.35))
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text("Draft diff against the active profile"))
    }

    // MARK: Footer

    private var footer: some View {
        let availabilities = model.footerAvailability(
            isPaused: isRunPaused,
            frozenInputAvailable: frozenInputAvailable
        )
        return FlowLayout(spacing: PipSpacing.withinGroup) {
            ForEach(availabilities) { availability in
                Button(availability.label) {
                    perform(availability)
                }
                .buttonStyle(.plain)
                .font(PipTypeRole.metadata.font(in: theme))
                .foregroundStyle(
                    availability.enabled
                        ? theme.palette.ink.swiftUIColor
                        : theme.palette.muted.swiftUIColor
                )
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(
                    RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                        .fill(
                            availability.enabled
                                ? theme.palette.muted.swiftUIColor.opacity(0.12)
                                : theme.palette.muted.swiftUIColor.opacity(0.05)
                        )
                )
                .disabled(!availability.enabled)
                .help(availability.reason ?? availability.label)
                .accessibilityLabel(Text(availability.label))
                .accessibilityHint(Text(availability.reason ?? ""))
            }
        }
        .padding(.horizontal, PipSpacing.drawerHorizontal)
        .padding(.vertical, PipSpacing.withinGroup)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("Stage tuning actions"))
    }

    private var frozenInputAvailable: Bool {
        guard let step = store.state.selectedStepPresentation else { return true }
        return step.before.isRetained
    }

    private func perform(_ availability: L3FooterAvailability) {
        guard availability.enabled else {
            if let reason = availability.reason {
                store.send(.notice(reason))
            }
            return
        }
        switch availability.actionId {
        case "predict_only":
            if let step = store.state.selectedStepPresentation, !step.before.isRetained {
                forkPreview = .blocked(
                    L3BlockedReplayNotice(
                        reason: .pruned,
                        detail: "Step \(step.stepId) was recorded without retained pixels, "
                            + "so the frozen input needed for a predict-only fork is gone."
                    )
                )
            } else {
                store.send(
                    .notice(
                        "Predict Only is ready: the engine reruns the frozen capture with "
                            + "the draft values and zero desktop input. The app↔engine fork "
                            + "binding lands with M1·4."
                    )
                )
            }
        case "apply_next_step":
            store.send(
                .notice(
                    "The draft applies to the next step only. Every action still passes "
                        + "policy and the native pre-dispatch gate; the engine binding lands "
                        + "with M1·4."
                )
            )
        case "save_profile":
            store.send(
                .notice(
                    "Save Profile needs the engine profile store; the draft and its exact "
                        + "diff are ready to persist (M1·4)."
                )
            )
        case "reset_field":
            if let itemId = lastEditedControlId ?? model.diff().changes.first?.itemId {
                model.resetField(itemId)
            }
        case "reset_stage":
            model.resetStage(model.selectedStage)
        default:
            break
        }
    }

    // MARK: Helpers

    private func commit(_ value: JSONScalar, control: L3Control) {
        if model.setValue(value, for: control.itemId) {
            lastEditedControlId = control.itemId
        }
    }

    private func effectiveLabel(_ control: L3Control) -> String {
        if let value = model.effectiveValue(for: control.itemId) {
            return "Effective \(L3ValueFormatter.text(value, control: control))"
        }
        if model.status(for: control.itemId) == .disabled {
            return "Effective not applied"
        }
        return "Effective not resolved"
    }

    private func effectLabel(_ scope: EffectScope) -> String {
        switch scope {
        case .nextPrediction: return "Next prediction"
        case .nextStep: return "Next step"
        case .modelReload: return "Model reload"
        case .newRun: return "New run"
        }
    }

    private var unavailableState: some View {
        VStack(spacing: PipSpacing.withinGroup) {
            Image(systemName: "slider.horizontal.3")
                .font(.system(size: 22))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)
            Text("Catalog unavailable")
                .font(PipTypeRole.body.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Text(
                "The compiled-in L3 catalog could not be decoded. Controls stay hidden "
                    + "rather than showing invented values."
            )
            .font(PipTypeRole.metadata.font(in: theme))
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .multilineTextAlignment(.center)
            .frame(maxWidth: 360)
        }
        .padding(PipSpacing.betweenSections)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text("Stage tuning catalog unavailable"))
    }
}

// MARK: - Numeric control

private struct L3NumericControlRow: View {
    let control: L3Control
    let value: Double
    let enabled: Bool
    let onCommit: (Double) -> Void

    @Environment(\.pipTheme) private var theme
    @State private var text: String

    init(
        control: L3Control,
        value: Double,
        enabled: Bool,
        onCommit: @escaping (Double) -> Void
    ) {
        self.control = control
        self.value = value
        self.enabled = enabled
        self.onCommit = onCommit
        _text = State(initialValue: Self.format(value, control: control))
    }

    private var bounds: ClosedRange<Double> {
        guard let bounds = control.bounds, bounds.maximum > bounds.minimum else {
            return 0...1
        }
        return bounds.minimum...bounds.maximum
    }

    private var step: Double {
        control.valueType == .int ? 1 : 0.01
    }

    var body: some View {
        HStack(spacing: PipSpacing.withinGroup) {
            Slider(
                value: Binding(
                    get: { min(max(value, bounds.lowerBound), bounds.upperBound) },
                    set: { onCommit($0) }
                ),
                in: bounds,
                step: step
            )
            .disabled(!enabled)
            .accessibilityLabel(Text("\(control.label) slider"))

            TextField("Value", text: $text)
                .textFieldStyle(.roundedBorder)
                .font(PipTypeRole.monospaced.font(in: theme))
                .frame(width: 72)
                .disabled(!enabled)
                .onSubmit { commit() }
                .onChange(of: value) { _, newValue in
                    text = Self.format(newValue, control: control)
                }
                .accessibilityLabel(Text("\(control.label) numeric value"))

            Text(control.bounds?.unit ?? "")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
    }

    private func commit() {
        let cleaned = text.replacingOccurrences(of: ",", with: ".")
        guard let parsed = Double(cleaned), parsed.isFinite else {
            text = Self.format(value, control: control)
            return
        }
        onCommit(parsed)
        text = Self.format(parsed, control: control)
    }

    private static func format(_ value: Double, control: L3Control) -> String {
        control.valueType == .int
            ? String(Int(value.rounded()))
            : String(format: "%.2f", value)
    }
}
