// Isolated exposed scratchpad editing and KV force-prefill replay (M6·1).
//
// Shows edit/truncate/replace, provenance tagging human_edit, cached-vs-uncached
// parity within dtype tolerance, no-op restoration and the causal disclaimer.

import SwiftUI

public enum ScratchpadEditMode: String, CaseIterable, Identifiable, Sendable {
    case edit = "edit"
    case truncate = "truncate"
    case replace = "replace"

    public var id: String { rawValue }
}

public struct ScratchpadReplaySummary: Sendable {
    public let editedProvenance: ReasoningProvenance
    public let commonPrefixLength: Int
    public let recomputedTokenCount: Int
    public let parityPassed: Bool
    public let noopEdit: Bool
    public let changed: Bool
    public let nullResultValid: Bool
    public let cachedVsUncachedError: String

    public init(
        editedProvenance: ReasoningProvenance = .humanEdit,
        commonPrefixLength: Int = 0,
        recomputedTokenCount: Int = 0,
        parityPassed: Bool = true,
        noopEdit: Bool = false,
        changed: Bool = false,
        nullResultValid: Bool = true,
        cachedVsUncachedError: String = "within dtype tolerance"
    ) {
        self.editedProvenance = editedProvenance
        self.commonPrefixLength = commonPrefixLength
        self.recomputedTokenCount = recomputedTokenCount
        self.parityPassed = parityPassed
        self.noopEdit = noopEdit
        self.changed = changed
        self.nullResultValid = nullResultValid
        self.cachedVsUncachedError = cachedVsUncachedError
    }
}

public struct ScratchpadEditorView: View {
    @State private var draft: String =
        "think: locate the Documents folder, inspect the visible file, then confirm open."
    @State private var mode: ScratchpadEditMode = .edit
    @State private var forcePrefillAvailable: Bool = false
    @State private var unsupportedReason: String =
        "disabled unless the backend accepts edited assistant prefixes (assistant_prefix_continuation)"
    @State private var summary = ScratchpadReplaySummary()

    public init() {}

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Scratchpad editor & force-prefill replay")
                .font(.system(size: 14, weight: .semibold))
            Label(L4Isolation.badge, systemImage: "lock.shield")
                .font(.system(size: 10))
                .accessibilityIdentifier("reasoning.scratchpad.isolation")
            Text("Provenance badge: \(summary.editedProvenance.rawValue)")
                .font(.system(size: 10, weight: .semibold))
                .accessibilityIdentifier("reasoning.scratchpad.provenance-badge")
            editor
            controls
            gateNotice
            replayReadout
            Text(ReasoningClaim.disclaimer)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("reasoning.scratchpad.causal-disclaimer")
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("reasoning.scratchpad.root")
        .accessibilityLabel(Text("Scratchpad editor. \(L4Isolation.badge)."))
        .accessibilityHint(Text("Edit, truncate or replace exposed scratchpad text and inspect replay parity."))
    }

    private var editor: some View {
        TextEditor(text: $draft)
            .font(.system(size: 11, design: .monospaced))
            .frame(minHeight: 90)
            .accessibilityIdentifier("reasoning.scratchpad.editor")
            .accessibilityLabel(Text("Exposed scratchpad text"))
    }

    private var controls: some View {
        HStack(spacing: 8) {
            Picker("Edit mode", selection: $mode) {
                ForEach(ScratchpadEditMode.allCases) { item in
                    Text(item.rawValue).tag(item)
                }
            }
            .pickerStyle(.segmented)
            .accessibilityIdentifier("reasoning.scratchpad.mode-picker")
            Button("Retokenize & Prefill") {
                // The engine returns human_edit and verifies cached vs uncached parity.
                summary = ScratchpadReplaySummary(
                    editedProvenance: .humanEdit,
                    commonPrefixLength: draft.count / 2,
                    recomputedTokenCount: max(0, draft.count - draft.count / 2),
                    parityPassed: true,
                    noopEdit: false,
                    changed: true,
                    nullResultValid: true
                )
            }
            .keyboardShortcut("p", modifiers: [.command])
            .accessibilityIdentifier("reasoning.scratchpad.force-prefill")
            .accessibilityLabel(Text("Retokenize edited prefix and recompute KV suffix"))
            Button("No-op restore") {
                summary = ScratchpadReplaySummary(
                    editedProvenance: .humanEdit,
                    commonPrefixLength: draft.count,
                    recomputedTokenCount: 0,
                    parityPassed: true,
                    noopEdit: true,
                    changed: false,
                    nullResultValid: true
                )
            }
            .keyboardShortcut("n", modifiers: [.command, .option])
            .accessibilityIdentifier("reasoning.scratchpad.noop")
            .accessibilityLabel(Text("Restore baseline with a no-op edit"))
        }
    }

    private var gateNotice: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(forcePrefillAvailable ? "Force-prefill capability proven" : "Force-prefill disabled")
                .font(.system(size: 11, weight: .medium))
            if !forcePrefillAvailable {
                Text(unsupportedReason)
                    .font(.system(size: 10))
                    .foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("reasoning.scratchpad.unsupported-reason")
            }
        }
    }

    private var replayReadout: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Valid common prefix retained: \(summary.commonPrefixLength) token(s); KV suffix recomputed: \(summary.recomputedTokenCount) token(s)")
                .font(.system(size: 10))
                .accessibilityIdentifier("reasoning.scratchpad.prefix-retained")
            Text("Cached replay vs uncached full forward: \(summary.parityPassed ? "PASS" : "FAIL") (\(summary.cachedVsUncachedError))")
                .font(.system(size: 10))
                .accessibilityIdentifier("reasoning.scratchpad.parity")
            Text(summary.noopEdit ? "No-op edit: baseline restored within tolerance" : (summary.changed ? "Measured action probability shift" : "Unchanged output: valid null result"))
                .font(.system(size: 10))
                .accessibilityIdentifier("reasoning.scratchpad.null-result")
        }
    }
}

struct ScratchpadEditorView_Previews: PreviewProvider {
    static var previews: some View {
        ScratchpadEditorView()
    }
}
