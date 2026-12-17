// P3·1 live decoder trace panel.
//
// Interactive ordered processor pipeline (enable/disable/reorder stages, tune
// temperature / top-k / top-p / min-p / typical-p / penalties / logit bias,
// enter a JSON-schema grammar), a token-by-token entropy strip, and a token
// inspector that shows the raw (pre-processor) and post-stage top-5
// distributions, exact masked-token counts, and which processor rejected each
// raw candidate. Every value shown comes from `/v1/labs/decoder/trace`; the
// provenance badge says "Live MLX" only when the real MLX backend produced it.
// Isolated predict-only research: zero live desktop input.

import SwiftUI

/// Live decoder trace surface driven by `PipDecoderLabStore`.
public struct DecoderLiveTracePanel: View {
    @ObservedObject public var store: PipDecoderLabStore
    @State private var hoveredStepIndex: Int?

    public init(store: PipDecoderLabStore) {
        self.store = store
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            DecoderPromptControls(store: store)
            DecoderProcessorPipelineEditor(store: store)
            runRow
            messages
            if let trace = store.trace {
                DecoderTraceSummaryView(trace: trace, diff: store.diff)
                DecoderEntropyStrip(
                    steps: trace.tokenSteps,
                    selectedIndex: store.selectedStepIndex,
                    onSelect: { store.selectedStepIndex = $0 },
                    onHover: { hoveredStepIndex = $0 }
                )
                if let step = inspectedStep(in: trace) {
                    DecoderTokenInspector(
                        step: step,
                        activeBiases: store.biases,
                        onBias: { tokenId, bias in store.setBias(tokenId: tokenId, bias: bias) },
                        onClearBias: { tokenId in store.removeBias(tokenId: tokenId) }
                    )
                }
            } else {
                Text("No live trace yet. Configure the pipeline and press Run trace (⌘↩). Until then the sample fixture is shown in the other panels.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("decoder.live.empty")
            }
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("decoder.live.root")
        .accessibilityLabel(
            Text("Live decoder trace. \(L4Isolation.badge). Isolated predict-only research. Provenance \(store.provenanceLabel).")
        )
    }

    private func inspectedStep(in trace: LabDecoderTraceResponse) -> LabDecoderStep? {
        if let hoveredStepIndex, let hovered = trace.steps.first(where: { $0.index == hoveredStepIndex }) {
            return hovered
        }
        return store.selectedStep
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Live logit pipeline")
                .font(.system(size: 15, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
            Spacer()
            Label(store.provenanceLabel, systemImage: store.provenance.symbolName)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(
                    Capsule().fill(
                        store.isLiveMLX ? Color.green.opacity(0.18) : Color.secondary.opacity(0.12)
                    )
                )
                .accessibilityIdentifier("decoder.live.provenance")
                .accessibilityLabel(Text("Provenance: \(store.provenanceLabel)"))
        }
    }

    private var runRow: some View {
        HStack(spacing: 8) {
            Button {
                Task { await store.run() }
            } label: {
                Label(store.isRunning ? "Running…" : "Run trace", systemImage: "play.fill")
            }
            .disabled(store.isRunning || !store.isConnected)
            .keyboardShortcut(.return, modifiers: [.command])
            .accessibilityIdentifier("decoder.live.run")
            .accessibilityLabel(Text("Run a live decoder trace with the current pipeline and seed"))

            Button("Reset pipeline") { store.resetPipeline() }
                .disabled(store.isRunning)
                .accessibilityIdentifier("decoder.live.reset")
                .accessibilityLabel(Text("Reset the processor pipeline to defaults"))

            if store.isRunning {
                ProgressView().controlSize(.small)
            }
            Spacer()
            if !store.isConnected {
                Text("Engine not connected")
                    .font(.system(size: 10))
                    .foregroundStyle(.orange)
            }
        }
    }

    @ViewBuilder
    private var messages: some View {
        if let error = store.errorMessage {
            Text(error)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.red)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("decoder.live.error")
        }
        if let status = store.statusMessage {
            Text(status)
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("decoder.live.status")
        }
    }
}

// MARK: - Prompt / seed controls

struct DecoderPromptControls: View {
    @ObservedObject var store: PipDecoderLabStore

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Prompt")
                .font(.system(size: 12, weight: .semibold))
            TextEditor(text: $store.prompt)
                .font(.system(size: 11, design: .monospaced))
                .frame(minHeight: 54, maxHeight: 90)
                .overlay(RoundedRectangle(cornerRadius: 5).stroke(Color.secondary.opacity(0.25)))
                .accessibilityIdentifier("decoder.live.prompt")
                .accessibilityLabel(Text("Decoder trace prompt"))
            HStack(spacing: 10) {
                TextField("Model (blank = active model)", text: $store.modelId)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 11, design: .monospaced))
                    .accessibilityIdentifier("decoder.live.model")
                    .accessibilityLabel(Text("Model id, blank uses the active MLX model"))
                Stepper(value: $store.seed, in: 0...999_999) {
                    Text("seed \(store.seed)")
                        .font(.system(size: 11, design: .monospaced))
                }
                .accessibilityIdentifier("decoder.live.seed")
                .accessibilityLabel(Text("Sampling seed \(store.seed)"))
                Stepper(value: $store.maxNewTokens, in: 1...256, step: 8) {
                    Text("max \(store.maxNewTokens) tok")
                        .font(.system(size: 11, design: .monospaced))
                }
                .accessibilityIdentifier("decoder.live.max-tokens")
                .accessibilityLabel(Text("Maximum new tokens \(store.maxNewTokens)"))
                Toggle("Chat template", isOn: $store.useChatTemplate)
                    .toggleStyle(.checkbox)
                    .font(.system(size: 11))
                    .accessibilityIdentifier("decoder.live.chat-template")
            }
        }
    }
}

// MARK: - Processor pipeline editor

struct DecoderProcessorPipelineEditor: View {
    @ObservedObject var store: PipDecoderLabStore
    @State private var newBiasToken: String = ""
    @State private var newBiasValue: String = "-100"

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Processor pipeline (ordered · runs top to bottom)")
                .font(.system(size: 12, weight: .semibold))
            ForEach(Array(store.processors.enumerated()), id: \.element.id) { index, spec in
                processorRow(index: index, spec: spec)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("decoder.live.pipeline")
    }

    private func processorRow(index: Int, spec: LabDecoderProcessorSpec) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                Text("\(index + 1)")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .frame(width: 18)
                Toggle(
                    isOn: Binding(
                        get: { store.isEnabled(spec.name) },
                        set: { store.setEnabled(spec.name, $0) }
                    )
                ) {
                    Text("\(spec.name.rawValue) · \(spec.name.title)")
                        .font(.system(size: 11, weight: .medium))
                }
                .toggleStyle(.checkbox)
                .accessibilityIdentifier("decoder.live.processor.\(spec.name.rawValue).toggle")
                .accessibilityLabel(Text("\(spec.name.title) \(spec.enabled ? "enabled" : "disabled")"))
                Spacer()
                Button {
                    store.move(spec.name, up: true)
                } label: {
                    Image(systemName: "chevron.up")
                }
                .buttonStyle(.plain)
                .disabled(index == 0)
                .accessibilityIdentifier("decoder.live.processor.\(spec.name.rawValue).up")
                .accessibilityLabel(Text("Move \(spec.name.title) earlier"))
                Button {
                    store.move(spec.name, up: false)
                } label: {
                    Image(systemName: "chevron.down")
                }
                .buttonStyle(.plain)
                .disabled(index == store.processors.count - 1)
                .accessibilityIdentifier("decoder.live.processor.\(spec.name.rawValue).down")
                .accessibilityLabel(Text("Move \(spec.name.title) later"))
            }
            if spec.enabled {
                parameterControls(spec)
                    .padding(.leading, 26)
            }
        }
        .padding(6)
        .background(
            RoundedRectangle(cornerRadius: 6)
                .fill(spec.enabled ? Color.accentColor.opacity(0.06) : Color.secondary.opacity(0.04))
        )
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("decoder.live.processor.\(spec.name.rawValue)")
    }

    @ViewBuilder
    private func parameterControls(_ spec: LabDecoderProcessorSpec) -> some View {
        switch spec.name {
        case .temperature:
            slider(spec.name, label: "T", value: spec.value ?? 0.7, range: 0...2, step: 0.05)
        case .topK:
            Stepper(
                value: Binding(
                    get: { spec.k ?? 40 },
                    set: { store.setValue(.topK, value: Double($0)) }
                ),
                in: 1...500
            ) {
                Text("k = \(spec.k ?? 40)").font(.system(size: 10, design: .monospaced))
            }
            .accessibilityIdentifier("decoder.live.param.top_k")
        case .topP:
            slider(spec.name, label: "p", value: spec.p ?? 0.95, range: 0.05...1, step: 0.01)
        case .minP:
            slider(spec.name, label: "min_p", value: spec.p ?? 0.05, range: 0...0.5, step: 0.01)
        case .typicalP:
            slider(spec.name, label: "typical_p", value: spec.p ?? 0.9, range: 0.05...1, step: 0.01)
        case .repetitionPenalty:
            penaltyControls(spec, range: 1...2)
        case .frequencyPenalty:
            penaltyControls(spec, range: -1...1)
        case .logitBias:
            biasControls()
        case .grammar:
            VStack(alignment: .leading, spacing: 4) {
                Text("JSON schema constraint (type/properties/required/additionalProperties/items/enum/minimum/maximum)")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                TextEditor(text: $store.grammarSchemaText)
                    .font(.system(size: 10, design: .monospaced))
                    .frame(minHeight: 110, maxHeight: 180)
                    .overlay(RoundedRectangle(cornerRadius: 5).stroke(Color.secondary.opacity(0.25)))
                    .accessibilityIdentifier("decoder.live.param.grammar-schema")
                    .accessibilityLabel(Text("JSON schema used to mask illegal tokens"))
            }
        }
    }

    private func slider(
        _ name: LabDecoderProcessorName,
        label: String,
        value: Double,
        range: ClosedRange<Double>,
        step: Double
    ) -> some View {
        HStack(spacing: 8) {
            Text("\(label) = \(String(format: "%.2f", value))")
                .font(.system(size: 10, design: .monospaced))
                .frame(width: 110, alignment: .leading)
            Slider(
                value: Binding(get: { value }, set: { store.setValue(name, value: $0) }),
                in: range,
                step: step
            )
            .accessibilityIdentifier("decoder.live.param.\(name.rawValue)")
            .accessibilityLabel(Text("\(name.title) \(label) \(String(format: "%.2f", value))"))
        }
    }

    private func penaltyControls(_ spec: LabDecoderProcessorSpec, range: ClosedRange<Double>) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            slider(spec.name, label: "penalty", value: spec.penalty ?? 1.0, range: range, step: 0.05)
            Stepper(
                value: Binding(
                    get: { spec.contextSize ?? 64 },
                    set: { store.setContextSize(spec.name, $0) }
                ),
                in: 1...4096,
                step: 16
            ) {
                Text("context window = \(spec.contextSize ?? 64) tokens")
                    .font(.system(size: 10, design: .monospaced))
            }
            .accessibilityIdentifier("decoder.live.param.\(spec.name.rawValue).context")
        }
    }

    private func biasControls() -> some View {
        VStack(alignment: .leading, spacing: 4) {
            let entries = store.biases.sorted { $0.key < $1.key }
            if entries.isEmpty {
                Text("No biases. Use “Bias −100” on a candidate in the token inspector, or add one below.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
            ForEach(entries, id: \.key) { entry in
                HStack(spacing: 6) {
                    Text("token \(entry.key) → \(String(format: "%+.1f", entry.value))")
                        .font(.system(size: 10, design: .monospaced))
                    Button("Remove") { store.removeBias(tokenId: entry.key) }
                        .buttonStyle(.plain)
                        .font(.system(size: 10))
                        .accessibilityIdentifier("decoder.live.bias.\(entry.key).remove")
                        .accessibilityLabel(Text("Remove bias on token \(entry.key)"))
                }
                .accessibilityIdentifier("decoder.live.bias.\(entry.key)")
            }
            HStack(spacing: 6) {
                TextField("token id", text: $newBiasToken)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 90)
                    .accessibilityIdentifier("decoder.live.bias.new-token")
                TextField("bias", text: $newBiasValue)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 70)
                    .accessibilityIdentifier("decoder.live.bias.new-value")
                Button("Add bias") {
                    if let token = Int(newBiasToken.trimmingCharacters(in: .whitespaces)),
                       let bias = Double(newBiasValue.trimmingCharacters(in: .whitespaces)) {
                        store.setBias(tokenId: token, bias: bias)
                        newBiasToken = ""
                    }
                }
                .accessibilityIdentifier("decoder.live.bias.add")
                .accessibilityLabel(Text("Add a token logit bias"))
            }
            .font(.system(size: 10))
        }
    }
}

// MARK: - Summary + diff

struct DecoderTraceSummaryView: View {
    let trace: LabDecoderTraceResponse
    let diff: LabDecoderTraceDiff?

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Output")
                .font(.system(size: 12, weight: .semibold))
            Text(trace.generatedText.isEmpty ? "∅" : trace.generatedText)
                .font(.system(size: 11, design: .monospaced))
                .textSelection(.enabled)
                .padding(6)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 5).fill(Color.secondary.opacity(0.08)))
                .accessibilityIdentifier("decoder.live.output")
            Text("\(trace.modelId) · \(trace.tokenSteps.count) tokens · finish \(trace.finishReason) · seed \(trace.seed) · \(trace.sampler) · vocab \(trace.vocabSize) · prompt \(trace.promptTokenCount) tok · evidence \(trace.evidence)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text("Stage order: \(trace.stageOrder.joined(separator: " → "))")
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("decoder.live.stage-order")
            if let tps = trace.timing.decodeTokensPerS {
                Text("decode \(String(format: "%.1f", tps)) tok/s · total \(String(format: "%.0f", trace.timing.totalMs ?? 0)) ms")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            if let failure = trace.failureReason {
                Text("Failure: \(failure)")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.red)
                    .accessibilityIdentifier("decoder.live.failure")
            }
            if let grammar = trace.grammar {
                grammarResult(grammar)
            }
            if let diff {
                diffBanner(diff)
            }
        }
    }

    private func grammarResult(_ grammar: LabDecoderGrammarResult) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(grammar.valid ? "Final runtime validation: valid JSON matching the schema" : "Final runtime validation: INVALID")
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(grammar.valid ? Color.green : Color.red)
            ForEach(grammar.errors, id: \.self) { error in
                Text(error)
                    .font(.system(size: 10))
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }
            let counts = grammar.maskedCounts.compactMap { $0 }
            if let low = counts.min(), let high = counts.max() {
                Text("grammar-masked tokens per step: \(low)…\(high) of \(trace.vocabSize)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("decoder.live.grammar-result")
    }

    private func diffBanner(_ diff: LabDecoderTraceDiff) -> some View {
        let changed = diff.changedProcessors.isEmpty ? "no processor change" : diff.changedProcessors.joined(separator: ", ")
        let message: String
        if !diff.sameSeed || !diff.sameModel {
            message = "Previous run used a different seed or model — not an apples-to-apples diff."
        } else if let first = diff.firstDivergence {
            message = "Same seed: first divergence at step \(first) (\(diff.changedStepCount) steps differ) after changing \(changed)."
        } else {
            message = "Same seed: identical token sequence after changing \(changed)."
        }
        return Label(message, systemImage: "arrow.left.arrow.right")
            .font(.system(size: 10, weight: .medium))
            .padding(6)
            .background(RoundedRectangle(cornerRadius: 5).fill(Color.accentColor.opacity(0.1)))
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityIdentifier("decoder.live.diff")
    }
}

// MARK: - Entropy strip

struct DecoderEntropyStrip: View {
    let steps: [LabDecoderStep]
    let selectedIndex: Int?
    let onSelect: (Int) -> Void
    let onHover: (Int?) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Token entropy strip (raw model entropy · click to pin, hover to peek)")
                .font(.system(size: 12, weight: .semibold))
            ScrollView(.horizontal, showsIndicators: true) {
                HStack(spacing: 2) {
                    ForEach(steps) { step in
                        chip(step)
                    }
                }
                .padding(.vertical, 2)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("decoder.live.entropy-strip")
    }

    private func chip(_ step: LabDecoderStep) -> some View {
        let bits = step.rawEntropyBits ?? 0
        let heat = min(1.0, bits / 4.0)
        let selected = step.index == selectedIndex
        return Text(DecoderTokenDisplay.visible(step.tokenText ?? "∅", isEos: step.isEos))
            .font(.system(size: 11, design: .monospaced))
            .padding(.horizontal, 3)
            .padding(.vertical, 2)
            .background(RoundedRectangle(cornerRadius: 3).fill(Color.orange.opacity(0.08 + 0.6 * heat)))
            .overlay(
                RoundedRectangle(cornerRadius: 3)
                    .stroke(selected ? Color.accentColor : Color.clear, lineWidth: 1.5)
            )
            .onTapGesture { onSelect(step.index) }
            .onHover { inside in onHover(inside ? step.index : nil) }
            .accessibilityElement(children: .ignore)
            .accessibilityAddTraits(.isButton)
            .accessibilityIdentifier("decoder.live.token.\(step.index)")
            .accessibilityLabel(
                Text("Token \(step.index): \(step.tokenText ?? "none"), entropy \(String(format: "%.2f", bits)) bits")
            )
            .accessibilityAction { onSelect(step.index) }
    }
}

enum DecoderTokenDisplay {
    static func visible(_ text: String, isEos: Bool) -> String {
        if isEos { return "⟨eos⟩" }
        let shown = text
            .replacingOccurrences(of: "\n", with: "↵")
            .replacingOccurrences(of: "\t", with: "⇥")
            .replacingOccurrences(of: "\r", with: "␍")
        if shown.isEmpty { return "∅" }
        if shown.allSatisfy({ $0 == " " }) { return String(repeating: "·", count: shown.count) }
        return shown
    }

    static func probability(_ value: Double?) -> String {
        guard let value else { return "—" }
        if value > 0 && value < 0.0001 { return String(format: "%.1e", value) }
        return String(format: "%.4f", value)
    }
}

// MARK: - Token inspector

struct DecoderTokenInspector: View {
    let step: LabDecoderStep
    let activeBiases: [Int: Double]
    let onBias: (Int, Double) -> Void
    let onClearBias: (Int) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Token \(step.index) · “\(DecoderTokenDisplay.visible(step.tokenText ?? "∅", isEos: step.isEos))” · id \(step.tokenId.map(String.init) ?? "—")")
                .font(.system(size: 12, weight: .semibold, design: .monospaced))
            Text("final p = \(DecoderTokenDisplay.probability(step.probability)) (logprob \(format(step.logprob))) · raw p = \(DecoderTokenDisplay.probability(step.rawProbability)) · raw rank \(step.rawRank.map(String.init) ?? "—")")
                .font(.system(size: 10, design: .monospaced))
            Text("entropy raw \(format(step.rawEntropyBits)) bits → final \(format(step.finalEntropyBits)) bits · allowed after pipeline \(step.finalAllowedCount.map(String.init) ?? "—")" + (step.grammarMaskedCount.map { " · grammar masked \($0)" } ?? ""))
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            rawTopSection
            ForEach(step.stages.dropFirst()) { stage in
                stageSection(stage)
            }
            Text(DecoderLabRegistration.marginDisclaimer)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 6).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("decoder.live.inspector")
    }

    private var rawTopSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Raw top-5 (before processors) → final probability · rejected by")
                .font(.system(size: 11, weight: .semibold))
            ForEach(step.rawTop) { candidate in
                HStack(spacing: 6) {
                    Text("“\(DecoderTokenDisplay.visible(candidate.text, isEos: false))”")
                        .font(.system(size: 10, design: .monospaced))
                        .frame(width: 110, alignment: .leading)
                    Text("#\(candidate.tokenId)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .frame(width: 70, alignment: .leading)
                    Text("raw \(DecoderTokenDisplay.probability(candidate.probability))")
                        .font(.system(size: 10, design: .monospaced))
                        .frame(width: 90, alignment: .leading)
                    Text("final \(DecoderTokenDisplay.probability(candidate.finalProbability))")
                        .font(.system(size: 10, design: .monospaced))
                        .frame(width: 100, alignment: .leading)
                    Text(candidate.eliminatedBy.map { "masked by \($0)" } ?? "kept")
                        .font(.system(size: 10, weight: .medium))
                        .foregroundStyle(candidate.eliminatedBy == nil ? Color.green : Color.orange)
                    Spacer()
                    if activeBiases[candidate.tokenId] != nil {
                        Button("Clear bias") { onClearBias(candidate.tokenId) }
                            .font(.system(size: 10))
                            .accessibilityIdentifier("decoder.live.inspector.clear-bias.\(candidate.tokenId)")
                    } else {
                        Button("Bias −100") { onBias(candidate.tokenId, -100) }
                            .font(.system(size: 10))
                            .accessibilityIdentifier("decoder.live.inspector.ban.\(candidate.tokenId)")
                            .accessibilityLabel(Text("Apply a −100 logit bias to token \(candidate.tokenId)"))
                    }
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("decoder.live.inspector.raw.\(candidate.tokenId)")
            }
        }
    }

    private func stageSection(_ stage: LabDecoderStageTrace) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("after \(stage.name): masked \(stage.maskedCount) (+\(stage.newlyMasked)) · allowed \(stage.allowedCount) · H \(format(stage.entropyBits)) bits · chosen p \(DecoderTokenDisplay.probability(stage.chosenProbability)) rank \(stage.chosenRank.map(String.init) ?? "masked")")
                .font(.system(size: 10, weight: .semibold, design: .monospaced))
            Text(stage.top.map { "“\(DecoderTokenDisplay.visible($0.text, isEos: false))” \(DecoderTokenDisplay.probability($0.probability))" }.joined(separator: "  "))
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("decoder.live.inspector.stage.\(stage.name)")
    }

    private func format(_ value: Double?) -> String {
        guard let value else { return "—" }
        return String(format: "%.3f", value)
    }
}
