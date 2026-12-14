// KV cache inspection, editing, quantization and attention-sink view (M7·3).
//
// Consumes the M5·3 ModelSession/KVCacheState/TensorHandleStore/ParityTolerance
// contracts. Named K/V coordinates are addressed by (layer, kv_head,
// sequence_pos, head_dim) with explicit dtype, shape, axes and byte size.
// Operations are gated on the empirically demonstrated M5·3 kv_fork_edit
// capability; unsupported backends show an explicit disabled reason.

import SwiftUI

public enum KVLabFeatureID: String, CaseIterable, Identifiable, Codable, Sendable {
    case prefixReuse = "prefix_reuse"
    case selectiveEviction = "selective_eviction"
    case kvQuantization = "kv_quantization"
    case attentionSinkRetention = "attention_sink_retention"
    case rawKVEdit = "raw_kv_edit"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .prefixReuse: return "Prefix reuse"
        case .selectiveEviction: return "Selective eviction"
        case .kvQuantization: return "KV quantization"
        case .attentionSinkRetention: return "Attention-sink retention"
        case .rawKVEdit: return "Raw K/V tensor edit"
        }
    }

    public var accessibilityIdentifier: String {
        "decoder.kv.feature.\(rawValue)"
    }
}

public struct KVTensorCoordinate: Equatable, Sendable {
    public let kind: String
    public let layer: Int
    public let kvHead: Int
    public let sequencePos: Int
    public let headDim: Int

    public var label: String {
        "kind=\(kind) layer=\(layer) kv_head=\(kvHead) sequence_pos=\(sequencePos) head_dim=\(headDim)"
    }

    public init(kind: String, layer: Int, kvHead: Int, sequencePos: Int, headDim: Int) {
        self.kind = kind
        self.layer = layer
        self.kvHead = kvHead
        self.sequencePos = sequencePos
        self.headDim = headDim
    }
}

public struct KVFeatureGate: Identifiable, Equatable, Sendable {
    public let feature: KVLabFeatureID
    public let enabled: Bool
    public let reason: String
    public let requiredCapability: String
    public let backendID: String

    public var id: String { feature.rawValue }

    public init(
        feature: KVLabFeatureID,
        enabled: Bool,
        reason: String,
        requiredCapability: String = "kv_fork_edit",
        backendID: String
    ) {
        self.feature = feature
        self.enabled = enabled
        self.reason = reason
        self.requiredCapability = requiredCapability
        self.backendID = backendID
    }
}

public struct KVTensorInspectionSummary: Equatable, Sendable {
    public let coordinate: KVTensorCoordinate
    public let handleID: String
    public let dtype: String
    public let shape: [Int]
    public let axes: [String]
    public let byteSize: Int
    public let value: Double

    public var shapeLabel: String {
        shape.map { String($0) }.joined(separator: "×")
    }
}

public struct KVQuantizationReadout: Equatable, Sendable {
    public let granularity: String
    public let originalDtype: String
    public let originalByteSize: Int
    public let quantizedByteSize: Int
    public let scaleByteSize: Int
    public let compressionRatio: Double
    public let maxAbsError: Double
    public let rmse: Double
    public let formula: String

    public var totalQuantizedBytes: Int { quantizedByteSize + scaleByteSize }
}

public struct KVParityReadout: Equatable, Sendable {
    public let passed: Bool
    public let dtype: String
    public let maxAbsTolerance: Double
    public let maxRelTolerance: Double
    public let maxAbsError: Double
    public let maxRelError: Double
    public let prefixLength: Int
    public let detail: String
}

public struct KVCacheLabModel: Equatable, Sendable {
    public let backendID: String
    public let featureGates: [KVFeatureGate]
    public let inspection: KVTensorInspectionSummary
    public let quantization: KVQuantizationReadout
    public let cachedParity: KVParityReadout
    public let quantizedParity: KVParityReadout
    public let sinkCitation: String
    public let sinkTokens: Int
    public let recentWindow: Int
    public let retainedPositions: [Int]
    public let baselineRestoredDigestMatch: Bool
    public let staleCacheRejectedBy: String

    public init(
        backendID: String = "reference_transformer_numpy",
        featureGates: [KVFeatureGate] = KVCacheLabModel.sampleGates(),
        inspection: KVTensorInspectionSummary = KVCacheLabModel.sampleInspection(),
        quantization: KVQuantizationReadout = KVCacheLabModel.sampleQuantization(),
        cachedParity: KVParityReadout = KVCacheLabModel.sampleCachedParity(),
        quantizedParity: KVParityReadout = KVCacheLabModel.sampleQuantizedParity(),
        sinkCitation: String = "Xiao et al., 2024, Efficient Streaming Language Models with Attention Sinks (StreamingLLM)",
        sinkTokens: Int = 4,
        recentWindow: Int = 4,
        retainedPositions: [Int] = [0, 1, 2, 3, 60, 61, 62, 63],
        baselineRestoredDigestMatch: Bool = true,
        staleCacheRejectedBy: String = "StaleCacheBindingError"
    ) {
        self.backendID = backendID
        self.featureGates = featureGates
        self.inspection = inspection
        self.quantization = quantization
        self.cachedParity = cachedParity
        self.quantizedParity = quantizedParity
        self.sinkCitation = sinkCitation
        self.sinkTokens = sinkTokens
        self.recentWindow = recentWindow
        self.retainedPositions = retainedPositions
        self.baselineRestoredDigestMatch = baselineRestoredDigestMatch
        self.staleCacheRejectedBy = staleCacheRejectedBy
    }

    public static func sampleGates() -> [KVFeatureGate] {
        [
            KVFeatureGate(
                feature: .prefixReuse,
                enabled: true,
                reason: "M5·3 kv_fork_edit capability demonstrated; M5·3 owns cache binding and invalidation",
                backendID: "reference_transformer_numpy"
            ),
            KVFeatureGate(
                feature: .selectiveEviction,
                enabled: true,
                reason: "M5·3 kv_fork_edit capability demonstrated; edits operate on isolated forks",
                backendID: "reference_transformer_numpy"
            ),
            KVFeatureGate(
                feature: .kvQuantization,
                enabled: true,
                reason: "M5·3 kv_fork_edit capability demonstrated; symmetric int8 error readout available",
                backendID: "reference_transformer_numpy"
            ),
            KVFeatureGate(
                feature: .attentionSinkRetention,
                enabled: true,
                reason: "M5·3 kv_fork_edit capability demonstrated; keep initial sink tokens plus recent window",
                backendID: "reference_transformer_numpy"
            ),
            KVFeatureGate(
                feature: .rawKVEdit,
                enabled: false,
                reason: "kv_fork_edit capability is not demonstrated on backend 'open_weight_local_torch_transformers': no local open-weight checkpoint configured",
                backendID: "open_weight_local_torch_transformers"
            )
        ]
    }

    public static func sampleInspection() -> KVTensorInspectionSummary {
        KVTensorInspectionSummary(
            coordinate: KVTensorCoordinate(kind: "k", layer: 0, kvHead: 0, sequencePos: 0, headDim: 0),
            handleID: "tensor-handle-demo",
            dtype: "float64",
            shape: [1, 4, 14, 8],
            axes: ["batch", "kv_head", "sequence_pos", "head_dim"],
            byteSize: 3584,
            value: 0.8723
        )
    }

    public static func sampleQuantization() -> KVQuantizationReadout {
        KVQuantizationReadout(
            granularity: "per_token",
            originalDtype: "float64",
            originalByteSize: 28672,
            quantizedByteSize: 4096,
            scaleByteSize: 1024,
            compressionRatio: 5.33,
            maxAbsError: 0.0065,
            rmse: 0.0021,
            formula: "q = round(x / scale).clip(-127, 127); x_hat = q * scale"
        )
    }

    public static func sampleCachedParity() -> KVParityReadout {
        KVParityReadout(
            passed: true,
            dtype: "float64",
            maxAbsTolerance: 1e-9,
            maxRelTolerance: 1e-8,
            maxAbsError: 5.6e-16,
            maxRelError: 2.1e-16,
            prefixLength: 13,
            detail: "unmodified bound cache suffix decode vs uncached full forward"
        )
    }

    public static func sampleQuantizedParity() -> KVParityReadout {
        KVParityReadout(
            passed: false,
            dtype: "float64",
            maxAbsTolerance: 1e-9,
            maxRelTolerance: 1e-8,
            maxAbsError: 0.0016,
            maxRelError: 0.0005,
            prefixLength: 13,
            detail: "symmetric int8 quantized cache decode vs uncached full forward (honest lossy error)"
        )
    }
}

public struct KVCacheLabView: View {
    public let model: KVCacheLabModel

    public init(model: KVCacheLabModel = KVCacheLabModel()) {
        self.model = model
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                header
                coordinatesCard
                featureGates
                quantizationCard
                parityCard
                sinkCard
                restorationCard
            }
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("decoder.kv.root")
        .accessibilityLabel(
            Text("KV cache inspection and editing lab. \(L4Isolation.badge). Isolated predict-only research.")
        )
        .accessibilityHint(
            Text("Inspect named K/V coordinates, feature gates, quantization error, sink retention and cached-vs-uncached parity.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("KV cache lab")
                .font(.system(size: 15, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
            Spacer()
            Text("M5·3 owns cache identity")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
        }
    }

    private var coordinatesCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Named K/V tensor inspection")
                .font(.system(size: 12, weight: .semibold))
            Text(model.inspection.coordinate.label)
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("decoder.kv.coordinate")
            Text("dtype: \(model.inspection.dtype) · shape: \(model.inspection.shapeLabel) · byte_size: \(model.inspection.byteSize)")
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("decoder.kv.tensor-metadata")
            Text("axes: [\(model.inspection.axes.joined(separator: ", "))] · value: \(String(format: "%.4f", model.inspection.value)) · handle: \(model.inspection.handleID)")
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("decoder.kv.tensor-axes")
            Text("Inspected via M5·3 TensorHandleStore bounded private handle; raw tensors never enter view payloads.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
        }
    }

    private var featureGates: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Operation-gated features (kv_fork_edit probe)")
                .font(.system(size: 12, weight: .semibold))
            ForEach(model.featureGates) { gate in
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(gate.feature.title)
                            .font(.system(size: 11, weight: .medium))
                        Text(gate.enabled ? "Enabled" : "Disabled")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(gate.enabled ? Color.green : Color.orange)
                    }
                    Text("required capability: \(gate.requiredCapability) · backend: \(gate.backendID)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Text(gate.reason)
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .padding(6)
                .background(RoundedRectangle(cornerRadius: 5).fill(Color.secondary.opacity(0.05)))
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier(gate.feature.accessibilityIdentifier)
                .accessibilityLabel(
                    Text(gate.enabled ? "\(gate.feature.title) enabled" : "\(gate.feature.title) disabled: \(gate.reason)")
                )
            }
            if let disabled = model.featureGates.first(where: { !$0.enabled }) {
                Text("Unsupported feature disabled with concrete reason: \(disabled.reason)")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("decoder.kv.unsupported-reason")
            }
        }
    }

    private var quantizationCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Symmetric int8 KV quantization (\(model.quantization.granularity))")
                .font(.system(size: 12, weight: .semibold))
            Text(model.quantization.formula)
                .font(.system(size: 10, design: .monospaced))
            Text("original: \(model.quantization.originalByteSize) B (\(model.quantization.originalDtype)) → quantized: \(model.quantization.quantizedByteSize) B + scales \(model.quantization.scaleByteSize) B (ratio \(String(format: "%.2f", model.quantization.compressionRatio))×)")
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("decoder.kv.quantization-bytes")
            Text("max abs error: \(String(format: "%.6f", model.quantization.maxAbsError)) · rmse: \(String(format: "%.6f", model.quantization.rmse))")
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("decoder.kv.quantization-error")
        }
    }

    private var parityCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Cached vs uncached reference parity (declared dtype tolerance)")
                .font(.system(size: 12, weight: .semibold))
            parityRow("unmodified cached", model.cachedParity, id: "decoder.kv.parity-cached")
            parityRow("quantized cache", model.quantizedParity, id: "decoder.kv.parity-quantized")
        }
    }

    private func parityRow(_ label: String, _ parity: KVParityReadout, id: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 6) {
                Text(label)
                    .font(.system(size: 11, weight: .medium))
                Text(parity.passed ? "parity passed" : "parity failed honestly")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(parity.passed ? Color.green : Color.orange)
            }
            Text("\(parity.dtype) tolerance atol=\(String(format: "%.1e", parity.maxAbsTolerance)) rtol=\(String(format: "%.1e", parity.maxRelTolerance)) · max_abs=\(String(format: "%.3e", parity.maxAbsError)) max_rel=\(String(format: "%.3e", parity.maxRelError))")
                .font(.system(size: 10, design: .monospaced))
            Text(parity.detail)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
        }
        .padding(6)
        .background(RoundedRectangle(cornerRadius: 5).fill(Color.secondary.opacity(0.05)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier(id)
        .accessibilityLabel(Text("\(label): \(parity.passed ? "passed" : "failed") max abs error \(parity.maxAbsError)"))
    }

    private var sinkCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Attention-sink retention")
                .font(.system(size: 12, weight: .semibold))
            Text(model.sinkCitation)
                .font(.system(size: 10))
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("decoder.kv.sink-citation")
            Text("keep initial \(model.sinkTokens) sink tokens + sliding recent window \(model.recentWindow); retained positions: \(model.retainedPositions.map { String($0) }.joined(separator: ", "))")
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("decoder.kv.sink-window")
        }
    }

    private var restorationCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Baseline restore and cache invalidation")
                .font(.system(size: 12, weight: .semibold))
            Text(model.baselineRestoredDigestMatch ? "M5·3 snapshot/restore reproduced identical cache digest and binding" : "Baseline restore digest mismatch")
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(model.baselineRestoredDigestMatch ? Color.green : Color.red)
                .accessibilityIdentifier("decoder.kv.restore-baseline")
            Text("Stale reuse after prompt/adapter/model change fails loudly via M5·3 \(model.staleCacheRejectedBy).")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("decoder.kv.stale-invalidation")
        }
    }
}

struct KVCacheLabView_Previews: PreviewProvider {
    static var previews: some View {
        KVCacheLabView()
    }
}
