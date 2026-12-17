// Pip v2 · P0·2 Loopback Labs HTTP + SSE client.
//
// Shares `DaemonEndpointConfig` (loopback origin + per-launch bearer token) with
// `PipChatHTTPClient` and speaks to the `/v1/labs/*` and `/v1/rag/*` routes on
// `pip_chat.daemon`:
//   - GET  /v1/labs/capabilities
//   - GET  /v1/labs/memory
//   - GET  /v1/labs/jobs
//   - GET  /v1/labs/jobs/{id}/events  (SSE)
//   - POST /v1/labs/jobs/{id}/cancel
//   - POST /v1/labs/decoder/trace     (P3·1 live MLX decoder trace)
//   - POST /v1/labs/internals/{tokenize,logit-lens,steer,saliency}  (P3·2 white-box probes)
//   - GET/POST   /v1/rag/collections
//   - GET/DELETE /v1/rag/collections/{id}
//   - POST       /v1/rag/collections/{id}/index
//   - POST       /v1/rag/query
//
// All types are pure Foundation + PipSchema Codable models so unit tests can
// drive the client with `URLProtocol` mocks and zero live GPU dependency.

import Foundation
import PipSchema

// MARK: - Provenance & capabilities

/// Honest provenance indicator surfaced in Pip's Labs header.
public enum LabProvenanceKind: String, Codable, CaseIterable, Equatable, Sendable {
    case liveMLX = "live_mlx"
    case liveOllama = "live_ollama"
    case numpyReference = "numpy_reference"
    case sampleFixture = "sample_fixture"

    public var label: String {
        switch self {
        case .liveMLX: return "Live MLX"
        case .liveOllama: return "Live Ollama"
        case .numpyReference: return "NumPy Reference"
        case .sampleFixture: return "Sample Fixture"
        }
    }

    public var shortDetail: String {
        switch self {
        case .liveMLX:
            return "White-box Apple Silicon MLX runtime active"
        case .liveOllama:
            return "Black-box Ollama HTTP runtime (switch to Local MLX for white-box & LoRA)"
        case .numpyReference:
            return "Deterministic CPU NumPy reference runtime"
        case .sampleFixture:
            return "Offline sample fixture preview"
        }
    }

    public var symbolName: String {
        switch self {
        case .liveMLX: return "cpu"
        case .liveOllama: return "server.rack"
        case .numpyReference: return "function"
        case .sampleFixture: return "doc.text"
        }
    }
}

/// One locally cached MLX checkpoint discovered on disk by the daemon.
public struct LabLocalMLXModel: Codable, Equatable, Identifiable, Sendable {
    public let modelId: String
    public let path: String
    public let source: String
    public let sizeBytes: Int
    public let modelType: String?
    public let quantizationBits: Int?
    public let hasChatTemplate: Bool
    public let adapters: [String]

    public var id: String { modelId }

    public init(
        modelId: String,
        path: String,
        source: String = "local",
        sizeBytes: Int = 0,
        modelType: String? = nil,
        quantizationBits: Int? = nil,
        hasChatTemplate: Bool = false,
        adapters: [String] = []
    ) {
        self.modelId = modelId
        self.path = path
        self.source = source
        self.sizeBytes = sizeBytes
        self.modelType = modelType
        self.quantizationBits = quantizationBits
        self.hasChatTemplate = hasChatTemplate
        self.adapters = adapters
    }
}

/// Response from `GET /v1/labs/capabilities`.
public struct LabCapabilities: Codable, Equatable, Sendable {
    public let activeProvider: String
    public let providerKind: String
    public let activeModel: String
    public let loadedMlxModel: String?
    public let mlxInstalled: Bool
    public let mlxWorkerAlive: Bool
    public let whiteboxSupported: Bool
    public let loraSupported: Bool
    public let dpoSupported: Bool
    public let grpoSupported: Bool
    public let provenance: LabProvenanceKind
    public let localMlxModels: [LabLocalMLXModel]
    public let unavailableReasons: [String: String]
    public let activeAdapterId: String?
    public let activeAdapterName: String?
    public let activeAdapterPath: String?
    public let adapterScale: Double

    public init(
        activeProvider: String,
        providerKind: String,
        activeModel: String = "",
        loadedMlxModel: String? = nil,
        mlxInstalled: Bool,
        mlxWorkerAlive: Bool = false,
        whiteboxSupported: Bool,
        loraSupported: Bool,
        dpoSupported: Bool = false,
        grpoSupported: Bool = false,
        provenance: LabProvenanceKind,
        localMlxModels: [LabLocalMLXModel] = [],
        unavailableReasons: [String: String] = [:],
        activeAdapterId: String? = nil,
        activeAdapterName: String? = nil,
        activeAdapterPath: String? = nil,
        adapterScale: Double = 1.0
    ) {
        self.activeProvider = activeProvider
        self.providerKind = providerKind
        self.activeModel = activeModel
        self.loadedMlxModel = loadedMlxModel
        self.mlxInstalled = mlxInstalled
        self.mlxWorkerAlive = mlxWorkerAlive
        self.whiteboxSupported = whiteboxSupported
        self.loraSupported = loraSupported
        self.dpoSupported = dpoSupported
        self.grpoSupported = grpoSupported
        self.provenance = provenance
        self.localMlxModels = localMlxModels
        self.unavailableReasons = unavailableReasons
        self.activeAdapterId = activeAdapterId
        self.activeAdapterName = activeAdapterName
        self.activeAdapterPath = activeAdapterPath
        self.adapterScale = adapterScale
    }

    private enum CodingKeys: String, CodingKey {
        case activeProvider
        case providerKind
        case activeModel
        case loadedMlxModel
        case mlxInstalled
        case mlxWorkerAlive
        case whiteboxSupported
        case loraSupported
        case dpoSupported
        case grpoSupported
        case provenance
        case localMlxModels
        case unavailableReasons
        case activeAdapterId
        case activeAdapterName
        case activeAdapterPath
        case adapterScale
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.activeProvider = try container.decode(String.self, forKey: .activeProvider)
        self.providerKind = try container.decode(String.self, forKey: .providerKind)
        self.activeModel = try container.decodeIfPresent(String.self, forKey: .activeModel) ?? ""
        self.loadedMlxModel = try container.decodeIfPresent(String.self, forKey: .loadedMlxModel)
        self.mlxInstalled = try container.decodeIfPresent(Bool.self, forKey: .mlxInstalled) ?? false
        self.mlxWorkerAlive = try container.decodeIfPresent(Bool.self, forKey: .mlxWorkerAlive) ?? false
        self.whiteboxSupported = try container.decodeIfPresent(Bool.self, forKey: .whiteboxSupported) ?? false
        self.loraSupported = try container.decodeIfPresent(Bool.self, forKey: .loraSupported) ?? false
        self.dpoSupported = try container.decodeIfPresent(Bool.self, forKey: .dpoSupported) ?? false
        self.grpoSupported = try container.decodeIfPresent(Bool.self, forKey: .grpoSupported) ?? false
        self.provenance = try container.decodeIfPresent(LabProvenanceKind.self, forKey: .provenance) ?? .sampleFixture
        self.localMlxModels = try container.decodeIfPresent([LabLocalMLXModel].self, forKey: .localMlxModels) ?? []
        self.unavailableReasons = try container.decodeIfPresent([String: String].self, forKey: .unavailableReasons) ?? [:]
        self.activeAdapterId = try container.decodeIfPresent(String.self, forKey: .activeAdapterId)
        self.activeAdapterName = try container.decodeIfPresent(String.self, forKey: .activeAdapterName)
        self.activeAdapterPath = try container.decodeIfPresent(String.self, forKey: .activeAdapterPath)
        self.adapterScale = try container.decodeIfPresent(Double.self, forKey: .adapterScale) ?? 1.0
    }

    public var primaryUnavailableReason: String? {
        for key in ["whitebox", "lora", "dpo", "grpo"] {
            if let reason = unavailableReasons[key], !reason.isEmpty {
                return reason
            }
        }
        return unavailableReasons.values.first { !$0.isEmpty }
    }
}

// MARK: - Memory status

public struct LabOllamaLoadedModel: Codable, Equatable, Identifiable, Sendable {
    public let name: String
    public let sizeBytes: Int
    public let sizeVramBytes: Int
    public let residentBytes: Int
    public let expiresAt: String?

    public var id: String { name }

    public init(
        name: String,
        sizeBytes: Int = 0,
        sizeVramBytes: Int = 0,
        residentBytes: Int = 0,
        expiresAt: String? = nil
    ) {
        self.name = name
        self.sizeBytes = sizeBytes
        self.sizeVramBytes = sizeVramBytes
        self.residentBytes = residentBytes
        self.expiresAt = expiresAt
    }
}

public struct LabMemoryLeaseRecord: Codable, Equatable, Identifiable, Sendable {
    public let leaseId: String
    public let owner: String
    public let modelId: String
    public let estimatedBytes: Int
    public let evictedOllamaModels: [String]

    public var id: String { leaseId }

    public init(
        leaseId: String,
        owner: String,
        modelId: String,
        estimatedBytes: Int,
        evictedOllamaModels: [String] = []
    ) {
        self.leaseId = leaseId
        self.owner = owner
        self.modelId = modelId
        self.estimatedBytes = estimatedBytes
        self.evictedOllamaModels = evictedOllamaModels
    }
}

/// Response from `GET /v1/labs/memory`.
public struct LabMemoryStatus: Codable, Equatable, Sendable {
    private static let bytesPerGiB: Double = 1_073_741_824.0

    public let profileId: String
    public let totalUnifiedBytes: Int
    public let osAndUiReserveBytes: Int
    public let stopPathReserveBytes: Int
    public let safetyMarginBytes: Int
    public let availableForModelBytes: Int
    public let ollamaLoadedBytes: Int
    public let ollamaModels: [LabOllamaLoadedModel]
    public let mlxActiveBytes: Int
    public let mlxPeakBytes: Int
    public let mlxCacheBytes: Int
    public let mlxLoadedModelId: String?
    public let leasedBytes: Int
    public let committedBytes: Int
    public let headroomBytes: Int
    public let usageFraction: Double
    public let activeLeases: [LabMemoryLeaseRecord]

    public init(
        profileId: String = "apple_silicon_48gb",
        totalUnifiedBytes: Int = 48 * 1_073_741_824,
        osAndUiReserveBytes: Int = 8 * 1_073_741_824,
        stopPathReserveBytes: Int = 256 * 1_048_576,
        safetyMarginBytes: Int = 2_576_980_378,
        availableForModelBytes: Int = 40_108_052_070,
        ollamaLoadedBytes: Int = 0,
        ollamaModels: [LabOllamaLoadedModel] = [],
        mlxActiveBytes: Int = 0,
        mlxPeakBytes: Int = 0,
        mlxCacheBytes: Int = 0,
        mlxLoadedModelId: String? = nil,
        leasedBytes: Int = 0,
        committedBytes: Int = 0,
        headroomBytes: Int = 40_108_052_070,
        usageFraction: Double = 0.0,
        activeLeases: [LabMemoryLeaseRecord] = []
    ) {
        self.profileId = profileId
        self.totalUnifiedBytes = totalUnifiedBytes
        self.osAndUiReserveBytes = osAndUiReserveBytes
        self.stopPathReserveBytes = stopPathReserveBytes
        self.safetyMarginBytes = safetyMarginBytes
        self.availableForModelBytes = availableForModelBytes
        self.ollamaLoadedBytes = ollamaLoadedBytes
        self.ollamaModels = ollamaModels
        self.mlxActiveBytes = mlxActiveBytes
        self.mlxPeakBytes = mlxPeakBytes
        self.mlxCacheBytes = mlxCacheBytes
        self.mlxLoadedModelId = mlxLoadedModelId
        self.leasedBytes = leasedBytes
        self.committedBytes = committedBytes
        self.headroomBytes = headroomBytes
        self.usageFraction = usageFraction
        self.activeLeases = activeLeases
    }

    public var committedGiB: Double { Double(committedBytes) / Self.bytesPerGiB }
    public var availableGiB: Double { Double(availableForModelBytes) / Self.bytesPerGiB }
    public var totalGiB: Double { Double(totalUnifiedBytes) / Self.bytesPerGiB }
    public var mlxActiveGiB: Double { Double(mlxActiveBytes) / Self.bytesPerGiB }
    public var mlxPeakGiB: Double { Double(mlxPeakBytes) / Self.bytesPerGiB }
    public var ollamaLoadedGiB: Double { Double(ollamaLoadedBytes) / Self.bytesPerGiB }
    public var headroomGiB: Double { Double(headroomBytes) / Self.bytesPerGiB }

    public var clampedUsageFraction: Double {
        min(1.0, max(0.0, usageFraction))
    }

    public var compactLabel: String {
        String(format: "%.1f / %.1f GB", committedGiB, availableGiB)
    }

    public var detailedTooltip: String {
        let mlxPart = mlxLoadedModelId.map { "MLX (\($0)): \(String(format: "%.2f", mlxActiveGiB)) GB active / \(String(format: "%.2f", mlxPeakGiB)) GB peak" }
            ?? "MLX: \(String(format: "%.2f", mlxActiveGiB)) GB active / \(String(format: "%.2f", mlxPeakGiB)) GB peak"
        let ollamaPart = "Ollama: \(String(format: "%.2f", ollamaLoadedGiB)) GB (\(ollamaModels.count) loaded)"
        let headroomPart = "Headroom: \(String(format: "%.2f", headroomGiB)) GB of \(String(format: "%.1f", availableGiB)) GB usable (\(String(format: "%.0f", totalGiB)) GB unified)"
        return "\(mlxPart)\n\(ollamaPart)\n\(headroomPart)"
    }
}

// MARK: - Jobs & SSE events

public enum LabJobStatus: String, Codable, CaseIterable, Equatable, Sendable {
    case queued
    case running
    case paused
    case completed
    case cancelled
    case failed

    public var isTerminal: Bool {
        switch self {
        case .completed, .cancelled, .failed:
            return true
        case .queued, .running, .paused:
            return false
        }
    }
}

public struct LabJobRecord: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let kind: String
    public let title: String
    public let status: LabJobStatus
    public let progress: Double
    public let createdAtMs: Int
    public let startedAtMs: Int?
    public let finishedAtMs: Int?
    public let updatedAtMs: Int
    public let modelId: String?
    public let provenance: String
    public let metadata: [String: JSONValue]
    public let result: [String: JSONValue]?
    public let error: String?
    public let eventCount: Int

    public init(
        id: String,
        kind: String,
        title: String,
        status: LabJobStatus,
        progress: Double = 0.0,
        createdAtMs: Int = 0,
        startedAtMs: Int? = nil,
        finishedAtMs: Int? = nil,
        updatedAtMs: Int = 0,
        modelId: String? = nil,
        provenance: String = LabProvenanceKind.liveMLX.rawValue,
        metadata: [String: JSONValue] = [:],
        result: [String: JSONValue]? = nil,
        error: String? = nil,
        eventCount: Int = 0
    ) {
        self.id = id
        self.kind = kind
        self.title = title
        self.status = status
        self.progress = progress
        self.createdAtMs = createdAtMs
        self.startedAtMs = startedAtMs
        self.finishedAtMs = finishedAtMs
        self.updatedAtMs = updatedAtMs
        self.modelId = modelId
        self.provenance = provenance
        self.metadata = metadata
        self.result = result
        self.error = error
        self.eventCount = eventCount
    }
}

public struct LabJobEvent: Codable, Equatable, Sendable {
    public let seq: Int
    public let jobId: String
    public let event: String
    public let timestampMs: Int
    public let data: [String: JSONValue]

    public init(
        seq: Int,
        jobId: String,
        event: String,
        timestampMs: Int,
        data: [String: JSONValue] = [:]
    ) {
        self.seq = seq
        self.jobId = jobId
        self.event = event
        self.timestampMs = timestampMs
        self.data = data
    }

    /// Decode one parsed SSE frame from `/v1/labs/jobs/{id}/events`.
    public static func decode(frame: PipSSEFrame) -> LabJobEvent? {
        guard let bytes = frame.data.data(using: .utf8) else { return nil }
        return try? ChatJSON.decoder().decode(LabJobEvent.self, from: bytes)
    }
}

public struct LabJobListResponse: Codable, Equatable, Sendable {
    public let jobs: [LabJobRecord]
}

public struct LabJobCancelResponse: Codable, Equatable, Sendable {
    public let job: LabJobRecord
    public let status: LabJobStatus
}

// MARK: - RAG wire models (`/v1/rag/*`)

/// One local RAG collection persisted in `RagStore`.
public struct RagCollection: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let name: String
    public let rootPaths: [String]
    public let chunkStrategy: String
    public let chunkSize: Int
    public let chunkOverlap: Int
    public let embedModel: String
    public let createdAt: Int
    public let documentCount: Int
    public let chunkCount: Int
    public let lastIndexedAt: Int?

    public init(
        id: String,
        name: String,
        rootPaths: [String] = [],
        chunkStrategy: String = "recursive_text",
        chunkSize: Int = 512,
        chunkOverlap: Int = 64,
        embedModel: String = "nomic-embed-text",
        createdAt: Int = 0,
        documentCount: Int = 0,
        chunkCount: Int = 0,
        lastIndexedAt: Int? = nil
    ) {
        self.id = id
        self.name = name
        self.rootPaths = rootPaths
        self.chunkStrategy = chunkStrategy
        self.chunkSize = chunkSize
        self.chunkOverlap = chunkOverlap
        self.embedModel = embedModel
        self.createdAt = createdAt
        self.documentCount = documentCount
        self.chunkCount = chunkCount
        self.lastIndexedAt = lastIndexedAt
    }

    private enum CodingKeys: String, CodingKey {
        case id
        case name
        case rootPaths
        case chunkStrategy
        case chunkSize
        case chunkOverlap
        case embedModel
        case createdAt
        case documentCount
        case chunkCount
        case lastIndexedAt
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try container.decode(String.self, forKey: .id)
        self.name = try container.decode(String.self, forKey: .name)
        self.rootPaths = try container.decodeIfPresent([String].self, forKey: .rootPaths) ?? []
        self.chunkStrategy = try container.decodeIfPresent(String.self, forKey: .chunkStrategy) ?? "recursive_text"
        self.chunkSize = try container.decodeIfPresent(Int.self, forKey: .chunkSize) ?? 512
        self.chunkOverlap = try container.decodeIfPresent(Int.self, forKey: .chunkOverlap) ?? 64
        self.embedModel = try container.decodeIfPresent(String.self, forKey: .embedModel) ?? "nomic-embed-text"
        self.createdAt = try container.decodeIfPresent(Int.self, forKey: .createdAt) ?? 0
        self.documentCount = try container.decodeIfPresent(Int.self, forKey: .documentCount) ?? 0
        self.chunkCount = try container.decodeIfPresent(Int.self, forKey: .chunkCount) ?? 0
        self.lastIndexedAt = try container.decodeIfPresent(Int.self, forKey: .lastIndexedAt)
    }

    public var summaryBadge: String {
        "\(documentCount) docs · \(chunkCount) chunks"
    }
}

public struct RagCollectionListResponse: Codable, Equatable, Sendable {
    public let collections: [RagCollection]
}

public struct RagCreateCollectionRequest: Codable, Equatable, Sendable {
    public let name: String
    public let rootPaths: [String]
    public let chunkStrategy: String
    public let chunkSize: Int
    public let chunkOverlap: Int
    public let embedModel: String

    public init(
        name: String,
        rootPaths: [String] = [],
        chunkStrategy: String = "recursive_text",
        chunkSize: Int = 512,
        chunkOverlap: Int = 64,
        embedModel: String = "nomic-embed-text"
    ) {
        self.name = name
        self.rootPaths = rootPaths
        self.chunkStrategy = chunkStrategy
        self.chunkSize = chunkSize
        self.chunkOverlap = chunkOverlap
        self.embedModel = embedModel
    }
}

public struct RagIndexRequest: Codable, Equatable, Sendable {
    public let paths: [String]?
    public let allowLexicalOnly: Bool
    public let background: Bool

    public init(
        paths: [String]? = nil,
        allowLexicalOnly: Bool = true,
        background: Bool = false
    ) {
        self.paths = paths
        self.allowLexicalOnly = allowLexicalOnly
        self.background = background
    }
}

public struct RagIndexSummary: Codable, Equatable, Sendable {
    public let collectionId: String
    public let filesScanned: Int
    public let filesIndexed: Int
    public let filesSkipped: Int
    public let filesRemoved: Int
    public let chunksCreated: Int
    public let chunksRemoved: Int
    public let redactionsApplied: Int
    public let redactionsByKind: [String: Int]
    public let embedModel: String
    public let embeddingDim: Int?
    public let lexicalOnly: Bool
    public let durationMs: Double
    public let skippedReasons: [String: Int]
    public let collection: RagCollection?

    public init(
        collectionId: String,
        filesScanned: Int = 0,
        filesIndexed: Int = 0,
        filesSkipped: Int = 0,
        filesRemoved: Int = 0,
        chunksCreated: Int = 0,
        chunksRemoved: Int = 0,
        redactionsApplied: Int = 0,
        redactionsByKind: [String: Int] = [:],
        embedModel: String = "",
        embeddingDim: Int? = nil,
        lexicalOnly: Bool = false,
        durationMs: Double = 0.0,
        skippedReasons: [String: Int] = [:],
        collection: RagCollection? = nil
    ) {
        self.collectionId = collectionId
        self.filesScanned = filesScanned
        self.filesIndexed = filesIndexed
        self.filesSkipped = filesSkipped
        self.filesRemoved = filesRemoved
        self.chunksCreated = chunksCreated
        self.chunksRemoved = chunksRemoved
        self.redactionsApplied = redactionsApplied
        self.redactionsByKind = redactionsByKind
        self.embedModel = embedModel
        self.embeddingDim = embeddingDim
        self.lexicalOnly = lexicalOnly
        self.durationMs = durationMs
        self.skippedReasons = skippedReasons
        self.collection = collection
    }

    private enum CodingKeys: String, CodingKey {
        case collectionId
        case filesScanned
        case filesIndexed
        case filesSkipped
        case filesRemoved
        case chunksCreated
        case chunksRemoved
        case redactionsApplied
        case redactionsByKind
        case embedModel
        case embeddingDim
        case lexicalOnly
        case durationMs
        case skippedReasons
        case collection
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.collectionId = try container.decode(String.self, forKey: .collectionId)
        self.filesScanned = try container.decodeIfPresent(Int.self, forKey: .filesScanned) ?? 0
        self.filesIndexed = try container.decodeIfPresent(Int.self, forKey: .filesIndexed) ?? 0
        self.filesSkipped = try container.decodeIfPresent(Int.self, forKey: .filesSkipped) ?? 0
        self.filesRemoved = try container.decodeIfPresent(Int.self, forKey: .filesRemoved) ?? 0
        self.chunksCreated = try container.decodeIfPresent(Int.self, forKey: .chunksCreated) ?? 0
        self.chunksRemoved = try container.decodeIfPresent(Int.self, forKey: .chunksRemoved) ?? 0
        self.redactionsApplied = try container.decodeIfPresent(Int.self, forKey: .redactionsApplied) ?? 0
        self.redactionsByKind = try container.decodeIfPresent([String: Int].self, forKey: .redactionsByKind) ?? [:]
        self.embedModel = try container.decodeIfPresent(String.self, forKey: .embedModel) ?? ""
        self.embeddingDim = try container.decodeIfPresent(Int.self, forKey: .embeddingDim)
        self.lexicalOnly = try container.decodeIfPresent(Bool.self, forKey: .lexicalOnly) ?? false
        self.durationMs = try container.decodeIfPresent(Double.self, forKey: .durationMs) ?? 0.0
        self.skippedReasons = try container.decodeIfPresent([String: Int].self, forKey: .skippedReasons) ?? [:]
        self.collection = try container.decodeIfPresent(RagCollection.self, forKey: .collection)
    }

    public var compactStatusLine: String {
        let mode = lexicalOnly ? "lexical-only" : "hybrid"
        return "Indexed \(filesIndexed)/\(filesScanned) files · +\(chunksCreated) chunks · \(redactionsApplied) redactions · \(mode) · \(String(format: "%.0f", durationMs))ms"
    }
}

public struct RagRetrievalHit: Codable, Equatable, Identifiable, Sendable {
    public let chunkId: String
    public let docId: String
    public let collectionId: String
    public let sourcePath: String
    public let lineStart: Int
    public let lineEnd: Int
    public let headingPath: String
    public let text: String
    public let tokenEstimate: Int
    public let bm25Rank: Int?
    public let bm25Score: Double?
    public let vectorRank: Int?
    public let vectorScore: Double?
    public let fusedScore: Double
    public let includedInBudget: Bool
    public let excludedReason: String?

    public var id: String { chunkId }

    public init(
        chunkId: String,
        docId: String = "",
        collectionId: String = "",
        sourcePath: String,
        lineStart: Int,
        lineEnd: Int,
        headingPath: String = "",
        text: String = "",
        tokenEstimate: Int = 0,
        bm25Rank: Int? = nil,
        bm25Score: Double? = nil,
        vectorRank: Int? = nil,
        vectorScore: Double? = nil,
        fusedScore: Double = 0.0,
        includedInBudget: Bool = true,
        excludedReason: String? = nil
    ) {
        self.chunkId = chunkId
        self.docId = docId
        self.collectionId = collectionId
        self.sourcePath = sourcePath
        self.lineStart = lineStart
        self.lineEnd = lineEnd
        self.headingPath = headingPath
        self.text = text
        self.tokenEstimate = tokenEstimate
        self.bm25Rank = bm25Rank
        self.bm25Score = bm25Score
        self.vectorRank = vectorRank
        self.vectorScore = vectorScore
        self.fusedScore = fusedScore
        self.includedInBudget = includedInBudget
        self.excludedReason = excludedReason
    }

    private enum CodingKeys: String, CodingKey {
        case chunkId
        case docId
        case collectionId
        case sourcePath
        case lineStart
        case lineEnd
        case headingPath
        case text
        case tokenEstimate
        case bm25Rank
        case bm25Score
        case vectorRank
        case vectorScore
        case fusedScore
        case includedInBudget
        case excludedReason
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.chunkId = try container.decode(String.self, forKey: .chunkId)
        self.docId = try container.decodeIfPresent(String.self, forKey: .docId) ?? ""
        self.collectionId = try container.decodeIfPresent(String.self, forKey: .collectionId) ?? ""
        self.sourcePath = try container.decode(String.self, forKey: .sourcePath)
        self.lineStart = try container.decodeIfPresent(Int.self, forKey: .lineStart) ?? 1
        self.lineEnd = try container.decodeIfPresent(Int.self, forKey: .lineEnd) ?? self.lineStart
        self.headingPath = try container.decodeIfPresent(String.self, forKey: .headingPath) ?? ""
        self.text = try container.decodeIfPresent(String.self, forKey: .text) ?? ""
        self.tokenEstimate = try container.decodeIfPresent(Int.self, forKey: .tokenEstimate) ?? 0
        self.bm25Rank = try container.decodeIfPresent(Int.self, forKey: .bm25Rank)
        self.bm25Score = try container.decodeIfPresent(Double.self, forKey: .bm25Score)
        self.vectorRank = try container.decodeIfPresent(Int.self, forKey: .vectorRank)
        self.vectorScore = try container.decodeIfPresent(Double.self, forKey: .vectorScore)
        self.fusedScore = try container.decodeIfPresent(Double.self, forKey: .fusedScore) ?? 0.0
        self.includedInBudget = try container.decodeIfPresent(Bool.self, forKey: .includedInBudget) ?? true
        self.excludedReason = try container.decodeIfPresent(String.self, forKey: .excludedReason)
    }

    public var sourceBasename: String {
        let last = URL(fileURLWithPath: sourcePath).lastPathComponent
        return last.isEmpty ? sourcePath : last
    }

    public var lineRangeLabel: String {
        lineStart == lineEnd ? "L\(lineStart)" : "L\(lineStart)–\(lineEnd)"
    }

    public var fusedScoreLabel: String {
        String(format: "%.4f", fusedScore)
    }

    public var bm25RankLabel: String {
        bm25Rank.map { "#\($0)" } ?? "—"
    }

    public var bm25ScoreLabel: String {
        bm25Score.map { String(format: "%.3f", $0) } ?? "—"
    }

    public var vectorRankLabel: String {
        vectorRank.map { "#\($0)" } ?? "—"
    }

    public var vectorScoreLabel: String {
        vectorScore.map { String(format: "%.3f", $0) } ?? "—"
    }

    public var budgetBadgeLabel: String {
        if includedInBudget { return "In Budget" }
        return excludedReason.map { "Excluded (\($0))" } ?? "Excluded"
    }
}

public struct RagQueryRequest: Codable, Equatable, Sendable {
    public let collectionId: String
    public let query: String
    public let topK: Int
    public let rrfAlpha: Double
    public let minScore: Double
    public let maxContextTokens: Int?
    public let allowLexicalOnly: Bool

    public init(
        collectionId: String,
        query: String,
        topK: Int = 5,
        rrfAlpha: Double = 0.5,
        minScore: Double = 0.0,
        maxContextTokens: Int? = 2_000,
        allowLexicalOnly: Bool = true
    ) {
        self.collectionId = collectionId
        self.query = query
        self.topK = topK
        self.rrfAlpha = rrfAlpha
        self.minScore = minScore
        self.maxContextTokens = maxContextTokens
        self.allowLexicalOnly = allowLexicalOnly
    }
}

public struct RagQueryResponse: Codable, Equatable, Sendable {
    public let query: String
    public let collectionIds: [String]
    public let topK: Int
    public let rrfAlpha: Double
    public let rrfK: Int
    public let minScore: Double
    public let maxContextTokens: Int?
    public let hits: [RagRetrievalHit]
    public let usedTokens: Int
    public let includedCount: Int
    public let excludedCount: Int
    public let lexicalCandidates: Int
    public let vectorCandidates: Int
    public let timingMs: [String: Double]
    public let lexicalOnly: Bool

    public init(
        query: String,
        collectionIds: [String] = [],
        topK: Int = 5,
        rrfAlpha: Double = 0.5,
        rrfK: Int = 60,
        minScore: Double = 0.0,
        maxContextTokens: Int? = 2_000,
        hits: [RagRetrievalHit] = [],
        usedTokens: Int = 0,
        includedCount: Int = 0,
        excludedCount: Int = 0,
        lexicalCandidates: Int = 0,
        vectorCandidates: Int = 0,
        timingMs: [String: Double] = [:],
        lexicalOnly: Bool = false
    ) {
        self.query = query
        self.collectionIds = collectionIds
        self.topK = topK
        self.rrfAlpha = rrfAlpha
        self.rrfK = rrfK
        self.minScore = minScore
        self.maxContextTokens = maxContextTokens
        self.hits = hits
        self.usedTokens = usedTokens
        self.includedCount = includedCount
        self.excludedCount = excludedCount
        self.lexicalCandidates = lexicalCandidates
        self.vectorCandidates = vectorCandidates
        self.timingMs = timingMs
        self.lexicalOnly = lexicalOnly
    }

    private enum CodingKeys: String, CodingKey {
        case query
        case collectionIds
        case topK
        case rrfAlpha
        case rrfK
        case minScore
        case maxContextTokens
        case hits
        case usedTokens
        case includedCount
        case excludedCount
        case lexicalCandidates
        case vectorCandidates
        case timingMs
        case lexicalOnly
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.query = try container.decodeIfPresent(String.self, forKey: .query) ?? ""
        self.collectionIds = try container.decodeIfPresent([String].self, forKey: .collectionIds) ?? []
        self.topK = try container.decodeIfPresent(Int.self, forKey: .topK) ?? 5
        self.rrfAlpha = try container.decodeIfPresent(Double.self, forKey: .rrfAlpha) ?? 0.5
        self.rrfK = try container.decodeIfPresent(Int.self, forKey: .rrfK) ?? 60
        self.minScore = try container.decodeIfPresent(Double.self, forKey: .minScore) ?? 0.0
        self.maxContextTokens = try container.decodeIfPresent(Int.self, forKey: .maxContextTokens)
        self.hits = try container.decodeIfPresent([RagRetrievalHit].self, forKey: .hits) ?? []
        self.usedTokens = try container.decodeIfPresent(Int.self, forKey: .usedTokens) ?? 0
        self.includedCount = try container.decodeIfPresent(Int.self, forKey: .includedCount) ?? 0
        self.excludedCount = try container.decodeIfPresent(Int.self, forKey: .excludedCount) ?? 0
        self.lexicalCandidates = try container.decodeIfPresent(Int.self, forKey: .lexicalCandidates) ?? 0
        self.vectorCandidates = try container.decodeIfPresent(Int.self, forKey: .vectorCandidates) ?? 0
        self.timingMs = try container.decodeIfPresent([String: Double].self, forKey: .timingMs) ?? [:]
        self.lexicalOnly = try container.decodeIfPresent(Bool.self, forKey: .lexicalOnly) ?? false
    }

    public var totalLatencyLabel: String {
        if let total = timingMs["total_ms"] ?? timingMs["total"] {
            return String(format: "%.1f ms", total)
        }
        return "—"
    }

    public var budgetSummaryLabel: String {
        if let max = maxContextTokens {
            return "\(usedTokens) / \(max) tok (\(includedCount) in, \(excludedCount) out)"
        }
        return "\(usedTokens) tok (\(includedCount) hits)"
    }
}

// MARK: - Training Lab & LoRA Adapter wire models (`/v1/labs/datasets/*`, `/v1/labs/training/*`, `/v1/labs/adapters/*`)

public struct LabTokenStats: Codable, Equatable, Sendable {
    public let count: Int
    public let totalTokens: Int
    public let min: Int
    public let max: Int
    public let mean: Double
    public let p50: Int
    public let p95: Int

    public init(
        count: Int = 0,
        totalTokens: Int = 0,
        min: Int = 0,
        max: Int = 0,
        mean: Double = 0.0,
        p50: Int = 0,
        p95: Int = 0
    ) {
        self.count = count
        self.totalTokens = totalTokens
        self.min = min
        self.max = max
        self.mean = mean
        self.p50 = p50
        self.p95 = p95
    }

    private enum CodingKeys: String, CodingKey {
        case count, totalTokens, min, max, mean, p50, p95
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.count = try c.decodeIfPresent(Int.self, forKey: .count) ?? 0
        self.totalTokens = try c.decodeIfPresent(Int.self, forKey: .totalTokens) ?? 0
        self.min = try c.decodeIfPresent(Int.self, forKey: .min) ?? 0
        self.max = try c.decodeIfPresent(Int.self, forKey: .max) ?? 0
        self.mean = try c.decodeIfPresent(Double.self, forKey: .mean) ?? 0.0
        self.p50 = try c.decodeIfPresent(Int.self, forKey: .p50) ?? 0
        self.p95 = try c.decodeIfPresent(Int.self, forKey: .p95) ?? 0
    }
}

public struct LabSftPreviewMessage: Codable, Equatable, Sendable {
    public let role: String
    public let content: String

    public init(role: String, content: String) {
        self.role = role
        self.content = content
    }
}

public struct LabSftPreviewRecord: Codable, Equatable, Sendable {
    public let messages: [LabSftPreviewMessage]?
    public let text: String?

    public init(messages: [LabSftPreviewMessage]? = nil, text: String? = nil) {
        self.messages = messages
        self.text = text
    }

    public var summaryLine: String {
        if let msgs = messages, !msgs.isEmpty {
            return msgs.map { "\($0.role): \($0.content)" }.joined(separator: "  →  ")
        }
        return text ?? ""
    }
}

public struct LabSftDataset: Codable, Equatable, Identifiable, Sendable {
    public let datasetId: String
    public let name: String
    public let sourceKind: String
    public let format: String
    public let createdAtMs: Int
    public let datasetSha256: String
    public let trainCount: Int
    public let validCount: Int
    public let totalCount: Int
    public let valRatio: Double
    public let seed: Int
    public let sourceThreadIds: [String]
    public let sourcePath: String?
    public let redactionCount: Int
    public let redactionByKind: [String: Int]
    public let firewallPassed: Bool
    public let firewallManifestId: String
    public let checkedEvalSuites: [String]
    public let tokenHistogram: [String: Int]
    public let tokenStats: LabTokenStats
    public let samplePreview: [LabSftPreviewRecord]
    public let trainPath: String
    public let validPath: String
    public let datasetDir: String

    public var id: String { datasetId }

    public init(
        datasetId: String,
        name: String,
        sourceKind: String = "threads",
        format: String = "chat_jsonl",
        createdAtMs: Int = 0,
        datasetSha256: String = "",
        trainCount: Int = 0,
        validCount: Int = 0,
        totalCount: Int = 0,
        valRatio: Double = 0.2,
        seed: Int = 42,
        sourceThreadIds: [String] = [],
        sourcePath: String? = nil,
        redactionCount: Int = 0,
        redactionByKind: [String: Int] = [:],
        firewallPassed: Bool = true,
        firewallManifestId: String = "",
        checkedEvalSuites: [String] = [],
        tokenHistogram: [String: Int] = [:],
        tokenStats: LabTokenStats = LabTokenStats(),
        samplePreview: [LabSftPreviewRecord] = [],
        trainPath: String = "",
        validPath: String = "",
        datasetDir: String = ""
    ) {
        self.datasetId = datasetId
        self.name = name
        self.sourceKind = sourceKind
        self.format = format
        self.createdAtMs = createdAtMs
        self.datasetSha256 = datasetSha256
        self.trainCount = trainCount
        self.validCount = validCount
        self.totalCount = totalCount
        self.valRatio = valRatio
        self.seed = seed
        self.sourceThreadIds = sourceThreadIds
        self.sourcePath = sourcePath
        self.redactionCount = redactionCount
        self.redactionByKind = redactionByKind
        self.firewallPassed = firewallPassed
        self.firewallManifestId = firewallManifestId
        self.checkedEvalSuites = checkedEvalSuites
        self.tokenHistogram = tokenHistogram
        self.tokenStats = tokenStats
        self.samplePreview = samplePreview
        self.trainPath = trainPath
        self.validPath = validPath
        self.datasetDir = datasetDir
    }

    private enum CodingKeys: String, CodingKey {
        case datasetId, name, sourceKind, format, createdAtMs, datasetSha256
        case trainCount, validCount, totalCount, valRatio, seed
        case sourceThreadIds, sourcePath, redactionCount, redactionByKind
        case firewallPassed, firewallManifestId, checkedEvalSuites
        case tokenHistogram, tokenStats, samplePreview
        case trainPath, validPath, datasetDir
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.datasetId = try c.decode(String.self, forKey: .datasetId)
        self.name = try c.decodeIfPresent(String.self, forKey: .name) ?? self.datasetId
        self.sourceKind = try c.decodeIfPresent(String.self, forKey: .sourceKind) ?? "threads"
        self.format = try c.decodeIfPresent(String.self, forKey: .format) ?? "chat_jsonl"
        self.createdAtMs = try c.decodeIfPresent(Int.self, forKey: .createdAtMs) ?? 0
        self.datasetSha256 = try c.decodeIfPresent(String.self, forKey: .datasetSha256) ?? ""
        self.trainCount = try c.decodeIfPresent(Int.self, forKey: .trainCount) ?? 0
        self.validCount = try c.decodeIfPresent(Int.self, forKey: .validCount) ?? 0
        self.totalCount = try c.decodeIfPresent(Int.self, forKey: .totalCount) ?? (self.trainCount + self.validCount)
        self.valRatio = try c.decodeIfPresent(Double.self, forKey: .valRatio) ?? 0.2
        self.seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? 42
        self.sourceThreadIds = try c.decodeIfPresent([String].self, forKey: .sourceThreadIds) ?? []
        self.sourcePath = try c.decodeIfPresent(String.self, forKey: .sourcePath)
        self.redactionCount = try c.decodeIfPresent(Int.self, forKey: .redactionCount) ?? 0
        self.redactionByKind = try c.decodeIfPresent([String: Int].self, forKey: .redactionByKind) ?? [:]
        self.firewallPassed = try c.decodeIfPresent(Bool.self, forKey: .firewallPassed) ?? true
        self.firewallManifestId = try c.decodeIfPresent(String.self, forKey: .firewallManifestId) ?? ""
        self.checkedEvalSuites = try c.decodeIfPresent([String].self, forKey: .checkedEvalSuites) ?? []
        self.tokenHistogram = try c.decodeIfPresent([String: Int].self, forKey: .tokenHistogram) ?? [:]
        self.tokenStats = try c.decodeIfPresent(LabTokenStats.self, forKey: .tokenStats) ?? LabTokenStats()
        self.samplePreview = try c.decodeIfPresent([LabSftPreviewRecord].self, forKey: .samplePreview) ?? []
        self.trainPath = try c.decodeIfPresent(String.self, forKey: .trainPath) ?? ""
        self.validPath = try c.decodeIfPresent(String.self, forKey: .validPath) ?? ""
        self.datasetDir = try c.decodeIfPresent(String.self, forKey: .datasetDir) ?? ""
    }

    public var shortHash: String {
        String(datasetSha256.prefix(12))
    }

    public var splitSummaryLabel: String {
        "\(trainCount) train / \(validCount) val (\(totalCount) total)"
    }
}

public struct LabDatasetListResponse: Codable, Equatable, Sendable {
    public let datasets: [LabSftDataset]
}

public struct LabExportThreadsRequest: Codable, Equatable, Sendable {
    public let threadIds: [String]
    public let name: String?
    public let valRatio: Double
    public let seed: Int
    public let includeSystemPrompt: Bool
    public let granularity: String

    public init(
        threadIds: [String],
        name: String? = nil,
        valRatio: Double = 0.2,
        seed: Int = 42,
        includeSystemPrompt: Bool = true,
        granularity: String = "thread"
    ) {
        self.threadIds = threadIds
        self.name = name
        self.valRatio = valRatio
        self.seed = seed
        self.includeSystemPrompt = includeSystemPrompt
        self.granularity = granularity
    }
}

public struct LabImportDatasetRequest: Codable, Equatable, Sendable {
    public let path: String
    public let validPath: String?
    public let name: String?
    public let valRatio: Double
    public let seed: Int
    public let scrubSecrets: Bool
    public let rejectSecrets: Bool

    public init(
        path: String,
        validPath: String? = nil,
        name: String? = nil,
        valRatio: Double = 0.2,
        seed: Int = 42,
        scrubSecrets: Bool = true,
        rejectSecrets: Bool = false
    ) {
        self.path = path
        self.validPath = validPath
        self.name = name
        self.valRatio = valRatio
        self.seed = seed
        self.scrubSecrets = scrubSecrets
        self.rejectSecrets = rejectSecrets
    }
}

public struct LabLoraTrainingRequest: Codable, Equatable, Sendable {
    public let baseModel: String
    public let datasetId: String
    public let adapterName: String?
    public let title: String?
    public let loraRank: Int
    public let loraAlpha: Double
    public let loraDropout: Double
    public let numLayers: Int
    public let targetModules: [String]
    public let learningRate: Double
    public let lrSchedule: String
    public let warmupSteps: Int
    public let batchSize: Int
    public let gradAccumulationSteps: Int
    public let maxSeqLength: Int
    public let iters: Int
    public let gradCheckpoint: Bool
    public let valEvery: Int
    public let checkpointEvery: Int
    public let maxGradNorm: Double?
    public let weightDecay: Double

    public init(
        baseModel: String,
        datasetId: String,
        adapterName: String? = nil,
        title: String? = nil,
        loraRank: Int = 8,
        loraAlpha: Double = 16.0,
        loraDropout: Double = 0.0,
        numLayers: Int = 8,
        targetModules: [String] = ["q_proj", "k_proj", "v_proj", "o_proj"],
        learningRate: Double = 1e-4,
        lrSchedule: String = "cosine",
        warmupSteps: Int = 0,
        batchSize: Int = 1,
        gradAccumulationSteps: Int = 1,
        maxSeqLength: Int = 512,
        iters: Int = 20,
        gradCheckpoint: Bool = true,
        valEvery: Int = 5,
        checkpointEvery: Int = 10,
        maxGradNorm: Double? = 1.0,
        weightDecay: Double = 0.01
    ) {
        self.baseModel = baseModel
        self.datasetId = datasetId
        self.adapterName = adapterName
        self.title = title
        self.loraRank = loraRank
        self.loraAlpha = loraAlpha
        self.loraDropout = loraDropout
        self.numLayers = numLayers
        self.targetModules = targetModules
        self.learningRate = learningRate
        self.lrSchedule = lrSchedule
        self.warmupSteps = warmupSteps
        self.batchSize = batchSize
        self.gradAccumulationSteps = gradAccumulationSteps
        self.maxSeqLength = maxSeqLength
        self.iters = iters
        self.gradCheckpoint = gradCheckpoint
        self.valEvery = valEvery
        self.checkpointEvery = checkpointEvery
        self.maxGradNorm = maxGradNorm
        self.weightDecay = weightDecay
    }
}

public struct LabLoraTrainingStartResponse: Codable, Equatable, Sendable {
    public let job: LabJobRecord
    public let jobId: String
    public let adapterId: String
    public let lease: LabMemoryLeaseRecord?

    public init(
        job: LabJobRecord,
        jobId: String,
        adapterId: String,
        lease: LabMemoryLeaseRecord? = nil
    ) {
        self.job = job
        self.jobId = jobId
        self.adapterId = adapterId
        self.lease = lease
    }
}

public struct LabLoraAdapter: Codable, Equatable, Identifiable, Sendable {
    public let adapterId: String
    public let name: String
    public let baseModel: String
    public let baseModelPath: String?
    public let datasetId: String?
    public let datasetSha256: String?
    public let createdAtMs: Int
    public let updatedAtMs: Int
    public let provenance: String
    public let status: String
    public let hyperparameters: [String: JSONValue]
    public let stepsCompleted: Int
    public let totalSteps: Int
    public let initialTrainLoss: Double?
    public let finalTrainLoss: Double?
    public let initialValLoss: Double?
    public let finalValLoss: Double?
    public let trainedTokens: Int
    public let peakMemoryGb: Double
    public let adapterPath: String
    public let weightsSha256: String?
    public let baseWeightsVerifiedUntouched: Bool
    public let isActive: Bool
    public let activeScale: Double?

    public var id: String { adapterId }

    public init(
        adapterId: String,
        name: String,
        baseModel: String,
        baseModelPath: String? = nil,
        datasetId: String? = nil,
        datasetSha256: String? = nil,
        createdAtMs: Int = 0,
        updatedAtMs: Int = 0,
        provenance: String = LabProvenanceKind.liveMLX.rawValue,
        status: String = "completed",
        hyperparameters: [String: JSONValue] = [:],
        stepsCompleted: Int = 0,
        totalSteps: Int = 0,
        initialTrainLoss: Double? = nil,
        finalTrainLoss: Double? = nil,
        initialValLoss: Double? = nil,
        finalValLoss: Double? = nil,
        trainedTokens: Int = 0,
        peakMemoryGb: Double = 0.0,
        adapterPath: String = "",
        weightsSha256: String? = nil,
        baseWeightsVerifiedUntouched: Bool = true,
        isActive: Bool = false,
        activeScale: Double? = nil
    ) {
        self.adapterId = adapterId
        self.name = name
        self.baseModel = baseModel
        self.baseModelPath = baseModelPath
        self.datasetId = datasetId
        self.datasetSha256 = datasetSha256
        self.createdAtMs = createdAtMs
        self.updatedAtMs = updatedAtMs
        self.provenance = provenance
        self.status = status
        self.hyperparameters = hyperparameters
        self.stepsCompleted = stepsCompleted
        self.totalSteps = totalSteps
        self.initialTrainLoss = initialTrainLoss
        self.finalTrainLoss = finalTrainLoss
        self.initialValLoss = initialValLoss
        self.finalValLoss = finalValLoss
        self.trainedTokens = trainedTokens
        self.peakMemoryGb = peakMemoryGb
        self.adapterPath = adapterPath
        self.weightsSha256 = weightsSha256
        self.baseWeightsVerifiedUntouched = baseWeightsVerifiedUntouched
        self.isActive = isActive
        self.activeScale = activeScale
    }

    private enum CodingKeys: String, CodingKey {
        case adapterId, name, baseModel, baseModelPath, datasetId, datasetSha256
        case createdAtMs, updatedAtMs, provenance, status, hyperparameters
        case stepsCompleted, totalSteps, initialTrainLoss, finalTrainLoss
        case initialValLoss, finalValLoss, trainedTokens, peakMemoryGb
        case adapterPath, weightsSha256, baseWeightsVerifiedUntouched
        case isActive, activeScale
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.adapterId = try c.decode(String.self, forKey: .adapterId)
        self.name = try c.decodeIfPresent(String.self, forKey: .name) ?? self.adapterId
        self.baseModel = try c.decodeIfPresent(String.self, forKey: .baseModel) ?? ""
        self.baseModelPath = try c.decodeIfPresent(String.self, forKey: .baseModelPath)
        self.datasetId = try c.decodeIfPresent(String.self, forKey: .datasetId)
        self.datasetSha256 = try c.decodeIfPresent(String.self, forKey: .datasetSha256)
        self.createdAtMs = try c.decodeIfPresent(Int.self, forKey: .createdAtMs) ?? 0
        self.updatedAtMs = try c.decodeIfPresent(Int.self, forKey: .updatedAtMs) ?? 0
        self.provenance = try c.decodeIfPresent(String.self, forKey: .provenance) ?? LabProvenanceKind.liveMLX.rawValue
        self.status = try c.decodeIfPresent(String.self, forKey: .status) ?? "completed"
        self.hyperparameters = try c.decodeIfPresent([String: JSONValue].self, forKey: .hyperparameters) ?? [:]
        self.stepsCompleted = try c.decodeIfPresent(Int.self, forKey: .stepsCompleted) ?? 0
        self.totalSteps = try c.decodeIfPresent(Int.self, forKey: .totalSteps) ?? 0
        self.initialTrainLoss = try c.decodeIfPresent(Double.self, forKey: .initialTrainLoss)
        self.finalTrainLoss = try c.decodeIfPresent(Double.self, forKey: .finalTrainLoss)
        self.initialValLoss = try c.decodeIfPresent(Double.self, forKey: .initialValLoss)
        self.finalValLoss = try c.decodeIfPresent(Double.self, forKey: .finalValLoss)
        self.trainedTokens = try c.decodeIfPresent(Int.self, forKey: .trainedTokens) ?? 0
        self.peakMemoryGb = try c.decodeIfPresent(Double.self, forKey: .peakMemoryGb) ?? 0.0
        self.adapterPath = try c.decodeIfPresent(String.self, forKey: .adapterPath) ?? ""
        self.weightsSha256 = try c.decodeIfPresent(String.self, forKey: .weightsSha256)
        self.baseWeightsVerifiedUntouched = try c.decodeIfPresent(Bool.self, forKey: .baseWeightsVerifiedUntouched) ?? true
        self.isActive = try c.decodeIfPresent(Bool.self, forKey: .isActive) ?? false
        self.activeScale = try c.decodeIfPresent(Double.self, forKey: .activeScale)
    }

    public var provenanceLabel: String {
        (LabProvenanceKind(rawValue: provenance) ?? .liveMLX).label
    }

    public var shortDatasetHash: String {
        guard let hash = datasetSha256, !hash.isEmpty else { return "—" }
        return String(hash.prefix(12))
    }

    public var rankValue: Int? {
        switch hyperparameters["lora_rank"] {
        case .int(let value)?: return value
        case .double(let value)?: return Int(value)
        default: return nil
        }
    }

    public var alphaValue: Double? {
        switch hyperparameters["lora_alpha"] {
        case .int(let value)?: return Double(value)
        case .double(let value)?: return value
        default: return nil
        }
    }

    public var valLossLabel: String {
        guard let v = finalValLoss else { return "—" }
        return String(format: "%.3f", v)
    }

    public var trainLossLabel: String {
        guard let t = finalTrainLoss else { return "—" }
        return String(format: "%.3f", t)
    }
}

public struct LabAdapterListResponse: Codable, Equatable, Sendable {
    public let adapters: [LabLoraAdapter]
    public let activeAdapterId: String?
    public let activeAdapterName: String?
    public let activeAdapterPath: String?
    public let adapterScale: Double

    public init(
        adapters: [LabLoraAdapter] = [],
        activeAdapterId: String? = nil,
        activeAdapterName: String? = nil,
        activeAdapterPath: String? = nil,
        adapterScale: Double = 1.0
    ) {
        self.adapters = adapters
        self.activeAdapterId = activeAdapterId
        self.activeAdapterName = activeAdapterName
        self.activeAdapterPath = activeAdapterPath
        self.adapterScale = adapterScale
    }

    private enum CodingKeys: String, CodingKey {
        case adapters, activeAdapterId, activeAdapterName, activeAdapterPath, adapterScale
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.adapters = try c.decodeIfPresent([LabLoraAdapter].self, forKey: .adapters) ?? []
        self.activeAdapterId = try c.decodeIfPresent(String.self, forKey: .activeAdapterId)
        self.activeAdapterName = try c.decodeIfPresent(String.self, forKey: .activeAdapterName)
        self.activeAdapterPath = try c.decodeIfPresent(String.self, forKey: .activeAdapterPath)
        self.adapterScale = try c.decodeIfPresent(Double.self, forKey: .adapterScale) ?? 1.0
    }
}

public struct LabAdapterActivateResponse: Codable, Equatable, Sendable {
    public let adapter: LabLoraAdapter?
    public let activeAdapterId: String
    public let activeAdapterName: String?
    public let activeAdapterPath: String
    public let adapterScale: Double
    public let hotSwapped: Bool
    public let baseReloaded: Bool

    public init(
        adapter: LabLoraAdapter? = nil,
        activeAdapterId: String,
        activeAdapterName: String? = nil,
        activeAdapterPath: String,
        adapterScale: Double,
        hotSwapped: Bool = false,
        baseReloaded: Bool = false
    ) {
        self.adapter = adapter
        self.activeAdapterId = activeAdapterId
        self.activeAdapterName = activeAdapterName
        self.activeAdapterPath = activeAdapterPath
        self.adapterScale = adapterScale
        self.hotSwapped = hotSwapped
        self.baseReloaded = baseReloaded
    }

    private enum CodingKeys: String, CodingKey {
        case adapter, activeAdapterId, activeAdapterName, activeAdapterPath, adapterScale
        case hotSwapped, baseReloaded
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.adapter = try c.decodeIfPresent(LabLoraAdapter.self, forKey: .adapter)
        self.activeAdapterId = try c.decode(String.self, forKey: .activeAdapterId)
        self.activeAdapterName = try c.decodeIfPresent(String.self, forKey: .activeAdapterName)
        self.activeAdapterPath = try c.decodeIfPresent(String.self, forKey: .activeAdapterPath) ?? ""
        self.adapterScale = try c.decodeIfPresent(Double.self, forKey: .adapterScale) ?? 1.0
        self.hotSwapped = try c.decodeIfPresent(Bool.self, forKey: .hotSwapped) ?? false
        self.baseReloaded = try c.decodeIfPresent(Bool.self, forKey: .baseReloaded) ?? false
    }
}

public struct LabAdapterDetachResponse: Codable, Equatable, Sendable {
    public let detached: Bool
    public let previousAdapterPath: String?
    public let activeAdapterId: String?
    public let adapterScale: Double

    public init(
        detached: Bool = true,
        previousAdapterPath: String? = nil,
        activeAdapterId: String? = nil,
        adapterScale: Double = 1.0
    ) {
        self.detached = detached
        self.previousAdapterPath = previousAdapterPath
        self.activeAdapterId = activeAdapterId
        self.adapterScale = adapterScale
    }

    private enum CodingKeys: String, CodingKey {
        case detached, previousAdapterPath, activeAdapterId, adapterScale
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.detached = try c.decodeIfPresent(Bool.self, forKey: .detached) ?? true
        self.previousAdapterPath = try c.decodeIfPresent(String.self, forKey: .previousAdapterPath)
        self.activeAdapterId = try c.decodeIfPresent(String.self, forKey: .activeAdapterId)
        self.adapterScale = try c.decodeIfPresent(Double.self, forKey: .adapterScale) ?? 1.0
    }
}

public struct LabAdapterFuseResponse: Codable, Equatable, Sendable {
    public let status: String
    public let fusedModelId: String
    public let fusedModelPath: String
    public let baseModel: String
    public let adapterId: String
    public let scale: Double
    public let dequantize: Bool
    public let fusedLayers: Int
    public let sizeBytes: Int
    public let baseWeightsVerifiedUntouched: Bool
    public let models: [String]

    public init(
        status: String = "fused",
        fusedModelId: String,
        fusedModelPath: String,
        baseModel: String,
        adapterId: String,
        scale: Double = 1.0,
        dequantize: Bool = false,
        fusedLayers: Int = 0,
        sizeBytes: Int = 0,
        baseWeightsVerifiedUntouched: Bool = true,
        models: [String] = []
    ) {
        self.status = status
        self.fusedModelId = fusedModelId
        self.fusedModelPath = fusedModelPath
        self.baseModel = baseModel
        self.adapterId = adapterId
        self.scale = scale
        self.dequantize = dequantize
        self.fusedLayers = fusedLayers
        self.sizeBytes = sizeBytes
        self.baseWeightsVerifiedUntouched = baseWeightsVerifiedUntouched
        self.models = models
    }

    private enum CodingKeys: String, CodingKey {
        case status, fusedModelId, fusedModelPath, baseModel, adapterId
        case scale, dequantize, fusedLayers, sizeBytes
        case baseWeightsVerifiedUntouched, models
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.status = try c.decodeIfPresent(String.self, forKey: .status) ?? "fused"
        self.fusedModelId = try c.decode(String.self, forKey: .fusedModelId)
        self.fusedModelPath = try c.decodeIfPresent(String.self, forKey: .fusedModelPath) ?? ""
        self.baseModel = try c.decodeIfPresent(String.self, forKey: .baseModel) ?? ""
        self.adapterId = try c.decodeIfPresent(String.self, forKey: .adapterId) ?? ""
        self.scale = try c.decodeIfPresent(Double.self, forKey: .scale) ?? 1.0
        self.dequantize = try c.decodeIfPresent(Bool.self, forKey: .dequantize) ?? false
        self.fusedLayers = try c.decodeIfPresent(Int.self, forKey: .fusedLayers) ?? 0
        self.sizeBytes = try c.decodeIfPresent(Int.self, forKey: .sizeBytes) ?? 0
        self.baseWeightsVerifiedUntouched = try c.decodeIfPresent(Bool.self, forKey: .baseWeightsVerifiedUntouched) ?? true
        self.models = try c.decodeIfPresent([String].self, forKey: .models) ?? []
    }
}

public struct LabAdapterDeleteResponse: Codable, Equatable, Sendable {
    public let deleted: String
    public let adapterId: String

    public init(deleted: String, adapterId: String? = nil) {
        self.deleted = deleted
        self.adapterId = adapterId ?? deleted
    }

    private enum CodingKeys: String, CodingKey {
        case deleted, adapterId
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.deleted = try c.decode(String.self, forKey: .deleted)
        self.adapterId = try c.decodeIfPresent(String.self, forKey: .adapterId) ?? self.deleted
    }
}

// MARK: - P4·1 preference pairs & MLX DPO wire models (`/v1/labs/preferences`, `/v1/labs/training/dpo`)

/// One stored `(prompt, chosen, rejected)` preference pair with its exact
/// prompt-masked / response-supervised token counts and firewall status.
public struct LabPreferencePair: Codable, Equatable, Identifiable, Sendable {
    public let pairId: String
    public let prompt: String
    public let chosen: String
    public let rejected: String
    public let contentSha256: String
    public let createdAtMs: Int
    public let heldOut: Bool
    public let maskTokenizer: String
    public let promptTokens: Int
    public let chosenTokens: Int
    public let rejectedTokens: Int
    public let chosenSupervisedTokens: Int
    public let rejectedSupervisedTokens: Int
    public let promptMasked: Bool
    public let templateFamily: String
    public let taskId: String
    public let lineageSha256: String
    public let sourceKind: String

    public var id: String { pairId }

    public init(
        pairId: String,
        prompt: String = "",
        chosen: String = "",
        rejected: String = "",
        contentSha256: String = "",
        createdAtMs: Int = 0,
        heldOut: Bool = false,
        maskTokenizer: String = "byte_tokenizer_v1",
        promptTokens: Int = 0,
        chosenTokens: Int = 0,
        rejectedTokens: Int = 0,
        chosenSupervisedTokens: Int = 0,
        rejectedSupervisedTokens: Int = 0,
        promptMasked: Bool = true,
        templateFamily: String = "",
        taskId: String = "",
        lineageSha256: String = "",
        sourceKind: String = "manual"
    ) {
        self.pairId = pairId
        self.prompt = prompt
        self.chosen = chosen
        self.rejected = rejected
        self.contentSha256 = contentSha256
        self.createdAtMs = createdAtMs
        self.heldOut = heldOut
        self.maskTokenizer = maskTokenizer
        self.promptTokens = promptTokens
        self.chosenTokens = chosenTokens
        self.rejectedTokens = rejectedTokens
        self.chosenSupervisedTokens = chosenSupervisedTokens
        self.rejectedSupervisedTokens = rejectedSupervisedTokens
        self.promptMasked = promptMasked
        self.templateFamily = templateFamily
        self.taskId = taskId
        self.lineageSha256 = lineageSha256
        self.sourceKind = sourceKind
    }

    private enum CodingKeys: String, CodingKey {
        case pairId, prompt, chosen, rejected, contentSha256, createdAtMs, heldOut
        case maskTokenizer, promptTokens, chosenTokens, rejectedTokens
        case chosenSupervisedTokens, rejectedSupervisedTokens, promptMasked
        case provenance
        case templateFamily, taskId, lineageSha256, sourceKind
    }

    private enum ProvenanceKeys: String, CodingKey {
        case templateFamily, taskId, provenanceLineage, captureSourceKind
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.pairId = try c.decode(String.self, forKey: .pairId)
        self.prompt = try c.decodeIfPresent(String.self, forKey: .prompt) ?? ""
        self.chosen = try c.decodeIfPresent(String.self, forKey: .chosen) ?? ""
        self.rejected = try c.decodeIfPresent(String.self, forKey: .rejected) ?? ""
        self.contentSha256 = try c.decodeIfPresent(String.self, forKey: .contentSha256) ?? ""
        self.createdAtMs = try c.decodeIfPresent(Int.self, forKey: .createdAtMs) ?? 0
        self.heldOut = try c.decodeIfPresent(Bool.self, forKey: .heldOut) ?? false
        self.maskTokenizer = try c.decodeIfPresent(String.self, forKey: .maskTokenizer)
            ?? "byte_tokenizer_v1"
        self.promptTokens = try c.decodeIfPresent(Int.self, forKey: .promptTokens) ?? 0
        self.chosenTokens = try c.decodeIfPresent(Int.self, forKey: .chosenTokens) ?? 0
        self.rejectedTokens = try c.decodeIfPresent(Int.self, forKey: .rejectedTokens) ?? 0
        self.chosenSupervisedTokens = try c.decodeIfPresent(
            Int.self, forKey: .chosenSupervisedTokens
        ) ?? 0
        self.rejectedSupervisedTokens = try c.decodeIfPresent(
            Int.self, forKey: .rejectedSupervisedTokens
        ) ?? 0
        self.promptMasked = try c.decodeIfPresent(Bool.self, forKey: .promptMasked) ?? true
        // The engine nests split keys under `provenance`; the preview rows in a
        // dataset manifest flatten them. Accept both shapes.
        if let nested = try? c.nestedContainer(keyedBy: ProvenanceKeys.self, forKey: .provenance) {
            self.templateFamily = try nested.decodeIfPresent(
                String.self, forKey: .templateFamily
            ) ?? ""
            self.taskId = try nested.decodeIfPresent(String.self, forKey: .taskId) ?? ""
            self.lineageSha256 = try nested.decodeIfPresent(
                String.self, forKey: .provenanceLineage
            ) ?? ""
            self.sourceKind = try nested.decodeIfPresent(
                String.self, forKey: .captureSourceKind
            ) ?? "manual"
        } else {
            self.templateFamily = try c.decodeIfPresent(String.self, forKey: .templateFamily) ?? ""
            self.taskId = try c.decodeIfPresent(String.self, forKey: .taskId) ?? ""
            self.lineageSha256 = try c.decodeIfPresent(String.self, forKey: .lineageSha256) ?? ""
            self.sourceKind = try c.decodeIfPresent(String.self, forKey: .sourceKind) ?? "manual"
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(pairId, forKey: .pairId)
        try c.encode(prompt, forKey: .prompt)
        try c.encode(chosen, forKey: .chosen)
        try c.encode(rejected, forKey: .rejected)
        try c.encode(contentSha256, forKey: .contentSha256)
        try c.encode(createdAtMs, forKey: .createdAtMs)
        try c.encode(heldOut, forKey: .heldOut)
        try c.encode(maskTokenizer, forKey: .maskTokenizer)
        try c.encode(promptTokens, forKey: .promptTokens)
        try c.encode(chosenTokens, forKey: .chosenTokens)
        try c.encode(rejectedTokens, forKey: .rejectedTokens)
        try c.encode(chosenSupervisedTokens, forKey: .chosenSupervisedTokens)
        try c.encode(rejectedSupervisedTokens, forKey: .rejectedSupervisedTokens)
        try c.encode(promptMasked, forKey: .promptMasked)
        try c.encode(templateFamily, forKey: .templateFamily)
        try c.encode(taskId, forKey: .taskId)
        try c.encode(lineageSha256, forKey: .lineageSha256)
        try c.encode(sourceKind, forKey: .sourceKind)
    }

    public var shortLineage: String {
        String(lineageSha256.prefix(12))
    }
}

/// A captured preference dataset manifest (`pip.preference_dataset.v1`).
public struct LabPreferenceDataset: Codable, Equatable, Identifiable, Sendable {
    public let datasetId: String
    public let name: String
    public let kind: String
    public let format: String
    public let createdAtMs: Int
    public let updatedAtMs: Int
    public let datasetSha256: String
    public let pairCount: Int
    public let heldOutCount: Int
    public let totalCount: Int
    public let supervisedTokenCount: Int
    public let maskTokenizer: String
    public let promptTokensMasked: Bool
    public let redactionCount: Int
    public let redactionByKind: [String: Int]
    public let firewallPassed: Bool
    public let firewallManifestId: String
    public let checkedEvalSuites: [String]
    public let heldOutExcludedFromTraining: Bool
    public let sourceKinds: [String]
    public let pairsPath: String
    public let heldOutPath: String
    public let datasetDir: String
    public let samplePreview: [LabPreferencePair]
    public let pairs: [LabPreferencePair]
    public let heldOutPairs: [LabPreferencePair]

    public var id: String { datasetId }

    public init(
        datasetId: String,
        name: String = "",
        kind: String = "preference_dpo",
        format: String = "preference_jsonl",
        createdAtMs: Int = 0,
        updatedAtMs: Int = 0,
        datasetSha256: String = "",
        pairCount: Int = 0,
        heldOutCount: Int = 0,
        totalCount: Int = 0,
        supervisedTokenCount: Int = 0,
        maskTokenizer: String = "byte_tokenizer_v1",
        promptTokensMasked: Bool = true,
        redactionCount: Int = 0,
        redactionByKind: [String: Int] = [:],
        firewallPassed: Bool = true,
        firewallManifestId: String = "",
        checkedEvalSuites: [String] = [],
        heldOutExcludedFromTraining: Bool = true,
        sourceKinds: [String] = [],
        pairsPath: String = "",
        heldOutPath: String = "",
        datasetDir: String = "",
        samplePreview: [LabPreferencePair] = [],
        pairs: [LabPreferencePair] = [],
        heldOutPairs: [LabPreferencePair] = []
    ) {
        self.datasetId = datasetId
        self.name = name.isEmpty ? datasetId : name
        self.kind = kind
        self.format = format
        self.createdAtMs = createdAtMs
        self.updatedAtMs = updatedAtMs
        self.datasetSha256 = datasetSha256
        self.pairCount = pairCount
        self.heldOutCount = heldOutCount
        self.totalCount = totalCount
        self.supervisedTokenCount = supervisedTokenCount
        self.maskTokenizer = maskTokenizer
        self.promptTokensMasked = promptTokensMasked
        self.redactionCount = redactionCount
        self.redactionByKind = redactionByKind
        self.firewallPassed = firewallPassed
        self.firewallManifestId = firewallManifestId
        self.checkedEvalSuites = checkedEvalSuites
        self.heldOutExcludedFromTraining = heldOutExcludedFromTraining
        self.sourceKinds = sourceKinds
        self.pairsPath = pairsPath
        self.heldOutPath = heldOutPath
        self.datasetDir = datasetDir
        self.samplePreview = samplePreview
        self.pairs = pairs
        self.heldOutPairs = heldOutPairs
    }

    private enum CodingKeys: String, CodingKey {
        case datasetId, name, kind, format, createdAtMs, updatedAtMs, datasetSha256
        case pairCount, heldOutCount, totalCount, supervisedTokenCount
        case maskTokenizer, promptTokensMasked, redactionCount, redactionByKind
        case firewallPassed, firewallManifestId, checkedEvalSuites
        case heldOutExcludedFromTraining, sourceKinds
        case pairsPath, heldOutPath, datasetDir, samplePreview, pairs, heldOutPairs
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.datasetId = try c.decode(String.self, forKey: .datasetId)
        self.name = try c.decodeIfPresent(String.self, forKey: .name) ?? self.datasetId
        self.kind = try c.decodeIfPresent(String.self, forKey: .kind) ?? "preference_dpo"
        self.format = try c.decodeIfPresent(String.self, forKey: .format) ?? "preference_jsonl"
        self.createdAtMs = try c.decodeIfPresent(Int.self, forKey: .createdAtMs) ?? 0
        self.updatedAtMs = try c.decodeIfPresent(Int.self, forKey: .updatedAtMs)
            ?? self.createdAtMs
        self.datasetSha256 = try c.decodeIfPresent(String.self, forKey: .datasetSha256) ?? ""
        self.pairCount = try c.decodeIfPresent(Int.self, forKey: .pairCount) ?? 0
        self.heldOutCount = try c.decodeIfPresent(Int.self, forKey: .heldOutCount) ?? 0
        self.totalCount = try c.decodeIfPresent(Int.self, forKey: .totalCount)
            ?? (self.pairCount + self.heldOutCount)
        self.supervisedTokenCount = try c.decodeIfPresent(
            Int.self, forKey: .supervisedTokenCount
        ) ?? 0
        self.maskTokenizer = try c.decodeIfPresent(String.self, forKey: .maskTokenizer)
            ?? "byte_tokenizer_v1"
        self.promptTokensMasked = try c.decodeIfPresent(
            Bool.self, forKey: .promptTokensMasked
        ) ?? true
        self.redactionCount = try c.decodeIfPresent(Int.self, forKey: .redactionCount) ?? 0
        self.redactionByKind = try c.decodeIfPresent(
            [String: Int].self, forKey: .redactionByKind
        ) ?? [:]
        self.firewallPassed = try c.decodeIfPresent(Bool.self, forKey: .firewallPassed) ?? true
        self.firewallManifestId = try c.decodeIfPresent(
            String.self, forKey: .firewallManifestId
        ) ?? ""
        self.checkedEvalSuites = try c.decodeIfPresent(
            [String].self, forKey: .checkedEvalSuites
        ) ?? []
        self.heldOutExcludedFromTraining = try c.decodeIfPresent(
            Bool.self, forKey: .heldOutExcludedFromTraining
        ) ?? true
        self.sourceKinds = try c.decodeIfPresent([String].self, forKey: .sourceKinds) ?? []
        self.pairsPath = try c.decodeIfPresent(String.self, forKey: .pairsPath) ?? ""
        self.heldOutPath = try c.decodeIfPresent(String.self, forKey: .heldOutPath) ?? ""
        self.datasetDir = try c.decodeIfPresent(String.self, forKey: .datasetDir) ?? ""
        self.samplePreview = try c.decodeIfPresent(
            [LabPreferencePair].self, forKey: .samplePreview
        ) ?? []
        self.pairs = try c.decodeIfPresent([LabPreferencePair].self, forKey: .pairs) ?? []
        self.heldOutPairs = try c.decodeIfPresent(
            [LabPreferencePair].self, forKey: .heldOutPairs
        ) ?? []
    }

    /// Full pair rows when a detail fetch loaded them, else the manifest preview.
    public var displayPairs: [LabPreferencePair] {
        pairs.isEmpty ? samplePreview : pairs
    }

    public var shortHash: String {
        String(datasetSha256.prefix(12))
    }

    public var splitSummaryLabel: String {
        "\(pairCount) train / \(heldOutCount) held-out (\(totalCount) total)"
    }
}

public struct LabPreferenceDatasetListResponse: Codable, Equatable, Sendable {
    public let preferenceDatasets: [LabPreferenceDataset]

    public init(preferenceDatasets: [LabPreferenceDataset] = []) {
        self.preferenceDatasets = preferenceDatasets
    }
}

/// One `(chosen_turn_id, rejected_turn_id)` capture from a forked Pip thread.
public struct LabPreferenceTurnCapture: Codable, Equatable, Sendable {
    public let chosenTurnId: String
    public let rejectedTurnId: String
    public let promptTurnId: String?
    public let prompt: String?
    public let sourceKind: String
    public let sourceId: String?
    public let templateFamily: String?
    public let heldOut: Bool

    public init(
        chosenTurnId: String,
        rejectedTurnId: String,
        promptTurnId: String? = nil,
        prompt: String? = nil,
        sourceKind: String = "forked_thread",
        sourceId: String? = nil,
        templateFamily: String? = nil,
        heldOut: Bool = false
    ) {
        self.chosenTurnId = chosenTurnId
        self.rejectedTurnId = rejectedTurnId
        self.promptTurnId = promptTurnId
        self.prompt = prompt
        self.sourceKind = sourceKind
        self.sourceId = sourceId
        self.templateFamily = templateFamily
        self.heldOut = heldOut
    }
}

/// One explicit `(prompt, chosen, rejected)` pair, e.g. from a Compare run.
public struct LabPreferencePairInput: Codable, Equatable, Sendable {
    public let prompt: String
    public let chosen: String
    public let rejected: String
    public let sourceKind: String
    public let sourceId: String?
    public let templateFamily: String?
    public let heldOut: Bool

    public init(
        prompt: String,
        chosen: String,
        rejected: String,
        sourceKind: String = "compare_run",
        sourceId: String? = nil,
        templateFamily: String? = nil,
        heldOut: Bool = false
    ) {
        self.prompt = prompt
        self.chosen = chosen
        self.rejected = rejected
        self.sourceKind = sourceKind
        self.sourceId = sourceId
        self.templateFamily = templateFamily
        self.heldOut = heldOut
    }
}

public struct LabPreferenceCaptureRequest: Codable, Equatable, Sendable {
    public let datasetId: String?
    public let name: String?
    public let captures: [LabPreferenceTurnCapture]?
    public let pairs: [LabPreferencePairInput]?
    public let importPath: String?
    public let importHeldOut: Bool?

    public init(
        datasetId: String? = nil,
        name: String? = nil,
        captures: [LabPreferenceTurnCapture]? = nil,
        pairs: [LabPreferencePairInput]? = nil,
        importPath: String? = nil,
        importHeldOut: Bool? = nil
    ) {
        self.datasetId = datasetId
        self.name = name
        self.captures = captures
        self.pairs = pairs
        self.importPath = importPath
        self.importHeldOut = importHeldOut
    }
}

public struct LabPreferenceDeleteResponse: Codable, Equatable, Sendable {
    public let deleted: String
    public let datasetId: String

    public init(deleted: String, datasetId: String? = nil) {
        self.deleted = deleted
        self.datasetId = datasetId ?? deleted
    }

    private enum CodingKeys: String, CodingKey {
        case deleted, datasetId
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.deleted = try c.decode(String.self, forKey: .deleted)
        self.datasetId = try c.decodeIfPresent(String.self, forKey: .datasetId) ?? self.deleted
    }
}

public struct LabVerifierDescriptor: Codable, Equatable, Sendable {
    public let id: String
    public let available: Bool
    public let reason: String?
    public let dialect: String?
    public let limits: String?
}

public struct LabVerifierListResponse: Codable, Equatable, Sendable {
    public let verifiers: [LabVerifierDescriptor]
    public let grpoTrainingAvailable: Bool
}

public struct LabGrpoTrainingRequest: Codable, Equatable, Sendable {
    public let baseModel: String
    public let taskFile: String
    public let verifier: String
    public let groupSize: Int
    public let beta: Double
    public let temperature: Double
    public let maxNewTokens: Int
    public let iters: Int
    public let maxRolloutTokens: Int
}

public struct LabGrpoTrainingStartResponse: Codable, Equatable, Sendable {
    public let job: LabJobRecord
    public let jobId: String
    public let adapterId: String
    public let datasetId: String
    public let estimatedMemoryBytes: Int
}

public struct LabDpoTrainingRequest: Codable, Equatable, Sendable {
    public let baseModel: String
    public let datasetId: String
    public let adapterName: String?
    public let title: String?
    public let beta: Double
    public let labelSmoothing: Double
    public let sftWeight: Double
    public let referenceMode: String
    public let klEstimator: String
    public let verifyReference: Bool
    public let maxPromptLength: Int
    public let loraRank: Int
    public let loraAlpha: Double
    public let loraDropout: Double
    public let numLayers: Int
    public let targetModules: [String]
    public let learningRate: Double
    public let lrSchedule: String
    public let warmupSteps: Int
    public let batchSize: Int
    public let gradAccumulationSteps: Int
    public let maxSeqLength: Int
    public let iters: Int
    public let gradCheckpoint: Bool
    public let checkpointEvery: Int
    public let maxGradNorm: Double?
    public let weightDecay: Double

    public init(
        baseModel: String,
        datasetId: String,
        adapterName: String? = nil,
        title: String? = nil,
        beta: Double = 0.1,
        labelSmoothing: Double = 0.0,
        sftWeight: Double = 0.0,
        referenceMode: String = "adapter_off",
        klEstimator: String = "schulman_k3_nats",
        verifyReference: Bool = false,
        maxPromptLength: Int = 512,
        loraRank: Int = 8,
        loraAlpha: Double = 16.0,
        loraDropout: Double = 0.0,
        numLayers: Int = 8,
        targetModules: [String] = ["q_proj", "k_proj", "v_proj", "o_proj"],
        learningRate: Double = 1e-5,
        lrSchedule: String = "cosine",
        warmupSteps: Int = 0,
        batchSize: Int = 1,
        gradAccumulationSteps: Int = 1,
        maxSeqLength: Int = 1024,
        iters: Int = 20,
        gradCheckpoint: Bool = true,
        checkpointEvery: Int = 10,
        maxGradNorm: Double? = 1.0,
        weightDecay: Double = 0.01
    ) {
        self.baseModel = baseModel
        self.datasetId = datasetId
        self.adapterName = adapterName
        self.title = title
        self.beta = beta
        self.labelSmoothing = labelSmoothing
        self.sftWeight = sftWeight
        self.referenceMode = referenceMode
        self.klEstimator = klEstimator
        self.verifyReference = verifyReference
        self.maxPromptLength = maxPromptLength
        self.loraRank = loraRank
        self.loraAlpha = loraAlpha
        self.loraDropout = loraDropout
        self.numLayers = numLayers
        self.targetModules = targetModules
        self.learningRate = learningRate
        self.lrSchedule = lrSchedule
        self.warmupSteps = warmupSteps
        self.batchSize = batchSize
        self.gradAccumulationSteps = gradAccumulationSteps
        self.maxSeqLength = maxSeqLength
        self.iters = iters
        self.gradCheckpoint = gradCheckpoint
        self.checkpointEvery = checkpointEvery
        self.maxGradNorm = maxGradNorm
        self.weightDecay = weightDecay
    }
}

public struct LabDpoTrainingStartResponse: Codable, Equatable, Sendable {
    public let job: LabJobRecord
    public let jobId: String
    public let adapterId: String
    public let datasetId: String
    public let pairCount: Int
    public let estimatedMemoryBytes: Int
    public let lease: LabMemoryLeaseRecord?

    public init(
        job: LabJobRecord,
        jobId: String,
        adapterId: String,
        datasetId: String = "",
        pairCount: Int = 0,
        estimatedMemoryBytes: Int = 0,
        lease: LabMemoryLeaseRecord? = nil
    ) {
        self.job = job
        self.jobId = jobId
        self.adapterId = adapterId
        self.datasetId = datasetId
        self.pairCount = pairCount
        self.estimatedMemoryBytes = estimatedMemoryBytes
        self.lease = lease
    }

    private enum CodingKeys: String, CodingKey {
        case job, jobId, adapterId, datasetId, pairCount, estimatedMemoryBytes, lease
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.job = try c.decode(LabJobRecord.self, forKey: .job)
        self.jobId = try c.decodeIfPresent(String.self, forKey: .jobId) ?? self.job.id
        self.adapterId = try c.decodeIfPresent(String.self, forKey: .adapterId) ?? ""
        self.datasetId = try c.decodeIfPresent(String.self, forKey: .datasetId) ?? ""
        self.pairCount = try c.decodeIfPresent(Int.self, forKey: .pairCount) ?? 0
        self.estimatedMemoryBytes = try c.decodeIfPresent(
            Int.self, forKey: .estimatedMemoryBytes
        ) ?? 0
        self.lease = try c.decodeIfPresent(LabMemoryLeaseRecord.self, forKey: .lease)
    }
}


// MARK: - Live Paired Compare, MLX Lessons & Profile Promotion (P4·3)

public struct LabCompareArmConfig: Codable, Equatable, Sendable {
    public var armId: String
    public var label: String
    public var kind: String
    public var modelId: String?
    public var adapterId: String?
    public var adapterPath: String?
    public var adapterScale: Double
    public var ragCollectionId: String?
    public var ragTopK: Int
    public var ragRrfAlpha: Double
    public var ragRrfK: Int
    public var ragAllowLexicalOnly: Bool
    public var decoderPreset: String?
    public var temperature: Double
    public var topP: Double
    public var maxTokens: Int
    public var systemPrompt: String?
    public var reasoningEffort: String

    public init(
        armId: String = "arm_a",
        label: String = "Base",
        kind: String = "base",
        modelId: String? = nil,
        adapterId: String? = nil,
        adapterPath: String? = nil,
        adapterScale: Double = 1.0,
        ragCollectionId: String? = nil,
        ragTopK: Int = 5,
        ragRrfAlpha: Double = 0.5,
        ragRrfK: Int = 60,
        ragAllowLexicalOnly: Bool = true,
        decoderPreset: String? = nil,
        temperature: Double = 0.0,
        topP: Double = 1.0,
        maxTokens: Int = 128,
        systemPrompt: String? = nil,
        reasoningEffort: String = "off"
    ) {
        self.armId = armId
        self.label = label
        self.kind = kind
        self.modelId = modelId
        self.adapterId = adapterId
        self.adapterPath = adapterPath
        self.adapterScale = adapterScale
        self.ragCollectionId = ragCollectionId
        self.ragTopK = ragTopK
        self.ragRrfAlpha = ragRrfAlpha
        self.ragRrfK = ragRrfK
        self.ragAllowLexicalOnly = ragAllowLexicalOnly
        self.decoderPreset = decoderPreset
        self.temperature = temperature
        self.topP = topP
        self.maxTokens = maxTokens
        self.systemPrompt = systemPrompt
        self.reasoningEffort = reasoningEffort
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.armId = try c.decodeIfPresent(String.self, forKey: .armId) ?? "arm_a"
        self.label = try c.decodeIfPresent(String.self, forKey: .label) ?? "Base"
        self.kind = try c.decodeIfPresent(String.self, forKey: .kind) ?? "base"
        self.modelId = try c.decodeIfPresent(String.self, forKey: .modelId)
        self.adapterId = try c.decodeIfPresent(String.self, forKey: .adapterId)
        self.adapterPath = try c.decodeIfPresent(String.self, forKey: .adapterPath)
        self.adapterScale = try c.decodeIfPresent(Double.self, forKey: .adapterScale) ?? 1.0
        self.ragCollectionId = try c.decodeIfPresent(String.self, forKey: .ragCollectionId)
        self.ragTopK = try c.decodeIfPresent(Int.self, forKey: .ragTopK) ?? 5
        self.ragRrfAlpha = try c.decodeIfPresent(Double.self, forKey: .ragRrfAlpha) ?? 0.5
        self.ragRrfK = try c.decodeIfPresent(Int.self, forKey: .ragRrfK) ?? 60
        self.ragAllowLexicalOnly = try c.decodeIfPresent(Bool.self, forKey: .ragAllowLexicalOnly) ?? true
        self.decoderPreset = try c.decodeIfPresent(String.self, forKey: .decoderPreset)
        self.temperature = try c.decodeIfPresent(Double.self, forKey: .temperature) ?? 0.0
        self.topP = try c.decodeIfPresent(Double.self, forKey: .topP) ?? 1.0
        self.maxTokens = try c.decodeIfPresent(Int.self, forKey: .maxTokens) ?? 128
        self.systemPrompt = try c.decodeIfPresent(String.self, forKey: .systemPrompt)
        self.reasoningEffort = try c.decodeIfPresent(String.self, forKey: .reasoningEffort) ?? "off"
    }
}

public struct LabCompareVerifierSpec: Codable, Equatable, Sendable {
    public var kind: String
    public var expected: String?
    public var pattern: String?
    public var jsonSchema: [String: JSONValue]?
    public var cases: [[String: JSONValue]]?
    public var caseSensitive: Bool

    public init(
        kind: String = "contains",
        expected: String? = nil,
        pattern: String? = nil,
        jsonSchema: [String: JSONValue]? = nil,
        cases: [[String: JSONValue]]? = nil,
        caseSensitive: Bool = false
    ) {
        self.kind = kind
        self.expected = expected
        self.pattern = pattern
        self.jsonSchema = jsonSchema
        self.cases = cases
        self.caseSensitive = caseSensitive
    }
}

public struct LabComparePromptItem: Codable, Equatable, Identifiable, Sendable {
    public var itemId: String
    public var prompt: String
    public var systemPrompt: String?
    public var verifier: LabCompareVerifierSpec
    public var referenceAnswer: String?
    public var tags: [String]
    public var seedOffset: Int

    public var id: String { itemId }

    public init(
        itemId: String,
        prompt: String,
        systemPrompt: String? = nil,
        verifier: LabCompareVerifierSpec = LabCompareVerifierSpec(),
        referenceAnswer: String? = nil,
        tags: [String] = [],
        seedOffset: Int = 0
    ) {
        self.itemId = itemId
        self.prompt = prompt
        self.systemPrompt = systemPrompt
        self.verifier = verifier
        self.referenceAnswer = referenceAnswer
        self.tags = tags
        self.seedOffset = seedOffset
    }
}

public struct LabCompareRunRequest: Codable, Equatable, Sendable {
    public var title: String
    public var modelId: String
    public var split: String
    public var provenanceMode: String
    public var seed: Int
    public var armA: LabCompareArmConfig
    public var armB: LabCompareArmConfig
    public var items: [LabComparePromptItem]
    public var datasetId: String?
    public var evalSuiteId: String?
    public var synchronous: Bool

    public init(
        title: String = "Paired Compare",
        modelId: String,
        split: String = "held_out",
        provenanceMode: String = "live_mlx",
        seed: Int = 42,
        armA: LabCompareArmConfig = LabCompareArmConfig(armId: "arm_a", label: "Base", kind: "base"),
        armB: LabCompareArmConfig = LabCompareArmConfig(armId: "arm_b", label: "Candidate", kind: "rag"),
        items: [LabComparePromptItem],
        datasetId: String? = nil,
        evalSuiteId: String? = nil,
        synchronous: Bool = false
    ) {
        self.title = title
        self.modelId = modelId
        self.split = split
        self.provenanceMode = provenanceMode
        self.seed = seed
        self.armA = armA
        self.armB = armB
        self.items = items
        self.datasetId = datasetId
        self.evalSuiteId = evalSuiteId
        self.synchronous = synchronous
    }
}

public struct LabCompareArmOutcome: Codable, Equatable, Sendable {
    public let output: String
    public let passed: Bool
    public let score: Double
    public let verifierDetail: String
    public let ttftMs: Double
    public let totalMs: Double
    public let promptTokens: Int
    public let completionTokens: Int
    public let ragCitationsCount: Int
    public let provenance: String
    public let error: String?

    public init(
        output: String = "",
        passed: Bool = false,
        score: Double = 0.0,
        verifierDetail: String = "",
        ttftMs: Double = 0.0,
        totalMs: Double = 0.0,
        promptTokens: Int = 0,
        completionTokens: Int = 0,
        ragCitationsCount: Int = 0,
        provenance: String = "live_mlx",
        error: String? = nil
    ) {
        self.output = output
        self.passed = passed
        self.score = score
        self.verifierDetail = verifierDetail
        self.ttftMs = ttftMs
        self.totalMs = totalMs
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.ragCitationsCount = ragCitationsCount
        self.provenance = provenance
        self.error = error
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.output = try c.decodeIfPresent(String.self, forKey: .output) ?? ""
        self.passed = try c.decodeIfPresent(Bool.self, forKey: .passed) ?? false
        self.score = try c.decodeIfPresent(Double.self, forKey: .score) ?? 0.0
        self.verifierDetail = try c.decodeIfPresent(String.self, forKey: .verifierDetail) ?? ""
        self.ttftMs = try c.decodeIfPresent(Double.self, forKey: .ttftMs) ?? 0.0
        self.totalMs = try c.decodeIfPresent(Double.self, forKey: .totalMs) ?? 0.0
        self.promptTokens = try c.decodeIfPresent(Int.self, forKey: .promptTokens) ?? 0
        self.completionTokens = try c.decodeIfPresent(Int.self, forKey: .completionTokens) ?? 0
        self.ragCitationsCount = try c.decodeIfPresent(Int.self, forKey: .ragCitationsCount) ?? 0
        self.provenance = try c.decodeIfPresent(String.self, forKey: .provenance) ?? "live_mlx"
        self.error = try c.decodeIfPresent(String.self, forKey: .error)
    }
}

public struct LabCompareItemResult: Codable, Equatable, Identifiable, Sendable {
    public let itemId: String
    public let prompt: String
    public let seed: Int
    public let verifierKind: String
    public let armA: LabCompareArmOutcome
    public let armB: LabCompareArmOutcome
    public let scoreDelta: Double
    public let latencyDeltaMs: Double
    public let tokenDelta: Int
    public let winner: String

    public var id: String { itemId }

    public init(
        itemId: String,
        prompt: String,
        seed: Int,
        verifierKind: String,
        armA: LabCompareArmOutcome,
        armB: LabCompareArmOutcome,
        scoreDelta: Double,
        latencyDeltaMs: Double,
        tokenDelta: Int,
        winner: String
    ) {
        self.itemId = itemId
        self.prompt = prompt
        self.seed = seed
        self.verifierKind = verifierKind
        self.armA = armA
        self.armB = armB
        self.scoreDelta = scoreDelta
        self.latencyDeltaMs = latencyDeltaMs
        self.tokenDelta = tokenDelta
        self.winner = winner
    }
}

public struct LabCompareStatisticalSummary: Codable, Equatable, Sendable {
    public let totalItems: Int
    public let armAPassRate: Double
    public let armBPassRate: Double
    public let armAMeanScore: Double
    public let armBMeanScore: Double
    public let meanScoreDelta: Double
    public let wins: Int
    public let ties: Int
    public let losses: Int
    public let armAMeanTtftMs: Double
    public let armBMeanTtftMs: Double
    public let armAMeanTotalMs: Double
    public let armBMeanTotalMs: Double
    public let meanLatencyDeltaMs: Double
    public let meanTokenDelta: Double
    public let signTestPValue: Double
    public let ci95Low: Double
    public let ci95High: Double
    public let verdict: String
    public let verdictReason: String

    public init(
        totalItems: Int = 0,
        armAPassRate: Double = 0,
        armBPassRate: Double = 0,
        armAMeanScore: Double = 0,
        armBMeanScore: Double = 0,
        meanScoreDelta: Double = 0,
        wins: Int = 0,
        ties: Int = 0,
        losses: Int = 0,
        armAMeanTtftMs: Double = 0,
        armBMeanTtftMs: Double = 0,
        armAMeanTotalMs: Double = 0,
        armBMeanTotalMs: Double = 0,
        meanLatencyDeltaMs: Double = 0,
        meanTokenDelta: Double = 0,
        signTestPValue: Double = 1.0,
        ci95Low: Double = 0,
        ci95High: Double = 0,
        verdict: String = "no_measurable_gain",
        verdictReason: String = ""
    ) {
        self.totalItems = totalItems
        self.armAPassRate = armAPassRate
        self.armBPassRate = armBPassRate
        self.armAMeanScore = armAMeanScore
        self.armBMeanScore = armBMeanScore
        self.meanScoreDelta = meanScoreDelta
        self.wins = wins
        self.ties = ties
        self.losses = losses
        self.armAMeanTtftMs = armAMeanTtftMs
        self.armBMeanTtftMs = armBMeanTtftMs
        self.armAMeanTotalMs = armAMeanTotalMs
        self.armBMeanTotalMs = armBMeanTotalMs
        self.meanLatencyDeltaMs = meanLatencyDeltaMs
        self.meanTokenDelta = meanTokenDelta
        self.signTestPValue = signTestPValue
        self.ci95Low = ci95Low
        self.ci95High = ci95High
        self.verdict = verdict
        self.verdictReason = verdictReason
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.totalItems = try c.decodeIfPresent(Int.self, forKey: .totalItems) ?? 0
        self.armAPassRate = try c.decodeIfPresent(Double.self, forKey: .armAPassRate) ?? 0
        self.armBPassRate = try c.decodeIfPresent(Double.self, forKey: .armBPassRate) ?? 0
        self.armAMeanScore = try c.decodeIfPresent(Double.self, forKey: .armAMeanScore) ?? 0
        self.armBMeanScore = try c.decodeIfPresent(Double.self, forKey: .armBMeanScore) ?? 0
        self.meanScoreDelta = try c.decodeIfPresent(Double.self, forKey: .meanScoreDelta) ?? 0
        self.wins = try c.decodeIfPresent(Int.self, forKey: .wins) ?? 0
        self.ties = try c.decodeIfPresent(Int.self, forKey: .ties) ?? 0
        self.losses = try c.decodeIfPresent(Int.self, forKey: .losses) ?? 0
        self.armAMeanTtftMs = try c.decodeIfPresent(Double.self, forKey: .armAMeanTtftMs) ?? 0
        self.armBMeanTtftMs = try c.decodeIfPresent(Double.self, forKey: .armBMeanTtftMs) ?? 0
        self.armAMeanTotalMs = try c.decodeIfPresent(Double.self, forKey: .armAMeanTotalMs) ?? 0
        self.armBMeanTotalMs = try c.decodeIfPresent(Double.self, forKey: .armBMeanTotalMs) ?? 0
        self.meanLatencyDeltaMs = try c.decodeIfPresent(Double.self, forKey: .meanLatencyDeltaMs) ?? 0
        self.meanTokenDelta = try c.decodeIfPresent(Double.self, forKey: .meanTokenDelta) ?? 0
        self.signTestPValue = try c.decodeIfPresent(Double.self, forKey: .signTestPValue) ?? 1.0
        self.ci95Low = try c.decodeIfPresent(Double.self, forKey: .ci95Low) ?? 0
        self.ci95High = try c.decodeIfPresent(Double.self, forKey: .ci95High) ?? 0
        self.verdict = try c.decodeIfPresent(String.self, forKey: .verdict) ?? "no_measurable_gain"
        self.verdictReason = try c.decodeIfPresent(String.self, forKey: .verdictReason) ?? ""
    }
}

public struct LabCompareEvaluationRecord: Codable, Equatable, Identifiable, Sendable {
    public let schemaVersion: String
    public let evaluationId: String
    public let title: String
    public let status: String
    public let split: String
    public let provenance: String
    public let provenanceLabel: String
    public let datasetSha256: String
    public let modelId: String
    public let seed: Int
    public let armAConfig: LabCompareArmConfig
    public let armBConfig: LabCompareArmConfig
    public let datasetId: String?
    public let evalSuiteId: String?
    public let items: [LabCompareItemResult]
    public let summary: LabCompareStatisticalSummary?
    public let createdAtMs: Int
    public let completedAtMs: Int?
    public let elapsedMs: Double
    public let jobId: String?
    public let error: String?
    public let artifactSha256: String

    public var id: String { evaluationId }

    public var isHeldOut: Bool { split == "held_out" }

    public var isPromotionEligible: Bool {
        status == "completed" && isHeldOut && (summary?.verdict ?? "regression") != "regression"
    }

    public init(
        schemaVersion: String = "p4.3.compare.v1",
        evaluationId: String,
        title: String,
        status: String,
        split: String,
        provenance: String,
        provenanceLabel: String,
        datasetSha256: String,
        modelId: String,
        seed: Int = 42,
        armAConfig: LabCompareArmConfig,
        armBConfig: LabCompareArmConfig,
        datasetId: String? = nil,
        evalSuiteId: String? = nil,
        items: [LabCompareItemResult] = [],
        summary: LabCompareStatisticalSummary? = nil,
        createdAtMs: Int = 0,
        completedAtMs: Int? = nil,
        elapsedMs: Double = 0,
        jobId: String? = nil,
        error: String? = nil,
        artifactSha256: String = ""
    ) {
        self.schemaVersion = schemaVersion
        self.evaluationId = evaluationId
        self.title = title
        self.status = status
        self.split = split
        self.provenance = provenance
        self.provenanceLabel = provenanceLabel
        self.datasetSha256 = datasetSha256
        self.modelId = modelId
        self.seed = seed
        self.armAConfig = armAConfig
        self.armBConfig = armBConfig
        self.datasetId = datasetId
        self.evalSuiteId = evalSuiteId
        self.items = items
        self.summary = summary
        self.createdAtMs = createdAtMs
        self.completedAtMs = completedAtMs
        self.elapsedMs = elapsedMs
        self.jobId = jobId
        self.error = error
        self.artifactSha256 = artifactSha256
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.schemaVersion = try c.decodeIfPresent(String.self, forKey: .schemaVersion) ?? "p4.3.compare.v1"
        self.evaluationId = try c.decode(String.self, forKey: .evaluationId)
        self.title = try c.decodeIfPresent(String.self, forKey: .title) ?? "Paired Compare"
        self.status = try c.decodeIfPresent(String.self, forKey: .status) ?? "running"
        self.split = try c.decodeIfPresent(String.self, forKey: .split) ?? "dev"
        self.provenance = try c.decodeIfPresent(String.self, forKey: .provenance) ?? "live_mlx"
        self.provenanceLabel = try c.decodeIfPresent(String.self, forKey: .provenanceLabel) ?? "Live MLX"
        self.datasetSha256 = try c.decodeIfPresent(String.self, forKey: .datasetSha256) ?? ""
        self.modelId = try c.decodeIfPresent(String.self, forKey: .modelId) ?? ""
        self.seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? 42
        self.armAConfig = try c.decodeIfPresent(LabCompareArmConfig.self, forKey: .armAConfig)
            ?? LabCompareArmConfig(armId: "arm_a", label: "Base", kind: "base")
        self.armBConfig = try c.decodeIfPresent(LabCompareArmConfig.self, forKey: .armBConfig)
            ?? LabCompareArmConfig(armId: "arm_b", label: "Candidate", kind: "rag")
        self.datasetId = try c.decodeIfPresent(String.self, forKey: .datasetId)
        self.evalSuiteId = try c.decodeIfPresent(String.self, forKey: .evalSuiteId)
        self.items = try c.decodeIfPresent([LabCompareItemResult].self, forKey: .items) ?? []
        self.summary = try c.decodeIfPresent(LabCompareStatisticalSummary.self, forKey: .summary)
        self.createdAtMs = try c.decodeIfPresent(Int.self, forKey: .createdAtMs) ?? 0
        self.completedAtMs = try c.decodeIfPresent(Int.self, forKey: .completedAtMs)
        self.elapsedMs = try c.decodeIfPresent(Double.self, forKey: .elapsedMs) ?? 0
        self.jobId = try c.decodeIfPresent(String.self, forKey: .jobId)
        self.error = try c.decodeIfPresent(String.self, forKey: .error)
        self.artifactSha256 = try c.decodeIfPresent(String.self, forKey: .artifactSha256) ?? ""
    }
}

public struct LabCompareEvaluationSummary: Codable, Equatable, Identifiable, Sendable {
    public let evaluationId: String
    public let title: String
    public let status: String
    public let split: String
    public let provenance: String
    public let provenanceLabel: String
    public let datasetSha256: String
    public let modelId: String
    public let seed: Int
    public let armALabel: String
    public let armBLabel: String
    public let armAConfig: LabCompareArmConfig?
    public let armBConfig: LabCompareArmConfig?
    public let itemCount: Int
    public let summary: LabCompareStatisticalSummary?
    public let createdAtMs: Int
    public let completedAtMs: Int?
    public let elapsedMs: Double
    public let jobId: String?
    public let error: String?
    public let artifactSha256: String

    public var id: String { evaluationId }

    public var isHeldOut: Bool { split == "held_out" }

    public var isPromotionEligible: Bool {
        status == "completed" && isHeldOut && (summary?.verdict ?? "regression") != "regression"
    }

    public init(
        evaluationId: String,
        title: String,
        status: String,
        split: String,
        provenance: String,
        provenanceLabel: String,
        datasetSha256: String = "",
        modelId: String = "",
        seed: Int = 42,
        armALabel: String = "Base",
        armBLabel: String = "Candidate",
        armAConfig: LabCompareArmConfig? = nil,
        armBConfig: LabCompareArmConfig? = nil,
        itemCount: Int = 0,
        summary: LabCompareStatisticalSummary? = nil,
        createdAtMs: Int = 0,
        completedAtMs: Int? = nil,
        elapsedMs: Double = 0,
        jobId: String? = nil,
        error: String? = nil,
        artifactSha256: String = ""
    ) {
        self.evaluationId = evaluationId
        self.title = title
        self.status = status
        self.split = split
        self.provenance = provenance
        self.provenanceLabel = provenanceLabel
        self.datasetSha256 = datasetSha256
        self.modelId = modelId
        self.seed = seed
        self.armALabel = armALabel
        self.armBLabel = armBLabel
        self.armAConfig = armAConfig
        self.armBConfig = armBConfig
        self.itemCount = itemCount
        self.summary = summary
        self.createdAtMs = createdAtMs
        self.completedAtMs = completedAtMs
        self.elapsedMs = elapsedMs
        self.jobId = jobId
        self.error = error
        self.artifactSha256 = artifactSha256
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.evaluationId = try c.decode(String.self, forKey: .evaluationId)
        self.title = try c.decodeIfPresent(String.self, forKey: .title) ?? "Paired Compare"
        self.status = try c.decodeIfPresent(String.self, forKey: .status) ?? "running"
        self.split = try c.decodeIfPresent(String.self, forKey: .split) ?? "dev"
        self.provenance = try c.decodeIfPresent(String.self, forKey: .provenance) ?? "live_mlx"
        self.provenanceLabel = try c.decodeIfPresent(String.self, forKey: .provenanceLabel) ?? "Live MLX"
        self.datasetSha256 = try c.decodeIfPresent(String.self, forKey: .datasetSha256) ?? ""
        self.modelId = try c.decodeIfPresent(String.self, forKey: .modelId) ?? ""
        self.seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? 42
        self.armALabel = try c.decodeIfPresent(String.self, forKey: .armALabel) ?? "Base"
        self.armBLabel = try c.decodeIfPresent(String.self, forKey: .armBLabel) ?? "Candidate"
        self.armAConfig = try c.decodeIfPresent(LabCompareArmConfig.self, forKey: .armAConfig)
        self.armBConfig = try c.decodeIfPresent(LabCompareArmConfig.self, forKey: .armBConfig)
        self.itemCount = try c.decodeIfPresent(Int.self, forKey: .itemCount) ?? 0
        self.summary = try c.decodeIfPresent(LabCompareStatisticalSummary.self, forKey: .summary)
        self.createdAtMs = try c.decodeIfPresent(Int.self, forKey: .createdAtMs) ?? 0
        self.completedAtMs = try c.decodeIfPresent(Int.self, forKey: .completedAtMs)
        self.elapsedMs = try c.decodeIfPresent(Double.self, forKey: .elapsedMs) ?? 0
        self.jobId = try c.decodeIfPresent(String.self, forKey: .jobId)
        self.error = try c.decodeIfPresent(String.self, forKey: .error)
        self.artifactSha256 = try c.decodeIfPresent(String.self, forKey: .artifactSha256) ?? ""
    }
}

public struct LabCompareRunStartResponse: Codable, Equatable, Sendable {
    public let job: LabJobRecord
    public let jobId: String
    public let evaluationId: String
    public let evaluation: LabCompareEvaluationRecord
    public let lease: LabMemoryLeaseRecord?

    public init(
        job: LabJobRecord,
        jobId: String,
        evaluationId: String,
        evaluation: LabCompareEvaluationRecord,
        lease: LabMemoryLeaseRecord? = nil
    ) {
        self.job = job
        self.jobId = jobId
        self.evaluationId = evaluationId
        self.evaluation = evaluation
        self.lease = lease
    }
}

public struct LabCompareEvaluationListResponse: Codable, Equatable, Sendable {
    public let evaluations: [LabCompareEvaluationSummary]
    public let count: Int

    public init(evaluations: [LabCompareEvaluationSummary], count: Int? = nil) {
        self.evaluations = evaluations
        self.count = count ?? evaluations.count
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let items = try c.decodeIfPresent([LabCompareEvaluationSummary].self, forKey: .evaluations) ?? []
        self.evaluations = items
        self.count = try c.decodeIfPresent(Int.self, forKey: .count) ?? items.count
    }
}

public struct LabLessonDescriptor: Codable, Equatable, Identifiable, Sendable {
    public let lessonId: String
    public let title: String
    public let subtitle: String
    public let concept: String
    public let estimatedSeconds: Int
    public let supportsLiveMlx: Bool
    public let supportsNumpyReference: Bool
    public let defaultPrompt: String
    public let liveAvailable: Bool
    public let liveUnavailableReason: String?

    public var id: String { lessonId }

    public init(
        lessonId: String,
        title: String,
        subtitle: String,
        concept: String,
        estimatedSeconds: Int = 10,
        supportsLiveMlx: Bool = true,
        supportsNumpyReference: Bool = true,
        defaultPrompt: String = "",
        liveAvailable: Bool = false,
        liveUnavailableReason: String? = nil
    ) {
        self.lessonId = lessonId
        self.title = title
        self.subtitle = subtitle
        self.concept = concept
        self.estimatedSeconds = estimatedSeconds
        self.supportsLiveMlx = supportsLiveMlx
        self.supportsNumpyReference = supportsNumpyReference
        self.defaultPrompt = defaultPrompt
        self.liveAvailable = liveAvailable
        self.liveUnavailableReason = liveUnavailableReason
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.lessonId = try c.decode(String.self, forKey: .lessonId)
        self.title = try c.decode(String.self, forKey: .title)
        self.subtitle = try c.decodeIfPresent(String.self, forKey: .subtitle) ?? ""
        self.concept = try c.decodeIfPresent(String.self, forKey: .concept) ?? ""
        self.estimatedSeconds = try c.decodeIfPresent(Int.self, forKey: .estimatedSeconds) ?? 10
        self.supportsLiveMlx = try c.decodeIfPresent(Bool.self, forKey: .supportsLiveMlx) ?? true
        self.supportsNumpyReference = try c.decodeIfPresent(Bool.self, forKey: .supportsNumpyReference) ?? true
        self.defaultPrompt = try c.decodeIfPresent(String.self, forKey: .defaultPrompt) ?? ""
        self.liveAvailable = try c.decodeIfPresent(Bool.self, forKey: .liveAvailable) ?? false
        self.liveUnavailableReason = try c.decodeIfPresent(String.self, forKey: .liveUnavailableReason)
    }
}

public struct LabLessonCatalogResponse: Codable, Equatable, Sendable {
    public let lessons: [LabLessonDescriptor]
    public let defaultModelId: String?

    public init(lessons: [LabLessonDescriptor], defaultModelId: String? = nil) {
        self.lessons = lessons
        self.defaultModelId = defaultModelId
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.lessons = try c.decodeIfPresent([LabLessonDescriptor].self, forKey: .lessons) ?? []
        self.defaultModelId = try c.decodeIfPresent(String.self, forKey: .defaultModelId)
    }
}

public struct LabLessonRunRequest: Codable, Equatable, Sendable {
    public var lessonId: String
    public var mode: String
    public var modelId: String?
    public var prompt: String?
    public var adapterId: String?
    public var adapterPath: String?
    public var seed: Int

    public init(
        lessonId: String,
        mode: String = "live_mlx",
        modelId: String? = nil,
        prompt: String? = nil,
        adapterId: String? = nil,
        adapterPath: String? = nil,
        seed: Int = 42
    ) {
        self.lessonId = lessonId
        self.mode = mode
        self.modelId = modelId
        self.prompt = prompt
        self.adapterId = adapterId
        self.adapterPath = adapterPath
        self.seed = seed
    }
}

public struct LabLessonRunResult: Codable, Equatable, Identifiable, Sendable {
    public let lessonId: String
    public let title: String
    public let provenance: String
    public let provenanceLabel: String
    public let requestedMode: String
    public let modelId: String
    public let elapsedMs: Double
    public let summary: String
    public let metrics: [String: JSONValue]
    public let columns: [String]
    public let rows: [[String: JSONValue]]
    public let takeaways: [String]
    public let warnings: [String]

    public var id: String { "\(lessonId):\(provenance):\(Int(elapsedMs))" }

    public init(
        lessonId: String,
        title: String,
        provenance: String,
        provenanceLabel: String,
        requestedMode: String = "live_mlx",
        modelId: String = "",
        elapsedMs: Double = 0,
        summary: String = "",
        metrics: [String: JSONValue] = [:],
        columns: [String] = [],
        rows: [[String: JSONValue]] = [],
        takeaways: [String] = [],
        warnings: [String] = []
    ) {
        self.lessonId = lessonId
        self.title = title
        self.provenance = provenance
        self.provenanceLabel = provenanceLabel
        self.requestedMode = requestedMode
        self.modelId = modelId
        self.elapsedMs = elapsedMs
        self.summary = summary
        self.metrics = metrics
        self.columns = columns
        self.rows = rows
        self.takeaways = takeaways
        self.warnings = warnings
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.lessonId = try c.decode(String.self, forKey: .lessonId)
        self.title = try c.decode(String.self, forKey: .title)
        self.provenance = try c.decodeIfPresent(String.self, forKey: .provenance) ?? "numpy_reference"
        self.provenanceLabel = try c.decodeIfPresent(String.self, forKey: .provenanceLabel) ?? "NumPy Reference Lesson"
        self.requestedMode = try c.decodeIfPresent(String.self, forKey: .requestedMode) ?? self.provenance
        self.modelId = try c.decodeIfPresent(String.self, forKey: .modelId) ?? ""
        self.elapsedMs = try c.decodeIfPresent(Double.self, forKey: .elapsedMs) ?? 0
        self.summary = try c.decodeIfPresent(String.self, forKey: .summary) ?? ""
        self.metrics = try c.decodeIfPresent([String: JSONValue].self, forKey: .metrics) ?? [:]
        self.columns = try c.decodeIfPresent([String].self, forKey: .columns) ?? []
        self.rows = try c.decodeIfPresent([[String: JSONValue]].self, forKey: .rows) ?? []
        self.takeaways = try c.decodeIfPresent([String].self, forKey: .takeaways) ?? []
        self.warnings = try c.decodeIfPresent([String].self, forKey: .warnings) ?? []
    }
}

public struct LabActiveProfileSnapshot: Codable, Equatable, Identifiable, Sendable {
    public let schemaVersion: String
    public let profileId: String
    public let profileName: String
    public let modelId: String
    public let providerPreset: String
    public let adapterId: String?
    public let adapterPath: String?
    public let adapterScale: Double
    public let ragCollectionId: String?
    public let ragEnabled: Bool
    public let decoderPreset: String?
    public let temperature: Double?
    public let topP: Double?
    public let maxTokens: Int?
    public let version: Int
    public let previousVersion: Int?
    public let ancestorIds: [String]
    public let evaluationId: String?
    public let evaluationSha256: String?
    public let evaluationSplit: String?
    public let evaluationVerdict: String?
    public let evaluationProvenance: String?
    public let approvedBy: String
    public let approvalNote: String
    public let humanConfirmed: Bool
    public let promotedAtMs: Int
    public let action: String
    public let restoredFromVersion: Int?
    public let pointerSha256: String
    public let artifactSha256: String

    public var id: String { profileId }

    public init(
        schemaVersion: String = "p4.3.profile.v1",
        profileId: String,
        profileName: String = "active_chat",
        modelId: String,
        providerPreset: String = "mlx_local",
        adapterId: String? = nil,
        adapterPath: String? = nil,
        adapterScale: Double = 1.0,
        ragCollectionId: String? = nil,
        ragEnabled: Bool = false,
        decoderPreset: String? = nil,
        temperature: Double? = nil,
        topP: Double? = nil,
        maxTokens: Int? = nil,
        version: Int = 1,
        previousVersion: Int? = nil,
        ancestorIds: [String] = [],
        evaluationId: String? = nil,
        evaluationSha256: String? = nil,
        evaluationSplit: String? = nil,
        evaluationVerdict: String? = nil,
        evaluationProvenance: String? = nil,
        approvedBy: String = "",
        approvalNote: String = "",
        humanConfirmed: Bool = true,
        promotedAtMs: Int = 0,
        action: String = "promote",
        restoredFromVersion: Int? = nil,
        pointerSha256: String = "",
        artifactSha256: String = ""
    ) {
        self.schemaVersion = schemaVersion
        self.profileId = profileId
        self.profileName = profileName
        self.modelId = modelId
        self.providerPreset = providerPreset
        self.adapterId = adapterId
        self.adapterPath = adapterPath
        self.adapterScale = adapterScale
        self.ragCollectionId = ragCollectionId
        self.ragEnabled = ragEnabled
        self.decoderPreset = decoderPreset
        self.temperature = temperature
        self.topP = topP
        self.maxTokens = maxTokens
        self.version = version
        self.previousVersion = previousVersion
        self.ancestorIds = ancestorIds
        self.evaluationId = evaluationId
        self.evaluationSha256 = evaluationSha256
        self.evaluationSplit = evaluationSplit
        self.evaluationVerdict = evaluationVerdict
        self.evaluationProvenance = evaluationProvenance
        self.approvedBy = approvedBy
        self.approvalNote = approvalNote
        self.humanConfirmed = humanConfirmed
        self.promotedAtMs = promotedAtMs
        self.action = action
        self.restoredFromVersion = restoredFromVersion
        self.pointerSha256 = pointerSha256
        self.artifactSha256 = artifactSha256
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.schemaVersion = try c.decodeIfPresent(String.self, forKey: .schemaVersion) ?? "p4.3.profile.v1"
        self.profileId = try c.decodeIfPresent(String.self, forKey: .profileId) ?? "profile_v0"
        self.profileName = try c.decodeIfPresent(String.self, forKey: .profileName) ?? "active_chat"
        self.modelId = try c.decodeIfPresent(String.self, forKey: .modelId) ?? ""
        self.providerPreset = try c.decodeIfPresent(String.self, forKey: .providerPreset) ?? "mlx_local"
        self.adapterId = try c.decodeIfPresent(String.self, forKey: .adapterId)
        self.adapterPath = try c.decodeIfPresent(String.self, forKey: .adapterPath)
        self.adapterScale = try c.decodeIfPresent(Double.self, forKey: .adapterScale) ?? 1.0
        self.ragCollectionId = try c.decodeIfPresent(String.self, forKey: .ragCollectionId)
        self.ragEnabled = try c.decodeIfPresent(Bool.self, forKey: .ragEnabled) ?? false
        self.decoderPreset = try c.decodeIfPresent(String.self, forKey: .decoderPreset)
        self.temperature = try c.decodeIfPresent(Double.self, forKey: .temperature)
        self.topP = try c.decodeIfPresent(Double.self, forKey: .topP)
        self.maxTokens = try c.decodeIfPresent(Int.self, forKey: .maxTokens)
        self.version = try c.decodeIfPresent(Int.self, forKey: .version) ?? 1
        self.previousVersion = try c.decodeIfPresent(Int.self, forKey: .previousVersion)
        self.ancestorIds = try c.decodeIfPresent([String].self, forKey: .ancestorIds) ?? []
        self.evaluationId = try c.decodeIfPresent(String.self, forKey: .evaluationId)
        self.evaluationSha256 = try c.decodeIfPresent(String.self, forKey: .evaluationSha256)
        self.evaluationSplit = try c.decodeIfPresent(String.self, forKey: .evaluationSplit)
        self.evaluationVerdict = try c.decodeIfPresent(String.self, forKey: .evaluationVerdict)
        self.evaluationProvenance = try c.decodeIfPresent(String.self, forKey: .evaluationProvenance)
        self.approvedBy = try c.decodeIfPresent(String.self, forKey: .approvedBy) ?? ""
        self.approvalNote = try c.decodeIfPresent(String.self, forKey: .approvalNote) ?? ""
        self.humanConfirmed = try c.decodeIfPresent(Bool.self, forKey: .humanConfirmed) ?? false
        self.promotedAtMs = try c.decodeIfPresent(Int.self, forKey: .promotedAtMs) ?? 0
        self.action = try c.decodeIfPresent(String.self, forKey: .action) ?? "promote"
        self.restoredFromVersion = try c.decodeIfPresent(Int.self, forKey: .restoredFromVersion)
        self.pointerSha256 = try c.decodeIfPresent(String.self, forKey: .pointerSha256) ?? ""
        self.artifactSha256 = try c.decodeIfPresent(String.self, forKey: .artifactSha256) ?? ""
    }
}

public struct LabProfilesResponse: Codable, Equatable, Sendable {
    public let profileName: String
    public let activeProfile: LabActiveProfileSnapshot?
    public let version: Int
    public let canRollback: Bool
    public let lineage: [LabActiveProfileSnapshot]
    public let eligibleEvaluations: [LabCompareEvaluationSummary]

    public init(
        profileName: String = "active_chat",
        activeProfile: LabActiveProfileSnapshot? = nil,
        version: Int = 0,
        canRollback: Bool = false,
        lineage: [LabActiveProfileSnapshot] = [],
        eligibleEvaluations: [LabCompareEvaluationSummary] = []
    ) {
        self.profileName = profileName
        self.activeProfile = activeProfile
        self.version = version
        self.canRollback = canRollback
        self.lineage = lineage
        self.eligibleEvaluations = eligibleEvaluations
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.profileName = try c.decodeIfPresent(String.self, forKey: .profileName) ?? "active_chat"
        self.activeProfile = try c.decodeIfPresent(LabActiveProfileSnapshot.self, forKey: .activeProfile)
        self.version = try c.decodeIfPresent(Int.self, forKey: .version) ?? 0
        self.canRollback = try c.decodeIfPresent(Bool.self, forKey: .canRollback) ?? false
        self.lineage = try c.decodeIfPresent([LabActiveProfileSnapshot].self, forKey: .lineage) ?? []
        self.eligibleEvaluations = try c.decodeIfPresent(
            [LabCompareEvaluationSummary].self, forKey: .eligibleEvaluations
        ) ?? []
    }
}

public struct LabPromoteProfileRequest: Codable, Equatable, Sendable {
    public var profileName: String
    public var evaluationId: String
    public var evaluationSha256: String?
    public var humanConfirmed: Bool
    public var reviewer: String
    public var approvalNote: String
    public var allowNoGain: Bool
    public var providerPreset: String?
    public var decoderPreset: String?

    public init(
        profileName: String = "active_chat",
        evaluationId: String,
        evaluationSha256: String? = nil,
        humanConfirmed: Bool,
        reviewer: String,
        approvalNote: String = "",
        allowNoGain: Bool = false,
        providerPreset: String? = nil,
        decoderPreset: String? = nil
    ) {
        self.profileName = profileName
        self.evaluationId = evaluationId
        self.evaluationSha256 = evaluationSha256
        self.humanConfirmed = humanConfirmed
        self.reviewer = reviewer
        self.approvalNote = approvalNote
        self.allowNoGain = allowNoGain
        self.providerPreset = providerPreset
        self.decoderPreset = decoderPreset
    }
}

public struct LabPromoteProfileResponse: Codable, Equatable, Sendable {
    public let promoted: Bool
    public let activeProfile: LabActiveProfileSnapshot
    public let previousProfile: LabActiveProfileSnapshot?
    public let version: Int
    public let canRollback: Bool

    public init(
        promoted: Bool = true,
        activeProfile: LabActiveProfileSnapshot,
        previousProfile: LabActiveProfileSnapshot? = nil,
        version: Int,
        canRollback: Bool = true
    ) {
        self.promoted = promoted
        self.activeProfile = activeProfile
        self.previousProfile = previousProfile
        self.version = version
        self.canRollback = canRollback
    }
}

public struct LabRollbackProfileRequest: Codable, Equatable, Sendable {
    public var profileName: String
    public var targetVersion: Int?
    public var reviewer: String
    public var reason: String

    public init(
        profileName: String = "active_chat",
        targetVersion: Int? = nil,
        reviewer: String = "operator",
        reason: String = "One-click rollback"
    ) {
        self.profileName = profileName
        self.targetVersion = targetVersion
        self.reviewer = reviewer
        self.reason = reason
    }
}

public struct LabRollbackProfileResponse: Codable, Equatable, Sendable {
    public let rolledBack: Bool
    public let activeProfile: LabActiveProfileSnapshot
    public let restoredFromVersion: Int
    public let previousVersion: Int
    public let version: Int
    public let canRollback: Bool

    public init(
        rolledBack: Bool = true,
        activeProfile: LabActiveProfileSnapshot,
        restoredFromVersion: Int,
        previousVersion: Int,
        version: Int,
        canRollback: Bool
    ) {
        self.rolledBack = rolledBack
        self.activeProfile = activeProfile
        self.restoredFromVersion = restoredFromVersion
        self.previousVersion = previousVersion
        self.version = version
        self.canRollback = canRollback
    }
}

// MARK: - Transport protocol

public protocol PipLabsTransport: AnyObject {
    func fetchCapabilities() async throws -> LabCapabilities
    func fetchMemory() async throws -> LabMemoryStatus
    func listJobs(status: LabJobStatus?, kind: String?) async throws -> [LabJobRecord]
    func cancelJob(id: String, reason: String?) async throws -> LabJobRecord
    func streamJobEvents(jobId: String, afterSeq: Int) -> AsyncThrowingStream<LabJobEvent, Error>

    // Job pause/resume (`/v1/labs/jobs/{id}/pause|resume`)
    func pauseJob(id: String, reason: String?) async throws -> LabJobRecord
    func resumeJob(id: String) async throws -> LabJobRecord

    // SFT Datasets (`/v1/labs/datasets/*`)
    func listDatasets() async throws -> [LabSftDataset]
    func exportThreadsToDataset(_ request: LabExportThreadsRequest) async throws -> LabSftDataset
    func importDataset(_ request: LabImportDatasetRequest) async throws -> LabSftDataset

    // LoRA Training (`/v1/labs/training/lora`)
    func startLoraTraining(_ request: LabLoraTrainingRequest) async throws -> LabLoraTrainingStartResponse

    // DPO preference pairs (`/v1/labs/preferences`, P4·1)
    func listPreferenceDatasets() async throws -> [LabPreferenceDataset]
    func capturePreferencePairs(
        _ request: LabPreferenceCaptureRequest
    ) async throws -> LabPreferenceDataset
    func fetchPreferenceDataset(id: String) async throws -> LabPreferenceDataset
    func deletePreferenceDataset(id: String) async throws -> LabPreferenceDeleteResponse

    // DPO training (`/v1/labs/training/dpo`, P4·1)
    func startDpoTraining(_ request: LabDpoTrainingRequest) async throws -> LabDpoTrainingStartResponse
    func startGrpoTraining(_ request: LabGrpoTrainingRequest) async throws -> LabGrpoTrainingStartResponse
    func listVerifiers() async throws -> LabVerifierListResponse

    // LoRA Adapters (`/v1/labs/adapters/*`)
    func listAdapters() async throws -> LabAdapterListResponse
    func activateAdapter(id: String, scale: Double) async throws -> LabAdapterActivateResponse
    func detachAdapter() async throws -> LabAdapterDetachResponse
    func fuseAdapter(
        id: String,
        scale: Double?,
        outputName: String?,
        dequantize: Bool
    ) async throws -> LabAdapterFuseResponse
    func deleteAdapter(id: String) async throws -> LabAdapterDeleteResponse

    // Live decoder trace (`/v1/labs/decoder/trace`, P3·1)
    func traceDecoder(_ request: LabDecoderTraceRequest) async throws -> LabDecoderTraceResponse

    // White-box MLX internals (`/v1/labs/internals/*`, P3·2)
    func tokenizeInternals(_ request: LabInternalsTokenizeRequest) async throws -> LabInternalsTokenizeResponse
    func runLogitLens(_ request: LabInternalsLogitLensRequest) async throws -> LabInternalsLogitLensResponse
    func steerActivations(_ request: LabInternalsSteerRequest) async throws -> LabInternalsSteerResponse
    func computeSaliency(_ request: LabInternalsSaliencyRequest) async throws -> LabInternalsSaliencyResponse

    // Local RAG endpoints (`/v1/rag/*`)
    func listRagCollections() async throws -> [RagCollection]
    func createRagCollection(_ request: RagCreateCollectionRequest) async throws -> RagCollection
    func deleteRagCollection(id: String) async throws
    func indexRagCollection(id: String, request: RagIndexRequest) async throws -> RagIndexSummary
    func queryRag(_ request: RagQueryRequest) async throws -> RagQueryResponse

    // Paired Compare, Lessons & Profile Promotion (`/v1/labs/compare/*`, `/v1/labs/lessons/*`, `/v1/labs/profiles|promote|rollback`, P4·3)
    func startCompareRun(_ request: LabCompareRunRequest) async throws -> LabCompareRunStartResponse
    func listCompareEvaluations(split: String?) async throws -> LabCompareEvaluationListResponse
    func fetchCompareEvaluation(id: String) async throws -> LabCompareEvaluationRecord
    func listLessons(modelId: String?) async throws -> LabLessonCatalogResponse
    func runLesson(_ request: LabLessonRunRequest) async throws -> LabLessonRunResult
    func fetchProfiles(profileName: String) async throws -> LabProfilesResponse
    func promoteProfile(_ request: LabPromoteProfileRequest) async throws -> LabPromoteProfileResponse
    func rollbackProfile(_ request: LabRollbackProfileRequest) async throws -> LabRollbackProfileResponse
}

public extension PipLabsTransport {
    func listJobs() async throws -> [LabJobRecord] {
        try await listJobs(status: nil, kind: nil)
    }

    func cancelJob(id: String) async throws -> LabJobRecord {
        try await cancelJob(id: id, reason: nil)
    }

    func streamJobEvents(jobId: String) -> AsyncThrowingStream<LabJobEvent, Error> {
        streamJobEvents(jobId: jobId, afterSeq: 0)
    }

    func listRagCollections() async throws -> [RagCollection] {
        []
    }

    func createRagCollection(_ request: RagCreateCollectionRequest) async throws -> RagCollection {
        throw PipChatAPIError.notConnected
    }

    func deleteRagCollection(id: String) async throws {
        throw PipChatAPIError.notConnected
    }

    func indexRagCollection(id: String, request: RagIndexRequest) async throws -> RagIndexSummary {
        throw PipChatAPIError.notConnected
    }

    func queryRag(_ request: RagQueryRequest) async throws -> RagQueryResponse {
        throw PipChatAPIError.notConnected
    }

    func pauseJob(id: String, reason: String? = nil) async throws -> LabJobRecord {
        throw PipChatAPIError.notConnected
    }

    func resumeJob(id: String) async throws -> LabJobRecord {
        throw PipChatAPIError.notConnected
    }

    func listDatasets() async throws -> [LabSftDataset] {
        []
    }

    func exportThreadsToDataset(_ request: LabExportThreadsRequest) async throws -> LabSftDataset {
        throw PipChatAPIError.notConnected
    }

    func importDataset(_ request: LabImportDatasetRequest) async throws -> LabSftDataset {
        throw PipChatAPIError.notConnected
    }

    func startLoraTraining(_ request: LabLoraTrainingRequest) async throws -> LabLoraTrainingStartResponse {
        throw PipChatAPIError.notConnected
    }

    func listPreferenceDatasets() async throws -> [LabPreferenceDataset] {
        []
    }

    func capturePreferencePairs(
        _ request: LabPreferenceCaptureRequest
    ) async throws -> LabPreferenceDataset {
        throw PipChatAPIError.notConnected
    }

    func fetchPreferenceDataset(id: String) async throws -> LabPreferenceDataset {
        throw PipChatAPIError.notConnected
    }

    func deletePreferenceDataset(id: String) async throws -> LabPreferenceDeleteResponse {
        throw PipChatAPIError.notConnected
    }

    func startDpoTraining(
        _ request: LabDpoTrainingRequest
    ) async throws -> LabDpoTrainingStartResponse {
        throw PipChatAPIError.notConnected
    }

    func startGrpoTraining(
        _ request: LabGrpoTrainingRequest
    ) async throws -> LabGrpoTrainingStartResponse {
        throw PipChatAPIError.notConnected
    }

    func listVerifiers() async throws -> LabVerifierListResponse {
        throw PipChatAPIError.notConnected
    }

    func listAdapters() async throws -> LabAdapterListResponse {
        LabAdapterListResponse()
    }

    func activateAdapter(id: String, scale: Double = 1.0) async throws -> LabAdapterActivateResponse {
        throw PipChatAPIError.notConnected
    }

    func detachAdapter() async throws -> LabAdapterDetachResponse {
        throw PipChatAPIError.notConnected
    }

    func fuseAdapter(
        id: String,
        scale: Double? = nil,
        outputName: String? = nil,
        dequantize: Bool = false
    ) async throws -> LabAdapterFuseResponse {
        throw PipChatAPIError.notConnected
    }

    func deleteAdapter(id: String) async throws -> LabAdapterDeleteResponse {
        throw PipChatAPIError.notConnected
    }

    func traceDecoder(_ request: LabDecoderTraceRequest) async throws -> LabDecoderTraceResponse {
        throw PipChatAPIError.notConnected
    }

    func tokenizeInternals(_ request: LabInternalsTokenizeRequest) async throws -> LabInternalsTokenizeResponse {
        throw PipChatAPIError.notConnected
    }

    func runLogitLens(_ request: LabInternalsLogitLensRequest) async throws -> LabInternalsLogitLensResponse {
        throw PipChatAPIError.notConnected
    }

    func steerActivations(_ request: LabInternalsSteerRequest) async throws -> LabInternalsSteerResponse {
        throw PipChatAPIError.notConnected
    }

    func computeSaliency(_ request: LabInternalsSaliencyRequest) async throws -> LabInternalsSaliencyResponse {
        throw PipChatAPIError.notConnected
    }
    func startCompareRun(_ request: LabCompareRunRequest) async throws -> LabCompareRunStartResponse {
        throw PipChatAPIError.notConnected
    }

    func listCompareEvaluations(split: String? = nil) async throws -> LabCompareEvaluationListResponse {
        throw PipChatAPIError.notConnected
    }

    func fetchCompareEvaluation(id: String) async throws -> LabCompareEvaluationRecord {
        throw PipChatAPIError.notConnected
    }

    func listLessons(modelId: String? = nil) async throws -> LabLessonCatalogResponse {
        throw PipChatAPIError.notConnected
    }

    func runLesson(_ request: LabLessonRunRequest) async throws -> LabLessonRunResult {
        throw PipChatAPIError.notConnected
    }

    func fetchProfiles(profileName: String = "active_chat") async throws -> LabProfilesResponse {
        throw PipChatAPIError.notConnected
    }

    func promoteProfile(_ request: LabPromoteProfileRequest) async throws -> LabPromoteProfileResponse {
        throw PipChatAPIError.notConnected
    }

    func rollbackProfile(_ request: LabRollbackProfileRequest) async throws -> LabRollbackProfileResponse {
        throw PipChatAPIError.notConnected
    }
}

// MARK: - Loopback HTTP + SSE client

/// Loopback client for Pip's `/v1/labs/*` and `/v1/rag/*` endpoints, sharing
/// `DaemonEndpointConfig` (base URL + bearer token) with `PipChatHTTPClient`.
public final class PipLabsAPIClient: PipLabsTransport {
    public let endpointConfig: DaemonEndpointConfig
    private var baseURL: URL { endpointConfig.baseURL }
    private var token: String { endpointConfig.token }
    private let session: URLSession

    public init(
        endpoint: DaemonEndpointConfig,
        session: URLSession = .shared
    ) {
        self.endpointConfig = endpoint
        self.session = session
    }

    public convenience init(
        baseURL: URL,
        token: String,
        session: URLSession = .shared
    ) {
        self.init(
            endpoint: DaemonEndpointConfig(baseURL: baseURL, token: token),
            session: session
        )
    }

    public convenience init(
        sharing chatClient: PipChatHTTPClient,
        session: URLSession = .shared
    ) {
        self.init(endpoint: chatClient.endpointConfig, session: session)
    }

    // MARK: Labs endpoints

    public func fetchCapabilities() async throws -> LabCapabilities {
        try await get("/v1/labs/capabilities")
    }

    public func fetchMemory() async throws -> LabMemoryStatus {
        try await get("/v1/labs/memory")
    }

    public func listJobs(
        status: LabJobStatus? = nil,
        kind: String? = nil
    ) async throws -> [LabJobRecord] {
        var items: [URLQueryItem] = []
        if let status {
            items.append(URLQueryItem(name: "status", value: status.rawValue))
        }
        if let kind, !kind.isEmpty {
            items.append(URLQueryItem(name: "kind", value: kind))
        }
        var components = URLComponents()
        components.path = "/v1/labs/jobs"
        components.queryItems = items.isEmpty ? nil : items
        let path = components.string ?? "/v1/labs/jobs"
        let response: LabJobListResponse = try await get(path)
        return response.jobs
    }

    public func cancelJob(id: String, reason: String? = nil) async throws -> LabJobRecord {
        struct CancelBody: Encodable {
            let reason: String?
        }
        let encoded = try ChatJSON.encoder().encode(CancelBody(reason: reason))
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/jobs/\(percentEncoded(id))/cancel",
            body: encoded
        )
        let response = try decodeResponse(LabJobCancelResponse.self, from: data)
        return response.job
    }

    public func streamJobEvents(
        jobId: String,
        afterSeq: Int = 0
    ) -> AsyncThrowingStream<LabJobEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    var path = "/v1/labs/jobs/\(self.percentEncoded(jobId))/events"
                    if afterSeq > 0 {
                        path += "?after_seq=\(afterSeq)"
                    }
                    var urlRequest = try self.makeRawRequest(
                        method: "GET",
                        path: path,
                        body: nil
                    )
                    urlRequest.setValue("text/event-stream", forHTTPHeaderField: "Accept")
                    if afterSeq > 0 {
                        urlRequest.setValue("\(afterSeq)", forHTTPHeaderField: "Last-Event-ID")
                    }

                    let (bytes, response) = try await self.session.bytes(for: urlRequest)
                    guard let http = response as? HTTPURLResponse else {
                        throw PipChatAPIError.invalidResponse
                    }
                    guard http.statusCode == 200 else {
                        var errorBody = Data()
                        for try await byte in bytes.prefix(64 * 1024) {
                            errorBody.append(byte)
                        }
                        throw self.errorFor(status: http.statusCode, body: errorBody)
                    }

                    var parser = PipSSEParser()
                    var line = Data()
                    for try await byte in bytes {
                        line.append(byte)
                        if byte == 0x0A {
                            for frame in parser.consume(line) {
                                if let event = LabJobEvent.decode(frame: frame) {
                                    continuation.yield(event)
                                }
                            }
                            line.removeAll(keepingCapacity: true)
                        }
                    }
                    for frame in parser.consume(line) + parser.finish() {
                        if let event = LabJobEvent.decode(frame: frame) {
                            continuation.yield(event)
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    public func pauseJob(id: String, reason: String? = nil) async throws -> LabJobRecord {
        struct PauseBody: Encodable {
            let reason: String?
        }
        let encoded = try ChatJSON.encoder().encode(PauseBody(reason: reason))
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/jobs/\(percentEncoded(id))/pause",
            body: encoded
        )
        let response = try decodeResponse(LabJobCancelResponse.self, from: data)
        return response.job
    }

    public func resumeJob(id: String) async throws -> LabJobRecord {
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/jobs/\(percentEncoded(id))/resume",
            body: Data("{}".utf8)
        )
        let response = try decodeResponse(LabJobCancelResponse.self, from: data)
        return response.job
    }

    // MARK: Dataset endpoints

    public func listDatasets() async throws -> [LabSftDataset] {
        let response: LabDatasetListResponse = try await get("/v1/labs/datasets")
        return response.datasets
    }

    public func exportThreadsToDataset(
        _ exportRequest: LabExportThreadsRequest
    ) async throws -> LabSftDataset {
        let encoded = try ChatJSON.encoder().encode(exportRequest)
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/datasets/from-threads",
            body: encoded
        )
        return try decodeResponse(LabSftDataset.self, from: data)
    }

    public func importDataset(
        _ importRequest: LabImportDatasetRequest
    ) async throws -> LabSftDataset {
        let encoded = try ChatJSON.encoder().encode(importRequest)
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/datasets/import",
            body: encoded
        )
        return try decodeResponse(LabSftDataset.self, from: data)
    }

    // MARK: LoRA training endpoints

    public func startLoraTraining(
        _ trainRequest: LabLoraTrainingRequest
    ) async throws -> LabLoraTrainingStartResponse {
        let encoded = try ChatJSON.encoder().encode(trainRequest)
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/training/lora",
            body: encoded
        )
        return try decodeResponse(LabLoraTrainingStartResponse.self, from: data)
    }

    // MARK: Preference pair & DPO endpoints (P4·1)

    /// DPO runs load a checkpoint and tokenize every pair before step 1.
    public static let dpoTimeout: TimeInterval = 900

    public func listPreferenceDatasets() async throws -> [LabPreferenceDataset] {
        let response: LabPreferenceDatasetListResponse = try await get("/v1/labs/preferences")
        return response.preferenceDatasets
    }

    public func capturePreferencePairs(
        _ captureRequest: LabPreferenceCaptureRequest
    ) async throws -> LabPreferenceDataset {
        let encoded = try ChatJSON.encoder().encode(captureRequest)
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/preferences",
            body: encoded
        )
        return try decodeResponse(LabPreferenceDataset.self, from: data)
    }

    public func fetchPreferenceDataset(id: String) async throws -> LabPreferenceDataset {
        try await get("/v1/labs/preferences/\(percentEncoded(id))")
    }

    public func deletePreferenceDataset(id: String) async throws -> LabPreferenceDeleteResponse {
        let (data, _) = try await request(
            method: "DELETE",
            path: "/v1/labs/preferences/\(percentEncoded(id))",
            body: nil
        )
        return try decodeResponse(LabPreferenceDeleteResponse.self, from: data)
    }

    public func startDpoTraining(
        _ trainRequest: LabDpoTrainingRequest
    ) async throws -> LabDpoTrainingStartResponse {
        let encoded = try ChatJSON.encoder().encode(trainRequest)
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/training/dpo",
            body: encoded,
            timeout: Self.dpoTimeout
        )
        return try decodeResponse(LabDpoTrainingStartResponse.self, from: data)
    }

    public func startGrpoTraining(
        _ trainRequest: LabGrpoTrainingRequest
    ) async throws -> LabGrpoTrainingStartResponse {
        let encoded = try ChatJSON.encoder().encode(trainRequest)
        let (data, _) = try await request(
            method: "POST", path: "/v1/labs/training/grpo", body: encoded,
            timeout: Self.dpoTimeout
        )
        return try decodeResponse(LabGrpoTrainingStartResponse.self, from: data)
    }

    public func listVerifiers() async throws -> LabVerifierListResponse {
        try await get("/v1/labs/verifiers")
    }

    // MARK: LoRA adapter endpoints

    public func listAdapters() async throws -> LabAdapterListResponse {
        try await get("/v1/labs/adapters")
    }

    public func activateAdapter(
        id: String,
        scale: Double = 1.0
    ) async throws -> LabAdapterActivateResponse {
        struct ActivateBody: Encodable {
            let scale: Double
        }
        let encoded = try ChatJSON.encoder().encode(ActivateBody(scale: scale))
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/adapters/\(percentEncoded(id))/activate",
            body: encoded
        )
        return try decodeResponse(LabAdapterActivateResponse.self, from: data)
    }

    public func detachAdapter() async throws -> LabAdapterDetachResponse {
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/adapters/detach",
            body: Data("{}".utf8)
        )
        return try decodeResponse(LabAdapterDetachResponse.self, from: data)
    }

    public func fuseAdapter(
        id: String,
        scale: Double? = nil,
        outputName: String? = nil,
        dequantize: Bool = false
    ) async throws -> LabAdapterFuseResponse {
        struct FuseBody: Encodable {
            let scale: Double?
            let outputName: String?
            let dequantize: Bool
        }
        let encoded = try ChatJSON.encoder().encode(
            FuseBody(scale: scale, outputName: outputName, dequantize: dequantize)
        )
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/adapters/\(percentEncoded(id))/fuse",
            body: encoded
        )
        return try decodeResponse(LabAdapterFuseResponse.self, from: data)
    }

    public func deleteAdapter(id: String) async throws -> LabAdapterDeleteResponse {
        let (data, _) = try await request(
            method: "DELETE",
            path: "/v1/labs/adapters/\(percentEncoded(id))",
            body: nil
        )
        return try decodeResponse(LabAdapterDeleteResponse.self, from: data)
    }

    // MARK: Decoder trace endpoint (P3·1)

    public func traceDecoder(
        _ traceRequest: LabDecoderTraceRequest
    ) async throws -> LabDecoderTraceResponse {
        // Plain coders: the schema/bias dictionaries must keep their exact keys.
        let encoded = try LabDecoderJSON.encoder().encode(traceRequest)
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/decoder/trace",
            body: encoded,
            timeout: 900
        )
        do {
            return try LabDecoderJSON.decoder().decode(LabDecoderTraceResponse.self, from: data)
        } catch {
            throw PipChatAPIError.decoding(String(describing: error))
        }
    }

    // MARK: White-box internals endpoints (P3·2)

    /// Generous per-request timeout: the first probe may load a checkpoint into the worker.
    public static let internalsTimeout: TimeInterval = 900

    public func tokenizeInternals(
        _ tokenizeRequest: LabInternalsTokenizeRequest
    ) async throws -> LabInternalsTokenizeResponse {
        try await postInternals(.tokenize, tokenizeRequest)
    }

    public func runLogitLens(
        _ lensRequest: LabInternalsLogitLensRequest
    ) async throws -> LabInternalsLogitLensResponse {
        try await postInternals(.logitLens, lensRequest)
    }

    public func steerActivations(
        _ steerRequest: LabInternalsSteerRequest
    ) async throws -> LabInternalsSteerResponse {
        try await postInternals(.steer, steerRequest)
    }

    public func computeSaliency(
        _ saliencyRequest: LabInternalsSaliencyRequest
    ) async throws -> LabInternalsSaliencyResponse {
        try await postInternals(.saliency, saliencyRequest)
    }

    private func postInternals<Body: Encodable, Response: Decodable>(
        _ operation: LabInternalsOperation,
        _ body: Body
    ) async throws -> Response {
        // Plain coders: steering-norm maps are keyed by layer index strings.
        let encoded = try LabDecoderJSON.encoder().encode(body)
        let (data, _) = try await request(
            method: "POST",
            path: operation.path,
            body: encoded,
            timeout: Self.internalsTimeout
        )
        do {
            return try LabDecoderJSON.decoder().decode(Response.self, from: data)
        } catch {
            throw PipChatAPIError.decoding(String(describing: error))
        }
    }

    // MARK: RAG endpoints

    public func listRagCollections() async throws -> [RagCollection] {
        let response: RagCollectionListResponse = try await get("/v1/rag/collections")
        return response.collections
    }

    public func createRagCollection(
        _ createRequest: RagCreateCollectionRequest
    ) async throws -> RagCollection {
        let encoded = try ChatJSON.encoder().encode(createRequest)
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/rag/collections",
            body: encoded
        )
        return try decodeResponse(RagCollection.self, from: data)
    }

    public func deleteRagCollection(id: String) async throws {
        _ = try await request(
            method: "DELETE",
            path: "/v1/rag/collections/\(percentEncoded(id))",
            body: nil
        )
    }

    public func indexRagCollection(
        id: String,
        request indexRequest: RagIndexRequest = RagIndexRequest()
    ) async throws -> RagIndexSummary {
        let encoded = try ChatJSON.encoder().encode(indexRequest)
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/rag/collections/\(percentEncoded(id))/index",
            body: encoded
        )
        return try decodeResponse(RagIndexSummary.self, from: data)
    }

    public func queryRag(_ queryRequest: RagQueryRequest) async throws -> RagQueryResponse {
        let encoded = try ChatJSON.encoder().encode(queryRequest)
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/rag/query",
            body: encoded
        )
        return try decodeResponse(RagQueryResponse.self, from: data)
    }


    // MARK: - Paired Compare, MLX Lessons & Profile Promotion (P4·3)

    public func startCompareRun(
        _ compareRequest: LabCompareRunRequest
    ) async throws -> LabCompareRunStartResponse {
        let encoded = try ChatJSON.encoder().encode(compareRequest)
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/compare/run",
            body: encoded
        )
        return try decodeResponse(LabCompareRunStartResponse.self, from: data)
    }

    public func listCompareEvaluations(
        split: String? = nil
    ) async throws -> LabCompareEvaluationListResponse {
        var path = "/v1/labs/compare/evaluations"
        if let split, !split.isEmpty {
            path += "?split=\(percentEncoded(split))"
        }
        return try await get(path)
    }

    public func fetchCompareEvaluation(id: String) async throws -> LabCompareEvaluationRecord {
        try await get("/v1/labs/compare/evaluations/\(percentEncoded(id))")
    }

    public func listLessons(modelId: String? = nil) async throws -> LabLessonCatalogResponse {
        var path = "/v1/labs/lessons"
        if let modelId, !modelId.isEmpty {
            path += "?model_id=\(percentEncoded(modelId))"
        }
        return try await get(path)
    }

    public func runLesson(_ lessonRequest: LabLessonRunRequest) async throws -> LabLessonRunResult {
        let encoded = try ChatJSON.encoder().encode(lessonRequest)
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/lessons/run",
            body: encoded
        )
        return try decodeResponse(LabLessonRunResult.self, from: data)
    }

    public func fetchProfiles(
        profileName: String = "active_chat"
    ) async throws -> LabProfilesResponse {
        try await get("/v1/labs/profiles?profile_name=\(percentEncoded(profileName))")
    }

    public func promoteProfile(
        _ promoteRequest: LabPromoteProfileRequest
    ) async throws -> LabPromoteProfileResponse {
        let encoded = try ChatJSON.encoder().encode(promoteRequest)
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/promote",
            body: encoded
        )
        return try decodeResponse(LabPromoteProfileResponse.self, from: data)
    }

    public func rollbackProfile(
        _ rollbackRequest: LabRollbackProfileRequest
    ) async throws -> LabRollbackProfileResponse {
        let encoded = try ChatJSON.encoder().encode(rollbackRequest)
        let (data, _) = try await request(
            method: "POST",
            path: "/v1/labs/rollback",
            body: encoded
        )
        return try decodeResponse(LabRollbackProfileResponse.self, from: data)
    }

    // MARK: - Private plumbing

    private func get<T: Decodable>(_ path: String) async throws -> T {
        let (data, _) = try await request(method: "GET", path: path, body: nil)
        return try decodeResponse(T.self, from: data)
    }

    private func decodeResponse<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        do {
            return try ChatJSON.decoder().decode(type, from: data)
        } catch {
            throw PipChatAPIError.decoding(String(describing: error))
        }
    }

    private func request(
        method: String,
        path: String,
        body: Data?,
        timeout: TimeInterval? = nil
    ) async throws -> (Data, HTTPURLResponse) {
        var urlRequest = try makeRawRequest(method: method, path: path, body: body)
        if let timeout {
            urlRequest.timeoutInterval = timeout
        }
        let (data, response) = try await session.data(for: urlRequest)
        guard let http = response as? HTTPURLResponse else {
            throw PipChatAPIError.invalidResponse
        }
        guard (200..<300).contains(http.statusCode) else {
            throw errorFor(status: http.statusCode, body: data)
        }
        return (data, http)
    }

    private func makeRawRequest(method: String, path: String, body: Data?) throws -> URLRequest {
        guard let url = URL(string: path, relativeTo: baseURL)?.absoluteURL else {
            throw PipChatAPIError.invalidResponse
        }
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.timeoutInterval = 120
        if body != nil {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        request.setValue(token, forHTTPHeaderField: "X-Pip-Token")
        request.httpBody = body
        return request
    }

    private func errorFor(status: Int, body: Data) -> PipChatAPIError {
        struct ErrorEnvelope: Decodable {
            let error: ErrorBody

            struct ErrorBody: Decodable {
                let code: String?
                let message: String?
            }
        }
        if let envelope = try? ChatJSON.decoder().decode(ErrorEnvelope.self, from: body) {
            return .http(
                status: status,
                code: envelope.error.code ?? "http_error",
                message: envelope.error.message ?? HTTPURLResponse.localizedString(
                    forStatusCode: status
                )
            )
        }
        return .http(
            status: status,
            code: "http_error",
            message: HTTPURLResponse.localizedString(forStatusCode: status)
        )
    }

    private func percentEncoded(_ component: String) -> String {
        component.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? component
    }
}
