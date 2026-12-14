// Read-only adapter for M0·3's replay fixture (`EventReader` / `ReplayFrame` JSON).
//
// `tests/store/goldens/replay_fixture.json` is the producer golden. This file is the
// Swift consumer: it decodes the same snake_case keys and drives the read-only
// practice path without any capture, model call, permission or desktop effect.
//
// Honesty rules:
// * a frame with an artifact names the artifact; a frame without one must carry an
//   explicit `absent_reason` (pruned, redacted_by_policy, not_exposed,
//   missing_artifact) — never a silent empty image;
// * declared counts must equal the arrays actually present;
// * the fixture contains one frame per step, so the after-capture is shown as
//   unavailable instead of reusing the before image.

import Foundation
import PipSchema

public enum ReplayFeedError: Error, Equatable, CustomStringConvertible {
    case malformedJSON(String)
    case unsupportedFixtureVersion(String)
    case inconsistentCounts(field: String, declared: Int, actual: Int)
    case frameMissingEvidence(stepId: String)
    case frameHasArtifactAndAbsence(stepId: String)
    case frameNamesUnknownStep(stepId: String)

    public var description: String {
        switch self {
        case .malformedJSON(let detail):
            return "replay fixture is not valid JSON: \(detail)"
        case .unsupportedFixtureVersion(let version):
            return "unsupported replay fixture_version \(version)"
        case .inconsistentCounts(let field, let declared, let actual):
            return "replay fixture counts.\(field) declares \(declared) but contains \(actual)"
        case .frameMissingEvidence(let stepId):
            return "replay frame for \(stepId) has neither an artifact nor an absent_reason"
        case .frameHasArtifactAndAbsence(let stepId):
            return "replay frame for \(stepId) carries both an artifact and an absent_reason"
        case .frameNamesUnknownStep(let stepId):
            return "replay frame names step \(stepId), which is not in the fixture"
        }
    }
}

// MARK: - Wire records

public struct PipReplayFixture: Decodable, Equatable {
    public let fixtureVersion: String
    public let run: PipReplayRunRecord
    public let steps: [PipReplayStepRecord]
    public let events: [PipReplayEventRecord]
    public let frames: [PipReplayFrameRecord]
    public let unresolvedIntents: [PipReplayUnresolvedIntentRecord]
    public let counts: PipReplayCounts

    enum CodingKeys: String, CodingKey {
        case fixtureVersion = "fixture_version"
        case run
        case steps
        case events
        case frames
        case unresolvedIntents = "unresolved_intents"
        case counts
    }
}

public struct PipReplayRunRecord: Decodable, Equatable {
    public let runId: String
    public let mode: String
    public let recordingDepth: PipRecordingDepth
    public let terminalStatus: String
    public let parentRunId: String?
    public let parentStepId: String?
    public let createdAtMS: Int
    public let updatedAtMS: Int

    enum CodingKeys: String, CodingKey {
        case runId = "run_id"
        case mode
        case recordingDepth = "recording_depth"
        case terminalStatus = "terminal_status"
        case parentRunId = "parent_run_id"
        case parentStepId = "parent_step_id"
        case createdAtMS = "created_at_ms"
        case updatedAtMS = "updated_at_ms"
    }
}

public struct PipReplayStepRecord: Decodable, Equatable {
    public let stepId: String
    public let stepIndex: Int
    public let generation: Int
    public let state: String
    public let observationId: String?
    public let proposalId: String?
    public let dispatchId: String?
    public let intentAvailable: Bool
    public let outcomeAvailable: Bool
    public let unresolved: Bool
    public let intentRedacted: Bool
    public let outcomeVerdict: OutcomeVerdict?

    enum CodingKeys: String, CodingKey {
        case stepId = "step_id"
        case stepIndex = "step_index"
        case generation
        case state
        case observationId = "observation_id"
        case proposalId = "proposal_id"
        case dispatchId = "dispatch_id"
        case intentAvailable = "intent_available"
        case outcomeAvailable = "outcome_available"
        case unresolved
        case intentRedacted = "intent_redacted"
        case outcomeVerdict = "outcome_verdict"
    }
}

public struct PipReplayEventRecord: Decodable, Equatable {
    public let seq: Int
    public let eventType: EventType
    public let stepId: String?
    public let generation: Int

    enum CodingKeys: String, CodingKey {
        case seq
        case eventType = "event_type"
        case stepId = "step_id"
        case generation
    }
}

public struct PipReplayFrameRecord: Decodable, Equatable {
    public let stepId: String
    public let observationId: String?
    public let observationHash: String?
    public let eventSeq: Int?
    public let capturedAtMonotonicMS: Int?
    public let artifact: PipReplayArtifactRecord?
    public let absentReason: AbsentReason?
    public let detail: String

    enum CodingKeys: String, CodingKey {
        case stepId = "step_id"
        case observationId = "observation_id"
        case observationHash = "observation_hash"
        case eventSeq = "event_seq"
        case capturedAtMonotonicMS = "captured_at_monotonic_ms"
        case artifact
        case absentReason = "absent_reason"
        case detail
    }
}

public struct PipReplayArtifactRecord: Decodable, Equatable {
    public let artifactId: String
    public let sha256: String
    public let sizeBytes: Int
    public let mediaType: String

    enum CodingKeys: String, CodingKey {
        case artifactId = "artifact_id"
        case sha256
        case sizeBytes = "size_bytes"
        case mediaType = "media_type"
    }
}

public struct PipReplayUnresolvedIntentRecord: Decodable, Equatable {
    public let intentId: String
    public let dispatchId: String
    public let stepId: String
    public let generation: Int
    public let actionType: ActionType?
    public let redacted: Bool
    public let absentReason: AbsentReason?

    enum CodingKeys: String, CodingKey {
        case intentId = "intent_id"
        case dispatchId = "dispatch_id"
        case stepId = "step_id"
        case generation
        case actionType = "action_type"
        case redacted
        case absentReason = "absent_reason"
    }
}

public struct PipReplayCounts: Decodable, Equatable {
    public let steps: Int
    public let events: Int
    public let frames: Int
    public let framesAbsent: Int
    public let unresolvedIntents: Int

    enum CodingKeys: String, CodingKey {
        case steps
        case events
        case frames
        case framesAbsent = "frames_absent"
        case unresolvedIntents = "unresolved_intents"
    }
}

// MARK: - Snapshot for the shell

public struct PipReplaySnapshot: Equatable {
    public let runId: String
    public let mode: String
    public let recordingDepth: PipRecordingDepth
    public let terminalStatus: String
    public let steps: [L2StepPresentation]
    public let frameCount: Int
    public let absentFrameCount: Int
    public let eventCount: Int
    public let unresolvedIntentCount: Int

    public init(
        runId: String,
        mode: String,
        recordingDepth: PipRecordingDepth,
        terminalStatus: String,
        steps: [L2StepPresentation],
        frameCount: Int,
        absentFrameCount: Int,
        eventCount: Int,
        unresolvedIntentCount: Int
    ) {
        self.runId = runId
        self.mode = mode
        self.recordingDepth = recordingDepth
        self.terminalStatus = terminalStatus
        self.steps = steps
        self.frameCount = frameCount
        self.absentFrameCount = absentFrameCount
        self.eventCount = eventCount
        self.unresolvedIntentCount = unresolvedIntentCount
    }
}

// MARK: - Adapter

public enum ReplayFeedAdapter {
    public static let supportedFixtureVersion = "1.0"
    public static let fixtureFileName = "replay_fixture.json"

    public static func decode(_ data: Data) throws -> PipReplayFixture {
        let fixture: PipReplayFixture
        do {
            fixture = try JSONDecoder().decode(PipReplayFixture.self, from: data)
        } catch {
            throw ReplayFeedError.malformedJSON(String(describing: error))
        }
        try validate(fixture)
        return fixture
    }

    public static func load(contentsOf url: URL) throws -> PipReplayFixture {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw ReplayFeedError.malformedJSON("cannot read \(url.lastPathComponent): \(error)")
        }
        return try decode(data)
    }

    /// Decode the committed M0·3 golden relative to the calling file.
    public static func loadGolden(relativeTo filePath: String) throws -> PipReplayFixture {
        let repositoryRoot = URL(fileURLWithPath: filePath)
            .deletingLastPathComponent() // PipAppTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // app
            .deletingLastPathComponent() // repository root
        let url = repositoryRoot
            .appendingPathComponent("tests")
            .appendingPathComponent("store")
            .appendingPathComponent("goldens")
            .appendingPathComponent(fixtureFileName)
        return try load(contentsOf: url)
    }

    public static func validate(_ fixture: PipReplayFixture) throws {
        guard fixture.fixtureVersion == supportedFixtureVersion else {
            throw ReplayFeedError.unsupportedFixtureVersion(fixture.fixtureVersion)
        }
        try requireCount(
            "steps", declared: fixture.counts.steps, actual: fixture.steps.count
        )
        try requireCount(
            "events", declared: fixture.counts.events, actual: fixture.events.count
        )
        try requireCount(
            "frames", declared: fixture.counts.frames, actual: fixture.frames.count
        )
        let absent = fixture.frames.filter { $0.artifact == nil }.count
        try requireCount(
            "frames_absent", declared: fixture.counts.framesAbsent, actual: absent
        )
        try requireCount(
            "unresolved_intents",
            declared: fixture.counts.unresolvedIntents,
            actual: fixture.unresolvedIntents.count
        )
        let stepIds = Set(fixture.steps.map(\.stepId))
        for frame in fixture.frames {
            guard stepIds.contains(frame.stepId) else {
                throw ReplayFeedError.frameNamesUnknownStep(stepId: frame.stepId)
            }
            if frame.artifact == nil && frame.absentReason == nil {
                throw ReplayFeedError.frameMissingEvidence(stepId: frame.stepId)
            }
            if frame.artifact != nil && frame.absentReason != nil {
                throw ReplayFeedError.frameHasArtifactAndAbsence(stepId: frame.stepId)
            }
        }
        // Event ordering is part of the producer contract: strict per-run seq order.
        let sequences = fixture.events.map(\.seq)
        if sequences != sequences.sorted() || Set(sequences).count != sequences.count {
            throw ReplayFeedError.malformedJSON("event seq values are not strictly ordered")
        }
        let unsortedSteps = fixture.steps.map(\.stepIndex)
        if unsortedSteps != unsortedSteps.sorted() {
            throw ReplayFeedError.malformedJSON("step_index values are not ordered")
        }
    }

    public static func snapshot(from fixture: PipReplayFixture) throws -> PipReplaySnapshot {
        try validate(fixture)
        var framesByStep: [String: PipReplayFrameRecord] = [:]
        for frame in fixture.frames {
            framesByStep[frame.stepId] = frame
        }
        let presentations = fixture.steps
            .sorted { $0.stepIndex < $1.stepIndex }
            .map { step -> L2StepPresentation in
                let frame = framesByStep[step.stepId]
                let before = evidenceState(for: frame)
                let note: String
                if step.outcomeAvailable {
                    note = "Verdict comes from the replay fixture; verifier signals are not "
                        + "part of this file. The after-capture is not included either."
                } else {
                    note = "Replay fixture retains one observation frame per step. The "
                        + "after-capture is not included."
                }
                return L2StepPresentation(
                    stepId: step.stepId,
                    index: step.stepIndex,
                    state: step.state,
                    actionSummary: actionSummary(for: step),
                    verdict: step.outcomeVerdict,
                    generation: step.generation,
                    before: before,
                    after: .unavailable(.notExposed),
                    unavailableNote: note
                )
            }
        return PipReplaySnapshot(
            runId: fixture.run.runId,
            mode: fixture.run.mode,
            recordingDepth: fixture.run.recordingDepth,
            terminalStatus: fixture.run.terminalStatus,
            steps: presentations,
            frameCount: fixture.frames.count,
            absentFrameCount: fixture.counts.framesAbsent,
            eventCount: fixture.events.count,
            unresolvedIntentCount: fixture.unresolvedIntents.count
        )
    }

    private static func evidenceState(for frame: PipReplayFrameRecord?) -> L2EvidenceState {
        guard let frame else { return .unavailable(.notApplicable) }
        if let artifact = frame.artifact {
            return .retained(artifactId: artifact.artifactId, sha256: artifact.sha256)
        }
        return .unavailable(frame.absentReason ?? .notExposed)
    }

    private static func actionSummary(for step: PipReplayStepRecord) -> String {
        if let proposalId = step.proposalId {
            return "Proposal \(proposalId)"
        }
        if step.intentAvailable {
            return "Action intent retained"
        }
        return "Action summary not retained"
    }

    private static func requireCount(_ field: String, declared: Int, actual: Int) throws {
        guard declared == actual else {
            throw ReplayFeedError.inconsistentCounts(
                field: field,
                declared: declared,
                actual: actual
            )
        }
    }
}
