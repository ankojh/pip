import Foundation
import XCTest
import PipSchema
@testable import PipShell

final class ReplayFeedAdapterTests: XCTestCase {
    func testReplayFeedDecodesM03Fixture() throws {
        let fixture = try ReplayFeedAdapter.loadGolden(relativeTo: #filePath)
        XCTAssertEqual(fixture.fixtureVersion, "1.0")
        XCTAssertEqual(fixture.run.runId, "run_golden")
        XCTAssertEqual(fixture.run.mode, "step")
        XCTAssertEqual(fixture.run.recordingDepth, .minimal)
        XCTAssertEqual(fixture.run.terminalStatus, "running")
        XCTAssertEqual(fixture.counts.steps, 1)
        XCTAssertEqual(fixture.counts.events, 4)
        XCTAssertEqual(fixture.counts.frames, 1)
        XCTAssertEqual(fixture.counts.framesAbsent, 1)
        XCTAssertEqual(fixture.counts.unresolvedIntents, 0)
        XCTAssertEqual(fixture.steps.first?.stepId, "step_golden")
        XCTAssertEqual(fixture.steps.first?.proposalId, "prop_mock_000")
        XCTAssertEqual(fixture.steps.first?.outcomeVerdict, .confirmed)
        XCTAssertEqual(fixture.events.map(\.seq), [0, 1, 2, 3])
        XCTAssertEqual(fixture.events.first?.eventType, .runStarted)
    }

    func testPrunedFrameDecodesAsExplicitUnavailableEvidenceWithoutArtifact() throws {
        let fixture = try ReplayFeedAdapter.loadGolden(relativeTo: #filePath)
        let frame = try XCTUnwrap(fixture.frames.first)
        XCTAssertEqual(frame.stepId, "step_golden")
        XCTAssertNil(frame.artifact)
        XCTAssertEqual(frame.absentReason, .pruned)
        XCTAssertEqual(frame.eventSeq, 1)
        XCTAssertEqual(frame.capturedAtMonotonicMS, 1_234)
        XCTAssertTrue(frame.detail.contains("discarded"))
    }

    func testSnapshotNeverInventsPixelsForAPrunedStep() throws {
        let fixture = try ReplayFeedAdapter.loadGolden(relativeTo: #filePath)
        let snapshot = try ReplayFeedAdapter.snapshot(from: fixture)
        XCTAssertEqual(snapshot.runId, "run_golden")
        XCTAssertEqual(snapshot.steps.count, 1)
        let step = try XCTUnwrap(snapshot.steps.first)
        guard case .unavailable(let reason) = step.before else {
            return XCTFail("a pruned frame must not become a retained artifact")
        }
        XCTAssertEqual(reason, .pruned)
        XCTAssertFalse(step.after.isRetained)
        XCTAssertTrue(
            L2EvidenceCopy.explanation(for: .pruned).detail.contains("cannot be recovered")
        )
        XCTAssertFalse(L2EvidenceCopy.explanation(for: .pruned).impliesRecoverable)
    }

    func testRetainedArtifactFrameIsShownAsEvidenceInsteadOfAbsence() throws {
        let hash = PipTestSupport.repeatedHex("e")
        var mutated = try goldenJSON()
        mutated = mutated.replacingOccurrences(
            of: "\"frames_absent\": 1",
            with: "\"frames_absent\": 0"
        )
        mutated = mutated.replacingOccurrences(
            of: "\"absent_reason\": \"pruned\"",
            with: "\"absent_reason\": null"
        )
        mutated = mutated.replacingOccurrences(
            of: "\"artifact\": null",
            with: "\"artifact\": {\"artifact_id\": \"art_golden\", \"sha256\": \"\(hash)\", "
                + "\"size_bytes\": 128, \"media_type\": \"image/png\"}"
        )
        let fixture = try ReplayFeedAdapter.decode(Data(mutated.utf8))
        let snapshot = try ReplayFeedAdapter.snapshot(from: fixture)
        guard case .retained(let artifactId, let sha256) = snapshot.steps[0].before else {
            return XCTFail("a retained frame must stay a retained artifact")
        }
        XCTAssertEqual(artifactId, "art_golden")
        XCTAssertEqual(sha256, hash)
        XCTAssertEqual(snapshot.absentFrameCount, 0)
    }

    func testInconsistentDeclaredCountsAreRejected() throws {
        let original = try goldenJSON()
        let mutated = original.replacingOccurrences(
            of: "\"frames\": 1",
            with: "\"frames\": 2"
        )
        XCTAssertNotEqual(original, mutated)
        XCTAssertThrowsError(try ReplayFeedAdapter.decode(Data(mutated.utf8))) { error in
            guard
                let feedError = error as? ReplayFeedError,
                case .inconsistentCounts(let field, let declared, let actual) = feedError
            else {
                return XCTFail("unexpected error \(error)")
            }
            XCTAssertEqual(field, "frames")
            XCTAssertEqual(declared, 2)
            XCTAssertEqual(actual, 1)
        }
    }

    func testFrameWithoutArtifactOrAbsenceReasonIsRejected() throws {
        let original = try goldenJSON()
        let mutated = original.replacingOccurrences(
            of: "\"absent_reason\": \"pruned\"",
            with: "\"absent_reason\": null"
        )
        XCTAssertNotEqual(original, mutated)
        XCTAssertThrowsError(try ReplayFeedAdapter.decode(Data(mutated.utf8))) { error in
            XCTAssertEqual(error as? ReplayFeedError, .frameMissingEvidence(stepId: "step_golden"))
        }
    }

    func testUnknownFixtureVersionIsRejected() throws {
        let original = try goldenJSON()
        let mutated = original.replacingOccurrences(
            of: "\"fixture_version\": \"1.0\"",
            with: "\"fixture_version\": \"2.0\""
        )
        XCTAssertThrowsError(try ReplayFeedAdapter.decode(Data(mutated.utf8))) { error in
            XCTAssertEqual(error as? ReplayFeedError, .unsupportedFixtureVersion("2.0"))
        }
    }

    private func goldenJSON() throws -> String {
        let url = repositoryRoot()
            .appendingPathComponent("tests")
            .appendingPathComponent("store")
            .appendingPathComponent("goldens")
            .appendingPathComponent(ReplayFeedAdapter.fixtureFileName)
        return try String(contentsOf: url, encoding: .utf8)
    }

    private func repositoryRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }
}
