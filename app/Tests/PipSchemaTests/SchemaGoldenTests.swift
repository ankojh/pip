import Foundation
import XCTest

@testable import PipSchema

final class SchemaGoldenTests: XCTestCase {
    private var repositoryRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // PipSchemaTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // app
            .deletingLastPathComponent() // repository root
    }

    private var goldenDirectory: URL {
        repositoryRoot.appendingPathComponent("schemas/v1/goldens", isDirectory: true)
    }

    private func loadManifest() throws -> GoldenManifest {
        let data = try Data(contentsOf: goldenDirectory.appendingPathComponent("manifest.json"))
        return try JSONDecoder().decode(GoldenManifest.self, from: data)
    }

    private func goldenData(_ file: String) throws -> Data {
        try Data(contentsOf: goldenDirectory.appendingPathComponent(file))
    }

    private func mutatedGolden(
        _ file: String,
        _ mutate: (inout [String: Any]) throws -> Void
    ) throws -> Data {
        let data = try goldenData(file)
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        try mutate(&object)
        return try JSONSerialization.data(withJSONObject: object)
    }

    func testEveryGoldenFixtureRoundTrips() throws {
        let manifest = try loadManifest()
        XCTAssertGreaterThan(manifest.fixtures.count, 0)
        for fixture in manifest.fixtures {
            let data = try goldenData(fixture.file)
            let first = try GoldenRecord.decode(model: fixture.model, data: data)
            let encoded = try first.encoded()
            let second = try GoldenRecord.decode(model: fixture.model, data: encoded)
            XCTAssertEqual(first, second, "round trip changed \(fixture.file)")
        }
    }

    func testCatalogVerifyReportsEveryFixture() throws {
        let manifest = try loadManifest()
        let count = try GoldenCatalog.verify(directory: goldenDirectory)
        XCTAssertEqual(count, manifest.fixtures.count)
    }

    func testAbsentReasonsArePreserved() throws {
        let absent = try GoldenRecord.decode(
            model: "AbsentField[str]",
            data: try goldenData("absent_field.json")
        )
        guard case .absentField(let field) = absent else {
            return XCTFail("expected an AbsentField record")
        }
        XCTAssertEqual(field.absentReason, .redactedByPolicy)
        XCTAssertEqual(field.typeHint, "str")
        XCTAssertEqual(field.fieldHint, "context.raw_text")

        let expired = try GoldenRecord.decode(
            model: "ArtifactRef",
            data: try goldenData("artifact_ref_missing.json")
        )
        guard case .artifactRef(let ref) = expired else {
            return XCTFail("expected an ArtifactRef record")
        }
        XCTAssertEqual(ref.missingReason, .expired)
        guard case .absent(let marker) = ref.storageUri else {
            return XCTFail("an expired artifact must carry an absent storage_uri")
        }
        XCTAssertEqual(marker.absentReason, .expired)

        let present = try GoldenRecord.decode(
            model: "ArtifactRef",
            data: try goldenData("artifact_ref.json")
        )
        guard case .artifactRef(let live) = present else {
            return XCTFail("expected an ArtifactRef record")
        }
        XCTAssertNil(live.missingReason)
        guard case .value(let uri) = live.storageUri else {
            return XCTFail("a live artifact must carry a storage_uri")
        }
        XCTAssertTrue(uri.hasPrefix("artifact://"))
    }

    func testMaybeAbsentRoundTripsWithoutInventingZero() throws {
        let absent = MaybeAbsent<Int>.absent(AbsentField(absentReason: .notExposed))
        let data = try JSONEncoder().encode(absent)
        let decoded = try JSONDecoder().decode(MaybeAbsent<Int>.self, from: data)
        XCTAssertEqual(decoded, absent)
        XCTAssertTrue(decoded.isAbsent)
        XCTAssertNil(decoded.resolved)

        let value = MaybeAbsent<Int>.value(0)
        let valueData = try JSONEncoder().encode(value)
        let valueDecoded = try JSONDecoder().decode(MaybeAbsent<Int>.self, from: valueData)
        XCTAssertEqual(valueDecoded.resolved, 0)
    }

    func testUnknownEnvelopeSchemaVersionIsRejected() throws {
        let data = try mutatedGolden("envelope_hello.json") { object in
            object["schema_version"] = "2.0"
        }
        XCTAssertThrowsError(try GoldenRecord.decode(model: "Envelope", data: data))
    }

    func testUnknownKeysAreRejected() throws {
        let data = try mutatedGolden("approval_grant.json") { object in
            object["smuggled_field"] = "unexpected"
        }
        XCTAssertThrowsError(try GoldenRecord.decode(model: "ApprovalGrant", data: data))
    }

    func testScreenCannotCreateAnApprovalGrant() throws {
        let data = try mutatedGolden("approval_grant.json") { object in
            object["origin_trust"] = "untrusted_screen"
        }
        XCTAssertThrowsError(try GoldenRecord.decode(model: "ApprovalGrant", data: data))
    }

    func testApprovalGrantExpiryMustFollowGrantTime() throws {
        let data = try mutatedGolden("approval_grant.json") { object in
            object["expires_at_ms"] = 1_000
        }
        XCTAssertThrowsError(try GoldenRecord.decode(model: "ApprovalGrant", data: data))
    }

    func testProviderSummaryCannotPopulateRawThinking() throws {
        let data = try mutatedGolden("reasoning_trace_provider_summarized.json") { object in
            object["raw_text"] = "leaked raw thinking"
            object["raw_token_count"] = 3
        }
        XCTAssertThrowsError(try GoldenRecord.decode(model: "ReasoningTrace", data: data))
    }

    func testReadOnlyTapCannotDeclareAMutationBudget() throws {
        let data = try mutatedGolden("hook_registration.json") { object in
            object["max_mutation_bytes"] = 1_024
        }
        XCTAssertThrowsError(try GoldenRecord.decode(model: "HookRegistration", data: data))
    }

    func testHookResultCannotGiveUpFreshRevalidation() throws {
        let data = try mutatedGolden("hook_invocation.json") { object in
            object["requires_fresh_revalidation"] = false
        }
        XCTAssertThrowsError(try GoldenRecord.decode(model: "HookInvocationRecord", data: data))
    }

    func testOutOfBoundsCoordinatesAreRejected() throws {
        let data = Data(#"{"x": 100001, "y": 0}"#.utf8)
        let point = try decodeStrict(Point.self, from: data)
        XCTAssertThrowsError(try point.validate())

        let negative = try decodeStrict(Point.self, from: Data(#"{"x": -1, "y": 0}"#.utf8))
        XCTAssertThrowsError(try negative.validate())
    }

    func testMessageCatalogueMatchesTheFrozenContract() {
        XCTAssertEqual(MessageType.allCases.count, 12)
        XCTAssertEqual(MessageType.prepareDispatch.rawValue, "prepare_dispatch")
        XCTAssertEqual(MessageType.intentStatus.rawValue, "intent_status")
        XCTAssertEqual(MaybeAbsent<String>.value("x").resolved, "x")
    }
}
