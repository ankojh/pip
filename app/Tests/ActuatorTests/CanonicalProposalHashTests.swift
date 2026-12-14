// Native canonical target/payload hashing must reproduce the Python binding byte for
// byte. Expected JSON and SHA-256 values below were computed independently with the
// engine's `payload_sha256` on the same invented fixtures.

import XCTest
import PipSchema
@testable import PipShell

final class CanonicalProposalHashTests: XCTestCase {
    private func target(_ wire: [String: JSONValue]) throws -> ProposalTarget {
        let data = try JSONEncoder().encode(JSONValue.object(wire))
        return try JSONDecoder().decode(ProposalTarget.self, from: data)
    }

    private func payload(_ wire: [String: JSONValue]) throws -> ActionPayload {
        let data = try JSONEncoder().encode(JSONValue.object(wire))
        return try JSONDecoder().decode(ActionPayload.self, from: data)
    }

    func testNullTargetAndPayloadUseTheCanonicalJsonNullHash() throws {
        XCTAssertEqual(
            try CanonicalProposalHash.targetHash(nil),
            "74234e98afe7498fb5daf1f36ac2d78acc339464f950703b8c019892f982b90b"
        )
        XCTAssertEqual(
            try CanonicalProposalHash.payloadHash(nil),
            "74234e98afe7498fb5daf1f36ac2d78acc339464f950703b8c019892f982b90b"
        )
    }

    func testCoordinatesTargetMatchesThePythonCanonicalBytesAndHash() throws {
        let model = try target(ActuatorHarness.desktopPointTarget())
        XCTAssertEqual(
            try CanonicalProposalHash.canonicalTargetJSON(model),
            #"{"coordinates":{"display_bounds":{"height":982.0,"width":1512.0,"x":0.0,"y":0.0},"display_id":"disp_m3_main","point":{"x":420.0,"y":318.0},"space":"desktop_points"},"element_ref":null,"region":null}"#
        )
    }

    func testRegionTargetMatchesThePythonHash() throws {
        let model = try target(
            ActuatorHarness.regionTarget(x: 100, y: 200, width: 40, height: 20)
        )
        XCTAssertEqual(
            try CanonicalProposalHash.targetHash(model),
            "5e747fe3dab70bbcfe759cc9018c67f659d18831af0f45b89973b246b278a828"
        )
    }

    func testElementTargetMatchesThePythonHash() throws {
        let model = try target([
            "coordinates": .null,
            "region": .null,
            "element_ref": .object([
                "ref_type": .string("ax"),
                "identifier": .string("AXTextField[2]"),
                "bounds": .object([
                    "x": .double(420),
                    "y": .double(300),
                    "width": .double(280),
                    "height": .double(28)
                ]),
                "role": .string("AXTextField")
            ])
        ])
        XCTAssertEqual(
            try CanonicalProposalHash.canonicalTargetJSON(model),
            #"{"coordinates":null,"element_ref":{"bounds":{"height":28.0,"width":280.0,"x":420.0,"y":300.0},"identifier":"AXTextField[2]","ref_type":"ax","role":"AXTextField"},"region":null}"#
        )
        XCTAssertEqual(
            try CanonicalProposalHash.targetHash(model),
            "a4bfc671319140fa02b9e7e72d61a0c9cfc29507031b091eea6a2c6e46a0b70a"
        )
    }

    func testKeyPayloadMatchesThePythonHash() throws {
        let model = try payload(ActuatorHarness.keysPayload(["cmd", "shift", "t"]))
        XCTAssertEqual(
            try CanonicalProposalHash.payloadHash(model),
            "f3dc6f02d7baf2a5203c9a34b9829c7b9294ebec4a7a804331d62c72100d8c38"
        )
    }

    func testScrollPayloadMatchesThePythonHash() throws {
        let model = try payload(ActuatorHarness.scrollPayload(dx: 0, dy: -120))
        XCTAssertEqual(
            try CanonicalProposalHash.payloadHash(model),
            "d042d3e3003aede29f11ed28b7b81e07d6a9032b79381046256f42c3df59f0ad"
        )
    }

    func testUnicodeAndEscapedTextMatchesThePythonHash() throws {
        let text = "line one\nline \"two\" \\ ünïcode"
        let model = try payload(ActuatorHarness.textPayload(text))
        XCTAssertEqual(
            try CanonicalProposalHash.canonicalPayloadJSON(model),
            #"{"duration_ms":{"absent_reason":"not_applicable","field_hint":null,"type_hint":null},"keys":null,"scroll_dx":{"absent_reason":"not_applicable","field_hint":null,"type_hint":null},"scroll_dy":{"absent_reason":"not_applicable","field_hint":null,"type_hint":null},"text":"line one\nline \"two\" \\ ünïcode"}"#
        )
        XCTAssertEqual(
            try CanonicalProposalHash.payloadHash(model),
            "7a4ccd2102afabc2c8d7d862103edb693f23cb8b0bf8c2406431f1158771759c"
        )
    }

    func testChangingATargetChangesTheNativeHash() throws {
        let first = try target(ActuatorHarness.desktopPointTarget(x: 420))
        let second = try target(ActuatorHarness.desktopPointTarget(x: 421))
        XCTAssertNotEqual(
            try CanonicalProposalHash.targetHash(first),
            try CanonicalProposalHash.targetHash(second)
        )
    }
}
