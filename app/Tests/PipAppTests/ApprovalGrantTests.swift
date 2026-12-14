import XCTest
import PipSchema
@testable import PipShell

final class ApprovalGrantTests: XCTestCase {
    func testApprovalGrantBindsTargetPayloadAndIdentity() throws {
        let presentation = try PipTestSupport.approvalPresentation()
        let grant = try presentation.mintGrant(nowMS: 2_000, grantId: "grant_test_1")

        XCTAssertEqual(grant.grantId, "grant_test_1")
        XCTAssertEqual(grant.proposalId, presentation.proposalId)
        XCTAssertEqual(grant.observationId, presentation.observationId)
        XCTAssertEqual(grant.observationHash, presentation.observationHash)
        XCTAssertEqual(grant.sessionId, presentation.sessionId)
        XCTAssertEqual(grant.generation, presentation.generation)
        XCTAssertEqual(grant.boundTargetHash, presentation.boundTargetHash)
        XCTAssertEqual(grant.boundPayloadHash, presentation.boundPayloadHash)
        XCTAssertEqual(grant.dispatchId, presentation.dispatchId)
        XCTAssertEqual(grant.scope, "single_dispatch")
        XCTAssertEqual(grant.originTrust, .user)
        XCTAssertEqual(grant.origin, "native_shell_confirm")
        XCTAssertEqual(
            grant.displayedContentFingerprint,
            presentation.displayedContentFingerprint
        )
        XCTAssertTrue(PipShellReducer.matches(grant: grant, presentation: presentation))
        XCTAssertNoThrow(try grant.validate())
    }

    func testApprovalGrantCannotBeMintedFromAllowOrDeny() throws {
        let allow = try PipTestSupport.approvalPresentation(verdict: .allow)
        XCTAssertThrowsError(try allow.mintGrant(nowMS: 2_000, grantId: "grant_allow")) {
            XCTAssertEqual($0 as? ApprovalGrantMintingError, .policyDidNotAsk)
        }
        let deny = try PipTestSupport.approvalPresentation(verdict: .deny)
        XCTAssertThrowsError(try deny.mintGrant(nowMS: 2_000, grantId: "grant_deny")) {
            XCTAssertEqual($0 as? ApprovalGrantMintingError, .policyDidNotAsk)
        }
    }

    func testChangingTheDisplayedPayloadChangesTheFingerprintAndInvalidatesTheGrant() throws {
        let original = try PipTestSupport.approvalPresentation()
        let changed = try PipTestSupport.approvalPresentation(
            payload: "Subject: Weekly status\n\nHello Alice, the report is attached. — edited"
        )
        XCTAssertNotEqual(original.displayedContentFingerprint, changed.displayedContentFingerprint)

        let grant = try original.mintGrant(nowMS: 2_000, grantId: "grant_test_1")
        XCTAssertFalse(PipShellReducer.matches(grant: grant, presentation: changed))
    }

    func testChangingTheBoundTargetHashInvalidatesTheGrant() throws {
        let original = try PipTestSupport.approvalPresentation()
        let changed = try PipTestSupport.approvalPresentation(
            targetHash: PipTestSupport.repeatedHex("d")
        )
        let grant = try original.mintGrant(nowMS: 2_000, grantId: "grant_test_1")
        XCTAssertFalse(PipShellReducer.matches(grant: grant, presentation: changed))
    }

    func testExpiredOrPrematureApprovalIsRejected() throws {
        let presentation = try PipTestSupport.approvalPresentation(
            grantedAtMS: 1_000,
            expiresAtMS: 2_000
        )
        XCTAssertThrowsError(try presentation.mintGrant(nowMS: 2_000, grantId: "grant_late")) {
            XCTAssertEqual(
                $0 as? ApprovalGrantMintingError,
                .expired(nowMS: 2_000, expiresAtMS: 2_000)
            )
        }
        XCTAssertThrowsError(try presentation.mintGrant(nowMS: 900, grantId: "grant_early"))
    }

    func testApprovalDecisionCarriesTheGrantInsteadOfABoolean() throws {
        let presentation = try PipTestSupport.approvalPresentation()
        let decision = try ApprovalGrantMinter.allowOnce(
            presentation,
            nowMS: 2_000,
            grantId: "grant_decision"
        )
        guard case .allowOnce(let grant) = decision else {
            return XCTFail("allowOnce must carry an ApprovalGrant")
        }
        XCTAssertEqual(grant.grantId, "grant_decision")
        XCTAssertNotNil(decision.grant)
        let denied = ApprovalGrantMinter.deny(reason: "user said no")
        XCTAssertNil(denied.grant)
        if case .deny(let reason) = denied {
            XCTAssertEqual(reason, "user said no")
        } else {
            XCTFail("deny must carry its reason")
        }
    }

    func testEveryIdentityFieldMustBeBound() throws {
        XCTAssertThrowsError(
            try ApprovalPresentation(
                proposalId: "",
                observationId: "obs",
                observationHash: PipTestSupport.repeatedHex("a"),
                sessionId: "ses",
                generation: 0,
                dispatchId: "dsp",
                boundTargetHash: PipTestSupport.repeatedHex("b"),
                boundPayloadHash: PipTestSupport.repeatedHex("c"),
                destination: "Mail",
                payload: "Hello",
                safeDetail: nil,
                ruleId: "rule",
                ruleSummary: "summary",
                policyVersion: "v1",
                policyVerdict: .ask,
                grantedAtMS: 1,
                expiresAtMS: 2
            )
        )
        XCTAssertThrowsError(
            try ApprovalPresentation(
                proposalId: "prop",
                observationId: "obs",
                observationHash: "not-a-hash",
                sessionId: "ses",
                generation: 0,
                dispatchId: "dsp",
                boundTargetHash: PipTestSupport.repeatedHex("b"),
                boundPayloadHash: PipTestSupport.repeatedHex("c"),
                destination: "Mail",
                payload: "Hello",
                safeDetail: nil,
                ruleId: "rule",
                ruleSummary: "summary",
                policyVersion: "v1",
                policyVerdict: .ask,
                grantedAtMS: 1,
                expiresAtMS: 2
            )
        )
    }
}
