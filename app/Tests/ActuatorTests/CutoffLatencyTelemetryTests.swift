// Raw sample counts, p50/p95/max and the honest "gate not guarantee" labeling.

import XCTest
@testable import PipShell

final class CutoffLatencyTelemetryTests: XCTestCase {
    func testEmptySeriesReportInsufficientSamplesNotZero() {
        let telemetry = CutoffLatencyTelemetry()
        let report = telemetry.report(hardware: "synthetic test host")
        XCTAssertEqual(report.inhibit.sampleCount, 0)
        XCTAssertNil(report.inhibit.p50MS)
        XCTAssertNil(report.inhibit.p95MS)
        XCTAssertNil(report.inhibit.maxMS)
        XCTAssertEqual(report.inhibit.targetStatus, "insufficient_samples")
        XCTAssertFalse(report.inhibit.targetVerifiedOnHardware)
        XCTAssertTrue(report.notes.contains { $0.contains("not an OS delivery-time guarantee") })
    }

    func testIntervalsAreMeasuredSeparatelyWithRawCountsAndPercentiles() {
        let telemetry = CutoffLatencyTelemetry()
        let inhibitSamples = [4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
        for (index, sample) in inhibitSamples.enumerated() {
            telemetry.recordDetectionToInhibit(detectionMS: 1_000, inhibitMS: 1_000 + sample)
            telemetry.recordDetectionToCleanupPosted(
                detectionMS: 1_000,
                cleanupPostedMS: 1_000 + sample + 5
            )
        }
        let report = telemetry.report(hardware: "synthetic test host")
        XCTAssertEqual(report.inhibit.sampleCount, 10)
        XCTAssertEqual(report.inhibit.p50MS, 12)
        XCTAssertEqual(report.inhibit.p95MS, 22)
        XCTAssertEqual(report.inhibit.maxMS, 22)
        XCTAssertEqual(report.inhibit.targetStatus, "observed_within_target")

        XCTAssertEqual(report.cleanup.sampleCount, 10)
        XCTAssertEqual(report.cleanup.p50MS, 17)
        XCTAssertEqual(report.cleanup.p95MS, 27)
        XCTAssertEqual(report.cleanup.maxMS, 27)
        XCTAssertEqual(report.cleanup.targetStatus, "observed_within_target")
        XCTAssertFalse(report.cleanup.targetVerifiedOnHardware)
        XCTAssertEqual(report.targetMS, 100)
    }

    func testAboveTargetSamplesAreReportedHonestly() {
        let telemetry = CutoffLatencyTelemetry()
        telemetry.recordDetectionToInhibit(detectionMS: 1_000, inhibitMS: 1_180)
        let report = telemetry.report()
        XCTAssertEqual(report.inhibit.maxMS, 180)
        XCTAssertEqual(report.inhibit.targetStatus, "observed_above_target")
        XCTAssertFalse(report.inhibit.withinTarget)
    }

    func testBoundedCapacityKeepsTheMostRecentSamples() {
        let telemetry = CutoffLatencyTelemetry(capacity: 3)
        for sample in [10, 20, 30, 40, 50] {
            telemetry.recordDetectionToInhibit(detectionMS: 0, inhibitMS: sample)
        }
        let report = telemetry.report()
        XCTAssertEqual(report.inhibit.sampleCount, 3)
        XCTAssertEqual(report.inhibit.maxMS, 50)
    }

    func testResetClearsBothSeries() {
        let telemetry = CutoffLatencyTelemetry()
        telemetry.recordDetectionToInhibit(detectionMS: 0, inhibitMS: 12)
        telemetry.recordDetectionToCleanupPosted(detectionMS: 0, cleanupPostedMS: 20)
        telemetry.reset()
        let report = telemetry.report()
        XCTAssertEqual(report.inhibit.sampleCount, 0)
        XCTAssertEqual(report.cleanup.sampleCount, 0)
    }
}
