// Native Stop/Take Over cutoff telemetry (PLAN §10 measured contract).
//
// Two intervals are measured separately and honestly:
//
//   detection → inhibit           (the atomic latch is set)
//   detection → cleanup_release   (held modifier/button releases are posted)
//
// The PLAN §10 target is `<= 100 ms maximum observed` for each interval in the
// declared fault suite. This type only *measures and reports*; it never turns a
// synthetic sample into a hardware guarantee. A report is labelled with the host it
// was measured on and states that the target remains a gate to verify on macOS.

import Foundation

public struct CutoffLatencySummary: Codable, Equatable, Sendable {
    public let sampleCount: Int
    public let p50MS: Int?
    public let p95MS: Int?
    public let maxMS: Int?
    public let targetMS: Int
    public let targetStatus: String
    public let targetVerifiedOnHardware: Bool

    public var withinTarget: Bool {
        guard let maxMS else { return false }
        return maxMS <= targetMS
    }
}

public struct CutoffLatencyReport: Codable, Equatable, Sendable {
    public let targetMS: Int
    public let hardware: String
    public let inhibit: CutoffLatencySummary
    public let cleanup: CutoffLatencySummary
    public let notes: [String]
}

public final class CutoffLatencyTelemetry {
    /// PLAN §10 initial release target, not an OS delivery-time guarantee.
    public static let declaredTargetMS = 100
    public static let defaultCapacity = 512

    private let lock = NSLock()
    private let capacity: Int
    private var inhibitSamples: [Int] = []
    private var cleanupSamples: [Int] = []

    public init(capacity: Int = CutoffLatencyTelemetry.defaultCapacity) {
        self.capacity = max(1, capacity)
    }

    public func recordDetectionToInhibit(detectionMS: Int, inhibitMS: Int) {
        let sample = max(0, inhibitMS - detectionMS)
        lock.lock()
        defer { lock.unlock() }
        inhibitSamples.append(sample)
        if inhibitSamples.count > capacity {
            inhibitSamples.removeFirst(inhibitSamples.count - capacity)
        }
    }

    public func recordDetectionToCleanupPosted(detectionMS: Int, cleanupPostedMS: Int) {
        let sample = max(0, cleanupPostedMS - detectionMS)
        lock.lock()
        defer { lock.unlock() }
        cleanupSamples.append(sample)
        if cleanupSamples.count > capacity {
            cleanupSamples.removeFirst(cleanupSamples.count - capacity)
        }
    }

    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        inhibitSamples.removeAll(keepingCapacity: false)
        cleanupSamples.removeAll(keepingCapacity: false)
    }

    /// Raw counts plus nearest-rank p50/p95/max. Empty series report nil percentiles
    /// and status `insufficient_samples` rather than a flattering zero.
    public func report(
        hardware: String = "unverified (macOS hardware not available on linux-x64)",
        targetMS: Int = CutoffLatencyTelemetry.declaredTargetMS
    ) -> CutoffLatencyReport {
        lock.lock()
        defer { lock.unlock() }
        let inhibit = summary(samples: inhibitSamples, targetMS: targetMS)
        let cleanup = summary(samples: cleanupSamples, targetMS: targetMS)
        return CutoffLatencyReport(
            targetMS: targetMS,
            hardware: hardware,
            inhibit: inhibit,
            cleanup: cleanup,
            notes: [
                "target is a measured release gate, not an OS delivery-time guarantee",
                "synthetic samples do not prove native macOS cutoff behavior",
                "raw sample counts, p50, p95 and max are reported separately for each interval"
            ]
        )
    }

    private func summary(samples: [Int], targetMS: Int) -> CutoffLatencySummary {
        guard !samples.isEmpty else {
            return CutoffLatencySummary(
                sampleCount: 0,
                p50MS: nil,
                p95MS: nil,
                maxMS: nil,
                targetMS: targetMS,
                targetStatus: "insufficient_samples",
                targetVerifiedOnHardware: false
            )
        }
        let sorted = samples.sorted()
        let maxValue = sorted[sorted.count - 1]
        return CutoffLatencySummary(
            sampleCount: sorted.count,
            p50MS: percentile(sorted, fraction: 0.50),
            p95MS: percentile(sorted, fraction: 0.95),
            maxMS: maxValue,
            targetMS: targetMS,
            targetStatus: maxValue <= targetMS ? "observed_within_target" : "observed_above_target",
            targetVerifiedOnHardware: false
        )
    }

    /// Nearest-rank percentile (1-based rank, clamped into the array).
    private func percentile(_ sorted: [Int], fraction: Double) -> Int {
        let rank = Int((fraction * Double(sorted.count)).rounded(.up))
        let index = min(max(rank - 1, 0), sorted.count - 1)
        return sorted[index]
    }
}
