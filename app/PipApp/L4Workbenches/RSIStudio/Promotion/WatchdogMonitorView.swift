// Post-promotion live watchdog monitor (M9·2).
//
// Surfaces the predeclared measurement window, minimum sample count, baseline
// metric, failure/Take-Over trigger threshold, small-sample inconclusive result,
// append-only auto-revert timeline and CAS conflict-review banner. The watchdog
// only reverts backwards along lineage, never promotes forward, and never
// clobbers a newer external profile update.

import SwiftUI

public enum RSIWatchdogOutcomeKind: String, CaseIterable, Sendable {
    case healthy
    case inconclusive
    case autoReverted = "auto_reverted"
    case conflictReviewRequired = "conflict_review_required"

    public var label: String {
        switch self {
        case .healthy: return "Healthy"
        case .inconclusive: return "Inconclusive (insufficient samples)"
        case .autoReverted: return "Auto-reverted backwards along lineage"
        case .conflictReviewRequired: return "CONFLICT_REVIEW_REQUIRED · human review"
        }
    }

    public var isInconclusive: Bool {
        self == .inconclusive
    }

    public var requiresHumanReview: Bool {
        self == .conflictReviewRequired
    }
}

public enum RSIWatchdogDirectionKind: String, CaseIterable, Sendable {
    case below
    case above

    public var label: String {
        switch self {
        case .below: return "below"
        case .above: return "above"
        }
    }
}

public struct RSIWatchdogTimelineEntry: Identifiable, Equatable, Sendable {
    public let id: String
    public let eventID: String
    public let timestampLabel: String
    public let outcome: RSIWatchdogOutcomeKind
    public let samples: Int
    public let metricValue: Double?
    public let watchedVersion: Int
    public let restoredVersion: Int?
    public let reason: String

    public init(
        eventID: String = "watch-evt-0001",
        timestampLabel: String = "t+120s",
        outcome: RSIWatchdogOutcomeKind = .autoReverted,
        samples: Int = 24,
        metricValue: Double? = 0.42,
        watchedVersion: Int = 2,
        restoredVersion: Int? = 1,
        reason: String = "failure_threshold_breached_auto_reverted_backwards"
    ) {
        self.id = eventID
        self.eventID = eventID
        self.timestampLabel = timestampLabel
        self.outcome = outcome
        self.samples = samples
        self.metricValue = metricValue
        self.watchedVersion = watchedVersion
        self.restoredVersion = restoredVersion
        self.reason = reason
    }
}

public struct RSIWatchdogSnapshot: Identifiable, Equatable, Sendable {
    public let id: String
    public let profileName: String
    public let watchedPointerVersion: Int
    public let watchedPointerSHA256: String
    public let currentPointerVersion: Int?
    public let currentPointerSHA256: String?
    public let measurementWindowMs: Int
    public let elapsedWindowMs: Int
    public let minSamples: Int
    public let observedSamples: Int
    public let metricName: String
    public let baselineMetric: Double
    public let failureThreshold: Double
    public let triggerDirection: RSIWatchdogDirectionKind
    public let takeOverThreshold: Int?
    public let aggregatedMetric: Double?
    public let currentOutcome: RSIWatchdogOutcomeKind
    public let conflictReviewRequired: Bool
    public let conflictMessage: String
    public let backwardsOnly: Bool
    public let forwardPromotionForbidden: Bool
    public let auditLogAppendOnly: Bool
    public let oneClickAncestorRollbackPreserved: Bool
    public let timeline: [RSIWatchdogTimelineEntry]

    public init(
        profileName: String = "production",
        watchedPointerVersion: Int = 2,
        watchedPointerSHA256: String = "c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2",
        currentPointerVersion: Int? = 2,
        currentPointerSHA256: String? = "c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2",
        measurementWindowMs: Int = 300_000,
        elapsedWindowMs: Int = 45_000,
        minSamples: Int = 20,
        observedSamples: Int = 8,
        metricName: String = "verified_completion",
        baselineMetric: Double = 0.82,
        failureThreshold: Double = 0.65,
        triggerDirection: RSIWatchdogDirectionKind = .below,
        takeOverThreshold: Int? = 1,
        aggregatedMetric: Double? = 0.58,
        currentOutcome: RSIWatchdogOutcomeKind = .inconclusive,
        conflictReviewRequired: Bool = false,
        conflictMessage: String = "Active pointer matches watched promotion.",
        backwardsOnly: Bool = true,
        forwardPromotionForbidden: Bool = true,
        auditLogAppendOnly: Bool = true,
        oneClickAncestorRollbackPreserved: Bool = true,
        timeline: [RSIWatchdogTimelineEntry] = [
            RSIWatchdogTimelineEntry(
                eventID: "watch-evt-0001",
                timestampLabel: "t+120s",
                outcome: .autoReverted,
                samples: 24,
                metricValue: 0.42,
                watchedVersion: 2,
                restoredVersion: 1,
                reason: "failure_threshold_breached_auto_reverted_backwards"
            )
        ]
    ) {
        self.id = "\(profileName)-watchdog"
        self.profileName = profileName
        self.watchedPointerVersion = watchedPointerVersion
        self.watchedPointerSHA256 = watchedPointerSHA256
        self.currentPointerVersion = currentPointerVersion
        self.currentPointerSHA256 = currentPointerSHA256
        self.measurementWindowMs = measurementWindowMs
        self.elapsedWindowMs = elapsedWindowMs
        self.minSamples = minSamples
        self.observedSamples = observedSamples
        self.metricName = metricName
        self.baselineMetric = baselineMetric
        self.failureThreshold = failureThreshold
        self.triggerDirection = triggerDirection
        self.takeOverThreshold = takeOverThreshold
        self.aggregatedMetric = aggregatedMetric
        self.currentOutcome = currentOutcome
        self.conflictReviewRequired = conflictReviewRequired
        self.conflictMessage = conflictMessage
        self.backwardsOnly = backwardsOnly
        self.forwardPromotionForbidden = forwardPromotionForbidden
        self.auditLogAppendOnly = auditLogAppendOnly
        self.oneClickAncestorRollbackPreserved = oneClickAncestorRollbackPreserved
        self.timeline = timeline
    }

    public static func sample() -> RSIWatchdogSnapshot {
        RSIWatchdogSnapshot()
    }

    public var smallSampleInconclusive: Bool {
        observedSamples < minSamples || currentOutcome.isInconclusive
    }

    public var conflictBannerVisible: Bool {
        conflictReviewRequired
            || currentOutcome.requiresHumanReview
            || currentPointerSHA256 != watchedPointerSHA256
    }
}

public struct WatchdogMonitorView: View {
    public let snapshot: RSIWatchdogSnapshot

    public init(snapshot: RSIWatchdogSnapshot = .sample()) {
        self.snapshot = snapshot
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                header
                windowCard
                smallSampleBanner
                conflictBanner
                outcomeCard
                timelineSection
                disciplineNotice
            }
            .padding(4)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rsi.promotion.watchdog.root")
        .accessibilityLabel(
            Text("Live post-promotion watchdog. Predeclared measurement window, min_samples \(snapshot.minSamples), outcome \(snapshot.currentOutcome.label). \(L4Isolation.badge). Isolated predict-only monitor.")
        )
        .accessibilityHint(
            Text("Observe small-sample inconclusive results, append-only auto-revert timeline, CAS conflict review banner and backwards-only lineage discipline.")
        )
    }

    private var header: some View {
        HStack(spacing: 8) {
            Text("Post-promotion live watchdog")
                .font(.system(size: 14, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
            Spacer()
            Text("profile=\(snapshot.profileName) watched=v\(snapshot.watchedPointerVersion)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
    }

    private var windowCard: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Predeclared measurement window: \(snapshot.measurementWindowMs) ms · elapsed \(snapshot.elapsedWindowMs) ms")
                .font(.system(size: 11, weight: .semibold))
            Text("min_samples=\(snapshot.minSamples) observed_samples=\(snapshot.observedSamples) metric=\(snapshot.metricName) baseline=\(snapshot.baselineMetric) failure_threshold=\(snapshot.failureThreshold) trigger \(snapshot.triggerDirection.label)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("watched_pointer_sha256=\(snapshot.watchedPointerSHA256)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            if let takeOver = snapshot.takeOverThreshold {
                Text("take_over_threshold=\(takeOver)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.promotion.watchdog.window")
        .accessibilityLabel(Text("Measurement window \(snapshot.measurementWindowMs) milliseconds, baseline \(snapshot.baselineMetric), failure threshold \(snapshot.failureThreshold)."))
    }

    private var smallSampleBanner: some View {
        Label(
            snapshot.smallSampleInconclusive
                ? "Inconclusive: observed \(snapshot.observedSamples) samples < min_samples \(snapshot.minSamples); watchdog never reverts prematurely on insufficient data."
                : "Sufficient samples: observed \(snapshot.observedSamples) >= min_samples \(snapshot.minSamples).",
            systemImage: snapshot.smallSampleInconclusive ? "questionmark.diamond" : "checkmark.circle"
        )
        .font(.system(size: 10, weight: .semibold))
        .foregroundStyle(snapshot.smallSampleInconclusive ? Color.orange : Color.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("rsi.promotion.watchdog.inconclusive")
        .accessibilityLabel(
            Text(snapshot.smallSampleInconclusive ? "Inconclusive due to insufficient samples below min_samples." : "Sufficient samples for watchdog evaluation.")
        )
    }

    private var conflictBanner: some View {
        Group {
            if snapshot.conflictBannerVisible {
                Label(
                    "CONFLICT_REVIEW_REQUIRED · \(snapshot.conflictMessage) current v\(snapshot.currentPointerVersion.map(String.init) ?? "none") vs watched v\(snapshot.watchedPointerVersion); newer external update preserved, no clobber, human review requested.",
                    systemImage: "exclamationmark.triangle"
                )
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(Color.red)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("rsi.promotion.watchdog.conflict-banner")
                .accessibilityLabel(Text("Pointer conflict review required. Watched pointer differs from active pointer; human review requested and update not clobbered."))
            } else {
                Text("Pointer CAS matches watched promotion v\(snapshot.watchedPointerVersion).")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("rsi.promotion.watchdog.cas-match")
            }
        }
    }

    private var outcomeCard: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Current outcome: \(snapshot.currentOutcome.label)")
                .font(.system(size: 12, weight: .semibold))
            Text("aggregated_metric=\(snapshot.aggregatedMetric.map { String(format: "%.4f", $0) } ?? "n/a")")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("backwards_only_along_lineage=\(snapshot.backwardsOnly ? "true" : "false") forward_promotion_forbidden=\(snapshot.forwardPromotionForbidden ? "true" : "false")")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.promotion.watchdog.outcome")
    }

    private var timelineSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text("Append-only audit timeline")
                    .font(.system(size: 12, weight: .semibold))
                Text("append_only=\(snapshot.auditLogAppendOnly ? "true" : "false")")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            ForEach(snapshot.timeline) { entry in
                HStack(alignment: .top, spacing: 6) {
                    Text(entry.timestampLabel)
                        .font(.system(size: 10, design: .monospaced))
                    VStack(alignment: .leading, spacing: 1) {
                        Text("\(entry.outcome.label) · samples=\(entry.samples)")
                            .font(.system(size: 10, weight: .semibold))
                        Text("v\(entry.watchedVersion) -> \(entry.restoredVersion.map { "v\($0)" } ?? "none") · \(entry.reason)")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("rsi.promotion.watchdog.event.\(entry.eventID)")
                .accessibilityLabel(Text("Watchdog event \(entry.eventID): \(entry.outcome.label) with \(entry.samples) samples. \(entry.reason)."))
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rsi.promotion.watchdog.timeline")
    }

    private var disciplineNotice: some View {
        VStack(alignment: .leading, spacing: 3) {
            Label(
                "Backwards along lineage only: auto-revert restores a verified ancestor through M5·3 AtomicProfilePointerService CAS; the watchdog never promotes forward.",
                systemImage: "arrow.uturn.backward.circle"
            )
            .font(.system(size: 10, weight: .semibold))
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityIdentifier("rsi.promotion.watchdog.backwards-only")
            .accessibilityLabel(Text("Watchdog is backwards along lineage only and never promotes forward."))
            Text("Every auto-revert is recorded in the append-only audit log; one-click ancestor rollback remains preserved. insufficient data yields inconclusive, never premature revert.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("rsi.promotion.watchdog.audit")
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(
            Text("Watchdog audit discipline. Append-only auto-revert log, one-click ancestor rollback preserved, small samples inconclusive, never promotes forward.")
        )
    }
}
