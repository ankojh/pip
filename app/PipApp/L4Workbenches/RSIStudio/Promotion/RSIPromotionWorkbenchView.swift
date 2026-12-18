// L4 RSI Studio Promotion & Watchdog workbench (M9·2).
//
// Self-contained SwiftUI (no native capture, actuator, permission or IPC module).
// Hosts reviewed atomic promotion/sign-off diff review via the single M5·3
// AtomicProfilePointerService, one-click ancestor rollback, Tier B/C bounded
// adapters + Pareto/crossover search and the post-promotion live watchdog.

import SwiftUI

public enum RSIPromotionTier: String, CaseIterable, Identifiable, Sendable {
    case tierA = "tier_a"
    case tierB = "tier_b"
    case tierC = "tier_c"

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .tierA: return "Tier A"
        case .tierB: return "Tier B"
        case .tierC: return "Tier C"
        }
    }

    public var promotionModeLabel: String {
        switch self {
        case .tierA: return "Tier A: manual sign-off or explicit bounded auto-promote"
        case .tierB: return "Tier B: manual-only user sign-off"
        case .tierC: return "Tier C: manual-only user sign-off"
        }
    }

    public var requiresManualSignOff: Bool {
        self != .tierA
    }
}

public enum RSIPromotionSection: String, CaseIterable, Identifiable, Sendable {
    case signOff = "sign_off"
    case rollback = "rollback"
    case watchdog = "watchdog"
    case search = "tier_bc_search"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .signOff: return "Sign-off review"
        case .rollback: return "Ancestor rollback"
        case .watchdog: return "Live watchdog"
        case .search: return "Tier B/C search"
        }
    }

    public var symbolName: String {
        switch self {
        case .signOff: return "checkmark.seal"
        case .rollback: return "arrow.uturn.backward.circle"
        case .watchdog: return "waveform.path.ecg"
        case .search: return "point.3.connected.trianglepath.dotted"
        }
    }

    public var accessibilityIdentifier: String {
        "rsi.promotion.section.\(rawValue)"
    }
}

public enum RSIPromotionRegistration {
    public static let owningTicket = "M9·2"
    public static let disclosureLevel = "L4"
    public static let apiVersion = "m9.2.rsi-promotion.v1"
    public static let promotionService = "m5.3.AtomicProfilePointerService"
    public static let singlePointerStore = true
    public static let secondPointerStoreAllowed = false
    public static let bypassM9GatesAllowed = false
    public static let tierBAutoPromoteAllowed = false
    public static let tierCAutoPromoteAllowed = false
}

public struct RSIPromotionBoundaryNotice: View {
    public init() {}

    public var body: some View {
        Label(
            "Reviewed atomic promotion uses only M5·3 AtomicProfilePointerService with exact expected_current_pointer CAS. Tier B and Tier C always require manual user sign-off; mutation after sign-off invalidates approval.",
            systemImage: "lock.shield"
        )
        .font(.system(size: 11))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("rsi.promotion.boundary-notice")
        .accessibilityLabel(
            Text("Promotion boundary. Single M5·3 AtomicProfilePointerService, CAS required, Tier B and Tier C manual sign-off only, payload mutation invalidates sign-off.")
        )
    }
}

/// Root L4 M9·2 Promotion, Rollback, Watchdog and Tier B/C Search workbench.
public struct RSIPromotionWorkbenchView: View {
    public static let owningTicket = RSIPromotionRegistration.owningTicket
    public static let disclosureLevel = RSIPromotionRegistration.disclosureLevel

    @Environment(\.pipComparePromotionStore) private var liveStore
    @State private var selectedSection: RSIPromotionSection
    public let signOff: RSISignOffReviewSnapshot
    public let rollback: RSIAncestorRollbackSnapshot
    public let watchdog: RSIWatchdogSnapshot
    public let search: RSITierBCSearchSnapshot

    public init(
        signOff: RSISignOffReviewSnapshot = .sample(),
        rollback: RSIAncestorRollbackSnapshot = .sample(),
        watchdog: RSIWatchdogSnapshot = .sample(),
        search: RSITierBCSearchSnapshot = .sample(),
        initialSection: RSIPromotionSection = .signOff
    ) {
        self.signOff = signOff
        self.rollback = rollback
        self.watchdog = watchdog
        self.search = search
        _selectedSection = State(initialValue: initialSection)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            isolationBanner
            RSIPromotionBoundaryNotice()
            sectionTabs
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    PipLabExplainer(lab: "rsi_promotion", section: selectedSection.rawValue)
                    if let liveStore {
                        PipLivePromotionGatePanel(store: liveStore)
                    }
                    sectionContent
                }
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rsi.promotion.root")
        .accessibilityLabel(
            Text("RSI Promotion. \(L4Isolation.badge). Isolated predict-only L4 promotion and watchdog workbench.")
        )
        .accessibilityHint(
            Text("Inspect exact sign-off diff and artifact hashes, CAS pointer versions, one-click ancestor rollback, Tier B/C bounded search and post-promotion watchdog. Tier B and Tier C auto-promote is forbidden.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text("RSI Promotion & Watchdog")
                .font(.system(size: 17, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
                .accessibilityLabel(Text(L4Isolation.badge))
            Spacer()
            Text("L4 · \(RSIPromotionRegistration.owningTicket)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityLabel(Text("Disclosure level L4, owned by M9·2"))
        }
    }

    private var isolationBanner: some View {
        Label(
            "Isolated predict-only promotion service: single M5·3 pointer store, no desktop input, no permissions, no live actuation.",
            systemImage: "lock.shield"
        )
        .font(.system(size: 11, weight: .semibold))
        .foregroundStyle(.secondary)
        .accessibilityIdentifier("rsi.promotion.isolation-banner")
        .accessibilityLabel(Text("Isolation banner: isolated predict-only promotion service, zero live desktop input."))
    }

    private var sectionTabs: some View {
        HStack(spacing: 8) {
            ForEach(RSIPromotionSection.allCases) { section in
                Button {
                    selectedSection = section
                } label: {
                    Label(section.title, systemImage: section.symbolName)
                        .font(.system(size: 11, weight: .medium))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(
                            Capsule().fill(
                                selectedSection == section
                                    ? Color.accentColor.opacity(0.16)
                                    : Color.secondary.opacity(0.08)
                            )
                        )
                        .overlay(
                            Capsule().stroke(
                                selectedSection == section
                                    ? Color.accentColor
                                    : Color.secondary.opacity(0.25),
                                lineWidth: 1
                            )
                        )
                }
                .buttonStyle(.plain)
                .keyboardShortcut(
                    KeyboardShortcut(
                        KeyEquivalent(
                            Character(
                                String(
                                    RSIPromotionSection.allCases.firstIndex(of: section).map { $0 + 1 } ?? 1
                                )
                            )
                        ),
                        modifiers: .command
                    )
                )
                .accessibilityIdentifier(section.accessibilityIdentifier)
                .accessibilityLabel(Text(section.title))
            }
            Spacer()
        }
    }

    @ViewBuilder
    private var sectionContent: some View {
        switch selectedSection {
        case .signOff:
            SignOffDiffReviewView(snapshot: signOff)
        case .rollback:
            AncestorRollbackView(snapshot: rollback)
        case .watchdog:
            WatchdogMonitorView(snapshot: watchdog)
        case .search:
            TierBCSearchView(snapshot: search)
        }
    }
}
