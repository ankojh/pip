// L4 Compare & Lesson surface container (M5·4).
//
// This file is self-contained SwiftUI (no native capture or actuator module). It
// registers the `.compare` tab through the frozen M5·1 `L4WorkbenchRegistry`
// seam once its owner composes the registry, and hosts the no-code setup,
// trajectory diff, bounded sweep monitor, executable lesson runner and
// immutable conclusion card. Every surface shows the permanent isolation
// banner and remains predict-only.

import SwiftUI

public enum CompareDisplay {
    /// Deterministic display prefix; real SHA-256 digests come from the engine.
    public static func prefix(_ text: String, length: Int = 12) -> String {
        String(text.prefix(length))
    }
}

public enum CompareSection: String, CaseIterable, Identifiable, Sendable {
    case setup
    case trajectory
    case sweeps
    case lessons
    case conclusions

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .setup: return "Setup"
        case .trajectory: return "Trajectory diff"
        case .sweeps: return "Sweep monitor"
        case .lessons: return "Lessons"
        case .conclusions: return "Conclusions"
        }
    }

    public var symbolName: String {
        switch self {
        case .setup: return "slider.horizontal.3"
        case .trajectory: return "arrow.triangle.branch"
        case .sweeps: return "gauge.with.dots.needle.67percent"
        case .lessons: return "book.pages"
        case .conclusions: return "checklist"
        }
    }

    public var accessibilityIdentifier: String {
        "compare.tab.\(rawValue)"
    }
}

/// Registers the M5·4 Compare tab through the frozen M5·1 registry seam.
public enum CompareTabRegistration {
    public static let tab: L4WorkbenchTab = .compare
    public static let owningTicket = "M5·4"
    public static let registrationID = "compare"
    public static let disclosureLevel = "L4"
    public static let apiVersion = "m5.4.compare.v1"

    @discardableResult
    public static func register(in registry: L4WorkbenchRegistry = .shared) throws -> Bool {
        try registry.register(.compare) { AnyView(CompareTabView()) }
        return true
    }
}

/// Root L4 Compare & Lessons tab view.
public struct CompareTabView: View {
    public static let registrationID = "compare"
    public static let displayName = "Compare & Lessons"
    public static let disclosureLevel = "L4"

    @Environment(\.pipTheme) private var theme
    @Environment(\.pipComparePromotionStore) private var liveStore
    @State private var selectedSection: CompareSection
    @State private var detailsExpanded = false

    public init(initialSection: CompareSection = .setup) {
        _selectedSection = State(initialValue: initialSection)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 8) {
                header
                statusStrip
                if detailsExpanded {
                    isolationBanner
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(theme.palette.panel.swiftUIColor)
                        .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                                .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
                        )
                }
            }
            .padding(.horizontal, PipSpacing.betweenControls)
            .padding(.top, 14)
            .padding(.bottom, 6)

            sectionTabs
                .padding(.horizontal, PipSpacing.betweenControls)
            PipHairline(.horizontal)
            PipLabExplainer(lab: "compare", section: selectedSection.rawValue, insetsItself: true)
            sectionContent
                .padding(PipSpacing.betweenControls)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(theme.palette.canvas.swiftUIColor)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("compare.tab.root")
        .accessibilityLabel(
            Text("Compare and Lessons. \(L4Isolation.badge). Predict only, zero desktop input.")
        )
        .accessibilityHint(
            Text("Choose setup, trajectory diff, sweep monitor, lessons or conclusions.")
        )
        .task {
            if let liveStore, liveStore.isConnected {
                await liveStore.refreshAll()
            }
        }
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: PipSpacing.withinGroup) {
            Text("Compare & Lessons")
                .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Spacer(minLength: 0)
            Text("L4 · \(CompareTabRegistration.owningTicket)")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityLabel(Text("Disclosure level L4, owned by M5·4"))
        }
    }

    private var statusStrip: some View {
        HStack(spacing: 8) {
            HStack(spacing: 4) {
                Image(systemName: "lock.shield")
                    .font(.system(size: 11))
                    .accessibilityHidden(true)
                Text(L4Isolation.badge)
            }
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .accessibilityLabel(Text(L4Isolation.badge))

            Spacer(minLength: 0)

            Button {
                detailsExpanded.toggle()
            } label: {
                HStack(spacing: 3) {
                    Text(detailsExpanded ? "Hide scope" : "Scope")
                        .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                    Image(systemName: "chevron.right")
                        .rotationEffect(.degrees(detailsExpanded ? 90 : 0))
                        .font(.system(size: 9, weight: .semibold))
                        .accessibilityHidden(true)
                }
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            .buttonStyle(.plain)
            .accessibilityLabel(Text(detailsExpanded ? "Hide isolation scope" : "Show isolation scope"))
        }
        .font(PipTypeRole.caption.font(in: theme))
    }

    private var isolationBanner: some View {
        Label(
            "Isolated predict-only research: zero live desktop input. Runs use resettable synthetic worlds or frozen inputs only.",
            systemImage: "lock.shield"
        )
        .font(.system(size: 11))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("compare.isolation.banner")
        .accessibilityLabel(
            Text("Isolated predict-only research with zero live desktop input.")
        )
    }

    private var sectionTabs: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 16) {
                ForEach(CompareSection.allCases) { section in
                    PipUnderlineTab(
                        section.title,
                        isSelected: selectedSection == section,
                        role: .metadata
                    ) {
                        selectedSection = section
                    }
                    .accessibilityIdentifier(section.accessibilityIdentifier)
                    .accessibilityLabel(Text(section.title))
                    .accessibilityAddTraits(selectedSection == section ? [.isSelected] : [])
                }
            }
        }
    }

    @ViewBuilder
    private var sectionContent: some View {
        switch selectedSection {
        case .setup:
            CompareSetupView()
        case .trajectory:
            TrajectoryDiffView()
        case .sweeps:
            SweepMonitorView()
        case .lessons:
            LessonRunnerView()
        case .conclusions:
            ConclusionCardView()
        }
    }
}

struct CompareTabView_Previews: PreviewProvider {
    static var previews: some View {
        CompareTabView()
    }
}
