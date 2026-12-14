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

    @State private var selectedSection: CompareSection

    public init(initialSection: CompareSection = .setup) {
        _selectedSection = State(initialValue: initialSection)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            isolationBanner
            sectionTabs
            Divider()
            sectionContent
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("compare.tab.root")
        .accessibilityLabel(
            Text("Compare and Lessons. \(L4Isolation.badge). Predict only, zero desktop input.")
        )
        .accessibilityHint(
            Text("Choose setup, trajectory diff, sweep monitor, lessons or conclusions.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text("Compare & Lessons")
                .font(.system(size: 17, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
                .accessibilityLabel(Text(L4Isolation.badge))
            Spacer()
            Text("L4 · \(CompareTabRegistration.owningTicket)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityLabel(Text("Disclosure level L4, owned by M5·4"))
        }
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
        HStack(spacing: 8) {
            ForEach(CompareSection.allCases) { section in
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
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier(section.accessibilityIdentifier)
                .accessibilityLabel(Text(section.title))
                .accessibilityAddTraits(selectedSection == section ? [.isSelected] : [])
            }
            Spacer(minLength: 0)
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
