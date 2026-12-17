// SwiftUI bridge for the pure theme layer. Only this file imports SwiftUI so the
// tokens, contrast math and scaling stay testable without a window server.

import SwiftUI
#if canImport(AppKit)
import AppKit
#endif

public extension PipColor {
    /// SwiftUI color in explicit sRGB, matching the token's measured contrast.
    var swiftUIColor: Color {
        Color(.sRGB, red: red, green: green, blue: blue, opacity: alpha)
    }
}

public extension PipTypeSizeClass {
    /// Map SwiftUI's Dynamic Type choice onto Pip's scaling ladder.
    init(_ size: DynamicTypeSize) {
        switch size {
        case .xSmall: self = .xSmall
        case .small: self = .small
        case .medium: self = .medium
        case .large: self = .large
        case .xLarge: self = .xLarge
        case .xxLarge: self = .xxLarge
        case .xxxLarge: self = .xxxLarge
        case .accessibility1: self = .accessibility1
        case .accessibility2: self = .accessibility2
        case .accessibility3: self = .accessibility3
        case .accessibility4: self = .accessibility4
        case .accessibility5: self = .accessibility5
        @unknown default: self = .large
        }
    }
}

public extension PipTypeRole {
    /// System sans for UI; monospaced with tabular digits for coordinates, timings
    /// and IDs. The size already includes the user's scaling factor.
    func font(in theme: PipResolvedTheme, weight: Font.Weight = .regular) -> Font {
        let size = theme.pointSize(self)
        let font: Font
        if self == .monospaced {
            font = .system(size: size, weight: weight, design: .monospaced)
        } else {
            font = .system(size: size, weight: weight, design: .default)
        }
        return usesTabularDigits ? font.monospacedDigit() : font
    }
}

// MARK: - Environment

private struct PipThemeEnvironmentKey: EnvironmentKey {
    static let defaultValue = PipResolvedTheme(appearance: .light)
}

public extension EnvironmentValues {
    /// Resolved theme for the current color scheme, text size and motion setting.
    var pipTheme: PipResolvedTheme {
        get { self[PipThemeEnvironmentKey.self] }
        set { self[PipThemeEnvironmentKey.self] = newValue }
    }
}

public extension PipAppearancePreference {
    var preferredColorScheme: ColorScheme? {
        switch self {
        case .system: return nil
        case .dark: return .dark
        case .light: return .light
        }
    }

    #if canImport(AppKit)
    @MainActor
    func applyToApplication() {
        guard let app = NSApp else { return }
        let target: NSAppearance?
        switch self {
        case .system:
            target = nil
        case .dark:
            target = NSAppearance(named: .darkAqua)
        case .light:
            target = NSAppearance(named: .aqua)
        }
        if app.appearance?.name != target?.name {
            app.appearance = target
        }
    }
    #endif
}

/// Installs the resolved theme. Apply once at the root of each Pip surface.
public struct PipThemeProvider: ViewModifier {
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @AppStorage(PipThemeStorageKeys.colorSchemePreset)
    private var presetRawValue: String = PipColorSchemePreset.defaultPreset.rawValue
    @AppStorage(PipThemeStorageKeys.appearancePreference)
    private var appearanceRawValue: String = PipAppearancePreference.defaultPreference.rawValue

    public init() {}

    private var activePreset: PipColorSchemePreset {
        PipColorSchemePreset(rawValue: presetRawValue) ?? .defaultPreset
    }

    private var activeAppearancePreference: PipAppearancePreference {
        PipAppearancePreference(rawValue: appearanceRawValue) ?? .defaultPreference
    }

    public func body(content: Content) -> some View {
        let systemAppearance: PipAppearance = colorScheme == .dark ? .dark : .light
        let effectiveAppearance = activeAppearancePreference.resolvedAppearance(
            system: systemAppearance
        )
        let theme = PipResolvedTheme(
            appearance: effectiveAppearance,
            preset: activePreset,
            typeSize: PipTypeSizeClass(dynamicTypeSize),
            reduceMotion: reduceMotion
        )
        return content
            .environment(\.pipTheme, theme)
            .tint(theme.palette.accent.swiftUIColor)
            .preferredColorScheme(activeAppearancePreference.preferredColorScheme)
            .onAppear {
                #if canImport(AppKit)
                activeAppearancePreference.applyToApplication()
                #endif
            }
            .onChange(of: appearanceRawValue) { _ in
                #if canImport(AppKit)
                activeAppearancePreference.applyToApplication()
                #endif
            }
    }
}

public extension View {
    func pipThemeProvider() -> some View {
        modifier(PipThemeProvider())
    }

    /// A visible keyboard focus ring. Never the only focus cue: the control also
    /// keeps its accessibility label and role.
    func pipFocusRing(_ focused: Bool, cornerRadius: Double = PipRadius.small) -> some View {
        modifier(PipFocusRing(focused: focused, cornerRadius: cornerRadius))
    }
}

private struct PipFocusRing: ViewModifier {
    @Environment(\.pipTheme) private var theme
    let focused: Bool
    let cornerRadius: Double

    init(focused: Bool, cornerRadius: Double) {
        self.focused = focused
        self.cornerRadius = cornerRadius
    }

    func body(content: Content) -> some View {
        content.overlay(
            RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                .stroke(
                    focused ? theme.palette.accent.swiftUIColor : Color.clear,
                    lineWidth: focused ? 2.0 : 0.0
                )
                .allowsHitTesting(false)
        )
    }
}

// MARK: - Motion

public extension PipResolvedTheme {
    /// Animation for depth/focus changes, collapsed under reduced motion. Callers
    /// pass `running: true` only while a live run is in progress so stopped runs
    /// never animate.
    func animation(_ kind: PipMotionKind = .standard, running: Bool = true) -> Animation? {
        let seconds = PipMotion.duration(
            for: kind,
            reduceMotion: reduceMotion,
            running: running
        )
        guard seconds > 0 else { return nil }
        return .easeOut(duration: seconds)
    }
}

// MARK: - Shared surfaces

/// Quiet panel background used by L0, L1 and L2. A hairline border replaces nested
/// card stacks (PLAN §02 Rhythm).
public struct PipSurfaceBackground: View {
    @Environment(\.pipTheme) private var theme
    private let cornerRadius: Double

    public init(cornerRadius: Double = PipRadius.medium) {
        self.cornerRadius = cornerRadius
    }

    public var body: some View {
        RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
            .fill(theme.palette.panel.swiftUIColor)
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
            )
    }
}

/// Recording indicator: a shape plus text, never a color-only cue.
public struct PipRecordingIndicator: View {
    @Environment(\.pipTheme) private var theme
    private let label: String

    public init(label: String = "Recording") {
        self.label = label
    }

    public var body: some View {
        HStack(spacing: 5) {
            Circle()
                .fill(theme.palette.recording.swiftUIColor)
                .frame(width: 7, height: 7)
                .accessibilityHidden(true)
            Text(label)
                .font(.caption)
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text(label))
    }
}

/// Monospaced readout for coordinates, hashes and timings.
public struct PipMonoReadout: View {
    @Environment(\.pipTheme) private var theme
    private let text: String
    private let accessibleLabel: String?

    public init(_ text: String, accessibleLabel: String? = nil) {
        self.text = text
        self.accessibleLabel = accessibleLabel
    }

    public var body: some View {
        Text(text)
            .font(PipTypeRole.monospaced.font(in: theme))
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .textSelection(.enabled)
            .accessibilityLabel(Text(accessibleLabel ?? text))
    }
}


// MARK: - Minimalist layout primitives

/// True 1-pixel retina divider that uses the theme's hairline token.
public struct PipHairline: View {
    public enum Axis {
        case horizontal
        case vertical
    }

    @Environment(\.pipTheme) private var theme
    @Environment(\.displayScale) private var displayScale
    private let axis: Axis

    public init(_ axis: Axis = .horizontal) {
        self.axis = axis
    }

    private var thickness: CGFloat {
        1.0 / max(displayScale, 1.0)
    }

    public var body: some View {
        Rectangle()
            .fill(theme.palette.hairline.swiftUIColor)
            .frame(
                width: axis == .vertical ? thickness : nil,
                height: axis == .horizontal ? thickness : nil
            )
            .accessibilityHidden(true)
    }
}

/// Quiet typographic tab with a crisp 2 pt bottom accent indicator when selected.
/// Replaces noisy capsule/bordered pill walls across Labs and sub-workbenches.
public struct PipUnderlineTab: View {
    @Environment(\.pipTheme) private var theme
    @State private var isHovering = false

    private let title: String
    private let isSelected: Bool
    private let role: PipTypeRole
    private let trailingSymbol: String?
    private let action: () -> Void

    public init(
        _ title: String,
        isSelected: Bool,
        role: PipTypeRole = .metadata,
        trailingSymbol: String? = nil,
        action: @escaping () -> Void
    ) {
        self.title = title
        self.isSelected = isSelected
        self.role = role
        self.trailingSymbol = trailingSymbol
        self.action = action
    }

    public var body: some View {
        Button(action: action) {
            VStack(spacing: 5) {
                HStack(spacing: 4) {
                    Text(title)
                        .font(role.font(in: theme, weight: isSelected ? .semibold : .regular))
                        .foregroundStyle(
                            isSelected || isHovering
                                ? theme.palette.ink.swiftUIColor
                                : theme.palette.muted.swiftUIColor
                        )
                        .lineLimit(1)
                    if let trailingSymbol {
                        Image(systemName: trailingSymbol)
                            .font(.system(size: 10))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                            .accessibilityHidden(true)
                    }
                }
                .padding(.top, 5)
                .padding(.horizontal, 2)

                Rectangle()
                    .fill(isSelected ? theme.palette.accent.swiftUIColor : Color.clear)
                    .frame(height: 2)
                    .clipShape(Capsule())
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovering in
            isHovering = hovering
        }
    }
}

/// Signals to an L4 child panel that its parent workbench is already presenting
/// the shared isolation header, boundary notice and capture budget strip so the
/// child omits duplicate chrome while remaining self-contained when standalone.
private struct PipEmbeddedInLabsParentKey: EnvironmentKey {
    static let defaultValue = false
}

public extension EnvironmentValues {
    var pipEmbeddedInLabsParent: Bool {
        get { self[PipEmbeddedInLabsParentKey.self] }
        set { self[PipEmbeddedInLabsParentKey.self] = newValue }
    }
}
