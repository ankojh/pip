// SwiftUI bridge for the pure theme layer. Only this file imports SwiftUI so the
// tokens, contrast math and scaling stay testable without a window server.

import SwiftUI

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

/// Installs the resolved theme. Apply once at the root of each Pip surface.
public struct PipThemeProvider: ViewModifier {
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init() {}

    public func body(content: Content) -> some View {
        let theme = PipResolvedTheme(
            appearance: colorScheme == .dark ? .dark : .light,
            typeSize: PipTypeSizeClass(dynamicTypeSize),
            reduceMotion: reduceMotion
        )
        return content.environment(\.pipTheme, theme)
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
