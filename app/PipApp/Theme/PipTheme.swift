// Pip's single theme layer (M1·1).
//
// Every L0–L3 surface reads its colors, type and rhythm from here so a single
// change reaches the whole shell. Palettes are warm paper/charcoal with one
// restrained orange signal (PLAN §02 Visual direction). This file deliberately
// imports only Foundation: contrast math, type scaling and motion gating are pure
// values that Swift XCTest can verify without a window server. SwiftUI/AppKit
// bridges live in `PipTheme+SwiftUI.swift`.

import Foundation

#if canImport(Darwin)
import Darwin
#endif

// MARK: - Color

/// One sRGB color. Components are 0...1; `hex` is the canonical source of truth so
/// a design token in PLAN §02 can be checked character by character.
public struct PipColor: Equatable, Hashable {
    public let hex: String
    public let red: Double
    public let green: Double
    public let blue: Double
    public let alpha: Double

    /// Build a color from `#RRGGBB` or `RRGGBB`.
    ///
    /// The precondition is intentional: palettes are static build-time tokens, so a
    /// malformed literal is a programmer error rather than a silent fallback that
    /// would quietly break the documented contrast ratios.
    public init(hex: String, alpha: Double = 1.0) {
        let cleaned = hex.hasPrefix("#") ? String(hex.dropFirst()) : hex
        precondition(cleaned.count == 6, "PipColor expects six hex digits: \(hex)")
        var value: UInt64 = 0
        precondition(
            Scanner(string: cleaned).scanHexInt64(&value),
            "PipColor received a non-hexadecimal token: \(hex)"
        )
        self.hex = "#" + cleaned.uppercased()
        self.red = Double((value >> 16) & 0xFF) / 255.0
        self.green = Double((value >> 8) & 0xFF) / 255.0
        self.blue = Double(value & 0xFF) / 255.0
        self.alpha = alpha
    }

    /// WCAG 2.x relative luminance in sRGB.
    public var relativeLuminance: Double {
        func linear(_ channel: Double) -> Double {
            channel <= 0.04045 ? channel / 12.92 : pow((channel + 0.055) / 1.055, 2.4)
        }
        return 0.2126 * linear(red) + 0.7152 * linear(green) + 0.0722 * linear(blue)
    }

    /// WCAG 2.x contrast ratio, always >= 1. Symmetric.
    public func contrastRatio(against other: PipColor) -> Double {
        let first = relativeLuminance
        let second = other.relativeLuminance
        let lighter = max(first, second)
        let darker = min(first, second)
        return (lighter + 0.05) / (darker + 0.05)
    }
}

// MARK: - Appearance and palette

public enum PipAppearance: String, Codable, CaseIterable {
    case light
    case dark
}

/// Curated, WCAG-verified color schemes selectable live in Settings.
/// `linear` is the default minimalist slate/indigo theme; `warmPaper` preserves
/// the original warm-paper / terracotta tokens.
public enum PipColorSchemePreset: String, Codable, CaseIterable, Identifiable {
    case linear
    case graphite
    case midnight
    case warmPaper

    public static let defaultPreset: PipColorSchemePreset = .linear

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .linear: return "Linear"
        case .graphite: return "Graphite"
        case .midnight: return "Midnight"
        case .warmPaper: return "Warm Paper"
        }
    }

    public var subtitle: String {
        switch self {
        case .linear: return "Cool slate & indigo"
        case .graphite: return "Monochrome zinc"
        case .midnight: return "Deep navy & sky"
        case .warmPaper: return "Sand & terracotta"
        }
    }
}

/// User override for light/dark appearance (`system` follows macOS).
public enum PipAppearancePreference: String, Codable, CaseIterable, Identifiable {
    case system
    case dark
    case light

    public static let defaultPreference: PipAppearancePreference = .system

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .system: return "System"
        case .dark: return "Dark"
        case .light: return "Light"
        }
    }

    public func resolvedAppearance(system: PipAppearance) -> PipAppearance {
        switch self {
        case .system: return system
        case .dark: return .dark
        case .light: return .light
        }
    }
}

/// UserDefaults / AppStorage keys for live theme preferences.
public enum PipThemeStorageKeys {
    public static let colorSchemePreset = "pip.theme.colorSchemePreset"
    public static let appearancePreference = "pip.theme.appearancePreference"
}

/// One documented foreground/background pair that carries body text or a control
/// label. `measuredRatio` is recomputed, never hardcoded.
public struct PipContrastPair: Equatable {
    public let usage: String
    public let foreground: PipColor
    public let background: PipColor

    public init(usage: String, foreground: PipColor, background: PipColor) {
        self.usage = usage
        self.foreground = foreground
        self.background = background
    }

    public var measuredRatio: Double {
        foreground.contrastRatio(against: background)
    }
}

public struct PipContrastFailure: Equatable {
    public let usage: String
    public let measuredRatio: Double
    public let minimumRatio: Double

    public init(usage: String, measuredRatio: Double, minimumRatio: Double) {
        self.usage = usage
        self.measuredRatio = measuredRatio
        self.minimumRatio = minimumRatio
    }
}

/// Resolved color tokens for one appearance.
///
/// Measured WCAG body-text ratios at sRGB, asserted by `PipThemeContrastTests` so a
/// token edit cannot quietly fall below 4.5:1:
///
/// | Pair | Light | Dark |
/// |---|---|---|
/// | ink on panel | 15.75 | 13.79 |
/// | ink on canvas | 14.31 | 15.78 |
/// | muted on panel | 6.39 | 7.79 |
/// | accent on panel | 6.39 | 7.27 |
/// | accent label on accent | 6.39 | 8.32 |
public struct PipPaletteTokens: Equatable {
    public let appearance: PipAppearance
    public let canvas: PipColor
    public let panel: PipColor
    public let ink: PipColor
    public let muted: PipColor
    public let accent: PipColor
    public let accentInk: PipColor
    public let hairline: PipColor
    public let recording: PipColor
    public let success: PipColor
    public let warning: PipColor
    public let danger: PipColor

    public static let minimumBodyContrast = 4.5

    public init(
        appearance: PipAppearance,
        canvas: PipColor,
        panel: PipColor,
        ink: PipColor,
        muted: PipColor,
        accent: PipColor,
        accentInk: PipColor,
        hairline: PipColor,
        recording: PipColor,
        success: PipColor,
        warning: PipColor,
        danger: PipColor
    ) {
        self.appearance = appearance
        self.canvas = canvas
        self.panel = panel
        self.ink = ink
        self.muted = muted
        self.accent = accent
        self.accentInk = accentInk
        self.hairline = hairline
        self.recording = recording
        self.success = success
        self.warning = warning
        self.danger = danger
    }

    /// Warm paper light palette from PLAN §02.
    public static let light = PipPaletteTokens(
        appearance: .light,
        canvas: PipColor(hex: "#F5F3EC"),
        panel: PipColor(hex: "#FFFEFA"),
        ink: PipColor(hex: "#20231F"),
        muted: PipColor(hex: "#5A605B"),
        accent: PipColor(hex: "#A53C12"),
        accentInk: PipColor(hex: "#FFFEFA"),
        hairline: PipColor(hex: "#20231F", alpha: 0.12),
        recording: PipColor(hex: "#A53C12"),
        success: PipColor(hex: "#2F6142"),
        warning: PipColor(hex: "#7A4E00"),
        danger: PipColor(hex: "#8E2318")
    )

    /// Charcoal dark palette from PLAN §02.
    public static let dark = PipPaletteTokens(
        appearance: .dark,
        canvas: PipColor(hex: "#171A19"),
        panel: PipColor(hex: "#222625"),
        ink: PipColor(hex: "#F5F3EC"),
        muted: PipColor(hex: "#B3BBB4"),
        accent: PipColor(hex: "#FF995E"),
        accentInk: PipColor(hex: "#171A19"),
        hairline: PipColor(hex: "#F5F3EC", alpha: 0.14),
        recording: PipColor(hex: "#FF995E"),
        success: PipColor(hex: "#7CC59A"),
        warning: PipColor(hex: "#E8B860"),
        danger: PipColor(hex: "#FF8A7A")
    )

    /// Linear-inspired cool alabaster light palette with crisp indigo accent.
    public static let linearLight = PipPaletteTokens(
        appearance: .light,
        canvas: PipColor(hex: "#F6F7F9"),
        panel: PipColor(hex: "#FFFFFF"),
        ink: PipColor(hex: "#111318"),
        muted: PipColor(hex: "#5B6270"),
        accent: PipColor(hex: "#4E56D2"),
        accentInk: PipColor(hex: "#FFFFFF"),
        hairline: PipColor(hex: "#111318", alpha: 0.09),
        recording: PipColor(hex: "#C83745"),
        success: PipColor(hex: "#1E7A4C"),
        warning: PipColor(hex: "#995A00"),
        danger: PipColor(hex: "#C83745")
    )

    /// Linear-inspired deep obsidian dark palette with luminous periwinkle-indigo accent.
    public static let linearDark = PipPaletteTokens(
        appearance: .dark,
        canvas: PipColor(hex: "#0B0C0E"),
        panel: PipColor(hex: "#13151A"),
        ink: PipColor(hex: "#EEF0F6"),
        muted: PipColor(hex: "#8E96A8"),
        accent: PipColor(hex: "#8B96FF"),
        accentInk: PipColor(hex: "#0B0C0E"),
        hairline: PipColor(hex: "#EEF0F6", alpha: 0.09),
        recording: PipColor(hex: "#F2747D"),
        success: PipColor(hex: "#4CC38A"),
        warning: PipColor(hex: "#E5B567"),
        danger: PipColor(hex: "#F2747D")
    )

    /// Pure achromatic monochrome light palette (zero-chroma zinc).
    public static let graphiteLight = PipPaletteTokens(
        appearance: .light,
        canvas: PipColor(hex: "#F6F6F7"),
        panel: PipColor(hex: "#FFFFFF"),
        ink: PipColor(hex: "#141416"),
        muted: PipColor(hex: "#5C5C66"),
        accent: PipColor(hex: "#27272A"),
        accentInk: PipColor(hex: "#FAFAFA"),
        hairline: PipColor(hex: "#141416", alpha: 0.09),
        recording: PipColor(hex: "#C4343B"),
        success: PipColor(hex: "#1F7A4C"),
        warning: PipColor(hex: "#945800"),
        danger: PipColor(hex: "#C4343B")
    )

    /// Pure achromatic monochrome dark palette (Vercel / Raycast zinc).
    public static let graphiteDark = PipPaletteTokens(
        appearance: .dark,
        canvas: PipColor(hex: "#09090B"),
        panel: PipColor(hex: "#121215"),
        ink: PipColor(hex: "#F4F4F5"),
        muted: PipColor(hex: "#9898A3"),
        accent: PipColor(hex: "#D4D4D8"),
        accentInk: PipColor(hex: "#09090B"),
        hairline: PipColor(hex: "#F4F4F5", alpha: 0.09),
        recording: PipColor(hex: "#F0757C"),
        success: PipColor(hex: "#52C48A"),
        warning: PipColor(hex: "#E5B567"),
        danger: PipColor(hex: "#F0757C")
    )

    /// Cool slate-blue light palette with crisp cobalt accent.
    public static let midnightLight = PipPaletteTokens(
        appearance: .light,
        canvas: PipColor(hex: "#F4F7FB"),
        panel: PipColor(hex: "#FFFFFF"),
        ink: PipColor(hex: "#101828"),
        muted: PipColor(hex: "#526075"),
        accent: PipColor(hex: "#1D5BD6"),
        accentInk: PipColor(hex: "#FFFFFF"),
        hairline: PipColor(hex: "#101828", alpha: 0.09),
        recording: PipColor(hex: "#C93545"),
        success: PipColor(hex: "#1A7A50"),
        warning: PipColor(hex: "#9A5900"),
        danger: PipColor(hex: "#C93545")
    )

    /// Deep ink-navy dark palette with clear sky-blue accent.
    public static let midnightDark = PipPaletteTokens(
        appearance: .dark,
        canvas: PipColor(hex: "#0B101B"),
        panel: PipColor(hex: "#131B2B"),
        ink: PipColor(hex: "#ECF2FA"),
        muted: PipColor(hex: "#8FA0B8"),
        accent: PipColor(hex: "#74B4FF"),
        accentInk: PipColor(hex: "#0B101B"),
        hairline: PipColor(hex: "#ECF2FA", alpha: 0.10),
        recording: PipColor(hex: "#F47983"),
        success: PipColor(hex: "#4EC690"),
        warning: PipColor(hex: "#E8B862"),
        danger: PipColor(hex: "#F47983")
    )

    public static func resolve(_ appearance: PipAppearance) -> PipPaletteTokens {
        appearance == .dark ? .dark : .light
    }

    public static func resolve(
        _ appearance: PipAppearance,
        preset: PipColorSchemePreset
    ) -> PipPaletteTokens {
        switch (preset, appearance) {
        case (.linear, .light): return .linearLight
        case (.linear, .dark): return .linearDark
        case (.graphite, .light): return .graphiteLight
        case (.graphite, .dark): return .graphiteDark
        case (.midnight, .light): return .midnightLight
        case (.midnight, .dark): return .midnightDark
        case (.warmPaper, .light): return .light
        case (.warmPaper, .dark): return .dark
        }
    }

    /// Every pair that carries body text or a control label.
    public var bodyContrastPairs: [PipContrastPair] {
        [
            PipContrastPair(usage: "body ink on panel", foreground: ink, background: panel),
            PipContrastPair(usage: "body ink on canvas", foreground: ink, background: canvas),
            PipContrastPair(usage: "muted metadata on panel", foreground: muted, background: panel),
            PipContrastPair(usage: "accent label on panel", foreground: accent, background: panel),
            PipContrastPair(usage: "accent label on accent", foreground: accentInk, background: accent),
            PipContrastPair(usage: "success label on panel", foreground: success, background: panel),
            PipContrastPair(usage: "warning label on panel", foreground: warning, background: panel),
            PipContrastPair(usage: "danger label on panel", foreground: danger, background: panel),
            PipContrastPair(usage: "muted metadata on canvas", foreground: muted, background: canvas)
        ]
    }

    /// Empty means every documented body pair meets the 4.5:1 floor.
    public func contrastAudit(
        minimum: Double = PipPaletteTokens.minimumBodyContrast
    ) -> [PipContrastFailure] {
        bodyContrastPairs.compactMap { pair in
            let ratio = pair.measuredRatio
            guard ratio < minimum else { return nil }
            return PipContrastFailure(
                usage: pair.usage,
                measuredRatio: ratio,
                minimumRatio: minimum
            )
        }
    }
}

// MARK: - Typography

/// Mirrors the user's Dynamic Type choice. SwiftUI's `DynamicTypeSize` maps here in
/// `PipTheme+SwiftUI.swift`; keeping the scaling rule pure makes it testable and
/// keeps text at 14–16 pt body / 12–13 pt metadata at the default size.
public enum PipTypeSizeClass: String, Codable, CaseIterable {
    case xSmall
    case small
    case medium
    case large
    case xLarge
    case xxLarge
    case xxxLarge
    case accessibility1
    case accessibility2
    case accessibility3
    case accessibility4
    case accessibility5

    public var isAccessibilitySize: Bool {
        switch self {
        case .accessibility1, .accessibility2, .accessibility3, .accessibility4, .accessibility5:
            return true
        default:
            return false
        }
    }

    /// Multiplier applied to every role. `large` is the default and resolves to 1.0,
    /// so the documented base sizes hold unless the user asks for more.
    public var scale: Double {
        switch self {
        case .xSmall: return 0.85
        case .small: return 0.92
        case .medium: return 0.97
        case .large: return 1.0
        case .xLarge: return 1.08
        case .xxLarge: return 1.16
        case .xxxLarge: return 1.24
        case .accessibility1: return 1.36
        case .accessibility2: return 1.50
        case .accessibility3: return 1.66
        case .accessibility4: return 1.84
        case .accessibility5: return 2.0
        }
    }
}

public enum PipTypeRole: String, Codable, CaseIterable {
    case title
    case body
    case metadata
    case caption
    case monospaced

    /// Base point size before user scaling.
    public var basePointSize: Double {
        switch self {
        case .title: return 22.0
        case .body: return 15.0
        case .metadata: return 12.5
        case .caption: return 11.0
        case .monospaced: return 12.5
        }
    }

    /// Coordinates, timings, IDs, probabilities and tensor shapes use tabular
    /// monospaced digits so values do not jitter while a run updates.
    public var usesTabularDigits: Bool {
        switch self {
        case .metadata, .monospaced:
            return true
        default:
            return false
        }
    }
}

public enum PipTypography {
    public static func pointSize(role: PipTypeRole, scale: Double) -> Double {
        max(9.0, role.basePointSize * scale)
    }

    public static func pointSize(role: PipTypeRole, typeSize: PipTypeSizeClass) -> Double {
        pointSize(role: role, scale: typeSize.scale)
    }
}

// MARK: - Rhythm and motion

public enum PipSpacing {
    /// 4 pt base grid (PLAN §02).
    public static let base: Double = 4
    public static let withinGroup: Double = 8
    public static let betweenControls: Double = 16
    public static let betweenSections: Double = 24
    public static let barHorizontal: Double = 14
    public static let barVertical: Double = 8
    public static let drawerHorizontal: Double = 16
}

public enum PipRadius {
    public static let small: Double = 8
    public static let medium: Double = 12
    public static let large: Double = 18
    public static let pill: Double = 999
}

public enum PipMotionKind: String, CaseIterable {
    case quick
    case standard
    case depth
}

/// 120–180 ms transitions for depth expansion and focus changes (PLAN §02).
/// Reduced motion collapses every duration to zero; nothing animates after a run
/// has stopped because `duration(for:running:)` returns zero outside a live phase.
public enum PipMotion {
    public static let quickSeconds = 0.12
    public static let standardSeconds = 0.16
    public static let depthSeconds = 0.18

    public static func duration(for kind: PipMotionKind, reduceMotion: Bool) -> Double {
        guard !reduceMotion else { return 0 }
        switch kind {
        case .quick: return quickSeconds
        case .standard: return standardSeconds
        case .depth: return depthSeconds
        }
    }

    public static func duration(
        for kind: PipMotionKind,
        reduceMotion: Bool,
        running: Bool
    ) -> Double {
        guard running else { return 0 }
        return duration(for: kind, reduceMotion: reduceMotion)
    }
}

// MARK: - Resolved theme

/// The complete theme for one environment. Views read this from the SwiftUI
/// environment so light/dark, text size and reduced motion resolve once per body.
public struct PipResolvedTheme: Equatable {
    public let appearance: PipAppearance
    public let preset: PipColorSchemePreset
    public let palette: PipPaletteTokens
    public let typeSize: PipTypeSizeClass
    public let reduceMotion: Bool

    public init(
        appearance: PipAppearance,
        preset: PipColorSchemePreset = .defaultPreset,
        typeSize: PipTypeSizeClass = .large,
        reduceMotion: Bool = false
    ) {
        self.appearance = appearance
        self.preset = preset
        self.palette = PipPaletteTokens.resolve(appearance, preset: preset)
        self.typeSize = typeSize
        self.reduceMotion = reduceMotion
    }

    public var scale: Double {
        typeSize.scale
    }

    public func pointSize(_ role: PipTypeRole) -> Double {
        PipTypography.pointSize(role: role, scale: scale)
    }

    public func animationSeconds(_ kind: PipMotionKind = .standard) -> Double {
        PipMotion.duration(for: kind, reduceMotion: reduceMotion)
    }

    /// Status is never color-only: callers pair this non-color cue with the label.
    public var usesNonColorStatusCues: Bool {
        true
    }
}
