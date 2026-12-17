import XCTest
import PipShell

final class PipThemeContrastTests: XCTestCase {
    func testPipThemeBodyContrastMeetsMinimum() {
        for appearance in PipAppearance.allCases {
            let tokens = PipPaletteTokens.resolve(appearance)
            XCTAssertTrue(
                tokens.contrastAudit().isEmpty,
                "\(appearance) palette has failures: \(tokens.contrastAudit())"
            )
            for pair in tokens.bodyContrastPairs {
                XCTAssertGreaterThanOrEqual(
                    pair.measuredRatio,
                    PipPaletteTokens.minimumBodyContrast,
                    "\(appearance) / \(pair.usage) is \(pair.measuredRatio):1"
                )
            }
        }
    }

    func testDocumentedPaletteHexValuesAreThePlanTokens() {
        XCTAssertEqual(PipPaletteTokens.light.canvas.hex, "#F5F3EC")
        XCTAssertEqual(PipPaletteTokens.light.panel.hex, "#FFFEFA")
        XCTAssertEqual(PipPaletteTokens.light.ink.hex, "#20231F")
        XCTAssertEqual(PipPaletteTokens.light.muted.hex, "#5A605B")
        XCTAssertEqual(PipPaletteTokens.light.accent.hex, "#A53C12")
        XCTAssertEqual(PipPaletteTokens.dark.canvas.hex, "#171A19")
        XCTAssertEqual(PipPaletteTokens.dark.panel.hex, "#222625")
        XCTAssertEqual(PipPaletteTokens.dark.ink.hex, "#F5F3EC")
        XCTAssertEqual(PipPaletteTokens.dark.muted.hex, "#B3BBB4")
        XCTAssertEqual(PipPaletteTokens.dark.accent.hex, "#FF995E")
    }

    func testContrastRatioIsSymmetricAndKnownValuesMatch() {
        let light = PipPaletteTokens.light
        let inkOnPanel = light.ink.contrastRatio(against: light.panel)
        XCTAssertEqual(inkOnPanel, 15.75, accuracy: 0.01)
        XCTAssertEqual(
            light.panel.contrastRatio(against: light.ink),
            inkOnPanel,
            accuracy: 0.0001
        )
        XCTAssertEqual(
            light.muted.contrastRatio(against: light.panel),
            6.39,
            accuracy: 0.01
        )
    }

    func testDynamicTypeScalingIsMonotonicAndRespectsBaseSizes() {
        let sizes = PipTypeSizeClass.allCases
        let scales = sizes.map(\.scale)
        XCTAssertEqual(scales, scales.sorted(), "text scaling must never shrink as size grows")
        XCTAssertEqual(PipTypography.pointSize(role: .body, typeSize: .large), 15.0, accuracy: 0.001)
        XCTAssertEqual(PipTypography.pointSize(role: .metadata, typeSize: .large), 12.5, accuracy: 0.001)
        XCTAssertEqual(PipTypography.pointSize(role: .title, typeSize: .large), 22.0, accuracy: 0.001)
        XCTAssertGreaterThan(
            PipTypography.pointSize(role: .body, typeSize: .accessibility5),
            PipTypography.pointSize(role: .body, typeSize: .large)
        )
        XCTAssertTrue(PipTypeSizeClass.accessibility3.isAccessibilitySize)
        XCTAssertFalse(PipTypeSizeClass.large.isAccessibilitySize)
    }

    func testMonospacedRolesUseTabularDigits() {
        XCTAssertTrue(PipTypeRole.monospaced.usesTabularDigits)
        XCTAssertTrue(PipTypeRole.metadata.usesTabularDigits)
        XCTAssertFalse(PipTypeRole.body.usesTabularDigits)
    }

    func testReducedMotionCollapsesEveryTransitionAndStoppedRunsDoNotAnimate() {
        for kind in PipMotionKind.allCases {
            XCTAssertEqual(PipMotion.duration(for: kind, reduceMotion: true), 0)
            XCTAssertGreaterThan(PipMotion.duration(for: kind, reduceMotion: false), 0)
            XCTAssertEqual(
                PipMotion.duration(for: kind, reduceMotion: false, running: false),
                0
            )
        }
        // PLAN §02: 120–180 ms for depth/focus changes.
        XCTAssertGreaterThanOrEqual(PipMotion.depthSeconds, 0.12)
        XCTAssertLessThanOrEqual(PipMotion.depthSeconds, 0.18)
    }

    func testResolvedThemeWiresStatusCuesAndRhythmTokens() {
        let theme = PipResolvedTheme(
            appearance: .dark,
            typeSize: .xxLarge,
            reduceMotion: true
        )
        XCTAssertEqual(theme.palette.appearance, .dark)
        XCTAssertTrue(theme.usesNonColorStatusCues)
        XCTAssertEqual(theme.animationSeconds(), 0)
        XCTAssertGreaterThan(theme.pointSize(.body), 15)
        XCTAssertEqual(PipSpacing.base, 4)
        XCTAssertEqual(PipSpacing.betweenControls, 16)
        XCTAssertEqual(PipSpacing.betweenSections, 24)
    }

    func testAllColorSchemePresetsMeetBodyContrastFloor() {
        for preset in PipColorSchemePreset.allCases {
            for appearance in PipAppearance.allCases {
                let tokens = PipPaletteTokens.resolve(appearance, preset: preset)
                XCTAssertTrue(
                    tokens.contrastAudit().isEmpty,
                    "\(preset.rawValue)/\(appearance) palette has failures: \(tokens.contrastAudit())"
                )
                for pair in tokens.bodyContrastPairs {
                    XCTAssertGreaterThanOrEqual(
                        pair.measuredRatio,
                        PipPaletteTokens.minimumBodyContrast,
                        "\(preset.rawValue)/\(appearance) / \(pair.usage) is \(pair.measuredRatio):1"
                    )
                }
            }
        }
    }

    func testDefaultColorSchemePresetIsLinearAndAppearancePreferenceResolves() {
        XCTAssertEqual(PipColorSchemePreset.defaultPreset, .linear)
        let darkTheme = PipResolvedTheme(appearance: .dark)
        XCTAssertEqual(darkTheme.preset, .linear)
        XCTAssertEqual(darkTheme.palette, PipPaletteTokens.linearDark)
        XCTAssertEqual(PipAppearancePreference.system.resolvedAppearance(system: .dark), .dark)
        XCTAssertEqual(PipAppearancePreference.dark.resolvedAppearance(system: .light), .dark)
        XCTAssertEqual(PipAppearancePreference.light.resolvedAppearance(system: .dark), .light)
    }
}
