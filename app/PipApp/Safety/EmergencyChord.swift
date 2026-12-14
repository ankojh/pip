// Configurable global emergency chord.
//
// The chord is matched ephemerally inside the listen-only tap callback: the event's
// modifier flags and virtual key are compared for the duration of one call and are
// never copied into an observation, health record, trace or export. This file is the
// only place that holds a chord identity; `TakeoverEventTap.swift` deliberately has
// no keycode or character field.
//
// The default global chord is ⌃⌥⌘Esc. `⌘.` remains the in-app stop chord owned by the
// UI keyboard ladder; the global chord is the hardware-priority path that still works
// when the app is not key.

import CoreGraphics
import Foundation

public struct EmergencyChord: Equatable, Sendable {
    public let modifiers: Set<HeldModifier>
    public let keyIdentity: UInt16

    public init(modifiers: Set<HeldModifier>, keyIdentity: UInt16) {
        self.modifiers = modifiers
        self.keyIdentity = keyIdentity
    }

    /// ⌃⌥⌘Esc — three modifiers make accidental triggering unlikely while staying
    /// reachable one-handed.
    public static let defaultChord = EmergencyChord(
        modifiers: [.control, .option, .command],
        keyIdentity: 53
    )
}

public protocol EmergencyChordMatching: AnyObject {
    func matches(flags: CGEventFlags, keyIdentity: UInt16) -> Bool
}

public final class EmergencyChordMatcher: EmergencyChordMatching {
    public let chord: EmergencyChord

    public init(chord: EmergencyChord = .defaultChord) {
        self.chord = chord
    }

    public func matches(flags: CGEventFlags, keyIdentity: UInt16) -> Bool {
        guard keyIdentity == chord.keyIdentity else { return false }
        let tracked = HeldModifier.allCases.reduce(CGEventFlags(rawValue: 0)) {
            $0.union($1.cgFlag)
        }
        let required = chord.modifiers.reduce(CGEventFlags(rawValue: 0)) {
            $0.union($1.cgFlag)
        }
        return flags.intersection(tracked) == required
    }
}
