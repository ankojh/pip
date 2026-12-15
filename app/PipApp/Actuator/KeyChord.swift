// Typed keyboard chord decoding.
//
// `ActionPayload.keys` is a bounded list of printable tokens such as `["cmd", "shift",
// "t"]` or `["cmd+shift+t"]`. This decoder turns them into one modifier set plus one
// virtual key. Unknown keys are rejected before any event is posted, so an
// unsupported proposal fails explicitly instead of typing something else.

import Foundation

public enum KeyChordError: Error, Equatable, CustomStringConvertible {
    case empty
    case tooManyKeys
    case unknownToken(String)
    case modifierOnly
    case multipleNonModifierKeys
    case unsupportedCharacter(String)

    public var description: String {
        switch self {
        case .empty:
            return "a key chord needs at least one key"
        case .tooManyKeys:
            return "a key chord is limited to 8 tokens"
        case .unknownToken(let token):
            return "unknown key token \(token)"
        case .modifierOnly:
            return "a key chord needs a non-modifier key"
        case .multipleNonModifierKeys:
            return "a key chord may contain exactly one non-modifier key"
        case .unsupportedCharacter(let token):
            return "unsupported key character \(token)"
        }
    }
}

public struct KeyboardStroke: Equatable, Sendable {
    public let modifiers: Set<HeldModifier>
    public let keyCode: UInt16

    public init(modifiers: Set<HeldModifier>, keyCode: UInt16) {
        self.modifiers = modifiers
        self.keyCode = keyCode
    }
}

public enum KeyChordDecoder {
    public static let maxTokens = 8

    /// Splits every token on `+`, lowercases, and requires exactly one non-modifier.
    public static func decode(keys: [String]) throws -> KeyboardStroke {
        guard !keys.isEmpty else { throw KeyChordError.empty }
        guard keys.count <= maxTokens else { throw KeyChordError.tooManyKeys }

        var modifiers: Set<HeldModifier> = []
        var keyCode: UInt16?
        var tokenCount = 0

        for raw in keys {
            for piece in raw.split(separator: "+", omittingEmptySubsequences: false) {
                tokenCount += 1
                guard tokenCount <= maxTokens else { throw KeyChordError.tooManyKeys }
                let token = String(piece).trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                guard !token.isEmpty else { throw KeyChordError.unknownToken(String(piece)) }
                if let modifier = modifier(for: token) {
                    modifiers.insert(modifier)
                    continue
                }
                guard keyCode == nil else { throw KeyChordError.multipleNonModifierKeys }
                guard let code = KeyChordDecoder.keyCode(for: token) else {
                    throw KeyChordError.unknownToken(token)
                }
                keyCode = code
            }
        }
        guard let keyCode else { throw KeyChordError.modifierOnly }
        return KeyboardStroke(modifiers: modifiers, keyCode: keyCode)
    }

    // MARK: Names

    private static func modifier(for token: String) -> HeldModifier? {
        switch token {
        case "cmd", "command", "meta", "⌘": return .command
        case "shift", "⇧": return .shift
        case "opt", "option", "alt", "⌥": return .option
        case "ctrl", "control", "⌃": return .control
        case "fn", "function": return .function
        default: return nil
        }
    }

    private static func keyCode(for token: String) -> UInt16? {
        if let named = namedKeyCodes[token] { return named }
        guard token.count == 1, let scalar = token.unicodeScalars.first else { return nil }
        if let character = characterKeyCodes[scalar] { return character }
        return nil
    }

    private static let namedKeyCodes: [String: UInt16] = [
        "return": 36, "enter": 36,
        "tab": 48,
        "space": 49, "spacebar": 49,
        "delete": 51, "backspace": 51,
        "escape": 53, "esc": 53,
        "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97,
        "f7": 98, "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111,
        "f13": 105, "f14": 107, "f15": 113, "f16": 106, "f17": 64, "f18": 79,
        "f19": 80, "f20": 90,
        "home": 115, "end": 119, "pageup": 116, "page_up": 116,
        "pagedown": 121, "page_down": 121,
        "forwarddelete": 117, "forward_delete": 117,
        "left": 123, "right": 124, "down": 125, "up": 126,
        "arrowleft": 123, "arrowright": 124, "arrowdown": 125, "arrowup": 126
    ]

    /// Printable US-layout virtual key codes. The action schema only admits ASCII
    /// printable keys; arbitrary Unicode text goes through `type_text`, which uses
    /// Unicode keyboard events instead of a key-code layout.
    private static let characterKeyCodes: [Unicode.Scalar: UInt16] = [
        "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7,
        "c": 8, "v": 9, "b": 11, "q": 12, "w": 13, "e": 14, "r": 15,
        "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22,
        "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28, "0": 29,
        "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "l": 37,
        "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44,
        "n": 45, "m": 46, ".": 47, "`": 50
    ]
}
