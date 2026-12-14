// Native recomputation of the exact proposal target/payload hashes.
//
// Python binds an ApprovalGrant to `proposal_target_hash(proposal)` and
// `proposal_payload_hash(proposal)`: SHA-256 of the canonical JSON dump of the
// `ProposalTarget` / `ActionPayload` model (sorted keys, compact separators,
// `ensure_ascii=False`, no NaN/Infinity). The native gate recomputes the same bytes
// immediately before posting, so a post-grant mutation of the target, payload,
// display, key chord or text is rejected natively rather than only in Python.
//
// The serializer covers exactly the frozen Schema v1 target/payload shapes. It is
// deliberately hand-written: `JSONEncoder` output is not stable enough to reproduce
// Python's float and escaping rules across platforms.

import Foundation
import PipSchema

public enum CanonicalProposalHashError: Error, Equatable, CustomStringConvertible {
    case nonFiniteNumber(Double)
    case unsupportedAbsentValue(String)

    public var description: String {
        switch self {
        case .nonFiniteNumber(let value):
            return "canonical JSON cannot represent non-finite number \(value)"
        case .unsupportedAbsentValue(let name):
            return "canonical JSON cannot encode \(name)"
        }
    }
}

public enum CanonicalProposalHash {
    // MARK: Public API

    public static func targetHash(_ target: ProposalTarget?) throws -> String {
        PipDigest.sha256Hex(try canonicalTargetJSON(target))
    }

    public static func payloadHash(_ payload: ActionPayload?) throws -> String {
        PipDigest.sha256Hex(try canonicalPayloadJSON(payload))
    }

    public static func canonicalTargetJSON(_ target: ProposalTarget?) throws -> String {
        guard let target else { return "null" }
        var keys: [(String, String)] = []
        keys.append(("coordinates", try targetPointJSON(target.coordinates)))
        keys.append(("element_ref", try elementRefJSON(target.elementRef)))
        keys.append(("region", regionJSON(target.region)))
        return object(keys)
    }

    public static func canonicalPayloadJSON(_ payload: ActionPayload?) throws -> String {
        guard let payload else { return "null" }
        return object([
            ("duration_ms", try absentIntJSON(payload.durationMS)),
            ("keys", stringArrayJSON(payload.keys)),
            ("scroll_dx", try absentFloatJSON(payload.scrollDx)),
            ("scroll_dy", try absentFloatJSON(payload.scrollDy)),
            ("text", try absentStringJSON(payload.text))
        ])
    }

    // MARK: Nested records

    private static func targetPointJSON(_ point: TargetPoint?) throws -> String {
        guard let point else { return "null" }
        return object([
            ("display_bounds", regionJSON(point.displayBounds)),
            ("display_id", string(point.displayId)),
            ("point", object([("x", try number(point.point.x)), ("y", try number(point.point.y))])),
            ("space", string(point.space.rawValue))
        ])
    }

    private static func elementRefJSON(_ ref: ElementRef?) throws -> String {
        guard let ref else { return "null" }
        return object([
            ("bounds", regionJSON(ref.bounds)),
            ("identifier", string(ref.identifier)),
            ("ref_type", string(ref.refType)),
            ("role", try absentStringJSON(ref.role))
        ])
    }

    private static func regionJSON(_ region: Region?) -> String {
        guard let region else { return "null" }
        // Region values are schema-validated finite doubles, so this path cannot
        // throw; it still uses the same number formatter for byte identity.
        return object([
            ("height", numberUnchecked(region.height)),
            ("width", numberUnchecked(region.width)),
            ("x", numberUnchecked(region.x)),
            ("y", numberUnchecked(region.y))
        ])
    }

    private static func absentStringJSON(_ value: AbsentString) throws -> String {
        switch value {
        case .value(let text):
            return string(text)
        case .absent(let field):
            return try absentFieldJSON(field)
        }
    }

    private static func absentIntJSON(_ value: AbsentInt) throws -> String {
        switch value {
        case .value(let numberValue):
            return String(numberValue)
        case .absent(let field):
            return try absentFieldJSON(field)
        }
    }

    private static func absentFloatJSON(_ value: AbsentFloat) throws -> String {
        switch value {
        case .value(let numberValue):
            return try number(numberValue)
        case .absent(let field):
            return try absentFieldJSON(field)
        }
    }

    private static func absentFieldJSON(_ field: AbsentField) throws -> String {
        // Python's `AbsentField` dump includes all three fields; absent optional
        // hints become JSON null.
        object([
            ("absent_reason", string(field.absentReason.rawValue)),
            ("field_hint", field.fieldHint.map(string) ?? "null"),
            ("type_hint", field.typeHint.map(string) ?? "null")
        ])
    }

    private static func stringArrayJSON(_ values: [String]?) -> String {
        guard let values else { return "null" }
        return "[" + values.map(string).joined(separator: ",") + "]"
    }

    // MARK: Canonical primitives

    /// Keys are emitted in lexicographic order regardless of call order.
    private static func object(_ pairs: [(String, String)]) -> String {
        let sorted = pairs.sorted { $0.0 < $1.0 }
        let body = sorted.map { "\(string($0.0)):\($0.1)" }.joined(separator: ",")
        return "{" + body + "}"
    }

    private static func string(_ value: String) -> String {
        var output = "\""
        for scalar in value.unicodeScalars {
            switch scalar {
            case "\"": output += "\\\""
            case "\\": output += "\\\\"
            case "\u{08}": output += "\\b"
            case "\u{0C}": output += "\\f"
            case "\n": output += "\\n"
            case "\r": output += "\\r"
            case "\t": output += "\\t"
            default:
                if scalar.value < 0x20 {
                    output += String(format: "\\u%04x", scalar.value)
                } else {
                    output.unicodeScalars.append(scalar)
                }
            }
        }
        output += "\""
        return output
    }

    private static func number(_ value: Double) throws -> String {
        guard value.isFinite else { throw CanonicalProposalHashError.nonFiniteNumber(value) }
        return numberUnchecked(value)
    }

    /// Python's `json.dumps` uses the shortest round-tripping float repr and keeps a
    /// trailing `.0`. Swift's `String(Double)` is also shortest round-trip; the
    /// schema bounds every hashed float (coordinates, regions, scroll deltas) far
    /// from exponent-formatting thresholds, and any residual mismatch fails the
    /// native hash check closed rather than posting a mismatched effect.
    private static func numberUnchecked(_ value: Double) -> String {
        var text = String(value)
        if !text.contains(".") && !text.contains("e") && !text.contains("E") {
            text += ".0"
        }
        return text
    }
}
