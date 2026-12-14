import Foundation

/// Strict decode helper shared by every Schema v1 record.
///
/// Python forbids unknown keys (`extra="forbid"`). Swift's synthesized Codable
/// ignores them, so records declare their `CodingKeys` as `CaseIterable` and the
/// golden decoder rejects any top-level key outside `wireKeys` before decoding.
public protocol StrictRecord: Decodable {
    associatedtype CodingKeys: CodingKey & CaseIterable & RawRepresentable
        where CodingKeys.RawValue == String
}

public extension StrictRecord {
    static var wireKeys: Set<String> {
        Set(CodingKeys.allCases.map(\.rawValue))
    }
}

public enum SchemaValidationError: Error, Equatable, CustomStringConvertible {
    case invalid(String)
    case unknownModel(String)

    public var description: String {
        switch self {
        case .invalid(let message): return "invalid schema record: \(message)"
        case .unknownModel(let model): return "unknown golden model: \(model)"
        }
    }
}

/// Recursive JSON value used by open-ended event and envelope payloads.
public enum JSONValue: Codable, Equatable {
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Int.self) {
            self = .int(value)
        } else if let value = try? container.decode(Double.self) {
            self = .double(value)
        } else if let value = try? container.decode(String.self) {
            self = .string(value)
        } else if let value = try? container.decode([JSONValue].self) {
            self = .array(value)
        } else if let value = try? container.decode([String: JSONValue].self) {
            self = .object(value)
        } else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "value is not a JSON scalar, array or object"
            )
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .null: try container.encodeNil()
        case .bool(let value): try container.encode(value)
        case .int(let value): try container.encode(value)
        case .double(let value): try container.encode(value)
        case .string(let value): try container.encode(value)
        case .array(let value): try container.encode(value)
        case .object(let value): try container.encode(value)
        }
    }
}

/// Non-recursive JSON scalar used by typed configuration values.
public enum JSONScalar: Codable, Equatable {
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Int.self) {
            self = .int(value)
        } else if let value = try? container.decode(Double.self) {
            self = .double(value)
        } else if let value = try? container.decode(String.self) {
            self = .string(value)
        } else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "value is not a JSON scalar"
            )
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .null: try container.encodeNil()
        case .bool(let value): try container.encode(value)
        case .int(let value): try container.encode(value)
        case .double(let value): try container.encode(value)
        case .string(let value): try container.encode(value)
        }
    }
}

/// Explicit absence marker: a reason, optional hints and no value member at all.
public struct AbsentField: Codable, Equatable, StrictRecord {
    public let absentReason: AbsentReason
    public let typeHint: String?
    public let fieldHint: String?

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case absentReason = "absent_reason"
        case typeHint = "type_hint"
        case fieldHint = "field_hint"
    }

    public init(
        absentReason: AbsentReason,
        typeHint: String? = nil,
        fieldHint: String? = nil
    ) {
        self.absentReason = absentReason
        self.typeHint = typeHint
        self.fieldHint = fieldHint
    }
}

/// `AbsentString` / `AbsentInt` / `AbsentFloat` / `AbsentBool` on the wire: either a
/// real value or an explicit absent marker. A consumer can never read `0` or `""`
/// where the runtime had nothing truthful to report.
public enum MaybeAbsent<T: Codable & Equatable>: Codable, Equatable {
    case value(T)
    case absent(AbsentField)

    public init(from decoder: Decoder) throws {
        // `left_to_right` union on the Python side: try the concrete value first,
        // then the explicit absence marker.
        if let value = try? T(from: decoder) {
            self = .value(value)
            return
        }
        self = .absent(try AbsentField(from: decoder))
    }

    public func encode(to encoder: Encoder) throws {
        switch self {
        case .value(let value): try value.encode(to: encoder)
        case .absent(let field): try field.encode(to: encoder)
        }
    }

    public var resolved: T? {
        if case .value(let value) = self { return value }
        return nil
    }

    public var isAbsent: Bool {
        if case .absent = self { return true }
        return false
    }
}

public typealias AbsentString = MaybeAbsent<String>
public typealias AbsentInt = MaybeAbsent<Int>
public typealias AbsentFloat = MaybeAbsent<Double>
public typealias AbsentBool = MaybeAbsent<Bool>
