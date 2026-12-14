import Foundation

/// Frozen constants shared with `engine/pip_core`.
public enum SchemaV1 {
    public static let version = "1.0"
    public static let maxCoordinate = 100_000.0
    public static let maxTextPayloadChars = 10_000
    public static let maxHookTimeoutMS = 5_000
    public static let maxHookMutationBytes = 1_048_576
    public static let minHookPriority = -1_000
    public static let maxHookPriority = 1_000
    public static let maxFrameBytes = 1_048_576
    public static let defaultHeartbeatMS = 5_000
    public static let maxTrackedRequests = 4_096
    public static let maxEventLog = 4_096
}

public func require(_ condition: Bool, _ message: @autoclosure () -> String) throws {
    if !condition {
        throw SchemaValidationError.invalid(message())
    }
}

public func isHex64(_ value: String) -> Bool {
    guard value.count == 64 else { return false }
    return value.allSatisfy { character in
        ("0"..."9").contains(character) || ("a"..."f").contains(character)
    }
}

public func isNonEmpty(_ value: String, maxLength: Int) -> Bool {
    !value.isEmpty && value.count <= maxLength
}

public func isUnique<T: Hashable>(_ values: [T]) -> Bool {
    Set(values).count == values.count
}
