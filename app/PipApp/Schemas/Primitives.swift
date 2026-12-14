// Geometry and the common schema stamp.

public struct Point: Codable, Equatable, StrictRecord {
    public let x: Double
    public let y: Double

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case x, y
    }

    public func validate() throws {
        try require(x >= 0 && x <= SchemaV1.maxCoordinate, "point.x outside [0, 100000]")
        try require(y >= 0 && y <= SchemaV1.maxCoordinate, "point.y outside [0, 100000]")
    }
}

public struct Size: Codable, Equatable, StrictRecord {
    public let width: Double
    public let height: Double

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case width, height
    }

    public func validate() throws {
        try require(width > 0 && width <= SchemaV1.maxCoordinate, "size.width must be > 0")
        try require(height > 0 && height <= SchemaV1.maxCoordinate, "size.height must be > 0")
    }
}

public struct Region: Codable, Equatable, StrictRecord {
    public let x: Double
    public let y: Double
    public let width: Double
    public let height: Double

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case x, y, width, height
    }

    public func validate() throws {
        try require(x >= 0 && x <= SchemaV1.maxCoordinate, "region.x outside [0, 100000]")
        try require(y >= 0 && y <= SchemaV1.maxCoordinate, "region.y outside [0, 100000]")
        try require(width > 0 && width <= SchemaV1.maxCoordinate, "region.width must be > 0")
        try require(height > 0 && height <= SchemaV1.maxCoordinate, "region.height must be > 0")
    }

    /// Inclusive-edge containment, matching `Region.contains` in Python.
    public func contains(_ point: Point) -> Bool {
        x <= point.x && point.x <= x + width
            && y <= point.y && point.y <= y + height
    }
}

public struct SchemaStamp: Codable, Equatable, StrictRecord {
    public let schemaVersion: String

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
    }
}
