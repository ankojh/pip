// Schema v1 typed configuration catalog (PLAN §06). One catalog powers every
// surface; a control without a real reset rule is not shippable.

public struct NumericBounds: Codable, Equatable, StrictRecord {
    public let minimum: Double
    public let maximum: Double
    public let unit: AbsentString

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case minimum, maximum, unit
    }

    public func validate() throws {
        try require(maximum > minimum, "numeric bounds require maximum > minimum")
    }
}

public struct ConfigItem: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let itemId: String
    public let label: String
    public let stage: ConfigStage
    public let disclosureLevel: DisclosureLevel
    public let valueType: ConfigValueType
    public let defaultValue: JSONScalar
    public let bounds: NumericBounds?
    public let choices: [JSONScalar]?
    public let capabilityGates: [String]
    public let resetRule: ConfigResetRule
    public let effectScope: EffectScope
    public let tooltip: String
    public let dependencies: [String]

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case itemId = "item_id"
        case label, stage
        case disclosureLevel = "disclosure_level"
        case valueType = "value_type"
        case defaultValue = "default_value"
        case bounds, choices
        case capabilityGates = "capability_gates"
        case resetRule = "reset_rule"
        case effectScope = "effect_scope"
        case tooltip, dependencies
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(itemId, maxLength: 64), "item_id must be 1..64 characters")
        try require(isNonEmpty(label, maxLength: 64), "label must be 1..64 characters")
        try require(isNonEmpty(tooltip, maxLength: 400), "tooltip must be 1..400 characters")
        try require(capabilityGates.count <= 16, "capability_gates is limited to 16 entries")
        try require(dependencies.count <= 16, "dependencies is limited to 16 entries")
        try require(resetRule != .notResettable, "every control must declare a real reset rule")

        if valueType == .enumeration {
            guard let choices, !choices.isEmpty else {
                throw SchemaValidationError.invalid("an enum control requires a non-empty choices list")
            }
            try require(choices.contains(defaultValue), "enum default_value must be one of choices")
        } else {
            try require(choices == nil, "only enum controls may declare choices")
        }

        if valueType == .int || valueType == .float {
            guard let bounds else {
                throw SchemaValidationError.invalid("numeric controls require bounds")
            }
            try bounds.validate()
            switch defaultValue {
            case .int(let value):
                try require(Double(value) >= bounds.minimum && Double(value) <= bounds.maximum, "default_value lies outside declared bounds")
            case .double(let value):
                try require(value >= bounds.minimum && value <= bounds.maximum, "default_value lies outside declared bounds")
            default:
                throw SchemaValidationError.invalid("numeric controls require a numeric default_value")
            }
        } else {
            try require(bounds == nil, "only numeric controls may declare bounds")
        }

        if valueType == .bool {
            guard case .bool = defaultValue else {
                throw SchemaValidationError.invalid("bool controls require a bool default_value")
            }
        }
        if valueType == .string {
            guard case .string = defaultValue else {
                throw SchemaValidationError.invalid("string controls require a str default_value")
            }
        }
        if disclosureLevel == .l1 && (effectScope == .modelReload || effectScope == .newRun) {
            try require(false, "an L1 quick control must take effect for the next prediction or step")
        }
    }
}

public struct ConfigCatalog: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let catalogVersion: String
    public let items: [ConfigItem]

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case catalogVersion = "catalog_version"
        case items
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(!items.isEmpty && items.count <= 1_000, "config catalog must hold 1..1000 items")
        try require(isUnique(items.map(\.itemId)), "duplicate item_id in config catalog")
        let known = Set(items.map(\.itemId))
        for item in items {
            try item.validate()
            for dependency in item.dependencies {
                try require(known.contains(dependency), "control \(item.itemId) depends on unknown control \(dependency)")
            }
        }
    }

    public func item(_ itemId: String) -> ConfigItem? {
        items.first { $0.itemId == itemId }
    }
}

public struct DisabledControl: Codable, Equatable, StrictRecord {
    public let itemId: String
    public let reason: String

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case itemId = "item_id"
        case reason
    }

    public func validate() throws {
        try require(isNonEmpty(itemId, maxLength: 64), "disabled control item_id must be 1..64 characters")
        try require(isNonEmpty(reason, maxLength: 400), "disabled control reason must be 1..400 characters")
    }
}

public struct ConfigSnapshot: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let snapshotId: String
    public let catalogVersion: String
    public let profileId: AbsentString
    public let createdAtMonotonicMS: Int
    public let requestedValues: [String: JSONScalar]
    public let effectiveValues: [String: JSONScalar]
    public let disabledControls: [DisabledControl]
    public let migratedFields: [String]
    public let skippedFields: [String]

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case snapshotId = "snapshot_id"
        case catalogVersion = "catalog_version"
        case profileId = "profile_id"
        case createdAtMonotonicMS = "created_at_monotonic_ms"
        case requestedValues = "requested_values"
        case effectiveValues = "effective_values"
        case disabledControls = "disabled_controls"
        case migratedFields = "migrated_fields"
        case skippedFields = "skipped_fields"
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(snapshotId, maxLength: 64), "snapshot_id must be 1..64 characters")
        try require(createdAtMonotonicMS >= 0, "created_at_monotonic_ms must be non-negative")
        try require(disabledControls.count <= 256, "disabled_controls is limited to 256 entries")
        let disabled = Set(disabledControls.map(\.itemId))
        let effective = Set(effectiveValues.keys)
        try require(disabled.isDisjoint(with: effective), "disabled controls cannot also have effective values")
        let unknownRequested = Set(requestedValues.keys).subtracting(effective).subtracting(disabled)
        try require(unknownRequested.isEmpty, "requested values were neither applied nor recorded as disabled: \(unknownRequested.sorted())")
        try require(isUnique(disabledControls.map(\.itemId)), "duplicate disabled control item_id")
        for control in disabledControls { try control.validate() }
    }
}
