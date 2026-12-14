// L3 Stage Tuning catalog model (M1·3, PLAN §02 L3 and §06 Customization).
//
// This file is the Swift half of the shared typed catalog. It decodes the exact
// JSON document the Python engine exports (`pip_core.catalog.export_catalog_json`)
// and keeps three things separate, as the product requires:
//
// * the *baseline* (active profile) values — never mutated by a draft;
// * the *draft* values the user is editing;
// * the *resolution* (requested vs. effective) the probed backend actually honors,
//   including disabled controls with their explicit capability reason.
//
// `L3StageCapAudit` proves the PLAN §02 minimalism budget: at most five common
// controls per stage above the collapsed `Advanced / Raw (N more)` fold.
//
// The embedded `catalogJSON` literal is generated from the Python catalog; the
// Python parity test (`tests/customization/test_swift_l3_parity.py`) fails if the
// two ever drift.

import Foundation
import PipSchema

// MARK: - JSON scalar accessors

public extension JSONScalar {
    /// Integer value when the scalar is an integer (never a bool).
    var l3IntValue: Int? {
        if case .int(let value) = self { return value }
        return nil
    }

    /// Numeric value for sliders and numeric entry.
    var l3DoubleValue: Double? {
        switch self {
        case .int(let value): return Double(value)
        case .double(let value): return value
        default: return nil
        }
    }

    /// True only for an actual boolean scalar.
    var l3IsBool: Bool {
        if case .bool = self { return true }
        return false
    }

    /// Text value for enum/string controls.
    var l3StringValue: String? {
        if case .string(let value) = self { return value }
        return nil
    }
}

// MARK: - Catalog document

public struct L3NumericBounds: Decodable, Equatable {
    public let minimum: Double
    public let maximum: Double
    public let unit: String?

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case minimum, maximum, unit
    }

    public init(minimum: Double, maximum: Double, unit: String?) {
        self.minimum = minimum
        self.maximum = maximum
        self.unit = unit
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        minimum = try container.decode(Double.self, forKey: .minimum)
        maximum = try container.decode(Double.self, forKey: .maximum)
        // The strict schema models `unit` as an absent-able string; the UI document
        // always writes a plain string, and an absent marker decodes to nil.
        unit = try? container.decode(String.self, forKey: .unit)
    }
}

public struct L3Control: Decodable, Equatable, Identifiable {
    public let schemaVersion: String
    public let itemId: String
    public let label: String
    public let stage: ConfigStage
    public let disclosureLevel: DisclosureLevel
    public let valueType: ConfigValueType
    public let defaultValue: JSONScalar
    public let bounds: L3NumericBounds?
    public let choices: [JSONScalar]?
    public let capabilityGates: [String]
    public let resetRule: ConfigResetRule
    public let effectScope: EffectScope
    public let tooltip: String
    public let dependencies: [String]
    public let displayOrder: Int
    public let impact: String
    public let unavailableChoices: [String: String]

    public var id: String { itemId }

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
        case displayOrder = "display_order"
        case impact
        case unavailableChoices = "unavailable_choices"
    }

    /// True when this control is a plain numeric knob (slider + numeric entry).
    public var isNumeric: Bool {
        valueType == .int || valueType == .float
    }

    /// True when the Advanced fold hides this control.
    public var isAdvanced: Bool {
        disclosureLevel == .l3Advanced || disclosureLevel == .l4
    }
}

public struct L3StageDescriptor: Decodable, Equatable, Identifiable {
    public let stage: ConfigStage
    public let label: String
    public let order: Int
    public let commonCount: Int
    public let advancedCount: Int

    public var id: String { stage.rawValue }

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case stage, label, order
        case commonCount = "common_count"
        case advancedCount = "advanced_count"
    }

    public init(
        stage: ConfigStage,
        label: String,
        order: Int,
        commonCount: Int,
        advancedCount: Int
    ) {
        self.stage = stage
        self.label = label
        self.order = order
        self.commonCount = commonCount
        self.advancedCount = advancedCount
    }
}

public struct L3FooterAction: Decodable, Equatable, Identifiable {
    public let actionId: String
    public let label: String
    public let requiresPaused: Bool
    public let dispatchesInput: Bool
    public let detail: String

    public var id: String { actionId }

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case actionId = "action_id"
        case label
        case requiresPaused = "requires_paused"
        case dispatchesInput = "dispatches_input"
        case detail
    }
}

public struct L3ProfileDefinition: Decodable, Equatable, Identifiable {
    public let profileId: String
    public let name: String
    public let description: String
    public let values: [String: JSONScalar]

    public var id: String { profileId }

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case profileId = "profile_id"
        case name, description, values
    }
}

public struct L3CatalogDocument: Decodable, Equatable {
    public let schemaVersion: String
    public let catalogVersion: String
    public let maxCommonControlsPerStage: Int
    public let stages: [L3StageDescriptor]
    public let controls: [L3Control]
    public let actionFooter: [L3FooterAction]
    public let profiles: [L3ProfileDefinition]

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case catalogVersion = "catalog_version"
        case maxCommonControlsPerStage = "max_common_controls_per_stage"
        case stages, controls
        case actionFooter = "action_footer"
        case profiles
    }

    public init(
        schemaVersion: String,
        catalogVersion: String,
        maxCommonControlsPerStage: Int,
        stages: [L3StageDescriptor],
        controls: [L3Control],
        actionFooter: [L3FooterAction],
        profiles: [L3ProfileDefinition]
    ) {
        self.schemaVersion = schemaVersion
        self.catalogVersion = catalogVersion
        self.maxCommonControlsPerStage = maxCommonControlsPerStage
        self.stages = stages
        self.controls = controls
        self.actionFooter = actionFooter
        self.profiles = profiles
    }

    /// Honest placeholder when the compiled-in document cannot be decoded.
    public static let empty = L3CatalogDocument(
        schemaVersion: "1.0",
        catalogVersion: "0.0.0",
        maxCommonControlsPerStage: L3StageCapAudit.maxCommonControlsPerStage,
        stages: [],
        controls: [],
        actionFooter: [],
        profiles: []
    )

    public var isAvailable: Bool { !controls.isEmpty }

    public func control(_ itemId: String) -> L3Control? {
        controls.first { $0.itemId == itemId }
    }

    public var orderedStages: [L3StageDescriptor] {
        stages.sorted { $0.order < $1.order }
    }
}

// MARK: - Stage cap audit

public struct L3StageCapViolation: Equatable {
    public let stage: ConfigStage
    public let commonCount: Int
    public let limit: Int
}

public enum L3StageCapAudit {
    /// PLAN §02: at most five common controls per stage above the Advanced fold.
    public static let maxCommonControlsPerStage = 5

    public static func commonControls(
        in document: L3CatalogDocument,
        stage: ConfigStage
    ) -> [L3Control] {
        document.controls
            .filter {
                $0.stage == stage
                    && ($0.disclosureLevel == .l1 || $0.disclosureLevel == .l3Common)
            }
            .sorted { $0.displayOrder < $1.displayOrder }
    }

    public static func advancedControls(
        in document: L3CatalogDocument,
        stage: ConfigStage
    ) -> [L3Control] {
        document.controls
            .filter { $0.stage == stage && $0.isAdvanced }
            .sorted { $0.displayOrder < $1.displayOrder }
    }

    /// Empty means every stage respects the five-control budget.
    public static func audit(_ document: L3CatalogDocument) -> [L3StageCapViolation] {
        document.orderedStages.compactMap { descriptor in
            let count = commonControls(in: document, stage: descriptor.stage).count
            guard count > maxCommonControlsPerStage else { return nil }
            return L3StageCapViolation(
                stage: descriptor.stage,
                commonCount: count,
                limit: maxCommonControlsPerStage
            )
        }
    }
}

// MARK: - Resolution (requested vs. effective)

public enum L3ControlStatus: String, Codable, CaseIterable {
    case applied
    case capped
    case disabled
    case unavailableChoice = "unavailable_choice"
}

public struct L3ControlResolution: Decodable, Equatable {
    public let itemId: String
    public let label: String
    public let stage: ConfigStage
    public let disclosureLevel: DisclosureLevel
    public let status: L3ControlStatus
    public let requestedValue: JSONScalar?
    public let effectiveValue: JSONScalar?
    public let reason: String?
    public let absentReason: AbsentReason?
    public let capability: String?

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case itemId = "item_id"
        case label, stage
        case disclosureLevel = "disclosure_level"
        case status
        case requestedValue = "requested_value"
        case effectiveValue = "effective_value"
        case reason
        case absentReason = "absent_reason"
        case capability
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        itemId = try container.decode(String.self, forKey: .itemId)
        label = try container.decode(String.self, forKey: .label)
        stage = try container.decode(ConfigStage.self, forKey: .stage)
        disclosureLevel = try container.decode(DisclosureLevel.self, forKey: .disclosureLevel)
        status = try container.decode(L3ControlStatus.self, forKey: .status)
        requestedValue = try container.decodeIfPresent(JSONScalar.self, forKey: .requestedValue)
        effectiveValue = try container.decodeIfPresent(JSONScalar.self, forKey: .effectiveValue)
        reason = try container.decodeIfPresent(String.self, forKey: .reason)
        let absent = try container.decodeIfPresent(String.self, forKey: .absentReason)
        absentReason = absent.flatMap(AbsentReason.init(rawValue:))
        capability = try container.decodeIfPresent(String.self, forKey: .capability)
    }

    public var isEnabled: Bool { status != .disabled }
}

public struct L3ResolutionReport: Decodable, Equatable {
    public let catalogVersion: String
    public let profileId: String?
    public let adapterId: String
    public let registryKey: String
    public let resolutions: [L3ControlResolution]

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case catalogVersion = "catalog_version"
        case profileId = "profile_id"
        case adapterId = "adapter_id"
        case registryKey = "registry_key"
        case resolutions
    }

    public func resolution(_ itemId: String) -> L3ControlResolution? {
        resolutions.first { $0.itemId == itemId }
    }
}

// MARK: - Diff

public struct L3ConfigChange: Equatable {
    public let itemId: String
    public let label: String
    public let stage: ConfigStage
    public let effectScope: EffectScope
    public let before: JSONScalar
    public let after: JSONScalar
    public let beforeText: String
    public let afterText: String

    public var summary: String { "\(label): \(beforeText) → \(afterText)" }
}

public struct L3ConfigDiff: Equatable {
    public let baselineProfileId: String?
    public let changes: [L3ConfigChange]

    public var isModified: Bool { !changes.isEmpty }
    public var modifiedCount: Int { changes.count }
    public var modifiedIds: [String] { changes.map(\.itemId) }
    public var summaryLines: [String] { changes.map(\.summary) }

    public var byStage: [ConfigStage: Int] {
        var counts: [ConfigStage: Int] = [:]
        for change in changes {
            counts[change.stage, default: 0] += 1
        }
        return counts
    }

    public func changes(in stage: ConfigStage) -> [L3ConfigChange] {
        changes.filter { $0.stage == stage }
    }
}

// MARK: - Footer availability

public struct L3FooterAvailability: Equatable, Identifiable {
    public let actionId: String
    public let label: String
    public let enabled: Bool
    public let reason: String?

    public var id: String { actionId }
}

// MARK: - Value formatting

public enum L3ValueFormatter {
    public static func text(_ value: JSONScalar?, control: L3Control?) -> String {
        guard let value else { return "—" }
        switch value {
        case .null:
            return "—"
        case .bool(let flag):
            return flag ? "On" : "Off"
        case .int(let number):
            return withUnit(String(number), control)
        case .double(let number):
            let text = number.rounded() == number
                ? String(format: "%.0f", number)
                : String(format: "%.2f", number)
            return withUnit(text, control)
        case .string(let text):
            return text
        }
    }

    private static func withUnit(_ text: String, _ control: L3Control?) -> String {
        guard let unit = control?.bounds?.unit, !unit.isEmpty else { return text }
        return "\(text) \(unit)"
    }
}

// MARK: - Catalog model

public struct L3CatalogModel: Equatable {
    public let document: L3CatalogDocument
    public private(set) var selectedStage: ConfigStage
    public private(set) var baselineValues: [String: JSONScalar]
    public private(set) var draftValues: [String: JSONScalar]
    public private(set) var resolutions: [String: L3ControlResolution]

    public init(
        document: L3CatalogDocument,
        baselineValues: [String: JSONScalar],
        resolutions: [String: L3ControlResolution] = [:],
        selectedStage: ConfigStage? = nil
    ) {
        self.document = document
        self.baselineValues = baselineValues
        self.draftValues = baselineValues
        self.resolutions = resolutions
        let requested = selectedStage
            ?? document.orderedStages.first?.stage
            ?? .perception
        self.selectedStage = document.orderedStages.contains { $0.stage == requested }
            ? requested
            : (document.orderedStages.first?.stage ?? requested)
    }

    /// Decode the shared catalog document exactly as the engine exports it.
    public static func decodeDocument(_ data: Data) throws -> L3CatalogDocument {
        try JSONDecoder().decode(L3CatalogDocument.self, from: data)
    }

    /// The compiled-in document, seeded from catalog defaults.
    public static func builtIn() -> L3CatalogModel {
        let document = (try? decodeDocument(Data(catalogJSON.utf8))) ?? .empty
        let baseline = Dictionary(
            uniqueKeysWithValues: document.controls.map { ($0.itemId, $0.defaultValue) }
        )
        return L3CatalogModel(document: document, baselineValues: baseline)
    }

    public var isAvailable: Bool { document.isAvailable }
    public var catalogVersion: String { document.catalogVersion }
    public var stages: [L3StageDescriptor] { document.orderedStages }

    public var stageDescriptor: L3StageDescriptor? {
        document.stages.first { $0.stage == selectedStage }
    }

    public var stageLabel: String {
        stageDescriptor?.label ?? selectedStage.rawValue.capitalized
    }

    public func commonControls(for stage: ConfigStage) -> [L3Control] {
        L3StageCapAudit.commonControls(in: document, stage: stage)
    }

    public func advancedControls(for stage: ConfigStage) -> [L3Control] {
        L3StageCapAudit.advancedControls(in: document, stage: stage)
    }

    public var commonControls: [L3Control] { commonControls(for: selectedStage) }
    public var advancedControls: [L3Control] { advancedControls(for: selectedStage) }
    public var advancedCount: Int { advancedControls.count }

    public func control(_ itemId: String) -> L3Control? {
        document.control(itemId)
    }

    public func baselineValue(for itemId: String) -> JSONScalar {
        baselineValues[itemId] ?? control(itemId)?.defaultValue ?? .null
    }

    public func value(for itemId: String) -> JSONScalar {
        draftValues[itemId] ?? baselineValue(for: itemId)
    }

    public func resolution(for itemId: String) -> L3ControlResolution? {
        resolutions[itemId]
    }

    public func effectiveValue(for itemId: String) -> JSONScalar? {
        resolutions[itemId]?.effectiveValue
    }

    public func status(for itemId: String) -> L3ControlStatus {
        resolutions[itemId]?.status ?? .applied
    }

    public func isEnabled(_ itemId: String) -> Bool {
        resolutions[itemId]?.isEnabled ?? true
    }

    public func disabledReason(for itemId: String) -> String? {
        guard let resolution = resolutions[itemId], resolution.status == .disabled else {
            return nil
        }
        return resolution.reason
    }

    public func unavailableChoiceReason(for itemId: String, choice: String) -> String? {
        control(itemId)?.unavailableChoices[choice]
    }

    public func controlIsModified(_ itemId: String) -> Bool {
        value(for: itemId) != baselineValue(for: itemId)
    }

    @discardableResult
    public mutating func selectStage(_ stage: ConfigStage) -> Bool {
        guard document.orderedStages.contains(where: { $0.stage == stage }) else {
            return false
        }
        selectedStage = stage
        return true
    }

    @discardableResult
    public mutating func setValue(_ value: JSONScalar, for itemId: String) -> Bool {
        guard let control = control(itemId) else { return false }
        guard let canonical = canonicalValue(value, for: control) else { return false }
        draftValues[itemId] = canonical
        return true
    }

    @discardableResult
    public mutating func setNumericValue(_ value: Double, for itemId: String) -> Bool {
        guard value.isFinite, let control = control(itemId) else { return false }
        switch control.valueType {
        case .int:
            return setValue(.int(Int(value.rounded())), for: itemId)
        case .float:
            return setValue(.double(value), for: itemId)
        default:
            return false
        }
    }

    public mutating func resetField(_ itemId: String) {
        guard let control = control(itemId) else { return }
        let restored: JSONScalar = control.resetRule == .resetToDefault
            ? control.defaultValue
            : baselineValue(for: itemId)
        draftValues[itemId] = restored
    }

    public mutating func resetStage(_ stage: ConfigStage) {
        for control in document.controls where control.stage == stage {
            resetField(control.itemId)
        }
    }

    public mutating func resetAll() {
        draftValues = baselineValues
    }

    /// Merge the engine's requested/effective resolution into the UI state.
    public mutating func apply(resolution report: L3ResolutionReport) {
        var updated: [String: L3ControlResolution] = [:]
        for resolution in report.resolutions {
            updated[resolution.itemId] = resolution
        }
        resolutions = updated
    }

    public func diff() -> L3ConfigDiff {
        let changes = document.controls
            .sorted { $0.displayOrder < $1.displayOrder }
            .compactMap { control -> L3ConfigChange? in
                let before = baselineValue(for: control.itemId)
                let after = value(for: control.itemId)
                guard before != after else { return nil }
                return L3ConfigChange(
                    itemId: control.itemId,
                    label: control.label,
                    stage: control.stage,
                    effectScope: control.effectScope,
                    before: before,
                    after: after,
                    beforeText: L3ValueFormatter.text(before, control: control),
                    afterText: L3ValueFormatter.text(after, control: control)
                )
            }
        return L3ConfigDiff(baselineProfileId: nil, changes: changes)
    }

    public var isModified: Bool { diff().isModified }
    public var modifiedCount: Int { diff().modifiedCount }
    public var modifiedBadge: String { "Modified · \(modifiedCount)" }

    /// Footer actions with the exact availability rules from PLAN §02.
    public func footerAvailability(
        isPaused: Bool,
        frozenInputAvailable: Bool = true
    ) -> [L3FooterAvailability] {
        let draftDiff = diff()
        return document.actionFooter.map { action in
            let enabled: Bool
            let reason: String?
            switch action.actionId {
            case "predict_only":
                enabled = frozenInputAvailable
                reason = frozenInputAvailable
                    ? nil
                    : "Predict Only needs the frozen capture; this step's pixels were pruned. "
                        + "Switch recording depth to Inspect for future steps."
            case "apply_next_step":
                enabled = isPaused
                reason = isPaused
                    ? nil
                    : "Apply Next Step is enabled only while the run is paused."
            case "save_profile":
                enabled = draftDiff.isModified
                reason = draftDiff.isModified
                    ? nil
                    : "Nothing to save: the draft already matches the active profile."
            case "reset_field":
                enabled = draftDiff.isModified
                reason = draftDiff.isModified ? nil : "No field differs from the active profile."
            case "reset_stage":
                enabled = !draftDiff.changes(in: selectedStage).isEmpty
                reason = draftDiff.changes(in: selectedStage).isEmpty
                    ? "No \(stageLabel) field differs from the active profile."
                    : nil
            default:
                enabled = false
                reason = "Unknown footer action \(action.actionId)."
            }
            return L3FooterAvailability(
                actionId: action.actionId,
                label: action.label,
                enabled: enabled,
                reason: reason
            )
        }
    }

    private func canonicalValue(_ value: JSONScalar, for control: L3Control) -> JSONScalar? {
        switch control.valueType {
        case .bool:
            guard case .bool(let flag) = value else { return nil }
            return .bool(flag)
        case .int:
            guard let number = value.l3IntValue else { return nil }
            if let bounds = control.bounds {
                guard Double(number) >= bounds.minimum, Double(number) <= bounds.maximum else {
                    return nil
                }
            }
            return .int(number)
        case .float:
            guard !value.l3IsBool, let number = value.l3DoubleValue, number.isFinite else {
                return nil
            }
            if let bounds = control.bounds {
                guard number >= bounds.minimum, number <= bounds.maximum else { return nil }
            }
            return .double(number)
        case .enumeration:
            guard case .string(let text) = value,
                  let choices = control.choices,
                  choices.contains(.string(text))
            else { return nil }
            return .string(text)
        case .string:
            guard case .string(let text) = value,
                  !text.isEmpty,
                  text.count <= 400
            else { return nil }
            return .string(text)
        }
    }

    // MARK: Compiled-in catalog document

    /// Generated from `engine/pip_core/catalog` via `export_catalog_json()`.
    /// Regenerate with:
    /// `python -c "from pip_core.catalog import export_catalog_json; print(export_catalog_json())"`
    /// and replace this literal; `tests/customization/test_swift_l3_parity.py`
    /// fails if the two drift apart.
    public static let catalogJSON = """
    {
      "action_footer": [
        {
          "action_id": "predict_only",
          "detail": "Reruns inference on the frozen capture with the draft values. Zero desktop input; the baseline run is never mutated.",
          "dispatches_input": false,
          "label": "Predict Only (No Desktop Input)",
          "requires_paused": false
        },
        {
          "action_id": "apply_next_step",
          "detail": "Applies the draft to the next step. Enabled only while the run is paused; every later action still passes policy and native gates.",
          "dispatches_input": false,
          "label": "Apply Next Step",
          "requires_paused": true
        },
        {
          "action_id": "save_profile",
          "detail": "Saves the draft as a versioned named profile. The active profile is never overwritten silently.",
          "dispatches_input": false,
          "label": "Save Profile",
          "requires_paused": false
        },
        {
          "action_id": "reset_field",
          "detail": "Restores one control to its active-profile value.",
          "dispatches_input": false,
          "label": "Reset Field",
          "requires_paused": false
        },
        {
          "action_id": "reset_stage",
          "detail": "Restores every control in the selected stage to its profile value.",
          "dispatches_input": false,
          "label": "Reset Stage",
          "requires_paused": false
        }
      ],
      "catalog_version": "1.0.0",
      "controls": [
        {
          "bounds": {
            "maximum": 2048.0,
            "minimum": 512.0,
            "unit": "px long edge"
          },
          "capability_gates": [
            "vision_max_resolution"
          ],
          "choices": null,
          "default_value": 1024,
          "dependencies": [],
          "disclosure_level": "L3_common",
          "display_order": 0,
          "effect_scope": "next_prediction",
          "impact": "Image detail and image-token cost.",
          "item_id": "perception.input_resolution",
          "label": "Input Resolution",
          "reset_rule": "reset_to_profile",
          "schema_version": "1.0",
          "stage": "perception",
          "tooltip": "Long edge of the exact image handed to the model. Higher values see smaller UI details and cost more image tokens; values above the probed model limit are capped and reported, never silently lowered.",
          "unavailable_choices": {},
          "value_type": "int"
        },
        {
          "bounds": {
            "maximum": 6.0,
            "minimum": 1.0,
            "unit": "frames"
          },
          "capability_gates": [],
          "choices": null,
          "default_value": 1,
          "dependencies": [],
          "disclosure_level": "L3_common",
          "display_order": 1,
          "effect_scope": "next_prediction",
          "impact": "How much recent visual context the model receives.",
          "item_id": "perception.frame_history",
          "label": "Frame History",
          "reset_rule": "reset_to_profile",
          "schema_version": "1.0",
          "stage": "perception",
          "tooltip": "How many recent captures accompany the current frame in the same prediction request. The newest frame still owns the coordinate transform; older frames are context only.",
          "unavailable_choices": {},
          "value_type": "int"
        },
        {
          "bounds": null,
          "capability_gates": [],
          "choices": [
            "png",
            "jpeg",
            "webp"
          ],
          "default_value": "png",
          "dependencies": [],
          "disclosure_level": "L3_advanced",
          "display_order": 2,
          "effect_scope": "next_prediction",
          "impact": "Payload size and pixel fidelity of the model input.",
          "item_id": "perception.compression_format",
          "label": "Compression",
          "reset_rule": "reset_to_profile",
          "schema_version": "1.0",
          "stage": "perception",
          "tooltip": "Encoding of the model input. PNG is lossless and largest; JPEG/WEBP shrink the payload at the configured quality.",
          "unavailable_choices": {},
          "value_type": "enum"
        },
        {
          "bounds": {
            "maximum": 100.0,
            "minimum": 1.0,
            "unit": "quality"
          },
          "capability_gates": [],
          "choices": null,
          "default_value": 90,
          "dependencies": [
            "perception.compression_format"
          ],
          "disclosure_level": "L3_advanced",
          "display_order": 3,
          "effect_scope": "next_prediction",
          "impact": "Lossy encoder quality when JPEG/WEBP is selected.",
          "item_id": "perception.jpeg_quality",
          "label": "JPEG / WEBP Quality",
          "reset_rule": "reset_to_profile",
          "schema_version": "1.0",
          "stage": "perception",
          "tooltip": "Encoder quality for JPEG and WEBP. It is ignored while compression is PNG, which is lossless.",
          "unavailable_choices": {},
          "value_type": "int"
        },
        {
          "bounds": {
            "maximum": 4096.0,
            "minimum": 64.0,
            "unit": "tokens"
          },
          "capability_gates": [],
          "choices": null,
          "default_value": 512,
          "dependencies": [],
          "disclosure_level": "L3_common",
          "display_order": 4,
          "effect_scope": "next_prediction",
          "impact": "Longest single generation before truncation fails the step.",
          "item_id": "reasoning.max_output_tokens",
          "label": "Output Token Limit",
          "reset_rule": "reset_to_profile",
          "schema_version": "1.0",
          "stage": "reasoning",
          "tooltip": "Upper bound on one generation. A reply truncated before a complete action is recorded as a failure, never as a proposal.",
          "unavailable_choices": {},
          "value_type": "int"
        },
        {
          "bounds": {
            "maximum": 2.0,
            "minimum": 0.0,
            "unit": "ratio"
          },
          "capability_gates": [
            "sampling_control"
          ],
          "choices": null,
          "default_value": 0.0,
          "dependencies": [
            "reasoning.greedy"
          ],
          "disclosure_level": "L3_common",
          "display_order": 5,
          "effect_scope": "next_prediction",
          "impact": "Sampling spread; ignored while greedy decoding is on.",
          "item_id": "reasoning.temperature",
          "label": "Temperature",
          "reset_rule": "reset_to_profile",
          "schema_version": "1.0",
          "stage": "reasoning",
          "tooltip": "Sampling spread. It is disabled with an explicit reason when the backend exposes no controlled decoding path, and ignored while Greedy Decoding is on.",
          "unavailable_choices": {},
          "value_type": "float"
        },
        {
          "bounds": null,
          "capability_gates": [],
          "choices": null,
          "default_value": true,
          "dependencies": [],
          "disclosure_level": "L3_common",
          "display_order": 6,
          "effect_scope": "next_prediction",
          "impact": "Deterministic argmax decoding instead of sampling.",
          "item_id": "reasoning.greedy",
          "label": "Greedy Decoding",
          "reset_rule": "reset_to_profile",
          "schema_version": "1.0",
          "stage": "reasoning",
          "tooltip": "Always take the highest-probability token. Temperature and Top-p are ignored while this is on.",
          "unavailable_choices": {},
          "value_type": "bool"
        },
        {
          "bounds": null,
          "capability_gates": [
            "exposed_thinking_tokens"
          ],
          "choices": [
            "low",
            "medium",
            "high"
          ],
          "default_value": "medium",
          "dependencies": [],
          "disclosure_level": "L3_common",
          "display_order": 7,
          "effect_scope": "next_prediction",
          "impact": "Thinking budget before the typed action.",
          "item_id": "reasoning.effort",
          "label": "Reasoning Effort",
          "reset_rule": "reset_to_profile",
          "schema_version": "1.0",
          "stage": "reasoning",
          "tooltip": "How much thinking budget to spend before the typed action. It applies only when the probed checkpoint exposes a thinking channel; otherwise it stays visible and disabled with that exact reason.",
          "unavailable_choices": {},
          "value_type": "enum"
        },
        {
          "bounds": {
            "maximum": 1.0,
            "minimum": 0.1,
            "unit": "ratio"
          },
          "capability_gates": [
            "sampling_control"
          ],
          "choices": null,
          "default_value": 1.0,
          "dependencies": [
            "reasoning.greedy"
          ],
          "disclosure_level": "L3_advanced",
          "display_order": 8,
          "effect_scope": "next_prediction",
          "impact": "Nucleus cut-off for sampled decoding.",
          "item_id": "reasoning.top_p",
          "label": "Top-p",
          "reset_rule": "reset_to_profile",
          "schema_version": "1.0",
          "stage": "reasoning",
          "tooltip": "Nucleus sampling cut-off. Ignored while Greedy Decoding is on and disabled when the backend exposes no controlled decoding path.",
          "unavailable_choices": {},
          "value_type": "float"
        },
        {
          "bounds": null,
          "capability_gates": [],
          "choices": [
            "default",
            "precise",
            "fast"
          ],
          "default_value": "default",
          "dependencies": [],
          "disclosure_level": "L1",
          "display_order": 9,
          "effect_scope": "next_step",
          "impact": "Baseline values for every stage and the diff reference.",
          "item_id": "runtime.active_profile",
          "label": "Active Profile",
          "reset_rule": "reset_to_profile",
          "schema_version": "1.0",
          "stage": "execution",
          "tooltip": "Named profile whose saved values seed every stage. Switching profiles changes the baseline the diff is measured against.",
          "unavailable_choices": {},
          "value_type": "enum"
        },
        {
          "bounds": null,
          "capability_gates": [],
          "choices": [
            "observe",
            "step",
            "auto"
          ],
          "default_value": "observe",
          "dependencies": [],
          "disclosure_level": "L1",
          "display_order": 10,
          "effect_scope": "next_step",
          "impact": "Observe (M1), Step (M2) or Auto (M3).",
          "item_id": "runtime.execution_mode",
          "label": "Execution Mode",
          "reset_rule": "reset_to_profile",
          "schema_version": "1.0",
          "stage": "execution",
          "tooltip": "Observe is the only mode built in M1 (predict-only). Step and Auto are listed with their milestone and stay disabled until they exist.",
          "unavailable_choices": {
            "auto": "Auto mode arrives in M3; M1 is predict-only.",
            "step": "Step mode dispatches desktop input and arrives in M2; M1 is predict-only."
          },
          "value_type": "enum"
        },
        {
          "bounds": {
            "maximum": 200.0,
            "minimum": 1.0,
            "unit": "actions"
          },
          "capability_gates": [],
          "choices": null,
          "default_value": 20,
          "dependencies": [],
          "disclosure_level": "L1",
          "display_order": 11,
          "effect_scope": "next_step",
          "impact": "Hard ceiling on actions in one run.",
          "item_id": "runtime.action_budget",
          "label": "Action Budget",
          "reset_rule": "reset_to_profile",
          "schema_version": "1.0",
          "stage": "execution",
          "tooltip": "Maximum actions a run may take before it pauses. Raising it is an explicit choice; the default stays short.",
          "unavailable_choices": {},
          "value_type": "int"
        }
      ],
      "max_common_controls_per_stage": 5,
      "profiles": [
        {
          "description": "Calm everyday baseline: 1024 px, one frame, greedy decoding.",
          "name": "Default",
          "profile_id": "default",
          "values": {}
        },
        {
          "description": "Higher resolution, two frames and a longer thinking budget.",
          "name": "Precise",
          "profile_id": "precise",
          "values": {
            "perception.frame_history": 2,
            "perception.input_resolution": 1536,
            "reasoning.effort": "high",
            "reasoning.max_output_tokens": 768
          }
        },
        {
          "description": "Smaller images, one frame and a short output budget.",
          "name": "Fast",
          "profile_id": "fast",
          "values": {
            "perception.frame_history": 1,
            "perception.input_resolution": 768,
            "reasoning.effort": "low",
            "reasoning.max_output_tokens": 256
          }
        }
      ],
      "schema_version": "1.0",
      "stages": [
        {
          "advanced_count": 2,
          "common_count": 2,
          "label": "Perception",
          "order": 0,
          "stage": "perception"
        },
        {
          "advanced_count": 1,
          "common_count": 4,
          "label": "Reasoning",
          "order": 1,
          "stage": "reasoning"
        },
        {
          "advanced_count": 0,
          "common_count": 3,
          "label": "Execution",
          "order": 2,
          "stage": "execution"
        }
      ]
    }
"""
}
