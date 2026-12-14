// Context-block inspector/editor, step patching and isolated branching (M5·1).
//
// The editor shows the exact token budget of each block and lets the user pin,
// reorder or drop compressible observation blocks only. The system/safety/goal/
// constraint/action-schema/ledger envelope is locked: every attempt to drop or
// move it is refused by the model (mirroring `LockedSafetyEnvelopeError` in
// `pip_workbenches.agent.context_patching`). Patching a paused step forks an
// isolated predict-only branch; the baseline digest stays immutable and divergent
// trajectories align by subgoal, never by brittle step number.

import Foundation
import SwiftUI

/// Deterministic display fingerprint. This is NOT a cryptographic hash; the real
/// SHA-256 digests are produced by the Python engine and carried by the IPC trace.
public enum L4StableFingerprint {
    public static func prefix(_ text: String, length: Int = 12) -> String {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for byte in text.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x0000_0100_0000_01b3
        }
        let full = String(hash, radix: 16)
        return String(full.padding(toLength: 16, withPad: "0", startingAt: 0).prefix(length))
    }
}

public struct L4ContextBlockView: Identifiable, Equatable {
    public let id: String
    public let sourceType: String
    public var tokenCount: Int
    public let isLocked: Bool
    public var isIncluded: Bool
    public var order: Int

    public init(
        id: String,
        sourceType: String,
        tokenCount: Int,
        isLocked: Bool,
        isIncluded: Bool = true,
        order: Int
    ) {
        self.id = id
        self.sourceType = sourceType
        self.tokenCount = tokenCount
        self.isLocked = isLocked
        self.isIncluded = isIncluded
        self.order = order
    }

    public var tokenLabel: String { "\(tokenCount) tokens" }
    public var isCompressible: Bool { !isLocked }
}

public struct L4SubgoalAlignment: Identifiable, Equatable {
    public let subgoalId: String
    public let baselineStepIds: [String]
    public let branchStepIds: [String]
    public let alignment: String

    public var id: String { subgoalId }

    public init(
        subgoalId: String,
        baselineStepIds: [String],
        branchStepIds: [String],
        alignment: String
    ) {
        self.subgoalId = subgoalId
        self.baselineStepIds = baselineStepIds
        self.branchStepIds = branchStepIds
        self.alignment = alignment
    }
}

public struct L4IsolatedBranchSummary: Equatable, Identifiable {
    public let id: String
    public let parentStepId: String
    public let baselineFingerprintPrefix: String
    public let branchFingerprintPrefix: String
    public let patchSummary: String
    public let subgoalAlignment: [L4SubgoalAlignment]
    public let executionMode: String = L4Isolation.executionMode
    public let baselineIntact: Bool = true
    public let isolated: Bool = true
    public let alignedBySubgoal: Bool = true
}

/// Pure view model for context editing and branch forking.
public struct L4ContextPatchModel: Equatable {
    public static let lockedEnvelopeNote =
        "System invariants, safety rules, goal, constraints, action schema and the verified ledger stay locked."
    public static let forkNote =
        "Forked branches are predict-only and isolated; the frozen baseline is never mutated."
    public static let subgoalNote =
        "Divergent trajectories align by subgoal, never by step number."

    public private(set) var blocks: [L4ContextBlockView]
    public private(set) var pinnedBlockIds: [String]
    public private(set) var droppedBlockIds: [String]
    public private(set) var branches: [L4IsolatedBranchSummary]
    public private(set) var subgoalAlignment: [L4SubgoalAlignment]
    public private(set) var patchedActionX: Double?
    public private(set) var patchedActionY: Double?
    public let parentStepId: String

    /// The safety/system/goal envelope can never be unlocked.
    public let safetyEnvelopeLocked = true
    /// The immutable policy gate still decides every action.
    public let policyGateLocked = true

    public init(
        blocks: [L4ContextBlockView],
        parentStepId: String = "step-0001",
        subgoalAlignment: [L4SubgoalAlignment] = []
    ) {
        self.blocks = blocks
        self.parentStepId = parentStepId
        self.pinnedBlockIds = []
        self.droppedBlockIds = []
        self.branches = []
        self.subgoalAlignment = subgoalAlignment
        self.patchedActionX = nil
        self.patchedActionY = nil
    }

    public var lockedBlockIds: [String] {
        blocks.filter(\.isLocked).map(\.id)
    }

    public var compressibleBlocks: [L4ContextBlockView] {
        blocks.filter(\.isCompressible)
    }

    public var pinnedTokens: Int {
        blocks.filter { $0.isLocked && $0.isIncluded }.reduce(0) { $0 + $1.tokenCount }
    }

    public var observationTokens: Int {
        blocks.filter { $0.isCompressible && $0.isIncluded }.reduce(0) { $0 + $1.tokenCount }
    }

    public var totalTokens: Int { pinnedTokens + observationTokens }

    public var hasActionPatch: Bool {
        patchedActionX != nil && patchedActionY != nil
    }

    public var hasPatchableChange: Bool {
        !droppedBlockIds.isEmpty || !pinnedBlockIds.isEmpty || hasActionPatch
    }

    /// Pin a compressible block at the front of the observation zone.
    @discardableResult
    public mutating func pin(_ id: String) -> Bool {
        guard let index = blocks.firstIndex(where: { $0.id == id }), !blocks[index].isLocked else {
            return false
        }
        blocks[index].isIncluded = true
        pinnedBlockIds.removeAll { $0 == id }
        pinnedBlockIds.insert(id, at: 0)
        reorderObservationBlocks()
        return true
    }

    /// Drop a compressible block. Locked blocks always refuse.
    @discardableResult
    public mutating func drop(_ id: String) -> Bool {
        guard let index = blocks.firstIndex(where: { $0.id == id }), !blocks[index].isLocked else {
            return false
        }
        guard blocks[index].isIncluded else { return false }
        blocks[index].isIncluded = false
        pinnedBlockIds.removeAll { $0 == id }
        droppedBlockIds.append(id)
        reorderObservationBlocks()
        return true
    }

    /// Move a compressible block earlier or later among observation blocks.
    @discardableResult
    public mutating func move(_ id: String, by delta: Int) -> Bool {
        guard delta != 0 else { return false }
        var observation = blocks.filter(\.isCompressible).sorted { $0.order < $1.order }
        guard let index = observation.firstIndex(where: { $0.id == id }) else { return false }
        let target = index + delta
        guard observation.indices.contains(target) else { return false }
        observation.swapAt(index, target)
        for (order, block) in observation.enumerated() {
            guard let blockIndex = blocks.firstIndex(where: { $0.id == block.id }) else {
                continue
            }
            blocks[blockIndex].order = order
        }
        return true
    }

    public mutating func patchAction(x: Double?, y: Double?) {
        if let x, let y {
            patchedActionX = x
            patchedActionY = y
        } else {
            patchedActionX = nil
            patchedActionY = nil
        }
    }

    public mutating func clearActionPatch() {
        patchedActionX = nil
        patchedActionY = nil
    }

    public mutating func setSubgoalAlignment(_ alignment: [L4SubgoalAlignment]) {
        subgoalAlignment = alignment
    }

    /// Fork an isolated branch from the current patch. Returns nil when nothing
    /// changed; the baseline is never rewritten.
    @discardableResult
    public mutating func forkBranch(note: String = "") -> L4IsolatedBranchSummary? {
        guard hasPatchableChange else { return nil }
        let baselineDescriptor = blocks
            .map { "\($0.id):\($0.order):\($0.isIncluded)" }
            .joined(separator: "|")
        let patchDescriptor = [
            baselineDescriptor,
            pinnedBlockIds.joined(separator: ","),
            droppedBlockIds.joined(separator: ","),
            patchedActionX.map { String(format: "%.2f", $0) } ?? "-",
            patchedActionY.map { String(format: "%.2f", $0) } ?? "-",
            note,
        ].joined(separator: "#")
        let branch = L4IsolatedBranchSummary(
            id: "branch-\(branches.count + 1)",
            parentStepId: parentStepId,
            baselineFingerprintPrefix: L4StableFingerprint.prefix(
                "\(parentStepId)|\(baselineDescriptor)"
            ),
            branchFingerprintPrefix: L4StableFingerprint.prefix(patchDescriptor),
            patchSummary: patchSummary(note: note),
            subgoalAlignment: subgoalAlignment
        )
        branches.append(branch)
        return branch
    }

    private func patchSummary(note: String) -> String {
        var parts: [String] = []
        if !pinnedBlockIds.isEmpty {
            parts.append("pinned \(pinnedBlockIds.count)")
        }
        if !droppedBlockIds.isEmpty {
            parts.append("dropped \(droppedBlockIds.count)")
        }
        if hasActionPatch {
            parts.append("patched action")
        }
        let base = parts.isEmpty ? "no-op" : parts.joined(separator: ", ")
        return note.isEmpty ? base : "\(base) · \(note)"
    }

    private mutating func reorderObservationBlocks() {
        var ordered = blocks.filter(\.isCompressible)
        ordered.sort { left, right in
            let leftPinned = pinnedBlockIds.firstIndex(of: left.id)
            let rightPinned = pinnedBlockIds.firstIndex(of: right.id)
            if let l = leftPinned, let r = rightPinned { return l < r }
            if leftPinned != nil { return true }
            if rightPinned != nil { return false }
            return left.order < right.order
        }
        for (order, block) in ordered.enumerated() {
            guard let index = blocks.firstIndex(where: { $0.id == block.id }) else { continue }
            blocks[index].order = order
        }
    }
}

public struct L4ContextPatchBranchView: View {
    @Environment(\.pipTheme) private var theme
    @State private var model: L4ContextPatchModel
    @State private var patchXText: String = ""
    @State private var patchYText: String = ""
    @State private var patchNote: String = ""

    public init(model: L4ContextPatchModel = L4ContextPatchModel(blocks: [])) {
        _model = State(initialValue: model)
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: PipSpacing.betweenSections) {
                header
                envelopeSection
                blockList
                patchSection
                branchSection
            }
            .padding(PipSpacing.betweenControls)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("Context and step patching, isolated fork only"))
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Text("Context blocks & step patching")
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            HStack(spacing: PipSpacing.withinGroup) {
                PipMonoReadout(
                    "\(model.totalTokens) total tokens",
                    accessibleLabel: "Total context tokens"
                )
                PipMonoReadout(
                    "\(model.pinnedTokens) pinned",
                    accessibleLabel: "Pinned envelope tokens"
                )
                PipMonoReadout(
                    "\(model.observationTokens) observation",
                    accessibleLabel: "Observation zone tokens"
                )
                Spacer(minLength: 0)
            }
        }
    }

    private var envelopeSection: some View {
        HStack(spacing: PipSpacing.withinGroup) {
            Image(systemName: "lock.fill")
                .foregroundStyle(theme.palette.warning.swiftUIColor)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(
                    model.safetyEnvelopeLocked
                        ? "Safety envelope locked"
                        : "Safety envelope state unknown"
                )
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                Text(L4ContextPatchModel.lockedEnvelopeNote)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(PipSpacing.withinGroup)
        .background(theme.palette.warning.swiftUIColor.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
    }

    private var blockList: some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            Text("Context blocks")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            if model.blocks.isEmpty {
                Text("No context blocks loaded yet.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else {
                ForEach(model.blocks) { block in
                    blockRow(block)
                }
            }
        }
    }

    private func blockRow(_ block: L4ContextBlockView) -> some View {
        HStack(spacing: PipSpacing.withinGroup) {
            Image(systemName: block.isLocked ? "lock.fill" : "square.stack.3d.up")
                .foregroundStyle(
                    block.isLocked
                        ? theme.palette.warning.swiftUIColor
                        : theme.palette.muted.swiftUIColor
                )
                .accessibilityHidden(true)
            Text(block.id)
                .font(PipTypeRole.monospaced.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Text(block.sourceType)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            PipMonoReadout(block.tokenLabel, accessibleLabel: "\(block.id) token budget")
            if block.isLocked {
                Text("locked")
                    .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.warning.swiftUIColor)
            } else if !block.isIncluded {
                Text("dropped")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.danger.swiftUIColor)
            }
            Spacer(minLength: 0)
            if block.isCompressible {
                Button("Pin") { _ = model.pin(block.id) }
                    .disabled(!block.isIncluded)
                    .accessibilityLabel(Text("Pin \(block.id)"))
                Button("Up") { _ = model.move(block.id, by: -1) }
                    .accessibilityLabel(Text("Move \(block.id) earlier"))
                Button("Down") { _ = model.move(block.id, by: 1) }
                    .accessibilityLabel(Text("Move \(block.id) later"))
                Button("Drop") { _ = model.drop(block.id) }
                    .disabled(!block.isIncluded)
                    .accessibilityLabel(Text("Drop \(block.id)"))
            }
        }
    }

    private var patchSection: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Text("Patch paused step")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            HStack(spacing: PipSpacing.withinGroup) {
                TextField("Target x (pt)", text: $patchXText)
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 140)
                    .accessibilityLabel(Text("Patched action target x in desktop points"))
                TextField("Target y (pt)", text: $patchYText)
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 140)
                    .accessibilityLabel(Text("Patched action target y in desktop points"))
                TextField("Patch note", text: $patchNote)
                    .textFieldStyle(.roundedBorder)
                    .accessibilityLabel(Text("Patch note"))
            }
            Text(L4ContextPatchModel.forkNote)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Button("Fork isolated branch") {
                model.patchAction(x: Double(patchXText), y: Double(patchYText))
                _ = model.forkBranch(note: patchNote)
            }
            .disabled(
                !model.hasPatchableChange
                    && Double(patchXText) == nil
                    && Double(patchYText) == nil
            )
            .accessibilityLabel(Text("Fork an isolated predict-only branch from this patch"))
        }
    }

    private var branchSection: some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            Text("Isolated branches & subgoal alignment")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Text(L4ContextPatchModel.subgoalNote)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            if model.branches.isEmpty {
                Text("No isolated branch forked yet.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else {
                ForEach(model.branches, id: \.id) { branch in
                    VStack(alignment: .leading, spacing: 3) {
                        Text("\(branch.id) · \(branch.patchSummary)")
                            .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                        PipMonoReadout(
                            "baseline \(branch.baselineFingerprintPrefix) · branch \(branch.branchFingerprintPrefix)",
                            accessibleLabel: "Baseline and branch display fingerprints"
                        )
                        Text(
                            branch.baselineIntact
                                ? "Baseline intact · \(branch.executionMode)"
                                : "Baseline changed"
                        )
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                    }
                    .padding(PipSpacing.withinGroup)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(theme.palette.panel.swiftUIColor)
                    .clipShape(
                        RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                    )
                }
            }
            if !model.subgoalAlignment.isEmpty {
                ForEach(model.subgoalAlignment) { group in
                    HStack(spacing: PipSpacing.withinGroup) {
                        Text(group.subgoalId)
                            .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                        Text(group.alignment)
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                        PipMonoReadout(
                            "baseline \(group.baselineStepIds.joined(separator: ","))",
                            accessibleLabel: "\(group.subgoalId) baseline steps"
                        )
                        PipMonoReadout(
                            "branch \(group.branchStepIds.joined(separator: ","))",
                            accessibleLabel: "\(group.subgoalId) branch steps"
                        )
                        Spacer(minLength: 0)
                    }
                }
            }
        }
    }
}
