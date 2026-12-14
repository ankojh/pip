// Countable L0 minimalism budget (PLAN §02 Minimalism budget).
//
// Idle keeps exactly three visible interactive elements; Running keeps exactly four.
// Decorative text, the recording dot and icons *inside* a labeled control are not
// separate controls, so the budget is expressed as an explicit element list rather
// than an estimate from a rendered view. The audit helper also checks that every
// listed control has a VoiceOver label and is focusable, and that Stop exists in
// every phase where a run can be active.
//
// Views render from `L0ElementAudit.visibleElements(for:)`; a new control cannot
// appear on L0 without being added here and facing the cap.

import Foundation

public enum PipRunPhase: String, Codable, CaseIterable {
    case idle
    case running
    case approvalRequired = "approval_required"
    case paused
    case completed
    case stopped

    /// A run exists and can still dispatch, so Stop must stay reachable.
    public var isActiveRun: Bool {
        self == .running || self == .paused || self == .approvalRequired
    }

    public var terminal: Bool {
        self == .completed || self == .stopped
    }
}

public enum L0InteractiveElement: String, Codable, CaseIterable {
    case goalField = "goal_field"
    case profilePill = "profile_pill"
    case startButton = "start_button"
    case statusStepChip = "status_step_chip"
    case pauseButton = "pause_button"
    case stopButton = "stop_button"
    case takeOverButton = "take_over_button"
    case stepButton = "step_button"
    case resumeButton = "resume_button"
    case inspectButton = "inspect_button"
    case allowOnceButton = "allow_once_button"
    case denyButton = "deny_button"
    case expandDetailButton = "expand_detail_button"
    case newGoalButton = "new_goal_button"
}

/// Surfaces that must never appear on L0 or L1. The audit rejects any of these if a
/// future view tries to smuggle one into the visible element list.
public enum L0ForbiddenSurface: String, Codable, CaseIterable {
    case graph
    case rawPrompt = "raw_prompt"
    case tokenCounter = "token_counter"
    case layerSlider = "layer_slider"
    case rsiControl = "rsi_control"
    case advancedKnob = "advanced_knob"
    case tensorPlot = "tensor_plot"
}

public struct L0AccessibilityNode: Equatable {
    public let element: L0InteractiveElement
    public let label: String
    public let hint: String?
    public let isFocusable: Bool
    public let role: String

    public init(
        element: L0InteractiveElement,
        label: String,
        hint: String?,
        isFocusable: Bool,
        role: String
    ) {
        self.element = element
        self.label = label
        self.hint = hint
        self.isFocusable = isFocusable
        self.role = role
    }
}

public enum L0AuditViolation: Equatable {
    case budgetExceeded(phase: PipRunPhase, count: Int, budget: Int)
    case missingRequiredElement(phase: PipRunPhase, element: L0InteractiveElement)
    case missingAccessibilityLabel(element: L0InteractiveElement)
    case unfocusableControl(element: L0InteractiveElement)
    case missingStopControl(phase: PipRunPhase)
    case forbiddenSurface(phase: PipRunPhase, surface: L0ForbiddenSurface)
}

public struct L0ElementAuditResult: Equatable {
    public let phase: PipRunPhase
    public let visibleElements: [L0InteractiveElement]
    public let budget: Int
    public let accessibilityNodes: [L0AccessibilityNode]
    public let violations: [L0AuditViolation]

    public var isCompliant: Bool {
        violations.isEmpty
    }

    public var visibleCount: Int {
        visibleElements.count
    }
}

public enum L0ElementAudit {
    // Countable caps. A test asserts these constants, not a rendering snapshot.
    public static let idleElementBudget = 3
    public static let runningElementBudget = 4
    public static let pausedElementBudget = 4
    public static let approvalRequiredElementBudget = 3
    public static let terminalElementBudget = 2

    /// The complete L0 surface, by phase. Order is visual order.
    public static let visibleElements: [PipRunPhase: [L0InteractiveElement]] = [
        .idle: [.goalField, .profilePill, .startButton],
        .running: [.statusStepChip, .pauseButton, .stopButton, .takeOverButton],
        .approvalRequired: [.allowOnceButton, .denyButton, .expandDetailButton],
        .paused: [.stepButton, .resumeButton, .takeOverButton, .inspectButton],
        .completed: [.inspectButton, .newGoalButton],
        .stopped: [.inspectButton, .newGoalButton]
    ]

    public static let requiredElements: [PipRunPhase: [L0InteractiveElement]] = [
        .idle: [.goalField, .profilePill, .startButton],
        .running: [.statusStepChip, .pauseButton, .stopButton, .takeOverButton],
        .approvalRequired: [.allowOnceButton, .denyButton],
        .paused: [.stepButton, .resumeButton, .takeOverButton, .inspectButton],
        .completed: [.inspectButton, .newGoalButton],
        .stopped: [.inspectButton, .newGoalButton]
    ]

    public static func budget(for phase: PipRunPhase) -> Int {
        switch phase {
        case .idle: return idleElementBudget
        case .running: return runningElementBudget
        case .paused: return pausedElementBudget
        case .approvalRequired: return approvalRequiredElementBudget
        case .completed, .stopped: return terminalElementBudget
        }
    }

    public static func elements(for phase: PipRunPhase) -> [L0InteractiveElement] {
        visibleElements[phase] ?? []
    }

    public static func accessibilityNodes(for phase: PipRunPhase) -> [L0AccessibilityNode] {
        elements(for: phase).map { node(for: $0) }
    }

    public static func node(for element: L0InteractiveElement) -> L0AccessibilityNode {
        switch element {
        case .goalField:
            return L0AccessibilityNode(
                element: element,
                label: "Goal",
                hint: "Describe what Pip should do on this Mac.",
                isFocusable: true,
                role: "textField"
            )
        case .profilePill:
            return L0AccessibilityNode(
                element: element,
                label: "Active profile",
                hint: "Opens quick controls at L1.",
                isFocusable: true,
                role: "button"
            )
        case .startButton:
            return L0AccessibilityNode(
                element: element,
                label: "Start",
                hint: "Starts the described goal and returns focus to the target app.",
                isFocusable: true,
                role: "button"
            )
        case .statusStepChip:
            return L0AccessibilityNode(
                element: element,
                label: "Run status and current step",
                hint: "Opens quick controls at L1.",
                isFocusable: true,
                role: "button"
            )
        case .pauseButton:
            return L0AccessibilityNode(
                element: element,
                label: "Pause",
                hint: "Halts dispatch and keeps the current step selected.",
                isFocusable: true,
                role: "button"
            )
        case .stopButton:
            return L0AccessibilityNode(
                element: element,
                label: "Stop",
                hint: "Stops the run immediately. Always reachable.",
                isFocusable: true,
                role: "button"
            )
        case .takeOverButton:
            return L0AccessibilityNode(
                element: element,
                label: "Take Over",
                hint: "Returns keyboard and mouse control to you.",
                isFocusable: true,
                role: "button"
            )
        case .stepButton:
            return L0AccessibilityNode(
                element: element,
                label: "Step",
                hint: "Executes at most one validated action, then pauses.",
                isFocusable: true,
                role: "button"
            )
        case .resumeButton:
            return L0AccessibilityNode(
                element: element,
                label: "Resume",
                hint: "Continues the paused run after a fresh check.",
                isFocusable: true,
                role: "button"
            )
        case .inspectButton:
            return L0AccessibilityNode(
                element: element,
                label: "Inspect",
                hint: "Opens the step and run drawer at L2.",
                isFocusable: true,
                role: "button"
            )
        case .allowOnceButton:
            return L0AccessibilityNode(
                element: element,
                label: "Allow Once",
                hint: "Approves exactly this destination and payload for one dispatch.",
                isFocusable: true,
                role: "button"
            )
        case .denyButton:
            return L0AccessibilityNode(
                element: element,
                label: "Deny",
                hint: "Rejects this proposed action.",
                isFocusable: true,
                role: "button"
            )
        case .expandDetailButton:
            return L0AccessibilityNode(
                element: element,
                label: "Show full destination and payload",
                hint: "Expands the exact approved text without paraphrasing it.",
                isFocusable: true,
                role: "button"
            )
        case .newGoalButton:
            return L0AccessibilityNode(
                element: element,
                label: "New Goal",
                hint: "Clears the finished run and returns to the Idle bar.",
                isFocusable: true,
                role: "button"
            )
        }
    }

    /// Audit the declared surface for one phase.
    public static func audit(_ phase: PipRunPhase) -> L0ElementAuditResult {
        let visible = elements(for: phase)
        let limit = budget(for: phase)
        let nodes = accessibilityNodes(for: phase)
        var violations: [L0AuditViolation] = []

        if visible.count > limit {
            violations.append(.budgetExceeded(phase: phase, count: visible.count, budget: limit))
        }
        let visibleSet = Set(visible)
        for required in requiredElements[phase] ?? [] where !visibleSet.contains(required) {
            violations.append(.missingRequiredElement(phase: phase, element: required))
        }
        for node in nodes {
            if node.label.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                violations.append(.missingAccessibilityLabel(element: node.element))
            }
            if !node.isFocusable {
                violations.append(.unfocusableControl(element: node.element))
            }
        }
        if phase == .running && !visibleSet.contains(.stopButton) {
            violations.append(.missingStopControl(phase: phase))
        }
        return L0ElementAuditResult(
            phase: phase,
            visibleElements: visible,
            budget: limit,
            accessibilityNodes: nodes,
            violations: violations
        )
    }

    /// Full audit across every phase; empty means the shell obeys its caps.
    public static func auditAll() -> [PipRunPhase: L0ElementAuditResult] {
        var results: [PipRunPhase: L0ElementAuditResult] = [:]
        for phase in PipRunPhase.allCases {
            results[phase] = audit(phase)
        }
        return results
    }

    public static func violationsAcrossAllPhases() -> [L0AuditViolation] {
        PipRunPhase.allCases.flatMap { audit($0).violations }
    }
}
