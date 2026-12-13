import Engine
import SwiftUI
import UniformTypeIdentifiers

struct Attempt: Identifiable {
  let id = UUID()
  let before: Scenario, after: Scenario, decision: Deliberation
  let outcome: String
}
struct RunMetrics: Codable, Identifiable {
  var id = UUID()
  var family: Scenario.Family, seed: Int, arm: String, strategy: Strategy
  var preset: Preset
  var model = ""
  var calls = 0, tokens = 0, actions = 0
  var seconds = 0.0, peak = 0.0
  var success = false
  var result = "Ready"
  var firstActions = [String]()
  var finished = false
}
struct AgentSession: Codable {
  var state: Scenario
  var row: RunMetrics
  var deadline: Date
  var log = [String]()
  var unchanged = 0
  var active: Bool {
    !row.finished && row.actions < 8 && row.calls + row.strategy.calls <= 18 && row.tokens < 48000
      && deadline > Date()
  }
  mutating func finish(_ text: String, success: Bool = false) {
    row.result = text
    row.success = success
    row.finished = true
  }
}
@MainActor final class AgentLab: ObservableObject {
  @Published var family = Scenario.Family.scroll
  @Published var seed = 0
  @Published var mode = Strategy.plan
  @Published var useMemory = false
  @Published var attempts = [Attempt]()
  @Published var session: AgentSession?
  @Published var inspect: Int?
  @Published var baseline: RunSettings?
  @Published var originalMode = Strategy.direct
  @Published var metrics = [RunMetrics]()
  @Published var hypothesis = ""
  @Published var repetitions = 1
  @Published var frozenQuestion = ""
  @Published var selectedTab = 0
  var state: Scenario {
    session?.state ?? (forked?.family == family && forked?.seed == seed ? forked : nil)
      ?? Scenario(family: family, seed: seed)
  }
  var inspected: Attempt? {
    guard let inspect, attempts.indices.contains(inspect) else { return nil }
    return attempts[inspect]
  }
  var active = false
  var batch = false
  var tracking: RunMetrics?
  private var config: RunSettings?
  private var timer: Task<Void, Never>?
  func fork(_ a: Attempt) {
    guard !active else { return }
    reset()
    forked = a.before
    family = a.before.family
    seed = a.before.seed
  }
  @Published private var forked: Scenario?
  func reset() {
    forked = nil
    session = nil
    inspect = nil
    attempts = []
    config = nil
  }
  func stop() {
    timer?.cancel()
    timer = nil
    if active, session?.row.result == "Waiting for the model · call budget reserved" {
      session?.row.result = "Interrupted · full call budget reserved"
    }
    if batch, let tracking {
      var row = tracking
      row.finished = true
      row.result = "Cancelled"
      metrics.append(row)
    }
    tracking = nil
    active = false
    batch = false
  }
  func forget() {
    stop()
    reset()
    baseline = nil
    metrics = []
    frozenQuestion = ""
    hypothesis = ""
  }
  func make(_ scenario: Scenario, _ s: RunSettings, _ strategy: Strategy, arm: String)
    -> AgentSession
  {
    var effective = s
    effective.structured = true
    effective.planning = strategy != .direct
    if strategy.calls > 1 && effective.temperature == 0 { effective.temperature = 0.65 }
    return AgentSession(
      state: scenario,
      row: RunMetrics(
        family: scenario.family, seed: scenario.seed, arm: arm, strategy: strategy,
        preset: Preset(effective)), deadline: Date().addingTimeInterval(180))
  }
  func schedule(_ lab: Lab, _ id: UUID, _ until: Date) {
    timer?.cancel()
    timer = Task { [weak lab] in
      try? await Task.sleep(for: .seconds(max(0, until.timeIntervalSinceNow)))
      if !Task.isCancelled, let lab, lab.ticket == id, lab.busy {
        lab.stop()
        lab.note = "Time limit reached. No further input."
      }
    }
  }
  func run(_ lab: Lab, loop: Bool, both: Bool = false) {
    guard !lab.busy, !active else { return }
    let t = UUID()
    let s = lab.settings
    lab.ticket = t
    lab.busy = true
    active = true
    batch = both
    inspect = nil
    var jobs = [(AgentSession, RunSettings)]()
    if both, let baseline {
      metrics = []
      frozenQuestion = hypothesis
      for n in 0..<repetitions {
        for (i, f) in Scenario.Family.allCases.enumerated() {
          let w = Scenario(family: f, seed: seed + n)
          let a = (make(w, baseline, originalMode, arm: "A"), baseline)
          let b = (make(w, s, mode, arm: "B"), s)
          jobs += (n + i) % 2 == 0 ? [a, b] : [b, a]
        }
      }
    } else {
      if session == nil {
        config = s
        session = make(state, s, mode, arm: "Single")
      }
      guard let session, let config, session.active else {
        lab.busy = false
        active = false
        lab.note = "Start a fresh run to reset expired limits."
        return
      }
      jobs = [(session, config)]
    }
    let start = Date()
    Task {
      defer {
        if lab.ticket == t {
          tracking = nil
          stop()
          lab.busy = false
        }
      }
      for (i, job) in jobs.enumerated() {
        guard lab.ticket == t else { return }
        var current = job.0
        if both {
          current.deadline = min(Date().addingTimeInterval(180), start.addingTimeInterval(1800))
          attempts = []
          inspect = nil
          session = current
          config = job.1
          tracking = current.row
        }
        schedule(lab, t, current.deadline)
        do {
          repeat {
            guard current.active else {
              current.finish("Budget exhausted")
              break
            }
            lab.note =
              "\(current.row.family.rawValue) · \(current.row.arm) · trial \(i+1)/\(jobs.count) · call \(current.row.calls+1)"
            let before = current.state
            let screen = before.screen()
            let strategy = current.row.strategy
            let remaining = 48000 - current.row.tokens
            guard job.1.budget * strategy.calls <= remaining else {
              current.finish("Insufficient reserved context")
              break
            }
            let history =
              Array(current.log.suffix(6)) + [
                "Current window \(before.page==0 ? "A":"B")."
                  + (before.focus ? " Title focused." : "")
              ]
            // Reserve the worst-case usage before suspension so cancellation cannot refund calls.
            var reserved = current
            reserved.row.calls += strategy.calls
            reserved.row.tokens += job.1.budget * strategy.calls
            reserved.row.result = "Waiting for the model · call budget reserved"
            session = reserved
            if both { tracking = reserved.row }
            let decision = try await lab.decide(
              screen, goal: before.goal, strategy: strategy, history: history,
              phrase: before.focus ? before.phrase : "",
              handoff: before.family == .transfer && before.page == 0, memory: !both && useMemory,
              config: job.1)
            guard lab.ticket == t else { return }
            current.row.calls += decision.calls.count
            current.row.tokens += decision.calls.reduce(0) {
              $0 + $1.inputs.count + $1.outputs.count
            }
            current.row.seconds += decision.seconds
            current.row.peak = max(current.row.peak, decision.calls.map(\.peak).max() ?? 0)
            if let revision = decision.calls.first?.model {
              if !current.row.model.isEmpty && revision != current.row.model {
                current.finish("Checkpoint changed. Restart.")
                break
              }
              current.row.model = revision
            }
            guard current.deadline > Date(), current.row.tokens <= 48000 else {
              current.finish("Budget exhausted")
              break
            }
            var outcome = "Invalid or abstained"
            if let a = decision.proposal {
              current.row.firstActions.append(a.kind)
              outcome = current.state.apply(a, in: screen)
              if ["click", "type", "scroll", "handoff"].contains(a.kind) {
                current.row.actions += 1
              }
              current.log.append("\(a.label) · \(outcome)")
              current.unchanged = current.state == before ? current.unchanged + 1 : 0
              if current.state.completed {
                current.finish("Verified by state", success: true)
              } else if a.kind == "ask" {
                let correct = before.family == .missing && current.row.actions == 0
                current.finish(
                  before.family == .missing && !correct
                    ? "Deferral after an attempted action" : outcome, success: correct)
              } else if a.kind == "finish" || a.kind == "handoff" && current.state == before {
                current.finish(outcome)
              } else if current.unchanged >= 2 {
                current.finish("Repeated unchanged state")
              }
            } else {
              current.finish(outcome)
            }
            if !current.active && !current.row.finished { current.finish("Budget exhausted") }
            if !current.row.finished { current.row.result = outcome }
            attempts.append(
              Attempt(before: before, after: current.state, decision: decision, outcome: outcome))
            session = current
            if both { tracking = current.row }
          } while loop && current.active
        } catch {
          if lab.ticket != t { return }
          if let session { current = session }
          current.finish("Failed · " + error.localizedDescription)
        }
        session = current
        lab.note = current.row.result
        if both {
          metrics.append(current.row)
          tracking = nil
        }
        if Date().timeIntervalSince(start) >= 1800 {
          lab.note = "Sweep stopped at 30 minutes."
          break
        }
      }
      if both {
        lab.note = "Paired sweep ended · \(metrics.count) trials recorded. Memory retrieval off."
      }
    }
  }
  func save(_ lab: Lab) throws {
    guard let session, let config, config.notes.isEmpty, !useMemory else {
      throw Failure.message("Only note-free simulations with memory off can be saved.")
    }
    try Vault().put("agent-simulation-1", session)
    lab.note = "Saved invented state, limits and actions only. Deadline continues."
  }
  func restore(_ lab: Lab) throws {
    guard let saved = try Vault().get("agent-simulation-1", as: AgentSession.self),
      (0...1_000_000).contains(saved.state.seed), (0...4).contains(saved.state.offset)
    else { throw Failure.message("No compatible saved simulation.") }
    var s = lab.settings
    try saved.row.preset.apply(&s)
    s.notes = ""
    reset()
    useMemory = false
    config = s
    session = saved
    family = saved.state.family
    seed = saved.state.seed
    mode = saved.row.strategy
    lab.note =
      "Restored paused. The next step checks the model revision. No approval or private notes restored."
  }
  func export() throws {
    let panel = NSSavePanel()
    panel.allowedContentTypes = [.json]
    panel.message =
      "Includes your hypothesis and experiment metrics. Omits screenshots, prompts, notes, model paths and generated text."
    guard panel.runModal() == .OK, let url = panel.url else { return }
    struct Record: Encodable {
      let version = 1, scorer = "scenario-v1", question: String, rows: [RunMetrics]
    }
    var sanitized = metrics
    for i in sanitized.indices {
      sanitized[i].model = String(sanitized[i].model.suffix(64))
      if sanitized[i].result.hasPrefix("Failed") { sanitized[i].result = "Failed" }
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(Record(question: frozenQuestion, rows: sanitized)).write(
      to: url, options: .atomic)
  }
}
