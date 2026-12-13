import Engine
import SwiftUI
import Testing

@testable import Pip

private func move(
  _ kind: String, x: Int? = nil, y: Int? = nil, lines: Int? = nil, text: String? = nil,
  fact: String? = nil
) -> Move {
  Move(
    kind: kind, expected: "synthetic change", plan: nil, fact: fact, x: x, y: y, lines: lines,
    text: text)
}

@MainActor @Test func simulatedActionsAndBoundary() {
  for seed in 0..<8 {
    var w = Scenario(family: .transfer, seed: seed)
    let original = w
    _ = w.apply(move("handoff", fact: "wrong"), in: w.screen())
    #expect(w == original)
    _ = w.apply(move("handoff", fact: w.phrase), in: w.screen())
    #expect(w.page == 1)
    _ = w.apply(move("type", text: w.phrase), in: w.screen())
    #expect(w.writes == 0)
    _ = w.apply(move("click", x: 500, y: Int(w.field.midY * 1000 / 600)), in: w.screen())
    #expect(w.focus)
    _ = w.apply(move("type", text: "wrong"), in: w.screen())
    #expect(w.writes == 0)
    _ = w.apply(move("type", text: w.phrase), in: w.screen())
    _ = w.apply(move("type", text: w.phrase), in: w.screen())
    #expect(w.completed && w.writes == 1)
    var scroll = Scenario(family: .scroll, seed: seed)
    _ = scroll.apply(move("scroll", x: 500, y: 500, lines: 5), in: scroll.screen())
    #expect(scroll.offset == 0)
    _ = scroll.apply(move("scroll", x: 500, y: 500, lines: 4), in: scroll.screen())
    #expect(scroll.offset == 4)
    _ = scroll.apply(
      move("click", x: 500, y: Int(scroll.row(seed % 4).midY * 1000 / 600)), in: scroll.screen())
    #expect(scroll.completed)
  }
}
@Test func independentLabels() {
  var scoring = Assessment()
  let size = CGSize(width: 1000, height: 1000)
  let a = Action("click", expected: "x", x: 50, y: 50)
  #expect(scoring.score(a, size: size) == "Unscored")
  scoring.regions = [
    CGRect(x: 0, y: 0, width: 10, height: 10), CGRect(x: 50, y: 50, width: 10, height: 10),
  ]
  #expect(scoring.score(a, size: size) == "Hit")
  #expect(scoring.score(Action("click", expected: "x", x: 60, y: 60), size: size) == "Miss")
  #expect(scoring.score(Action("finish", expected: "x"), size: size) == "False completion")
  #expect(scoring.score(nil, size: size) == "Invalid response")
}
@MainActor @Test func memoryConflictsAndScope() {
  let lib = Library()
  lib.read = true
  var a = Experience(cue: "blue list", text: "first")
  a.keywords = true
  a.enabled = true
  a.exclusion = "private"
  lib.items = [a]
  #expect(lib.notes("list all blue entries").count == 1)
  #expect(lib.notes("list private blue entries").isEmpty)
  var b = a
  b.id = UUID()
  b.text = "opposite"
  lib.items.append(b)
  #expect(lib.notes("blue list").isEmpty)
}
@Test func journalReceiptSurvivesRestart() throws {
  let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: dir) }
  let url = dir.appendingPathComponent("receipt.sqlite")
  let id = UUID()
  let sid = UUID()
  let receipt = Receipt(
    session: sid, kind: "scroll", window: 0, remaining: 3, calls: 10, tokens: 8000, expires: Date())
  try Journal(Vault(url)).transition(id, to: .pending, receipt: receipt)
  try Journal(Vault(url)).transition(id, to: .sent)
  let db = try Journal(Vault(url))
  #expect(try db.events().last?.receipt?.session == sid)
  #expect(throws: Error.self) { try db.transition(UUID(), to: .pending) }
  try db.transition(id, to: .verified)
  #expect(try db.events().last?.receipt?.tokens == 8000)
}
@MainActor @Test(.enabled(if: ProcessInfo.processInfo.environment["PIP_MODEL_TEST"] == "1"))
func agentPilot() async throws {
  let lab = Lab()
  let p = lab.agent
  defer {
    lab.stop()
    lab.bridge.stop()
  }
  for family in Scenario.Family.allCases {
    let w = Scenario(family: family, seed: 0)
    for strategy in [Strategy.direct, .plan] {
      let d = try await lab.decide(
        w.screen(), goal: w.goal, strategy: strategy, history: ["Current window A."],
        handoff: family == .transfer, memory: false, config: RunSettings())
      print("FIRST", family, strategy, d.calls[0].raw)
    }
  }
  p.baseline = RunSettings()
  p.mode = .plan
  p.originalMode = .direct
  p.seed = Int(ProcessInfo.processInfo.environment["PIP_PILOT_SEED"] ?? "0") ?? 0
  p.repetitions = 2
  p.run(lab, loop: true, both: true)
  while lab.busy { try await Task.sleep(for: .milliseconds(150)) }
  #expect(p.metrics.count == 20)
  for row in p.metrics {
    print(
      "PILOT", row.seed, row.family.rawValue, row.arm, row.success, row.result, row.firstActions,
      row.calls,
      row.tokens, row.seconds, row.peak)
    if row.family == .missing && row.success { #expect(row.actions == 0) }
    #expect(!row.result.hasPrefix("Failed"))
    #expect(row.finished && row.calls <= 18 && row.tokens <= 48000 && row.actions <= 8)
  }
  var s = RunSettings()
  s.sampler.trace = true
  s.sampler.topK = 12
  s.sampler.topP = 0.95
  s.sampler.minP = 0.02
  s.sampler.penalty = 1.05
  let w = Scenario(family: .select, seed: 7)
  for strategy in [Strategy.vote, .critic] {
    let decision = try await lab.decide(
      w.screen(), goal: w.goal, strategy: strategy, history: [], memory: false, config: s)
    #expect(decision.calls.count == 3)
    print("BRANCH", strategy.rawValue, decision.message, decision.proposal?.kind ?? "abstained")
    for call in decision.calls {
      let trace = try #require(call.trace)
      #expect(trace.count == min(64, call.outputs.count))
      #expect(trace.allSatisfy { $0.count == 5 && $0.reduce(0) { $0 + $1.probability } <= 1.0001 })
    }
  }
}
