import Engine
import SwiftUI
import Testing

@testable import Pip

@Test(.enabled(if: ProcessInfo.processInfo.environment["PIP_MODEL_TEST"] == "1"))
func bridgeRoundTrip() async throws {
  let bridge = Bridge()
  let cancelled = Task {
    try await bridge.send(
      ["op": "research", "experiment": "train", "rate": 0.01, "width": 32, "steps": 250],
      as: Report.self)
  }
  try await Task.sleep(for: .milliseconds(100))
  bridge.stop()
  do {
    _ = try await cancelled.value
    Issue.record("Cancelled job completed")
  } catch {}
  let r = try await bridge.send(
    ["op": "research", "experiment": "update", "label": 1, "rate": 0.1, "temperature": 2.0],
    as: Report.self)
  #expect(r.lines.contains(where: { $0.contains("1.407") }))
  let a = try await bridge.send(
    [
      "op": "research", "experiment": "reference", "head": 1, "layer": 3, "position": -1,
      "text": "One token at a time",
    ], as: Report.self)
  #expect(a.attention?.isEmpty == false)
  bridge.stop()
}

@MainActor @Test(.enabled(if: ProcessInfo.processInfo.environment["PIP_MODEL_TEST"] == "1"))
func pairedRestore() async throws {
  let lab = Lab()
  let source = Experience(cue: "play", text: "Choose the correct recording", enabled: true)
  lab.library.read = true
  lab.library.items = [source]
  lab.predict()
  while lab.busy { try await Task.sleep(for: .milliseconds(100)) }
  let first = try #require(lab.current)
  lab.settings.edge = 1024
  lab.predict()
  while lab.busy { try await Task.sleep(for: .milliseconds(100)) }
  #expect(lab.trials.count == 2 && lab.current?.answer.digest != first.answer.digest)
  lab.reset()
  #expect(lab.current?.id == first.id)
  let saved = Saved(summary: "Practice", goal: lab.goal, png: lab.screen.png, trials: lab.trials)
  let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: dir) }
  let path = dir.appendingPathComponent("test.db")
  try Vault(path).put("history", [saved])
  let rows = try Vault(path).get("history", as: [Saved].self)
  #expect(rows?.first?.trials?.first?.answer.digest == first.answer.digest)
  try lab.library.replace(source, delete: true, store: Vault(path))
  let erased = try Vault(path).get("history", as: [Saved].self)
  #expect(erased?.first?.png == nil && erased?.first?.trials == nil)
  let draft = try await lab.bridge.send(
    [
      "op": "procedure",
      "evidence": ["Select two values", "Selected Lily", "Selected Iris", "Goal verified"],
    ], as: MemoryView.Suggestion.self)
  #expect(!draft.text.isEmpty)
  print("Suggested rule", draft.text)
  lab.bridge.stop()
}
