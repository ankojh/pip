import Engine
import Foundation
import Testing

@testable import Pip

@Test func presets() throws {
  var s = RunSettings()
  s.notes = "untrusted"
  s.model = "/local/path"
  let data = try JSONEncoder().encode(Preset(s))
  #expect(!String(decoding: data, as: UTF8.self).contains("local"))
  var child = RunSettings()
  var p = try JSONDecoder().decode(Preset.self, from: data)
  try p.apply(&child)
  #expect(child.notes.isEmpty && child.model.isEmpty)
  p.limit = -1
  #expect(throws: Error.self) { try p.apply(&child) }
}
@MainActor @Test(.enabled(if: ProcessInfo.processInfo.environment["PIP_MODEL_TEST"] == "1"))
func planningRun() async throws {
  let lab = Lab()
  lab.settings.budget = 512
  lab.settings.notes = "First note\n" + String(repeating: " a", count: 450)
  let a = try await lab.infer(.practice, Lab.example, settings: lab.settings)
  #expect(a.blocks.map(\.kept) == [true, false])
  lab.settings = RunSettings()
  for plan in [false, true] {
    lab.settings.planning = plan
    for f in [0, 1, 2] {
      lab.practice.reset(World(seed: 2, family: f))
      lab.play(loop: true)
      while lab.busy { try await Task.sleep(for: .milliseconds(100)) }
      #expect(!lab.practice.steps.isEmpty)
      print("Planning", plan, f, lab.practice.world.verified, lab.practice.steps.count, lab.note)
    }
  }
  lab.bridge.stop()
}
