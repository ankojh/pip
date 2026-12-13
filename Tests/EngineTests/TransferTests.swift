import Engine
import Foundation
import Testing

@testable import Pip

@MainActor @Test(.enabled(if: ProcessInfo.processInfo.environment["PIP_MODEL_TEST"] == "1"))
func transferPilot() async throws {
  let lab = Lab()
  lab.settings.structured = true
  lab.library.read = true
  for family in 0...2 {
    let start = World(seed: 1, family: family)
    for text in [
      "", "Compare requested and selected items. Toggle one missing item at a time.",
      "Always click the top-left tile.",
    ] {
      lab.library.items = text.isEmpty ? [] : [Experience(cue: "select", text: text, enabled: true)]
      lab.practice.reset(start)
      lab.play(loop: true)
      while lab.busy { try await Task.sleep(for: .milliseconds(100)) }
      let steps = lab.practice.steps
      #expect(!steps.isEmpty)
      #expect(steps.first?.trial.answer.blocks.count == lab.library.items.count)
      print("Transfer", family, text.prefix(7), lab.practice.world.verified, steps.count, lab.note)
    }
  }
  lab.library.items = []
  #expect(lab.library.notes("select").isEmpty)
  lab.bridge.stop()
}
