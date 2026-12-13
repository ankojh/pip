import Engine
import Foundation
import Testing

@testable import Pip

@MainActor @Test(.enabled(if: ProcessInfo.processInfo.environment["PIP_MODEL_TEST"] == "1"))
func formatExperiment() async throws {
  let lab = Lab()
  lab.settings.structured = true
  for n in [0, 1, 2] {
    lab.practice.reset(World(seed: 3, family: n))
    lab.play(loop: true)
    while lab.busy { try await Task.sleep(for: .milliseconds(100)) }
    print("Structured", n, lab.practice.steps.map { $0.trial.answer.raw }, lab.note)
    #expect(!lab.practice.steps.isEmpty)
  }
  lab.bridge.stop()
}
