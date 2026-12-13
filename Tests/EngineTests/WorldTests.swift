import Engine
import Foundation
import Testing

@testable import Pip

func choice(_ w: World, _ name: String) -> Action {
  let r = w.regions.first { $0.0 == name }!.1
  return Action(
    "click", expected: "select", x: Int(r.midX * 1000 / 960), y: Int(r.midY * 1000 / 600))
}
@Test func simulated() {
  for family in 0...2 {
    var w = World(seed: 1, family: family)
    let start = w
    #expect(w.step(Action("finish", expected: "done")) == "False completion")
    for n in w.targets.sorted() { _ = w.step(choice(w, n)) }
    #expect(w.verified)
    w = start
    w.shuffle()
    for n in w.targets.sorted().reversed() {
      w.delay = true
      let a = choice(w, n)
      _ = w.step(a)
      let pending = w
      _ = w.step(a)
      #expect(w == pending && !w.verified)
      w.settle()
    }
    #expect(w.verified)
  }
  var limits = Limits(actions: 1)
  let sent = limits.debit(tokens: 42, action: true)
  #expect(sent)
  #expect(!limits.active)
  limits.stop()
  let retry = limits.debit(tokens: 0, action: false)
  #expect(!retry)
}
@MainActor @Test(.enabled(if: ProcessInfo.processInfo.environment["PIP_MODEL_TEST"] == "1"))
func practiceRun() async throws {
  let lab = Lab()
  for family in [0, 1, 2] {
    lab.practice.reset(World(seed: 3, family: family))
    lab.play(loop: true)
    while lab.busy { try await Task.sleep(for: .milliseconds(100)) }
    print(
      "Family", family, lab.practice.steps.map { $0.result + " " + $0.trial.answer.raw },
      lab.practice.world.verified, lab.note)
    #expect(!lab.practice.steps.isEmpty && lab.practice.steps.count <= 6)
  }
  lab.bridge.stop()
}
