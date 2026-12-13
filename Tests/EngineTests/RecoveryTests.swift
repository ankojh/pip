import Engine
import Foundation
import Testing

@testable import Pip

@MainActor @Test func reconcile() throws {
  var world = World()
  world.delay = true
  _ = world.step(choice(world, "Fern"))
  var c = Checkpoint(world: world, limits: Limits(actions: 2), lastKnown: [], count: 1)
  let p = Practice()
  try c.restore(p)
  #expect(p.world.pending == "Fern" && !c.resumeAllowed)
  p.world.settle()
  #expect(p.limits.actions == 2 && p.world.selected == ["Fern"])
  c.pendingIntent = UUID()
  #expect(throws: Error.self) { try c.restore(p) }
  c.pendingIntent = nil
  c.limits = Limits(seconds: -1)
  #expect(!c.resumeAllowed)
}
