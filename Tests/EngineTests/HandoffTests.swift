import Engine
import Testing

@Test func reviewedTransfers() throws {
  for reverse in [false, true] {
    var world = Handoff(reverse: reverse)
    world.change(to: world.destination)
    let first = try #require(world.propose(.scroll(2)))
    world.change(to: 2)
    let stale = world.confirm(first)
    #expect(!stale && world.propose(.focus) == nil)
    world.change(to: world.destination)
    for op in [Handoff.Operation.scroll(2), .focus, .write(world.payload)] {
      let p = try #require(world.propose(op))
      let ok = world.confirm(p, delay: true)
      let duplicate = world.confirm(p)
      #expect(ok && !duplicate)
    }
    world.change(to: 2)
    world.observe()
    #expect(world.pending && world.writes.count == 1)
    world.change(to: world.destination)
    #expect(world.propose(.write(world.payload)) == nil)
    world.observe()
    #expect(world.verified)
  }
}
