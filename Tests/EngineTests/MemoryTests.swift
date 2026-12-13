import Engine
import Foundation
import Testing

@testable import Pip

@MainActor @Test func scopeAndConsent() {
  let library = Library()
  var rule = Experience(cue: "picked", text: "a", demo: true)
  rule.enabled = true
  #expect(!rule.usable)
  rule.confirmed = true
  library.items = [rule]
  #expect(library.notes("picked").isEmpty)
  library.read = true
  #expect(library.notes("Picked").count == 1)
  #expect(library.notes("other").isEmpty)
  rule.expires = Date.distantPast
  #expect(!rule.usable)
  library.begin()
  var w = World()
  let before = w
  _ = w.step(choice(w, w.names[0]))
  library.record(before, w)
  #expect(library.history.count == 1)
  library.discard()
  #expect(library.history.isEmpty && !library.recording)
}
