import CoreGraphics
import Engine
import Foundation
import Testing

@Test func interruptedClick() throws {
  let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: file) }
  let s = Surface(
    window: 7, frame: CGRect(x: -100, y: 30, width: 100, height: 150),
    pixels: CGSize(width: 200, height: 300), fingerprint: Data([1]))
  let j = Journal(try Vault(file))
  let a = ReviewedClick(surface: s, point: .zero)
  var posts = [CGPoint]()
  #expect(throws: Error.self) {
    try a.submit(journal: j, approval: a.id, current: { nil }, send: { posts.append($0) })
  }
  #expect(posts.isEmpty)
  let b = ReviewedClick(surface: s, point: .zero)
  try b.submit(journal: j, approval: b.id, current: { s }, send: { posts.append($0) })
  let reopened = Journal(try Vault(file))
  #expect(posts == [CGPoint(x: -99.75, y: 30.25)])
  #expect(throws: Error.self) { try reopened.transition(UUID(), to: .pending) }
  try reopened.transition(b.id, to: .verified)
  #expect(throws: Error.self) { try reopened.transition(b.id, to: .pending) }
}

@Test func commitAndCrashBoundaries() throws {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: url) }
  let db = try Vault(url)
  let journal = Journal(db)
  let s = Surface(
    window: 1, frame: CGRect(x: 0, y: 0, width: 40, height: 40),
    pixels: CGSize(width: 40, height: 40), fingerprint: Data([1]))
  let a = ReviewedClick(surface: s, point: CGPoint(x: 5, y: 4))
  var observed = false
  #expect(throws: Error.self) {
    try a.submit(journal: journal, approval: a.id, current: { s }) { _ in
      let committed = try Journal(Vault(url)).events()
      observed = committed.last?.state == .pending
      throw Failure.message("Interruption")
    }
  }
  #expect(observed)
  #expect(throws: Error.self) { try Journal(Vault(url)).transition(UUID(), to: .pending) }
  try journal.transition(a.id, to: .contradicted)
  var sent = false
  let b = ReviewedClick(surface: s, point: .zero)
  #expect(throws: Error.self) {
    try b.submit(
      journal: journal, approval: b.id,
      current: { Surface(window: 1, frame: s.frame, pixels: s.pixels, fingerprint: Data([2])) }
    ) { _ in sent = true }
  }
  try db.put("intents", "unreadable")
  let c = ReviewedClick(surface: s, point: .zero)
  #expect(throws: Error.self) {
    try c.submit(journal: journal, approval: c.id, current: { s }) { _ in sent = true }
  }
  #expect(!sent)
}
