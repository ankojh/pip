import CoreGraphics
import Foundation

public struct Surface: Equatable {
  public let window: UInt32, frame: CGRect, pixels: CGSize, fingerprint: Data
  public init(window: UInt32, frame: CGRect, pixels: CGSize, fingerprint: Data) {
    self.window = window
    self.frame = frame
    self.pixels = pixels
    self.fingerprint = fingerprint
  }
  public func desktop(_ point: CGPoint) -> CGPoint? {
    guard CGRect(origin: .zero, size: pixels).contains(point), frame.width > 0, frame.height > 0
    else { return nil }
    return CGPoint(
      x: frame.minX + (point.x + 0.5) * frame.width / pixels.width,
      y: frame.minY + (point.y + 0.5) * frame.height / pixels.height)
  }
}
/// Redacted facts survive a restart. They never identify an actionable PID or carry consent.
public struct Receipt: Codable {
  public let session: UUID, kind: String, window: Int, remaining: Int, calls: Int, tokens: Int,
    expires: Date
  public init(
    session: UUID, kind: String, window: Int, remaining: Int, calls: Int, tokens: Int, expires: Date
  ) {
    self.session = session
    self.kind = kind
    self.window = window
    self.remaining = remaining
    self.calls = calls
    self.tokens = tokens
    self.expires = expires
  }
}
public struct Intent: Codable, Identifiable {
  public let id: UUID, date: Date
  public var state: State
  public var receipt: Receipt?
  public enum State: String, Codable { case pending, sent, cancelled, verified, contradicted }
  public var unresolved: Bool { state == .pending || state == .sent }
}
public final class Journal {
  private let store: Vault
  public init(_ store: Vault) { self.store = store }
  public func events() throws -> [Intent] { try store.get("intents", as: [Intent].self) ?? [] }
  public func transition(_ id: UUID, to state: Intent.State, receipt: Receipt? = nil) throws {
    try store.transaction {
      var log = try events()
      let current = log.last(where: { $0.id == id })
      switch (current?.state, state) {
      case (nil, .pending):
        if log.last?.unresolved == true {
          throw Failure.message("Previous effect remains unresolved")
        }
      case (.pending, .verified), (.pending, .contradicted), (.pending, .sent),
        (.pending, .cancelled), (.sent, .verified), (.sent, .contradicted):
        break
      default: throw Failure.message("Invalid or duplicate intent")
      }
      log.append(Intent(id: id, date: Date(), state: state, receipt: current?.receipt ?? receipt))
      try store.put("intents", log)
    }
  }
}

/// This boundary has no general-purpose desktop actuator.
public struct ReviewedClick {
  public let id = UUID(), surface: Surface, point: CGPoint, created = Date()
  public init(surface: Surface, point: CGPoint) {
    self.surface = surface
    self.point = point
  }
  public func submit(
    journal: Journal, approval: UUID, current: () -> Surface?, send: (CGPoint) throws -> Void
  ) throws {
    guard approval == id, let mapped = surface.desktop(point) else {
      throw Failure.message("Review required")
    }
    try journal.transition(id, to: .pending)
    guard let fresh = current(), fresh == surface, Date().timeIntervalSince(created) < 15 else {
      try journal.transition(id, to: .cancelled)
      throw Failure.message("Target changed. No click sent.")
    }
    try send(mapped)
    try journal.transition(id, to: .sent)
  }
}
