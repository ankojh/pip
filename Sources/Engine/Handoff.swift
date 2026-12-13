import Foundation

/// Two disposable documents. A new observation is required after every review
/// or change of focus. This type cannot address a running application.
public struct Handoff: Equatable {
  public enum Operation: Equatable {
    case scroll(Int)
    case focus
    case write(String)
    public var label: String {
      switch self {
      case .scroll(let n): return "Scroll \(n) lines"
      case .focus: return "Focus empty title"
      case .write(let s): return "Type “\(s)”"
      }
    }
  }
  public struct Proposal: Equatable {
    public let surface: Int, revision: Int, operation: Operation
    public let id = UUID()
  }
  public let source: Int, payload: String
  public var destination: Int { 1 - source }
  public private(set) var visible: Int
  public private(set) var offset = 0
  public private(set) var focused = false
  public private(set) var writes = [String]()
  public private(set) var revision = 0
  public private(set) var pending = false
  public private(set) var outcome: String?
  public private(set) var log = [String]()
  public var verified: Bool { outcome == payload && writes.count == 1 && !pending }
  public init(reverse: Bool = false) {
    source = reverse ? 1 : 0
    visible = source
    payload = reverse ? "Juniper" : "Delta"
  }
  public mutating func change(to index: Int) {
    visible = index
    focused = false
    revision += 1
    log.append(
      index == destination
        ? "Destination observed. Approval cleared." : "Outside destination. Input blocked.")
  }
  public func propose(_ op: Operation) -> Proposal? {
    guard visible == destination, !pending, writes.isEmpty else { return nil }
    switch op {
    case .scroll(let n): guard (1...4).contains(n), offset + n <= 4 else { return nil }
    case .focus: guard offset >= 2, !focused else { return nil }
    case .write(let s): guard focused, s == payload, s.count <= 24 else { return nil }
    }
    return Proposal(surface: visible, revision: revision, operation: op)
  }
  public mutating func confirm(_ p: Proposal, delay: Bool = false) -> Bool {
    guard p.revision == revision, p.surface == visible, propose(p.operation) != nil else {
      return false
    }
    revision += 1
    switch p.operation {
    case .scroll(let n): offset += n
    case .focus: focused = true
    case .write(let text):
      writes.append(text)
      pending = true
    }
    log.append("Reviewed · " + p.operation.label)
    if pending && !delay { observe() }
    return true
  }
  public mutating func observe() {
    guard pending, visible == destination else { return }
    outcome = writes.last
    pending = false
    revision += 1
    log.append(verified ? "Observed requested title once." : "Result unclear. Hand back.")
  }
}
