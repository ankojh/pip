import CoreGraphics
import Foundation

public struct World: Codable, Equatable {
  public var seed: Int
  public var family: Int
  public private(set) var selected: Set<String> = []
  public private(set) var shifted = false
  public private(set) var pending: String?
  public var delay = false
  public init(seed: Int = 0, family: Int = 0) {
    self.seed = seed
    self.family = family
  }
  public var names: [String] {
    [
      ["Iris", "Fern", "Lily", "Moss"], ["East", "West", "North", "South"],
      ["Blue", "Mint", "Gold", "Red"],
    ][family]
  }
  public var targets: Set<String> { [names[seed % 4], names[(seed + 1) % 4]] }
  public var goal: String {
    "Select only " + targets.sorted().joined(separator: " and ") + ". Click an unselected item."
  }
  public var verified: Bool { selected == targets && pending == nil }
  public var regions: [(String, CGRect)] {
    (0..<4).map { i in
      let name = names[(i + seed * 3 + (shifted ? 1 : 0)) % 4]
      return (name, CGRect(x: 60 + (i % 2) * 455, y: 135 + (i / 2) * 195, width: 385, height: 148))
    }
  }
  public mutating func shuffle() { shifted.toggle() }
  public mutating func settle() {
    if let value = pending {
      if !selected.insert(value).inserted { selected.remove(value) }
      pending = nil
    }
  }
  public mutating func step(_ a: Action) -> String {
    guard pending == nil else { return "Unknown effect · reconcile first" }
    guard let point = a.point(in: CGSize(width: 960, height: 600)) else {
      return a.kind == "finish" ? (verified ? "Verified" : "False completion") : "Handback"
    }
    guard let item = regions.first(where: { $0.1.contains(point) }) else { return "No change" }
    pending = item.0
    if delay { return "Unknown effect · wait for evidence" }
    settle()
    return verified ? "Goal verified" : "Changed \(item.0)"
  }
}

public struct Limits: Codable {
  public var until: Date
  public var actions, calls, tokens: Int
  public private(set) var stopped = false
  public init(actions: Int = 6, seconds: TimeInterval = 120, calls: Int = 8, tokens: Int = 24000) {
    until = Date().addingTimeInterval(seconds)
    self.actions = actions
    self.calls = calls
    self.tokens = tokens
  }
  public var active: Bool { !stopped && Date() < until && actions > 0 && calls > 0 && tokens > 0 }
  public mutating func stop() { stopped = true }
  public mutating func debit(tokens cost: Int, action: Bool) -> Bool {
    guard active, cost >= 0, cost <= tokens else {
      stop()
      return false
    }
    tokens -= cost
    calls -= 1
    if action { actions -= 1 }
    return true
  }
}
