import CoreGraphics
import Foundation

public struct Fit {
  public let frame: CGRect
  public let scale: CGFloat
  public init(source: CGSize, view: CGSize) {
    scale = min(view.width / source.width, view.height / source.height)
    let w = source.width * scale
    let h = source.height * scale
    frame = CGRect(x: (view.width - w) / 2, y: (view.height - h) / 2, width: w, height: h)
  }
  public func pixel(_ p: CGPoint) -> CGPoint? {
    guard scale > 0, frame.contains(p) else { return nil }
    return CGPoint(x: floor((p.x - frame.minX) / scale), y: floor((p.y - frame.minY) / scale))
  }
  public func center(_ p: CGPoint) -> CGPoint {
    CGPoint(x: frame.minX + (p.x + 0.5) * scale, y: frame.minY + (p.y + 0.5) * scale)
  }
}

public struct Action: Codable, Equatable {
  public var kind: String
  public var expected: String
  public var x, y: Int?
  public init(_ kind: String, expected: String, x: Int? = nil, y: Int? = nil) {
    self.kind = kind
    self.expected = expected
    self.x = x
    self.y = y
  }
  public var valid: Bool {
    guard !expected.isEmpty else { return false }
    if kind == "click" { return (0...1000).contains(x ?? -1) && (0...1000).contains(y ?? -1) }
    return ["ask", "finish"].contains(kind) && x == nil && y == nil
  }
  public func point(in size: CGSize) -> CGPoint? {
    guard valid, let x, let y, size.width > 0, size.height > 0 else { return nil }
    return CGPoint(
      x: min(size.width - 1, floor(CGFloat(x) * size.width / 1000)),
      y: min(size.height - 1, floor(CGFloat(y) * size.height / 1000)))
  }
}

public struct Sampling: Codable, Equatable {
  public var topK = 0, seed = 17
  public var topP = 1.0, minP = 0.0, penalty = 1.0
  public var trace = false
  public init() {}
  public var valid: Bool {
    (0...500).contains(topK) && (0...1_000_000).contains(seed) && (0.01...1).contains(topP)
      && (0...1).contains(minP) && (0.5...2).contains(penalty)
  }
  public var payload: [String: Any] {
    ["topK": topK, "seed": seed, "topP": topP, "minP": minP, "penalty": penalty, "trace": trace]
  }
}
public struct TokenOption: Codable {
  public let id: Int, piece: String, probability: Double
}
public struct RunSettings: Codable, Equatable {
  public var sampling: Sampling?
  public var sampler: Sampling {
    get { sampling ?? Sampling() }
    set { sampling = newValue }
  }
  public var edge = 512, limit = 96
  public var temperature = 0.0
  public var notes = ""
  public var budget = 4096
  public var planning = false
  public var structured = false
  public var model = ""
  public init() {}
}
public struct Block: Codable {
  public let text: String, tokens: Int, kept: Bool
}
public struct Prediction: Codable {
  public var trace: [[TokenOption]]?
  public var tensorShape: [Int]?
  public var memoryIDs: [UUID]?
  public let blocks: [Block]
  public let action: Action?
  public let raw, prompt, model, digest, reason: String
  public let inputs, outputs, grid: [Int]
  public let pieces: [String]
  public let width, height, visual: Int
  public let preview: Data
  public let total, load, prepare, first, generate, peak: Double
}
public struct Trial: Codable, Identifiable {
  public var id = UUID()
  public var settings: RunSettings
  public var answer: Prediction
  public init(settings: RunSettings, answer: Prediction) {
    self.settings = settings
    self.answer = answer
  }
}
public enum Failure: LocalizedError {
  case message(String)
  public var errorDescription: String? {
    if case .message(let s) = self { return s }
    return nil
  }
}
