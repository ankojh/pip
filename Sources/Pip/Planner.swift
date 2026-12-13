import Engine
import SwiftUI

enum Strategy: String, CaseIterable, Codable {
  case direct, plan, critic, vote
  var calls: Int { self == .critic || self == .vote ? 3 : 1 }
  var explanation: String {
    switch self {
    case .direct: return "Choose one visible next step."
    case .plan: return "Write short subgoals before choosing a step."
    case .critic: return "Sample twice. A third pass checks both against the image and can abstain."
    case .vote: return "Sample three times. Pause unless two agree on an action and location."
    }
  }
}
struct Move: Decodable {
  let kind: String, expected: String, plan: String?, fact: String?, x: Int?, y: Int?, lines: Int?,
    text: String?
  var label: String {
    switch kind {
    case "click": return "Click at \(x ?? -1), \(y ?? -1)"
    case "scroll": return "Scroll \((lines ?? 0)>0 ? "down":"up") \(abs(lines ?? 0)) lines"
    case "type": return "Type “\(text ?? "")”"
    case "handoff": return "Ask to switch windows"
    case "finish": return "Check completion"
    case "wait": return "Wait for the screen"
    default: return "Ask for help"
    }
  }
  func pixel(_ screen: Screen) -> CGPoint? {
    guard kind == "click" || kind == "scroll" else { return nil }
    return Action("click", expected: expected, x: x, y: y).point(in: screen.size)
  }
}
struct Deliberation: Decodable {
  let proposal: Move?, selected: Int, message: String
  var calls: [Prediction]
  var seconds: Double { calls.reduce(0) { $0 + $1.total } }
}
extension Lab {
  func decide(
    _ screen: Screen, goal: String, strategy: Strategy, history: [String], phrase: String = "",
    handoff: Bool = false, memory: Bool = true, config: RunSettings
  ) async throws -> Deliberation {
    var s = config
    if strategy.calls > 1 && s.temperature == 0 { s.temperature = 0.65 }
    let sources = memory ? library.sources(goal) : []
    var reply = try await bridge.send(
      [
        "op": "agent", "goal": goal, "image": screen.png.base64EncodedString(),
        "strategy": strategy.rawValue,
        "history": Array(history.suffix(8)), "canType": !phrase.isEmpty, "phrase": phrase,
        "handoff": handoff,
        "blocks": (memory ? library.notes(goal) : [])
          + s.notes.split(separator: "\n").map(String.init),
        "edge": s.edge,
        "model": s.model, "budget": s.budget, "temperature": s.temperature, "limit": s.limit,
        "sampling": s.sampler.payload,
      ], as: Deliberation.self)
    for i in reply.calls.indices { reply.calls[i].memoryIDs = sources.map(\.id) }
    return reply
  }
}
struct StrategyPicker: View {
  @Binding var strategy: Strategy
  @EnvironmentObject var lab: Lab
  var body: some View {
    Picker("Reasoning", selection: $strategy) {
      ForEach(Strategy.allCases, id: \.self) { Text($0.rawValue.capitalized).tag($0) }
    }.pickerStyle(.segmented)
    Text(strategy.explanation).font(.callout)
    if strategy.calls > 1 && lab.settings.temperature == 0 {
      Text("Samples use 0.65 at greedy settings. The critic stays greedy.").font(.caption)
        .foregroundStyle(.secondary)
    }
  }
}
struct DecisionTrace: View {
  let result: Deliberation
  var body: some View {
    VStack(alignment: .leading, spacing: 9) {
      if let a = result.proposal {
        if let fact = a.fact { Text("Proposed transfer · " + fact).bold() }
        if let plan = a.plan { Label(plan, systemImage: "list.number") }
        Text(a.label).font(.title3.bold()).foregroundStyle(Color.signal)
        Text(a.expected)
      } else {
        Text("No usable decision. Paused.").bold()
      }
      Text(result.message).font(.callout)
      DisclosureGroup("\(result.calls.count) passes · \(result.seconds,specifier:"%.2f") s") {
        ForEach(result.calls.indices, id: \.self) { i in
          let c = result.calls[i]
          VStack(alignment: .leading) {
            Text(
              "Pass \(i+1) \(result.selected==i ? " · selected":"")   \(c.inputs.count) → \(c.outputs.count) tokens"
            ).bold()
            Text(c.raw).font(.caption.monospaced())
            TokenLens(answer: c)
            DisclosureGroup("Prompt and checkpoint") {
              Text(c.prompt + "\n" + c.model).font(.caption.monospaced())
            }
          }.textSelection(.enabled)
        }
      }
    }
  }
}
