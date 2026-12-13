import Engine
import SwiftUI

/// Evidence for the local evaluator only. Never include this object in a worker request.
struct Assessment: Codable {
  var regions = [CGRect]()
  var allowAsk = false
  var allowFinish = false
  var hypothesis = "", explanation = "", next = ""
  var labelled: Bool { !regions.isEmpty || allowAsk || allowFinish }
  func score(_ action: Action?, size: CGSize) -> String {
    guard let a = action, a.valid else { return "Invalid response" }
    guard labelled else { return "Unscored" }
    if let p = a.point(in: size) { return regions.contains { $0.contains(p) } ? "Hit" : "Miss" }
    if a.kind == "ask" { return allowAsk ? "Correct deferral" : "Unnecessary deferral" }
    return allowFinish ? "Valid finish" : "False completion"
  }
}
struct Scoring: View {
  @EnvironmentObject var lab: Lab
  @State private var first: CGPoint?
  @State private var trial = ""
  @State private var direct = ""
  @State private var pairs = [Trial]()
  @State private var snapshot: Assessment?
  var body: some View {
    DisclosureGroup("Mark correct answers") {
      VStack(alignment: .leading, spacing: 8) {
        Text(
          "Private labels stay with the scorer. Select two opposite corners on the original screen. Add more rectangles for alternative answers."
        ).font(.caption)
        Button(first == nil ? "Use selected pixel as corner" : "Complete rectangle") {
          guard let p = lab.pixel else { return }
          if let origin = first {
            lab.assessment.regions.append(
              CGRect(
                x: min(origin.x, p.x), y: min(origin.y, p.y), width: abs(origin.x - p.x) + 1,
                height: abs(origin.y - p.y) + 1))
            first = nil
          } else {
            first = p
          }
        }.disabled(lab.pixel == nil || lab.processed || lab.compare)
        if let first { Text("First corner · \(Int(first.x)), \(Int(first.y))").font(.caption) }
        ForEach(lab.assessment.regions.indices, id: \.self) { i in
          let rect = lab.assessment.regions[i]
          HStack {
            Text("Area \(i+1) · \(Int(rect.width)) × \(Int(rect.height)) px")
            Spacer()
            Button("Remove") { lab.assessment.regions.remove(at: i) }
          }
        }
        Toggle("Asking is valid", isOn: $lab.assessment.allowAsk)
        Toggle("Finishing is valid", isOn: $lab.assessment.allowFinish)
        Button("Clear labels") {
          first = nil
          lab.assessment.regions = []
          lab.assessment.allowAsk = false
          lab.assessment.allowFinish = false
          trial = ""
        }
        Text("Simulated predictor · no model").bold()
        HStack {
          Button("Selected point") {
            guard let p = lab.pixel else { return }
            let size = lab.screen.size
            trial = lab.assessment.score(
              Action(
                "click", expected: "simulated", x: Int(((p.x + 0.5) * 1000 / size.width).rounded()),
                y: Int(((p.y + 0.5) * 1000 / size.height).rounded())), size: size)
          }.disabled(lab.pixel == nil || lab.processed || lab.compare)
          Button("Ask") {
            trial = lab.assessment.score(
              Action("ask", expected: "simulated"), size: lab.screen.size)
          }
          Button("Finish") {
            trial = lab.assessment.score(
              Action("finish", expected: "simulated"), size: lab.screen.size)
          }
        }
        if !trial.isEmpty { Text("Simulated · " + trial) }
        ForEach(lab.trials.indices, id: \.self) { i in
          Text(
            "Run \(i+1) · "
              + lab.assessment.score(lab.trials[i].answer.action, size: lab.screen.size))
        }
        Divider()
        Text("Can it locate the target when named?").bold()
        TextField("Direct instruction for the same result", text: $direct, axis: .vertical)
        Text(
          "Compare with the original goal. Same settings and pixels, memory retrieval off. Two predictions."
        ).font(.caption)
        Button("Compare instructions") { compare() }.disabled(
          direct.isEmpty || !lab.assessment.labelled || direct == lab.goal)
        ForEach(pairs.indices, id: \.self) { i in
          let a = pairs[i].answer
          Text(
            (i == 0 ? "Named" : "Goal") + " · "
              + (snapshot?.score(a.action, size: lab.screen.size) ?? "Unscored")
          ).bold()
          Text("\(a.raw) · \(a.total,specifier:"%.2f")s").textSelection(.enabled)
        }
      }
    }.disabled(lab.busy || !lab.clean)
    DisclosureGroup("Learning notes") {
      TextField("What do you predict?", text: $lab.assessment.hypothesis, axis: .vertical)
      TextField("What changed, and why?", text: $lab.assessment.explanation, axis: .vertical)
      TextField("What will you try next?", text: $lab.assessment.next, axis: .vertical)
      Text("Only a full inspection saves labels and notes. Freezing a new decision clears them.")
        .font(.caption)
    }.disabled(!lab.clean || lab.busy)
  }
  func compare() {
    let t = UUID()
    let s = lab.settings
    let goals = [direct, lab.goal]
    let image = lab.screen
    lab.ticket = t
    lab.busy = true
    pairs = []
    snapshot = lab.assessment
    Task {
      defer { if lab.ticket == t { lab.busy = false } }
      do {
        for goal in goals {
          let a = try await lab.infer(image, goal, settings: s, memory: false)
          guard lab.ticket == t else { return }
          pairs.append(Trial(settings: s, answer: a))
        }
        lab.note = "Scored both instructions against the same frozen labels."
      } catch { if lab.ticket == t { lab.note = error.localizedDescription } }
    }
  }
}
