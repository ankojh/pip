import Engine
import SwiftUI

/// A read-only conversation tied to one selected window. Only the observer can
/// supply a new frame. This view has no connection to the input journal.
struct GuideView: View {
  @EnvironmentObject var lab: Lab
  let screen: Screen
  let capture: () -> Void
  @Binding var target: CGPoint?
  @State private var goal = ""
  @State private var mode = Strategy.plan
  @State private var answer: Deliberation?
  @State private var history = [String]()
  @State private var outcome = ""
  @State private var error = ""
  @State private var needsObservation = false
  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 12) {
        Label("Guide me", systemImage: "location.viewfinder").font(.title2.bold())
        Text(
          "Pip proposes a next step on this copy. You operate the window. Describe what changed before capturing it again."
        ).font(.callout)
        TextField("What are you trying to do?", text: $goal, axis: .vertical).disabled(
          !history.isEmpty || answer != nil)
        StrategyPicker(strategy: $mode)
        Text("Uses Decision sampling and checkpoint. Notes and memory are excluded.").font(.caption)
        if let answer {
          DecisionTrace(result: answer)
          TextField("What did you observe?", text: $outcome, axis: .vertical).lineLimit(2...4)
          Button("Record outcome & recapture") {
            history.append("User observed: " + String(outcome.prefix(200)))
            outcome = ""
            self.answer = nil
            target = nil
            needsObservation = true
            capture()
          }.disabled(outcome.isEmpty || history.count >= 12)
        }
        if needsObservation { Text("A fresh capture is required.").foregroundStyle(.orange) }
        if !error.isEmpty { Text(error).foregroundStyle(.orange) }
        HStack {
          Button("Suggest a step") { ask() }.buttonStyle(.borderedProminent).disabled(
            goal.isEmpty || history.count >= 12 || needsObservation)
          Button("Clear") {
            goal = ""
            outcome = ""
            target = nil
            history = []
            answer = nil
            error = ""
            needsObservation = false
          }
        }
        if !history.isEmpty {
          Text("Your observations").font(.headline)
          ForEach(history.indices, id: \.self) { i in Text(history[i]) }
        }
      }.frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 12)
    }.frame(width: 310).disabled(lab.busy)
      .onChange(of: screen.id) {
        answer = nil
        target = nil
        error = ""
        needsObservation = false
      }
  }
  func ask() {
    let t = UUID()
    let image = screen
    let g = goal
    let mode = self.mode
    let notes = history
    lab.ticket = t
    lab.busy = true
    target = nil
    error = ""
    answer = nil
    var config = lab.settings
    config.notes = ""
    lab.note = "Reading a copy locally. Input is off."
    Task {
      defer { if lab.ticket == t { lab.busy = false } }
      do {
        let reply = try await lab.decide(
          image, goal: g, strategy: mode, history: notes, memory: false, config: config)
        guard lab.ticket == t else { return }
        answer = reply
        target = reply.proposal?.pixel(image)
        lab.note = "Read-only suggestion. Verify it before taking action."
      } catch { if lab.ticket == t { self.error = error.localizedDescription } }
    }
  }
}
