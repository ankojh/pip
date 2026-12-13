import Charts
import Engine
import SwiftUI
import UniformTypeIdentifiers

struct Report: Codable {
  struct Weight: Codable { let piece: String, id: Int, weight: Double, score: Double? }
  struct Layer: Codable {
    let layer: Int, piece: String, probability: Double, residual: Double, mlp: Double, logit: Double
  }
  struct Policy: Codable { let method: String, step: Int, accuracy: Double }
  let lens: [Layer]?, matrix: [[Double]]?, diagnostics: [[Double]]?, trajectory: [Policy]?
  let title: String, lines: [String], attention: [Weight]?, curve: [[Double]]?
}
enum Study: String, CaseIterable {
  case tokens, update, train, alignment, reference, rounds
  var title: String {
    switch self {
    case .tokens: return "Tokens"
    case .alignment: return "Preferences"
    case .update: return "One update"
    case .train: return "Tiny transformer"
    case .reference: return "Attention"
    case .rounds: return "Self-learning"
    }
  }
  var question: String {
    switch self {
    case .tokens: return "Can a single space change an embedding?"
    case .alignment: return "What does an agent learn from preferences and rewards?"
    case .update: return "Can a model learn without changing its answer?"
    case .train: return "Does lower loss transfer to new examples?"
    case .reference: return "Which parts of a transformer change the next token?"
    case .rounds: return "Does targeting failures beat random practice?"
    }
  }
}
struct ResearchView: View {
  @EnvironmentObject var lab: Lab
  @State private var study = Study.update
  @State private var rate = 0.1
  @State private var temp = 2.0
  @State private var label = 1
  @State private var steps = 50
  @State private var width = 32
  @State private var adapter = false
  @State private var resume = false
  @State private var save = false
  @State private var text = "A good way to learn is"
  @State private var layer = 5
  @State private var head = 3
  @State private var position = -1
  @State private var seed = 17
  @State private var recipe = Recipe()
  @State private var donor = "A good way to teach is"
  @State private var intervention = "head"
  @State private var beta = 0.5
  @State private var noise = 0.0
  @State private var targeted = false
  @State private var learnWithVision = false
  @State private var result: Report?
  @State private var previous: Report?
  @State private var parameters: [String: Any] = [:]
  @State private var earlier = ""
  var request: [String: Any] {
    var q: [String: Any] = ["op": "research", "experiment": study.rawValue]
    switch study {
    case .tokens:
      q["text"] = text
      q["donor"] = donor
    case .alignment:
      q["seed"] = seed
      q["steps"] = steps
      q["rate"] = rate
      q["beta"] = beta
      q["noise"] = noise
    case .update:
      q["label"] = label
      q["temperature"] = temp
      q["rate"] = rate
    case .train:
      q["steps"] = steps
      q["width"] = width
      q["rate"] = rate
      q.merge(recipe.payload) { _, v in v }
      q["adapter"] = adapter
      q["resume"] = resume
      q["save"] = save
    case .reference:
      q["text"] = text
      q["intervention"] = intervention
      if intervention == "patch" { q["donor"] = donor }
      q["layer"] = layer
      q["head"] = head
      q["position"] = position
    case .rounds:
      q["seed"] = seed
      if learnWithVision {
        q["targeted"] = targeted
        q["experiment"] = "learning"
        q["model"] = lab.settings.model
      }
    }
    return q
  }
  func run() {
    lab.bridge.stop()
    let t = UUID()
    let q = request
    lab.ticket = t
    lab.busy = true
    lab.note = "Running an isolated experiment…"
    Task {
      do {
        let report = try await lab.bridge.send(q, as: Report.self)
        guard lab.ticket == t else { return }
        previous = result
        earlier = description(parameters)
        parameters = q
        result = report
        lab.note = "Experiment finished. No changes to the operator."
      } catch { if lab.ticket == t { lab.note = error.localizedDescription } }
      if lab.ticket == t {
        lab.busy = false
        lab.bridge.stop()
      }
    }
  }
  func description(_ q: [String: Any]) -> String {
    q.keys.sorted().filter { $0 != "op" }.map { "\($0) \(q[$0]!)" }.joined(separator: " · ")
  }
  func export() {
    guard let result else { return }
    let p = NSSavePanel()
    p.allowedContentTypes = [.json]
    p.message =
      "Includes all displayed settings, input text, tokens and results. Save only shareable examples."
    if p.runModal() == .OK, let url = p.url {
      do {
        let report = try JSONSerialization.jsonObject(with: JSONEncoder().encode(result))
        let data = try JSONSerialization.data(
          withJSONObject: [
            "schema": 1, "request": parameters.filter { $0.key != "model" }, "report": report,
          ],
          options: [.prettyPrinted, .sortedKeys])
        try data.write(to: url, options: .atomic)
      } catch { lab.note = error.localizedDescription }
    }
  }
  var body: some View {
    VStack(alignment: .leading, spacing: 16) {
      Picker("Study", selection: $study) {
        ForEach(Study.allCases, id: \.self) { Text($0.title).tag($0) }
      }.pickerStyle(.segmented).disabled(lab.busy)
      Text(study.question).font(.title.bold())
      HStack(alignment: .top, spacing: 24) {
        ScrollView {
          VStack(alignment: .leading, spacing: 16) {
            settings
            Divider()
            Button("Run experiment", systemImage: "play.fill") { run() }.buttonStyle(
              .borderedProminent
            ).controlSize(.large)
            Button("Reset") { reset() }
            if result != nil { Button("Export with inputs…") { export() } }
          }.disabled(lab.busy).padding(5)
        }.frame(width: 280)
        Divider()
        ScrollView {
          if let result {
            VStack(alignment: .leading, spacing: 14) {
              Text(result.title).font(.title2.bold())
              Text(description(parameters)).font(.callout).foregroundStyle(.secondary)
              report(result)
              if let previous {
                Divider()
                DisclosureGroup("Previous experiment") {
                  Text(earlier)
                  report(previous)
                }
              }
            }.frame(maxWidth: .infinity, alignment: .leading).textSelection(.enabled)
          } else {
            ContentUnavailableView(
              "Make a prediction first", systemImage: "chart.xyaxis.line",
              description: Text(
                "Choose one setting to vary. Run the experiment twice to compare results."))
          }
        }
      }
    }.padding(24).onChange(of: study) { reset() }
  }
  func reset() {
    learnWithVision = false
    targeted = false
    recipe = Recipe()
    donor = "A good way to teach is"
    intervention = "head"
    beta = 0.5
    noise = 0
    rate = study == .train ? 0.01 : 0.1
    temp = 2
    steps = 50
    width = 32
    label = 1
    adapter = false
    resume = false
    save = false
    text = "A good way to learn is"
    layer = 5
    head = 3
    position = -1
    seed = 17
    result = nil
    previous = nil
    parameters = [:]
  }
  @ViewBuilder var settings: some View {
    switch study {
    case .tokens:
      Text(
        "Compare two strings with the local GPT-2 tokenizer. Try punctuation, whitespace, or a different writing system."
      )
      TextField("Original", text: $text, axis: .vertical)
      TextField("Variation", text: $donor, axis: .vertical)
    case .alignment:
      Text(
        "Fit three policies to the same synthetic task. Add noise to labels and see how the policies generalize."
      )
      Stepper("Seed \(seed)", value: $seed, in: 0...999)
      Stepper("Updates \(steps)", value: $steps, in: 1...300, step: 5)
      Text("Learning rate \(rate,specifier:"%.2f")")
      Slider(value: $rate, in: 0...1, step: 0.01)
      Text("Preference scale / KL cost β \(beta,specifier:"%.2f")")
      Slider(value: $beta, in: 0.05...2, step: 0.05)
      Text("Label noise \(noise,format:.percent)")
      Slider(value: $noise, in: 0...0.5, step: 0.05)
    case .update:
      Text(
        "Start with three scores  [2, 1, 0]. Pick a label. Temperature affects sampling. Learning rate changes the weights."
      )
      Picker("Label", selection: $label) {
        Text("Ask").tag(0)
        Text("Click").tag(1)
        Text("Wait").tag(2)
      }
      Text("Temperature \(temp,specifier:"%.2f")")
      Slider(value: $temp, in: 0.1...3, step: 0.1)
      Text("Learning rate \(rate,specifier:"%.2f")")
      Slider(value: $rate, in: 0...1, step: 0.01)
    case .train:
      Text(
        "Train from random weights on invented state and action pairs. Choose a seed or resume saved weights and optimizer."
      )
      Stepper("Steps \(steps)", value: $steps, in: 1...300, step: 5)
      Picker("Width", selection: $width) {
        ForEach([16, 32, 64], id: \.self) { Text("\($0)").tag($0) }
      }
      Text("Learning rate \(rate,specifier:"%.3f")")
      Slider(value: $rate, in: 0...0.1, step: 0.001)
      RecipeControls(recipe: $recipe)
      Toggle("Resume the teaching checkpoint", isOn: $resume)
      Toggle("Replace teaching checkpoint on completion", isOn: $save)
      Toggle("Fit an output adapter", isOn: $adapter)
      if adapter {
        Picker("Rank", selection: $recipe.rank) {
          ForEach([1, 2, 4, 8], id: \.self) { Text("\($0)").tag($0) }
        }
      }
    case .reference:
      Text(
        "GPT-2 · separate teaching checkpoint. Compare each intervention to its neighbor and restore both. Use 2–64 tokens."
      )
      TextField("Text", text: $text, axis: .vertical)
      Picker("Intervention", selection: $intervention) {
        Text("Suppress head").tag("head")
        Text("Suppress MLP").tag("mlp")
        Text("Patch from donor").tag("patch")
      }
      if intervention == "patch" {
        TextField("Donor with same token count", text: $donor, axis: .vertical)
      }
      Button("Copy current goal") { text = lab.goal }
      Stepper("Layer \(layer)", value: $layer, in: 0...11)
      Stepper("Head \(head)", value: $head, in: 0...11)
      Stepper(
        position < 0 ? "Query · last token" : "Query · position \(position)", value: $position,
        in: -1...63)
    case .rounds:
      Toggle("Use the local vision model", isOn: $learnWithVision)
      if learnWithVision {
        Toggle("Compare targeted and random practice", isOn: $targeted)
        if targeted {
          Text(
            "Group recurring mistakes in six cases. Draw six fresh cases from the weakest category and compare with six random cases. Use one rule update per branch. Validate before final evaluation."
          )
        } else {
          Text(
            "Let the Decision checkpoint propose a reusable rule after seeing practice outcomes. Keep it only if it improves validation with zero regressions. Compare to one update on a separate final family."
          )
        }
        Text(
          "Up to 60 calls or 8 minutes. Synthetic inputs only. Your notes, memories and desktop remain outside this experiment."
        ).font(.caption)
      } else {
        Text(
          "An agent can give up before a result arrives. Learn how long to wait from verified trials. Compare two rounds against a single update from the same budget."
        )
      }
      Stepper("Seed \(seed)", value: $seed, in: 0...999)
    }
  }
  @ViewBuilder func report(_ r: Report) -> some View {
    Instruments(report: r)
    if let curve = r.curve {
      Chart {
        ForEach(curve.indices, id: \.self) { i in
          ForEach(1...2, id: \.self) { j in
            LineMark(x: .value("Step", curve[i][0]), y: .value("Loss", curve[i][j]))
              .foregroundStyle(by: .value("Split", j == 1 ? "Training" : "Validation"))
          }
        }
      }.chartXAxisLabel("Optimizer steps").chartYAxisLabel("Loss").frame(height: 205)
      DisclosureGroup("Loss by step") {
        Text(
          curve.map { String(format: "%.0f   %.4f   %.4f", $0[0], $0[1], $0[2]) }.joined(
            separator: "\n")
        ).monospacedDigit()
      }
    }
    if let a = r.attention {
      Text("Position     token · ID     score     weight").font(.caption)
      ForEach(a.indices, id: \.self) { i in
        let item = a[i]
        HStack {
          Text("\(i)    \(item.piece.debugDescription) · \(item.id)").frame(
            width: 155, alignment: .leading)
          Text(item.score.map { String(format: "%.3f", $0) } ?? "masked")
          ProgressView(value: min(1, item.weight))
          Text(item.weight, format: .percent.precision(.fractionLength(2)))
        }.monospacedDigit()
      }
    }
    ForEach(r.lines.indices, id: \.self) { i in
      Text(r.lines[i]).font(.system(.body, design: .monospaced))
    }
  }
}
