import Engine
import SwiftUI
import UniformTypeIdentifiers

struct Preset: Codable {
  var schema = 1
  var edge, limit, budget: Int
  var temperature: Double
  var planning: Bool
  var structured: Bool?
  var sampling: Sampling?
  init(_ s: RunSettings) {
    edge = s.edge
    limit = s.limit
    budget = s.budget
    temperature = s.temperature
    planning = s.planning
    structured = s.structured
    sampling = s.sampling
  }
  func apply(_ s: inout RunSettings) throws {
    guard schema == 1, sampling?.valid != false, [512, 768, 1024].contains(edge),
      (8...256).contains(limit),
      [512, 1024, 2048, 4096, 8192].contains(budget), (0...1.5).contains(temperature)
    else { throw Failure.message("Unsupported preset") }
    s.sampling = sampling
    s.edge = edge
    s.limit = limit
    s.budget = budget
    s.temperature = temperature
    s.planning = planning
    s.structured = structured ?? false
  }
}
struct Manifest: Codable {
  struct Row: Codable {
    let id: UUID, settings: Preset, hash: String, seconds: Double, GB: Double, tokenCount: Int,
      valid: Bool
  }
  var schema = 1
  var baseline: UUID?
  var rows: [Row]
  init(_ trials: [Trial]) {
    baseline = trials.first?.id
    rows = trials.map {
      Row(
        id: $0.id, settings: Preset($0.settings), hash: $0.answer.digest, seconds: $0.answer.total,
        GB: $0.answer.peak, tokenCount: $0.answer.inputs.count, valid: $0.answer.action != nil)
    }
  }
}
struct ContextView: View {
  @EnvironmentObject var lab: Lab
  @State private var name = "Baseline"
  @State private var presets = [String: Preset]()
  var body: some View {
    DisclosureGroup("Context & experiments") {
      VStack(alignment: .leading, spacing: 10) {
        Text("Add notes in priority order, one per line. Notes that don’t fit are omitted.")
        TextEditor(text: $lab.settings.notes).frame(height: 72)
        Button("Reverse order") {
          lab.settings.notes = lab.settings.notes.split(separator: "\n").reversed().joined(
            separator: "\n")
        }
        Picker("Context", selection: $lab.settings.budget) {
          ForEach([512, 1024, 2048, 4096, 8192], id: \.self) { Text("\($0) tokens").tag($0) }
        }
        Toggle("Request a short plan", isOn: $lab.settings.planning)
        if let trial = lab.current {
          let a = trial.answer
          Text(
            "\(a.inputs.count) input + \(trial.settings.limit) reserved / \(trial.settings.budget)"
          ).monospacedDigit()
          ForEach(a.blocks.indices, id: \.self) { i in
            let b = a.blocks[i]
            Text("\(b.kept ? "Included":"Omitted") · \(b.tokens) tokens · \(b.text)")
          }
          if let original = lab.trials.first {
            let delta = a.prompt.difference(from: original.answer.prompt)
            Text("Prompt edits vs original · \(delta.count) characters")
            if !delta.isEmpty {
              DisclosureGroup("Input changes") {
                Text(
                  a.prompt.components(separatedBy: "\n").difference(
                    from: original.answer.prompt.components(separatedBy: "\n")
                  ).map { c in
                    switch c {
                    case .insert(_, let s, _): return "+ " + s
                    case .remove(_, let s, _): return "− " + s
                    }
                  }.joined(separator: "\n")
                ).textSelection(.enabled)
              }
            }
          }
        }
        Button("Sweep 3 sizes · 3 predictions") { lab.predict(sweep: true) }.disabled(!lab.clean)
        TextField("Preset name", text: $name)
        HStack {
          Button("Save preset") {
            do {
              var next = presets
              next[name] = Preset(lab.settings)
              try Vault().put("presets", next)
              presets = next
            } catch { lab.note = error.localizedDescription }
          }.disabled(name.isEmpty || presets[name] != nil)
          Menu("Load") {
            ForEach(presets.keys.sorted(), id: \.self) { key in
              Button(key) {
                do { try presets[key]?.apply(&lab.settings) } catch {
                  lab.note = error.localizedDescription
                }
              }
            }
          }
        }
        Text(
          "Presets exclude text, checkpoint paths and permissions. Metrics exclude images and prompts."
        ).font(.caption)
        HStack {
          Button("Import") { load() }
          Menu("Export") {
            Button("Preset") { save(Preset(lab.settings)) }
            Button("Metrics") { save(Manifest(lab.trials)) }
          }
        }
      }
    }.disabled(lab.busy).onAppear {
      do { presets = try Vault().get("presets", as: [String: Preset].self) ?? [:] } catch {
        lab.note = error.localizedDescription
      }
    }
  }
  func load() {
    let panel = NSOpenPanel()
    panel.allowedContentTypes = [.json]
    guard panel.runModal() == .OK, let url = panel.url else { return }
    do {
      let data = try Data(contentsOf: url, options: .mappedIfSafe)
      guard data.count < 4096 else { throw Failure.message("Preset too large") }
      try JSONDecoder().decode(Preset.self, from: data).apply(&lab.settings)
    } catch { lab.note = error.localizedDescription }
  }
  func save<T: Encodable>(_ value: T) {
    let panel = NSSavePanel()
    panel.allowedContentTypes = [.json]
    if panel.runModal() == .OK, let url = panel.url {
      do { try JSONEncoder().encode(value).write(to: url, options: .atomic) } catch {
        lab.note = error.localizedDescription
      }
    }
  }
}
