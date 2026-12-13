import Engine
import SwiftUI

struct Saved: Codable, Identifiable {
  var id = UUID(), date = Date()
  var summary: String
  var goal: String?
  var png: Data?
  var trials: [Trial]?
  var assessment: Assessment?
  func uses(_ id: UUID) -> Bool {
    trials?.contains { $0.answer.memoryIDs?.contains(id) == true } == true
  }
}
struct History: View {
  @EnvironmentObject var lab: Lab
  @State private var rows = [Saved]()
  var body: some View {
    VStack(alignment: .leading, spacing: 15) {
      Text("Saved decisions").font(.largeTitle.bold())
      Text(
        "Minimal entries retain timings and dimensions. Inspection entries include your full image, goal, prompt and model output on this Mac until deleted."
      )
      List {
        ForEach(rows) { row in
          HStack {
            VStack(alignment: .leading) {
              Text(row.date.formatted()).font(.headline)
              Text(row.summary).monospacedDigit()
              Text(row.goal ?? "Minimal · no retained image or prompt").foregroundStyle(.secondary)
            }
            Spacer()
            Button("Inspect copy") {
              do {
                guard let data = row.png, let goal = row.goal, let trials = row.trials else {
                  return
                }
                lab.screen = try Screen(data: data)
                lab.goal = goal
                lab.inspect()
                lab.trials = trials
                lab.assessment = row.assessment ?? Assessment()
                lab.reset()
                lab.space = .inspect
              } catch { lab.note = error.localizedDescription }
            }.disabled(row.png == nil)
            Button("Delete", role: .destructive) {
              let next = rows.filter { $0.id != row.id }
              do {
                try Vault().put("history", next)
                rows = next
              } catch { lab.note = error.localizedDescription }
            }
          }.padding(8)
        }
      }.overlay {
        if rows.isEmpty {
          ContentUnavailableView(
            "No saved decisions", systemImage: "clock",
            description: Text("Choose Save after a prediction."))
        }
      }
    }.padding(24).onAppear {
      do { rows = try Vault().get("history", as: [Saved].self) ?? [] } catch {
        lab.note = error.localizedDescription
      }
    }
  }
}
struct DecodeControls: View {
  @EnvironmentObject var lab: Lab
  @State private var confirm = false
  func save(_ full: Bool) {
    guard let trial = lab.current else { return }
    do {
      let db = try Vault()
      var rows = try db.get("history", as: [Saved].self) ?? []
      let a = trial.answer
      let line = String(
        format: "%d × %d px · %.2f s · %.2f GB · %d tokens", a.width, a.height, a.total, a.peak,
        a.outputs.count)
      rows.insert(
        Saved(
          summary: line, goal: full ? lab.goal : nil, png: full ? lab.screen.png : nil,
          trials: full ? lab.trials : nil, assessment: full ? lab.assessment : nil), at: 0)
      guard try JSONEncoder().encode(rows).count < 100_000_000 else {
        throw Failure.message("History limit reached. Remove an older recording.")
      }
      try db.put("history", rows)
      lab.note = "Saved locally. Open History to review or delete."
    } catch { lab.note = error.localizedDescription }
  }
  var body: some View {
    DisclosureGroup("Decoding & checkpoint") {
      Toggle("Constrain JSON while decoding", isOn: $lab.settings.structured)
      Text("Mask incompatible tokens. A valid format can still describe a wrong action.").font(
        .caption)
      Stepper(
        "Output cap · \(lab.settings.limit)", value: $lab.settings.limit, in: 8...256, step: 8)
      Text(
        lab.settings.temperature == 0
          ? "Greedy · most likely token"
          : String(format: "Sample · temperature %.2f", lab.settings.temperature))
      Slider(value: $lab.settings.temperature, in: 0...1.5, step: 0.05).accessibilityLabel(
        "Temperature")
      Text(
        "Higher temperature spreads probability over more options. A low output cap may truncate an action."
      ).font(.callout)
      Text(
        lab.settings.model.isEmpty
          ? "Local Qwen3.5 4B · 4 bit" : URL(fileURLWithPath: lab.settings.model).lastPathComponent
      ).lineLimit(1)
      HStack {
        Button("Choose folder…") {
          let p = NSOpenPanel()
          p.canChooseDirectories = true
          p.canChooseFiles = false
          if p.runModal() == .OK, let path = p.url?.path {
            lab.settings.model = path
            lab.bridge.stop()
          }
        }
        Button("Default") {
          lab.settings.model = ""
          lab.bridge.stop()
        }
      }
      SamplingControls()
      ModelOptions()
    }.disabled(lab.busy)
    if let a = lab.current?.answer {
      Menu("Save decision") {
        Button("Minimal · metrics only") { save(false) }
        Button("Inspection · includes private inputs…") { confirm = true }
      }.confirmationDialog(
        "Keep the original image, goal, labels, notes, settings, paths, model inputs and all outputs on this Mac until deleted?",
        isPresented: $confirm
      ) {
        Button("Save inspection") { save(true) }
      }
      TokenLens(answer: a).id(lab.current?.id)
      DisclosureGroup("Output · \(a.outputs.count) tokens · \(a.reason)") {
        Text(
          a.outputs.indices.map { i in
            "\(a.outputs[i])   " + (i < a.pieces.count ? a.pieces[i].debugDescription : "—")
          }.joined(separator: "\n")
        )
        .font(.system(.caption, design: .monospaced)).textSelection(.enabled)
      }
    }
  }
}
