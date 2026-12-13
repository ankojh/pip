import Engine
import SwiftUI

struct Experience: Identifiable, Codable, Equatable {
  var id = UUID()
  var cue: String, text: String
  var revision: Int?
  var verifiedAt: Date?
  var exclusion: String?
  var keywords: Bool?
  var demo = false
  var evidence = [String]()
  var confirmed = false
  var enabled = false
  var expires = Date().addingTimeInterval(30 * 86400)
  var usable: Bool { enabled && (!demo || confirmed) && Date() < expires && !cue.isEmpty }
  func terms(_ s: String) -> Set<String> {
    Set(s.lowercased().split { !$0.isLetter && !$0.isNumber }.map(String.init))
  }
  func accepts(_ goal: String) -> Bool {
    if let exclusion, !exclusion.isEmpty, goal.localizedCaseInsensitiveContains(exclusion) {
      return false
    }
    if keywords == true {
      let required = terms(cue)
      return !required.isEmpty && required.isSubset(of: terms(goal))
    }
    return !cue.isEmpty && goal.localizedCaseInsensitiveContains(cue)
  }
  func matches(_ goal: String) -> Bool { usable && accepts(goal) }
}
@MainActor final class Library: ObservableObject {
  @Published var read = false
  @Published var items = [Experience]()
  @Published var draft = Experience(cue: "", text: "")
  @Published var recording = false
  @Published var until = Date()
  @Published var history = [String]()
  func load() throws { items = try Vault().get("experience", as: [Experience].self) ?? [] }
  func replace(_ item: Experience, delete: Bool = false, store: Vault? = nil) throws {
    var next = items.filter { $0.id != item.id }
    if !delete {
      var stored = item
      stored.revision = (items.first { $0.id == item.id }?.revision ?? 0) + 1
      if stored.demo && stored.confirmed && stored.verifiedAt == nil { stored.verifiedAt = Date() }
      next.append(stored)
    }
    let db = try store ?? Vault()
    try db.transaction {
      try db.put("experience", next)
      if delete {
        var rows = try db.get("history", as: [Saved].self) ?? []
        for i in rows.indices where rows[i].uses(item.id) {
          rows[i].goal = nil
          rows[i].png = nil
          rows[i].trials = nil
          rows[i].assessment = nil
          rows[i].summary += " · inspection cleared on source deletion"
        }
        try db.put("history", rows)
      }
    }
    items = next
    if item.id == draft.id { discard() }
  }
  func sources(_ goal: String) -> [Experience] {
    guard read else { return [] }
    let matches = items.reversed().filter { $0.matches(goal) }
    // Suppress conflicting rules with identical scope rather than choosing silently.
    return Array(
      matches.filter { a in
        !matches.contains { b in
          a.cue.localizedCaseInsensitiveCompare(b.cue) == .orderedSame && a.text != b.text
        }
      }.sorted { $0.terms($0.cue).count > $1.terms($1.cue).count }.prefix(3))
  }
  func notes(_ goal: String) -> [String] {
    sources(goal).map { "Remembered suggestion (ignore on conflict): " + $0.text }
  }
  func discard() {
    draft = Experience(cue: "", text: "")
    recording = false
    history = []
  }
  func begin() {
    discard()
    recording = true
    until = Date().addingTimeInterval(90)
  }
  func record(_ before: World, _ after: World) {
    guard recording, Date() < until, history.count < 10 else {
      recording = false
      return
    }
    let delta = before.selected.symmetricDifference(after.selected)
    if let changed = delta.first, delta.count == 1 {
      history.append((after.selected.contains(changed) ? "Selected " : "Deselected ") + changed)
    }
  }
  func review(_ success: Bool) {
    recording = false
    draft = Experience(
      cue: "",
      text: "", demo: true, evidence: history + [success ? "Goal verified" : "Incomplete"])
    history = []
  }
}
struct MemoryView: View {
  @EnvironmentObject var lab: Lab
  @ObservedObject var library: Library
  @State private var world = World()
  @State private var pixel: CGPoint?
  @State private var probe = ""
  @State private var mismatch = ""
  @State private var forgetting: Experience?
  struct Suggestion: Decodable { let text: String }
  var validScope: Bool {
    !probe.isEmpty && !mismatch.isEmpty && library.draft.accepts(probe)
      && !library.draft.accepts(mismatch)
  }
  func propose() {
    let t = UUID()
    let source = library.draft
    lab.ticket = t
    lab.busy = true
    lab.note = "Deriving a suggestion from reviewed events…"
    Task {
      defer { if lab.ticket == t { lab.busy = false } }
      do {
        let rule = try await lab.bridge.send(
          ["op": "procedure", "evidence": source.evidence, "model": lab.settings.model],
          as: Suggestion.self)
        guard t == lab.ticket, source == library.draft else { return }
        library.draft.text = rule.text
        library.draft.confirmed = false
        lab.note = "Review the generated rule. It remains disabled."
      } catch { if lab.ticket == t { lab.note = error.localizedDescription } }
    }
  }
  func store(_ item: Experience, delete: Bool = false) {
    do {
      try library.replace(item, delete: delete)
      if delete {
        if lab.trials.contains(where: { $0.answer.memoryIDs?.contains(item.id) == true }) {
          lab.trials = []
          lab.selected = 0
          lab.compare = false
        }
        lab.practice.steps.removeAll { $0.trial.answer.memoryIDs?.contains(item.id) == true }
        lab.agent.forget()
        lab.rehearsal.end()
        lab.bridge.stop()
      }
      lab.note =
        delete
        ? "Forgot source and cleared dependent inspections."
        : "Stored locally. No training data was created."
    } catch { lab.note = error.localizedDescription }
  }
  var body: some View {
    HStack(alignment: .top, spacing: 22) {
      VStack(alignment: .leading, spacing: 12) {
        Text("Experience").font(.largeTitle.bold())
        Toggle("Include matching suggestions in new predictions", isOn: $library.read)
        Text(
          "Demonstrate in a disposable surface. Only changes to selected items are recorded for up to 90 seconds. No keyboard or screen monitoring."
        )
        Text(world.goal).bold()
        CanvasView(screen: .world(world), selection: $pixel)
        HStack {
          if library.recording {
            Text(library.until, style: .timer).monospacedDigit()
            Button("Apply selected pixel") {
              guard let p = pixel, Date() < library.until else { return }
              let before = world
              _ = world.step(
                Action(
                  "click", expected: "toggle", x: Int(p.x * 1000 / 960), y: Int(p.y * 1000 / 600)))
              library.record(before, world)
            }.disabled(pixel == nil)
            Button("Stop & review") {
              library.review(world.verified)
              library.draft.evidence.insert(world.goal, at: 0)
            }
            Button("Discard") { library.discard() }
          } else {
            Button("Show Pip") {
              world = World()
              pixel = nil
              library.begin()
            }.buttonStyle(.borderedProminent)
            Button("Try new layout") {
              world = World(seed: world.seed + 1, family: (world.family + 1) % 3)
            }
          }
        }
        Text(library.history.joined(separator: " · ")).font(.callout)
        Text(
          "For a procedure, check transfer in Practice with different labels and a mismatched goal before approving."
        ).foregroundStyle(.secondary)
      }
      ScrollView {
        VStack(alignment: .leading, spacing: 12) {
          Text(library.draft.demo ? "Procedure candidate" : "Preference").font(.title2.bold())
          TextField("Only if goal contains…", text: $library.draft.cue)
          Toggle(
            "Require all cue words in any order",
            isOn: Binding(
              get: { library.draft.keywords ?? false }, set: { library.draft.keywords = $0 }))
          TextField(
            "Exclude goals containing…",
            text: Binding(
              get: { library.draft.exclusion ?? "" }, set: { library.draft.exclusion = $0 }))
          DisclosureGroup("Preview retrieval") {
            TextField("Try a matching goal", text: $probe)
            Text(library.draft.accepts(probe) ? "Draft matches" : "Outside draft scope")
            TextField("Try a goal it must ignore", text: $mismatch)
            Text(
              library.draft.accepts(mismatch)
                ? "Draft still matches. Narrow the scope." : "Rejected by draft")
            Text("Current stored rules · \(library.sources(probe).count) selected").bold()
            ForEach(library.items.filter { $0.matches(probe) }) { item in
              Text(
                (library.sources(probe).contains(item)
                  ? "Included · " : "Omitted by conflict, cap or read setting · ") + item.cue)
            }
            Text(
              "More specific cues first. Up to three. Conflicting texts for the same cue are withheld."
            ).font(.caption)
          }
          TextField("Suggestion", text: $library.draft.text, axis: .vertical).lineLimit(2...6)
          DatePicker("Expires", selection: $library.draft.expires, displayedComponents: .date)
          if library.draft.demo {
            ForEach(library.draft.evidence.indices, id: \.self) { i in
              HStack {
                Text(library.draft.evidence[i])
                Spacer()
                Button("Remove") { library.draft.evidence.remove(at: i) }
              }
            }
            Button("Suggest a rule locally") { propose() }.disabled(
              !library.draft.text.isEmpty || !library.draft.evidence.contains("Goal verified"))
            Toggle("I checked transfer and rejection on a mismatch", isOn: $library.draft.confirmed)
              .disabled(!validScope || !library.draft.evidence.contains("Goal verified"))
          }
          HStack {
            Button("Save disabled") {
              var d = library.draft
              d.enabled = false
              if d.demo {
                d.confirmed = d.confirmed && validScope && d.evidence.contains("Goal verified")
                d.verifiedAt = d.confirmed ? Date() : nil
              }
              store(d)
            }
            .disabled(
              library.draft.cue.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                || library.draft.text.isEmpty || library.draft.text.count > 900 || library.recording
            )
            Button("Discard") { library.discard() }
          }
          Divider()
          ForEach(library.items) { item in
            Text(item.cue).font(.headline)
            Text(item.text)
            Text(
              "\(item.demo ? "Procedure":"Preference") · revision \(item.revision ?? 1) · expires \(item.expires.formatted(date:.abbreviated,time:.omitted))"
            ).font(.caption)
            if let date = item.verifiedAt { Text("Reviewed \(date.formatted())").font(.caption) }
            Text(
              item.matches(lab.goal) ? "Matches current goal" : "Inactive or outside current scope"
            ).font(.caption)
            HStack {
              Button(item.enabled ? "Quarantine" : "Enable") {
                var changed = item
                changed.enabled.toggle()
                store(changed)
              }.disabled(!item.enabled && (item.expires < Date() || (item.demo && !item.confirmed)))
              Button("Edit") {
                library.draft = item
                library.draft.confirmed = false
              }
              Button("Forget", role: .destructive) { forgetting = item }
            }
          }
        }.frame(maxWidth: .infinity, alignment: .leading)
      }.frame(width: 315)
    }.padding(20).disabled(lab.busy)
      .confirmationDialog(
        "Forget this source and clear any saved inspection containing it? Metrics remain. Exported copies cannot be recalled.",
        isPresented: Binding(get: { forgetting != nil }, set: { if !$0 { forgetting = nil } }),
        presenting: forgetting
      ) { item in
        Button("Forget and clear inspections", role: .destructive) { store(item, delete: true) }
      }
      .onChange(of: library.draft.text) { library.draft.confirmed = false }
      .onChange(of: probe) { library.draft.confirmed = false }
      .onChange(of: mismatch) { library.draft.confirmed = false }
      .onDisappear { if library.recording { library.discard() } }
      .task(id: library.recording) {
        guard library.recording else { return }
        try? await Task.sleep(for: .seconds(90))
        if !Task.isCancelled && library.recording { library.review(world.verified) }
      }
  }
}
