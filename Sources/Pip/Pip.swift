import Engine
import SwiftUI
import UniformTypeIdentifiers

enum Space: String, CaseIterable, Identifiable {
  case agent = "Agent"
  case inspect = "Decision"
  case history = "History"
  case practice = "Practice"
  case desktop = "Observe"
  case memory = "Memory"
  case research = "Research"
  var id: String { rawValue }
  var guidance: String {
    switch self {
    case .agent: return "Try the agent in an isolated simulation. No desktop input."
    case .inspect: return "A prediction marks a frozen copy. It cannot move the pointer."
    case .history: return "Only explicitly saved decisions appear here."
    case .practice:
      return "Simulation only. Try one step, change the layout and inspect the result."
    case .memory: return "Experience stays on this Mac. Reading suggestions is opt-in."
    case .desktop: return "Read-only observation and separate, reviewed practice windows."
    case .research: return "Isolated teaching experiments. The vision checkpoint stays unchanged."
    }
  }
  var icon: String {
    switch self {
    case .agent: return "point.3.connected.trianglepath.dotted"
    case .inspect: return "scope"
    case .history: return "clock"
    case .research: return "chart.xyaxis.line"
    case .memory: return "brain"
    case .desktop: return "macwindow"
    case .practice: return "square.stack.3d.up"
    }
  }
}
struct Frozen {
  let screen: Screen
  let goal: String
}
@MainActor final class Lab: ObservableObject {
  static let example = "Play the recording named Moving ice"
  @Published var screen = Screen.practice
  @Published var goal = Lab.example
  @Published var baseline: Frozen?
  @Published var settings = RunSettings()
  @Published var trials = [Trial]()
  @Published var selected = 0
  @Published var assessment = Assessment()
  @Published var pixel: CGPoint?
  @Published var processed = false
  @Published var compare = false
  @Published var busy = false
  @Published var note = "Choose a screen and goal, then inspect the source pixels."
  @Published var space = Space.inspect
  @Published var ticket = UUID()
  let runtime = RuntimeStatus()
  let agent = AgentLab()
  let bridge = Bridge()
  let practice = Practice()
  let library = Library()
  let rehearsal = Rehearsal()
  init() {
    baseline = Frozen(screen: screen, goal: goal)
    note = "Practice screen ready. Predict a click or open an image."
    do { try library.load() } catch { note = error.localizedDescription }
  }
  var clean: Bool { baseline?.screen.id == screen.id && baseline?.goal == goal }
  var ready: Bool { !goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
  var current: Trial? { clean && trials.indices.contains(selected) ? trials[selected] : nil }
  func inspect() {
    guard ready else { return }
    stop()
    assessment = Assessment()
    baseline = Frozen(screen: screen, goal: goal)
    pixel = nil
    processed = false
    compare = false
    trials = []
    selected = 0
    note = "Source frozen. A prediction will only mark this copy."
  }
  func reset() {
    stop()
    guard let baseline else { return }
    goal = baseline.goal
    screen = baseline.screen
    pixel = nil
    processed = false
    compare = false
    selected = 0
    settings = trials.first?.settings ?? RunSettings()
    note = "Original restored. No inference was run."
  }
  func stop() {
    ticket = UUID()
    agent.stop()
    rehearsal.pause("Paused. No approval carried forward.")
    if library.recording { library.discard() }
    practice.proposal = nil
    practice.mark = nil
    if busy { bridge.stop() }
    busy = false
    note = "Stopped. No further action queued."
  }
  func choose() {
    let panel = NSOpenPanel()
    panel.allowedContentTypes = [.png, .jpeg]
    guard panel.runModal() == .OK, let url = panel.url else { return }
    do {
      let image = try Screen(data: Data(contentsOf: url, options: .mappedIfSafe))
      screen = image
      compare = false
      goal = ""
      pixel = nil
      processed = false
      note = "Enter a goal for this draft."
    } catch { note = error.localizedDescription }
  }
  func infer(_ image: Screen, _ text: String, settings s: RunSettings, memory: Bool = true)
    async throws -> Prediction
  {
    let sources = memory ? library.sources(text) : []
    var answer = try await bridge.send(
      [
        "op": "predict", "image": image.png.base64EncodedString(), "goal": text,
        "blocks": (memory ? library.notes(text) : [])
          + s.notes.split(separator: "\n").map(String.init),
        "structured": s.structured, "planning": s.planning, "budget": s.budget,
        "sampling": s.sampler.payload, "edge": s.edge, "temperature": s.temperature,
        "limit": s.limit, "model": s.model,
      ], as: Prediction.self)
    guard answer.action?.valid != false, answer.width > 0, answer.height > 0 else {
      throw Failure.message("Invalid worker result")
    }
    answer.memoryIDs = sources.map(\.id)
    return answer
  }
  func predict(sweep: Bool = false) {
    guard clean, !busy else { return }
    let t = UUID()
    let s = settings
    ticket = t
    busy = true
    note = "Reading frozen pixels locally…"
    Task {
      do {
        for edge in (sweep ? [512, 768, 1024] : [s.edge]) {
          var config = s
          config.edge = edge
          let answer = try await infer(screen, goal, settings: config)
          guard ticket == t, clean else { return }
          let same = answer.digest == trials.first?.answer.digest
          trials.append(Trial(settings: config, answer: answer))
          selected = trials.count - 1
          note =
            (same ? "Same processed pixels. " : "")
            + (answer.action?.expected ?? "Invalid output. Inspect the raw response.")
        }
      } catch { if ticket == t { note = error.localizedDescription } }
      if ticket == t { busy = false }
    }
  }
}
@main struct PipApp: App {
  @StateObject var lab = Lab()
  var body: some Scene {
    Window("Pip • Intelligence Playground", id: "pip") {
      Workspace().environmentObject(lab).frame(minWidth: 900, minHeight: 630)
        .onDisappear {
          lab.stop()
          lab.bridge.stop()
          lab.agent.forget()
          lab.rehearsal.close()
          lab.screen = .practice
          lab.goal = Lab.example
          lab.assessment = Assessment()
          lab.baseline = nil
          lab.trials = []
          lab.settings = RunSettings()
          lab.practice.reset(World())
          lab.library.discard()
        }
    }.defaultSize(width: 1180, height: 780).windowResizability(.contentMinSize)
  }
}
struct Workspace: View {
  @EnvironmentObject var lab: Lab
  var body: some View {
    VStack(spacing: 0) {
      HStack(spacing: 12) {
        Label("P I P", systemImage: "waveform.path").font(.headline).foregroundStyle(Color.signal)
        ForEach(Space.allCases) { s in
          Button {
            if s != lab.space {
              lab.stop()
              lab.space = s
              lab.note = s.guidance
            }
          } label: {
            Label(s.rawValue, systemImage: s.icon).foregroundStyle(
              lab.space == s ? Color.signal : .secondary
            )
            .padding(.vertical, 16).overlay(alignment: .bottom) {
              if lab.space == s { Rectangle().fill(Color.signal).frame(height: 2) }
            }
          }.buttonStyle(.plain).accessibilityLabel(s.rawValue).help(s.guidance)
        }
        Spacer()
        if lab.busy { ProgressView().controlSize(.small) }
        Button("Stop", systemImage: "stop.fill", role: .destructive) { lab.stop() }
          .keyboardShortcut(.escape, modifiers: [])
      }.padding(.horizontal, 20).frame(height: 54)
      Divider()
      Group {
        switch lab.space {
        case .agent: AgentView(agent: lab.agent)
        case .inspect: DecisionView()
        case .history: History()
        case .research: ResearchView()
        case .memory: MemoryView(library: lab.library)
        case .desktop: DesktopView()
        case .practice: PracticeView(p: lab.practice)
        }
      }.frame(maxWidth: .infinity, maxHeight: .infinity)
      Divider()
      HStack {
        Image(systemName: "lock.shield").foregroundStyle(Color.accentColor)
        Text(lab.note).textSelection(.enabled).lineLimit(3)
        Spacer()
        Resources(runtime: lab.runtime)
      }.padding(14)
    }.background(Color.instrument)
      .tint(Color.signal)
  }
}
struct DecisionView: View {
  @EnvironmentObject var lab: Lab
  var result: Prediction? { lab.current?.answer }
  var display: Screen {
    if lab.processed, let result, let image = try? Screen(data: result.preview) { return image }
    return lab.screen
  }
  var body: some View {
    HStack(spacing: 0) {
      VStack(alignment: .leading, spacing: 14) {
        HStack {
          VStack(alignment: .leading, spacing: 4) {
            Text("PIP LAB   /   VISION").font(.system(.caption, design: .monospaced)).tracking(1.6)
              .foregroundStyle(Color.signal)
            Text("Where would Pip click?").font(.title.bold())
          }
          Spacer()
          Button("Load example") {
            lab.screen = .practice
            lab.goal = Lab.example
            lab.inspect()
          }
          Button("Open image…") { lab.choose() }.keyboardShortcut("o")
        }.disabled(lab.busy)
        HStack {
          TextField("What should Pip do?", text: $lab.goal).textFieldStyle(.roundedBorder)
            .onSubmit { if !lab.clean { lab.inspect() } }
          Button(lab.clean ? "Frozen" : "Inspect") { lab.inspect() }.disabled(
            !lab.ready || lab.clean)
        }.disabled(lab.busy)
        let image = display
        if lab.compare, let current = lab.current, lab.selected > 0, let first = lab.trials.first {
          CompareView(left: first, right: current)
        } else {
          CanvasView(
            screen: image, selection: $lab.pixel, target: result?.action?.point(in: image.size),
            regions: lab.clean && !lab.processed ? lab.assessment.regions : [])
        }
        HStack {
          Text("\(image.pixels.width) × \(image.pixels.height) px").monospacedDigit()
          Spacer()
          if lab.selected > 0 && result != nil {
            Button(lab.compare ? "One image" : "Compare") { lab.compare.toggle() }
          }
          if result != nil && (!lab.compare || lab.selected == 0) {
            Picker("View", selection: $lab.processed) {
              Text("Source").tag(false)
              Text("Resize").tag(true)
            }.labelsHidden().pickerStyle(.segmented).frame(width: 160).onChange(of: lab.processed) {
              lab.pixel = nil
            }
          }
          Button("Reset") { lab.reset() }.disabled(lab.baseline == nil)
        }
      }.padding(20)
      Divider()
      ScrollView {
        VStack(alignment: .leading, spacing: 14) {
          Label("PREDICT ONLY", systemImage: "lock.shield").font(
            .system(.caption, design: .monospaced)
          ).tracking(1.6).foregroundStyle(Color.signal)
          Text(lab.clean ? "What does Pip see?" : "Inspect a draft").font(.title2.bold())
          Text("No desktop input. Change one setting and compare with the first run.")
            .foregroundStyle(.secondary)
          Picker("Long edge", selection: $lab.settings.edge) {
            ForEach([512, 768, 1024], id: \.self) { Text("\($0) px").tag($0) }
          }
          Button(lab.trials.isEmpty ? "Predict locally" : "Run a variant", systemImage: "play.fill")
          { lab.predict() }
          .buttonStyle(.borderedProminent).controlSize(.large)
          .disabled(!lab.clean || lab.busy).keyboardShortcut(.return, modifiers: .command)
          if lab.clean {
            ForEach(Array(lab.trials.enumerated()), id: \.element.id) { i, trial in
              let a = trial.answer
              Button {
                lab.selected = i
                lab.settings = trial.settings
              } label: {
                HStack {
                  Image(systemName: i == lab.selected ? "checkmark.circle.fill" : "circle")
                  Text(i == 0 ? "Original" : "Run \(i+1)")
                  Spacer()
                  Text("\(a.width) × \(a.height)   \(a.total,specifier:"%.2f")s").monospacedDigit()
                }
              }.buttonStyle(.plain)
            }
          }
          if let trial = lab.current { SignalPath(trial: trial, source: lab.screen.size) }
          if let a = result {
            Divider()
            Text(a.action?.kind.capitalized ?? "Invalid output").font(.headline)
            if let p = a.action?.point(in: lab.screen.size) {
              Text("Proposed pixel  \(Int(p.x)), \(Int(p.y))")
              if lab.screen.id == Screen.practice.id && lab.goal == Lab.example {
                Text(
                  CGRect(x: 835, y: 363, width: 153, height: 60).contains(p)
                    ? "Hit · practice target" : "Miss · practice target")
              } else {
                Text("Unscored · no independent label")
              }
            }
            Text(a.action?.expected ?? a.raw).textSelection(.enabled)
            Text(
              "\(a.visual) visual tokens · \(a.grid.map(String.init).joined(separator:" × ")) grid")
            Text(
              "MLX peak \(a.peak,specifier:"%.2f") GB\nLoad + input \(a.load,specifier:"%.2f")s\nPrepare \(a.prepare,specifier:"%.2f")s\nFirst token \(a.first,specifier:"%.2f")s\nGenerate \(a.generate,specifier:"%.2f")s"
            ).monospacedDigit()
            DisclosureGroup("Worker evidence") {
              Text(
                "\(a.model)\n\(a.digest)\n\(a.prompt)\n\(a.raw)\nInput IDs \(a.inputs.description)\nOutput IDs \(a.outputs.description)"
              ).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
            }
          }
          Divider()
          Scoring().id(lab.baseline?.screen.id).id(lab.baseline?.goal)
          PixelLesson()
          Divider()
          DecodeControls()
          ContextView()
        }.frame(maxWidth: .infinity, alignment: .leading).padding(20)
      }.frame(width: 332).background(Color.signal.opacity(0.035))
    }
  }
}
