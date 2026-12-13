import Engine
import SwiftUI

struct AgentView: View {
  @EnvironmentObject var lab: Lab
  @ObservedObject var agent: AgentLab
  var body: some View {
    VStack(alignment: .leading, spacing: 14) {
      HStack {
        Text("AGENT   /   \(agent.selectedTab==0 ? "SIMULATOR":"EXPERIMENT")").tracking(1.4).font(
          .caption.monospaced()
        ).foregroundStyle(Color.signal)
        Spacer()
        Picker("Run", selection: $agent.selectedTab) {
          Text("Follow a task").tag(0)
          Text("Compare agents").tag(1)
        }.pickerStyle(.segmented).labelsHidden().frame(width: 288).disabled(lab.busy).onChange(
          of: agent.selectedTab
        ) { agent.reset() }
      }
      HSplitView {
        VStack(alignment: .leading, spacing: 12) {
          if agent.selectedTab == 1 && !agent.metrics.isEmpty {
            ResultsTable(agent: agent)
          } else {
            Text(agent.state.goal).font(.title2.bold()).fixedSize(horizontal: false, vertical: true)
            if let session = agent.session { Exposure(session: session) }
            if let a = agent.inspected {
              HStack {
                Text("Before · \(a.outcome)").bold()
                Spacer()
                Button("Fork simulation") { agent.fork(a) }.disabled(
                  lab.busy || agent.selectedTab != 0)
                Button("Current state") { agent.inspect = nil }
              }
              CanvasView(
                screen: a.before.screen(), selection: .constant(nil),
                target: a.decision.proposal?.pixel(a.before.screen()))
            } else {
              CanvasView(screen: agent.state.screen(), selection: .constant(nil))
            }
            if !agent.attempts.isEmpty {
              ScrollView(.horizontal) {
                HStack(spacing: 0) {
                  ForEach(agent.attempts.indices, id: \.self) { i in
                    let item = agent.attempts[i]
                    Button {
                      agent.inspect = i
                    } label: {
                      VStack(alignment: .leading, spacing: 5) {
                        Text("0\(i+1)   " + (item.decision.proposal?.kind.uppercased() ?? "PAUSE"))
                          .font(.caption.monospaced()).foregroundStyle(Color.signal)
                        Text(item.outcome).lineLimit(1)
                      }.padding(10).background(
                        Color.signal.opacity(agent.inspect == i ? 0.19 : 0.04))
                    }.buttonStyle(.plain)
                    if i < agent.attempts.count - 1 {
                      Image(systemName: "chevron.right").foregroundStyle(.secondary)
                    }
                  }
                }
              }.frame(height: 70)
            }
            if let row = agent.session?.row {
              Label(row.result, systemImage: row.success ? "checkmark.seal.fill" : "waveform.path")
                .foregroundStyle(row.success ? Color.signal : Color.primary)
            }
          }
        }.padding(.trailing, 18).frame(minWidth: 380)
        ScrollView {
          VStack(alignment: .leading, spacing: 14) {
            if agent.selectedTab == 0 { single } else { sweep }
            if let item = agent.inspected ?? agent.attempts.last {
              Divider()
              DecisionTrace(result: item.decision).id(item.id)
              Button("Inspect these pixels in Decision") {
                lab.stop()
                lab.screen = item.before.screen()
                lab.goal = item.before.goal
                lab.inspect()
                lab.space = .inspect
              }
            }
          }.padding(.horizontal, 16)
        }.frame(minWidth: 315, idealWidth: 360, maxWidth: 420)
      }
    }.padding(20)
  }
  @ViewBuilder var single: some View {
    Text("Can Pip finish the task?").font(.title2.bold())
    Text(
      "Choose a disposable world. The model sees pixels and progress. A separate check scores the result."
    ).foregroundStyle(.secondary)
    Group {
      Picker("Task", selection: $agent.family) {
        ForEach(Scenario.Family.allCases, id: \.self) { Text($0.rawValue).tag($0) }
      }
      Stepper("Layout seed \(agent.seed)", value: $agent.seed, in: 0...99999)
      StrategyPicker(strategy: $agent.mode)
      Toggle("Allow enabled memory", isOn: $agent.useMemory)
      if agent.useMemory && !lab.library.read {
        Text("Reading is off in Memory. No suggestions will be inserted.").font(.caption)
      }
      Text(
        "Uses Decision settings and notes at start. Up to 8 actions, 18 calls, 48k tokens or 3 minutes. Window changes here are simulated."
      ).font(.caption)
    }.disabled(lab.busy || agent.session != nil)
    HStack {
      Button("One step") { agent.run(lab, loop: false) }
      Button("Run to stop") { agent.run(lab, loop: true) }.buttonStyle(.borderedProminent)
    }.disabled(lab.busy || agent.session?.active == false)
    HStack {
      Button("New task") { agent.reset() }
      Menu("Checkpoint") {
        Button("Save simulation") {
          do { try agent.save(lab) } catch { lab.note = error.localizedDescription }
        }
        Button("Restore paused") {
          do { try agent.restore(lab) } catch { lab.note = error.localizedDescription }
        }
        Button("Forget saved state") {
          do {
            try Vault().remove("agent-simulation-1")
            lab.note = "Checkpoint removed."
          } catch { lab.note = error.localizedDescription }
        }
      }
    }.disabled(lab.busy)
    if let current = agent.session, current.row.success, agent.attempts.count > 0, !agent.useMemory
    {
      Button("Review a memory from this run") {
        lab.library.discard()
        lab.library.draft = Experience(
          cue: "", text: "", demo: true,
          evidence: [current.state.goal] + current.log + ["Goal verified"])
        lab.space = .memory
        lab.note =
          "Review the synthetic evidence and redact any details before asking for a procedure."
      }.disabled(lab.busy || !lab.library.draft.text.isEmpty || !lab.library.draft.evidence.isEmpty)
    }
    if agent.session == nil {
      Button("Try reviewed Mac input", systemImage: "macwindow") {
        lab.space = .desktop
        lab.note = "Choose Reviewed practice. Every effect needs confirmation."
      }
    }
  }
  @ViewBuilder var sweep: some View {
    Group {
      Text("Same tasks, two agents").font(.title2.bold())
      TextField("Predict what should improve", text: $agent.hypothesis, axis: .vertical)
      Text("A   /   ORIGINAL").font(.caption.monospaced()).foregroundStyle(Color.signal)
      Picker("Strategy A", selection: $agent.originalMode) {
        ForEach(Strategy.allCases, id: \.self) { Text($0.rawValue.capitalized).tag($0) }
      }
      Button("Freeze current Decision settings") { agent.baseline = lab.settings }
      if let base = agent.baseline { config(base) }
      Divider()
      Text("B   /   VARIANT").font(.caption.monospaced()).foregroundStyle(Color.signal)
      StrategyPicker(strategy: $agent.mode)
      config(lab.settings)
      Text(
        "To vary model, notes or decoder, change Decision settings after freezing A. Memory is excluded from both."
      )
      Stepper("Initial seed \(agent.seed)", value: $agent.seed, in: 0...99999)
      Stepper("\(agent.repetitions) layouts per task", value: $agent.repetitions, in: 1...5)
      Text(
        "\(10*agent.repetitions) trials · up to \(180*agent.repetitions) model calls · 30 min ceiling. Alternating order. Both arms get identical limits."
      ).font(.caption)
      Button("Run paired sweep") { agent.run(lab, loop: true, both: true) }.buttonStyle(
        .borderedProminent
      ).disabled(agent.baseline == nil || agent.hypothesis.isEmpty)
      if !agent.metrics.isEmpty {
        Button("Export metrics…") {
          do { try agent.export() } catch { lab.note = error.localizedDescription }
        }
      }
    }.disabled(lab.busy)
  }
  func config(_ s: RunSettings) -> some View {
    Text(
      "\(s.model.isEmpty ? "Default":URL(fileURLWithPath:s.model).lastPathComponent) · \(s.edge) px · \(s.budget) context · \(s.limit) output · T \(s.temperature,specifier:"%.2f") · seed \(s.sampler.seed)"
    ).font(.caption.monospaced())
  }
}
struct ResultsTable: View {
  @ObservedObject var agent: AgentLab
  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 12) {
        Text(agent.frozenQuestion).font(.title2.bold())
        Text("Verified goals or correct deferrals · development cases").font(.callout)
        ForEach(["A", "B"], id: \.self) { arm in
          let rows = agent.metrics.filter { $0.arm == arm }
          let hits = rows.filter(\.success).count
          HStack {
            Text(arm).bold()
            ProgressView(value: Double(hits), total: Double(max(1, rows.count)))
            Text(
              "\(hits)/\(rows.count)   \(rows.reduce(0){$0+$1.calls}) calls   \(rows.reduce(0){$0+$1.seconds},specifier:"%.1f")s"
            )
          }.monospacedDigit()
        }
        ForEach(agent.metrics.filter { $0.arm == "A" }) { a in
          if let b = agent.metrics.first(where: {
            $0.arm == "B" && $0.family == a.family && $0.seed == a.seed
          }) {
            Divider()
            Text(
              "\(a.family.rawValue) · \(a.seed)    \(a.success==b.success ? "Tie":b.success ? "Gain":"Regression")"
            ).font(.headline)
            ForEach([a, b]) { row in
              Text(
                "\(row.arm)  \(row.result) · \(row.tokens) tokens · \(row.seconds,specifier:"%.1f")s"
              ).foregroundStyle(row.success ? Color.signal : Color.primary)
              Text(row.firstActions.joined(separator: " → ")).font(.caption.monospaced())
            }
            if let first = zip(a.firstActions, b.firstActions).enumerated().first(where: {
              $0.element.0 != $0.element.1
            }) {
              Text("First different action kind at step \(first.offset+1)").font(.callout)
            }
          }
        }
      }.frame(maxWidth: .infinity, alignment: .leading)
    }
  }
}
