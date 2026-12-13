import Engine
import SwiftUI

extension Screen {
  static func world(_ w: World) -> Screen {
    draw(width: 960, height: 600) {
      NSColor(white: 0.93, alpha: 1).setFill()
      NSRect(x: 0, y: 0, width: 960, height: 600).fill()
      label("Selection  /  " + ["Plant", "Direction", "Palette"][w.family], 60, 505, 34, .black)
      for (name, rect) in w.regions {
        let r = NSRect(x: rect.minX, y: 600 - rect.maxY, width: rect.width, height: rect.height)
        let on = w.selected.contains(name)
        (on ? NSColor.systemTeal : NSColor.white).setFill()
        NSBezierPath(roundedRect: r, xRadius: 18, yRadius: 18).fill()
        label(name, r.minX + 32, r.minY + 73, 32, .black)
        label(on ? "Selected" : "Unselected", r.minX + 32, r.minY + 28, 22, .black)
      }
    }
  }
}

struct Step: Identifiable, Codable {
  var id = UUID()
  var before: World
  var after: World
  var trial: Trial
  var result: String
}
@MainActor final class Practice: ObservableObject {
  @Published var world = World()
  @Published var limits = Limits()
  @Published var steps = [Step]()
  @Published var proposal: Trial?
  @Published var mark: CGPoint?
  @Published var preview: World?
  @Published var pauseBefore = false
  @Published var pauseAfter = false
  @Published var remaining = 6
  @Published var persist = false
  var prior = 0
  @Published var started = false
  func checkpoint(_ pending: UUID? = nil) throws {
    guard persist else { return }
    let db = try Vault()
    let c = Checkpoint(
      world: world, limits: limits, lastKnown: world.selected, count: prior + steps.count,
      pendingIntent: pending)
    try db.put(Checkpoint.key, c)
  }
  func reset(_ next: World) {
    started = false
    prior = 0
    world = next
    limits = Limits(actions: remaining)
    steps = []
    proposal = nil
    mark = nil
    preview = nil
  }
  func send(_ trial: Trial) -> String {
    guard let action = trial.answer.action, world.pending == nil, !world.verified, !limits.stopped,
      Date() < limits.until
    else { return "Stopped or invalid" }
    let before = world
    do { try checkpoint(trial.id) } catch {
      limits.stop()
      return "Journal unavailable. Paused."
    }
    let result = world.step(action)
    steps.append(Step(before: before, after: world, trial: trial, result: result))
    proposal = nil
    mark = nil
    do { try checkpoint() } catch {
      limits.stop()
      return "Outcome unresolved. Stopped."
    }
    return result
  }
}

extension Lab {
  func play(loop: Bool) {
    guard !busy else { return }
    let p = practice
    p.preview = nil
    if !p.started {
      p.limits = Limits(actions: p.remaining)
      p.started = true
    }
    let t = UUID()
    ticket = t
    busy = true
    let deadline = Task {
      try? await Task.sleep(for: .seconds(max(0, p.limits.until.timeIntervalSinceNow)))
      if !Task.isCancelled && ticket == t && busy {
        stop()
        p.limits.stop()
        note = "Deadline reached. Paused."
      }
    }
    Task {
      defer {
        deadline.cancel()
        if ticket == t { busy = false }
      }
      do {
        repeat {
          let before = p.world
          guard before.pending == nil, !before.verified, p.limits.active else {
            note = "Check completion, pending evidence or limits."
            break
          }
          note = "Choosing one action in the practice world…"
          let s = settings
          let answer = try await infer(.world(before), before.goal, settings: s)
          guard ticket == t, p.world == before else { return }
          let trial = Trial(settings: s, answer: answer)
          guard
            p.limits.debit(
              tokens: answer.inputs.count + answer.outputs.count,
              action: answer.action?.kind == "click")
          else {
            note = "Budget exhausted."
            break
          }
          guard let a = answer.action else {
            note = "Invalid response. Paused."
            p.steps.append(Step(before: before, after: before, trial: trial, result: note))
            try p.checkpoint()
            break
          }
          p.mark = a.point(in: CGSize(width: 960, height: 600))
          if p.pauseBefore && a.kind == "click" {
            try p.checkpoint()
            p.proposal = trial
            note = "Paused before dispatch."
            break
          }
          note = p.send(trial)
          if p.limits.stopped || !loop || p.pauseAfter || a.kind != "click" || p.world.verified
            || p.world.pending != nil || before == p.world
          {
            break
          }
          if p.steps.dropLast().contains(where: { $0.before == p.world }) {
            note = "Repeated state. Paused."
            break
          }
        } while ticket == t
      } catch { if ticket == t { note = error.localizedDescription } }
    }
  }
}
struct PracticeView: View {
  @EnvironmentObject var lab: Lab
  @ObservedObject var p: Practice
  @State private var handoff = false
  var body: some View {
    VStack {
      Picker("Practice", selection: $handoff) {
        Text("Model loop").tag(false)
        Text("Handoff simulator").tag(true)
      }.pickerStyle(.segmented).disabled(lab.busy).onChange(of: handoff) { lab.stop() }
      if handoff { HandoffView() } else { loopView }
    }.padding(20)
  }
  var loopView: some View {
    HStack {
      VStack(alignment: .leading) {
        Text(p.world.goal).font(.title2.bold())
        Text(
          p.preview == nil
            ? "Simulation only · no desktop input"
            : "Historical snapshot · return to current before acting")
        CanvasView(screen: .world(p.preview ?? p.world), selection: .constant(nil), target: p.mark)
        HStack {
          Picker(
            "Surface",
            selection: Binding(
              get: { p.world.family }, set: { p.reset(World(seed: p.world.seed, family: $0)) })
          ) {
            Text("Plant").tag(0)
            Text("Direction").tag(1)
            Text("Palette").tag(2)
          }
          Button("New layout") { p.reset(World(seed: p.world.seed + 1, family: p.world.family)) }
          Button("Reset") { p.reset(World(seed: p.world.seed, family: p.world.family)) }
        }.disabled(lab.busy)
      }
      ScrollView {
        VStack(alignment: .leading, spacing: 12) {
          Text(p.world.verified ? "Verified" : "Practice loop").font(.title.bold())
          Text(
            "\(p.limits.actions) actions · \(p.limits.calls) calls · \(p.limits.tokens) tokens left"
          ).monospacedDigit()
          if p.started && !p.limits.active && !p.world.verified {
            Text("Budget ended. Reset to start again.").foregroundStyle(.orange)
          }
          Toggle("Constrain JSON", isOn: $lab.settings.structured)
          RecoveryPanel(p: p)
          Toggle("Pause before dispatch", isOn: $p.pauseBefore)
          Toggle("Pause after verification", isOn: $p.pauseAfter)
          Toggle("Delay the effect", isOn: $p.world.delay)
          if p.preview != nil {
            Button("Return to current") { p.preview = nil }
          } else if p.world.pending != nil {
            Button("Observe delayed result") {
              p.world.settle()
              do { try p.checkpoint() } catch {
                lab.note = error.localizedDescription
                return
              }
              lab.note = p.world.verified ? "Verified" : "Delayed effect observed."
            }
          } else if let trial = p.proposal {
            Button("Apply this simulation step") { lab.note = p.send(trial) }
          } else {
            HStack {
              Button("One step") { lab.play(loop: false) }
              Button("Run") { lab.play(loop: true) }.buttonStyle(.borderedProminent)
            }.disabled((p.started && !p.limits.active) || p.world.verified)
          }
          Button("Move controls") {
            p.world.shuffle()
            p.proposal = nil
            p.mark = nil
          }
          Divider()
          ForEach(p.steps.reversed()) { step in
            Text(step.result).bold()
            if step.after.verified {
              Button("Review as a procedure") {
                lab.library.review(false)
                lab.library.draft.evidence =
                  p.steps.prefix(while: { $0.id != step.id }).map(\.result) + [step.result]
                lab.space = .memory
              }
            }
            Text(step.trial.answer.raw).font(.system(.caption, design: .monospaced)).textSelection(
              .enabled)
            HStack {
              Button("Before") { p.preview = step.before }
              Button("After") { p.preview = step.after }
              Button("Inspect") {
                lab.screen = .world(step.before)
                lab.goal = step.before.goal
                lab.inspect()
                lab.trials = [step.trial]
                lab.settings = step.trial.settings
                lab.space = .inspect
              }
            }
          }
        }.disabled(lab.busy).frame(maxWidth: .infinity, alignment: .leading)
      }.frame(width: 305)
    }
  }
}
