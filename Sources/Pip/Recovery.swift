import Engine
import Foundation
import SwiftUI

struct Checkpoint: Codable {
  static let key = "isolated-v1"
  var world: World
  var limits: Limits
  var lastKnown: Set<String>
  var date = Date()
  var count: Int
  var pendingIntent: UUID?
  var revision = 1
  var resumeAllowed: Bool {
    revision == 1 && pendingIntent == nil && world.pending == nil && !world.verified
      && limits.active
  }
  @MainActor func restore(_ p: Practice) throws {
    guard revision == 1, (0...2).contains(world.family), (0...1_000_000).contains(world.seed) else {
      throw Failure.message("Unsupported world revision")
    }
    guard pendingIntent == nil else {
      throw Failure.message("Interrupted action. Abandon or reconcile before reuse.")
    }
    p.reset(world)
    p.limits = limits
    p.prior = count
    p.started = true
  }
}
struct RecoveryPanel: View {
  @EnvironmentObject var lab: Lab
  @ObservedObject var p: Practice
  @State private var saved: Checkpoint?
  func load() {
    do { saved = try Vault().get(Checkpoint.key, as: Checkpoint.self) } catch {
      lab.note = error.localizedDescription
    }
  }
  var body: some View {
    DisclosureGroup("Checkpoint & budgets") {
      VStack(alignment: .leading) {
        Text(p.started ? "Time remaining" : "Timer starts with the first step").font(.caption)
        TimelineView(.periodic(from: .now, by: 1)) { context in
          Text(
            "\(p.started ? max(0,Int(p.limits.until.timeIntervalSince(context.date))) : 120) seconds"
          )
          .monospacedDigit()
        }
        Stepper("Next run · \(p.remaining) actions", value: $p.remaining, in: 1...20)
        Toggle("Save progress after each step", isOn: $p.persist)
        Text(
          "One local simulation slot. Saves invented state and limits only. No screen, prompt or approval."
        ).font(.caption)
        Button("Check saved state") { load() }
        if let s = saved {
          Text("\(s.count) decisions · \(s.limits.actions) actions left")
          Text("Confirmed · " + s.lastKnown.sorted().joined(separator: ", "))
          Text(
            s.pendingIntent != nil
              ? "Unresolved intent · no replay"
              : s.world.pending != nil
                ? "Observe delayed effect first"
                : s.resumeAllowed ? "Ready for review" : "Goal complete or budget exhausted")
          HStack {
            Button("Restore paused") {
              do {
                guard let latest = try Vault().get(Checkpoint.key, as: Checkpoint.self),
                  latest.date == s.date
                else { throw Failure.message("Checkpoint changed. Refresh first.") }
                try latest.restore(p)
                lab.note = "Restored in simulation. No input was replayed."
              } catch { lab.note = error.localizedDescription }
            }.disabled(s.pendingIntent != nil)
            Button("Discard") {
              do {
                try Vault().remove(Checkpoint.key)
                saved = nil
                p.persist = false
              } catch { lab.note = error.localizedDescription }
            }
          }
        }
      }
    }.onAppear { load() }
  }
}
