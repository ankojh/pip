import Engine
import SwiftUI

struct RehearsalView: View {
  @EnvironmentObject var lab: Lab
  @ObservedObject var rehearsal: Rehearsal
  var locked: Bool { lab.busy || rehearsal.reviewing }
  var body: some View {
    HSplitView {
      VStack(alignment: .leading, spacing: 14) {
        Text("REVIEWED INPUT    /    LOCAL ONLY").font(.caption.monospaced()).tracking(1.5)
          .foregroundStyle(Color.signal)
        Text("One step at a time").font(.largeTitle.bold())
        Text(rehearsal.status).font(.headline).textSelection(.enabled)
        if let screen = rehearsal.preview {
          CanvasView(screen: screen, selection: .constant(nil), target: rehearsal.proposed)
          if let after = rehearsal.after {
            Label("After input · compare with the expected effect", systemImage: "arrow.down").font(
              .caption)
            CanvasView(screen: after, selection: .constant(nil))
          }
        } else {
          ContentUnavailableView(
            "Choose a practice window", systemImage: "macwindow.on.rectangle",
            description: Text(
              "Start A or B, write your goal and begin. Bring that window forward during the countdown. Only Pip’s disposable helpers can receive input."
            ))
        }
        if let pending = rehearsal.unresolved {
          VStack(alignment: .leading, spacing: 8) {
            Text("Unresolved input · \(pending.date.formatted())").bold()
            Text(
              rehearsal.lastEffect?.summary
                ?? "Check the actual window. If unsure, leave unresolved. Never resend.")
            HStack {
              Button("I verified the effect") { rehearsal.resolve(true) }
              Button("I verified no effect") { rehearsal.resolve(false) }
            }.disabled(locked)
          }.padding(12).background(.orange.opacity(0.1))
        }
      }.padding(.trailing, 18).frame(minWidth: 340)
      ScrollView {
        VStack(alignment: .leading, spacing: 12) {
          HStack {
            Picker("Window", selection: $rehearsal.selected) {
              Text("A").tag(0)
              Text("B").tag(1)
            }.pickerStyle(.segmented)
            Button("Open window") { rehearsal.launch() }.disabled(rehearsal.run != nil)
          }.disabled(locked)
          HStack {
            Button("Show selected window") { rehearsal.showSelected() }.disabled(
              rehearsal.reviewing)
            Button("Check access") { rehearsal.checkAccess() }.disabled(locked)
          }
          Text(rehearsal.accessReport).font(.caption)
          Group {
            TextField("What should change?", text: $rehearsal.goal, axis: .vertical).lineLimit(
              2...4)
            TextField("Optional invented phrase", text: $rehearsal.phrase)
            Text(
              "Only an empty, focused ordinary field can receive this exact text once per window. 24 printable ASCII characters maximum."
            ).font(.caption)
            Toggle("Allow a manual handoff between A and B", isOn: $rehearsal.allowSwitch)
            if rehearsal.allowSwitch {
              Text(
                "Start with both windows open. Enter the source reference exactly as the approved phrase. Begin on the source, then select the destination when prompted."
              ).font(.caption)
            }
            Stepper(
              "\(rehearsal.limit) actions · \(2*rehearsal.limit) decisions",
              value: $rehearsal.limit, in: 1...20)
            Stepper("\(rehearsal.minutes) minutes", value: $rehearsal.minutes, in: 1...15)
          }.disabled(locked || rehearsal.run != nil)
          StrategyPicker(strategy: $rehearsal.strategy).disabled(locked)
          if let r = rehearsal.run {
            TimelineView(.periodic(from: .now, by: 1)) { ctx in
              Text(
                "\(r.remaining) actions · \(r.maximum*2-r.decisions) decisions · \(max(0,Int(r.expires.timeIntervalSince(ctx.date))))s left"
              ).monospacedDigit().foregroundStyle(Color.signal)
            }
            Text("\(r.calls) model calls · \(r.tokens) tokens left").font(.caption.monospaced())
            if let target = rehearsal.handoffTo {
              Text("Select \(target==0 ? "A":"B") after verifying the source.").bold()
            }
            HStack {
              Button("Observe & resume") { rehearsal.prepare(lab) }.buttonStyle(.borderedProminent)
                .disabled(locked || rehearsal.unresolved != nil)
              Button("End session") { rehearsal.end() }.disabled(
                locked || rehearsal.unresolved != nil)
            }
          } else {
            Button("Begin review") { rehearsal.start(lab) }.buttonStyle(.borderedProminent)
              .controlSize(.large).disabled(locked || rehearsal.unresolved != nil)
          }
          if !rehearsal.ledger.isEmpty {
            DisclosureGroup("Recent input history") {
              Text(
                "Read only. Each event keeps the action kind, helper and reserved budget. No goal, text, pixels or approval survives here."
              ).font(.caption)
              ForEach(Array(rehearsal.ledger.suffix(24).reversed().enumerated()), id: \.offset) {
                _, event in
                VStack(alignment: .leading) {
                  Text("\(event.date.formatted()) · \(event.state.rawValue)").bold()
                  if let r = event.receipt {
                    Text(
                      "\(r.kind) · \(r.window==0 ? "A":"B") · \(r.remaining) actions after reservation · \(r.calls) calls · \(r.tokens) tokens"
                    ).font(.caption)
                  }
                }.frame(maxWidth: .infinity, alignment: .leading)
              }
            }
          }
          if let result = rehearsal.latest {
            Divider()
            DecisionTrace(result: result)
          }
          if !rehearsal.history.isEmpty {
            Divider()
            Text("Progress").font(.headline)
            ForEach(rehearsal.history.indices, id: \.self) { i in
              Text("\(i+1)  " + rehearsal.history[i])
            }
          }
          Text(
            "Uses Decision settings, notes and enabled memory. Change models only while paused. Closing Pip drops this session. Unresolved inputs stay blocked."
          ).font(.caption).foregroundStyle(.secondary)
        }.padding(.horizontal, 16)
      }.frame(minWidth: 320, idealWidth: 360, maxWidth: 420)
    }.onAppear {
      rehearsal.reload()
      rehearsal.checkAccess()
    }
  }
}
