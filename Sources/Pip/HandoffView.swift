import Engine
import SwiftUI

struct HandoffView: View {
  @EnvironmentObject var lab: Lab
  @State private var session = Handoff()
  @State private var delay = false
  @State private var proposed: Handoff.Proposal?
  let names = ["Notebook", "Index", "Other window"]
  var body: some View {
    HStack(spacing: 30) {
      VStack(alignment: .leading, spacing: 18) {
        Text("Review a handoff").font(.title.bold())
        Text(
          "Move the visible title from \(names[session.source]) to \(names[session.destination]). Switch windows yourself. These are simulated documents."
        )
        Picker(
          "Active window",
          selection: Binding(
            get: { session.visible },
            set: {
              session.change(to: $0)
              proposed = nil
            })
        ) {
          ForEach(names.indices, id: \.self) { i in Text(names[i]).tag(i) }
        }.pickerStyle(.segmented)
        VStack(alignment: .leading, spacing: 18) {
          Label(names[session.visible], systemImage: "doc.plaintext").font(.title2)
          Divider()
          if session.visible == session.source {
            Text("Source title").foregroundStyle(.secondary)
            Text(session.payload).font(.title.bold())
          } else if session.visible != session.destination {
            Text("Unexpected destination. Switch back to continue.").foregroundStyle(.orange)
          } else if session.offset < 2 {
            Text("Scroll down two lines to reveal the title field.")
          } else {
            Text("Title").foregroundStyle(.secondary)
            Text(session.outcome ?? (session.focused ? "Focused · empty" : "Empty"))
              .padding(10).frame(maxWidth: .infinity, alignment: .leading)
              .background(Color.signal.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
          }
          Spacer()
        }.padding(20).background(.quaternary, in: RoundedRectangle(cornerRadius: 16))
        Button("Reset & reverse direction") {
          session = Handoff(reverse: session.source == 0)
          proposed = nil
        }
      }
      VStack(alignment: .leading, spacing: 12) {
        Text(session.verified ? "Verified" : "Per-action review").font(.headline)
        Toggle("Simulate a delayed write", isOn: $delay)
        if session.pending {
          Text("Outcome unknown. Repeat blocked.")
          Button("Check destination") { session.observe() }.disabled(
            session.visible != session.destination)
        } else if let p = proposed {
          Text(names[p.surface] + " · " + p.operation.label).bold()
          Button("Approve once") {
            _ = session.confirm(p, delay: delay)
            proposed = nil
          }.buttonStyle(.borderedProminent)
          Button("Cancel") { proposed = nil }
        } else {
          ForEach([Handoff.Operation.scroll(2), .focus, .write(session.payload)], id: \.label) {
            op in
            Button("Review · " + op.label) { proposed = session.propose(op) }.disabled(
              session.propose(op) == nil)
          }
        }
        Divider()
        ScrollView {
          ForEach(session.log.indices.reversed(), id: \.self) { i in
            Text(session.log[i]).frame(maxWidth: .infinity, alignment: .leading).padding(4)
          }
        }
      }.frame(width: 310)
    }.onChange(of: lab.ticket) { proposed = nil }
  }
}
