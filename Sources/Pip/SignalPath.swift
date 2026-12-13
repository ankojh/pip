import Engine
import SwiftUI

/// Select a measured boundary of the same decision. No extra model calls.
struct SignalPath: View {
  let trial: Trial
  let source: CGSize
  @State private var focus = 0
  @State private var expanded = false
  var body: some View {
    let a = trial.answer
    let names = ["Pixels", "Context", "Decode", "Action"]
    let values = [
      "\(a.width)×\(a.height)", "\(a.inputs.count) in", "\(a.outputs.count) out",
      a.action?.kind ?? "invalid",
    ]
    let valuesInSeconds = [
      a.prepare, a.load, a.generate, max(0, a.total - a.load - a.prepare - a.generate),
    ]
    VStack(alignment: .leading, spacing: 9) {
      HStack(spacing: 2) {
        ForEach(names.indices, id: \.self) { i in
          Button {
            if expanded && focus == i {
              expanded = false
            } else {
              focus = i
              expanded = true
            }
          } label: {
            VStack(alignment: .leading, spacing: 4) {
              Text(names[i]).font(.caption).foregroundStyle(.secondary)
              Text(values[i]).font(.system(.callout, design: .monospaced, weight: .medium))
                .lineLimit(1).minimumScaleFactor(0.7)
              Rectangle().fill(expanded && focus == i ? Color.signal : Color.signal.opacity(0.34))
                .frame(height: 2)
            }.frame(maxWidth: .infinity, alignment: .leading).padding(.vertical, 5).contentShape(
              Rectangle())
          }.buttonStyle(.plain).accessibilityLabel(names[i] + " " + values[i])
          if i != 3 {
            Image(systemName: "chevron.right").font(.caption2).foregroundStyle(.secondary)
          }
        }
      }
      if expanded {
        switch focus {
        case 0:
          Text(
            "The same source was scaled by \(Double(a.width)/source.width,specifier:"%.3f") horizontally and \(Double(a.height)/source.height,specifier:"%.3f") vertically. Dimensions snap to multiples of 32."
          )
        case 1:
          Text(
            "\(a.visual) visual tokens + \(a.inputs.count-a.visual) other input tokens + \(trial.settings.limit) reserved for output. \(trial.settings.budget-a.inputs.count-trial.settings.limit) tokens left for context."
          )
        case 2:
          Text(
            "First token in \(a.first,specifier:"%.3f")s. The generation interval includes this wait. End condition · \(a.reason)."
          )
        default:
          Text(
            a.action?.expected
              ?? "No complete valid action. Inspect the original output for truncation or schema errors."
          )
        }
      }
      GeometryReader { g in
        HStack(spacing: 0) {
          ForEach([1, 0, 2, 3], id: \.self) { i in
            Rectangle().fill([Color.indigo, Color.orange, Color.signal, Color.secondary][i]).frame(
              width: g.size.width * valuesInSeconds[i] / max(0.000001, valuesInSeconds.reduce(0, +))
            )
          }
        }
      }.frame(height: 4).clipShape(Capsule())
      HStack {
        ForEach([1, 0, 2, 3], id: \.self) { i in
          Label {
            Text(["Input", "Load", "Generate", "Other"][i])
          } icon: {
            Circle().fill([Color.indigo, Color.orange, Color.signal, Color.secondary][i]).frame(
              width: 6, height: 6)
          }
        }
        Spacer()
        Text("\(a.total,specifier:"%.2f")s").monospacedDigit()
      }.font(.caption2)
    }.padding(.vertical, 6)
  }
}
struct Exposure: View {
  let session: AgentSession
  var body: some View {
    let row = session.row
    HStack(spacing: 16) {
      GaugeReadout(label: "Actions", used: row.actions, total: 8)
      GaugeReadout(label: "Calls", used: row.calls, total: 18)
      GaugeReadout(label: "Tokens", used: row.tokens, total: 48000)
      TimelineView(.periodic(from: .now, by: 1)) { context in
        VStack(alignment: .trailing, spacing: 4) {
          Text(row.finished ? "Model time" : "Time left").font(.caption).foregroundStyle(.secondary)
          Text(
            row.finished
              ? String(format: "%.1fs", row.seconds)
              : "\(max(0,Int(session.deadline.timeIntervalSince(context.date))))s"
          ).font(.body.monospaced())
        }
      }
    }
  }
}
struct GaugeReadout: View {
  let label: String, used: Int, total: Int
  var body: some View {
    VStack(alignment: .leading, spacing: 5) {
      Text(label).font(.caption).foregroundStyle(.secondary)
      Text("\(used)/\(total)").font(.caption.monospaced()).lineLimit(1).minimumScaleFactor(0.7)
      GeometryReader { g in
        let n = min(24, total)
        HStack(spacing: 2) {
          ForEach(0..<n, id: \.self) { i in
            Rectangle().fill(i * total < used * n ? Color.signal : Color.secondary.opacity(0.16))
          }
        }
      }.frame(height: 6)
    }.accessibilityElement(children: .combine)
  }
}
