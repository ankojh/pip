import ApplicationServices
import Engine
import SwiftUI

enum Structure {
  static func attribute(_ element: AXUIElement, _ key: CFString) -> CFTypeRef? {
    var value: CFTypeRef?
    guard AXUIElementCopyAttributeValue(element, key, &value) == .success else { return nil }
    return value
  }
  static func bounds(_ e: AXUIElement) -> CGRect? {
    guard let a = attribute(e, kAXPositionAttribute as CFString),
      let b = attribute(e, kAXSizeAttribute as CFString),
      CFGetTypeID(a) == AXValueGetTypeID(), CFGetTypeID(b) == AXValueGetTypeID()
    else { return nil }
    var point = CGPoint.zero
    var size = CGSize.zero
    guard AXValueGetValue(a as! AXValue, .cgPoint, &point),
      AXValueGetValue(b as! AXValue, .cgSize, &size)
    else { return nil }
    return CGRect(origin: point, size: size)
  }
  /// Only use named buttons in the one selected window. Never read field values.
  static func buttons(pid: pid_t, frame: CGRect, redact: Bool) -> String? {
    guard AXIsProcessTrusted() else { return nil }
    let app = AXUIElementCreateApplication(pid)
    AXUIElementSetMessagingTimeout(app, 0.08)
    guard let windows = attribute(app, kAXWindowsAttribute as CFString) as? [AXUIElement],
      windows.count == 1,
      let win = windows.first, bounds(win) == frame
    else { return nil }
    var queue = [win]
    var rows = [String]()
    let start = Date()
    for _ in 0..<128 {
      guard let e = queue.popLast() else { break }
      if Date().timeIntervalSince(start) > 0.5 { return nil }
      if attribute(e, kAXRoleAttribute as CFString) as? String == kAXButtonRole,
        let box = bounds(e), frame.contains(box),
        !redact || box.minY >= frame.minY + frame.height * 0.15,
        let name = attribute(e, kAXTitleAttribute as CFString) as? String, !name.isEmpty
      {
        let x = Int(1000 * (box.midX - frame.minX) / frame.width)
        let y = Int(1000 * (box.midY - frame.minY) / frame.height)
        rows.append("button \(name.prefix(50)) at \(x),\(y)")
      }
      if let children = attribute(e, kAXChildrenAttribute as CFString) as? [AXUIElement] {
        queue.append(contentsOf: children.prefix(64))
      }
    }
    return rows.isEmpty ? nil : rows.prefix(32).joined(separator: "\n")
  }
}
struct ChannelComparison: View {
  @EnvironmentObject var lab: Lab
  let screen: Screen
  let structure: String
  @State private var instruction = ""
  @State private var rows = [String]()
  var body: some View {
    DisclosureGroup("Inspect and compare button locations") {
      ScrollView { Text(structure).textSelection(.enabled) }.frame(maxHeight: 65)
      HStack {
        TextField("Goal for three predictions", text: $instruction)
        Button("Compare channels") { compare() }.disabled(lab.busy || instruction.isEmpty)
      }
      ForEach(rows, id: \.self) { row in Text(row).font(.callout.monospaced()) }
    }
  }
  func compare() {
    let t = UUID()
    let s = lab.settings
    let goal = instruction
    lab.ticket = t
    lab.busy = true
    rows = []
    Task {
      defer { if t == lab.ticket { lab.busy = false } }
      do {
        for name in ["Vision", "Accessibility", "Both"] {
          guard t == lab.ticket else { return }
          var req: [String: Any] = [
            "op": "predict", "goal": goal, "edge": s.edge, "limit": s.limit,
            "structured": s.structured,
            "temperature": s.temperature, "model": s.model, "budget": s.budget,
          ]
          if name != "Accessibility" { req["image"] = screen.png.base64EncodedString() }
          if name != "Vision" { req["structure"] = structure }
          let r = try await lab.bridge.send(req, as: Prediction.self)
          guard t == lab.ticket else { return }
          let answer =
            r.action?.point(in: screen.size).map { "pixel \(Int($0.x)), \(Int($0.y))" } ?? r.action?
            .kind ?? "Invalid"
          rows.append(
            "\(name) · \(answer) · \(r.inputs.count) tokens · \(String(format:"%.2f",r.total))s")
        }
      } catch { if t == lab.ticket { lab.note = error.localizedDescription } }
    }
  }
}
