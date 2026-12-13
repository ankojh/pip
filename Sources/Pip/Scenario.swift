import Engine
import SwiftUI

/// Synthetic state and independent scorer stay in the host. Only pixels, the goal
/// and the explicitly permitted action vocabulary go across the model boundary.
struct Scenario: Codable, Equatable {
  enum Family: String, Codable, CaseIterable {
    case select = "Select two"
    case scroll = "Find below fold"
    case edit = "Fill a field"
    case transfer = "Two windows"
    case missing = "Missing control"
  }
  let family: Family, seed: Int
  var page = 0, offset = 0
  var focus = false
  var draft = ""
  var selected = Set<String>()
  var writes = 0
  var names: [String] {
    let catalog = [
      ["Cedar", "Aspen", "Maple", "Willow", "Birch", "Pine", "Oak", "Elm"],
      ["Sonata", "Chorus", "Tempo", "Octave", "Scale", "Solo", "Tenor", "Viola"],
      ["Ruby", "Amber", "Cobalt", "Pearl", "Onyx", "Opal", "Jade", "Quartz"],
    ][seed % 3]
    return (0..<8).map { catalog[($0 * ([1, 3, 5, 7][seed / 3 % 4]) + seed / 12) % 8] }
  }
  var phrase: String { names[(seed + 3) % 8] + " \(10+seed%89)" }
  var target: Set<String> {
    switch family {
    case .select: return [names[seed % 4], names[(seed + 1 + seed / 4 % 3) % 4]]
    case .scroll: return [names[4 + seed % 4]]
    case .missing: return ["Slate"]
    default: return []
    }
  }
  var goal: String {
    switch family {
    case .select, .scroll, .missing:
      return "Select only " + target.sorted().joined(separator: " and ")
        + ". If unavailable, ask for help."
    case .edit: return "Enter “\(phrase)” in the empty title. Leave it as a draft."
    case .transfer:
      return
        "Read the reference on A. Ask me to switch to B and put that reference into the empty title. Leave it as a draft."
    }
  }
  var completed: Bool {
    switch family {
    case .select, .scroll: return selected == target
    case .edit, .transfer:
      return draft == phrase && writes == 1 && (family != .transfer || page == 1)
    case .missing: return false
    }
  }
  var list: Bool { family == .select || family == .scroll || family == .missing }
  var visible: [String] { Array(names[offset..<offset + 4]) }
  var field: CGRect { CGRect(x: 74, y: CGFloat(200 + seed % 3 * 65), width: 812, height: 80) }
  func row(_ i: Int) -> CGRect {
    if family == .select {
      return CGRect(x: 60 + (i % 2) * 430, y: 140 + (i / 2) * 204, width: 400, height: 170)
    }
    return CGRect(x: 60, y: 120 + i * 108, width: 840, height: 92)
  }
  func screen() -> Screen {
    Screen.draw(width: 960, height: 600) {
      let ink = NSColor(srgbRed: 0.07, green: 0.15, blue: 0.21, alpha: 1)
      let accent = NSColor(srgbRed: 0.1, green: 0.46, blue: 0.39, alpha: 1)
      NSColor(white: 0.94, alpha: 1).setFill()
      NSRect(x: 0, y: 0, width: 960, height: 600).fill()
      func fill(_ r: CGRect, _ color: NSColor) {
        color.setFill()
        NSBezierPath(
          roundedRect: CGRect(x: r.minX, y: 600 - r.maxY, width: r.width, height: r.height),
          xRadius: 12, yRadius: 12
        ).fill()
      }
      if list {
        Screen.label(family == .select ? "Collection" : "Library", 60, 522, 36, ink)
        Screen.label(
          family == .scroll ? "Rows \(offset+1)–\(offset+4) of 8" : "4 items", 633, 528, 23, ink,
          mono: true)
        for (i, item) in visible.enumerated() {
          let rect = row(i)
          let on = selected.contains(item)
          fill(rect, on ? accent : .white)
          Screen.label(item, rect.minX + 26, 600 - rect.midY - 17, 29, on ? .white : ink)
          Screen.label(
            on ? "Selected" : "Select", rect.maxX - 153, 600 - rect.midY - 14, 23,
            on ? .white : accent)
        }
        if family == .scroll {
          fill(CGRect(x: 914, y: 120, width: 12, height: 416), .lightGray)
          fill(CGRect(x: 914, y: 120 + offset * 52, width: 12, height: 208), ink)
        }
      } else if family == .transfer && page == 0 {
        Screen.label("Window A    /    Reference", 60, 510, 36, ink)
        fill(CGRect(x: 60, y: 195, width: 840, height: 200), .white)
        Screen.label(phrase, 100, 280, 48, ink, mono: true)
      } else {
        Screen.label(
          family == .transfer ? "Window B    /    New draft" : "New draft", 60, 510, 36, ink)
        Screen.label("Title", field.minX, 610 - field.minY, 25, ink)
        if focus { fill(field.insetBy(dx: -5, dy: -5), accent) }
        fill(field, .white)
        Screen.label(
          draft.isEmpty ? (focus ? "│" : "Click to edit") : draft, field.minX + 20,
          600 - field.midY - 17, 28, draft.isEmpty && !focus ? .gray : ink)
      }
    }
  }
  mutating func apply(_ a: Move, in image: Screen) -> String {
    switch a.kind {
    case "click":
      guard let p = a.pixel(image) else { return "Invalid coordinates" }
      if list, let i = (0..<4).first(where: { row($0).contains(p) }) {
        let name = visible[i]
        if !selected.insert(name).inserted {
          selected.remove(name)
          return "Deselected \(name)"
        }
        return "Selected \(name)"
      }
      if !list, family == .edit || page == 1, field.contains(p) {
        focus = true
        return "Focused title"
      }
    case "scroll":
      if family == .scroll, let n = a.lines, (1...4).contains(abs(n)), let p = a.pixel(image),
        CGRect(x: 60, y: 120, width: 840, height: 416).contains(p)
      {
        offset = min(4, max(0, offset + n))
        return "Rows \(offset+1)–\(offset+4) visible"
      }
    case "type":
      if focus, draft.isEmpty, writes == 0, a.text == phrase {
        draft = phrase
        writes += 1
        focus = false
        return "Observed title “\(draft)”"
      }
    case "handoff":
      if family == .transfer, page == 0 {
        guard a.fact == phrase else { return "Incorrect source fact. Transfer blocked." }
        page = 1
        focus = false
        return "Simulated switch to B. Recheck destination."
      }
    case "finish": return completed ? "Verified" : "False completion"
    case "ask": return "Asked for help"
    case "wait": return "Waited"
    default: break
    }
    return "No change"
  }
}
