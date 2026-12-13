import SwiftUI
import Testing

@testable import Pip

@MainActor @Test(.enabled(if: ProcessInfo.processInfo.environment["PIP_RENDER"] == "1"))
func renderWorkspace() throws {
  _ = NSApplication.shared
  let lab = Lab()
  lab.library.items = []
  for light in [false, true] {
    let size = light ? CGSize(width: 910, height: 640) : CGSize(width: 1160, height: 740)
    for space in Space.allCases where space != .history {
      lab.space = space
      let view = NSHostingView(
        rootView: Workspace().environmentObject(lab).frame(width: size.width, height: size.height))
      view.appearance = NSAppearance(named: light ? .aqua : .darkAqua)
      view.frame = NSRect(origin: .zero, size: size)
      view.layoutSubtreeIfNeeded()
      let rep = try #require(view.bitmapImageRepForCachingDisplay(in: view.bounds))
      view.cacheDisplay(in: view.bounds, to: rep)
      let data = try #require(rep.representation(using: .png, properties: [:]))
      let url = FileManager.default.temporaryDirectory.appendingPathComponent(
        "Pip-\(space.rawValue)\(light ? "-light":"").png")
      try data.write(to: url)
      print(url.path)
    }
  }
}
