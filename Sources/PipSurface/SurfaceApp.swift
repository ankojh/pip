import SwiftUI

/// A separate, throwaway window with no files, commands, network, or persistent state.
@main struct SurfaceApp: App {
  var body: some Scene {
    Window("Practice surface", id: "practice") {
      SurfaceView().frame(width: 620, height: 470)
        .onAppear {
          NSApp.setActivationPolicy(.regular)
          NSApp.activate(ignoringOtherApps: true)
        }
        .onDisappear { NSApplication.shared.terminate(nil) }
    }.windowResizability(.contentSize)
  }
}
struct SurfaceView: View {
  @State private var reference = "Note " + String(Int.random(in: 1000...9999))
  let options = ["Forest", "Orchard", "Harbor", "Mountain", "River", "Lake"].shuffled()
  @State private var active = Set<String>()
  @State private var draft = ""
  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      Text("Field notes").font(.largeTitle.bold())
      Text("Disposable local practice · " + (CommandLine.arguments.dropFirst().first ?? "Example"))
      Text("Reference · " + reference).font(.headline.monospaced())
      TextField("Draft title", text: $draft).textFieldStyle(.roundedBorder)
      ScrollView {
        ForEach(options, id: \.self) { item in
          Button {
            if !active.insert(item).inserted { active.remove(item) }
          } label: {
            HStack {
              Text(item).font(.title2)
              Spacer()
              Text(active.contains(item) ? "Selected" : "Select")
            }.padding(14).background(
              active.contains(item) ? Color.teal.opacity(0.32) : Color.secondary.opacity(0.12),
              in: RoundedRectangle(cornerRadius: 10))
          }.buttonStyle(.plain)
        }
      }
      Text("\(active.count) selected").monospacedDigit()
    }.padding(22)
  }
}
