import Engine
import SwiftUI

struct Installation: Decodable { let path: String }

struct ModelOptions: View {
  @EnvironmentObject var lab: Lab
  @State private var confirm = false
  @State private var remove = false
  let revision = "0e7ffd5c629ef7719d4cbc04069232580bfa9d9c"
  var directory: URL {
    FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
      .appendingPathComponent("Pip/Models/" + revision)
  }
  var body: some View {
    DisclosureGroup("Managed model") {
      Text("Optional 2.8 GB local copy. The default uses your existing cache.")
      Text(revision).font(.caption.monospaced()).textSelection(.enabled)
      Link(
        "Model card and license",
        destination: URL(string: "https://huggingface.co/mlx-community/Qwen3.5-4B-4bit")!)
      Button("Get pinned copy…") { confirm = true }.confirmationDialog(
        "Download mlx-community/Qwen3.5-4B-4bit from Hugging Face? Requires 6 GB free. Only model files are requested.",
        isPresented: $confirm
      ) {
        Button("Download and verify") { acquire() }
      }
      Button("Move managed copy to Trash…") { remove = true }
        .disabled(!FileManager.default.fileExists(atPath: directory.path))
        .confirmationDialog(
          "Replaying decisions using this managed path will require reinstallation. Leave your existing model cache untouched?",
          isPresented: $remove
        ) {
          Button("Move managed copy to Trash", role: .destructive) {
            lab.bridge.stop()
            do {
              try FileManager.default.trashItem(at: directory, resultingItemURL: nil)
              if lab.settings.model == directory.path { lab.settings.model = "" }
              lab.note = "Removed the managed copy."
            } catch { lab.note = error.localizedDescription }
          }
        }
    }
  }
  func acquire() {
    lab.bridge.stop()
    let t = UUID()
    lab.ticket = t
    lab.busy = true
    lab.note = "Acquiring a pinned checkpoint. Stop cancels the worker."
    Task {
      defer {
        if t == lab.ticket {
          lab.busy = false
          lab.bridge.stop()
        }
      }
      do {
        let install = try await lab.bridge.send(["op": "download"], as: Installation.self)
        guard t == lab.ticket, install.path == directory.path else { return }
        lab.settings.model = install.path
        lab.note = "Verified the managed checkpoint. Next prediction will reload."
      } catch { if t == lab.ticket { lab.note = error.localizedDescription } }
    }
  }
}
