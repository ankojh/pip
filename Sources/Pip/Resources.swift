import Engine
import SwiftUI

@MainActor final class RuntimeStatus: ObservableObject {
  @Published var pressure = "Monitoring"
  private var monitor: DispatchSourceMemoryPressure?
  func observe(_ lab: Lab) {
    guard monitor == nil else { return }
    let source = DispatchSource.makeMemoryPressureSource(
      eventMask: [.normal, .warning, .critical], queue: .main)
    monitor = source
    source.setEventHandler { [weak self, weak lab] in
      guard let self, let event = self.monitor?.data else { return }
      self.pressure =
        event.contains(.critical) ? "Critical" : event.contains(.warning) ? "Warning" : "Normal"
      guard let lab, event.contains(.critical) || event.contains(.warning) else { return }
      lab.stop()
      lab.bridge.stop()
      lab.note =
        "Memory pressure rose. Released the worker and paused. Check resources before retrying."
    }
    source.resume()
  }
  deinit { monitor?.cancel() }
}
struct Resources: View {
  @EnvironmentObject var lab: Lab
  @ObservedObject var runtime: RuntimeStatus
  @State private var open = false
  var body: some View {
    Button {
      open.toggle()
    } label: {
      Label(
        runtime.pressure == "Warning" || runtime.pressure == "Critical"
          ? runtime.pressure : "LOCAL", systemImage: "memorychip"
      ).font(.caption.monospaced())
    }.buttonStyle(.plain).popover(isPresented: $open) {
      TimelineView(.periodic(from: .now, by: 2)) { _ in
        VStack(alignment: .leading, spacing: 12) {
          Text("Local runtime").font(.title2.bold())
          Text("Memory pressure · " + runtime.pressure)
          Text(
            "Physical memory · "
              + ByteCountFormatter.string(
                fromByteCount: Int64(ProcessInfo.processInfo.physicalMemory), countStyle: .memory))
          if let free = try? FileManager.default.homeDirectoryForCurrentUser.resourceValues(
            forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            .volumeAvailableCapacityForImportantUsage
          {
            Text(
              "Volume available · "
                + ByteCountFormatter.string(fromByteCount: free, countStyle: .file))
          }
          if let peak = lab.current?.answer.peak {
            Text("Decision MLX peak · \(peak,specifier:"%.2f") GB")
          }
          Text(
            "MLX reports its own allocator peak. Other apps use the same physical memory. A system pressure warning interrupts work and unloads the worker."
          ).font(.caption)
          Button("Unload local model") {
            lab.bridge.stop()
            lab.note = "Worker released. The next run starts cold."
          }.disabled(lab.busy)
        }.padding(18).frame(width: 300)
      }
    }.onAppear { runtime.observe(lab) }
  }
}
