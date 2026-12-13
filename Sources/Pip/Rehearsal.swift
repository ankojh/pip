import CryptoKit
import Engine
import ScreenCaptureKit
import SwiftUI

/// Only the individual disposable child process launched here can receive an event.
/// There is deliberately no path from saved history, a caller-supplied PID or an arbitrary capture.
@MainActor final class Rehearsal: ObservableObject {
  @Published var goal = ""
  @Published var preview: Screen?
  @Published var proposed: CGPoint?
  @Published var status = "Start a disposable practice window for one reviewed click."
  @Published var unresolved: Intent?
  @Published var selected = 0
  @Published var reviewing = false
  @Published var after: Screen?
  private var children = [Int: Process]()
  private var panel: NSPanel?
  private var monitor: Any?
  private var epoch = UUID()
  private var timer: Task<Void, Never>?
  func launch() {
    if let p = children[selected], p.isRunning {
      status = "Practice window already open."
      return
    }
    let p = Process()
    let dir = Bundle.main.executableURL!.deletingLastPathComponent()
    p.executableURL = dir.appendingPathComponent("PipSurface")
    p.arguments = [selected == 0 ? "A" : "B"]
    do {
      try p.run()
      children[selected] = p
      status = "Return to Pip and enter a goal for the practice window."
    } catch { status = "Build the PipSurface executable first." }
  }
  func close() {
    cancel()
    for p in children.values where p.isRunning { p.terminate() }
    children = [:]
    preview = nil
    after = nil
    proposed = nil
  }
  func cancel() {
    epoch = UUID()
    timer?.cancel()
    timer = nil
    panel?.orderOut(nil)
    panel = nil
    if let monitor { NSEvent.removeMonitor(monitor) }
    monitor = nil
    reviewing = false
  }
  func reload() {
    do {
      unresolved = try Journal(Vault()).events().last.flatMap { $0.unresolved ? $0 : nil }
    } catch { status = error.localizedDescription }
  }
  func resolve(_ verified: Bool) {
    guard let pending = unresolved else { return }
    do {
      try Journal(Vault()).transition(pending.id, to: verified ? .verified : .contradicted)
      status = verified ? "Manually confirmed. Paused." : "Manually contradicted. Paused."
      reload()
    } catch { status = error.localizedDescription }
  }
  func snapshot(_ p: Process) async throws -> (Screen, Surface) {
    guard p.isRunning, CGPreflightScreenCaptureAccess() else {
      throw Failure.message("Allow screen capture and open a disposable window first.")
    }
    let contents = try await SCShareableContent.excludingDesktopWindows(
      true, onScreenWindowsOnly: true)
    let matches = contents.windows.filter {
      $0.owningApplication?.processID == p.processIdentifier && $0.windowLayer == 0
    }
    guard matches.count == 1, let w = matches.first, w.isOnScreen, w.frame.width > 300,
      w.frame.height > 200
    else { throw Failure.message("Expected one visible practice window.") }
    let filter = SCContentFilter(desktopIndependentWindow: w)
    let c = SCStreamConfiguration()
    c.width = Int(w.frame.width * CGFloat(filter.pointPixelScale))
    c.height = Int(w.frame.height * CGFloat(filter.pointPixelScale))
    c.showsCursor = false
    c.ignoreShadowsSingleWindow = true
    let img = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: c)
    let screen = Screen(img)
    let surface = Surface(
      window: w.windowID, frame: w.frame, pixels: screen.size,
      fingerprint: Data(SHA256.hash(data: screen.png)))
    return (screen, surface)
  }
  func destination(_ p: Process) -> Bool {
    p.isRunning && NSWorkspace.shared.frontmostApplication?.processIdentifier == p.processIdentifier
      && CGPreflightScreenCaptureAccess() && CGPreflightPostEventAccess()
      && NSWorkspace.shared.sessionIsActiveForPip
  }
  func prepare(_ lab: Lab) {
    guard !lab.busy, let p = children[selected], p.isRunning, !goal.isEmpty else {
      status = "Open this practice window and enter a goal."
      return
    }
    cancel()
    reload()
    guard unresolved == nil else {
      status = "Reconcile the previous click first."
      return
    }
    let g = epoch
    let t = UUID()
    let name = selected == 0 ? "A" : "B"
    let instruction = goal
    lab.ticket = t
    lab.busy = true
    after = nil
    preview = nil
    proposed = nil
    status = "Bring practice window " + name + " to the front. Pip will observe it in 5 seconds."
    Task { [self] in
      defer { if lab.ticket == t { lab.busy = false } }
      do {
        try await Task.sleep(for: .seconds(5))
        guard lab.ticket == t, epoch == g else { return }
        guard destination(p) else {
          throw Failure.message(
            "Window must be frontmost. Screen and input permissions must already be available.")
        }
        let (screen, surface) = try await snapshot(p)
        guard lab.ticket == t, epoch == g else { return }
        preview = screen
        let result = try await lab.infer(screen, instruction, settings: lab.settings)
        guard lab.ticket == t, epoch == g else { return }
        guard let action = result.action, let point = action.point(in: screen.size), destination(p),
          let desktop = surface.desktop(point), desktop.y > surface.frame.minY + 45,
          surface.frame.insetBy(dx: 12, dy: 12).contains(desktop)
        else { throw Failure.message("No valid interior click to review. Paused.") }
        proposed = point
        let review = ReviewedClick(surface: surface, point: point)
        let window = NSPanel(
          contentRect: NSRect(x: 0, y: 0, width: 410, height: 320),
          styleMask: [.nonactivatingPanel, .titled], backing: .buffered, defer: false)
        window.title = "Pip · Practice " + name + " · Review one click"
        window.level = .floating
        window.hidesOnDeactivate = false
        window.isReleasedWhenClosed = false
        window.contentView = NSHostingView(
          rootView: VStack(alignment: .leading) {
            Text(instruction).bold().lineLimit(2)
            CanvasView(screen: screen, selection: .constant(nil), target: point)
            Text(action.expected).lineLimit(2)
            HStack {
              Button("Cancel") { [weak self] in self?.cancel() }
              Button("Click highlighted point once") { [weak self] in self?.confirm(review, p, g) }
            }
          }.padding().frame(width: 410, height: 320))
        panel = window
        window.center()
        window.orderFrontRegardless()
        reviewing = true
        status = "Review the marked point. Expires in 15 seconds."
        monitor = NSEvent.addGlobalMonitorForEvents(matching: [
          .leftMouseDown, .rightMouseDown, .otherMouseDown, .keyDown, .scrollWheel,
        ]) { [weak self] _ in
          Task { @MainActor in self?.cancel() }
        }
        if monitor == nil {
          cancel()
          status = "Unable to monitor takeover. Review cancelled."
          return
        }
        timer = Task { [weak self] in
          try? await Task.sleep(for: .seconds(15))
          if !Task.isCancelled { self?.cancel() }
        }
      } catch { if epoch == g { status = error.localizedDescription } }
    }
  }
  private func confirm(_ review: ReviewedClick, _ p: Process, _ g: UUID) {
    guard reviewing, epoch == g else { return }
    panel?.orderOut(nil)
    panel = nil
    status = "Checking focus and comparing a fresh capture…"
    Task {
      defer {
        if epoch == g { cancel() }
        reload()
      }
      do {
        let (_, surface) = try await snapshot(p)
        guard epoch == g, destination(p) else { return }
        let journal = Journal(try Vault())
        try review.submit(
          journal: journal, approval: review.id,
          current: { self.epoch == g && self.destination(p) ? surface : nil }
        ) { point in
          guard
            let down = CGEvent(
              mouseEventSource: nil, mouseType: .leftMouseDown, mouseCursorPosition: point,
              mouseButton: .left),
            let up = CGEvent(
              mouseEventSource: nil, mouseType: .leftMouseUp, mouseCursorPosition: point,
              mouseButton: .left),
            self.destination(p), self.epoch == g
          else { throw Failure.message("Interrupted. Check the outcome manually.") }
          if let monitor = self.monitor {
            NSEvent.removeMonitor(monitor)
            self.monitor = nil
          }
          down.postToPid(p.processIdentifier)
          up.postToPid(p.processIdentifier)
        }
        status = "Posted once. Inspect the practice window before confirming the effect."
        try await Task.sleep(for: .milliseconds(500))
        if epoch == g, p.isRunning { after = try await snapshot(p).0 }
      } catch { status = error.localizedDescription }
    }
  }
}
extension NSWorkspace {
  fileprivate var sessionIsActiveForPip: Bool {
    guard let info = CGSessionCopyCurrentDictionary() as? [String: Any] else { return false }
    return (info["CGSSessionScreenIsLocked"] as? Bool) != true
      && (info[kCGSessionOnConsoleKey as String] as? Bool) == true
  }
}
struct RehearsalView: View {
  @EnvironmentObject var lab: Lab
  @ObservedObject var rehearsal: Rehearsal
  var body: some View {
    VStack(alignment: .leading, spacing: 14) {
      Text("Disposable window only").font(.title.bold())
      Text(
        "Pip can propose one click to its own practice process. You review each point before submission. Switches require a new capture and approval. No personal app can be selected here."
      )
      HStack {
        Picker("Destination", selection: $rehearsal.selected) {
          Text("A").tag(0)
          Text("B").tag(1)
        }.frame(width: 160)
        Button("Start window") { rehearsal.launch() }
        TextField("Describe a change to make", text: $rehearsal.goal)
        Button("Prepare review") { rehearsal.prepare(lab) }
      }.disabled(lab.busy || rehearsal.reviewing)
      Text(rehearsal.status).font(.headline)
      if let before = rehearsal.preview {
        HStack {
          CanvasView(screen: before, selection: .constant(nil), target: rehearsal.proposed)
          if let after = rehearsal.after { CanvasView(screen: after, selection: .constant(nil)) }
        }
      }
      if rehearsal.unresolved != nil {
        Text("Outcome uncertain. Check the actual practice window. Leave unresolved if unsure.")
        HStack {
          Button("I verified the change") { rehearsal.resolve(true) }
          Button("I verified no change") { rehearsal.resolve(false) }
        }
      }
      Spacer()
    }.onAppear { rehearsal.reload() }
  }
}
