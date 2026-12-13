import ApplicationServices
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
  @Published var status = "Choose a disposable window and describe a goal."
  @Published var unresolved: Intent?
  @Published var ledger = [Intent]()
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
    end()
    for p in children.values where p.isRunning { p.terminate() }
    children = [:]
    preview = nil
    after = nil
    proposed = nil
    run = nil
    latest = nil
    history = []
    goal = ""
    phrase = ""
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
    pendingReview = nil
  }
  func reload() {
    do {
      ledger = try Journal(Vault()).events()
      unresolved = ledger.last.flatMap { $0.unresolved ? $0 : nil }
    } catch { status = error.localizedDescription }
  }
  func resolve(_ verified: Bool) {
    guard let pending = unresolved else { return }
    do {
      try Journal(Vault()).transition(pending.id, to: verified ? .verified : .contradicted)
      status = verified ? "Manually confirmed. Paused." : "Manually contradicted. Paused."
      if let lastEffect, lastEffect.id == pending.id {
        history.append(
          lastEffect.summary
            + (verified ? " · verified by person" : " · contradicted, do not retry"))
        self.lastEffect = nil
      }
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
  @Published var accessReport = ""
  func checkAccess() {
    let screen = CGPreflightScreenCaptureAccess()
    let post = CGPreflightPostEventAccess()
    let ax = AXIsProcessTrusted()
    accessReport =
      "Screen recording " + (screen ? "available" : "unavailable") + " · Event posting "
      + (post ? "available" : "unavailable") + " · Accessibility "
      + (ax ? "available" : "unavailable")
  }
  func showSelected() {
    guard !reviewing, let p = children[selected], p.isRunning,
      let child = NSRunningApplication(processIdentifier: p.processIdentifier)
    else {
      status = "Open this helper first."
      return
    }
    if !child.activate(options: []) { status = "Bring the helper forward manually." }
  }
  func destination(_ p: Process) -> Bool {
    p.isRunning && NSWorkspace.shared.frontmostApplication?.processIdentifier == p.processIdentifier
      && CGPreflightScreenCaptureAccess() && CGPreflightPostEventAccess()
      && NSWorkspace.shared.sessionIsActiveForPip
  }

  @Published var strategy = Strategy.plan
  @Published var phrase = ""
  @Published var history = [String]()
  @Published var latest: Deliberation?
  @Published var run: ReviewBudget?
  @Published var limit = 6
  @Published var minutes = 5
  @Published var allowSwitch = false
  @Published var handoffTo: Int?
  @Published var lastEffect: Effect?
  private var pendingReview: Effect?
  private var boundGoal = "", boundPhrase = ""
  private var targets = [Int: pid_t]()
  private var seen = Set<String>()
  private var lastModel: String?
  private var authorizedIndex = 0
  private var sourceIndex = 0
  private var transferVerified = false
  struct Effect {
    let id = UUID(), created = ContinuousClock.now
    let move: Move, surface: Surface, point: CGPoint?, field: AXUIElement?, index: Int
    var summary: String {
      "Window \(index==0 ? "A":"B") · \(move.label) · expected \(move.expected)"
    }
  }
  func start(_ lab: Lab) {
    reload()
    guard !lab.busy, !reviewing, unresolved == nil, let p = children[selected], p.isRunning,
      !goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
      phrase.utf8.count <= 24, phrase.utf8.allSatisfy({ (32...126).contains($0) })
    else {
      status =
        "Open the destination, check pending input and use up to 24 printable ASCII characters."
      return
    }
    var scope = [selected: p.processIdentifier]
    if allowSwitch {
      guard !phrase.isEmpty else {
        status = "Enter the source reference as the approved phrase."
        return
      }
      guard let other = children[1 - selected], other.isRunning else {
        status = "Open both practice windows for a handoff."
        return
      }
      scope[1 - selected] = other.processIdentifier
    }
    cancel()
    targets = scope
    authorizedIndex = selected
    sourceIndex = selected
    transferVerified = false
    boundGoal = goal
    boundPhrase = phrase
    history = []
    seen = []
    latest = nil
    lastEffect = nil
    lastModel = nil
    handoffTo = nil
    run = ReviewBudget(maximum: limit, expires: Date().addingTimeInterval(Double(minutes * 60)))
    prepare(lab)
  }
  func end() {
    cancel()
    run = nil
    history = []
    seen = []
    targets = [:]
    latest = nil
    after = nil
    preview = nil
    proposed = nil
    handoffTo = nil
    boundGoal = ""
    boundPhrase = ""
    lastEffect = nil
    status = "Session ended. No queued input."
  }
  func field(_ p: Process, _ surface: Surface) -> AXUIElement? {
    guard AXIsProcessTrusted() else { return nil }
    let app = AXUIElementCreateApplication(p.processIdentifier)
    AXUIElementSetMessagingTimeout(app, 0.1)
    guard let wins = Structure.attribute(app, kAXWindowsAttribute as CFString) as? [AXUIElement],
      wins.count == 1, Structure.bounds(wins[0]) == surface.frame,
      let raw = Structure.attribute(app, kAXFocusedUIElementAttribute as CFString),
      CFGetTypeID(raw) == AXUIElementGetTypeID()
    else { return nil }
    let e = raw as! AXUIElement
    guard Structure.attribute(e, kAXRoleAttribute as CFString) as? String == kAXTextFieldRole,
      Structure.attribute(e, kAXSubroleAttribute as CFString) as? String
        != kAXSecureTextFieldSubrole,
      Structure.attribute(e, kAXEnabledAttribute as CFString) as? Bool == true,
      Structure.attribute(e, kAXFocusedAttribute as CFString) as? Bool == true,
      Structure.attribute(e, kAXValueAttribute as CFString) as? String == "",
      let frame = Structure.bounds(e), surface.frame.contains(frame)
    else { return nil }
    return e
  }
  func prepare(_ lab: Lab) {
    reload()
    guard !lab.busy, !reviewing, unresolved == nil, let p = children[selected], p.isRunning,
      targets[selected] == p.processIdentifier,
      let budget = run, budget.available, goal == boundGoal, phrase == boundPhrase,
      (handoffTo ?? authorizedIndex) == selected
    else {
      status = "Check remaining budget, destination and any unresolved outcome first."
      return
    }
    cancel()
    let g = epoch
    let t = UUID()
    let index = selected
    let name = selected == 0 ? "A" : "B"
    let mode = strategy
    let config = lab.settings
    if handoffTo == selected {
      history.append("Person switched to \(name). Recheck all fields.")
      authorizedIndex = selected
      transferVerified = true
      handoffTo = nil
    }
    if let lastModel, lastModel != config.model {
      lab.bridge.stop()
      history.append("Checkpoint changed by person. Observe again.")
    }
    lastModel = config.model
    lab.ticket = t
    lab.busy = true
    after = nil
    preview = nil
    proposed = nil
    latest = nil
    status = "Bring practice window \(name) to front within 5 seconds."
    Task { [self] in
      defer { if lab.ticket == t { lab.busy = false } }
      do {
        try await Task.sleep(for: .seconds(5))
        guard lab.ticket == t, epoch == g else { return }
        checkAccess()
        guard destination(p) else {
          if !NSWorkspace.shared.sessionIsActiveForPip {
            throw Failure.message("Mac session inactive. No input.")
          }
          if NSWorkspace.shared.frontmostApplication?.processIdentifier != p.processIdentifier {
            throw Failure.message(
              "Practice window must be frontmost. Use Show selected window during the countdown.")
          }
          throw Failure.message(
            "Screen recording and event posting must both be available. No input.")
        }
        let (screen, surface) = try await snapshot(p)
        guard lab.ticket == t, epoch == g, selected == index, destination(p), run?.available == true
        else { return }
        preview = screen
        let focus = field(p, surface)
        let mayWrite = targets.count == 1 || (transferVerified && index != sourceIndex)
        let allowed = mayWrite && focus != nil && !budget.writes.contains(index) ? boundPhrase : ""
        let info =
          history + [
            "Now \(name). "
              + (allowed.isEmpty ? "Typing unavailable." : "Ordinary empty field focused.")
          ]
        status = "Reading \(name) locally · \(mode.calls) model passes…"
        let reservation = config.budget * mode.calls
        guard budget.calls >= mode.calls, budget.tokens >= reservation else {
          throw Failure.message("Model budget exhausted.")
        }
        run?.decisions += 1
        run?.calls -= mode.calls
        run?.tokens -= reservation
        let reply = try await lab.decide(
          screen, goal: boundGoal, strategy: mode, history: info, phrase: allowed,
          handoff: targets.count == 2 && !transferVerified && index == sourceIndex, config: config)
        guard lab.ticket == t, epoch == g else { return }
        run?.tokens +=
          reservation - reply.calls.reduce(0) { $0 + $1.inputs.count + $1.outputs.count }
        latest = reply
        guard let a = reply.proposal, selected == index, destination(p), run?.canSend == true else {
          throw Failure.message("No usable decision, changed focus or expired budget. Paused.")
        }
        if a.kind == "handoff", targets.count == 2 {
          guard let fact = a.fact, fact == boundPhrase, !fact.isEmpty else {
            throw Failure.message(
              "Source reading differs from the approved phrase. Handoff blocked.")
          }
          handoffTo = 1 - index
          history.append("Requested switch from \(name) · \(a.expected)")
          status = "Check the source fact. Select the other window and resume explicitly."
          return
        }
        if ["ask", "finish", "wait"].contains(a.kind) {
          status = a.label + " · " + a.expected + " · No input. Check the actual window."
          return
        }
        let point = a.pixel(screen)
        if a.kind == "type" {
          guard !allowed.isEmpty, a.text == allowed, focus != nil else {
            throw Failure.message("Text or focused field differs.")
          }
        } else {
          guard ["click", "scroll"].contains(a.kind), let point, let d = surface.desktop(point),
            d.y > surface.frame.minY + 45,
            surface.frame.insetBy(dx: 12, dy: 12).contains(d),
            a.kind != "scroll" || (1...4).contains(abs(a.lines ?? 0))
          else { throw Failure.message("Outside the approved action bounds.") }
        }
        proposed = point
        let effect = Effect(move: a, surface: surface, point: point, field: focus, index: index)
        guard !seen.contains(key(effect)) else {
          throw Failure.message("Same action on unchanged pixels. Take over or change the state.")
        }
        try present(effect, p, screen, g, lab)
      } catch {
        if epoch == g {
          status = error.localizedDescription
          cancel()
        }
      }
    }
  }
  private func key(_ effect: Effect) -> String {
    "\(effect.index)-" + effect.surface.fingerprint.base64EncodedString() + effect.move.label
  }
  private func present(_ effect: Effect, _ p: Process, _ screen: Screen, _ g: UUID, _ lab: Lab)
    throws
  {
    let window = NSPanel(
      contentRect: NSRect(x: 0, y: 0, width: 500, height: 450),
      styleMask: [.nonactivatingPanel, .titled], backing: .buffered, defer: false)
    window.title = "Pip · Window \(effect.index==0 ? "A":"B") · One approval · 15 seconds"
    window.level = .floating
    window.hidesOnDeactivate = false
    window.isReleasedWhenClosed = false
    window.contentView = NSHostingView(
      rootView: VStack(alignment: .leading, spacing: 10) {
        Text(boundGoal).bold().lineLimit(2)
        CanvasView(screen: screen, selection: .constant(nil), target: effect.point)
        Text(effect.move.label).font(.headline)
        Text(effect.move.expected).lineLimit(3)
        HStack {
          Text("\(run?.remaining ?? 0) actions left")
          Spacer()
          Button("Cancel") { [weak self] in self?.pause("Declined. No input.") }
          Button("Approve once") { [weak self, weak lab] in
            if let lab { self?.confirm(effect, p, g, lab) }
          }
        }
      }.padding().frame(width: 500, height: 450))
    panel = window
    pendingReview = effect
    reviewing = true
    monitor = NSEvent.addGlobalMonitorForEvents(matching: [
      .leftMouseDown, .rightMouseDown, .otherMouseDown, .keyDown, .scrollWheel, .flagsChanged,
    ]) { [weak self] _ in
      Task { @MainActor in
        if self?.epoch == g { self?.pause("Manual intervention. Review cancelled.") }
      }
    }
    guard monitor != nil else { throw Failure.message("Cannot monitor takeover.") }
    window.center()
    window.orderFrontRegardless()
    status = "Review one effect. External input cancels approval."
    timer = Task { [weak self] in
      try? await Task.sleep(for: .seconds(15))
      if !Task.isCancelled, self?.epoch == g { self?.pause("Approval expired. Observe again.") }
    }
  }
  func pause(_ reason: String) {
    cancel()
    status = reason
  }
  private func events(_ e: Effect, _ p: Process) throws -> [CGEvent] {
    let invalid = Failure.message("Destination or input changed. Nothing posted.")
    switch e.move.kind {
    case "click":
      guard let point = e.point.flatMap(e.surface.desktop),
        let down = CGEvent(
          mouseEventSource: nil, mouseType: .leftMouseDown, mouseCursorPosition: point,
          mouseButton: .left),
        let up = CGEvent(
          mouseEventSource: nil, mouseType: .leftMouseUp, mouseCursorPosition: point,
          mouseButton: .left)
      else { throw invalid }
      return [down, up]
    case "scroll":
      guard let point = e.point.flatMap(e.surface.desktop), let n = e.move.lines,
        (1...4).contains(abs(n)),
        let wheel = CGEvent(
          scrollWheelEvent2Source: nil, units: .line, wheelCount: 1, wheel1: Int32(-n), wheel2: 0,
          wheel3: 0)
      else { throw invalid }
      wheel.location = point
      return [wheel]
    case "type":
      guard let was = e.field, let current = field(p, e.surface), CFEqual(was, current),
        e.move.text == boundPhrase, !boundPhrase.isEmpty, run?.writes.contains(e.index) == false,
        let down = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: true),
        let up = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: false)
      else { throw invalid }
      let units = Array(boundPhrase.utf16)
      for event in [down, up] {
        event.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
      }
      return [down, up]
    default: throw invalid
    }
  }
  private func confirm(_ e: Effect, _ p: Process, _ g: UUID, _ lab: Lab) {
    guard reviewing, epoch == g, pendingReview?.id == e.id, !lab.busy else { return }
    pendingReview = nil
    panel?.orderOut(nil)
    let t = UUID()
    lab.ticket = t
    lab.busy = true
    Task {
      defer {
        if epoch == g { cancel() }
        if lab.ticket == t { lab.busy = false }
        reload()
      }
      do {
        let (_, fresh) = try await snapshot(p)
        guard epoch == g, t == lab.ticket else { return }
        guard fresh == e.surface, destination(p), selected == e.index else {
          throw Failure.message("Pixels, focus or frame changed. Observe again.")
        }
        let inputs = try events(e, p)
        let journal = Journal(try Vault())
        guard let budget = run else { return }
        let receipt = Receipt(
          session: budget.id, kind: e.move.kind, window: e.index, remaining: budget.remaining - 1,
          calls: budget.calls, tokens: budget.tokens, expires: budget.expires)
        try journal.transition(e.id, to: .pending, receipt: receipt)
        guard destination(p), epoch == g, run?.canSend == true,
          ContinuousClock.now - e.created < .seconds(15),
          !seen.contains(key(e)),
          NSEvent.modifierFlags.intersection([.command, .control, .option, .shift]).isEmpty
        else {
          try journal.transition(e.id, to: .cancelled)
          throw Failure.message("Stale approval or held modifier. No input.")
        }
        if let monitor {
          NSEvent.removeMonitor(monitor)
          self.monitor = nil
        }
        timer?.cancel()
        lastEffect = e
        seen.insert(key(e))
        run?.sent += 1
        if e.move.kind == "type" { run?.writes.insert(e.index) }
        for event in inputs {
          event.flags = []
          event.postToPid(p.processIdentifier)
        }
        try journal.transition(e.id, to: .sent)
        status = "Posted once. Verify the actual outcome."
        try await Task.sleep(for: .milliseconds(550))
        let (image, observed) = try await snapshot(p)
        guard epoch == g, t == lab.ticket else { return }
        after = image
        status =
          (fresh == observed ? "No visible change." : "Pixels changed.")
          + " Verify the expected effect before continuing."
      } catch { if epoch == g { status = error.localizedDescription } }
    }
  }
}
struct ReviewBudget {
  let id = UUID()
  let maximum: Int, expires: Date
  var decisions = 0, sent = 0, writes = Set<Int>()
  var tokens = 96000, calls = 60
  var remaining: Int { maximum - sent }
  var canSend: Bool {
    remaining > 0 && tokens >= 0 && calls >= 0 && Date() < expires && decisions <= maximum * 2
  }
  var available: Bool { canSend && decisions < maximum * 2 }
}
extension NSWorkspace {
  fileprivate var sessionIsActiveForPip: Bool {
    guard let info = CGSessionCopyCurrentDictionary() as? [String: Any] else { return false }
    return (info["CGSSessionScreenIsLocked"] as? Bool) != true
      && (info[kCGSessionOnConsoleKey as String] as? Bool) == true
  }
}
