import ApplicationServices
import CryptoKit
import Engine
import ScreenCaptureKit
import SwiftUI

struct DesktopView: View {
  @EnvironmentObject var lab: Lab
  @State private var windows = [SCWindow]()
  @State private var chosen: CGWindowID?
  @State private var frozen: Screen?
  @State private var surface: Surface?
  @State private var selection: CGPoint?
  @State private var captured = Date()
  @State private var mask = true
  @State private var ax = false
  @State private var role = ""
  @State private var structure = ""
  @State private var rehearsal = false
  @State private var guidance = false
  @State private var marker: CGPoint?
  var body: some View {
    VStack(alignment: .leading, spacing: 16) {
      Picker("Desktop", selection: $rehearsal) {
        Text("Read-only observation").tag(false)
        Text("Reviewed practice").tag(true)
      }.pickerStyle(.segmented).disabled(lab.busy).onChange(of: rehearsal) { lab.stop() }
      if rehearsal {
        RehearsalView(rehearsal: lab.rehearsal)
      } else {
        Text("Observe a window").font(.largeTitle.bold())
        Text(
          "Capture one disposable window on request. The snapshot stays in memory unless you save it. This view cannot send input."
        )
        HStack {
          Button("List windows…") { list() }.disabled(lab.busy)
          Picker("Window", selection: $chosen) {
            Text("Select a window").tag(nil as CGWindowID?)
            ForEach(windows, id: \.windowID) { w in
              Text(
                "\(w.owningApplication?.applicationName ?? "App") · \(w.title ?? String(w.windowID))"
              ).tag(Optional(w.windowID))
            }
          }
          Button("Capture once") { capture() }.disabled(chosen == nil || lab.busy)
        }
        HStack {
          Toggle("Mask top 15%", isOn: $mask)
          Toggle("Read visible button names and positions", isOn: $ax)
          Toggle("Guide me", isOn: $guidance).disabled(lab.busy)
          Text(role).foregroundStyle(.secondary)
        }
        if let frozen, let surface {
          HStack {
            CanvasView(screen: frozen, selection: $selection, target: guidance ? marker : nil)
            if guidance {
              GuideView(screen: frozen, capture: { capture(refresh: true) }, target: $marker)
            }
          }
          if !structure.isEmpty {
            ChannelComparison(screen: frozen, structure: structure).id(frozen.id)
          }
          HStack {
            Text("Historical capture · \(captured.formatted())")
            if let p = selection.flatMap({ surface.desktop($0) }) {
              Text("Display point \(p.x,specifier:"%.1f"), \(p.y,specifier:"%.1f")")
            }
            Spacer()
            Button("Inspect copy") {
              lab.stop()
              lab.screen = frozen
              lab.goal = ""
              lab.baseline = nil
              lab.trials = []
              lab.pixel = nil
              lab.processed = false
              lab.space = .inspect
              lab.note = "Enter a goal for the frozen copy."
            }
          }
        } else {
          ContentUnavailableView(
            "No capture", systemImage: "macwindow",
            description: Text("Pip’s own windows are excluded."))
        }
      }
    }.padding(24)
      .onChange(of: chosen) {
        lab.stop()
        clear()
      }.onChange(of: mask) {
        lab.stop()
        clear()
      }.onChange(of: ax) {
        lab.stop()
        clear()
      }
  }
  func clear() {
    marker = nil
    frozen = nil
    surface = nil
    structure = ""
    role = ""
    selection = nil
  }
  func list() {
    clear()
    guard CGPreflightScreenCaptureAccess() || CGRequestScreenCaptureAccess() else {
      lab.note = "Screen recording unavailable. You can still open a local image."
      return
    }
    Task {
      do {
        windows = try await SCShareableContent.excludingDesktopWindows(
          true, onScreenWindowsOnly: true
        ).windows.filter {
          $0.owningApplication != nil && $0.owningApplication?.processID != getpid()
            && $0.windowLayer == 0 && $0.frame.width > 80 && $0.frame.height > 80
        }
      } catch { lab.note = error.localizedDescription }
    }
  }
  func capture(refresh: Bool = false) {
    if !refresh { clear() }
    selection = nil
    marker = nil
    guard let w = windows.first(where: { $0.windowID == chosen }), let owner = w.owningApplication
    else { return }
    let t = UUID()
    let redact = mask
    let wantAX = ax
    lab.ticket = t
    lab.busy = true
    Task {
      defer { if lab.ticket == t { lab.busy = false } }
      do {
        guard CGPreflightScreenCaptureAccess() else {
          throw Failure.message("Capture permission needed.")
        }
        let f = SCContentFilter(desktopIndependentWindow: w)
        let c = SCStreamConfiguration()
        c.width = Int(w.frame.width * CGFloat(f.pointPixelScale))
        c.height = Int(w.frame.height * CGFloat(f.pointPixelScale))
        guard c.width * c.height <= 32_000_000 else { throw Failure.message("Window too large.") }
        c.showsCursor = false
        c.ignoreShadowsSingleWindow = true
        let start = Date()
        let raw = try await SCScreenshotManager.captureImage(contentFilter: f, configuration: c)
        let fresh = try await SCShareableContent.excludingDesktopWindows(
          true, onScreenWindowsOnly: true)
        guard lab.ticket == t, chosen == w.windowID, redact == mask, ax == wantAX,
          CGPreflightScreenCaptureAccess(),
          fresh.windows.contains(where: {
            $0.windowID == w.windowID && $0.frame == w.frame
              && $0.owningApplication?.processID == owner.processID
          }),
          let ctx = CGContext(
            data: nil, width: raw.width, height: raw.height, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { throw Failure.message("Stale observation. List windows again.") }
        ctx.draw(raw, in: CGRect(x: 0, y: 0, width: raw.width, height: raw.height))
        if redact {
          ctx.setFillColor(CGColor(gray: 0, alpha: 1))
          ctx.fill(
            CGRect(
              x: 0, y: CGFloat(raw.height) * 0.85, width: CGFloat(raw.width),
              height: CGFloat(raw.height) * 0.15))
        }
        guard let img = ctx.makeImage(), let bytes = ctx.data?.assumingMemoryBound(to: UInt32.self),
          stride(from: 0, to: raw.width * raw.height, by: 37).contains(where: {
            bytes[$0] != bytes[raw.width * raw.height / 2]
              && (!redact || $0 / raw.width < raw.height * 84 / 100)
          })
        else { throw Failure.message("Blank capture.") }
        let shot = Screen(img)
        surface = Surface(
          window: w.windowID, frame: w.frame, pixels: shot.size,
          fingerprint: Data(SHA256.hash(data: shot.png)))
        frozen = shot
        structure = ""
        role = ""
        captured = Date()
        if wantAX {
          if let buttons = Structure.buttons(pid: owner.processID, frame: w.frame, redact: redact),
            Date().timeIntervalSince(start) < 1
          {
            structure = buttons
            role = "Matched structure"
          } else {
            role = "Unavailable, stale or ambiguous"
          }
        }
        lab.note = "Recorded a single window. Live input remains off."
      } catch { if lab.ticket == t { lab.note = error.localizedDescription } }
    }
  }
}
