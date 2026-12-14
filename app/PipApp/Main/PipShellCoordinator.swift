// AppKit host for the M1·1 SwiftUI shell.
//
// This file owns only the macOS window/event plumbing: one non-activating floating
// panel, a local key monitor that feeds the keyboard ladder, panel resizing per depth,
// and the read-only replay practice path selected by `PIP_REPLAY_FIXTURE`.
//
// It does not post input, request permissions, capture the screen or call a model.
// Effects requested by the reducer are recorded here; the ones that need a real
// native implementation are explicitly deferred to their owning milestone.

import AppKit
import Dispatch
import Foundation
import PipShell
import SwiftUI

@MainActor
public final class PipShellCoordinator: NSObject, NSWindowDelegate {
    public let store: PipShellStore
    public let panelController: PipFloatingBarController
    private var keyMonitor: Any?

    public override init() {
        let store = PipShellStore()
        self.store = store
        self.panelController = PipFloatingBarController()
        super.init()
        panelController.panel.delegate = self
        store.effectHandler = { [weak self] effects in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.handle(effects)
            }
        }
    }

    public func start() {
        panelController.animatesDodges = !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        panelController.install(content: PipShellRootView(store: store).pipThemeProvider())
        panelController.show()
        resizePanel(for: .l0)
        installKeyMonitor()
        loadPracticeReplayIfRequested()
    }

    public func stop() {
        if let keyMonitor {
            NSEvent.removeMonitor(keyMonitor)
            self.keyMonitor = nil
        }
        panelController.hide()
    }

    /// Route one shell action through the reducer, then honor its effects. SwiftUI
    /// controls call the store directly; the store's effect handler reaches the same
    /// AppKit path, so keyboard and click actions behave identically.
    public func send(_ action: PipShellAction) {
        store.send(action)
    }

    /// Called by the future dispatch gate (M3·2) before a click whose target
    /// rectangle is known. Moves the bar when it overlaps and returns the decision so
    /// the trace can record a clean dodge or a best-effort position.
    @discardableResult
    public func prepareForTarget(_ targetFrame: CGRect) -> PipBarDodgeDecision {
        panelController.prepare(forTarget: targetFrame)
    }

    // MARK: Effects

    private func handle(_ effect: PipShellEffect) {
        switch effect {
        case .beginGoalEditing:
            panelController.beginGoalEditing()

        case .endGoalEditing(let restoreTargetFocus):
            let result = panelController.endGoalEditing(
                restoreTargetFocus: restoreTargetFocus
            )
            if restoreTargetFocus, case .skipped(let reason) = result {
                store.send(.notice("Target focus was not restored: \(reason)"))
            }

        case .resizePanel(let depth):
            resizePanel(for: depth)
            if depth == .l0 {
                panelController.endDeliberateUIFocus()
            } else {
                panelController.beginDeliberateUIFocus()
            }

        case .fitPanelToContent:
            // Only L0 is content-sized; L1/L2/L3 keep their explicit panel sizes.
            guard store.state.depth == .l0 else { return }
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard self.store.state.depth == .l0 else { return }
                    self.panelController.fitToContent()
                }
            }

        case .focusApprovalCard:
            // Make the consequence prompt keyboard-accessible. This is a deliberate
            // Pip focus only; it never activates the target app or posts input.
            panelController.beginDeliberateUIFocus()

        case .holdDispatch, .resumeDispatchWithFreshObservation, .stepOnce, .cancelInFlight:
            // M1 has no engine/actuator bound. These are recorded UI requests; the
            // dispatch gate is M2·1 and the native stop/cancel boundary is M3·2.
            break

        case .releaseHeldInput:
            // M1 holds no mouse buttons or modifiers. Stop/Take Over still give up
            // Pip's deliberate key status so the next key event is not captured by a
            // lingering panel. M3·2 owns the measured native release path; this effect
            // must never be claimed as implemented.
            panelController.endDeliberateUIFocus()

        case .dispatchApproved, .denyDispatch:
            // M2·1 owns the prepare_dispatch round trip. The L0 card has already
            // minted and locally bound the ApprovalGrant; nothing is posted here.
            break

        case .returnToIdle:
            resizePanel(for: .l0)
        }
    }

    // MARK: Panel sizing

    private func resizePanel(for depth: PipDepth) {
        if depth == .l0 {
            panelController.fitToContent()
            return
        }
        let size: CGSize
        switch depth {
        case .l0:
            size = CGSize(width: 444, height: 56)
        case .l1:
            size = CGSize(width: 380, height: 420)
        case .l2:
            size = CGSize(width: 720, height: 660)
        case .l3:
            size = CGSize(width: 470, height: 620)
        }
        panelController.panel.setContentSize(size)
        panelController.recenter(contentSize: size)
    }

    // MARK: Keyboard

    private func installKeyMonitor() {
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard let self else { return event }
            let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
            let chord = PipKeyChord(
                key: event.charactersIgnoringModifiers ?? "",
                command: flags.contains(.command),
                shift: flags.contains(.shift),
                option: flags.contains(.option),
                control: flags.contains(.control),
                keyCode: event.keyCode
            )
            if chord.command, chord.key == "q" {
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        NSApp.terminate(nil)
                    }
                }
                return nil
            }
            guard let shortcut = PipShortcutRouter.shortcut(for: chord) else {
                return event
            }
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    self.send(.shortcut(shortcut))
                }
            }
            return nil
        }
    }

    // MARK: Practice replay

    /// Optional no-permission practice path: set `PIP_REPLAY_FIXTURE` to the M0·3
    /// golden (or another fixture) before launch. Read-only; never captures or
    /// dispatches.
    private func loadPracticeReplayIfRequested() {
        guard let path = ProcessInfo.processInfo.environment["PIP_REPLAY_FIXTURE"] else {
            return
        }
        do {
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            let fixture = try ReplayFeedAdapter.decode(data)
            let snapshot = try ReplayFeedAdapter.snapshot(from: fixture)
            send(.applyReplay(snapshot))
        } catch {
            send(.notice("Replay fixture could not be loaded: \(error)"))
        }
    }

    // MARK: NSWindowDelegate

    public func windowDidMove(_ notification: Notification) {
        panelController.rememberDrag()
    }

    /// L1/L2 dismiss on an outside click expressed as losing key status. Clicking
    /// another application resigns Pip's key window; Esc is handled by the router.
    /// Target-app focus is never restored by this dismissal.
    public func windowDidResignKey(_ notification: Notification) {
        guard store.state.depth != .l0 else { return }
        send(.open(.l0))
    }
}

/// Manual launch entry point. `MainActor.assumeIsolated` is safe here: the process is
/// on the main thread and `NSApplication.run()` owns it until termination.
public enum PipAppMain {
    public static func run() -> Never {
        MainActor.assumeIsolated { () -> Never in
            let application = NSApplication.shared
            let delegate = PipAppDelegate()
            application.delegate = delegate
            _ = application.setActivationPolicy(.accessory)
            withExtendedLifetime(delegate) {
                application.run()
            }
            exit(0)
        }
    }
}

@MainActor
final class PipAppDelegate: NSObject, NSApplicationDelegate {
    private var coordinator: PipShellCoordinator?

    func applicationDidFinishLaunching(_ notification: Notification) {
        let coordinator = PipShellCoordinator()
        self.coordinator = coordinator
        coordinator.start()
    }

    func applicationWillTerminate(_ notification: Notification) {
        coordinator?.stop()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }
}
