// AppKit host for the SwiftUI shell and the shipped composition root.
//
// This file owns the macOS window/event plumbing: one non-activating floating panel,
// a local key monitor that feeds the keyboard ladder, panel resizing per depth, the
// explicit Side Tools presenter, and the read-only replay practice path selected by
// `PIP_REPLAY_FIXTURE`. The M3 native operator stack and the L4 workbench registries
// live in `PipCompositionRoot`; effects from the reducer route into that root.
//
// Nothing here prompts for a macOS permission or opens Side Tools during normal
// computer use. Stop/Take Over, hold, approval and release effects reach the real
// native safety latch/actuator/runtime in `PipCompositionRoot`.

import AppKit
import Dispatch
import Foundation
import PipShell
import SwiftUI

@MainActor
public final class PipShellCoordinator: NSObject, NSWindowDelegate {
    public let store: PipShellStore
    public let panelController: PipFloatingBarController
    public let compositionRoot: PipCompositionRoot
    private var keyMonitor: Any?

    public override init() {
        let store = PipShellStore()
        let panelController = PipFloatingBarController()
        let compositionRoot = PipCompositionRoot(
            captureExclusionRegistry: panelController.exclusionRegistry
        )
        self.store = store
        self.panelController = panelController
        self.compositionRoot = compositionRoot
        super.init()
        panelController.panel.delegate = self
        store.effectHandler = { [weak self] effects in
            MainActor.assumeIsolated {
                guard let self else { return }
                // The reducer emits an ordered effect list; apply it in order.
                for effect in effects {
                    self.handle(effect)
                }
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
        compositionRoot.start()
    }

    public func stop() {
        if let keyMonitor {
            NSEvent.removeMonitor(keyMonitor)
            self.keyMonitor = nil
        }
        compositionRoot.stop()
        panelController.hide()
    }

    /// Route one shell action through the reducer, then honor its effects. SwiftUI
    /// controls call the store directly; the store's effect handler reaches the same
    /// AppKit path, so keyboard and click actions behave identically. The explicit
    /// Side-Tools shortcut is handled here before the M1 ladder sees it so it never
    /// mutates operator depth and never opens automatically.
    public func send(_ action: PipShellAction) {
        if case .shortcut(.openSideTools) = action {
            openSideTools(from: .keyboardShortcut)
            return
        }
        store.send(action)
    }

    /// Explicit Side-Tools presenter hook. The shell preserves the L0–L2 snapshot
    /// taken at open; normal computer use never calls this method on its own.
    @discardableResult
    public func openSideTools(
        tab: L4WorkbenchTab = .agent,
        from source: L4WorkbenchOpenSource = .programmatic
    ) -> L4WorkbenchShellOutcome {
        let ladder = PipKeyboardLadder(
            depth: store.state.depth,
            selectedStepId: store.state.selectedStepId,
            isPaused: store.state.isPaused
        )
        return compositionRoot.openSideTools(tab: tab, from: source, ladder: ladder)
    }

    @discardableResult
    public func closeSideTools() -> L4WorkbenchShellOutcome {
        let ladder = PipKeyboardLadder(
            depth: store.state.depth,
            selectedStepId: store.state.selectedStepId,
            isPaused: store.state.isPaused
        )
        return compositionRoot.closeSideTools(ladder: ladder)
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

        case .holdDispatch:
            compositionRoot.nativeRuntime.holdDispatch()

        case .resumeDispatchWithFreshObservation:
            _ = compositionRoot.nativeRuntime.resumeWithFreshObservation()

        case .stepOnce:
            _ = compositionRoot.nativeRuntime.stepOnce()

        case .releaseHeldInput:
            // Stop/Take Over and direct release requests latch the native cutoff and
            // post any held-input cleanup through the safety controller.
            compositionRoot.nativeRuntime.releaseHeldInput()
            panelController.endDeliberateUIFocus()

        case .cancelInFlight:
            compositionRoot.nativeRuntime.emergencyStop(reason: .userStop)

        case .dispatchApproved(let grant):
            // The L0 card minted an explicit single-dispatch ApprovalGrant; route it
            // into the composition root while the native gate rechecks every field.
            _ = compositionRoot.dispatchApproved(grant)

        case .denyDispatch:
            compositionRoot.denyPendingDispatch()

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
