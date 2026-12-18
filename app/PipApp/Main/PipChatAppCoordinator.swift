// Pip v2 · Chat·5 app entrypoint coordinator.
//
// The new default launch path for Pip.app: a standard macOS application that
// opens straight into the Agentic Chat window, starts the loopback chat daemon
// (`python -m pip_chat.daemon`) and wires the Deep Workbenches launcher through
// `PipCompositionRoot`'s frozen L4 registries.
//
// Zero computer-use permissions on launch: this coordinator never reads
// `compositionRoot.nativeRuntime` (which is lazy), so `ScreenCapturePipeline`,
// `HIDActuator`, `TakeoverEventTap` and the permission registries are never
// constructed — and no Screen Recording / Accessibility / Input Monitoring
// prompt can fire. The retired computer-use shell (`PipShellCoordinator`) stays
// in the target but is never started.

import AppKit
import Combine
import Foundation
import PipShell

// MARK: - Entry point

public enum PipChatAppMain {
    public static func run() -> Never {
        MainActor.assumeIsolated { () -> Never in
            let application = NSApplication.shared
            let delegate = PipChatAppDelegate()
            application.delegate = delegate
            _ = application.setActivationPolicy(.regular)
            withExtendedLifetime(delegate) {
                application.run()
            }
            exit(0)
        }
    }
}

// MARK: - Delegate

@MainActor
public final class PipChatAppDelegate: NSObject, NSApplicationDelegate {
    public let store: PipChatStore
    public let engineManager: PipChatEngineManager
    public let compositionRoot: PipCompositionRoot
    public private(set) var chatWindowController: PipChatWindowController?

    private var statusSink: AnyCancellable?
    /// SIGTERM / SIGINT → `NSApp.terminate`, so the chat engine is stopped
    /// through `applicationWillTerminate` instead of being orphaned.
    private var terminationSignals: PipTerminationSignalForwarder?

    public override init() {
        self.store = PipChatStore()
        self.engineManager = PipChatEngineManager()
        // Composes only the frozen L4 workbench registries; the native computer-use
        // runtime stays lazy and is never built on this path.
        self.compositionRoot = PipCompositionRoot()
        super.init()
    }

    public func applicationDidFinishLaunching(_ notification: Notification) {
        PipAppMenuBuilder.installMainMenu(target: self)
        terminationSignals = PipTerminationSignalForwarder { _ in
            NSApp.terminate(nil)
        }

        let controller = PipChatWindowController(
            store: store,
            onRestartEngine: { [weak self] in
                self?.engineManager.restart()
            },
            onOpenWorkbench: { [weak self] tab in
                self?.openWorkbench(tab: tab, from: .programmatic)
            },
            l4TabRegistry: compositionRoot.l4TabRegistry
        )
        chatWindowController = controller
        controller.presentChat()

        statusSink = engineManager.$status
            .receive(on: DispatchQueue.main)
            .sink { [weak self] status in
                self?.handleEngineStatus(status)
            }

        engineManager.start()
    }

    public func applicationShouldHandleReopen(
        _ sender: NSApplication,
        hasVisibleWindows flag: Bool
    ) -> Bool {
        chatWindowController?.presentChat()
        return true
    }

    public func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        // Pip keeps running so the menu bar stays available; reopening from the
        // Dock brings the chat window back.
        false
    }

    public func applicationWillTerminate(_ notification: Notification) {
        engineManager.stop()
        // Stops the workbench window and (only if it was ever built) the retired
        // native runtime; never constructs it on the way out.
        compositionRoot.stop()
    }

    // MARK: - Engine status wiring

    private func handleEngineStatus(_ status: PipChatEngineStatus) {
        switch status {
        case .starting:
            store.attachTransport(nil)
            store.markEngineStarting()
        case .ready(let ready):
            guard let baseURL = ready.apiBaseURL else {
                store.markEngineFailed("chat daemon readiness payload has no loopback URL")
                return
            }
            let client = PipChatHTTPClient(
                baseURL: baseURL,
                token: ready.token,
                apiKeyProvider: { [weak store] in
                    store?.apiKeyIfRemoteEnabled()
                }
            )
            let labsClient = PipLabsAPIClient(sharing: client)
            store.attachTransport(client)
            store.attachLabsTransport(labsClient)
            Task { await store.bootstrap() }
        case .failed(let detail):
            store.markEngineFailed(detail)
        case .idle, .stopped:
            store.markEngineStopped()
        }
    }

    // MARK: - Deep Workbenches launcher

    @discardableResult
    public func openWorkbench(
        tab: L4WorkbenchTab,
        from source: L4WorkbenchOpenSource
    ) -> L4WorkbenchShellOutcome {
        let alreadyOpen = store.activeLabsTab != nil
        chatWindowController?.presentChat()
        store.openLabs(tab)
        if alreadyOpen {
            return .selected(tab: tab)
        }
        return .opened(
            tab: tab,
            source: source,
            preserved: L4L0L2Snapshot(ladder: PipKeyboardLadder())
        )
    }
}
