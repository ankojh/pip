// AppKit host for the SwiftUI shell, menu bar status item, live VLM engine
// daemon, and end-to-end ScreenCaptureKit → IPC → PreDispatchGate → HID loop.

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
    public let engineManager: PipEngineProcessManager
    public private(set) var liveSession: PipLiveSessionController!
    public private(set) var statusBarController: PipStatusBarController?
    private var keyMonitor: Any?

    public override init() {
        let initialState = PipShellState(
            activeProfileName: "Local VLM",
            activeModelName: "connecting…",
            mode: .step,
            availableExecutionModes: [.observe, .step, .auto],
            sideToolsEnabled: true
        )
        let store = PipShellStore(state: initialState)
        let panelController = PipFloatingBarController()
        let compositionRoot = PipCompositionRoot(
            captureExclusionRegistry: panelController.exclusionRegistry
        )
        let engineManager = PipEngineProcessManager()

        self.store = store
        self.panelController = panelController
        self.compositionRoot = compositionRoot
        self.engineManager = engineManager
        super.init()

        self.liveSession = PipLiveSessionController(
            store: store,
            compositionRoot: compositionRoot,
            engineManager: engineManager,
            prepareForTarget: { [weak self] rect in
                _ = self?.prepareForTarget(rect)
            },
            encodePNG: { image in
                NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])
            },
            frontmostAppInfo: {
                let app = NSWorkspace.shared.frontmostApplication
                return (name: app?.localizedName, bundleId: app?.bundleIdentifier)
            }
        )

        panelController.panel.delegate = self

        store.onOpenSideTools = { [weak self] in
            MainActor.assumeIsolated {
                _ = self?.openSideTools(tab: .agent, from: .programmatic)
            }
        }

        store.effectHandler = { [weak self] effects in
            MainActor.assumeIsolated {
                guard let self else { return }
                for effect in effects {
                    self.handle(effect)
                }
            }
        }

        store.onAction = { [weak self] action, previous, current in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.handleStateTransition(action: action, previous: previous, current: current)
            }
        }

        engineManager.onStatusChange = { [weak self] engineStatus in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.handleEngineStatus(engineStatus)
            }
        }
    }

    public func start() {
        panelController.animatesDodges = !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        panelController.install(content: PipShellRootView(store: store).pipThemeProvider())
        panelController.show()
        resizePanel(for: .l0)
        installKeyMonitor()
        statusBarController = PipStatusBarController(
            coordinator: self,
            engineManager: engineManager
        )
        compositionRoot.start()

        if loadPracticeReplayIfRequested() {
            return
        }
        engineManager.start()
    }

    public func stop() {
        liveSession.pauseOrCancel()
        if let keyMonitor {
            NSEvent.removeMonitor(keyMonitor)
            self.keyMonitor = nil
        }
        engineManager.stop()
        compositionRoot.stop()
        panelController.hide()
    }

    public func send(_ action: PipShellAction) {
        if case .shortcut(.openSideTools) = action {
            openSideTools(from: .keyboardShortcut)
            return
        }
        store.send(action)
    }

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

    @discardableResult
    public func prepareForTarget(_ targetFrame: CGRect) -> PipBarDodgeDecision {
        panelController.prepare(forTarget: targetFrame)
    }

    // MARK: - Engine status

    private func handleEngineStatus(_ status: PipEngineStatus) {
        statusBarController?.refreshIcon()
        switch status {
        case .starting:
            if store.state.phase == .idle {
                store.send(.setProfile(name: "Local VLM", model: "starting…"))
            }
        case .ready(let model, let models, _):
            store.send(.setAvailableModels(models))
            if store.state.phase == .idle {
                store.send(.setProfile(name: "Local VLM", model: model))
                store.send(.dismissNotice)
            }
        case .failed(let message):
            store.send(.notice("Engine unavailable: \(message)"))
        case .idle, .stopped:
            break
        }
    }

    // MARK: - Live state transitions

    private func handleStateTransition(
        action: PipShellAction,
        previous: PipShellState,
        current: PipShellState
    ) {
        statusBarController?.refreshIcon()
        switch action {
        case .start:
            if previous.phase == .idle && current.phase == .running {
                liveSession.beginNewRun()
            }
        case .stepOnce:
            if current.phase == .running {
                liveSession.runOneStep()
            }
        case .resume:
            if previous.phase == .paused && current.phase == .running {
                liveSession.resumeRun()
            }
        case .pause, .takeOver, .stop:
            liveSession.pauseOrCancel()
        case .deny, .dismissApproval:
            liveSession.denyPendingApproval()
        default:
            break
        }
    }

    // MARK: - Effects

    private func handle(_ effect: PipShellEffect) {
        switch effect {
        case .beginGoalEditing:
            panelController.beginGoalEditing()

        case .endGoalEditing(let restoreTargetFocus):
            let result = panelController.endGoalEditing(
                restoreTargetFocus: restoreTargetFocus
            )
            if restoreTargetFocus, case .skipped = result {
                // Silent skip if target app vanished or Pip was already frontmost.
            }

        case .resizePanel(let depth):
            resizePanel(for: depth)
            if depth == .l0 {
                panelController.endDeliberateUIFocus()
            } else {
                panelController.beginDeliberateUIFocus()
            }

        case .fitPanelToContent:
            guard store.state.depth == .l0 else { return }
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard self.store.state.depth == .l0 else { return }
                    self.panelController.fitToContent()
                }
            }

        case .focusApprovalCard:
            panelController.beginDeliberateUIFocus()

        case .holdDispatch:
            compositionRoot.nativeRuntime.holdDispatch()

        case .resumeDispatchWithFreshObservation:
            _ = compositionRoot.nativeRuntime.resumeWithFreshObservation()

        case .stepOnce:
            _ = compositionRoot.nativeRuntime.stepOnce()

        case .releaseHeldInput:
            compositionRoot.nativeRuntime.releaseHeldInput()
            panelController.endDeliberateUIFocus()

        case .cancelInFlight:
            compositionRoot.nativeRuntime.emergencyStop(reason: .userStop)
            liveSession.pauseOrCancel()

        case .dispatchApproved(let grant):
            _ = compositionRoot.dispatchApproved(grant)
            liveSession.executeApprovedGrant(grant)

        case .denyDispatch:
            compositionRoot.denyPendingDispatch()
            liveSession.denyPendingApproval()

        case .returnToIdle:
            liveSession.pauseOrCancel()
            resizePanel(for: .l0)
        }
    }

    // MARK: - Panel sizing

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

    // MARK: - Keyboard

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

    // MARK: - Practice replay

    @discardableResult
    private func loadPracticeReplayIfRequested() -> Bool {
        guard let path = ProcessInfo.processInfo.environment["PIP_REPLAY_FIXTURE"],
              !path.isEmpty else {
            return false
        }
        do {
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            let fixture = try ReplayFeedAdapter.decode(data)
            let snapshot = try ReplayFeedAdapter.snapshot(from: fixture)
            send(.applyReplay(snapshot))
            return true
        } catch {
            send(.notice("Replay fixture could not be loaded: \(error)"))
            return false
        }
    }

    // MARK: - NSWindowDelegate

    public func windowDidMove(_ notification: Notification) {
        panelController.rememberDrag()
    }

    // L1/L2 dismiss on an outside click.
    public func windowDidResignKey(_ notification: Notification) {
        guard store.state.depth != .l0 else { return }
        send(.open(.l0))
    }
}

/// Manual launch entry point. Uses `.regular` activation policy so Pip appears in
/// the Dock AND Menu Bar while keeping the floating operator bar non-activating.
public enum PipAppMain {
    public static func run() -> Never {
        MainActor.assumeIsolated { () -> Never in
            let application = NSApplication.shared
            let delegate = PipAppDelegate()
            application.delegate = delegate
            _ = application.setActivationPolicy(.regular)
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
        installMainMenu()
        let coordinator = PipShellCoordinator()
        self.coordinator = coordinator
        coordinator.start()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        coordinator?.panelController.show()
        coordinator?.send(.requestGoalEditing)
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        coordinator?.stop()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    private func installMainMenu() {
        let mainMenu = NSMenu()

        let appMenuItem = NSMenuItem()
        let appMenu = NSMenu(title: "Pip")
        appMenu.addItem(
            withTitle: "About Pip",
            action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)),
            keyEquivalent: ""
        )
        appMenu.addItem(.separator())
        appMenu.addItem(
            withTitle: "Show Operator Bar",
            action: #selector(showOperatorBar),
            keyEquivalent: ""
        )
        appMenu.addItem(
            withTitle: "Open Side Tools (L4)",
            action: #selector(openSideTools),
            keyEquivalent: "L"
        )
        appMenu.addItem(.separator())
        appMenu.addItem(
            withTitle: "Quit Pip",
            action: #selector(NSApplication.terminate(_:)),
            keyEquivalent: "q"
        )
        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        // Standard Edit menu so Cut/Copy/Paste/Select All work in SwiftUI TextFields.
        let editMenuItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)

        NSApp.mainMenu = mainMenu
    }

    @objc private func showOperatorBar() {
        coordinator?.panelController.show()
        coordinator?.send(.requestGoalEditing)
    }

    @objc private func openSideTools() {
        _ = coordinator?.openSideTools(tab: .agent, from: .programmatic)
    }
}

// MARK: - Menu Bar Status Item

@MainActor
public final class PipStatusBarController: NSObject, NSMenuDelegate {
    private let statusItem: NSStatusItem
    private weak var coordinator: PipShellCoordinator?
    private let engineManager: PipEngineProcessManager
    private let menu = NSMenu()

    public init(
        coordinator: PipShellCoordinator,
        engineManager: PipEngineProcessManager
    ) {
        self.coordinator = coordinator
        self.engineManager = engineManager
        self.statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        super.init()
        configureButton()
        menu.delegate = self
        statusItem.menu = menu
        refreshIcon()
    }

    public func refreshIcon() {
        guard let button = statusItem.button else { return }
        let symbolName: String
        if let phase = coordinator?.store.state.phase {
            switch phase {
            case .running:
                symbolName = "record.circle.fill"
            case .approvalRequired:
                symbolName = "exclamationmark.circle.fill"
            case .paused:
                symbolName = "pause.circle"
            default:
                symbolName = engineManager.status.isReady ? "scope" : "circle.dotted"
            }
        } else {
            symbolName = "scope"
        }
        let image = NSImage(systemSymbolName: symbolName, accessibilityDescription: "Pip")
        image?.isTemplate = true
        button.image = image
        button.toolTip = "Pip — \(engineManager.status.shortLabel)"
    }

    private func configureButton() {
        guard let button = statusItem.button else { return }
        button.imagePosition = .imageOnly
    }

    // MARK: - NSMenuDelegate

    public func menuNeedsUpdate(_ menu: NSMenu) {
        rebuildMenu()
    }

    private func rebuildMenu() {
        menu.removeAllItems()
        guard let coordinator else { return }
        let state = coordinator.store.state

        // 1. Engine & model status header
        let statusHeader = NSMenuItem(title: engineManager.status.shortLabel, action: nil, keyEquivalent: "")
        statusHeader.isEnabled = false
        menu.addItem(statusHeader)

        let phaseLine = NSMenuItem(
            title: "Operator: \(state.statusVerb) (\(state.mode.displayName) mode)",
            action: nil,
            keyEquivalent: ""
        )
        phaseLine.isEnabled = false
        menu.addItem(phaseLine)
        menu.addItem(.separator())

        // 2. Bar visibility & depth navigation
        let isVisible = coordinator.panelController.panel.isVisible
        let toggleBar = NSMenuItem(
            title: isVisible ? "Hide Operator Bar" : "Show Operator Bar",
            action: #selector(toggleOperatorBar),
            keyEquivalent: ""
        )
        toggleBar.target = self
        menu.addItem(toggleBar)

        let focusGoal = NSMenuItem(
            title: "Focus Goal Input",
            action: #selector(focusGoalInput),
            keyEquivalent: ""
        )
        focusGoal.target = self
        menu.addItem(focusGoal)

        let l1Item = NSMenuItem(title: "Quick Controls (L1)", action: #selector(openL1), keyEquivalent: ",")
        l1Item.target = self
        menu.addItem(l1Item)

        let l2Item = NSMenuItem(title: "Step & Run Drawer (L2)", action: #selector(openL2), keyEquivalent: "i")
        l2Item.target = self
        menu.addItem(l2Item)

        let l3Item = NSMenuItem(title: "Stage Tuning (L3)", action: #selector(openL3), keyEquivalent: "I")
        l3Item.keyEquivalentModifierMask = [.command, .shift]
        l3Item.target = self
        menu.addItem(l3Item)

        // Side Tools (L4) submenu
        let sideToolsParent = NSMenuItem(title: "Side Tools (L4)", action: nil, keyEquivalent: "")
        let sideToolsMenu = NSMenu()
        for tab in L4WorkbenchTab.allCases {
            let tabItem = NSMenuItem(
                title: tab.title,
                action: #selector(openSideToolsTab(_:)),
                keyEquivalent: ""
            )
            tabItem.representedObject = tab.rawValue
            tabItem.target = self
            sideToolsMenu.addItem(tabItem)
        }
        sideToolsParent.submenu = sideToolsMenu
        menu.addItem(sideToolsParent)
        menu.addItem(.separator())

        // 3. Execution Mode submenu
        let modeParent = NSMenuItem(title: "Mode: \(state.mode.displayName)", action: nil, keyEquivalent: "")
        let modeMenu = NSMenu()
        for mode in PipExecutionMode.allCases {
            let item = NSMenuItem(
                title: "\(mode.displayName) — \(mode.detail)",
                action: #selector(selectMode(_:)),
                keyEquivalent: ""
            )
            item.representedObject = mode.rawValue
            item.state = (state.mode == mode) ? .on : .off
            item.target = self
            modeMenu.addItem(item)
        }
        modeParent.submenu = modeMenu
        menu.addItem(modeParent)

        // 4. Local VLM Model submenu
        let models = state.availableModels.isEmpty
            ? [state.activeModelName]
            : state.availableModels
        let modelParent = NSMenuItem(
            title: "Model: \(state.activeModelName)",
            action: nil,
            keyEquivalent: ""
        )
        let modelMenu = NSMenu()
        for model in models {
            let item = NSMenuItem(
                title: model,
                action: #selector(selectModel(_:)),
                keyEquivalent: ""
            )
            item.representedObject = model
            item.state = (model == state.activeModelName) ? .on : .off
            item.target = self
            modelMenu.addItem(item)
        }
        modelParent.submenu = modelMenu
        menu.addItem(modelParent)
        menu.addItem(.separator())

        // 5. macOS Permissions submenu (live status + click to request / open System Settings)
        let permParent = NSMenuItem(title: "Permissions", action: nil, keyEquivalent: "")
        let permMenu = NSMenu()
        let runtime = coordinator.compositionRoot.nativeRuntime
        let screenStatus = runtime.screenRecordingPermission.refresh()
        let actPerms = runtime.permissions.refresh()

        let screenOK = screenStatus == .authorized
        let screenItem = NSMenuItem(
            title: "\(screenOK ? "✓" : "✗") Screen Recording (\(screenOK ? "Granted" : "Required — Click to Open Settings"))",
            action: #selector(requestScreenRecording),
            keyEquivalent: ""
        )
        screenItem.target = self
        permMenu.addItem(screenItem)

        let axOK = actPerms.accessibility == .granted
        let axItem = NSMenuItem(
            title: "\(axOK ? "✓" : "✗") Accessibility (\(axOK ? "Granted" : "Required for Clicking/Typing"))",
            action: #selector(requestAccessibility),
            keyEquivalent: ""
        )
        axItem.target = self
        permMenu.addItem(axItem)

        let imOK = actPerms.inputMonitoringListen == .granted
        let imItem = NSMenuItem(
            title: "\(imOK ? "✓" : "✗") Input Monitoring (\(imOK ? "Granted" : "Required for Instant Take Over"))",
            action: #selector(requestInputMonitoring),
            keyEquivalent: ""
        )
        imItem.target = self
        permMenu.addItem(imItem)

        permParent.submenu = permMenu
        menu.addItem(permParent)

        // 6. Engine & Quit
        let restartItem = NSMenuItem(
            title: "Restart VLM Engine",
            action: #selector(restartEngine),
            keyEquivalent: ""
        )
        restartItem.target = self
        menu.addItem(restartItem)

        menu.addItem(.separator())
        let quitItem = NSMenuItem(title: "Quit Pip", action: #selector(quitApp), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)
    }

    // MARK: - Actions

    @objc private func toggleOperatorBar() {
        guard let coordinator else { return }
        if coordinator.panelController.panel.isVisible {
            coordinator.panelController.hide()
        } else {
            coordinator.panelController.show()
        }
    }

    @objc private func focusGoalInput() {
        guard let coordinator else { return }
        coordinator.panelController.show()
        coordinator.send(.requestGoalEditing)
    }

    @objc private func openL1() {
        guard let coordinator else { return }
        coordinator.panelController.show()
        coordinator.send(.open(.l1))
    }

    @objc private func openL2() {
        guard let coordinator else { return }
        coordinator.panelController.show()
        coordinator.send(.open(.l2))
    }

    @objc private func openL3() {
        guard let coordinator else { return }
        coordinator.panelController.show()
        coordinator.send(.open(.l3))
    }

    @objc private func openSideToolsTab(_ sender: NSMenuItem) {
        guard let coordinator,
              let raw = sender.representedObject as? String,
              let tab = L4WorkbenchTab(rawValue: raw) else { return }
        _ = coordinator.openSideTools(tab: tab, from: .programmatic)
    }

    @objc private func selectMode(_ sender: NSMenuItem) {
        guard let coordinator,
              let raw = sender.representedObject as? String,
              let mode = PipExecutionMode(rawValue: raw) else { return }
        coordinator.send(.setMode(mode))
    }

    @objc private func selectModel(_ sender: NSMenuItem) {
        guard let coordinator,
              let model = sender.representedObject as? String else { return }
        coordinator.send(.setProfile(name: "Local VLM", model: model))
    }

    @objc private func requestScreenRecording() {
        openPrivacyPane("Privacy_ScreenCapture")
    }

    @objc private func requestAccessibility() {
        openPrivacyPane("Privacy_Accessibility")
    }

    @objc private func requestInputMonitoring() {
        coordinator?.compositionRoot.nativeRuntime.tap.start()
        openPrivacyPane("Privacy_ListenEvent")
    }

    @objc private func restartEngine() {
        let model = coordinator?.store.state.activeModelName
        let override = (model == nil || model == "unloaded") ? nil : model
        engineManager.restart(modelOverride: override)
    }

    @objc private func quitApp() {
        NSApp.terminate(nil)
    }

    private func openPrivacyPane(_ anchor: String) {
        if let url = URL(
            string: "x-apple.systempreferences:com.apple.preference.security?\(anchor)"
        ) {
            NSWorkspace.shared.open(url)
        }
    }
}
