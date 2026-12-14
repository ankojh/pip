// Clipboard preparation, restoration and cancellation for paste.
//
// `type_text` uses direct Unicode keyboard events for ordinary text. Large or
// multiline text may use paste, which temporarily replaces the user's clipboard.
// This coordinator snapshots the clipboard, writes the approved text, schedules a
// bounded restore, and restores immediately on Stop/Take Over. If the user changed
// the clipboard in the meantime we leave their newer content alone.
//
// Clipboard content is never logged, traced or persisted. Only a coarse outcome
// (`restored`, `left_user_clipboard`, `cleared`, `none`) is exposed for audit.

import Foundation

#if canImport(AppKit)
import AppKit
#endif

public enum ClipboardRestoreOutcome: String, Codable, CaseIterable, Sendable {
    case none
    case restored
    case leftUserClipboard = "left_user_clipboard"
    case cleared
    case failed
}

public struct PasteboardItemSnapshot: Equatable, Sendable {
    public let values: [String: Data]

    public init(values: [String: Data]) {
        self.values = values
    }
}

public struct PasteboardSnapshot: Equatable, Sendable {
    public let changeCount: Int
    public let items: [PasteboardItemSnapshot]

    public init(changeCount: Int, items: [PasteboardItemSnapshot]) {
        self.changeCount = changeCount
        self.items = items
    }
}

public protocol PasteboardAccess: AnyObject {
    func currentChangeCount() -> Int
    func snapshot() -> PasteboardSnapshot?
    func writeText(_ text: String) -> Bool
    func restore(_ snapshot: PasteboardSnapshot) -> Bool
    func clearContents() -> Bool
}

public final class ClipboardCoordinator: AdditionalCutoffCleanup {
    private struct Pending {
        let snapshot: PasteboardSnapshot
        let changeCountAfterWrite: Int
        var scheduledRestore: DispatchWorkItem?
    }

    private let lock = NSLock()
    private let pasteboard: PasteboardAccess
    private let queue: DispatchQueue
    private var pending: Pending?
    private var lastOutcome: ClipboardRestoreOutcome = .none

    /// Bounded pause before restoring so the target app can service the paste. Stop
    /// never waits for this delay; it restores immediately.
    public var restoreDelayMS: Int

    public init(
        pasteboard: PasteboardAccess,
        restoreDelayMS: Int = 250,
        queueLabel: String = "pip.actuator.clipboard"
    ) {
        self.pasteboard = pasteboard
        self.restoreDelayMS = max(0, restoreDelayMS)
        self.queue = DispatchQueue(label: queueLabel, qos: .utility)
    }

    public var isPastePending: Bool {
        lock.lock()
        defer { lock.unlock() }
        return pending != nil
    }

    public var restoreOutcome: ClipboardRestoreOutcome {
        lock.lock()
        defer { lock.unlock() }
        return lastOutcome
    }

    /// Snapshot, write and mark a pending restore. Returns false when the pasteboard
    /// could not be read or written; the caller then refuses the paste without posting
    /// a shortcut.
    public func beginPaste(text: String) -> Bool {
        guard !text.isEmpty else { return false }

        // A previous paste may still be waiting for its restore; make it whole before
        // taking a new snapshot so we never snapshot our own transient text.
        restoreNowIfNeeded()

        guard let snapshot = pasteboard.snapshot() else { return false }
        guard pasteboard.writeText(text) else { return false }
        let writtenCount = pasteboard.currentChangeCount()

        lock.lock()
        pending = Pending(
            snapshot: snapshot,
            changeCountAfterWrite: writtenCount,
            scheduledRestore: nil
        )
        lastOutcome = .none
        lock.unlock()
        return true
    }

    /// Schedule the normal restore after a successful paste shortcut post.
    public func completeAfterPaste() {
        let work = DispatchWorkItem { [weak self] in
            self?.restoreNow()
        }
        lock.lock()
        guard var current = pending else {
            lock.unlock()
            return
        }
        current.scheduledRestore?.cancel()
        current.scheduledRestore = work
        pending = current
        let delay = restoreDelayMS
        lock.unlock()
        queue.asyncAfter(deadline: .now() + .milliseconds(delay), execute: work)
    }

    /// Stop/Take Over path. Cancels any scheduled work and restores synchronously.
    public func cancelAndRestoreNow() {
        restoreNow()
    }

    /// `AdditionalCutoffCleanup` conformance. Bounded first-order work: cancel a work
    /// item and restore one clipboard snapshot.
    public func performAdditionalCutoffCleanup(atMS: Int) {
        restoreNow()
    }

    // MARK: Restore

    private func restoreNowIfNeeded() {
        lock.lock()
        let hasPending = pending != nil
        lock.unlock()
        if hasPending {
            restoreNow()
        }
    }

    private func restoreNow() {
        lock.lock()
        guard let current = pending else {
            lock.unlock()
            return
        }
        pending = nil
        lock.unlock()

        current.scheduledRestore?.cancel()

        if pasteboard.currentChangeCount() != current.changeCountAfterWrite {
            lock.lock()
            lastOutcome = .leftUserClipboard
            lock.unlock()
            return
        }
        if pasteboard.restore(current.snapshot) {
            lock.lock()
            lastOutcome = .restored
            lock.unlock()
        } else if pasteboard.clearContents() {
            // Never leave Pip's transient text behind when the snapshot cannot be
            // restored.
            lock.lock()
            lastOutcome = .cleared
            lock.unlock()
        } else {
            lock.lock()
            lastOutcome = .failed
            lock.unlock()
        }
    }
}

// MARK: - System pasteboard

#if canImport(AppKit)
public final class SystemPasteboardAccess: PasteboardAccess {
    private let pasteboard: NSPasteboard

    public init(pasteboard: NSPasteboard = .general) {
        self.pasteboard = pasteboard
    }

    public func currentChangeCount() -> Int {
        pasteboard.changeCount
    }

    public func snapshot() -> PasteboardSnapshot? {
        let changeCount = pasteboard.changeCount
        guard let items = pasteboard.pasteboardItems else {
            return PasteboardSnapshot(changeCount: changeCount, items: [])
        }
        var snapshots: [PasteboardItemSnapshot] = []
        snapshots.reserveCapacity(items.count)
        for item in items {
            var values: [String: Data] = [:]
            for type in item.types {
                if let data = item.data(forType: type) {
                    values[type.rawValue] = data
                }
            }
            snapshots.append(PasteboardItemSnapshot(values: values))
        }
        return PasteboardSnapshot(changeCount: changeCount, items: snapshots)
    }

    public func writeText(_ text: String) -> Bool {
        pasteboard.clearContents()
        return pasteboard.setString(text, forType: .string)
    }

    public func restore(_ snapshot: PasteboardSnapshot) -> Bool {
        pasteboard.clearContents()
        guard !snapshot.items.isEmpty else { return true }
        let items: [NSPasteboardItem] = snapshot.items.map { stored in
            let item = NSPasteboardItem()
            for (type, data) in stored.values {
                item.setData(data, forType: NSPasteboard.PasteboardType(rawValue: type))
            }
            return item
        }
        return pasteboard.writeObjects(items)
    }

    public func clearContents() -> Bool {
        pasteboard.clearContents()
        return true
    }
}
#else
public final class SystemPasteboardAccess: PasteboardAccess {
    public init() {}
    public func currentChangeCount() -> Int { 0 }
    public func snapshot() -> PasteboardSnapshot? { nil }
    public func writeText(_ text: String) -> Bool { false }
    public func restore(_ snapshot: PasteboardSnapshot) -> Bool { false }
    public func clearContents() -> Bool { false }
}
#endif
