// Single-owner actuator handles (PLAN §10 modes).
//
// A handle is a capability, not a boolean: only `ExecutionModeGuard` can issue one,
// and only for `step` / `boundedAutonomy`. `observe`, `predict` and L4 side tools
// receive `nil`, so their code paths cannot hold or pass an actuator handle even by
// accident. Switching into a non-actuating mode revokes every outstanding handle.

import Foundation
import os

/// Opaque capability returned to an execution path that may post native input.
///
/// The initializer is internal and unused outside `ExecutionModeGuard`; a forged
/// value is still rejected because the guard only accepts tokens it issued for the
/// current mode, session and generation.
public struct ActuatorHandle: Equatable, Sendable {
    public let token: UUID
    public let mode: ActuatorExecutionMode
    public let sessionId: String
    public let generation: Int
    public let issuedAtMS: Int

    init(
        token: UUID,
        mode: ActuatorExecutionMode,
        sessionId: String,
        generation: Int,
        issuedAtMS: Int
    ) {
        self.token = token
        self.mode = mode
        self.sessionId = sessionId
        self.generation = generation
        self.issuedAtMS = issuedAtMS
    }
}

public final class ExecutionModeGuard {
    private struct State {
        var mode: ActuatorExecutionMode = .observe
        var sessionId: String?
        var generation: Int = 0
        var issued: [UUID: ActuatorHandle] = [:]
    }

    private let lock = OSAllocatedUnfairLock(uncheckedState: State())
    private let clock: () -> Int

    public init(clock: @escaping () -> Int = ExecutionModeGuard.monotonicMS) {
        self.clock = clock
    }

    public static func monotonicMS() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }

    public var currentMode: ActuatorExecutionMode {
        lock.withLockUnchecked { $0.mode }
    }

    /// Change the live mode. Any transition away from an actuating mode revokes all
    /// outstanding handles immediately and synchronously.
    public func setMode(_ mode: ActuatorExecutionMode) {
        lock.withLockUnchecked { state in
            state.mode = mode
            if !mode.mayPostNativeInput {
                state.issued.removeAll(keepingCapacity: false)
            }
        }
    }

    /// Binds a new live session/generation. A new binding revokes old handles so a
    /// late callback from the previous run can never dispatch.
    public func bindSession(sessionId: String, generation: Int) {
        lock.withLockUnchecked { state in
            if state.sessionId != sessionId || state.generation != generation {
                state.issued.removeAll(keepingCapacity: false)
            }
            state.sessionId = sessionId
            state.generation = generation
        }
    }

    /// Issue a handle for the current mode/session/generation, or `nil` when this
    /// mode may never post native input.
    public func issueHandle(
        for mode: ActuatorExecutionMode,
        sessionId: String,
        generation: Int
    ) -> ActuatorHandle? {
        guard mode.mayPostNativeInput else { return nil }
        return lock.withLockUnchecked { state in
            guard state.mode == mode,
                  state.sessionId == sessionId,
                  state.generation == generation else {
                return nil
            }
            let handle = ActuatorHandle(
                token: UUID(),
                mode: mode,
                sessionId: sessionId,
                generation: generation,
                issuedAtMS: clock()
            )
            state.issued[handle.token] = handle
            return handle
        }
    }

    /// True only when the handle was issued by this guard for the current mode,
    /// session and generation and has not been revoked.
    public func validate(
        _ handle: ActuatorHandle,
        sessionId: String,
        generation: Int
    ) -> Bool {
        guard handle.mode.mayPostNativeInput else { return false }
        return lock.withLockUnchecked { state in
            guard state.mode == handle.mode,
                  state.mode.mayPostNativeInput,
                  state.sessionId == sessionId,
                  state.generation == generation,
                  handle.sessionId == sessionId,
                  handle.generation == generation,
                  let stored = state.issued[handle.token] else {
                return false
            }
            return stored == handle
        }
    }

    public func revokeAll() {
        lock.withLockUnchecked { $0.issued.removeAll(keepingCapacity: false) }
    }

    public func revoke(_ handle: ActuatorHandle) {
        lock.withLockUnchecked { $0.issued.removeValue(forKey: handle.token) }
    }
}
