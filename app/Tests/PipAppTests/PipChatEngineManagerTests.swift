// Pip v2 · Chat·3 engine manager tests.
//
// Exercises the pure readiness-line parser and the typed status surface of
// `PipChatEngineManager`. No Python process is spawned and no socket is opened;
// every payload is an invented fixture.

import Foundation
import PipShell
import XCTest

final class PipChatEngineManagerTests: XCTestCase {
    func testParsesReadyLine() {
        let line = """
        PIP_CHAT_READY {"port": 51234, "token": "tok-abc", "db_path": "/tmp/chat.db", "base_url": "http://127.0.0.1:11434/v1", "model": "gemma:12b", "models": ["gemma:12b", "llama3:8b"]}
        """
        let ready = PipChatEngineManager.parseReadyLine(line)
        XCTAssertNotNil(ready)
        XCTAssertEqual(ready?.port, 51234)
        XCTAssertEqual(ready?.token, "tok-abc")
        XCTAssertEqual(ready?.dbPath, "/tmp/chat.db")
        XCTAssertEqual(ready?.baseURL, "http://127.0.0.1:11434/v1")
        XCTAssertEqual(ready?.model, "gemma:12b")
        XCTAssertEqual(ready?.models, ["gemma:12b", "llama3:8b"])
        XCTAssertEqual(ready?.apiBaseURL?.absoluteString, "http://127.0.0.1:51234")
    }

    func testParsesReadyLineWithEmptyModels() {
        let line = """
        PIP_CHAT_READY {"port": 40001, "token": "t", "db_path": "/tmp/x.db", "base_url": "", "model": "", "models": []}
        """
        let ready = PipChatEngineManager.parseReadyLine(line)
        XCTAssertEqual(ready?.port, 40001)
        XCTAssertEqual(ready?.models, [])
        XCTAssertEqual(ready?.model, "")
    }

    func testRejectsNonReadyLines() {
        XCTAssertNil(PipChatEngineManager.parseReadyLine("PIP_ENGINE_READY {\"socket\":\"x\"}"))
        XCTAssertNil(PipChatEngineManager.parseReadyLine("PIP_CHAT_READY not-json"))
        XCTAssertNil(PipChatEngineManager.parseReadyLine("random stdout noise"))
        XCTAssertNil(PipChatEngineManager.parseReadyLine(""))
    }

    func testRejectsReadyLineMissingRequiredFields() {
        XCTAssertNil(PipChatEngineManager.parseReadyLine("PIP_CHAT_READY {\"port\": 1}"))
    }

    func testDaemonArgumentsSeedBaseURLOnFirstLaunchOnly() {
        // First launch (no chat.db yet): the bundle's `chat_base_url` seeds the
        // provider endpoint.
        XCTAssertEqual(
            PipChatEngineManager.daemonArguments(
                databasePath: "/tmp/pip-chat-fixture.db",
                baseURL: "http://127.0.0.1:11434/v1",
                databaseExists: false
            ),
            [
                "-u", "-m", "pip_chat.daemon",
                "--db", "/tmp/pip-chat-fixture.db",
                "--base-url", "http://127.0.0.1:11434/v1",
            ]
        )

        // Database already present: the persisted Settings value wins, so no
        // `--base-url` override is passed and a user's endpoint survives restarts.
        XCTAssertEqual(
            PipChatEngineManager.daemonArguments(
                databasePath: "/tmp/pip-chat-fixture.db",
                baseURL: "http://127.0.0.1:11434/v1",
                databaseExists: true
            ),
            ["-u", "-m", "pip_chat.daemon", "--db", "/tmp/pip-chat-fixture.db"]
        )
    }

    func testDaemonArgumentsTellTheEngineWhichAppToWatch() {
        XCTAssertEqual(
            PipChatEngineManager.daemonArguments(
                databasePath: "/tmp/x.db",
                baseURL: nil,
                databaseExists: true,
                parentPID: 4242
            ),
            ["-u", "-m", "pip_chat.daemon", "--db", "/tmp/x.db", "--parent-pid", "4242"]
        )
        // Never pass launchd/init or a nonsense pid.
        for bogus: Int32 in [0, 1, -5] {
            XCTAssertFalse(
                PipChatEngineManager.daemonArguments(
                    databasePath: "/tmp/x.db",
                    baseURL: nil,
                    databaseExists: true,
                    parentPID: bogus
                ).contains("--parent-pid")
            )
        }
    }

    func testTerminationSignalsAreForwardedInsteadOfKillingTheProcess() {
        let received = expectation(description: "signal forwarded")
        var seen: [Int32] = []
        // SIGUSR2 stands in for SIGTERM so the test process is never at risk.
        let forwarder = PipTerminationSignalForwarder(signals: [SIGUSR2]) { number in
            seen.append(number)
            received.fulfill()
        }
        kill(getpid(), SIGUSR2)  // process-directed, like a real SIGTERM
        wait(for: [received], timeout: 5)
        XCTAssertEqual(seen, [SIGUSR2])
        withExtendedLifetime(forwarder) {}
        signal(SIGUSR2, SIG_DFL)
    }

    func testDaemonArgumentsIgnoreMissingOrEmptyBaseURL() {
        let expected = ["-u", "-m", "pip_chat.daemon", "--db", "/tmp/x.db"]
        XCTAssertEqual(
            PipChatEngineManager.daemonArguments(
                databasePath: "/tmp/x.db",
                baseURL: nil,
                databaseExists: false
            ),
            expected
        )
        XCTAssertEqual(
            PipChatEngineManager.daemonArguments(
                databasePath: "/tmp/x.db",
                baseURL: "",
                databaseExists: false
            ),
            expected
        )
    }

    func testStatusLabels() {
        XCTAssertEqual(PipChatEngineStatus.idle.shortLabel, "Engine: Idle")
        XCTAssertEqual(PipChatEngineStatus.starting.shortLabel, "Engine: Starting chat daemon…")
        XCTAssertEqual(PipChatEngineStatus.stopped.shortLabel, "Engine: Stopped")
        XCTAssertEqual(PipChatEngineStatus.failed("boom").shortLabel, "Engine: Error (boom)")

        let ready = PipChatEngineReady(
            port: 1,
            token: "t",
            dbPath: "/tmp/x.db",
            baseURL: "",
            model: "gemma:12b",
            models: ["gemma:12b"]
        )
        XCTAssertEqual(PipChatEngineStatus.ready(ready).shortLabel, "Engine: Ready · gemma:12b")
        XCTAssertEqual(PipChatEngineStatus.ready(ready).isReady, true)
        XCTAssertEqual(PipChatEngineStatus.failed("x").isReady, false)
        XCTAssertEqual(PipChatEngineStatus.ready(ready).ready, ready)
        XCTAssertNil(PipChatEngineStatus.idle.ready)
    }
}
