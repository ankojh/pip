import Foundation
import PipSchema

// Pip's macOS executable entry point (Chat·5 cutover).
//
// `--verify-goldens <schemas/v1/goldens>` keeps the M0·1 contract check available in
// the same binary: it decodes every committed Schema v1 fixture through
// `GoldenCatalog.verify` and exits without starting a UI. Launching with no arguments
// starts the Agentic Chat app: a standard macOS window, the loopback chat daemon
// (`python -m pip_chat.daemon`) and the frozen L4 workbench registries — with zero
// computer-use permissions. The retired floating shell and its native M3 operator
// stack stay dormant; `PipCompositionRoot.nativeRuntime` is lazy and is never read
// on this path. `--print` reports the scaffold/version without a window, which is
// useful on a headless build host.

private func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("PipApp: \(message)\n".utf8))
    exit(1)
}

let arguments = Array(CommandLine.arguments.dropFirst())

if let flagIndex = arguments.firstIndex(of: "--verify-goldens") {
    guard flagIndex + 1 < arguments.count else {
        fail("--verify-goldens requires a fixture directory")
    }
    let directory = URL(fileURLWithPath: arguments[flagIndex + 1])
    do {
        let count = try GoldenCatalog.verify(directory: directory)
        print("verified \(count) golden fixtures at schema \(SchemaV1.version)")
        exit(0)
    } catch {
        fail("golden verification failed: \(error)")
    }
}

if arguments.contains("--help") || arguments.contains("-h") {
    print(
        """
        PipApp \(SchemaV1.version)
        usage:
          PipApp                              start the Agentic Chat app
          PipApp --verify-goldens <dir>       decode every Schema v1 golden fixture
          PipApp --print                      print build information and exit

        environment:
          PIP_CHAT_DB=<path>                  chat SQLite database (default: ~/Library/Application Support/Pip/chat.db)
          PIP_REPO_ROOT=<path>                repository root used to find .venv/bin/python
          PIP_PYTHON=<path>                   Python interpreter for the chat daemon
          PIP_CHAT_BASE_URL=<url>             provider endpoint seeded on a first launch only
        """
    )
    exit(0)
}

if arguments.contains("--print") {
    print("PipApp \(SchemaV1.version)")
    print("Agentic Chat app: standard macOS window, conversation sidebar, streaming transcript, collapsible Inspector (Reasoning / Tools / Settings / Deep Labs)")
    print("loopback-only chat daemon (python -m pip_chat.daemon) with per-launch token; zero computer-use permissions on launch")
    print("composition root: frozen L4 workbenches; native M3 operator stack stays lazy and unbuilt on the chat path")
    print("Schema v1 goldens verified via --verify-goldens")
    exit(0)
}

PipChatAppMain.run()
