import Foundation
import PipSchema

// Pip's macOS executable entry point.
//
// `--verify-goldens <schemas/v1/goldens>` keeps the M0·1 contract check available in
// the same binary: it decodes every committed Schema v1 fixture through
// `GoldenCatalog.verify` and exits without starting a UI. Launching with no arguments
// starts the floating shell and its shipped `PipCompositionRoot` (L4 workbenches and
// the fail-closed M3 native operator stack). `--print` reports the scaffold/version
// without a window, which is useful on a headless build host.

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
          PipApp                              start the floating L0–L2 shell
          PipApp --verify-goldens <dir>       decode every Schema v1 golden fixture
          PipApp --print                      print build information and exit

        environment:
          PIP_REPLAY_FIXTURE=<path>           load a read-only M0·3 replay fixture
        """
    )
    exit(0)
}

if arguments.contains("--print") {
    print("PipApp shell \(SchemaV1.version)")
    print("L0 minimal bar, L1 quick controls, L2 step drawer; L4 Side Tools opens only on explicit action")
    print("composition root: frozen L4 workbenches and fail-closed M3 native operator stack")
    print("12 frozen IPC message types; Schema v1 goldens verified via --verify-goldens")
    exit(0)
}

PipAppMain.run()
