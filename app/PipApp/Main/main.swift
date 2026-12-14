import Foundation
import PipSchema

// Minimal macOS shell scaffold. It renders no UI yet: M0.1 ships the shared Schema
// v1 contracts and a verification entry point for the committed goldens.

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
        PipApp schema scaffold \(SchemaV1.version)
        usage: PipApp [--verify-goldens <schemas/v1/goldens>]
        """
    )
    exit(0)
}

print("PipApp schema scaffold \(SchemaV1.version)")
print("12 frozen IPC message types; no capture or actuation is bound in M0.1")
print("run with --verify-goldens <schemas/v1/goldens> to decode every fixture")
