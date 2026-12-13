// swift-tools-version: 6.0
import PackageDescription
let package = Package(
    name: "Pip",
    platforms: [.macOS(.v15)],
    targets: [
        .target(name: "Engine"),
        .executableTarget(name: "PipSurface"),
        .executableTarget(name: "Pip", dependencies: ["Engine"]),
        .testTarget(name: "EngineTests", dependencies: ["Engine", "Pip"])
    ],
    swiftLanguageModes: [.v5]
)
