// swift-tools-version: 5.9
// SwiftPM composition for the macOS shell and native M3 capture/actuation layers.
//
// PipSchema stays byte-for-byte the frozen Schema v1 target consumed by
// tests/swift/test_swift_parity.py. PipShell contains the UI/IPC/L3/Capture/Actuator/
// Safety/Permissions library sources. Main holds only the executable entry point
// and its AppKit host.

import PackageDescription

let package = Package(
    name: "PipApp",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "PipSchema", targets: ["PipSchema"]),
        .library(name: "PipShell", targets: ["PipShell"]),
        .executable(name: "PipApp", targets: ["PipApp"]),
    ],
    targets: [
        .target(
            name: "PipSchema",
            path: "PipApp/Schemas"
        ),
        .target(
            name: "PipShell",
            dependencies: ["PipSchema"],
            path: "PipApp",
            exclude: ["Schemas", "Main"]
        ),
        .executableTarget(
            name: "PipApp",
            dependencies: ["PipSchema", "PipShell"],
            path: "PipApp/Main"
        ),
        .testTarget(
            name: "PipSchemaTests",
            dependencies: ["PipSchema"],
            path: "Tests/PipSchemaTests"
        ),
        .testTarget(
            name: "PipAppTests",
            dependencies: ["PipSchema", "PipShell"],
            path: "Tests/PipAppTests"
        ),
        .testTarget(
            name: "CaptureTests",
            dependencies: ["PipSchema", "PipShell"],
            path: "Tests/CaptureTests",
            resources: [.copy("Fixtures")]
        ),
        .testTarget(
            name: "ActuatorTests",
            dependencies: ["PipSchema", "PipShell"],
            path: "Tests/ActuatorTests"
        ),
        .testTarget(
            name: "NativeIntegrationTests",
            dependencies: ["PipSchema", "PipShell"],
            path: "Tests/NativeIntegrationTests"
        ),
    ]
)
