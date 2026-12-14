// swift-tools-version: 5.9
// SwiftPM composition for the macOS shell. M1·1 owns `app/Package.swift` after the
// explicit M0·1 handoff.
//
// PipSchema stays byte-for-byte the frozen Schema v1 target consumed by
// tests/swift/test_swift_parity.py. PipShell is the M1·1 UI/IPC library (Theme,
// Windows, L0Bar, L1Popover, L2Drawer, IPCClient). Main holds only the executable
// entry point and its AppKit host.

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
    ]
)
