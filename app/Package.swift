// swift-tools-version: 5.9
// Pip macOS shell scaffold. M0.1 freezes the Schema v1 contracts and the private
// IPC message catalogue; native capture and actuation arrive in M3.

import PackageDescription

let package = Package(
    name: "PipApp",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "PipSchema", targets: ["PipSchema"]),
        .executable(name: "PipApp", targets: ["PipApp"]),
    ],
    targets: [
        .target(
            name: "PipSchema",
            path: "PipApp/Schemas"
        ),
        .executableTarget(
            name: "PipApp",
            dependencies: ["PipSchema"],
            path: "PipApp/Main"
        ),
        .testTarget(
            name: "PipSchemaTests",
            dependencies: ["PipSchema"],
            path: "Tests/PipSchemaTests"
        ),
    ]
)
