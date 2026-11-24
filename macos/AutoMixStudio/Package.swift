// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "AutoMixStudio",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(
            name: "AutoMixCore",
            targets: ["AutoMixCore"]
        ),
        .executable(
            name: "AutoMixStudio",
            targets: ["AutoMixStudio"]
        ),
        .executable(
            name: "AutoMixAnalyzer",
            targets: ["AutoMixAnalyzer"]
        ),
    ],
    targets: [
        .target(
            name: "AutoMixCore",
            path: "Sources/AutoMixCore"
        ),
        .executableTarget(
            name: "AutoMixStudio",
            dependencies: ["AutoMixCore"],
            path: "Sources/AutoMixStudio"
        ),
        .executableTarget(
            name: "AutoMixAnalyzer",
            dependencies: ["AutoMixCore"],
            path: "Sources/AutoMixAnalyzer"
        ),
        .testTarget(
            name: "AutoMixStudioTests",
            dependencies: ["AutoMixCore"],
            path: "Tests/AutoMixStudioTests"
        ),
    ],
    swiftLanguageModes: [.v5]
)
