// Stable content digests for approval fingerprints and IPC evidence.
//
// CryptoKit SHA-256 is used for every fingerprint; callers never invent ad-hoc
// hashes. The functions are kept in one place so the L0 approval card, the IPC
// client and tests compute identical lowercase hex.

import CryptoKit
import Foundation

public enum PipDigest {
    /// Lowercase 64-character SHA-256 hex.
    public static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", Int($0)) }.joined()
    }

    public static func sha256Hex(_ text: String) -> String {
        sha256Hex(Data(text.utf8))
    }

    /// Canonical newline-joined representation. Components are hashed verbatim; the
    /// separator makes `("a", "bc")` and `("ab", "c")` distinct.
    public static func sha256Hex(_ components: [String]) -> String {
        sha256Hex(components.joined(separator: "\n"))
    }
}
