// OS Keychain secret storage for opt-in remote provider API keys (M4·1).
//
// Remote providers are disabled by default. When a user explicitly configures
// one, the API key is stored and read exclusively through the Security
// framework generic-password Keychain APIs (`SecItemAdd`, `SecItemCopyMatching`,
// `SecItemDelete`). Keys are never written to plaintext files, preferences,
// traces or output logs; only a secret reference name crosses the Python engine
// boundary. Screen-derived role payloads remain tagged `untrustedScreen`; this
// helper owns credentials only. Every method returns or throws without logging
// the secret value.

import Foundation
#if canImport(Security)
import Security
#endif

public enum KeychainSecretStoreError: Error, Equatable, CustomStringConvertible {
    case unsupportedPlatform
    case emptySecret
    case invalidStoredSecretData
    case unhandledStatus(Int32)

    public var description: String {
        switch self {
        case .unsupportedPlatform:
            return "OS Keychain secret storage is unavailable on this platform"
        case .emptySecret:
            return "a remote API key must not be empty"
        case .invalidStoredSecretData:
            return "stored Keychain data is not valid UTF-8 text"
        case .unhandledStatus(let status):
            return "OS Keychain returned status \(status)"
        }
    }
}

public final class KeychainSecretStore {
    public static let defaultService = "ai.pip.remote-credentials"

    public let service: String

    public init(service: String = KeychainSecretStore.defaultService) {
        self.service = service
    }

    /// Store (or replace) one provider API key under its account reference.
    public func storeSecret(_ secret: String, account: String) throws {
        guard !secret.isEmpty else {
            throw KeychainSecretStoreError.emptySecret
        }
        guard !account.isEmpty else {
            throw KeychainSecretStoreError.emptySecret
        }
        #if canImport(Security)
        try deleteSecret(account: account)
        guard let data = secret.data(using: .utf8) else {
            throw KeychainSecretStoreError.invalidStoredSecretData
        }
        let attributes: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecValueData as String: data,
            kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        ]
        let status = SecItemAdd(attributes as CFDictionary, nil)
        guard status == errSecSuccess else {
            throw KeychainSecretStoreError.unhandledStatus(status)
        }
        #else
        throw KeychainSecretStoreError.unsupportedPlatform
        #endif
    }

    /// Read one provider API key, or nil when the Keychain has no such entry.
    public func readSecret(account: String) throws -> String? {
        #if canImport(Security)
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne
        ]
        var result: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &result)
        if status == errSecItemNotFound {
            return nil
        }
        guard status == errSecSuccess else {
            throw KeychainSecretStoreError.unhandledStatus(status)
        }
        guard let data = result as? Data,
              let secret = String(data: data, encoding: .utf8) else {
            throw KeychainSecretStoreError.invalidStoredSecretData
        }
        return secret
        #else
        throw KeychainSecretStoreError.unsupportedPlatform
        #endif
    }

    /// Remove one provider API key; removing a missing entry succeeds.
    public func deleteSecret(account: String) throws {
        #if canImport(Security)
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account
        ]
        let status = SecItemDelete(query as CFDictionary)
        if status == errSecSuccess || status == errSecItemNotFound {
            return
        }
        throw KeychainSecretStoreError.unhandledStatus(status)
        #else
        throw KeychainSecretStoreError.unsupportedPlatform
        #endif
    }

    /// Whether an entry exists, without exposing its value to callers/UI.
    public func hasSecret(account: String) throws -> Bool {
        try readSecret(account: account) != nil
    }
}
