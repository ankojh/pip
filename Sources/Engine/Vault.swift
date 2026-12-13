import Foundation
import SQLite3

/// Single-owner store. Never use a model-provided path or a SQL fragment.
public final class Vault {
  private var db: OpaquePointer?
  public init(_ file: URL? = nil) throws {
    let url =
      file
      ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
      .appendingPathComponent("Pip/lab.sqlite")
    try FileManager.default.createDirectory(
      at: url.deletingLastPathComponent(), withIntermediateDirectories: true,
      attributes: [.posixPermissions: 0o700])
    guard sqlite3_open(url.path, &db) == SQLITE_OK else {
      throw Failure.message("Cannot open local history.")
    }
    sqlite3_busy_timeout(db, 1500)
    try exec(
      "PRAGMA secure_delete=ON; PRAGMA synchronous=FULL; CREATE TABLE IF NOT EXISTS entries(id TEXT PRIMARY KEY, body TEXT NOT NULL)"
    )
  }
  deinit { sqlite3_close(db) }
  func exec(_ sql: String) throws {
    if sqlite3_exec(db, sql, nil, nil, nil) != SQLITE_OK {
      throw Failure.message("Could not commit local evidence.")
    }
  }
  public func transaction(_ work: () throws -> Void) throws {
    try exec("BEGIN IMMEDIATE")
    do {
      try work()
      try exec("COMMIT")
    } catch {
      try? exec("ROLLBACK")
      throw error
    }
  }
  public func put<T: Encodable>(_ key: String, _ value: T, insertOnly: Bool = false) throws {
    let body = try JSONEncoder().encode(value).base64EncodedString()
    let id = Data(key.utf8).base64EncodedString()
    try exec("INSERT \(insertOnly ? "" : "OR REPLACE") INTO entries VALUES('\(id)','\(body)')")
  }
  public func get<T: Decodable>(_ key: String, as: T.Type) throws -> T? {
    let id = Data(key.utf8).base64EncodedString()
    var s: OpaquePointer?
    guard
      sqlite3_prepare_v2(db, "SELECT body FROM entries WHERE id='\(id)'", -1, &s, nil) == SQLITE_OK
    else { throw Failure.message("History unavailable") }
    defer { sqlite3_finalize(s) }
    let rc = sqlite3_step(s)
    if rc == SQLITE_DONE { return nil }
    guard rc == SQLITE_ROW, let p = sqlite3_column_text(s, 0),
      let data = Data(base64Encoded: String(cString: p))
    else { throw Failure.message("Unreadable evidence") }
    return try JSONDecoder().decode(T.self, from: data)
  }
  public func remove(_ key: String) throws {
    try exec("DELETE FROM entries WHERE id='\(Data(key.utf8).base64EncodedString())'")
  }
}
