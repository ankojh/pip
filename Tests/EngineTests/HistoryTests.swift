import Engine
import Foundation
import Testing

@testable import Pip

@Test func storage() throws {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: url) }
  try Vault(url).put("a", ["source"])
  let db = try Vault(url)
  #expect(try db.get("a", as: [String].self) == ["source"])
  #expect(throws: Error.self) { try db.put("a", ["repeat"], insertOnly: true) }
  try db.remove("a")
  #expect(try db.get("a", as: [String].self) == nil)
}
@MainActor @Test(.enabled(if: ProcessInfo.processInfo.environment["PIP_MODEL_TEST"] == "1"))
func realPrediction() async throws {
  let lab = Lab()
  let a = try await lab.infer(.practice, Lab.example, settings: RunSettings())
  #expect(!a.inputs.isEmpty && !a.outputs.isEmpty && a.total > 0)
  #expect(a.preview.count > 0)
  print("Practice prediction", a.raw, a.reason, a.total)
  lab.bridge.stop()
}
