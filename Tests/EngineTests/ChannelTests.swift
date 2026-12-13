import Engine
import Foundation
import Testing

@testable import Pip

@MainActor @Test(.enabled(if: ProcessInfo.processInfo.environment["PIP_MODEL_TEST"] == "1"))
func channels() async throws {
  let lab = Lab()
  for mode in ["vision", "structure", "both"] {
    var q: [String: Any] = ["op": "predict", "goal": Lab.example, "edge": 512, "structured": true]
    if mode != "structure" { q["image"] = Screen.practice.png.base64EncodedString() }
    if mode != "vision" {
      q["structure"] = "button Play at 844,223\nbutton Play at 844,579\nbutton Play at 844,790"
    }
    let result = try await lab.bridge.send(q, as: Prediction.self)
    #expect(result.preview.isEmpty == (mode == "structure"))
    #expect(result.prompt.contains("button Play at") == ((mode != "vision")))
    print(mode, result.raw, result.visual, result.total)
  }
  lab.bridge.stop()
}
