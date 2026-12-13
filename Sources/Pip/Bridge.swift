import Engine
import Foundation

/// Access the pipes on one serial queue. Termination never waits on that queue.
final class Bridge: @unchecked Sendable {
  static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .deletingLastPathComponent().deletingLastPathComponent()
  private let queue = DispatchQueue(label: "Pip.Worker")
  private let lock = NSLock()
  private var process: Process?
  private var generation = 0

  func stop() {
    lock.withLock {
      generation += 1
      if let p = process, p.isRunning { p.terminate() }
      process = nil
    }
  }
  deinit { stop() }
  func send<T: Decodable>(_ payload: [String: Any], as: T.Type) async throws -> T {
    let g = lock.withLock { generation }
    return try await withCheckedThrowingContinuation { continuation in
      queue.async {
        do { continuation.resume(returning: try self.exchange(payload, g)) } catch {
          self.lock.withLock {
            if self.generation == g {
              if self.process?.isRunning == true { self.process?.terminate() }
              self.process = nil
            }
          }
          continuation.resume(throwing: error)
        }
      }
    }
  }
  private func exchange<T: Decodable>(_ payload: [String: Any], _ g: Int) throws -> T {
    let p: Process = try lock.withLock {
      guard generation == g else { throw CancellationError() }
      if let p = process, p.isRunning { return p }
      let p = Process()
      p.executableURL = Self.root.appendingPathComponent(".venv/bin/python")
      p.arguments = [Self.root.appendingPathComponent("worker/main.py").path]
      p.standardInput = Pipe()
      p.standardOutput = Pipe()
      p.standardError = FileHandle.nullDevice
      try p.run()
      _ = fcntl((p.standardInput as! Pipe).fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
      process = p
      return p
    }
    let timeout = DispatchWorkItem { [weak self] in
      guard let self else { return }
      self.lock.withLock {
        if self.process === p && p.isRunning { p.terminate() }
      }
    }
    let seconds: Double =
      (payload["op"] as? String) == "download"
      ? 1800 : ((payload["experiment"] as? String) == "learning" ? 540 : 120)
    DispatchQueue.global().asyncAfter(deadline: .now() + seconds, execute: timeout)
    defer { timeout.cancel() }
    let id = UUID().uuidString
    var request = payload
    request["id"] = id
    request["version"] = 1
    var data = try JSONSerialization.data(withJSONObject: request)
    guard data.count < 56_000_000 else {
      throw Failure.message("Image too large. Choose a smaller crop.")
    }
    data.append(10)
    try (p.standardInput as! Pipe).fileHandleForWriting.write(contentsOf: data)
    let output = (p.standardOutput as! Pipe).fileHandleForReading
    var reply = Data()
    while reply.last != 10 {
      let chunk = output.availableData
      guard !chunk.isEmpty, reply.count + chunk.count < 32_000_000 else {
        throw Failure.message(
          "Worker exited, timed out or exceeded the reply limit. Check the local runtime.")
      }
      reply.append(chunk)
    }
    guard lock.withLock({ generation == g }),
      let envelope = try JSONSerialization.jsonObject(with: reply) as? [String: Any],
      envelope["version"] as? Int == 1, envelope["id"] as? String == id
    else { throw CancellationError() }
    if let error = envelope["error"] as? String { throw Failure.message(error) }
    guard let result = envelope["result"] else { throw Failure.message("No result") }
    return try JSONDecoder().decode(T.self, from: JSONSerialization.data(withJSONObject: result))
  }
}
