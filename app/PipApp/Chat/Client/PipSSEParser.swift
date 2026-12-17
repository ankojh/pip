// Pip v2 · Chat·3 SSE frame parser.
//
// A pure, chunk-tolerant decoder for the daemon's `text/event-stream` wire
// format: `event: <type>\ndata: <json>\n\n`. It accumulates partial lines in a
// byte buffer so a frame split across arbitrary chunk boundaries — including in
// the middle of a multi-byte UTF-8 character — decodes identically to an
// unsplit one. This struct imports only Foundation so XCTest can drive it with
// exact byte sequences and no network.

import Foundation

/// One parsed SSE frame: its `event:` name and the joined `data:` payload.
public struct PipSSEFrame: Equatable {
    public let event: String
    public let data: String

    public init(event: String, data: String) {
        self.event = event
        self.data = data
    }
}

public struct PipSSEParser: Equatable {
    private var buffer = Data()
    private var eventName = "message"
    private var dataLines: [String] = []

    public init() {}

    /// Feed the next chunk of raw stream bytes. Returns every frame completed by
    /// this chunk, in wire order.
    public mutating func consume(_ chunk: Data) -> [PipSSEFrame] {
        buffer.append(chunk)
        var frames: [PipSSEFrame] = []
        while let newlineIndex = buffer.firstIndex(of: 0x0A) {
            var lineBytes = buffer[buffer.startIndex..<newlineIndex]
            // Tolerate CRLF: the carriage return is not part of the field value.
            if lineBytes.last == 0x0D {
                lineBytes = lineBytes.dropLast()
            }
            buffer.removeSubrange(buffer.startIndex...newlineIndex)
            if let frame = consumeLine(lineBytes) {
                frames.append(frame)
            }
        }
        return frames
    }

    /// Emit a trailing frame for a stream that ended without a blank terminator.
    public mutating func finish() -> [PipSSEFrame] {
        var frames: [PipSSEFrame] = []
        if !buffer.isEmpty {
            var lineBytes = buffer
            if lineBytes.last == 0x0D {
                lineBytes = lineBytes.dropLast()
            }
            buffer.removeAll(keepingCapacity: true)
            if let frame = consumeLine(lineBytes) {
                frames.append(frame)
            }
        }
        if !dataLines.isEmpty {
            frames.append(makeFrame())
        }
        return frames
    }

    // MARK: - Private

    private mutating func consumeLine(_ bytes: Data.SubSequence) -> PipSSEFrame? {
        guard let line = String(bytes: bytes, encoding: .utf8) else {
            // An undecodable line never corrupts the next frame.
            return nil
        }
        if line.isEmpty {
            guard !dataLines.isEmpty else { return nil }
            return makeFrame()
        }
        if line.hasPrefix(":") {
            // SSE comment: ignored.
            return nil
        }
        guard let colon = line.firstIndex(of: ":") else {
            // Malformed field with no colon: ignored without breaking the stream.
            return nil
        }
        let field = line[line.startIndex..<colon]
        var value = line[line.index(after: colon)...]
        if value.hasPrefix(" ") {
            value = value.dropFirst()
        }
        switch field {
        case "event":
            eventName = String(value)
        case "data":
            dataLines.append(String(value))
        default:
            // `id`, `retry` and unknown fields are ignored.
            break
        }
        return nil
    }

    private mutating func makeFrame() -> PipSSEFrame {
        let frame = PipSSEFrame(event: eventName, data: dataLines.joined(separator: "\n"))
        eventName = "message"
        dataLines.removeAll(keepingCapacity: true)
        return frame
    }
}
