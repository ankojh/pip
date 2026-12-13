import CoreGraphics
import Engine
import Foundation
import ImageIO
import Testing
import UniformTypeIdentifiers

@testable import Pip

@Test func coordinates() {
  for size in [CGSize(width: 201, height: 789), CGSize(width: 1930, height: 787)] {
    let f = Fit(source: size, view: CGSize(width: 881, height: 610))
    for x in [0, floor(size.width / 2), size.width - 1] {
      for y in [0, floor(size.height / 2), size.height - 1] {
        let p = CGPoint(x: x, y: y)
        #expect(f.pixel(f.center(p)) == p)
      }
    }
    #expect(f.pixel(.zero) == nil)
    #expect(f.pixel(CGPoint(x: f.frame.maxX, y: f.frame.midY)) == nil)
  }
  #expect(!Action("click", expected: "ok", x: -1, y: 20).valid)
  #expect(!Action("run", expected: "ok").valid)
}
@MainActor @Test func inspection() throws {
  let lab = Lab()
  lab.inspect()
  lab.goal = "   "
  #expect(!lab.ready && !lab.clean)
  lab.reset()
  #expect(lab.clean)
  #expect(try Screen(data: lab.screen.png).size == lab.screen.size)
  #expect(throws: Error.self) { try Screen(data: Data()) }
}

@MainActor @Test func jpegOrientation() throws {
  let out = NSMutableData()
  let destination = try #require(
    CGImageDestinationCreateWithData(out, UTType.jpeg.identifier as CFString, 1, nil))
  CGImageDestinationAddImage(
    destination, Screen.practice.pixels, [kCGImagePropertyOrientation: 6] as CFDictionary)
  #expect(CGImageDestinationFinalize(destination))
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: url) }
  try (out as Data).write(to: url)
  let lab = Lab()
  lab.screen = try Screen(data: Data(contentsOf: url))
  lab.inspect()
  try Data().write(to: url)
  lab.screen = .practice
  lab.reset()
  #expect(lab.screen.size == CGSize(width: 680, height: 1080))
}
