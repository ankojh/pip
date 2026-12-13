import Engine
import SwiftUI

extension Color {
  static let signal = Color(
    nsColor: NSColor(name: nil) { appearance in
      appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
        ? NSColor(srgbRed: 0.40, green: 0.91, blue: 1, alpha: 1)
        : NSColor(srgbRed: 0.00, green: 0.37, blue: 0.46, alpha: 1)
    })
  static let instrument = Color(
    nsColor: NSColor(name: nil) { appearance in
      appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
        ? NSColor(srgbRed: 0.039, green: 0.076, blue: 0.125, alpha: 1)
        : NSColor(srgbRed: 0.953, green: 0.967, blue: 0.98, alpha: 1)
    })
}
struct CompareView: View {
  let left: Trial
  let right: Trial
  var body: some View {
    HStack(spacing: 12) {
      column("ORIGINAL", left.answer)
      column("VARIANT", right.answer)
    }
    let a = left.answer
    let b = right.answer
    if a.digest == b.digest {
      Text("The processed pixels are identical. Compare the prompt and decoding settings.")
        .foregroundStyle(.orange)
    }
    if a.model != b.model { Text("The checkpoint changed.").foregroundStyle(.orange) }
    Text(
      String(
        format: "Change from original   %+.2f s     %+d visual tokens     %+.2f GB peak",
        b.total - a.total, b.visual - a.visual, b.peak - a.peak)
    )
    .font(.system(.callout, design: .monospaced))
  }
  @ViewBuilder func column(_ name: String, _ answer: Prediction) -> some View {
    VStack(alignment: .leading, spacing: 10) {
      Text(name).font(.system(.caption, design: .monospaced)).tracking(2).foregroundStyle(
        Color.signal)
      if let image = try? Screen(data: answer.preview) {
        CanvasView(
          screen: image, selection: .constant(nil), target: answer.action?.point(in: image.size))
      }
      Text("\(answer.width) × \(answer.height) · \(answer.visual) visual tokens")
      Text(answer.action?.expected ?? "Invalid response").lineLimit(2).font(.headline)
      Text(String(format: "%.2f s  ·  %.2f GB peak", answer.total, answer.peak)).monospacedDigit()
    }.frame(maxWidth: .infinity)
  }
}
struct PixelLesson: View {
  @EnvironmentObject var lab: Lab
  var body: some View {
    VStack(alignment: .leading, spacing: 9) {
      Label("Follow a pixel", systemImage: "plus.viewfinder").font(.headline)
      if let p = lab.pixel {
        let s = lab.screen.size
        if let a = lab.current?.answer {
          let x = CGFloat(a.width) / s.width
          let y = CGFloat(a.height) / s.height
          let start = lab.processed ? CGPoint(x: floor(p.x / x), y: floor(p.y / y)) : p
          let end = lab.processed ? p : CGPoint(x: floor(p.x * x), y: floor(p.y * y))
          Text("Source  \(Int(start.x)), \(Int(start.y))")
          Text("Resize  \(Int(end.x)), \(Int(end.y))")
          Text("Grid cell  \(Int(end.x/32)), \(Int(end.y/32))")
          Text(String(format: "Horizontal scale   %d ÷ %d = %.3f", a.width, Int(s.width), x))
          Text(
            "A cell covers 32 × 32 resized pixels. The mapped pixel is an approximation after resampling."
          ).foregroundStyle(.secondary)
        } else {
          Text("Source  \(Int(p.x)), \(Int(p.y))")
          Text("Make a prediction to map this point onto the model’s visual grid.")
        }
      } else {
        Text(
          "Select a point in the image or use the arrow keys. Coordinates start at the top left."
        ).foregroundStyle(.secondary)
      }
    }.monospacedDigit()
  }
}
