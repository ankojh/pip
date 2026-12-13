import Engine
import ImageIO
import SwiftUI
import UniformTypeIdentifiers

struct Screen {
  let pixels: CGImage
  let id = UUID()
  var size: CGSize { CGSize(width: pixels.width, height: pixels.height) }
  var png: Data { NSBitmapImageRep(cgImage: pixels).representation(using: .png, properties: [:])! }
  init(_ image: CGImage) { pixels = image }
  init(data: Data) throws {
    guard data.count <= 48_000_000,
      let source = CGImageSourceCreateWithData(data as CFData, nil),
      let type = CGImageSourceGetType(source) as String?,
      [UTType.png.identifier, UTType.jpeg.identifier].contains(type),
      let meta = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
      let w = meta[kCGImagePropertyPixelWidth] as? Int,
      let h = meta[kCGImagePropertyPixelHeight] as? Int,
      max(w, h) <= 16384, w * h <= 32_000_000,
      let image = CGImageSourceCreateThumbnailAtIndex(
        source, 0,
        [
          kCGImageSourceCreateThumbnailFromImageAlways: true,
          kCGImageSourceCreateThumbnailWithTransform: true,
          kCGImageSourceThumbnailMaxPixelSize: max(w, h),
          kCGImageSourceShouldCacheImmediately: true,
        ] as CFDictionary)
    else { throw Failure.message("Choose a readable PNG or JPEG up to 32 megapixels.") }
    pixels = image
  }
  static func draw(width: Int = 1080, height: Int = 680, _ draw: () -> Void) -> Screen {
    let rep = NSBitmapImageRep(
      bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height, bitsPerSample: 8,
      samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
      bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    draw()
    NSGraphicsContext.restoreGraphicsState()
    return Screen(rep.cgImage!)
  }
  static func label(
    _ s: String, _ x: CGFloat, _ y: CGFloat, _ size: CGFloat, _ color: NSColor = .white,
    mono: Bool = false
  ) {
    (s as NSString).draw(
      at: NSPoint(x: x, y: y),
      withAttributes: [
        .font: mono
          ? NSFont.monospacedSystemFont(ofSize: size, weight: .medium)
          : NSFont.systemFont(ofSize: size, weight: .medium),
        .foregroundColor: color,
      ])
  }
  static let practice: Screen = draw {
    let ink = NSColor(calibratedRed: 0.90, green: 0.94, blue: 1, alpha: 1)
    NSColor(srgbRed: 0.07, green: 0.12, blue: 0.18, alpha: 1).setFill()
    NSRect(x: 0, y: 0, width: 1080, height: 680).fill()
    label("Northline   /   Field recordings", 52, 585, 32, ink)
    label("LIBRARY     03   TRACKS", 54, 534, 17, ink, mono: true)
    let colors: [NSColor] = [.systemPurple, .systemTeal, .systemOrange]
    for (i, name) in ["Dawn chorus", "Moving ice", "Night ferry"].enumerated() {
      let y = CGFloat(371 - 146 * i)
      NSColor(srgbRed: 0.11, green: 0.18, blue: 0.26, alpha: 1).setFill()
      NSBezierPath(
        roundedRect: NSRect(x: 49, y: y, width: 980, height: 125), xRadius: 16, yRadius: 16
      ).fill()
      label(name, 85, y + 55, 27, ink)
      label(["05:20", "02:14", "03:46"][i], 85, y + 25, 18, ink, mono: true)
      colors[i].setFill()
      for j in 0..<85 {
        let h = CGFloat(6 + abs(sin(Double(j + i * 13) * 0.13) * cos(Double(j) * 1.2)) * 66)
        NSRect(x: 355 + CGFloat(j * 5), y: y + 62 - h / 2, width: 3, height: h).fill()
      }
      ink.setFill()
      NSBezierPath(
        roundedRect: NSRect(x: 835, y: y + 32, width: 153, height: 60), xRadius: 30, yRadius: 30
      ).fill()
      label("Play", 887, y + 48, 23, .black)
    }
  }
}

struct CanvasView: View {
  let screen: Screen
  @Binding var selection: CGPoint?
  var target: CGPoint?
  var regions: [CGRect] = []
  @State private var hover: CGPoint?
  var body: some View {
    GeometryReader { geo in
      let area = CGSize(width: geo.size.width, height: max(0, geo.size.height - 26))
      let fit = Fit(source: screen.size, view: area)
      VStack(spacing: 0) {
        ZStack(alignment: .topLeading) {
          Color.secondary.opacity(0.07)
          Image(decorative: screen.pixels, scale: 1).resizable()
            .frame(width: fit.frame.width, height: fit.frame.height)
            .position(x: fit.frame.midX, y: fit.frame.midY)
          ForEach(regions.indices, id: \.self) { i in
            let r = regions[i]
            Rectangle().stroke(Color.orange, style: StrokeStyle(lineWidth: 2, dash: [5, 3]))
              .frame(width: r.width * fit.scale, height: r.height * fit.scale)
              .position(
                x: fit.frame.minX + r.midX * fit.scale, y: fit.frame.minY + r.midY * fit.scale
              )
              .allowsHitTesting(false)
          }
          if let p = target {
            Circle().stroke(.cyan, lineWidth: 3).background(.black.opacity(0.25), in: Circle())
              .frame(width: 30, height: 30).shadow(radius: 2).position(fit.center(p))
          }
          if let p = selection {
            Image(systemName: "plus").font(.title2).foregroundStyle(.orange).shadow(
              color: .black, radius: 1
            ).position(fit.center(p))
          }
        }.frame(width: area.width, height: area.height).contentShape(Rectangle())
          .onContinuousHover {
            if case .active(let p) = $0 { hover = fit.pixel(p) } else { hover = nil }
          }
          .onTapGesture { if let p = fit.pixel($0) { selection = p } }
          .focusable()
          .accessibilityLabel("Image inspector. Use the arrow keys to select a pixel.")
          .onMoveCommand { direction in
            let s = screen.size
            let p = selection ?? CGPoint(x: floor(s.width / 2), y: floor(s.height / 2))
            selection = CGPoint(
              x: max(
                0, min(s.width - 1, p.x + (direction == .right ? 1 : direction == .left ? -1 : 0))),
              y: max(
                0, min(s.height - 1, p.y + (direction == .down ? 1 : direction == .up ? -1 : 0)))
            )
          }
        Text(
          String(
            format: " %.3f pt/px   ·   %@", fit.scale,
            (hover ?? selection).map { "x \(Int($0.x))   y \(Int($0.y))" } ?? "Select a pixel")
        )
        .font(.system(.caption, design: .monospaced)).lineLimit(1).minimumScaleFactor(0.7)
        .padding(.horizontal, 10).frame(maxWidth: .infinity, alignment: .leading).frame(height: 26)
        .foregroundStyle(.secondary).background(Color.secondary.opacity(0.09))
      }
    }.clipShape(RoundedRectangle(cornerRadius: 12))
  }
}
