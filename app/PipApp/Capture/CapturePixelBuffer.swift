// Deterministic RGBA pixel buffers shared by the M3·1 capture path.
//
// Every capture is normalized to one representation before anything is measured,
// masked, hashed or compared: 8-bit sRGB RGBA, row-major with the first row at the
// top of the image. Keeping one representation prevents the classic Retina bug where
// a `CGImage` is interpreted with a different row order by the masker and the
// stability comparator.
//
// Pixel buffers are bounded so a malformed capture can never allocate unbounded
// memory. Nothing here reads the screen, prompts for a permission, or posts input.

import CoreGraphics
import Foundation

public enum PipRasterError: Error, Equatable, CustomStringConvertible {
    case invalidDimensions(width: Int, height: Int)
    case imageTooLarge(width: Int, height: Int)
    case byteCountMismatch(expected: Int, actual: Int)
    case contextCreationFailed
    case imageCreationFailed

    public var description: String {
        switch self {
        case .invalidDimensions(let width, let height):
            return "invalid raster dimensions \(width)x\(height)"
        case .imageTooLarge(let width, let height):
            return "raster \(width)x\(height) exceeds the bounded pixel budget"
        case .byteCountMismatch(let expected, let actual):
            return "RGBA byte count \(actual) does not match the expected \(expected)"
        case .contextCreationFailed:
            return "could not create an RGBA bitmap context"
        case .imageCreationFailed:
            return "could not create a CGImage from the RGBA buffer"
        }
    }
}

public struct PipRGBAPixel: Equatable, Codable {
    public let red: UInt8
    public let green: UInt8
    public let blue: UInt8
    public let alpha: UInt8

    public init(red: UInt8, green: UInt8, blue: UInt8, alpha: UInt8 = 255) {
        self.red = red
        self.green = green
        self.blue = blue
        self.alpha = alpha
    }

    /// Rec. 709 luma on the 0...255 scale. Used by the stability snapshot and by
    /// blank-frame detection; the formula is documented so it is recomputable.
    public var luma: Double {
        0.2126 * Double(red) + 0.7152 * Double(green) + 0.0722 * Double(blue)
    }

    public static let opaqueBlack = PipRGBAPixel(red: 0, green: 0, blue: 0, alpha: 255)
}

public struct PipRGBAImage: Equatable {
    /// 64 million pixels (256 MB RGBA) is far beyond any single display mode but
    /// keeps a malformed capture from exhausting memory.
    public static let maximumPixels = 64_000_000
    public static let maximumDimension = 32_768

    public let width: Int
    public let height: Int
    public private(set) var bytes: [UInt8]

    public init(width: Int, height: Int, bytes: [UInt8]) throws {
        guard width > 0, height > 0, width <= Self.maximumDimension, height <= Self.maximumDimension else {
            throw PipRasterError.invalidDimensions(width: width, height: height)
        }
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        guard !overflow, pixelCount <= Self.maximumPixels else {
            throw PipRasterError.imageTooLarge(width: width, height: height)
        }
        let expected = pixelCount * 4
        guard bytes.count == expected else {
            throw PipRasterError.byteCountMismatch(expected: expected, actual: bytes.count)
        }
        self.width = width
        self.height = height
        self.bytes = bytes
    }

    public init(width: Int, height: Int, pixel: PipRGBAPixel = .opaqueBlack) throws {
        guard width > 0, height > 0,
              width <= Self.maximumDimension, height <= Self.maximumDimension else {
            throw PipRasterError.invalidDimensions(width: width, height: height)
        }
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        guard !overflow, pixelCount <= Self.maximumPixels else {
            throw PipRasterError.imageTooLarge(width: width, height: height)
        }
        var buffer = [UInt8](repeating: 0, count: pixelCount * 4)
        for index in stride(from: 0, to: buffer.count, by: 4) {
            buffer[index] = pixel.red
            buffer[index + 1] = pixel.green
            buffer[index + 2] = pixel.blue
            buffer[index + 3] = pixel.alpha
        }
        try self.init(width: width, height: height, bytes: buffer)
    }

    public var pixelCount: Int {
        width * height
    }

    public var bounds: CGRect {
        CGRect(x: 0, y: 0, width: CGFloat(width), height: CGFloat(height))
    }

    /// Top-left-origin pixel lookup. Out-of-bounds reads return `nil` instead of
    /// silently wrapping or clamping.
    public func pixel(x: Int, y: Int) -> PipRGBAPixel? {
        guard x >= 0, x < width, y >= 0, y < height else { return nil }
        let offset = (y * width + x) * 4
        return PipRGBAPixel(
            red: bytes[offset],
            green: bytes[offset + 1],
            blue: bytes[offset + 2],
            alpha: bytes[offset + 3]
        )
    }

    /// Fill an axis-aligned region with one opaque color. The rect is expanded
    /// outward to whole pixels so a fractional mask never leaves a partially visible
    /// protected pixel.
    public mutating func fill(rect: CGRect, with pixel: PipRGBAPixel) {
        guard let clipped = PipPixelRegionMath.integralRect(rect, clippedTo: bounds) else {
            return
        }
        let minX = Int(clipped.minX)
        let maxX = Int(clipped.maxX)
        let minY = Int(clipped.minY)
        let maxY = Int(clipped.maxY)
        guard minX >= 0, maxX <= width, minY >= 0, maxY <= height else { return }
        for y in minY..<maxY {
            var offset = (y * width + minX) * 4
            for _ in minX..<maxX {
                bytes[offset] = pixel.red
                bytes[offset + 1] = pixel.green
                bytes[offset + 2] = pixel.blue
                bytes[offset + 3] = pixel.alpha
                offset += 4
            }
        }
    }

    /// Stable content hash over the normal dimensions and every RGBA byte.
    public var sha256Hex: String {
        var data = Data("\(width)x\(height):".utf8)
        data.append(contentsOf: bytes)
        return PipDigest.sha256Hex(data)
    }

    public func makeCGImage() throws -> CGImage {
        var data = Data()
        data.append(contentsOf: bytes)
        guard let provider = CGDataProvider(data: data as CFData) else {
            throw PipRasterError.imageCreationFailed
        }
        return try PipRGBAImage.makeImage(
            width: width,
            height: height,
            provider: provider
        )
    }

    /// Normalize any `CGImage` into top-left-origin sRGB RGBA bytes. Drawing into our
    /// own bitmap context avoids trusting the source color space, row order and alpha
    /// layout.
    public static func from(image: CGImage) throws -> PipRGBAImage {
        let width = image.width
        let height = image.height
        guard width > 0, height > 0, width <= maximumDimension, height <= maximumDimension else {
            throw PipRasterError.invalidDimensions(width: width, height: height)
        }
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        guard !overflow, pixelCount <= maximumPixels else {
            throw PipRasterError.imageTooLarge(width: width, height: height)
        }
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
            .union(.byteOrder32Big)
        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo.rawValue
        ) else {
            throw PipRasterError.contextCreationFailed
        }
        context.interpolationQuality = .none
        // Draw in the image's own orientation. The bitmap rows are read from the top,
        // so row 0 remains the top row of the captured image.
        context.draw(image, in: CGRect(x: 0, y: 0, width: CGFloat(width), height: CGFloat(height)))
        guard let data = context.data else {
            throw PipRasterError.contextCreationFailed
        }
        let pointer = UnsafePointer(data.assumingMemoryBound(to: UInt8.self))
        let buffer = UnsafeBufferPointer(
            start: pointer,
            count: pixelCount * 4
        )
        return try PipRGBAImage(width: width, height: height, bytes: Array(buffer))
    }

    private static func makeImage(
        width: Int,
        height: Int,
        provider: CGDataProvider
    ) throws -> CGImage {
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
            throw PipRasterError.imageCreationFailed
        }
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
            .union(.byteOrder32Big)
        guard let image = CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        ) else {
            throw PipRasterError.imageCreationFailed
        }
        return image
    }
}

// MARK: - Pixel-region arithmetic

public enum PipPixelRegionMath {
    /// Expand a rect outward to whole pixels and clip it to the image bounds.
    ///
    /// Masking and pixel auditing use this so a region whose edges fall between
    /// native pixels never leaves a partially visible protected edge.
    public static func integralRect(_ rect: CGRect, clippedTo bounds: CGRect) -> CGRect? {
        guard !rect.isNull, !rect.isInfinite, rect.width > 0, rect.height > 0 else {
            return nil
        }
        let expanded = rect.integral
        let clipped = expanded.intersection(bounds.integral)
        guard !clipped.isNull, clipped.width >= 1, clipped.height >= 1 else {
            return nil
        }
        return clipped
    }

    /// Exact union area of axis-aligned pixel rectangles after outward expansion.
    /// Overlapping user/AX regions are counted once.
    public static func pixelArea(of regions: [CGRect], clippedTo bounds: CGRect) -> Int {
        let rects = regions.compactMap { integralRect($0, clippedTo: bounds) }
        guard !rects.isEmpty else { return 0 }
        let minY = Int(rects.map(\.minY).min() ?? 0)
        let maxY = Int(rects.map(\.maxY).max() ?? 0)
        var area = 0
        for y in minY..<maxY {
            var spans: [(start: Int, end: Int)] = []
            for rect in rects where rect.minY <= CGFloat(y) && CGFloat(y + 1) <= rect.maxY {
                spans.append((start: Int(rect.minX), end: Int(rect.maxX)))
            }
            spans.sort { $0.start < $1.start }
            var openStart: Int?
            var openEnd = 0
            for span in spans {
                if let start = openStart {
                    if span.start <= openEnd {
                        openEnd = max(openEnd, span.end)
                    } else {
                        area += openEnd - start
                        openStart = span.start
                        openEnd = span.end
                    }
                } else {
                    openStart = span.start
                    openEnd = span.end
                }
            }
            if let start = openStart {
                area += openEnd - start
            }
        }
        return area
    }
}

// MARK: - Blank-frame statistics

public enum PipFrameStatisticsPolicy {
    public static let minimumDistinctLumaValues = 2
    /// Population luma variance below this value means the frame carries no usable
    /// structure. It is a blank-frame guard, not a content detector.
    public static let blankLumaVarianceThreshold = 0.25
    public static let defaultSampleBudget = 4_096
}

public struct PipFrameStatistics: Equatable {
    public let sampledPixelCount: Int
    public let distinctLumaCount: Int
    public let lumaMean: Double
    public let lumaVariance: Double

    public init(
        sampledPixelCount: Int,
        distinctLumaCount: Int,
        lumaMean: Double,
        lumaVariance: Double
    ) {
        self.sampledPixelCount = sampledPixelCount
        self.distinctLumaCount = distinctLumaCount
        self.lumaMean = lumaMean
        self.lumaVariance = lumaVariance
    }

    public var lumaStandardDeviation: Double {
        lumaVariance.squareRoot()
    }

    /// A capture with fewer than two luma levels, or almost no variance, is blank.
    /// The thresholds are deliberately conservative so a normal UI is never dropped.
    public var isBlank: Bool {
        sampledPixelCount == 0
            || distinctLumaCount < PipFrameStatisticsPolicy.minimumDistinctLumaValues
            || lumaVariance < PipFrameStatisticsPolicy.blankLumaVarianceThreshold
    }
}

public enum PipFrameStatisticsSampler {
    public static func statistics(
        of raster: PipRGBAImage,
        sampleBudget: Int = PipFrameStatisticsPolicy.defaultSampleBudget
    ) -> PipFrameStatistics {
        let budget = max(1, sampleBudget)
        let stepX = max(1, raster.width / 64)
        let stepY = max(1, raster.height / 64)
        var values: [Double] = []
        values.reserveCapacity(min(budget, 64 * 64))
        var y = 0
        while y < raster.height, values.count < budget {
            var x = 0
            while x < raster.width, values.count < budget {
                if let pixel = raster.pixel(x: x, y: y) {
                    values.append(pixel.luma)
                }
                x += stepX
            }
            y += stepY
        }
        guard !values.isEmpty else {
            return PipFrameStatistics(
                sampledPixelCount: 0,
                distinctLumaCount: 0,
                lumaMean: 0,
                lumaVariance: 0
            )
        }
        let mean = values.reduce(0, +) / Double(values.count)
        var squared = 0.0
        var distinct = Set<Int>()
        for value in values {
            let delta = value - mean
            squared += delta * delta
            distinct.insert(min(255, max(0, Int(value.rounded()))))
        }
        return PipFrameStatistics(
            sampledPixelCount: values.count,
            distinctLumaCount: distinct.count,
            lumaMean: mean,
            lumaVariance: max(0, squared / Double(values.count))
        )
    }

    public static func statistics(of image: CGImage) throws -> PipFrameStatistics {
        statistics(of: try PipRGBAImage.from(image: image))
    }
}

// MARK: - Monotonic clock and frame identity

public enum PipCaptureClock {
    public static func monotonicMilliseconds() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }

    public static func uniqueFrameId() -> String {
        "cap_" + UUID().uuidString.lowercased()
    }
}
