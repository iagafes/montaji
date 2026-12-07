// montaji-matte: the person cutout for montaji on macOS, with Apple's own person segmentation (no download).
// Reads raw RGB frames (W*H*3 bytes each) on stdin; for each one writes a header of two little-endian UInt32
// (mask width, mask height) and then the mask bytes (0 = background, 255 = person) on stdout.
// Usage: montaji-matte W H [fast|balanced|accurate]
import Foundation
import Vision
import CoreGraphics
import CoreVideo

let args = CommandLine.arguments
guard args.count >= 3, let W = Int(args[1]), let H = Int(args[2]), W > 0, H > 0 else {
    FileHandle.standardError.write("usage: montaji-matte W H [fast|balanced|accurate]\n".data(using: .utf8)!)
    exit(2)
}
let quality = args.count > 3 ? args[3] : "accurate"

let request = VNGeneratePersonSegmentationRequest()
request.qualityLevel = quality == "fast" ? .fast : (quality == "balanced" ? .balanced : .accurate)
request.outputPixelFormat = kCVPixelFormatType_OneComponent8
let sequence = VNSequenceRequestHandler()  // frames of one video: Vision keeps the edges steady between them
let space = CGColorSpaceCreateDeviceRGB()
let frameBytes = W * H * 3
let input = FileHandle.standardInput
let output = FileHandle.standardOutput

func readFrame() -> Data? {
    var data = Data(capacity: frameBytes)
    while data.count < frameBytes {
        let chunk = input.readData(ofLength: frameBytes - data.count)
        if chunk.isEmpty { return nil }
        data.append(chunk)
    }
    return data
}

func header(_ w: Int, _ h: Int) -> Data {
    var a = UInt32(w).littleEndian, b = UInt32(h).littleEndian
    var d = Data(bytes: &a, count: 4)
    d.append(Data(bytes: &b, count: 4))
    return d
}

while let data = readFrame() {
    guard let provider = CGDataProvider(data: data as CFData),
          let image = CGImage(width: W, height: H, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: W * 3,
                              space: space, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                              provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else {
        output.write(header(1, 0)); continue  // 1x0 = this frame failed (not "nobody here")
    }
    do {
        try sequence.perform([request], on: image)
    } catch {
        output.write(header(1, 0)); continue
    }
    guard let buf = request.results?.first?.pixelBuffer else { output.write(header(1, 0)); continue }
    CVPixelBufferLockBaseAddress(buf, .readOnly)
    let mw = CVPixelBufferGetWidth(buf), mh = CVPixelBufferGetHeight(buf), row = CVPixelBufferGetBytesPerRow(buf)
    var out = header(mw, mh)
    if let base = CVPixelBufferGetBaseAddress(buf) {
        let p = base.assumingMemoryBound(to: UInt8.self)
        for y in 0..<mh { out.append(p + y * row, count: mw) }
    }
    CVPixelBufferUnlockBaseAddress(buf, .readOnly)
    output.write(out)
}
