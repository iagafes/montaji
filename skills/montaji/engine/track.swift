// montaji-track: finds hands and faces for montaji on macOS with Apple's own Vision (no download).
// Reads raw RGB frames (W*H*3 bytes each) on stdin. For every frame writes ONE text line on stdout:
//   hand: "N" then per hand "chirality conf palmX palmY size angle"   (chirality 1 left hand, 2 right hand, 0 unknown)
//   face: "N" then per face "conf centerX centerY width height roll"
// x, y are fractions of the frame from the top left; size and width are fractions of the frame width, height of its
// height; angle (degrees) is the direction wrist -> middle finger base on screen; roll in degrees.
// A frame the helper could not read writes "E". Usage: montaji-track W H hand|face
import Foundation
import Vision
import CoreGraphics

let args = CommandLine.arguments
guard args.count >= 4, let W = Int(args[1]), let H = Int(args[2]), W > 0, H > 0, args[3] == "hand" || args[3] == "face" else {
    FileHandle.standardError.write("usage: montaji-track W H hand|face\n".data(using: .utf8)!)
    exit(2)
}
let hand = args[3] == "hand"
let handRequest = VNDetectHumanHandPoseRequest()
handRequest.maximumHandCount = 2
let faceRequest = VNDetectFaceRectanglesRequest()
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

func f(_ v: Double) -> String { String(format: "%.5f", v) }

while let data = readFrame() {
    guard let provider = CGDataProvider(data: data as CFData),
          let image = CGImage(width: W, height: H, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: W * 3,
                              space: space, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                              provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else {
        output.write("E\n".data(using: .utf8)!); continue
    }
    let handler = VNImageRequestHandler(cgImage: image, options: [:])
    var line = ""
    do {
        if hand {
            try handler.perform([handRequest])
            var parts: [String] = []
            for o in handRequest.results ?? [] {
                guard let pts = try? o.recognizedPoints(.all) else { continue }
                let names: [VNHumanHandPoseObservation.JointName] = [.wrist, .indexMCP, .middleMCP, .ringMCP, .littleMCP]
                var sx = 0.0, sy = 0.0, n = 0.0
                for k in names {
                    if let p = pts[k], p.confidence > 0.3 { sx += Double(p.location.x); sy += Double(p.location.y); n += 1 }
                }
                guard n >= 3, let w = pts[.wrist], w.confidence > 0.3, let m = pts[.middleMCP], m.confidence > 0.3 else { continue }
                let cx = sx / n, cy = 1 - sy / n
                let dx = (Double(m.location.x) - Double(w.location.x)) * Double(W)
                let dy = -(Double(m.location.y) - Double(w.location.y)) * Double(H)
                let size = (dx * dx + dy * dy).squareRoot() / Double(W)
                let angle = atan2(dy, dx) * 180 / Double.pi
                let chir = o.chirality == .left ? 1 : (o.chirality == .right ? 2 : 0)
                parts.append("\(chir) \(f(Double(o.confidence))) \(f(cx)) \(f(cy)) \(f(size)) \(f(angle))")
            }
            line = "\(parts.count)" + parts.map { " " + $0 }.joined()
        } else {
            try handler.perform([faceRequest])
            var parts: [String] = []
            for o in faceRequest.results ?? [] {
                let b = o.boundingBox
                let roll = (o.roll?.doubleValue ?? 0) * 180 / Double.pi
                parts.append("\(f(Double(o.confidence))) \(f(Double(b.midX))) \(f(1 - Double(b.midY))) \(f(Double(b.width))) \(f(Double(b.height))) \(f(roll))")
            }
            line = "\(parts.count)" + parts.map { " " + $0 }.joined()
        }
    } catch {
        output.write("E\n".data(using: .utf8)!); continue
    }
    output.write((line + "\n").data(using: .utf8)!)
}
