import Foundation
import Vision

// Local macOS OCR. Emit only JSON on stdout so Python can preserve Unicode/newlines.
do {
    guard CommandLine.arguments.count == 2 else {
        throw NSError(domain: "BoardOCR", code: 1,
                      userInfo: [NSLocalizedDescriptionKey: "Expected an image path"])
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    let handler = VNImageRequestHandler(url: URL(fileURLWithPath: CommandLine.arguments[1]), options: [:])
    try handler.perform([request])
    let lines = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
    let data = try JSONSerialization.data(withJSONObject: ["text": lines.joined(separator: "\n")])
    FileHandle.standardOutput.write(data)
} catch {
    FileHandle.standardError.write(Data("OCR failed: \(error.localizedDescription)\n".utf8))
    exit(1)
}
