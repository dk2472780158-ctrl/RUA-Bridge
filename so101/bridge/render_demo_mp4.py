"""Render a recorded RUA-Bridge real-robot session into an annotated H.264 MP4 demo video.

Uses Pillow for crisp HUD overlays + macOS native Swift AVAssetWriter for hardware H.264 MP4 encoding.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

SWIFT_ENCODER = r'''
import AVFoundation
import CoreGraphics
import Foundation
import ImageIO

let args = CommandLine.arguments
guard args.count >= 4 else {
    fputs("Usage: encode <manifest.json> <out.mp4> <width> <height>\n", stderr)
    exit(1)
}
let manifestURL = URL(fileURLWithPath: args[1])
let outURL = URL(fileURLWithPath: args[2])
let width = Int(args[3])!
let height = Int(args[4])!

struct Entry: Decodable {
    let path: String
    let t: Double
}

let data = try Data(contentsOf: manifestURL)
let entries = try JSONDecoder().decode([Entry].self, from: data)
guard !entries.isEmpty else { exit(2) }

try? FileManager.default.removeItem(at: outURL)
let writer = try AVAssetWriter(outputURL: outURL, fileType: .mp4)
let settings: [String: Any] = [
    AVVideoCodecKey: AVVideoCodecType.h264,
    AVVideoWidthKey: width,
    AVVideoHeightKey: height,
    AVVideoCompressionPropertiesKey: [
        AVVideoAverageBitRateKey: 5_000_000,
        AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
    ],
]
let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
input.expectsMediaDataInRealTime = false
let attrs: [String: Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB,
    kCVPixelBufferWidthKey as String: width,
    kCVPixelBufferHeightKey as String: height,
]
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: attrs)
writer.add(input)
writer.startWriting()
writer.startSession(atSourceTime: .zero)

let t0 = entries.first!.t
var lastPts: Int64 = -1

for (idx, item) in entries.enumerated() {
    while !input.isReadyForMoreMediaData {
        Thread.sleep(forTimeInterval: 0.005)
    }
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: item.path) as CFURL, nil),
          let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        continue
    }
    var pbOpt: CVPixelBuffer?
    CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &pbOpt)
    guard let pb = pbOpt else { continue }
    CVPixelBufferLockBaseAddress(pb, [])
    if let ctx = CGContext(
        data: CVPixelBufferGetBaseAddress(pb),
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
    ) {
        ctx.draw(cgImg, in: CGRect(x: 0, y: 0, width: width, height: height))
    }
    CVPixelBufferUnlockBaseAddress(pb, [])

    var pts = Int64(max(0.0, (item.t - t0)) * 600.0)
    if pts <= lastPts { pts = lastPts + 20 }
    lastPts = pts
    adaptor.append(pb, withPresentationTime: CMTime(value: pts, timescale: 600))
    if idx == entries.count - 1 {
        // Hold final frame for 1.0s
        while !input.isReadyForMoreMediaData { Thread.sleep(forTimeInterval: 0.005) }
        adaptor.append(pb, withPresentationTime: CMTime(value: pts + 600, timescale: 600))
    }
}

input.markAsFinished()
let sem = DispatchSemaphore(value: 0)
writer.finishWriting { sem.signal() }
sem.wait()
if writer.status != .completed {
    fputs("Writer failed: \(String(describing: writer.error))\n", stderr)
    exit(3)
}
print("ENCODED_OK \(entries.count) frames -> \(outURL.path)")
'''


def load_font(size: int, mono: bool = False):
    cands = (
        ["/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/Menlo.ttc"]
        if mono
        else ["/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/SFNS.ttf"]
    )
    for p in cands:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def annotate_frame(img: Image.Image, row: dict, title: str, t0: float, total_s: float) -> Image.Image:
    im = img.convert("RGBA")
    w, h = im.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    f_title = load_font(24, mono=False)
    f_phase = load_font(22, mono=True)
    f_dec = load_font(20, mono=True)

    phase = row.get("phase", "")
    dec = row.get("decision", "")
    t_rel = max(0.0, float(row.get("t", 0.0)) - t0)

    # Top header bar
    draw.rectangle([0, 0, w, 86], fill=(12, 18, 28, 215))
    draw.text((22, 12), title, fill=(240, 248, 255, 255), font=f_title)
    draw.text((w - 175, 14), f"t = {t_rel:04.1f}s / {total_s:04.1f}s", fill=(148, 210, 255, 255), font=f_dec)

    # Phase badge color
    if "INTERRUPT" in phase or "Querying" in phase:
        badge_bg = (217, 119, 6, 240)
    elif "place_back" in dec.lower() or "SWITCH" in phase:
        badge_bg = (16, 150, 96, 240)
    else:
        badge_bg = (37, 99, 235, 235)
    draw.rounded_rectangle([20, 46, min(w - 20, 24 + len(phase) * 14 + 34), 78], radius=8, fill=badge_bg)
    draw.text((34, 50), phase, fill=(255, 255, 255, 255), font=f_phase)

    # Bottom VLM Decision HUD bar
    if dec:
        draw.rectangle([0, h - 54, w, h], fill=(10, 22, 18, 225))
        draw.rectangle([0, h - 54, 8, h], fill=(34, 197, 94, 255))
        draw.text((22, h - 41), dec, fill=(134, 239, 172, 255), font=f_dec)
    else:
        draw.rectangle([0, h - 42, w, h], fill=(12, 18, 28, 190))
        draw.text(
            (22, h - 32),
            "SO-101 Real Robot + Fixed-Camera Visual Servoing + RTX 4090 Qwen3-VL-2B RURL Policy Server",
            fill=(190, 210, 230, 255),
            font=load_font(17, mono=True),
        )

    out = Image.alpha_composite(im, overlay).convert("RGB")
    return out


def render(run_dir: Path, out_mp4: Path, title: str, speed: float = 1.0):
    meta = json.loads((run_dir / "timeline.json").read_text(encoding="utf-8"))
    if not meta:
        raise ValueError(f"Empty timeline in {run_dir}")
    t0 = float(meta[0]["t"])
    total_s = max(0.1, (float(meta[-1]["t"]) - t0) / speed)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest = []
        w = h = None
        for i, row in enumerate(meta):
            src = run_dir / "frames" / row["file"]
            if not src.exists():
                continue
            im = Image.open(src).convert("RGB")
            if w is None:
                w, h = im.size
                # Ensure even dimensions for H.264
                w -= w % 2
                h -= h % 2
            if im.size != (w, h):
                im = im.resize((w, h), Image.Resampling.BILINEAR)
            ann = annotate_frame(im, row, title, t0, total_s)
            dst = tmp_path / f"f_{i:04d}.jpg"
            ann.save(dst, format="JPEG", quality=92)
            manifest.append({"path": str(dst), "t": (float(row["t"]) - t0) / speed})

        man_file = tmp_path / "manifest.json"
        man_file.write_text(json.dumps(manifest), encoding="utf-8")
        swift_file = tmp_path / "encode.swift"
        swift_file.write_text(SWIFT_ENCODER, encoding="utf-8")
        subprocess.run(
            ["swift", str(swift_file), str(man_file), str(out_mp4), str(w), str(h)],
            check=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--title",
        default="RUA-Bridge Real-Robot Demo | SO-101 + 4090 Qwen3-VL-2B (State-CoT SFT + RURL)",
    )
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args()
    render(args.run_dir, args.out, args.title, speed=args.speed)


if __name__ == "__main__":
    main()
