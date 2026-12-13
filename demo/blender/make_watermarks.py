"""Generate high-contrast PNG watermark overlays for offline Cycles stills and Eevee walkthroughs."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BANNER_TEXT = "Simulated decoder and households. Not a real BCI. No patient data."
WATERMARK_TAG = "SIMULATION"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def build_watermark_png(out_path: Path, width: int, height: int) -> Path:
    """Create RGBA watermark with top disclaimer banner and corner SIMULATION badge."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    scale = width / 1920.0
    bar_h = max(32, int(round(46 * scale)))
    font_banner = _load_font(max(14, int(round(22 * scale))))
    font_badge = _load_font(max(16, int(round(26 * scale))))
    font_corner = _load_font(max(18, int(round(30 * scale))))

    # Top full-width disclaimer bar matching the live web app aesthetic
    draw.rectangle([(0, 0), (width, bar_h)], fill=(124, 45, 18, 235))
    draw.line([(0, bar_h - 1), (width, bar_h - 1)], fill=(251, 146, 60, 255), width=2)
    draw.text((int(20 * scale), bar_h // 2), BANNER_TEXT, font=font_banner, fill=(255, 247, 237, 255), anchor="lm")

    # Top-right SIMULATION pill on banner
    pill_w = int(206 * scale)
    pill_pad_y = int(5 * scale)
    pill_x0 = width - pill_w - int(18 * scale)
    pill_x1 = width - int(18 * scale)
    draw.rounded_rectangle(
        [(pill_x0, pill_pad_y), (pill_x1, bar_h - pill_pad_y)],
        radius=int(6 * scale),
        fill=(15, 23, 42, 240),
        outline=(251, 146, 60, 255),
        width=2,
    )
    draw.text(((pill_x0 + pill_x1) // 2, bar_h // 2), WATERMARK_TAG, font=font_badge, fill=(254, 215, 170, 255), anchor="mm")

    # Semi-transparent bottom-right SIMULATION watermark stamp
    cb = draw.textbbox((0, 0), WATERMARK_TAG, font=font_corner)
    cw = cb[2] - cb[0]
    ch = cb[3] - cb[1]
    pad_x = int(18 * scale)
    pad_y = int(12 * scale)
    box_x0 = width - cw - pad_x * 2 - int(22 * scale)
    box_y0 = height - ch - pad_y * 2 - int(22 * scale)
    box_x1 = width - int(22 * scale)
    box_y1 = height - int(22 * scale)
    draw.rounded_rectangle(
        [(box_x0, box_y0), (box_x1, box_y1)],
        radius=int(8 * scale),
        fill=(15, 23, 42, 180),
        outline=(251, 146, 60, 215),
        width=2,
    )
    draw.text(((box_x0 + box_x1) // 2, (box_y0 + box_y1) // 2), WATERMARK_TAG, font=font_corner, fill=(255, 247, 237, 235), anchor="mm")

    img.save(out_path, format="PNG")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "renders" / "_watermarks")
    args = parser.parse_args()
    p1080 = build_watermark_png(args.out_dir / "wm_1920x1080.png", 1920, 1080)
    p720 = build_watermark_png(args.out_dir / "wm_1280x720.png", 1280, 720)
    print(f"Generated watermarks: {p1080}, {p720}")


if __name__ == "__main__":
    main()
