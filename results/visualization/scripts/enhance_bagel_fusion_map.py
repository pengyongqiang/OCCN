from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageFilter


TARGET_NAME = "bagel_crack_017_occn_fusion_map.png"


def enhance_image(source: Path, output: Path, scale: float, sharpen: int, radius: float) -> None:
    image = Image.open(source).convert("RGBA")
    width, height = image.size
    new_size = (int(round(width * scale)), int(round(height * scale)))
    enhanced = image.resize(new_size, Image.Resampling.LANCZOS)
    enhanced = enhanced.filter(ImageFilter.UnsharpMask(radius=radius, percent=sharpen, threshold=2))
    enhanced.save(output, dpi=(300, 300), optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Enhance the bagel crack OCCN fusion map for paper figures.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument("--sharpen", type=int, default=145)
    parser.add_argument("--radius", type=float, default=1.15)
    args = parser.parse_args()

    source = args.source or args.root / "results" / "visualization" / "figures" / TARGET_NAME
    output = args.output or source.with_name(f"{source.stem}_enhanced{source.suffix}")
    if not source.is_file():
        raise FileNotFoundError(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    enhance_image(source, output, args.scale, args.sharpen, args.radius)
    print(f"Source : {source}")
    print(f"Wrote  : {output}")


if __name__ == "__main__":
    main()
