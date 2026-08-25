from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from PIL import Image, ImageFilter


TARGET_NAME = "bagel_crack_017_occn_fusion_map.png"
BACKUP_NAME = "bagel_crack_017_occn_fusion_map_original.png"


def find_target(root: Path) -> Path:
    paper_root = root / "mypaper"
    for folder in paper_root.iterdir():
        if folder.is_dir():
            candidate = folder / TARGET_NAME
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"Cannot find {TARGET_NAME} under {paper_root}")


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
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument("--sharpen", type=int, default=145)
    parser.add_argument("--radius", type=float, default=1.15)
    args = parser.parse_args()

    target = find_target(args.root)
    backup = target.with_name(BACKUP_NAME)
    if not backup.exists():
        shutil.copy2(target, backup)

    enhance_image(backup, target, args.scale, args.sharpen, args.radius)
    print(f"Source : {backup}")
    print(f"Wrote  : {target}")


if __name__ == "__main__":
    main()
