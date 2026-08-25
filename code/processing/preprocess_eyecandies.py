import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile

import cv2
import imageio.v3 as iio
import numpy as np
import tifffile
import yaml


OCCN_ROOT = Path(os.environ.get("OCCN_ROOT", Path(__file__).resolve().parents[2])).resolve()
FOCAL_LENGTH = 711.11
DEFAULT_CLASSES = (
    "CandyCane",
    "ChocolateCookie",
    "ChocolatePraline",
    "Confetto",
    "GummyBear",
    "HazelnutTruffle",
    "LicoriceSandwich",
    "Lollipop",
    "Marshmallow",
    "PeppermintCandy",
)


def load_and_convert_depth(depth_img, info_depth):
    with open(info_depth, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    min_depth = data["normalization"]["min"]
    max_depth = data["normalization"]["max"]
    depth = iio.imread(depth_img).astype(np.float32)
    return depth / 65535.0 * (max_depth - min_depth) + min_depth


def depth_to_pointcloud(depth_img, info_depth, pose_txt, focal_length):
    depth_mt = load_and_convert_depth(depth_img, info_depth)
    pose = np.loadtxt(pose_txt)
    height, width = depth_mt.shape[:2]
    intrinsics_4x4 = np.array(
        [
            [focal_length, 0, width / 2, 0],
            [0, focal_length, height / 2, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
    )
    camera_proj = intrinsics_4x4 @ pose
    yy, xx = np.indices((height, width), dtype=np.float32)
    safe_depth = np.maximum(depth_mt, 1e-8)
    camera_vectors = np.stack(
        [
            xx.reshape(-1),
            yy.reshape(-1),
            np.ones(width * height, dtype=np.float32),
            (1.0 / safe_depth).reshape(-1),
        ],
        axis=0,
    )
    hom_3d_pts = np.linalg.inv(camera_proj) @ camera_vectors
    point_cloud = depth_mt.reshape(-1, 1) * hom_3d_pts.T
    return point_cloud[:, :3]


def remove_point_cloud_background(point_cloud):
    dz = point_cloud[256, 1] - point_cloud[-256, 1]
    dy = point_cloud[256, 2] - point_cloud[-256, 2]
    norm = math.sqrt(dz**2 + dy**2)
    if norm == 0:
        raise RuntimeError("Degenerate Eyecandies camera geometry; cannot remove background.")

    start_points = np.array([0, point_cloud[-256, 1], point_cloud[-256, 2]])
    cos_theta = dy / norm
    sin_theta = dz / norm
    rotation_matrix = np.array(
        [[1, 0, 0], [0, cos_theta, -sin_theta], [0, sin_theta, cos_theta]]
    )
    processed = (rotation_matrix @ (point_cloud - start_points).T).T
    invalid = (
        (processed[:, 1] > -0.02)
        | (processed[:, 2] > 1.8)
        | (processed[:, 0] > 1)
        | (processed[:, 0] < -1)
    )
    processed[invalid, :] = -start_points
    processed = (rotation_matrix.T @ processed.T).T + start_points
    processed = processed[:, [0, 2, 1]]
    return processed * [0.1, -0.1, 0.1]


def ensure_dirs(*paths):
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def sample_ids(source_dir):
    return sorted(path.name[: -len("_depth.png")] for path in Path(source_dir).glob("*_depth.png"))


def require_sample_files(source_dir, sample_id, include_mask=False):
    suffixes = ["_depth.png", "_info_depth.yaml", "_pose.txt", "_image_4.png"]
    if include_mask:
        suffixes.append("_mask.png")
    missing = [str(Path(source_dir) / f"{sample_id}{suffix}") for suffix in suffixes if not (Path(source_dir) / f"{sample_id}{suffix}").is_file()]
    if missing:
        raise FileNotFoundError("Missing Eyecandies sample files:\n" + "\n".join(missing))


def export_normal_split(source_dir, target_split_dir, max_samples=None):
    rgb_dir = Path(target_split_dir) / "good" / "rgb"
    xyz_dir = Path(target_split_dir) / "good" / "xyz"
    ensure_dirs(rgb_dir, xyz_dir)
    ids = sample_ids(source_dir)
    if max_samples is not None:
        ids = ids[: max(max_samples, 0)]
    for target_index, source_id in enumerate(ids):
        require_sample_files(source_dir, source_id)
        point_cloud = depth_to_pointcloud(
            Path(source_dir) / f"{source_id}_depth.png",
            Path(source_dir) / f"{source_id}_info_depth.yaml",
            Path(source_dir) / f"{source_id}_pose.txt",
            FOCAL_LENGTH,
        )
        point_cloud = remove_point_cloud_background(point_cloud).reshape(512, 512, 3)
        target_id = f"{target_index:03d}"
        tifffile.imwrite(xyz_dir / f"{target_id}.tiff", point_cloud.astype(np.float32))
        copyfile(
            Path(source_dir) / f"{source_id}_image_4.png",
            rgb_dir / f"{target_id}.png",
        )
    return len(ids)


def export_test_split(source_dir, target_test_dir, max_samples=None):
    for defect_type in ("good", "bad"):
        ensure_dirs(
            Path(target_test_dir) / defect_type / "rgb",
            Path(target_test_dir) / defect_type / "xyz",
            Path(target_test_dir) / defect_type / "gt",
        )

    ids = sample_ids(source_dir)
    if max_samples is not None:
        ids = ids[: max(max_samples, 0)]
    counters = {"good": 0, "bad": 0}
    for source_id in ids:
        require_sample_files(source_dir, source_id, include_mask=True)
        mask_path = Path(source_dir) / f"{source_id}_mask.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Unable to read Eyecandies mask: {mask_path}")
        defect_type = "bad" if np.any(mask) else "good"
        target_id = f"{counters[defect_type]:03d}"
        counters[defect_type] += 1

        point_cloud = depth_to_pointcloud(
            Path(source_dir) / f"{source_id}_depth.png",
            Path(source_dir) / f"{source_id}_info_depth.yaml",
            Path(source_dir) / f"{source_id}_pose.txt",
            FOCAL_LENGTH,
        )
        point_cloud = remove_point_cloud_background(point_cloud).reshape(512, 512, 3)
        target_dir = Path(target_test_dir) / defect_type
        tifffile.imwrite(
            target_dir / "xyz" / f"{target_id}.tiff",
            point_cloud.astype(np.float32),
        )
        cv2.imwrite(str(target_dir / "gt" / f"{target_id}.png"), mask)
        copyfile(
            Path(source_dir) / f"{source_id}_image_4.png",
            target_dir / "rgb" / f"{target_id}.png",
        )
    return len(ids)


def write_marker(target_dir, source_dir, classes, counts):
    marker = {
        "dataset": "Eyecandies",
        "preprocessor": "OCCN",
        "source": str(source_dir),
        "classes": list(classes),
        "sample_counts": counts,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (target_dir / ".occn_preprocessed.json").write_text(
        json.dumps(marker, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Convert the official Eyecandies release to the OCCN layout."
    )
    parser.add_argument(
        "--source_dir",
        default=str(OCCN_ROOT / "datasets" / "raw" / "eyecandies"),
        help="Original Eyecandies dataset root.",
    )
    parser.add_argument(
        "--target_dir",
        default=str(OCCN_ROOT / "datasets" / "eyecandies"),
        help="Output root for the processed dataset.",
    )
    parser.add_argument(
        "--classes", nargs="+", default=list(DEFAULT_CLASSES), help="Classes to convert."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into a non-empty target directory.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional per-split sample limit for a smoke test.",
    )
    args = parser.parse_args()

    source_dir = Path(args.source_dir).expanduser().resolve()
    target_dir = Path(args.target_dir).expanduser().resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Eyecandies source directory not found: {source_dir}")
    if source_dir == target_dir:
        raise ValueError("Eyecandies conversion requires distinct source and target directories.")
    if target_dir.exists() and any(target_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Target directory is not empty: {target_dir}. "
            "Use a fresh directory or pass --overwrite."
        )
    target_dir.mkdir(parents=True, exist_ok=True)

    counts = {}
    for class_name in args.classes:
        class_source = source_dir / class_name
        if not class_source.is_dir():
            raise FileNotFoundError(f"Eyecandies class directory not found: {class_source}")
        class_target = target_dir / class_name
        train_count = export_normal_split(
            class_source / "train" / "data",
            class_target / "train",
            max_samples=args.max_samples,
        )
        validation_count = export_normal_split(
            class_source / "val" / "data",
            class_target / "validation",
            max_samples=args.max_samples,
        )
        test_count = export_test_split(
            class_source / "test_public" / "data",
            class_target / "test",
            max_samples=args.max_samples,
        )
        counts[class_name] = {
            "train": train_count,
            "validation": validation_count,
            "test": test_count,
        }
        print(
            f"Converted {class_name}: train={train_count}, "
            f"validation={validation_count}, test={test_count}."
        )

    write_marker(target_dir, source_dir, args.classes, counts)
    print(f"Eyecandies preprocessing completed: {target_dir}")


if __name__ == "__main__":
    main()
