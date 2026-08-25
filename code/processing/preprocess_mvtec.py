import argparse
import json
import math
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import open3d as o3d
import tifffile as tiff
from PIL import Image

OCCN_ROOT = Path(os.environ.get("OCCN_ROOT", Path(__file__).resolve().parents[2])).resolve()
CODE_ROOT = OCCN_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import utils.mvtec3d_utils as mvt_util


DEFAULT_CLASSES = (
    "bagel",
    "cable_gland",
    "carrot",
    "cookie",
    "dowel",
    "foam",
    "peach",
    "potato",
    "rope",
    "tire",
)


def get_edges_of_pc(organized_pc):
    edge_slices = (
        organized_pc[:10, :, :],
        organized_pc[-10:, :, :],
        organized_pc[:, :10, :],
        organized_pc[:, -10:, :],
    )
    unorganized_edges_pc = np.concatenate(
        [edge.reshape(-1, edge.shape[-1]) for edge in edge_slices], axis=0
    )
    return unorganized_edges_pc[np.any(unorganized_edges_pc != 0, axis=1)]


def get_plane_eq(unorganized_pc, ransac_n_pts=50):
    if len(unorganized_pc) < ransac_n_pts:
        return None
    o3d_pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(unorganized_pc))
    plane_model, _ = o3d_pc.segment_plane(
        distance_threshold=0.004,
        ransac_n=ransac_n_pts,
        num_iterations=1000,
    )
    return plane_model


def remove_plane(organized_pc, organized_rgb, distance_threshold=0.005):
    unorganized_pc = mvt_util.organized_pc_to_unorganized_pc(organized_pc)
    unorganized_rgb = mvt_util.organized_pc_to_unorganized_pc(organized_rgb)
    clean_pc = unorganized_pc.copy()
    clean_rgb = unorganized_rgb.copy()

    plane_model = get_plane_eq(get_edges_of_pc(organized_pc))
    if plane_model is None:
        return clean_pc.reshape(organized_pc.shape), clean_rgb.reshape(organized_rgb.shape)
    homogeneous_pc = np.hstack((clean_pc, np.ones((clean_pc.shape[0], 1))))
    distances = np.abs(np.dot(np.asarray(plane_model), homogeneous_pc.T))
    plane_indices = np.flatnonzero(distances < distance_threshold)
    clean_pc[plane_indices] = 0
    clean_rgb[plane_indices] = 0
    return clean_pc.reshape(organized_pc.shape), clean_rgb.reshape(organized_rgb.shape)


def connected_components_cleaning(organized_pc, organized_rgb, image_path):
    unorganized_pc = mvt_util.organized_pc_to_unorganized_pc(organized_pc)
    unorganized_rgb = mvt_util.organized_pc_to_unorganized_pc(organized_rgb)
    nonzero_indices = np.flatnonzero(np.any(unorganized_pc != 0, axis=1))
    if len(nonzero_indices) == 0:
        raise RuntimeError(f"No foreground points remain after plane removal: {image_path}")

    valid_pc = unorganized_pc[nonzero_indices]
    o3d_pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(valid_pc))
    labels = np.asarray(
        o3d_pc.cluster_dbscan(eps=0.006, min_points=30, print_progress=False)
    )
    cluster_ids, cluster_sizes = np.unique(labels, return_counts=True)
    non_noise = cluster_ids >= 0
    if np.any(non_noise):
        cluster_ids = cluster_ids[non_noise]
        cluster_sizes = cluster_sizes[non_noise]
        largest_cluster_id = cluster_ids[np.argmax(cluster_sizes)]
        remove_local = np.flatnonzero(labels != largest_cluster_id)
        remove_original = nonzero_indices[remove_local]
        unorganized_pc[remove_original] = 0
        unorganized_rgb[remove_original] = 0

    return unorganized_pc.reshape(organized_pc.shape), unorganized_rgb.reshape(organized_rgb.shape)


def roundup_next_100(value):
    return int(math.ceil(value / 100.0)) * 100


def pad_cropped_pc(cropped_pc):
    orig_h, orig_w = cropped_pc.shape[:2]
    large_side = max(roundup_next_100(orig_h), roundup_next_100(orig_w))
    top = (large_side - orig_h) // 2
    bottom = large_side - top - orig_h
    left = (large_side - orig_w) // 2
    right = large_side - left - orig_w
    return np.pad(
        cropped_pc,
        pad_width=((top, bottom), (left, right), (0, 0)),
        mode="constant",
    )


def preprocess_pc(source_tiff, target_tiff):
    organized_pc = mvt_util.read_tiff_organized_pc(source_tiff)
    rgb_path = source_tiff.parent.parent / "rgb" / f"{source_tiff.stem}.png"
    if not rgb_path.is_file():
        raise FileNotFoundError(f"Paired RGB image not found for {source_tiff}: {rgb_path}")
    organized_rgb = np.asarray(Image.open(rgb_path).convert("RGB"))

    planeless_pc, planeless_rgb = remove_plane(organized_pc, organized_rgb)
    padded_pc = pad_cropped_pc(planeless_pc)
    padded_rgb = pad_cropped_pc(planeless_rgb)
    cleaned_pc, _ = connected_components_cleaning(
        padded_pc, padded_rgb, source_tiff
    )

    target_tiff.parent.mkdir(parents=True, exist_ok=True)
    tiff.imwrite(target_tiff, cleaned_pc.astype(np.float32))


def selected_class_roots(source_dir, classes):
    roots = []
    for class_name in classes:
        class_root = source_dir / class_name
        if not class_root.is_dir():
            raise FileNotFoundError(f"MVTec 3D-AD class directory not found: {class_root}")
        roots.append(class_root)
    return roots


def copy_non_tiff_files(class_roots, source_dir, target_dir, overwrite):
    copied = 0
    for class_root in class_roots:
        for source_path in class_root.rglob("*"):
            if not source_path.is_file() or source_path.suffix.lower() in {".tif", ".tiff"}:
                continue
            target_path = target_dir / source_path.relative_to(source_dir)
            if target_path.exists() and not overwrite:
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, target_path)
            copied += 1
    return copied


def write_marker(target_dir, source_dir, classes, processed_files, inplace):
    marker = {
        "dataset": "MVTec 3D-AD",
        "preprocessor": "OCCN",
        "source": str(source_dir),
        "inplace": bool(inplace),
        "classes": list(classes),
        "processed_tiff_files": int(processed_files),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (target_dir / ".occn_preprocessed.json").write_text(
        json.dumps(marker, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess MVTec 3D-AD point clouds for OCCN."
    )
    parser.add_argument(
        "--source_dir",
        default=str(OCCN_ROOT / "datasets" / "raw" / "mvtec3d"),
        help="Extracted official MVTec 3D-AD root.",
    )
    parser.add_argument(
        "--target_dir",
        default=str(OCCN_ROOT / "datasets" / "mvtec3d"),
        help="Output root for the processed dataset.",
    )
    parser.add_argument(
        "--classes", nargs="+", default=list(DEFAULT_CLASSES), help="Classes to process."
    )
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Process the source dataset in place. This is destructive and must be explicit.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing files in the target directory.",
    )
    parser.add_argument(
        "--max_files",
        type=int,
        default=None,
        help="Optional TIFF limit for a smoke test.",
    )
    args = parser.parse_args()

    source_dir = Path(args.source_dir).expanduser().resolve()
    target_dir = source_dir if args.inplace else Path(args.target_dir).expanduser().resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"MVTec 3D-AD source directory not found: {source_dir}")
    if not args.inplace and source_dir == target_dir:
        raise ValueError("Use --inplace explicitly when source_dir and target_dir are identical.")
    if not args.inplace and target_dir.exists() and any(target_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Target directory is not empty: {target_dir}. "
            "Use a fresh directory or pass --overwrite."
        )

    class_roots = selected_class_roots(source_dir, args.classes)
    target_dir.mkdir(parents=True, exist_ok=True)
    if not args.inplace:
        copied = copy_non_tiff_files(
            class_roots, source_dir, target_dir, overwrite=args.overwrite
        )
        print(f"Copied {copied} RGB, mask, calibration, and metadata files.")

    tiff_paths = sorted(
        path
        for class_root in class_roots
        for path in class_root.rglob("*.tiff")
    )
    if args.max_files is not None:
        tiff_paths = tiff_paths[: max(args.max_files, 0)]
    print(f"Found {len(tiff_paths)} TIFF files in {source_dir}.")
    for index, source_tiff in enumerate(tiff_paths, start=1):
        target_tiff = source_tiff if args.inplace else target_dir / source_tiff.relative_to(source_dir)
        preprocess_pc(source_tiff, target_tiff)
        if index % 50 == 0 or index == len(tiff_paths):
            print(f"Processed {index}/{len(tiff_paths)} TIFF files.")

    write_marker(
        target_dir,
        source_dir,
        args.classes,
        processed_files=len(tiff_paths),
        inplace=args.inplace,
    )
    print(f"MVTec 3D-AD preprocessing completed: {target_dir}")


if __name__ == "__main__":
    main()
