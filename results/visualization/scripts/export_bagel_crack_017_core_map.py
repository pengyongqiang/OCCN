from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
ASSET_ROOT = SCRIPT_DIR.parent
OCCN_ROOT = ASSET_ROOT.parents[1]
CODE_ROOT = OCCN_ROOT / "code"
for path in [CODE_ROOT, OCCN_ROOT, SCRIPT_DIR]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluate_occn_variants import component_maps, load_models, load_split_file, variant_maps  # noqa: E402
from models.dataset import get_data_loader  # noqa: E402
from models.features import MultimodalFeatures  # noqa: E402
from select_qualitative_evidence_cases import build_support_memories_one_pass, load_cached_stats  # noqa: E402
from src.run_occn_eval import PIX, make_smoother, residual, rgb_observable_foreground_mask, set_seeds  # noqa: E402


OCCN_CMAP = np.asarray(
    [
        [0x00, 0x00, 0x00],
        [0x00, 0x10, 0x60],
        [0x00, 0x6D, 0xFF],
        [0x19, 0xD8, 0xFF],
        [0x60, 0xFF, 0x4F],
        [0xFF, 0xF1, 0x2A],
        [0xF2, 0x4A, 0x00],
        [0x7A, 0x00, 0x00],
    ],
    dtype=np.float32,
)
OCCN_STOPS = np.asarray([0.00, 0.08, 0.24, 0.42, 0.58, 0.72, 0.86, 1.00], dtype=np.float32)


def default_output_dir() -> Path:
    paper_root = OCCN_ROOT / "mypaper"
    if paper_root.is_dir():
        for candidate in paper_root.iterdir():
            if candidate.is_dir() and (candidate / "bagel_crack_017_rgb.png").is_file():
                return candidate
    return paper_root / "figure_exports"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the true OCCN map for bagel crack 017.")
    parser.add_argument(
        "--sample_rgb",
        type=Path,
        default=OCCN_ROOT / "datasets" / "mvtec3d" / "bagel" / "test" / "crack" / "rgb" / "017.png",
    )
    parser.add_argument("--class_name", default="bagel")
    parser.add_argument(
        "--modality",
        choices=["RG", "R", "G"],
        default="RG",
        help="RG is modality-complete; R/G are missing-modality branches.",
    )
    parser.add_argument("--dataset_path", type=Path, default=OCCN_ROOT / "datasets" / "mvtec3d")
    parser.add_argument(
        "--checkpoint_folder",
        type=Path,
        default=OCCN_ROOT / "checkpoints" / "mvtec3d_miiad_seed42_250ep_pointnet2" / "r70",
    )
    parser.add_argument(
        "--train_split_dir",
        type=Path,
        default=OCCN_ROOT / "splits" / "mvtec3d_miiad_seed42" / "r70" / "both_missing" / "train",
    )
    parser.add_argument(
        "--stats_csv",
        type=Path,
        default=OCCN_ROOT / "results" / "visualization" / "data" / "mvtec3d_r70_both_missing_component_stats.csv",
    )
    parser.add_argument("--stats_json", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=default_output_dir())
    parser.add_argument("--output_name", default="bagel_crack_017_occn_fusion_map.png")
    parser.add_argument("--output_size", type=int, default=1312)
    parser.add_argument("--save_raw", action="store_true", help="Also save the raw OCCN score map and metadata.")
    parser.add_argument("--epochs_no", type=int, default=250)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--missing_rate", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory_resolution", type=int, choices=[28, 224], default=28)
    parser.add_argument("--memory_max_tokens", type=int, default=20000)
    parser.add_argument("--memory_pixels_per_image", type=int, default=512)
    parser.add_argument("--memory_chunk_size", type=int, default=4096)
    parser.add_argument("--rgb_support_power", type=float, default=2.0)
    parser.add_argument("--xyz_support_power", type=float, default=1.0)
    parser.add_argument("--softmax_temperature", type=float, default=0.25)
    parser.add_argument("--cvar_frac", type=float, default=0.01)
    parser.add_argument("--rgb_foreground_image_only", action="store_true", default=True)
    parser.add_argument("--rgb_foreground_border", type=int, default=10)
    parser.add_argument("--rgb_foreground_k", type=float, default=3.0)
    parser.add_argument("--rgb_foreground_min_threshold", type=float, default=0.05)
    parser.add_argument("--rgb_foreground_dilate", type=int, default=9)
    parser.add_argument("--disable_progress", action="store_true", default=True)
    return parser.parse_args()


def as_core_args(args: argparse.Namespace) -> argparse.Namespace:
    payload = vars(args).copy()
    for key in ["sample_rgb", "dataset_path", "checkpoint_folder", "train_split_dir", "stats_csv", "stats_json", "output_dir"]:
        if payload.get(key) is not None:
            payload[key] = str(payload[key])
    return argparse.Namespace(**payload)


def valid_3d_mask(pc: torch.Tensor) -> np.ndarray:
    arr = pc.detach().cpu()[0].numpy()
    if arr.ndim != 3:
        raise ValueError(f"Unexpected point-cloud tensor shape: {arr.shape}")
    if arr.shape[-1] == 3:
        return (np.abs(arr).sum(axis=-1) > 1e-8).astype(np.float32)
    if arr.shape[0] == 3:
        return (np.abs(arr).sum(axis=0) > 1e-8).astype(np.float32)
    raise ValueError(f"Unexpected point-cloud tensor shape: {arr.shape}")


def complete_modality_map(feature_extractor, cfm_2dto3d, cfm_3dto2d, smooth, rgb, pc) -> torch.Tensor:
    rgb_patch, xyz_patch = feature_extractor.get_features_maps(rgb, pc)
    xyz_mask = xyz_patch.sum(axis=-1) == 0
    rgb_from_xyz = cfm_3dto2d(xyz_patch)
    xyz_from_rgb = cfm_2dto3d(rgb_patch)
    s_3d = residual(xyz_from_rgb, xyz_patch)
    s_2d = residual(rgb_from_xyz, rgb_patch)
    s_3d[xyz_mask] = 0
    s_2d[xyz_mask] = 0
    return smooth((s_2d * s_3d).reshape(PIX, PIX)).clamp_min(0)


def resize_float(array: np.ndarray, size: int, *, nearest: bool = False) -> np.ndarray:
    if array.shape == (size, size):
        return array.astype(np.float32, copy=False)
    image = Image.fromarray(array.astype(np.float32), mode="F")
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BICUBIC
    return np.asarray(image.resize((size, size), resample=resample), dtype=np.float32)


def colorize_occn(score: np.ndarray, mask: np.ndarray, size: int) -> np.ndarray:
    score = np.nan_to_num(score.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mask = (mask.astype(np.float32) > 0.5).astype(np.float32)
    valid_values = score[mask > 0.5]
    if valid_values.size == 0:
        raise ValueError("No valid foreground pixels were found for colorization.")
    hi = float(np.percentile(valid_values, 99.5))
    lo = float(np.percentile(valid_values, 1.0))
    if hi <= lo:
        hi = float(valid_values.max())
        lo = float(valid_values.min())
    normalized = np.clip((score - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
    normalized *= mask
    normalized = resize_float(normalized, size)
    mask_hi = resize_float(mask, size, nearest=True) > 0.5

    flat = normalized.reshape(-1)
    channels = [np.interp(flat, OCCN_STOPS, OCCN_CMAP[:, c]) for c in range(3)]
    rgb = np.stack(channels, axis=1).reshape(size, size, 3)
    rgb[~mask_hi] = 0.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def find_sample(args: argparse.Namespace):
    target = args.sample_rgb.resolve()
    loader = get_data_loader(
        "test",
        class_name=args.class_name,
        img_size=PIX,
        dataset_path=str(args.dataset_path),
        batch_size=1,
        shuffle=False,
    )
    for idx, ((rgb, pc, depth), gt, label, rgb_path) in enumerate(loader):
        path = Path(rgb_path[0]).resolve()
        if path == target:
            return idx, rgb, pc, depth, gt, label, rgb_path[0]
    raise FileNotFoundError(f"Sample is not present in the test loader: {target}")


def main() -> None:
    args = parse_args()
    core_args = as_core_args(args)
    set_seeds(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    branch_name = {"RG": "modality-complete", "R": "RGB-only", "G": "3D-only"}[args.modality]
    print(f"Using device: {device}", flush=True)
    print(f"Sample: {args.sample_rgb}", flush=True)
    print(f"Branch: {args.modality} ({branch_name})", flush=True)

    feature_extractor = MultimodalFeatures()
    feature_extractor.train()
    cfm_2dto3d, cfm_3dto2d = load_models(core_args, args.class_name, device)
    smooth = make_smoother(device)

    rgb_memory = xyz_memory = stats = None
    if args.modality in {"R", "G"}:
        train_split = load_split_file(str(args.train_split_dir), args.class_name)
        train_rgb_indices = train_split.get("rgb_available") if train_split else None
        train_pc_indices = train_split.get("pc_available") if train_split else None
        stats = load_cached_stats(args, args.class_name)
        if stats is None:
            raise FileNotFoundError(f"Cached component statistics were not found in {args.stats_csv}.")
        # Match the evaluation pipeline for missing-modality branches, without
        # saving or reusing a normal-memory cache.
        rgb_memory, xyz_memory = build_support_memories_one_pass(
            core_args,
            args.class_name,
            feature_extractor,
            device,
            train_rgb_indices,
            train_pc_indices,
        )

    idx, rgb, pc, _depth, _gt, label, matched_path = find_sample(args)
    print(f"Matched test-loader index: {idx}; label={int(label.item())}; path={matched_path}", flush=True)
    rgb = rgb.to(device)
    pc = pc.to(device)

    with torch.no_grad():
        if args.modality == "RG":
            occn_map = complete_modality_map(feature_extractor, cfm_2dto3d, cfm_3dto2d, smooth, rgb, pc)
            foreground = None
        else:
            maps = component_maps(core_args, feature_extractor, cfm_2dto3d, cfm_3dto2d, smooth, rgb_memory, xyz_memory, rgb, pc)
            foreground = rgb_observable_foreground_mask(
                rgb,
                border=args.rgb_foreground_border,
                k=args.rgb_foreground_k,
                min_threshold=args.rgb_foreground_min_threshold,
                dilate=args.rgb_foreground_dilate,
            )
            variants = variant_maps(maps, stats, core_args, foreground)
            occn_map = variants["occn"]["map"][args.modality]

    score = occn_map.detach().float().cpu().numpy()
    mask = foreground.detach().float().cpu().numpy() if args.modality == "R" else valid_3d_mask(pc)

    rendered = colorize_occn(score, mask, args.output_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / args.output_name
    Image.fromarray(rendered).save(out_path, dpi=(300, 300))
    print(f"Saved: {out_path}", flush=True)

    if args.save_raw:
        raw_path = out_path.with_suffix(".npy")
        np.save(raw_path, score.astype(np.float32))
        meta_path = out_path.with_suffix(".json")
        meta = {
            "source": "OCCN core inference",
            "class_name": args.class_name,
            "sample_rgb": str(args.sample_rgb),
            "matched_test_loader_index": int(idx),
            "branch": args.modality,
            "output_size": int(args.output_size),
            "checkpoint_folder": str(args.checkpoint_folder),
            "train_split_dir": str(args.train_split_dir),
            "stats_csv": str(args.stats_csv),
            "stats_json": str(args.stats_json),
            "score_min": float(np.min(score)),
            "score_max": float(np.max(score)),
            "score_p99_5_valid": float(np.percentile(score[mask > 0.5], 99.5)),
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved raw score: {raw_path}", flush=True)
        print(f"Saved metadata: {meta_path}", flush=True)


if __name__ == "__main__":
    main()
