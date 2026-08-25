import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
OCCN_ROOT = Path(os.environ.get("OCCN_ROOT", SCRIPT_DIR.parent)).resolve()
if str(OCCN_ROOT) not in sys.path:
    sys.path.insert(0, str(OCCN_ROOT))

from evaluate_occn_variants import build_support_memories, load_split_file, norm_map
from models.dataset import get_data_loader
from models.features import MultimodalFeatures
from src.run_occn_eval import (
    PIX,
    load_models,
    make_smoother,
    memory_map_from_tokens,
    image_score_from_map,
    residual,
    rgb_tokens_from_patch,
    set_seeds,
    xyz_tokens_from_patch,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Profile OCCN storage and route-wise scoring latency."
    )
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--checkpoint_folder", required=True)
    parser.add_argument("--train_split_dir", required=True)
    parser.add_argument("--class_name", default="bagel")
    parser.add_argument("--output_folder", required=True)
    parser.add_argument("--epochs_no", type=int, default=250)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory_resolution", type=int, choices=[28, 224], default=28)
    parser.add_argument("--memory_max_tokens", type=int, default=20000)
    parser.add_argument("--memory_pixels_per_image", type=int, default=512)
    parser.add_argument("--memory_chunk_size", type=int, default=4096)
    parser.add_argument("--rgb_support_power", type=float, default=2.0)
    parser.add_argument("--xyz_support_power", type=float, default=1.0)
    parser.add_argument("--softmax_temperature", type=float, default=0.25)
    parser.add_argument("--topk_frac", type=float, default=0.01)
    parser.add_argument("--cvar_frac", type=float, default=0.01)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--disable_progress", action="store_true")
    return parser.parse_args()


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def tensor_mb(tensor):
    return tensor.numel() * tensor.element_size() / (1024.0**2)


def benchmark(fn, warmup, repeats, device):
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)

        samples = []
        for _ in range(repeats):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            fn()
            torch.cuda.synchronize(device)
            samples.append((time.perf_counter() - start) * 1000.0)

    return {
        "mean": statistics.fmean(samples),
        "std": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "median": statistics.median(samples),
    }


def main():
    args = parse_args()
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("Computational-cost profiling must run on CUDA.")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    set_seeds(args.seed)
    torch.backends.cudnn.benchmark = False

    split = load_split_file(args.train_split_dir, args.class_name)
    complete_indices = split.get("complete") if split else None
    rgb_indices = split.get("rgb_available") if split else None
    pc_indices = split.get("pc_available") if split else None
    if complete_indices is not None and not complete_indices:
        raise RuntimeError("The selected split contains no complete normal sample.")

    feature_extractor = MultimodalFeatures().to(device).eval()
    cfm_2dto3d, cfm_3dto2d = load_models(args, args.class_name, device)
    smooth = make_smoother(device)

    memory_args = SimpleNamespace(**vars(args))
    rgb_memory, xyz_memory = build_support_memories(
        memory_args,
        args.class_name,
        feature_extractor,
        device,
        rgb_indices=rgb_indices,
        pc_indices=pc_indices,
    )
    if rgb_memory.shape[0] != args.memory_max_tokens:
        raise RuntimeError(
            f"RGB memory contains {rgb_memory.shape[0]} tokens, expected {args.memory_max_tokens}."
        )
    if xyz_memory.shape[0] != args.memory_max_tokens:
        raise RuntimeError(
            f"3D memory contains {xyz_memory.shape[0]} tokens, expected {args.memory_max_tokens}."
        )

    sample_loader = get_data_loader(
        "train",
        class_name=args.class_name,
        img_size=PIX,
        dataset_path=args.dataset_path,
        batch_size=1,
        shuffle=False,
        indices=complete_indices[:1] if complete_indices is not None else None,
    )
    (rgb, pc, _depth), _label = next(iter(sample_loader))
    rgb = rgb.to(device)
    pc = pc.to(device)
    with torch.inference_mode():
        rgb_patch, xyz_patch = feature_extractor.get_features_maps(rgb, pc)
    rgb_patch = rgb_patch.detach()
    xyz_patch = xyz_patch.detach()
    xyz_mask = xyz_patch.sum(dim=-1) == 0

    # Feature extraction is intentionally excluded: the experiment isolates
    # OCCN's evidence construction, memory retrieval, and evidence fusion.
    del feature_extractor, rgb, pc
    torch.cuda.empty_cache()

    unit_stat = {"quantile_scale": 1.0, "q95": 1.0}

    def calibrated_fusion(cycle_map, memory_map):
        cycle = norm_map(cycle_map, unit_stat)
        memory = norm_map(memory_map, unit_stat)
        z_cycle = image_score_from_map(cycle, "cfm_max", args.cvar_frac)
        z_memory = image_score_from_map(memory, "cfm_max", args.cvar_frac)
        response_weights = torch.softmax(
            torch.stack([z_cycle, z_memory]) / args.softmax_temperature,
            dim=0,
        )

        cycle_flat = cycle.reshape(-1)
        memory_flat = memory.reshape(-1)
        k = max(1, int(round(cycle_flat.numel() * args.topk_frac)))
        cycle_mask = torch.zeros_like(cycle_flat, dtype=torch.bool)
        memory_mask = torch.zeros_like(memory_flat, dtype=torch.bool)
        cycle_mask[torch.topk(cycle_flat, k).indices] = True
        memory_mask[torch.topk(memory_flat, k).indices] = True
        union = (cycle_mask | memory_mask).sum().clamp_min(1)
        agreement = (cycle_mask & memory_mask).sum() / union

        prior_weights = cycle.new_tensor([0.5, 0.5])
        weights = (1.0 - agreement) * prior_weights + agreement * response_weights
        return weights[0] * cycle + weights[1] * memory

    def complete_mapping():
        rgb_from_xyz = cfm_3dto2d(xyz_patch)
        xyz_from_rgb = cfm_2dto3d(rgb_patch)
        score_3d = residual(xyz_from_rgb, xyz_patch)
        score_2d = residual(rgb_from_xyz, rgb_patch)
        score_3d = score_3d.masked_fill(xyz_mask, 0)
        score_2d = score_2d.masked_fill(xyz_mask, 0)
        return smooth((score_2d * score_3d).reshape(PIX, PIX)).clamp_min(0)

    def rgb_cycle_mapping():
        reconstructed = cfm_3dto2d(cfm_2dto3d(rgb_patch))
        return smooth(residual(reconstructed, rgb_patch).reshape(PIX, PIX)).clamp_min(0)

    def xyz_cycle_mapping():
        reconstructed = cfm_2dto3d(cfm_3dto2d(xyz_patch))
        score = residual(reconstructed, xyz_patch).masked_fill(xyz_mask, 0)
        return smooth(score.reshape(PIX, PIX)).clamp_min(0)

    def rgb_retrieval():
        return memory_map_from_tokens(
            rgb_tokens_from_patch(rgb_patch, args.memory_resolution),
            rgb_memory,
            smooth,
            args.memory_resolution,
            args.memory_chunk_size,
            args.rgb_support_power,
        ).clamp_min(0)

    def xyz_retrieval():
        score = memory_map_from_tokens(
            xyz_tokens_from_patch(xyz_patch, args.memory_resolution),
            xyz_memory,
            smooth,
            args.memory_resolution,
            args.memory_chunk_size,
            args.xyz_support_power,
        ).clamp_min(0)
        return score.masked_fill(xyz_mask.reshape(PIX, PIX), 0)

    with torch.inference_mode():
        complete_map = complete_mapping()
        rgb_cycle_map = rgb_cycle_mapping()
        xyz_cycle_map = xyz_cycle_mapping()
        rgb_memory_map = rgb_retrieval()
        xyz_memory_map = xyz_retrieval()

    def complete_calibration():
        return norm_map(complete_map, unit_stat)

    def rgb_calibration_fusion():
        return calibrated_fusion(rgb_cycle_map, rgb_memory_map)

    def xyz_calibration_fusion():
        return calibrated_fusion(xyz_cycle_map, xyz_memory_map)

    def complete_total():
        return norm_map(complete_mapping(), unit_stat)

    def rgb_total():
        return calibrated_fusion(rgb_cycle_mapping(), rgb_retrieval())

    def xyz_total():
        return calibrated_fusion(xyz_cycle_mapping(), xyz_retrieval())

    route_specs = [
        ("RGB+3D", complete_mapping, None, complete_calibration, complete_total),
        ("RGB-only", rgb_cycle_mapping, rgb_retrieval, rgb_calibration_fusion, rgb_total),
        ("3D-only", xyz_cycle_mapping, xyz_retrieval, xyz_calibration_fusion, xyz_total),
    ]

    hardware = torch.cuda.get_device_name(device)
    latency_rows = []
    for path, mapping_fn, retrieval_fn, fusion_fn, total_fn in route_specs:
        mapping = benchmark(mapping_fn, args.warmup, args.repeats, device)
        retrieval = (
            benchmark(retrieval_fn, args.warmup, args.repeats, device)
            if retrieval_fn is not None
            else None
        )
        fusion = benchmark(fusion_fn, args.warmup, args.repeats, device)
        total = benchmark(total_fn, args.warmup, args.repeats, device)
        latency_rows.append(
            {
                "hardware": hardware,
                "class_name": args.class_name,
                "input_resolution": PIX,
                "memory_tokens_per_modality": args.memory_max_tokens,
                "visible_path": path,
                "mapping_ms_mean": f"{mapping['mean']:.6f}",
                "mapping_ms_std": f"{mapping['std']:.6f}",
                "retrieval_ms_mean": "" if retrieval is None else f"{retrieval['mean']:.6f}",
                "retrieval_ms_std": "" if retrieval is None else f"{retrieval['std']:.6f}",
                "calibration_fusion_ms_mean": f"{fusion['mean']:.6f}",
                "calibration_fusion_ms_std": f"{fusion['std']:.6f}",
                "total_scoring_ms_mean": f"{total['mean']:.6f}",
                "total_scoring_ms_std": f"{total['std']:.6f}",
                "FPS": f"{1000.0 / total['mean']:.6f}",
            }
        )

    trainable_params = sum(p.numel() for p in cfm_2dto3d.parameters()) + sum(
        p.numel() for p in cfm_3dto2d.parameters()
    )
    rgb_mb = tensor_mb(rgb_memory)
    xyz_mb = tensor_mb(xyz_memory)
    storage_rows = [
        {
            "trainable_params": trainable_params,
            "trainable_params_M": f"{trainable_params / 1e6:.6f}",
            "memory_tokens_per_modality": args.memory_max_tokens,
            "rgb_feature_dim": rgb_memory.shape[1],
            "xyz_feature_dim": xyz_memory.shape[1],
            "dtype": str(rgb_memory.dtype).replace("torch.", ""),
            "rgb_memory_MB": f"{rgb_mb:.6f}",
            "xyz_memory_MB": f"{xyz_mb:.6f}",
            "total_memory_MB": f"{rgb_mb + xyz_mb:.6f}",
        }
    ]

    output = Path(args.output_folder)
    write_csv(
        output / "computational_storage.csv",
        storage_rows,
        [
            "trainable_params",
            "trainable_params_M",
            "memory_tokens_per_modality",
            "rgb_feature_dim",
            "xyz_feature_dim",
            "dtype",
            "rgb_memory_MB",
            "xyz_memory_MB",
            "total_memory_MB",
        ],
    )
    write_csv(
        output / "computational_latency.csv",
        latency_rows,
        [
            "hardware",
            "class_name",
            "input_resolution",
            "memory_tokens_per_modality",
            "visible_path",
            "mapping_ms_mean",
            "mapping_ms_std",
            "retrieval_ms_mean",
            "retrieval_ms_std",
            "calibration_fusion_ms_mean",
            "calibration_fusion_ms_std",
            "total_scoring_ms_mean",
            "total_scoring_ms_std",
            "FPS",
        ],
    )

    summary = {"storage": storage_rows, "latency": latency_rows}
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
