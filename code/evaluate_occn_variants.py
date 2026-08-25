import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
OCCN_ROOT = Path(os.environ.get("OCCN_ROOT", SCRIPT_DIR.parent)).resolve()
WORKSPACE_ROOT = OCCN_ROOT
if str(OCCN_ROOT) not in sys.path:
    sys.path.insert(0, str(OCCN_ROOT))

from models.dataset import get_data_loader, mvtec3d_classes
from models.features import MultimodalFeatures
from src.run_occn_eval import (
    EPS,
    PIX,
    both_missing_indices,
    cfm_metric_views,
    load_models,
    make_smoother,
    memory_map_from_tokens,
    missing_indices,
    residual,
    rgb_observable_foreground_mask,
    rgb_tokens_from_patch,
    set_seeds,
    xyz_tokens_from_patch,
)
from utils.metrics_utils import calculate_au_pro


EYECANDIES_CLASSES = [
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
]

METRIC_NAMES = ["I-AUROC", "AUPRO", "AUPRO@10%", "AUPRO@5%", "AUPRO@1%", "P-AUROC"]
CSV_METRIC_NAMES = {
    "I-AUROC": "I_AUROC",
    "AUPRO": "AUPRO",
    "AUPRO@10%": "AUPRO_10",
    "AUPRO@5%": "AUPRO_5",
    "AUPRO@1%": "AUPRO_1",
    "P-AUROC": "P_AUROC",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Strict split evaluation for OCCN evidence variants.")
    parser.add_argument("--dataset_path", default=str(WORKSPACE_ROOT / "datasets" / "mvtec3d"))
    parser.add_argument("--checkpoint_folder", default=str(OCCN_ROOT / "checkpoints" / "mvtec3d_0pct_50ep"))
    parser.add_argument("--train_split_dir", default="")
    parser.add_argument("--test_split_dir", default="")
    parser.add_argument("--classes", nargs="+", default=["bagel"])
    parser.add_argument("--all_classes", action="store_true")
    parser.add_argument("--eyecandies_classes", action="store_true")
    parser.add_argument("--output_folder", default=str(WORKSPACE_ROOT / "results" / "main_result" / "raw" / "variant_smoke"))
    parser.add_argument("--epochs_no", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--missing_rate", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory_resolution", type=int, choices=[28, 224], default=28)
    parser.add_argument("--memory_max_tokens", type=int, default=20000)
    parser.add_argument("--memory_pixels_per_image", type=int, default=512)
    parser.add_argument("--memory_chunk_size", type=int, default=4096)
    parser.add_argument("--rgb_support_power", type=float, default=2.0)
    parser.add_argument("--xyz_support_power", type=float, default=1.0)
    parser.add_argument("--softmax_temperature", type=float, default=0.25)
    parser.add_argument("--quantile_level", type=float, default=0.95)
    parser.add_argument("--cvar_frac", type=float, default=0.01)
    parser.add_argument("--topk_frac", type=float, default=0.01)
    parser.add_argument("--topk_fracs", nargs="+", type=float, default=[])
    parser.add_argument("--metric_conditions", nargs="+", default=[])
    parser.add_argument("--rgb_foreground_image_only", action="store_true")
    parser.add_argument("--rgb_foreground_border", type=int, default=10)
    parser.add_argument("--rgb_foreground_k", type=float, default=3.0)
    parser.add_argument("--rgb_foreground_min_threshold", type=float, default=0.05)
    parser.add_argument("--rgb_foreground_dilate", type=int, default=9)
    parser.add_argument("--include_completion_as_observation", action="store_true")
    parser.add_argument("--include_scale_ablation", action="store_true")
    parser.add_argument("--variants", nargs="+", default=[])
    parser.add_argument("--reliability_bootstrap_reps", type=int, default=512)
    parser.add_argument("--disable_progress", action="store_true")
    return parser.parse_args()


def load_split_file(split_dir, class_name):
    if not split_dir:
        return None
    path = Path(split_dir) / f"{class_name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def sample_tokens(tokens, max_count, seed):
    if tokens.shape[0] <= max_count:
        return tokens
    generator = torch.Generator(device=tokens.device)
    generator.manual_seed(seed)
    idx = torch.randperm(tokens.shape[0], generator=generator, device=tokens.device)[:max_count]
    return tokens[idx]


def train_loader_for(args, class_name, indices=None):
    return get_data_loader(
        "train",
        class_name=class_name,
        img_size=PIX,
        dataset_path=args.dataset_path,
        batch_size=1,
        shuffle=False,
        indices=indices,
    )


def build_support_memories(args, class_name, feature_extractor, device, rgb_indices=None, pc_indices=None):
    # Same-modality normal support sets are rebuilt from the selected normal
    # split. They are fixed memories for evaluation, not trainable parameters.
    rgb_chunks = []
    xyz_chunks = []
    rgb_loader = train_loader_for(args, class_name, rgb_indices)
    pc_loader = train_loader_for(args, class_name, pc_indices)
    with torch.no_grad():
        for (rgb, pc, _depth), _label in tqdm(
            rgb_loader,
            desc=f"variant rgb-memory {class_name}",
            leave=False,
            disable=args.disable_progress,
        ):
            rgb = rgb.to(device)
            pc = pc.to(device)
            rgb_patch, _xyz_patch = feature_extractor.get_features_maps(rgb, pc)
            r_tokens = rgb_tokens_from_patch(rgb_patch, args.memory_resolution)
            if args.memory_resolution == 224:
                r_tokens = sample_tokens(r_tokens, args.memory_pixels_per_image, args.seed)
            rgb_chunks.append(r_tokens.detach())

        for (rgb, pc, _depth), _label in tqdm(
            pc_loader,
            desc=f"variant xyz-memory {class_name}",
            leave=False,
            disable=args.disable_progress,
        ):
            rgb = rgb.to(device)
            pc = pc.to(device)
            _rgb_patch, xyz_patch = feature_extractor.get_features_maps(rgb, pc)
            g_tokens = xyz_tokens_from_patch(xyz_patch, args.memory_resolution)
            if args.memory_resolution == 224:
                g_tokens = sample_tokens(g_tokens, args.memory_pixels_per_image, args.seed + 1)
            xyz_chunks.append(g_tokens.detach())

    rgb_memory = sample_tokens(torch.cat(rgb_chunks, dim=0), args.memory_max_tokens, args.seed)
    xyz_memory = sample_tokens(torch.cat(xyz_chunks, dim=0), args.memory_max_tokens, args.seed + 1)
    return rgb_memory.contiguous(), xyz_memory.contiguous()


def component_maps(args, feature_extractor, cfm_2dto3d, cfm_3dto2d, smooth, rgb_memory, xyz_memory, rgb, pc):
    rgb_patch, xyz_patch = feature_extractor.get_features_maps(rgb, pc)
    xyz_mask = xyz_patch.sum(axis=-1) == 0

    rgb_from_xyz = cfm_3dto2d(xyz_patch)
    xyz_from_rgb = cfm_2dto3d(rgb_patch)
    # Shared evidence maps for all variants: complete cross-modal residual,
    # RGB/3D cycle evidence, and RGB/3D same-modality memory evidence.
    s_3d = residual(xyz_from_rgb, xyz_patch)
    s_2d = residual(rgb_from_xyz, rgb_patch)
    s_3d[xyz_mask] = 0
    s_2d[xyz_mask] = 0
    complete = smooth((s_2d * s_3d).reshape(PIX, PIX)).clamp_min(0)

    r_cycle = smooth(residual(cfm_3dto2d(cfm_2dto3d(rgb_patch)), rgb_patch).reshape(PIX, PIX)).clamp_min(0)
    g_cycle_flat = residual(cfm_2dto3d(cfm_3dto2d(xyz_patch)), xyz_patch)
    g_cycle_flat[xyz_mask] = 0
    g_cycle = smooth(g_cycle_flat.reshape(PIX, PIX)).clamp_min(0)

    r_support = memory_map_from_tokens(
        rgb_tokens_from_patch(rgb_patch, args.memory_resolution),
        rgb_memory,
        smooth,
        args.memory_resolution,
        args.memory_chunk_size,
        args.rgb_support_power,
    ).clamp_min(0)
    g_support = memory_map_from_tokens(
        xyz_tokens_from_patch(xyz_patch, args.memory_resolution),
        xyz_memory,
        smooth,
        args.memory_resolution,
        args.memory_chunk_size,
        args.xyz_support_power,
    ).clamp_min(0)
    g_support = g_support.clone()
    g_support.reshape(-1)[xyz_mask] = 0
    maps = {
        "RG": complete,
        "R_cycle": r_cycle,
        "R_support": r_support,
        "G_cycle": g_cycle,
        "G_support": g_support,
    }
    if args.include_completion_as_observation:
        # Diagnostic ablation: retrieve normal-memory evidence from the mapped
        # missing-modality features and fuse it with visible-modality memory evidence.
        g_pred_support = memory_map_from_tokens(
            xyz_tokens_from_patch(xyz_from_rgb, args.memory_resolution),
            xyz_memory,
            smooth,
            args.memory_resolution,
            args.memory_chunk_size,
            args.xyz_support_power,
        ).clamp_min(0)
        r_pred_support = memory_map_from_tokens(
            rgb_tokens_from_patch(rgb_from_xyz, args.memory_resolution),
            rgb_memory,
            smooth,
            args.memory_resolution,
            args.memory_chunk_size,
            args.rgb_support_power,
        ).clamp_min(0)
        r_pred_support = r_pred_support.clone()
        r_pred_support.reshape(-1)[xyz_mask] = 0
        maps["G_pred_support"] = g_pred_support
        maps["R_pred_support"] = r_pred_support
    return maps


def image_score(score, args):
    return float(cfm_metric_views(score, "cfm_max", args.cvar_frac)["image"])


def component_stats_for(
    args,
    class_name,
    feature_extractor,
    cfm_2dto3d,
    cfm_3dto2d,
    smooth,
    rgb_memory,
    xyz_memory,
    device,
    complete_indices=None,
    rgb_indices=None,
    pc_indices=None,
):
    # Complete-pair scores calibrate the RGB+3D path. Modality-available scores
    # calibrate cycle/memory evidence and estimate their paired reliability prior.
    rgb_keys = ["R_cycle", "R_support"]
    pc_keys = ["G_cycle", "G_support"]
    if args.include_completion_as_observation:
        rgb_keys.append("G_pred_support")
        pc_keys.append("R_pred_support")
    values = {key: [] for key in ["RG"] + rgb_keys + pc_keys}
    groups = [
        (["RG"], complete_indices, "RG"),
        (rgb_keys, rgb_indices, "R"),
        (pc_keys, pc_indices, "G"),
    ]
    with torch.no_grad():
        for keys, indices, tag in groups:
            loader = train_loader_for(args, class_name, indices)
            for (rgb, pc, _depth), _label in tqdm(
                loader,
                desc=f"variant stats {class_name} {tag}",
                leave=False,
                disable=args.disable_progress,
            ):
                rgb = rgb.to(device)
                pc = pc.to(device)
                maps = component_maps(args, feature_extractor, cfm_2dto3d, cfm_3dto2d, smooth, rgb_memory, xyz_memory, rgb, pc)
                for key in keys:
                    values[key].append(image_score(maps[key], args))
    stats = {}
    for key, vals in values.items():
        arr = np.asarray(vals, dtype=np.float64)
        quantile_scale = max(float(np.quantile(arr, args.quantile_level)), EPS)
        q99 = max(float(np.quantile(arr, 0.99)), quantile_scale + EPS)
        stats[key] = {
            "mean": float(np.mean(arr)),
            "std": max(float(np.std(arr)), EPS),
            "quantile_level": float(args.quantile_level),
            "quantile_scale": quantile_scale,
            # Kept as a compatibility alias for existing result readers.
            "q95": quantile_scale,
            "q99": q99,
        }

    def log_energy_margin(arr):
        quantile_scale = max(float(np.quantile(arr, args.quantile_level)), EPS)
        mean = max(float(np.mean(arr)), 0.0)
        return math.log(max(quantile_scale * quantile_scale - mean * mean, EPS))

    def attach_support_prior(first_key, support_key, seed_offset):
        first = np.asarray(values[first_key], dtype=np.float64)
        support = np.asarray(values[support_key], dtype=np.float64)
        if first.size != support.size:
            raise RuntimeError(f"Unpaired normal score arrays: {first_key}, {support_key}")

        delta = log_energy_margin(support) - log_energy_margin(first)
        rng = np.random.default_rng(args.seed + seed_offset)
        bootstrap_delta = []
        for _ in range(max(int(args.reliability_bootstrap_reps), 2)):
            indices = rng.integers(0, first.size, size=first.size)
            bootstrap_delta.append(
                log_energy_margin(support[indices]) - log_energy_margin(first[indices])
            )
        delta_se = max(float(np.std(bootstrap_delta, ddof=1)), EPS)
        z_score = delta / delta_se
        support_prior = 0.5 * (1.0 + math.erf(z_score / math.sqrt(2.0)))
        payload = {
            "bootstrap_support_prior": float(support_prior),
            "bootstrap_log_margin_delta": float(delta),
            "bootstrap_delta_se": float(delta_se),
        }
        stats[first_key].update(payload)

    attach_support_prior("R_cycle", "R_support", 1009)
    attach_support_prior("G_cycle", "G_support", 2018)
    if args.include_completion_as_observation:
        attach_support_prior("G_pred_support", "R_support", 3027)
        attach_support_prior("R_pred_support", "G_support", 4036)
    return stats


def norm_map(score, stat):
    return score / max(float(stat.get("quantile_scale", stat["q95"])), EPS)


def raw_norm_signal(score, stat, args):
    return image_score(norm_map(score, stat), args)


def raw_signal(score, _stat, args):
    return image_score(score, args)


def bootstrap_support_prior(first_stat):
    return float(first_stat["bootstrap_support_prior"])


def topk_overlap(a, b, frac=0.01):
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    k = max(1, int(round(a_flat.numel() * frac)))
    a_idx = torch.topk(a_flat, k).indices
    b_idx = torch.topk(b_flat, k).indices
    a_mask = torch.zeros_like(a_flat, dtype=torch.bool)
    b_mask = torch.zeros_like(b_flat, dtype=torch.bool)
    a_mask[a_idx] = True
    b_mask[b_idx] = True
    union = (a_mask | b_mask).sum().clamp_min(1)
    return float(((a_mask & b_mask).sum() / union).detach().cpu())


def fuse_calibrated(c, s, args, support_prior, topk_frac=None):
    c_sig = torch.as_tensor(image_score(c, args), device=c.device, dtype=c.dtype)
    s_sig = torch.as_tensor(image_score(s, args), device=c.device, dtype=c.dtype)
    evidence_w = torch.softmax(
        torch.stack([c_sig, s_sig]) / max(args.softmax_temperature, EPS),
        dim=0,
    )
    prior = torch.as_tensor(float(support_prior), device=c.device, dtype=c.dtype)
    prior_w = torch.stack([1.0 - prior, prior])
    overlap_frac = args.topk_frac if topk_frac is None else topk_frac
    agreement = torch.as_tensor(
        float(topk_overlap(c, s, overlap_frac)),
        device=c.device,
        dtype=c.dtype,
    )
    weights = (1.0 - agreement) * prior_w + agreement * evidence_w
    return weights[0] * c + weights[1] * s


def agree_prior(
    cycle_map,
    support_map,
    cycle_stat,
    support_stat,
    args,
    support_prior,
    signal_fn,
    calibrate=True,
    topk_frac=None,
):
    c = norm_map(cycle_map, cycle_stat) if calibrate else cycle_map
    s = norm_map(support_map, support_stat) if calibrate else support_map
    if signal_fn is raw_norm_signal and calibrate:
        return fuse_calibrated(c, s, args, support_prior, topk_frac)

    c_sig = torch.as_tensor(signal_fn(cycle_map, cycle_stat, args), device=cycle_map.device, dtype=cycle_map.dtype)
    s_sig = torch.as_tensor(signal_fn(support_map, support_stat, args), device=cycle_map.device, dtype=cycle_map.dtype)
    evidence_w = torch.softmax(torch.stack([c_sig, s_sig]) / max(args.softmax_temperature, EPS), dim=0)
    prior = torch.as_tensor(float(support_prior), device=cycle_map.device, dtype=cycle_map.dtype)
    prior_w = torch.stack([1.0 - prior, prior])
    overlap_frac = args.topk_frac if topk_frac is None else topk_frac
    agreement = torch.as_tensor(float(topk_overlap(c, s, overlap_frac)), device=cycle_map.device, dtype=cycle_map.dtype)
    weights = (1.0 - agreement) * prior_w + agreement * evidence_w
    return weights[0] * c + weights[1] * s


def fixed_mix(cycle_map, support_map, cycle_stat, support_stat, alpha):
    c = norm_map(cycle_map, cycle_stat)
    s = norm_map(support_map, support_stat)
    return (1.0 - alpha) * c + alpha * s


def variant_maps(maps, stats, args, foreground_mask=None):
    # Keep all ablation maps in one bundle so the downstream metric loop can use
    # the same missing-modality routing for every variant.
    complete_calibrated = norm_map(maps["RG"], stats["RG"])
    sym_cycle = {"RG": complete_calibrated, "R": maps["R_cycle"], "G": maps["G_cycle"]}
    sym_support = {"RG": complete_calibrated, "R": maps["R_support"], "G": maps["G_support"]}

    def adaptive_at(topk_frac):
        return {
            "RG": complete_calibrated,
            "R": agree_prior(
                maps["R_cycle"],
                maps["R_support"],
                stats["R_cycle"],
                stats["R_support"],
                args,
                bootstrap_support_prior(stats["R_cycle"]),
                raw_norm_signal,
                topk_frac=topk_frac,
            ),
            "G": agree_prior(
                maps["G_cycle"],
                maps["G_support"],
                stats["G_cycle"],
                stats["G_support"],
                args,
                bootstrap_support_prior(stats["G_cycle"]),
                raw_norm_signal,
                topk_frac=topk_frac,
            ),
        }

    if args.topk_fracs:
        variants = {}
        for topk_frac in args.topk_fracs:
            tag = f"{topk_frac:.6f}".rstrip("0").rstrip(".").replace(".", "p")
            topk_adaptive = adaptive_at(topk_frac)
            variants[f"occn_topk_{tag}"] = {"map": topk_adaptive, "image": topk_adaptive}
        if args.rgb_foreground_image_only and foreground_mask is not None:
            for bundle in variants.values():
                bundle["image"] = dict(bundle["image"])
                bundle["image"]["R"] = bundle["image"]["R"] * foreground_mask
        return variants

    wo_bootstrap_prior = {
        "RG": complete_calibrated,
        # Removing the learned reliability prior leaves a neutral prior while
        # preserving sample response weights and spatial agreement.
        "R": agree_prior(
            maps["R_cycle"],
            maps["R_support"],
            stats["R_cycle"],
            stats["R_support"],
            args,
            0.5,
            raw_norm_signal,
        ),
        "G": agree_prior(
            maps["G_cycle"],
            maps["G_support"],
            stats["G_cycle"],
            stats["G_support"],
            args,
            0.5,
            raw_norm_signal,
        ),
    }
    adaptive = {
        "RG": complete_calibrated,
        "R": agree_prior(
            maps["R_cycle"],
            maps["R_support"],
            stats["R_cycle"],
            stats["R_support"],
            args,
            bootstrap_support_prior(stats["R_cycle"]),
            raw_norm_signal,
        ),
        "G": agree_prior(
            maps["G_cycle"],
            maps["G_support"],
            stats["G_cycle"],
            stats["G_support"],
            args,
            bootstrap_support_prior(stats["G_cycle"]),
            raw_norm_signal,
        ),
    }

    wo_scale_calibration = {
        # This ablation removes matched quantile scaling from every observable
        # path while retaining the independently estimated reliability prior.
        "RG": maps["RG"],
        "R": agree_prior(
            maps["R_cycle"],
            maps["R_support"],
            stats["R_cycle"],
            stats["R_support"],
            args,
            bootstrap_support_prior(stats["R_cycle"]),
            raw_signal,
            calibrate=False,
        ),
        "G": agree_prior(
            maps["G_cycle"],
            maps["G_support"],
            stats["G_cycle"],
            stats["G_support"],
            args,
            bootstrap_support_prior(stats["G_cycle"]),
            raw_signal,
            calibrate=False,
        ),
    }
    completion_as_observation = None
    if "G_pred_support" in maps and "R_pred_support" in maps:
        completion_as_observation = {
            "RG": complete_calibrated,
            "R": agree_prior(
                maps["G_pred_support"],
                maps["R_support"],
                stats["G_pred_support"],
                stats["R_support"],
                args,
                bootstrap_support_prior(stats["G_pred_support"]),
                raw_norm_signal,
            ),
            "G": agree_prior(
                maps["R_pred_support"],
                maps["G_support"],
                stats["R_pred_support"],
                stats["G_support"],
                args,
                bootstrap_support_prior(stats["R_pred_support"]),
                raw_norm_signal,
            ),
        }
    equal_fusion = {
        "RG": complete_calibrated,
        "R": fixed_mix(maps["R_cycle"], maps["R_support"], stats["R_cycle"], stats["R_support"], 0.5),
        "G": fixed_mix(maps["G_cycle"], maps["G_support"], stats["G_cycle"], stats["G_support"], 0.5),
    }
    variants = {
        "sym_cycle": {"map": sym_cycle, "image": sym_cycle},
        "sym_support": {"map": sym_support, "image": sym_support},
        "occn": {"map": adaptive, "image": adaptive},
        "equal_fusion": {"map": equal_fusion, "image": equal_fusion},
        "wo_bootstrap_prior": {"map": wo_bootstrap_prior, "image": wo_bootstrap_prior},
    }
    if args.include_scale_ablation:
        variants["wo_scale_calibration"] = {
            "map": wo_scale_calibration,
            "image": wo_scale_calibration,
        }
    if completion_as_observation is not None:
        variants["completion_as_observation"] = {
            "map": completion_as_observation,
            "image": completion_as_observation,
        }
    if args.rgb_foreground_image_only and foreground_mask is not None:
        for bundle in variants.values():
            bundle["image"] = dict(bundle["image"])
            bundle["image"]["R"] = bundle["image"]["R"] * foreground_mask
    return variants


def condition_modality(args, idx, rgb_missing, pc_missing, both_rgb_missing, both_pc_missing):
    rate_tag = f"{int(round(args.missing_rate * 100))}"
    conditions = {
        "0_complete": "RG",
        f"{rate_tag}_rgb_missing": "G" if idx in rgb_missing else "RG",
        f"{rate_tag}_pc_missing": "R" if idx in pc_missing else "RG",
        f"{rate_tag}_both_missing": (
            "G"
            if idx in both_rgb_missing
            else "R"
            if idx in both_pc_missing
            else "RG"
        ),
    }
    return conditions


def compute_metrics(gts, image_labels, pixel_labels, states):
    y_img = np.asarray(image_labels)
    y_pix = np.concatenate(pixel_labels, axis=0)
    out = {}
    for name, state in states.items():
        au_pros, _ = calculate_au_pro(gts, state["aupro_maps"])
        pixel_scores = np.concatenate(state["pixel"], axis=0)
        out[name] = {
            "I-AUROC": float(roc_auc_score(y_img, np.asarray(state["image"]))),
            "AUPRO": float(au_pros[0]),
            "AUPRO@10%": float(au_pros[1]),
            "AUPRO@5%": float(au_pros[2]),
            "AUPRO@1%": float(au_pros[3]),
            "P-AUROC": float(roc_auc_score(y_pix, pixel_scores)),
        }
    return out


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def wide_metric_row(base, metrics):
    row = dict(base)
    for metric_name, csv_name in CSV_METRIC_NAMES.items():
        row[csv_name] = float(metrics[metric_name]) * 100.0
    return row


def write_result_csvs(output, args, per_class, mean):
    config_base = {
        "missing_rate": float(args.missing_rate),
        "seed": int(args.seed),
        "epochs_no": int(args.epochs_no),
        "batch_size": int(args.batch_size),
        "memory_resolution": int(args.memory_resolution),
        "memory_max_tokens": int(args.memory_max_tokens),
        "softmax_temperature": float(args.softmax_temperature),
        "quantile_level": float(args.quantile_level),
        "topk_frac": float(args.topk_frac),
        "dataset_path": str(args.dataset_path),
        "checkpoint_folder": str(args.checkpoint_folder),
        "train_split_dir": str(args.train_split_dir),
        "test_split_dir": str(args.test_split_dir),
    }
    mean_rows = []
    for variant, conditions in mean.items():
        for condition, metrics in conditions.items():
            mean_rows.append(wide_metric_row(config_base | {"variant": variant, "condition_key": condition}, metrics))
    mean_fields = list(config_base) + ["variant", "condition_key"] + list(CSV_METRIC_NAMES.values())
    write_csv(output / "variant_results_mean.csv", mean_rows, mean_fields)

    per_class_rows = []
    stat_rows = []
    for class_name, class_payload in per_class.items():
        for variant, conditions in class_payload["metrics"].items():
            for condition, metrics in conditions.items():
                per_class_rows.append(
                    wide_metric_row(config_base | {"class": class_name, "variant": variant, "condition_key": condition}, metrics)
                )
        for evidence, stats in class_payload.get("component_stats", {}).items():
            stat_rows.append(
                {
                    "class": class_name,
                    "evidence": evidence,
                    "mean": float(stats["mean"]),
                    "std": float(stats["std"]),
                    "quantile_level": float(stats.get("quantile_level", args.quantile_level)),
                    "quantile_scale": float(stats.get("quantile_scale", stats["q95"])),
                    "q95": float(stats["q95"]),
                    "q99": float(stats["q99"]),
                    "bootstrap_support_prior": float(stats.get("bootstrap_support_prior", float("nan"))),
                    "bootstrap_log_margin_delta": float(stats.get("bootstrap_log_margin_delta", float("nan"))),
                    "bootstrap_delta_se": float(stats.get("bootstrap_delta_se", float("nan"))),
                }
            )
    per_class_fields = list(config_base) + ["class", "variant", "condition_key"] + list(CSV_METRIC_NAMES.values())
    write_csv(output / "variant_results_per_class.csv", per_class_rows, per_class_fields)
    write_csv(
        output / "component_stats.csv",
        stat_rows,
        [
            "class", "evidence", "mean", "std", "quantile_level", "quantile_scale", "q95", "q99",
            "bootstrap_support_prior", "bootstrap_log_margin_delta", "bootstrap_delta_se",
        ],
    )


def evaluate_class(args, class_name, class_idx, feature_extractor, device):
    cfm_2dto3d, cfm_3dto2d = load_models(args, class_name, device)
    smooth = make_smoother(device)
    train_split = load_split_file(args.train_split_dir, class_name)
    test_split = load_split_file(args.test_split_dir, class_name)
    train_complete_indices = train_split.get("complete") if train_split else None
    train_rgb_indices = train_split.get("rgb_available") if train_split else None
    train_pc_indices = train_split.get("pc_available") if train_split else None

    rgb_memory, xyz_memory = build_support_memories(args, class_name, feature_extractor, device, train_rgb_indices, train_pc_indices)
    stats = component_stats_for(
        args,
        class_name,
        feature_extractor,
        cfm_2dto3d,
        cfm_3dto2d,
        smooth,
        rgb_memory,
        xyz_memory,
        device,
        train_complete_indices,
        train_rgb_indices,
        train_pc_indices,
    )
    test_loader = get_data_loader("test", class_name=class_name, img_size=PIX, dataset_path=args.dataset_path)
    if test_split:
        rgb_missing = set(test_split.get("rgb_missing", []))
        pc_missing = set(test_split.get("pc_missing", []))
        both_rgb_missing = set(test_split.get("both_rgb_missing", []))
        both_pc_missing = set(test_split.get("both_pc_missing", []))
    else:
        rgb_missing = missing_indices(len(test_loader.dataset), args.missing_rate, args.seed + class_idx)
        pc_missing = missing_indices(len(test_loader.dataset), args.missing_rate, args.seed + 1000 + class_idx)
        both_rgb_missing, both_pc_missing = both_missing_indices(len(test_loader.dataset), args.missing_rate, args.seed + 2000 + class_idx)

    variant_names = None
    condition_names = None
    states = {}
    diag = {}
    gts, image_labels, pixel_labels = [], [], []

    with torch.no_grad():
        for idx, ((rgb, pc, _depth), gt, label, _rgb_path) in enumerate(
            tqdm(test_loader, desc=f"variant eval {class_name}", leave=False, disable=args.disable_progress)
        ):
            rgb = rgb.to(device)
            pc = pc.to(device)
            maps = component_maps(args, feature_extractor, cfm_2dto3d, cfm_3dto2d, smooth, rgb_memory, xyz_memory, rgb, pc)
            foreground = None
            if args.rgb_foreground_image_only:
                foreground = rgb_observable_foreground_mask(
                    rgb,
                    border=args.rgb_foreground_border,
                    k=args.rgb_foreground_k,
                    min_threshold=args.rgb_foreground_min_threshold,
                    dilate=args.rgb_foreground_dilate,
                )
            variants = variant_maps(maps, stats, args, foreground)
            if args.variants:
                unknown_variants = set(args.variants) - set(variants)
                if unknown_variants:
                    raise ValueError(f"Unknown variants: {sorted(unknown_variants)}")
                variants = {name: variants[name] for name in args.variants}
            if variant_names is None:
                variant_names = list(variants)
                all_condition_names = list(condition_modality(args, idx, rgb_missing, pc_missing, both_rgb_missing, both_pc_missing))
                condition_names = args.metric_conditions or all_condition_names
                unknown_conditions = set(condition_names) - set(all_condition_names)
                if unknown_conditions:
                    raise ValueError(f"Unknown metric conditions: {sorted(unknown_conditions)}")
                states = {
                    variant: {condition: {"aupro_maps": [], "image": [], "pixel": []} for condition in condition_names}
                    for variant in variant_names
                }
                diag = {
                    variant: {condition: {"normal": [], "anom": []} for condition in condition_names}
                    for variant in variant_names
                }

            label_i = int(label.item() if hasattr(label, "item") else label[0])
            modalities = condition_modality(args, idx, rgb_missing, pc_missing, both_rgb_missing, both_pc_missing)
            for variant_name, bundle in variants.items():
                for condition in condition_names:
                    modality = modalities[condition]
                    loc_map = bundle["map"][modality]
                    img_map = bundle["image"][modality]
                    views = cfm_metric_views(loc_map, "cfm_max", args.cvar_frac)
                    states[variant_name][condition]["aupro_maps"].append(views["aupro_map"])
                    states[variant_name][condition]["pixel"].append(views["pixel"].astype(np.float32, copy=False))
                    img = image_score(img_map, args)
                    states[variant_name][condition]["image"].append(img)
                    diag[variant_name][condition]["anom" if label_i else "normal"].append(img)
            gts.append(gt.squeeze().cpu().numpy())
            image_labels.append(label_i)
            pixel_labels.append(gt.flatten().cpu().numpy().astype(np.uint8, copy=False))

    metrics = {variant: compute_metrics(gts, image_labels, pixel_labels, variant_states) for variant, variant_states in states.items()}
    return {
        "samples": len(test_loader.dataset),
        "metrics": metrics,
        "score_diag": {
            variant: {
                condition: {
                    "normal_mean": float(np.mean(values["normal"])) if values["normal"] else 0.0,
                    "anom_mean": float(np.mean(values["anom"])) if values["anom"] else 0.0,
                }
                for condition, values in variant_diag.items()
            }
            for variant, variant_diag in diag.items()
        },
        "component_stats": stats,
    }


def run(args):
    set_seeds(args.seed)
    if args.all_classes:
        args.classes = mvtec3d_classes()
    if args.eyecandies_classes:
        args.classes = EYECANDIES_CLASSES
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output = Path(args.output_folder)
    output.mkdir(parents=True, exist_ok=True)
    print("CONFIG=" + json.dumps(vars(args) | {"device": device}, ensure_ascii=False), flush=True)

    feature_extractor = MultimodalFeatures()
    feature_extractor.train()

    per_class = {}
    for class_idx, class_name in enumerate(args.classes):
        result = evaluate_class(args, class_name, class_idx, feature_extractor, device)
        per_class[class_name] = result
        compact = {
            variant: {
                condition: {metric: round(value, 4) for metric, value in values.items() if metric in ["I-AUROC", "AUPRO", "P-AUROC"]}
                for condition, values in variant_metrics.items()
            }
            for variant, variant_metrics in result["metrics"].items()
        }
        print("CLASS_RESULT=" + json.dumps({class_name: compact}, ensure_ascii=False), flush=True)

    variants = list(next(iter(per_class.values()))["metrics"])
    conditions = list(next(iter(next(iter(per_class.values()))["metrics"].values())))
    mean = {
        variant: {
            condition: {
                metric: float(np.mean([per_class[c]["metrics"][variant][condition][metric] for c in args.classes]))
                for metric in METRIC_NAMES
            }
            for condition in conditions
        }
        for variant in variants
    }
    write_result_csvs(output, args, per_class, mean)
    print("RESULT_CSV=" + json.dumps({"output": str(output), "files": ["variant_results_mean.csv", "variant_results_per_class.csv", "component_stats.csv"]}, ensure_ascii=False), flush=True)
    print("RESULT_MEAN=" + json.dumps({"mean": mean}, ensure_ascii=False), flush=True)


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
