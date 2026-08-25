from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm


ASSET_ROOT = Path(__file__).resolve().parents[1]
OCCN_ROOT = ASSET_ROOT.parents[1]
CODE_ROOT = OCCN_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
if str(OCCN_ROOT) not in sys.path:
    sys.path.insert(0, str(OCCN_ROOT))

from evaluate_occn_variants import (  # noqa: E402
    component_maps,
    component_stats_for,
    load_models,
    load_split_file,
    norm_map,
    rgb_tokens_from_patch,
    sample_tokens,
    variant_maps,
    xyz_tokens_from_patch,
)
from models.dataset import get_data_loader, mvtec3d_classes  # noqa: E402
from models.features import MultimodalFeatures  # noqa: E402
from src.run_occn_eval import (  # noqa: E402
    EPS,
    PIX,
    cfm_metric_views,
    make_smoother,
    rgb_observable_foreground_mask,
    set_seeds,
)


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1)


@dataclass
class Candidate:
    key: str
    dataset: str
    class_name: str
    sample_index: int
    defect_type: str
    image_name: str
    modality: str
    label: int
    cycle_auc: float
    memory_auc: float
    occn_auc: float
    cycle_ap: float
    memory_ap: float
    occn_ap: float
    cycle_top: float
    memory_top: float
    occn_top: float
    cycle_gt_mean: float
    memory_gt_mean: float
    occn_gt_mean: float
    agreement: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select qualitative OCCN evidence cases from true model outputs.")
    parser.add_argument("--dataset", choices=["mvtec3d"], default="mvtec3d")
    parser.add_argument("--dataset_path", type=Path, default=OCCN_ROOT / "datasets" / "mvtec3d")
    parser.add_argument("--checkpoint_folder", type=Path, default=OCCN_ROOT / "checkpoints" / "mvtec3d_miiad_seed42_250ep_pointnet2" / "r70")
    parser.add_argument("--train_split_dir", type=Path, default=OCCN_ROOT / "splits" / "mvtec3d_miiad_seed42" / "r70" / "both_missing" / "train")
    parser.add_argument("--test_split_dir", type=Path, default=OCCN_ROOT / "splits" / "mvtec3d_miiad_seed42" / "r70" / "both_missing" / "test")
    parser.add_argument("--stats_csv", type=Path, default=OCCN_ROOT / "results" / "visualization" / "data" / "mvtec3d_r70_both_missing_component_stats.csv")
    parser.add_argument("--stats_json", type=Path, default=None)
    parser.add_argument("--classes", nargs="+", default=mvtec3d_classes())
    parser.add_argument("--output_dir", type=Path, default=ASSET_ROOT / "qualitative_cases")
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
    parser.add_argument("--max_anomaly_per_class", type=int, default=0, help="0 means scan all anomalous samples.")
    parser.add_argument("--disable_progress", action="store_true")
    return parser.parse_args()


def as_code_args(args: argparse.Namespace) -> argparse.Namespace:
    payload = vars(args).copy()
    payload.setdefault("include_completion_as_observation", False)
    payload.setdefault("include_scale_ablation", False)
    payload.setdefault("quantile_level", 0.95)
    payload.setdefault("topk_frac", 0.01)
    payload.setdefault("topk_fracs", [])
    payload.setdefault("metric_conditions", [])
    payload.setdefault("reliability_bootstrap_reps", 512)
    payload.setdefault("include_scale_ablation", False)
    payload.setdefault("quantile_level", 0.95)
    payload.setdefault("topk_frac", 0.01)
    payload.setdefault("topk_fracs", [])
    payload.setdefault("metric_conditions", [])
    payload.setdefault("reliability_bootstrap_reps", 512)
    for key in ["dataset_path", "checkpoint_folder", "train_split_dir", "test_split_dir", "output_dir"]:
        payload[key] = str(payload[key])
    if "stats_csv" in payload and payload["stats_csv"] is not None:
        payload["stats_csv"] = str(payload["stats_csv"])
    if "stats_json" in payload and payload["stats_json"] is not None:
        payload["stats_json"] = str(payload["stats_json"])
    return argparse.Namespace(**payload)


def load_cached_stats(args: argparse.Namespace, class_name: str) -> dict[str, dict[str, float]] | None:
    stats_csv = getattr(args, "stats_csv", None)
    if stats_csv and Path(stats_csv).is_file():
        out: dict[str, dict[str, float]] = {}
        with Path(stats_csv).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"bootstrap_support_prior", "bootstrap_log_margin_delta", "bootstrap_delta_se"}
            if not required.issubset(set(reader.fieldnames or [])):
                return None
            for row in reader:
                if row.get("class") != class_name:
                    continue
                out[str(row["evidence"])] = {
                    "mean": float(row["mean"]),
                    "std": float(row["std"]),
                    "q95": float(row["q95"]),
                    "q99": float(row["q99"]),
                    "bootstrap_support_prior": float(row["bootstrap_support_prior"]),
                    "bootstrap_log_margin_delta": float(row["bootstrap_log_margin_delta"]),
                    "bootstrap_delta_se": float(row["bootstrap_delta_se"]),
                }
        if out and all("bootstrap_support_prior" in out[key] for key in ("R_cycle", "G_cycle")):
            return out
    if not args.stats_json or not Path(args.stats_json).is_file():
        return None
    payload = json.loads(Path(args.stats_json).read_text(encoding="utf-8"))
    try:
        return payload["per_class"][class_name]["component_stats"]
    except KeyError:
        return None


def build_support_memories_one_pass(
    args: argparse.Namespace,
    class_name: str,
    feature_extractor: MultimodalFeatures,
    device: str,
    rgb_indices: list[int] | None,
    pc_indices: list[int] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    full_loader = get_data_loader(
        "train",
        class_name=class_name,
        img_size=PIX,
        dataset_path=args.dataset_path,
        batch_size=1,
        shuffle=False,
    )
    total = len(full_loader.dataset)
    rgb_set = set(range(total)) if rgb_indices is None else {int(i) for i in rgb_indices}
    pc_set = set(range(total)) if pc_indices is None else {int(i) for i in pc_indices}
    needed = sorted(rgb_set | pc_set)
    loader = get_data_loader(
        "train",
        class_name=class_name,
        img_size=PIX,
        dataset_path=args.dataset_path,
        batch_size=1,
        shuffle=False,
        indices=needed,
    )

    rgb_chunks: list[torch.Tensor] = []
    xyz_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for local_i, ((rgb, pc, _depth), _label) in enumerate(
            tqdm(loader, desc=f"qual memory {class_name}", leave=False, disable=args.disable_progress)
        ):
            source_idx = needed[local_i]
            rgb = rgb.to(device)
            pc = pc.to(device)
            rgb_patch, xyz_patch = feature_extractor.get_features_maps(rgb, pc)
            if source_idx in rgb_set:
                r_tokens = rgb_tokens_from_patch(rgb_patch, args.memory_resolution)
                if args.memory_resolution == 224:
                    r_tokens = sample_tokens(r_tokens, args.memory_pixels_per_image, args.seed)
                rgb_chunks.append(r_tokens.detach())
            if source_idx in pc_set:
                g_tokens = xyz_tokens_from_patch(xyz_patch, args.memory_resolution)
                if args.memory_resolution == 224:
                    g_tokens = sample_tokens(g_tokens, args.memory_pixels_per_image, args.seed + 1)
                xyz_chunks.append(g_tokens.detach())

    rgb_memory = sample_tokens(torch.cat(rgb_chunks, dim=0), args.memory_max_tokens, args.seed)
    xyz_memory = sample_tokens(torch.cat(xyz_chunks, dim=0), args.memory_max_tokens, args.seed + 1)
    return rgb_memory.contiguous(), xyz_memory.contiguous()


def denormalize_rgb(rgb: torch.Tensor) -> np.ndarray:
    image = (rgb.detach().cpu()[0] * IMAGENET_STD + IMAGENET_MEAN).clamp(0, 1)
    return (image.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)


def depth_to_rgb(depth: torch.Tensor, valid: np.ndarray) -> np.ndarray:
    arr = depth.detach().cpu()[0].permute(1, 2, 0).numpy().mean(axis=2)
    arr = np.asarray(arr, dtype=np.float32)
    valid_bool = valid > 0.5
    if valid_bool.any():
        lo, hi = np.percentile(arr[valid_bool], [2, 98])
    else:
        lo, hi = np.percentile(arr, [2, 98])
    norm = np.clip((arr - lo) / max(hi - lo, EPS), 0.0, 1.0)
    # A neutral grey 3D rendering keeps the focus on the anomaly heatmap.
    shaded = 0.15 + 0.80 * norm
    shaded[~valid_bool] = 0.0
    return (np.repeat(shaded[:, :, None], 3, axis=2) * 255.0).astype(np.uint8)


def valid_3d_mask(pc: torch.Tensor) -> np.ndarray:
    arr = pc.detach().cpu()[0].numpy()
    if arr.ndim != 3:
        raise ValueError(f"Unexpected point-cloud tensor shape: {arr.shape}")
    if arr.shape[0] == 3:
        return (np.abs(arr).sum(axis=0) > 0).astype(np.float32)
    if arr.shape[-1] == 3:
        return (np.abs(arr).sum(axis=-1) > 0).astype(np.float32)
    raise ValueError(f"Unexpected point-cloud tensor shape: {arr.shape}")


def top_overlap(score: np.ndarray, gt: np.ndarray) -> float:
    gt_bool = gt > 0.5
    positives = int(gt_bool.sum())
    if positives <= 0:
        return 0.0
    flat = score.reshape(-1)
    k = min(max(positives, 1), flat.size)
    top_idx = np.argpartition(flat, -k)[-k:]
    top_mask = np.zeros(flat.size, dtype=bool)
    top_mask[top_idx] = True
    return float((top_mask.reshape(gt.shape) & gt_bool).sum() / positives)


def safe_auc(score: np.ndarray, gt: np.ndarray) -> float:
    y = (gt.reshape(-1) > 0.5).astype(np.uint8)
    if y.min() == y.max():
        return 0.5
    return float(roc_auc_score(y, score.reshape(-1)))


def safe_ap(score: np.ndarray, gt: np.ndarray) -> float:
    y = (gt.reshape(-1) > 0.5).astype(np.uint8)
    if y.max() == 0:
        return 0.0
    return float(average_precision_score(y, score.reshape(-1)))


def top_agreement(a: np.ndarray, b: np.ndarray, frac: float = 0.01) -> float:
    af = a.reshape(-1)
    bf = b.reshape(-1)
    k = max(1, int(round(af.size * frac)))
    ai = np.argpartition(af, -k)[-k:]
    bi = np.argpartition(bf, -k)[-k:]
    am = np.zeros(af.size, dtype=bool)
    bm = np.zeros(bf.size, dtype=bool)
    am[ai] = True
    bm[bi] = True
    union = (am | bm).sum()
    return float((am & bm).sum() / max(union, 1))


def map_to_numpy(score: torch.Tensor) -> np.ndarray:
    return score.detach().float().cpu().numpy().astype(np.float32, copy=False)


def save_png(path: Path, array: np.ndarray) -> None:
    Image.fromarray(array).save(path)


def evaluate_candidate(
    args: argparse.Namespace,
    class_name: str,
    idx: int,
    rgb_path: str,
    modality: str,
    rgb: torch.Tensor,
    depth: torch.Tensor,
    pc: torch.Tensor,
    gt: torch.Tensor,
    maps: dict[str, torch.Tensor],
    stats: dict[str, dict[str, float]],
    occn_maps: dict[str, torch.Tensor],
) -> tuple[Candidate, dict[str, np.ndarray]]:
    gt_np = gt.squeeze().detach().cpu().numpy().astype(np.float32)
    valid_3d = valid_3d_mask(pc)

    if modality == "R":
        cycle_key, memory_key = "R_cycle", "R_support"
        visible = denormalize_rgb(rgb)
        visible_modality = "RGB-only"
        display_mask = map_to_numpy(
            rgb_observable_foreground_mask(
                rgb,
                border=args.rgb_foreground_border,
                k=args.rgb_foreground_k,
                min_threshold=args.rgb_foreground_min_threshold,
                dilate=args.rgb_foreground_dilate,
            )
        )
    elif modality == "G":
        cycle_key, memory_key = "G_cycle", "G_support"
        visible = depth_to_rgb(depth, valid_3d)
        visible_modality = "3D-only"
        display_mask = valid_3d
    else:
        raise ValueError(f"Unexpected qualitative modality: {modality}")

    cycle = map_to_numpy(norm_map(maps[cycle_key], stats[cycle_key]))
    memory = map_to_numpy(norm_map(maps[memory_key], stats[memory_key]))
    occn = map_to_numpy(occn_maps[modality])

    mask = display_mask.astype(np.float32)
    cycle = cycle * mask
    memory = memory * mask
    occn = occn * mask

    gt_bool = gt_np > 0.5
    defect_type = Path(rgb_path).parents[1].name
    image_name = Path(rgb_path).name
    key = f"{args.dataset}_{class_name}_{idx:03d}_{visible_modality.replace('-', '').lower()}"

    cand = Candidate(
        key=key,
        dataset=args.dataset,
        class_name=class_name,
        sample_index=idx,
        defect_type=defect_type,
        image_name=image_name,
        modality=visible_modality,
        label=1,
        cycle_auc=safe_auc(cycle, gt_np),
        memory_auc=safe_auc(memory, gt_np),
        occn_auc=safe_auc(occn, gt_np),
        cycle_ap=safe_ap(cycle, gt_np),
        memory_ap=safe_ap(memory, gt_np),
        occn_ap=safe_ap(occn, gt_np),
        cycle_top=top_overlap(cycle, gt_np),
        memory_top=top_overlap(memory, gt_np),
        occn_top=top_overlap(occn, gt_np),
        cycle_gt_mean=float(cycle[gt_bool].mean()) if gt_bool.any() else 0.0,
        memory_gt_mean=float(memory[gt_bool].mean()) if gt_bool.any() else 0.0,
        occn_gt_mean=float(occn[gt_bool].mean()) if gt_bool.any() else 0.0,
        agreement=top_agreement(cycle, memory),
    )
    arrays = {
        "visible": visible,
        "gt": (gt_np > 0.5).astype(np.uint8) * 255,
        "cycle": cycle,
        "memory": memory,
        "occn": occn,
        "mask": mask,
    }
    return cand, arrays


def candidate_score(c: Candidate, role: str) -> float:
    if role == "memory_dominant":
        return (c.memory_auc - c.cycle_auc) + 0.50 * (c.memory_top - c.cycle_top) + 0.12 * c.memory_ap
    if role == "cycle_dominant":
        return (c.cycle_auc - c.memory_auc) + 0.50 * (c.cycle_top - c.memory_top) + 0.12 * c.cycle_ap
    if role == "complementary":
        gain = c.occn_auc - max(c.cycle_auc, c.memory_auc)
        top_gain = c.occn_top - max(c.cycle_top, c.memory_top)
        balance = min(c.cycle_top, c.memory_top)
        diversity = 1.0 - c.agreement
        return 1.20 * gain + 0.80 * top_gain + 0.25 * balance + 0.15 * diversity + 0.05 * c.occn_ap
    if role == "failure":
        weak = 1.0 - max(c.cycle_top, c.memory_top, c.occn_top)
        low_auc = 1.0 - c.occn_auc
        return 0.75 * weak + 0.25 * low_auc
    raise ValueError(role)


def role_label(role: str) -> str:
    return {
        "memory_dominant": "Memory-dominant",
        "cycle_dominant": "Cycle-dominant",
        "complementary": "Complementary",
        "failure": "Failure case",
    }[role]


def pick_cases(candidates: list[Candidate]) -> dict[str, Candidate]:
    roles = ["memory_dominant", "cycle_dominant", "complementary", "failure"]
    chosen: dict[str, Candidate] = {}
    used_samples: set[tuple[str, int, str]] = set()
    for role in roles:
        ranked = sorted(candidates, key=lambda c: candidate_score(c, role), reverse=True)
        for cand in ranked:
            sample_id = (cand.class_name, cand.sample_index, cand.modality)
            if sample_id in used_samples:
                continue
            if role == "memory_dominant" and not (cand.memory_auc > cand.cycle_auc and cand.memory_top >= cand.cycle_top):
                continue
            if role == "cycle_dominant" and not (cand.cycle_auc > cand.memory_auc and cand.cycle_top >= cand.memory_top):
                continue
            if role == "complementary" and cand.occn_auc < max(cand.cycle_auc, cand.memory_auc) - 0.02:
                continue
            if role == "failure" and max(cand.cycle_top, cand.memory_top, cand.occn_top) > 0.55:
                continue
            chosen[role] = cand
            used_samples.add(sample_id)
            break
        if role not in chosen and ranked:
            chosen[role] = ranked[0]
            used_samples.add((ranked[0].class_name, ranked[0].sample_index, ranked[0].modality))
    return chosen


def write_case(output_dir: Path, role: str, cand: Candidate, arrays: dict[str, np.ndarray]) -> dict[str, object]:
    case_dir = output_dir / role
    case_dir.mkdir(parents=True, exist_ok=True)
    save_png(case_dir / "visible.png", arrays["visible"])
    save_png(case_dir / "gt.png", arrays["gt"])
    save_png(case_dir / "mask.png", (np.clip(arrays["mask"], 0, 1) * 255).astype(np.uint8))
    np.save(case_dir / "cycle.npy", arrays["cycle"])
    np.save(case_dir / "memory.npy", arrays["memory"])
    np.save(case_dir / "occn.npy", arrays["occn"])
    metadata = cand.__dict__ | {"role": role, "role_label": role_label(role)}
    (case_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "role": role,
        "role_label": role_label(role),
        "visible": f"{role}/visible.png",
        "gt": f"{role}/gt.png",
        "mask": f"{role}/mask.png",
        "cycle": f"{role}/cycle.npy",
        "memory": f"{role}/memory.npy",
        "occn": f"{role}/occn.npy",
        "metadata": metadata,
    }


def run(args: argparse.Namespace) -> None:
    set_seeds(args.seed)
    code_args = as_code_args(args)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {device}", flush=True)

    feature_extractor = MultimodalFeatures()
    feature_extractor.train()

    candidates: list[Candidate] = []
    arrays_by_key: dict[str, dict[str, np.ndarray]] = {}

    for class_idx, class_name in enumerate(args.classes):
        print(f"[{class_idx + 1}/{len(args.classes)}] scanning {class_name}", flush=True)
        cfm_2dto3d, cfm_3dto2d = load_models(code_args, class_name, device)
        smooth = make_smoother(device)
        train_split = load_split_file(str(args.train_split_dir), class_name)
        test_split = load_split_file(str(args.test_split_dir), class_name)
        train_rgb_indices = train_split.get("rgb_available") if train_split else None
        train_pc_indices = train_split.get("pc_available") if train_split else None

        rgb_memory, xyz_memory = build_support_memories_one_pass(
            code_args, class_name, feature_extractor, device, train_rgb_indices, train_pc_indices
        )
        stats = load_cached_stats(args, class_name)
        if stats is None:
            stats = component_stats_for(
                code_args,
                class_name,
                feature_extractor,
                cfm_2dto3d,
                cfm_3dto2d,
                smooth,
                rgb_memory,
                xyz_memory,
                device,
                train_rgb_indices,
                train_pc_indices,
            )

        test_loader = get_data_loader("test", class_name=class_name, img_size=PIX, dataset_path=str(args.dataset_path))
        both_rgb_missing = set(test_split.get("both_rgb_missing", [])) if test_split else set()
        both_pc_missing = set(test_split.get("both_pc_missing", [])) if test_split else set()
        scanned_anom = 0

        with torch.no_grad():
            iterator = tqdm(
                test_loader,
                desc=f"qual candidates {class_name}",
                leave=False,
                disable=args.disable_progress,
            )
            for idx, ((rgb, pc, depth), gt, label, rgb_path) in enumerate(iterator):
                label_i = int(label.item() if hasattr(label, "item") else label[0])
                if label_i == 0:
                    continue
                if args.max_anomaly_per_class > 0 and scanned_anom >= args.max_anomaly_per_class:
                    break
                if idx in both_pc_missing:
                    modality = "R"
                elif idx in both_rgb_missing:
                    modality = "G"
                else:
                    continue

                rgb = rgb.to(device)
                pc = pc.to(device)
                depth = depth.to(device)
                gt = gt.to(device)
                maps = component_maps(code_args, feature_extractor, cfm_2dto3d, cfm_3dto2d, smooth, rgb_memory, xyz_memory, rgb, pc)
                foreground = rgb_observable_foreground_mask(
                    rgb,
                    border=args.rgb_foreground_border,
                    k=args.rgb_foreground_k,
                    min_threshold=args.rgb_foreground_min_threshold,
                    dilate=args.rgb_foreground_dilate,
                )
                variants = variant_maps(maps, stats, code_args, foreground)
                cand, arrays = evaluate_candidate(
                    code_args,
                    class_name,
                    idx,
                    rgb_path[0],
                    modality,
                    rgb,
                    depth,
                    pc,
                    gt,
                    maps,
                    stats,
                    variants["occn"]["map"],
                )
                candidates.append(cand)
                arrays_by_key[cand.key] = arrays
                scanned_anom += 1

    if not candidates:
        raise RuntimeError("No anomalous missing-modality candidates were found.")

    all_candidates = [c.__dict__ | {"scores": {role: candidate_score(c, role) for role in ["memory_dominant", "cycle_dominant", "complementary", "failure"]}} for c in candidates]
    (args.output_dir / "all_candidates.json").write_text(json.dumps(all_candidates, indent=2, ensure_ascii=False), encoding="utf-8")

    selected = pick_cases(candidates)
    manifest = {
        "description": "Selected qualitative evidence cases generated from true OCCN model outputs.",
        "dataset": args.dataset,
        "scenario": "70% both-missing",
        "cases": [],
    }
    for role in ["memory_dominant", "cycle_dominant", "complementary", "failure"]:
        cand = selected[role]
        manifest["cases"].append(write_case(args.output_dir, role, cand, arrays_by_key[cand.key]))
        print(
            f"{role}: {cand.class_name}/{cand.defect_type}/{cand.image_name} "
            f"{cand.modality} AUC(c/m/o)=({cand.cycle_auc:.3f},{cand.memory_auc:.3f},{cand.occn_auc:.3f}) "
            f"top(c/m/o)=({cand.cycle_top:.3f},{cand.memory_top:.3f},{cand.occn_top:.3f})",
            flush=True,
        )

    (args.output_dir / "selected_cases.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.output_dir / 'selected_cases.json'}", flush=True)


def main() -> None:
    os.environ.setdefault("OCCN_ROOT", str(OCCN_ROOT))
    run(parse_args())


if __name__ == "__main__":
    main()
