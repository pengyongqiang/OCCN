from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from select_qualitative_evidence_cases import (  # noqa: E402
    ASSET_ROOT,
    OCCN_ROOT,
    as_code_args,
    build_support_memories_one_pass,
    component_maps,
    evaluate_candidate,
    load_cached_stats,
    load_models,
    load_split_file,
    make_smoother,
    rgb_observable_foreground_mask,
    set_seeds,
    variant_maps,
    write_case,
)

from models.dataset import get_data_loader  # noqa: E402
from models.features import MultimodalFeatures  # noqa: E402


MANUAL_CASES = [
    ("memory_dominant", "cookie", 3, "R"),
    ("cycle_dominant", "carrot", 29, "G"),
    ("complementary", "rope", 51, "G"),
    ("failure", "cable_gland", 23, "G"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export manually selected qualitative OCCN cases.")
    parser.add_argument("--dataset", choices=["mvtec3d"], default="mvtec3d")
    parser.add_argument("--dataset_path", type=Path, default=OCCN_ROOT / "datasets" / "mvtec3d")
    parser.add_argument("--checkpoint_folder", type=Path, default=OCCN_ROOT / "checkpoints" / "mvtec3d_miiad_seed42_250ep_pointnet2" / "r70")
    parser.add_argument("--train_split_dir", type=Path, default=OCCN_ROOT / "splits" / "mvtec3d_miiad_seed42" / "r70" / "both_missing" / "train")
    parser.add_argument("--test_split_dir", type=Path, default=OCCN_ROOT / "splits" / "mvtec3d_miiad_seed42" / "r70" / "both_missing" / "test")
    parser.add_argument("--stats_csv", type=Path, default=OCCN_ROOT / "results" / "visualization" / "data" / "mvtec3d_r70_both_missing_component_stats.csv")
    parser.add_argument("--stats_json", type=Path, default=None)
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
    parser.add_argument("--disable_progress", action="store_true")
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    set_seeds(args.seed)
    code_args = as_code_args(args)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {device}", flush=True)

    feature_extractor = MultimodalFeatures()
    feature_extractor.train()

    by_class: dict[str, list[tuple[str, int, str]]] = {}
    for role, class_name, idx, modality in MANUAL_CASES:
        by_class.setdefault(class_name, []).append((role, idx, modality))

    manifest = {
        "description": "Manually selected qualitative evidence cases generated from true OCCN model outputs.",
        "dataset": args.dataset,
        "scenario": "70% both-missing",
        "cases": [],
    }

    for class_idx, (class_name, requests) in enumerate(by_class.items()):
        print(f"[{class_idx + 1}/{len(by_class)}] exporting {class_name}", flush=True)
        cfm_2dto3d, cfm_3dto2d = load_models(code_args, class_name, device)
        smooth = make_smoother(device)
        train_split = load_split_file(str(args.train_split_dir), class_name)
        train_rgb_indices = train_split.get("rgb_available") if train_split else None
        train_pc_indices = train_split.get("pc_available") if train_split else None
        rgb_memory, xyz_memory = build_support_memories_one_pass(
            code_args, class_name, feature_extractor, device, train_rgb_indices, train_pc_indices
        )
        stats = load_cached_stats(args, class_name)
        if stats is None:
            raise RuntimeError(f"Cached component stats not found for {class_name}.")

        needed = {idx for _role, idx, _modality in requests}
        test_loader = get_data_loader("test", class_name=class_name, img_size=224, dataset_path=str(args.dataset_path))
        with torch.no_grad():
            for idx, ((rgb, pc, depth), gt, label, rgb_path) in enumerate(
                tqdm(test_loader, desc=f"manual cases {class_name}", leave=False, disable=args.disable_progress)
            ):
                if idx not in needed:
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
                for role, req_idx, modality in requests:
                    if req_idx != idx:
                        continue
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
                    manifest["cases"].append(write_case(args.output_dir, role, cand, arrays))
                    print(
                        f"{role}: {cand.class_name}/{cand.defect_type}/{cand.image_name} "
                        f"{cand.modality} AUC(c/m/o)=({cand.cycle_auc:.3f},{cand.memory_auc:.3f},{cand.occn_auc:.3f}) "
                        f"top(c/m/o)=({cand.cycle_top:.3f},{cand.memory_top:.3f},{cand.occn_top:.3f})",
                        flush=True,
                    )

    role_order = {role: i for i, (role, _class_name, _idx, _modality) in enumerate(MANUAL_CASES)}
    manifest["cases"].sort(key=lambda item: role_order[str(item["role"])])
    (args.output_dir / "selected_cases.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.output_dir / 'selected_cases.json'}", flush=True)


def main() -> None:
    os.environ.setdefault("OCCN_ROOT", str(OCCN_ROOT))
    run(parse_args())


if __name__ == "__main__":
    main()
