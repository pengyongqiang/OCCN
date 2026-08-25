import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
OCCN_ROOT = Path(os.environ.get("OCCN_ROOT", SCRIPT_DIR.parents[1])).resolve()
WORKSPACE_ROOT = OCCN_ROOT
CODE_ROOT = OCCN_ROOT / "code"

for path in (CODE_ROOT, OCCN_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def import_check():
    modules = {
        "numpy": "numpy",
        "scipy": "scipy",
        "scikit-learn": "sklearn",
        "pandas": "pandas",
        "Pillow": "PIL",
        "opencv-python": "cv2",
        "tifffile": "tifffile",
        "imageio": "imageio",
        "PyYAML": "yaml",
        "open3d": "open3d",
        "tqdm": "tqdm",
        "matplotlib": "matplotlib",
        "timm": "timm",
        "torchvision": "torchvision",
    }
    status = {}
    for package_name, module_name in modules.items():
        try:
            mod = importlib.import_module(module_name)
            status[package_name] = getattr(mod, "__version__", "ok")
        except Exception as exc:
            status[package_name] = f"ERROR: {type(exc).__name__}: {exc}"

    if os.environ.get("DISABLE_POINTNET2_EXT", "0") == "1":
        status["pointnet2_ops"] = "disabled by DISABLE_POINTNET2_EXT=1"
    else:
        try:
            pointnet2_utils = importlib.import_module("pointnet2_ops.pointnet2_utils")
            status["pointnet2_ops"] = getattr(pointnet2_utils, "__version__", "ok")
        except Exception as exc:
            status["pointnet2_ops"] = f"ERROR: {type(exc).__name__}: {exc}"

    status["torch"] = {
        "version": torch.__version__,
        "cuda": torch.version.cuda,
        "available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "capability": torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None,
    }
    return status


def data_check(mvtec_path, eyecandies_path, dataset):
    from models.dataset import get_data_loader

    out = {}
    presets = [
        ("mvtec3d", "bagel", mvtec_path),
        ("eyecandies", "CandyCane", eyecandies_path),
    ]
    for dataset_name, class_name, root in presets:
        if dataset != "all" and dataset_name != dataset:
            continue
        loader = get_data_loader("train", class_name=class_name, dataset_path=str(root), img_size=224, batch_size=1)
        (rgb, pc, depth), label = next(iter(loader))
        out[dataset_name] = {
            "class": class_name,
            "train_len": len(loader.dataset),
            "rgb_shape": list(rgb.shape),
            "pc_shape": list(pc.shape),
            "depth_shape": list(depth.shape),
            "label": int(label.item()),
        }
    return out


def feature_check(dataset_path, class_name):
    from models.dataset import get_data_loader
    from models.features import MultimodalFeatures

    loader = get_data_loader("train", class_name=class_name, dataset_path=str(dataset_path), img_size=224, batch_size=1)
    (rgb, pc, _depth), _label = next(iter(loader))
    model = MultimodalFeatures()
    model.eval()
    with torch.no_grad():
        rgb_patch, xyz_patch = model.get_features_maps(rgb, pc)
    return {
        "dataset_path": str(dataset_path),
        "class": class_name,
        "rgb_patch_shape": list(rgb_patch.shape),
        "xyz_patch_shape": list(xyz_patch.shape),
        "rgb_finite": bool(torch.isfinite(rgb_patch).all().item()),
        "xyz_finite": bool(torch.isfinite(xyz_patch).all().item()),
    }


def main():
    parser = argparse.ArgumentParser(description="Runtime smoke checks for the migrated OCCN project.")
    parser.add_argument("--mvtec_path", default=str(WORKSPACE_ROOT / "datasets" / "mvtec3d"))
    parser.add_argument("--eyecandies_path", default=str(WORKSPACE_ROOT / "datasets" / "eyecandies"))
    parser.add_argument("--dataset", choices=("all", "mvtec3d", "eyecandies"), default="all")
    parser.add_argument("--feature_smoke", action="store_true")
    parser.add_argument("--feature_dataset", choices=["mvtec3d", "eyecandies"], default="mvtec3d")
    parser.add_argument(
        "--allow_pointnet_fallback",
        action="store_true",
        help="Accept the slower PyTorch FPS fallback when pointnet2_ops is unavailable.",
    )
    args = parser.parse_args()

    if args.allow_pointnet_fallback:
        os.environ["DISABLE_POINTNET2_EXT"] = "1"

    result = {
        "imports": import_check(),
        "data": data_check(args.mvtec_path, args.eyecandies_path, args.dataset),
    }
    if args.feature_smoke:
        if args.feature_dataset == "mvtec3d":
            result["feature"] = feature_check(args.mvtec_path, "bagel")
        else:
            result["feature"] = feature_check(args.eyecandies_path, "CandyCane")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    import_errors = [
        f"{name}: {value}"
        for name, value in result["imports"].items()
        if isinstance(value, str) and value.startswith("ERROR:")
    ]
    if import_errors:
        print("Runtime validation failed:\n" + "\n".join(import_errors), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
