import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import PCA


SCRIPT_PATH = Path(__file__).resolve()
OCCN_ROOT = SCRIPT_PATH.parents[3]
CODE_ROOT = OCCN_ROOT / "code"

os.environ.setdefault("OCCN_ROOT", str(OCCN_ROOT))
os.environ.setdefault("DISABLE_POINTNET2_EXT", "1")

if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from models.dataset import TestDataset  # noqa: E402
from models.feature_transfer_nets import FeatureProjectionMLP  # noqa: E402
from models.features import MultimodalFeatures  # noqa: E402


PIX = 224
EPS = 1e-8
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export observed and cross-modally predicted OCCN feature maps for Fig. 1."
    )
    parser.add_argument("--dataset-path", type=Path, default=OCCN_ROOT / "datasets" / "mvtec3d")
    parser.add_argument("--class-name", default="bagel")
    parser.add_argument("--defect-type", default="crack")
    parser.add_argument("--sample-id", default="017")
    parser.add_argument(
        "--checkpoint-folder",
        type=Path,
        default=OCCN_ROOT / "checkpoints" / "mvtec3d_miiad_seed42_250ep_pointnet2" / "r70",
    )
    parser.add_argument("--epochs-no", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OCCN_ROOT / "results" / "visualization" / "figures" / "fig1_completion_features",
    )
    parser.add_argument("--image-size", type=int, default=896)
    parser.add_argument("--pca-samples", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_sample(dataset, defect_type, sample_id):
    target = f"{defect_type}/rgb/{sample_id}.png".replace("/", os.sep)
    for idx, paths in enumerate(dataset.img_paths):
        rgb_path = str(paths[0])
        if rgb_path.endswith(target):
            return idx
    available = [Path(paths[0]).as_posix() for paths in dataset.img_paths[:10]]
    raise FileNotFoundError(
        f"Could not find sample ending with {target}. First available RGB paths: {available}"
    )


def load_crossmodal_maps(args, device):
    cfm_2dto3d = FeatureProjectionMLP(in_features=768, out_features=1152)
    cfm_3dto2d = FeatureProjectionMLP(in_features=1152, out_features=768)

    p_2dto3d = (
        args.checkpoint_folder
        / args.class_name
        / f"CFM_2Dto3D_{args.class_name}_{args.epochs_no}ep_{args.batch_size}bs.pth"
    )
    p_3dto2d = (
        args.checkpoint_folder
        / args.class_name
        / f"CFM_3Dto2D_{args.class_name}_{args.epochs_no}ep_{args.batch_size}bs.pth"
    )
    if not p_2dto3d.exists() or not p_3dto2d.exists():
        raise FileNotFoundError(f"Missing checkpoint(s): {p_2dto3d} / {p_3dto2d}")

    cfm_2dto3d.load_state_dict(torch.load(p_2dto3d, map_location=device))
    cfm_3dto2d.load_state_dict(torch.load(p_3dto2d, map_location=device))
    cfm_2dto3d.to(device).eval()
    cfm_3dto2d.to(device).eval()
    return cfm_2dto3d, cfm_3dto2d, p_2dto3d, p_3dto2d


def normalize_tokens(tokens):
    return F.normalize(tokens, dim=1).detach().float().cpu().numpy()


def fit_shared_pca(observed, predicted, valid, max_samples, seed):
    rng = np.random.default_rng(seed)
    valid_idx = np.flatnonzero(valid.reshape(-1))
    if valid_idx.size == 0:
        raise ValueError("No valid foreground feature tokens were found.")
    take = min(max_samples, valid_idx.size)
    chosen = rng.choice(valid_idx, size=take, replace=False)
    fit_data = np.concatenate([observed[chosen], predicted[chosen]], axis=0)
    pca = PCA(n_components=3, svd_solver="randomized", random_state=seed)
    pca.fit(fit_data)
    return pca


def transform_in_chunks(pca, tokens, chunk_size=8192):
    pieces = []
    for start in range(0, tokens.shape[0], chunk_size):
        pieces.append(pca.transform(tokens[start : start + chunk_size]))
    return np.concatenate(pieces, axis=0)


def resize_float(array, size, nearest=False):
    if array.shape == (size, size):
        return array.astype(np.float32, copy=False)
    image = Image.fromarray(array.astype(np.float32), mode="F")
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BICUBIC
    return np.asarray(image.resize((size, size), resample=resample), dtype=np.float32)


def colorize_occn_scalar(normalized, valid, size):
    valid = valid.astype(np.float32)
    normalized = np.nan_to_num(normalized.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    normalized = np.clip(normalized, 0.0, 1.0) * valid
    normalized = resize_float(normalized, size)
    mask_hi = resize_float(valid, size, nearest=True) > 0.5

    flat = normalized.reshape(-1)
    channels = [np.interp(flat, OCCN_STOPS, OCCN_CMAP[:, channel]) for channel in range(3)]
    rgb = np.stack(channels, axis=1).reshape(size, size, 3)
    rgb[~mask_hi] = 0.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def pca_pair_to_images(observed, predicted, valid, max_samples, seed, size):
    observed_np = normalize_tokens(observed)
    predicted_np = normalize_tokens(predicted)
    valid_flat = valid.reshape(-1).astype(bool)

    pca = fit_shared_pca(observed_np, predicted_np, valid_flat, max_samples, seed)
    observed_rgb = transform_in_chunks(pca, observed_np)
    predicted_rgb = transform_in_chunks(pca, predicted_np)

    observed_scalar = observed_rgb[:, 0].reshape(PIX, PIX)
    predicted_scalar = predicted_rgb[:, 0].reshape(PIX, PIX)
    pair_values = np.concatenate(
        [observed_scalar.reshape(-1)[valid_flat], predicted_scalar.reshape(-1)[valid_flat]], axis=0
    )
    lo = float(np.percentile(pair_values, 1.0))
    hi = float(np.percentile(pair_values, 99.5))
    if hi <= lo:
        lo = float(pair_values.min())
        hi = float(pair_values.max())

    def render(scalar):
        normalized_source = np.clip((scalar - lo) / max(hi - lo, EPS), 0.0, 1.0)
        return colorize_occn_scalar(normalized_source, valid, size)

    return render(observed_scalar), render(predicted_scalar), pca.explained_variance_ratio_.tolist()


def save_feature_image(array, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(array, mode="RGB")
    image.save(path, dpi=(300, 300))


def cosine_residual_mean(a, b, valid):
    score = (F.normalize(a, dim=1) - F.normalize(b, dim=1)).pow(2).sum(1).sqrt()
    score = score[torch.from_numpy(valid.reshape(-1)).to(score.device)]
    return float(score.mean().detach().cpu())


def main():
    args = parse_args()
    set_seeds(args.seed)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    dataset = TestDataset(args.class_name, PIX, str(args.dataset_path))
    sample_idx = find_sample(dataset, args.defect_type, args.sample_id)
    (rgb, pc, _depth), _gt, _label, rgb_path = dataset[sample_idx]
    rgb = rgb.unsqueeze(0).to(device)
    pc = pc.unsqueeze(0).to(device)

    feature_extractor = MultimodalFeatures()
    feature_extractor.train()

    cfm_2dto3d, cfm_3dto2d, p_2dto3d, p_3dto2d = load_crossmodal_maps(args, device)

    with torch.no_grad():
        rgb_patch, xyz_patch = feature_extractor.get_features_maps(rgb, pc)
        pred_3d_from_rgb = cfm_2dto3d(rgb_patch)
        pred_rgb_from_3d = cfm_3dto2d(xyz_patch)

    valid = (xyz_patch.abs().sum(dim=1) > EPS).detach().cpu().numpy().reshape(PIX, PIX)

    observed_3d_img, predicted_3d_img, pca_3d = pca_pair_to_images(
        xyz_patch, pred_3d_from_rgb, valid, args.pca_samples, args.seed, args.image_size
    )
    observed_rgb_img, predicted_rgb_img, pca_rgb = pca_pair_to_images(
        rgb_patch, pred_rgb_from_3d, valid, args.pca_samples, args.seed + 1, args.image_size
    )

    stem = f"{args.class_name}_{args.defect_type}_{args.sample_id}"
    outputs = {
        "predicted_3d_from_rgb": args.output_dir / f"{stem}_3d_predicted_from_rgb_feature.png",
        "observed_3d": args.output_dir / f"{stem}_3d_observed_feature.png",
        "predicted_rgb_from_3d": args.output_dir / f"{stem}_rgb_predicted_from_3d_feature.png",
        "observed_rgb": args.output_dir / f"{stem}_rgb_observed_feature.png",
    }

    save_feature_image(predicted_3d_img, outputs["predicted_3d_from_rgb"])
    save_feature_image(observed_3d_img, outputs["observed_3d"])
    save_feature_image(predicted_rgb_img, outputs["predicted_rgb_from_3d"])
    save_feature_image(observed_rgb_img, outputs["observed_rgb"])

    manifest = {
        "sample": Path(rgb_path).as_posix(),
        "checkpoint_2d_to_3d": p_2dto3d.as_posix(),
        "checkpoint_3d_to_2d": p_3dto2d.as_posix(),
        "visualization": "Pairwise shared PCA on L2-normalized features; PC1 is rendered with the same OCCN colormap as bagel_crack_017_occn_fusion_map.png; black pixels are invalid 3D foreground.",
        "output_size": args.image_size,
        "pca_samples_per_map": args.pca_samples,
        "pca_explained_variance_3d_pair": pca_3d,
        "pca_explained_variance_rgb_pair": pca_rgb,
        "mean_cosine_residual_3d_pair": cosine_residual_mean(pred_3d_from_rgb, xyz_patch, valid),
        "mean_cosine_residual_rgb_pair": cosine_residual_mean(pred_rgb_from_3d, rgb_patch, valid),
        "outputs": {key: path.as_posix() for key, path in outputs.items()},
    }
    manifest_path = args.output_dir / f"{stem}_observed_vs_predicted_features_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
