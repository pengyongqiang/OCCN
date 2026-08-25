import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
OCCN_ROOT = Path(os.environ.get("OCCN_ROOT", SCRIPT_DIR.parents[1])).resolve()
WORKSPACE_ROOT = OCCN_ROOT
CODE_ROOT = OCCN_ROOT / "code"

for path in (CODE_ROOT, OCCN_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import models.full_models as full_models
from models.dataset import get_data_loader, mvtec3d_classes
from models.feature_transfer_nets import FeatureProjectionMLP
from models.features import MultimodalFeatures
from utils.metrics_utils import calculate_au_pro

full_models._DINO_CKPT = Path(os.environ.get("DINO_CKPT", OCCN_ROOT / "pretrained" / "dino_vitbase8_pretrain.pth"))
full_models._POINTMAE_CKPT = Path(os.environ.get("POINTMAE_CKPT", OCCN_ROOT / "pretrained" / "pointmae_pretrain.pth"))


EPS = 1e-8
PIX = 224
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1)


def set_seeds(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def nonzero_mean(score):
    valid = score[score != 0]
    if valid.numel() == 0:
        return score.new_tensor(EPS)
    return valid.mean().clamp_min(EPS)


def make_smoother(device):
    weight_l = torch.ones(1, 1, 5, 5, device=device) / 25
    weight_u = torch.ones(1, 1, 7, 7, device=device) / 49

    def smooth(score):
        x = score.reshape(1, 1, PIX, PIX)
        for _ in range(5):
            x = F.conv2d(x, padding=2, weight=weight_l)
        for _ in range(3):
            x = F.conv2d(x, padding=3, weight=weight_u)
        return x.reshape(PIX, PIX)

    return smooth


def rgb_observable_foreground_mask(rgb, border=10, k=3.0, min_threshold=0.05, dilate=9):
    mean = IMAGENET_MEAN.to(rgb.device, rgb.dtype)
    std = IMAGENET_STD.to(rgb.device, rgb.dtype)
    image = (rgb[0] * std + mean).clamp(0, 1)
    b = max(1, int(border))
    border_pixels = torch.cat(
        [
            image[:, :b, :].reshape(3, -1),
            image[:, -b:, :].reshape(3, -1),
            image[:, :, :b].reshape(3, -1),
            image[:, :, -b:].reshape(3, -1),
        ],
        dim=1,
    )
    bg = border_pixels.median(dim=1).values.reshape(3, 1, 1)
    dist = (image - bg).pow(2).sum(dim=0).sqrt()
    border_dist = torch.cat([dist[:b, :].reshape(-1), dist[-b:, :].reshape(-1), dist[:, :b].reshape(-1), dist[:, -b:].reshape(-1)])
    threshold = torch.maximum(border_dist.mean() + k * border_dist.std(unbiased=False), dist.new_tensor(min_threshold))
    mask = (dist > threshold).to(dist.dtype).reshape(1, 1, PIX, PIX)
    if dilate > 1:
        pad = dilate // 2
        mask = F.max_pool2d(mask, kernel_size=dilate, stride=1, padding=pad)
    return mask.reshape(PIX, PIX)


# Training optimizes cosine prediction loss. At inference, OCCN keeps the same
# normalized feature geometry and expresses deviations as patchwise Euclidean
# residuals, which are convenient for anomaly-map construction.
def residual(a, b):
    return (F.normalize(a, dim=1) - F.normalize(b, dim=1)).pow(2).sum(1).sqrt()


def rgb_tokens_from_patch(rgb_patch, resolution):
    if resolution == 224:
        return F.normalize(rgb_patch, dim=1)
    fmap = rgb_patch.T.reshape(1, 768, PIX, PIX)
    pooled = F.adaptive_avg_pool2d(fmap, (28, 28))
    return F.normalize(pooled.reshape(768, -1).T, dim=1)


def xyz_tokens_from_patch(xyz_patch, resolution):
    if resolution == 224:
        return F.normalize(xyz_patch, dim=1)
    fmap = xyz_patch.T.reshape(1, 1152, PIX, PIX)
    pooled = F.adaptive_avg_pool2d(fmap, (28, 28))
    return F.normalize(pooled.reshape(1152, -1).T, dim=1)


def parse_layer_ids(layer_text):
    if layer_text is None or str(layer_text).strip() == "":
        return None
    return [int(part.strip()) for part in str(layer_text).split(",") if part.strip()]


def rgb_multilayer_tokens_from_image(feature_extractor, rgb, layers):
    backbone = feature_extractor.deep_feature_extractor.rgb_backbone
    x = backbone.patch_embed(rgb)
    x = backbone._pos_embed(x)
    x = backbone.norm_pre(x)
    outputs = []
    wanted = set(layers)
    for idx, block in enumerate(backbone.blocks, start=1):
        x = block(x)
        if idx in wanted:
            y = backbone.norm(x)
            outputs.append(F.normalize(y[:, 1:].squeeze(0), dim=1))
    if not outputs:
        raise ValueError(f"No DINO layers captured from {layers}")
    return F.normalize(torch.cat(outputs, dim=1), dim=1)


def rgb_tokens_from_image(feature_extractor, rgb, resolution, layers=None):
    if layers is not None:
        if resolution != 28:
            raise ValueError("Multi-layer RGB memory currently supports only 28x28 tokens.")
        return rgb_multilayer_tokens_from_image(feature_extractor, rgb, layers)
    rgb_map = feature_extractor.deep_feature_extractor.forward_rgb_features(rgb)
    if resolution == 224:
        fmap = F.interpolate(rgb_map, size=(PIX, PIX), mode="bilinear", align_corners=False)
        return F.normalize(fmap.reshape(768, -1).T, dim=1)
    return F.normalize(rgb_map.reshape(768, -1).T, dim=1)


def rgb_global_embedding(tokens, mode):
    if mode == "mean":
        emb = tokens.mean(dim=0)
    elif mode == "mean_std":
        emb = torch.cat([tokens.mean(dim=0), tokens.std(dim=0, unbiased=False)], dim=0)
    elif mode == "mean_max":
        emb = torch.cat([tokens.mean(dim=0), tokens.max(dim=0).values], dim=0)
    else:
        raise ValueError(f"Unsupported RGB global embedding mode: {mode}")
    return F.normalize(emb, dim=0)


def rgb_global_embedding_from_image(feature_extractor, rgb, resolution, mode):
    tokens = rgb_tokens_from_image(feature_extractor, rgb, resolution)
    return rgb_global_embedding(tokens, mode)


def sample_tokens(tokens, max_count):
    if tokens.shape[0] <= max_count:
        return tokens
    idx = torch.randperm(tokens.shape[0], device=tokens.device)[:max_count]
    return tokens[idx]


def train_loader_for(class_name, args, indices=None, batch_size=1, shuffle=False):
    return get_data_loader(
        "train",
        class_name=class_name,
        img_size=PIX,
        dataset_path=args.dataset_path,
        batch_size=batch_size,
        shuffle=shuffle,
        indices=indices,
    )


def load_split_file(split_dir, class_name):
    if not split_dir:
        return None
    path = Path(split_dir) / f"{class_name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def build_rgb_memory(class_name, args, feature_extractor, device, indices=None):
    loader = train_loader_for(class_name, args, indices=indices)
    chunks = []
    layers = parse_layer_ids(args.rgb_memory_layers)
    with torch.no_grad():
        for (rgb, _pc, _depth), _label in tqdm(loader, desc=f"OCCN rgb-memory {class_name}", leave=False, disable=args.disable_progress):
            rgb = rgb.to(device)
            tokens = rgb_tokens_from_image(feature_extractor, rgb, args.rgb_memory_resolution, layers)
            if args.rgb_memory_spatial_mode == "position":
                if args.rgb_memory_resolution != 28:
                    raise ValueError("Position-conditioned RGB memory currently supports only 28x28 tokens.")
                chunks.append(tokens.detach().unsqueeze(0))
                continue
            if args.rgb_memory_resolution == 224:
                tokens = sample_tokens(tokens, args.rgb_memory_pixels_per_image)
            chunks.append(tokens.detach())
    if args.rgb_memory_spatial_mode == "position":
        return torch.cat(chunks, dim=0).contiguous()
    memory = torch.cat(chunks, dim=0)
    if memory.shape[0] > args.rgb_memory_max_tokens:
        generator = torch.Generator(device=device)
        generator.manual_seed(args.seed)
        idx = torch.randperm(memory.shape[0], generator=generator, device=device)[: args.rgb_memory_max_tokens]
        memory = memory[idx]
    return memory.contiguous()


def build_rgb_global_memory(class_name, args, feature_extractor, device, indices=None):
    loader = train_loader_for(class_name, args, indices=indices)
    chunks = []
    with torch.no_grad():
        for (rgb, _pc, _depth), _label in tqdm(loader, desc=f"OCCN rgb-global {class_name}", leave=False, disable=args.disable_progress):
            rgb = rgb.to(device)
            emb = rgb_global_embedding_from_image(
                feature_extractor,
                rgb,
                args.rgb_global_image_resolution,
                args.rgb_global_image_mode,
            )
            chunks.append(emb.detach().unsqueeze(0))
    return torch.cat(chunks, dim=0).contiguous()


def build_xyz_memory(class_name, args, feature_extractor, device, indices=None):
    loader = train_loader_for(class_name, args, indices=indices)
    chunks = []
    with torch.no_grad():
        for (rgb, pc, _depth), _label in tqdm(loader, desc=f"OCCN xyz-memory {class_name}", leave=False, disable=args.disable_progress):
            rgb = rgb.to(device)
            pc = pc.to(device)
            _rgb_patch, xyz_patch = feature_extractor.get_features_maps(rgb, pc)
            tokens = xyz_tokens_from_patch(xyz_patch, args.pred_g_memory_resolution)
            if args.pred_g_memory_resolution == 224:
                tokens = sample_tokens(tokens, args.pred_g_memory_pixels_per_image)
            chunks.append(tokens.detach())
    memory = torch.cat(chunks, dim=0)
    if memory.shape[0] > args.pred_g_memory_max_tokens:
        memory = sample_tokens(memory, args.pred_g_memory_max_tokens)
    return memory.contiguous()


def build_rgb_low_stats(class_name, args, device, indices=None):
    loader = train_loader_for(class_name, args, indices=indices)
    count = 0
    sum_rgb = None
    sum_sq = None
    with torch.no_grad():
        for (rgb, _pc, _depth), _label in tqdm(loader, desc=f"OCCN rgb-low {class_name}", leave=False, disable=args.disable_progress):
            rgb = rgb.to(device)
            if sum_rgb is None:
                sum_rgb = torch.zeros_like(rgb[0])
                sum_sq = torch.zeros_like(rgb[0])
            sum_rgb += rgb[0]
            sum_sq += rgb[0].pow(2)
            count += 1
    mean = sum_rgb / max(count, 1)
    var = (sum_sq / max(count, 1) - mean.pow(2)).clamp_min(1e-6)
    return {"mean": mean, "std": var.sqrt()}


def build_rgb_pos_stats(class_name, args, feature_extractor, device, indices=None):
    loader = train_loader_for(class_name, args, indices=indices)
    count = 0
    sum_feat = None
    sum_sq = None
    with torch.no_grad():
        for (rgb, _pc, _depth), _label in tqdm(loader, desc=f"OCCN rgb-pos {class_name}", leave=False, disable=args.disable_progress):
            rgb = rgb.to(device)
            tokens = rgb_tokens_from_image(feature_extractor, rgb, 28)
            if sum_feat is None:
                sum_feat = torch.zeros_like(tokens)
                sum_sq = torch.zeros_like(tokens)
            sum_feat += tokens
            sum_sq += tokens.pow(2)
            count += 1
    mean = sum_feat / max(count, 1)
    var = (sum_sq / max(count, 1) - mean.pow(2)).clamp_min(1e-6)
    return {"mean": mean, "std": var.sqrt()}


def rgb_low_map(rgb, stats, smooth):
    z = (rgb[0] - stats["mean"]) / stats["std"]
    score = z.pow(2).mean(dim=0)
    return smooth(score).clamp_min(0)


def rgb_pos_map(rgb_patch, stats, smooth):
    tokens = rgb_tokens_from_patch(rgb_patch, 28)
    score = ((tokens - stats["mean"]) / stats["std"]).pow(2).mean(dim=1)
    score = F.interpolate(score.reshape(1, 1, 28, 28), size=(PIX, PIX), mode="bilinear", align_corners=False)
    return smooth(score.reshape(PIX, PIX)).clamp_min(0)


def nearest_memory_distance(tokens, memory, chunk_size, return_indices=False):
    distances = []
    indices = []
    for start in range(0, tokens.shape[0], chunk_size):
        chunk = tokens[start : start + chunk_size]
        nearest = torch.cdist(chunk, memory).min(dim=1)
        distances.append(nearest.values)
        if return_indices:
            indices.append(nearest.indices)
    dist = torch.cat(distances, dim=0)
    if return_indices:
        return dist, torch.cat(indices, dim=0)
    return dist


def build_memory_radius(memory, k, chunk_size):
    if memory.dim() != 2:
        raise ValueError("Density-normalized memory currently supports only global token memory.")
    pieces = []
    topk = max(2, k + 1)
    for start in range(0, memory.shape[0], chunk_size):
        chunk = memory[start : start + chunk_size]
        values = torch.cdist(chunk, memory).topk(topk, dim=1, largest=False).values
        pieces.append(values[:, -1])
    return torch.cat(pieces, dim=0).clamp_min(EPS)


def nearest_position_memory_distance(tokens, memory):
    return (tokens.unsqueeze(0) - memory).pow(2).sum(dim=2).sqrt().min(dim=0).values


def rgb_global_image_score(feature_extractor, rgb, memory, resolution, mode):
    emb = rgb_global_embedding_from_image(feature_extractor, rgb, resolution, mode)
    return torch.cdist(emb.reshape(1, -1), memory).min()


def pred_g_image_map(feature_extractor, cfm_2dto3d, rgb, pc, memory, smooth, resolution, chunk_size):
    rgb_patch, _xyz_patch = feature_extractor.get_features_maps(rgb, pc)
    pred_g_tokens = xyz_tokens_from_patch(cfm_2dto3d(rgb_patch), resolution)
    return memory_map_from_tokens(pred_g_tokens, memory, smooth, resolution, chunk_size, 1.0)


def rgb_memory_map(rgb_patch, memory, smooth, resolution, chunk_size, power, spatial_mode, density_radius=None):
    tokens = rgb_tokens_from_patch(rgb_patch, resolution)
    return memory_map_from_tokens(tokens, memory, smooth, resolution, chunk_size, power, spatial_mode, density_radius)


def rgb_memory_map_from_image(feature_extractor, rgb, memory, smooth, resolution, chunk_size, power, spatial_mode, density_radius=None, layers=None):
    tokens = rgb_tokens_from_image(feature_extractor, rgb, resolution, layers)
    return memory_map_from_tokens(tokens, memory, smooth, resolution, chunk_size, power, spatial_mode, density_radius)


def memory_map_from_tokens(tokens, memory, smooth, resolution, chunk_size, power=1.0, spatial_mode="global", density_radius=None):
    # Memory evidence compares observed tokens with same-modality normal tokens.
    # The main path does not insert mapped/predicted missing-modality features
    # into these normal memory banks.
    if spatial_mode == "position":
        if resolution != 28:
            raise ValueError("Position-conditioned RGB memory currently supports only 28x28 tokens.")
        dist = nearest_position_memory_distance(tokens, memory).pow(power)
    elif spatial_mode == "global":
        if density_radius is None:
            dist = nearest_memory_distance(tokens, memory, chunk_size)
        else:
            dist, idx = nearest_memory_distance(tokens, memory, chunk_size, return_indices=True)
            dist = dist / density_radius[idx].clamp_min(EPS)
        dist = dist.pow(power)
    else:
        raise ValueError(f"Unsupported RGB memory spatial mode: {spatial_mode}")
    if resolution == 224:
        score = dist.reshape(PIX, PIX)
    else:
        score = F.interpolate(dist.reshape(1, 1, 28, 28), size=(PIX, PIX), mode="bilinear", align_corners=False).reshape(PIX, PIX)
    return smooth(score).clamp_min(0)


def load_models(args, class_name, device):
    cfm_2dto3d = FeatureProjectionMLP(in_features=768, out_features=1152)
    cfm_3dto2d = FeatureProjectionMLP(in_features=1152, out_features=768)
    root = Path(args.checkpoint_folder)
    p_2dto3d = root / class_name / f"CFM_2Dto3D_{class_name}_{args.epochs_no}ep_{args.batch_size}bs.pth"
    p_3dto2d = root / class_name / f"CFM_3Dto2D_{class_name}_{args.epochs_no}ep_{args.batch_size}bs.pth"
    cfm_2dto3d.load_state_dict(torch.load(p_2dto3d, map_location=device))
    cfm_3dto2d.load_state_dict(torch.load(p_3dto2d, map_location=device))
    cfm_2dto3d.to(device).eval()
    cfm_3dto2d.to(device).eval()
    return cfm_2dto3d, cfm_3dto2d


def score_maps(
    feature_extractor,
    cfm_2dto3d,
    cfm_3dto2d,
    rgb,
    pc,
    smooth,
    rgb_memory=None,
    rgb_memory_extractor=None,
    rgb_memory_weight=0.0,
    rgb_cycle_weight=1.0,
    rgb_memory_resolution=28,
    rgb_memory_chunk_size=4096,
    rgb_memory_power=1.0,
    rgb_memory_spatial_mode="global",
    rgb_memory_density_radius=None,
    rgb_memory_layers=None,
    pred_g_memory=None,
    pred_g_memory_weight=0.0,
    pred_g_memory_resolution=28,
    pred_g_memory_chunk_size=4096,
    mask_rgb_only_with_xyz=False,
    rgb_low_stats=None,
    rgb_low_weight=0.0,
    rgb_pos_stats=None,
    rgb_pos_weight=0.0,
    rgb_fusion_mode="sum",
    rgb_component_scales=None,
    return_components=False,
):
    rgb_patch, xyz_patch = feature_extractor.get_features_maps(rgb, pc)
    xyz_mask = xyz_patch.sum(axis=-1) == 0

    rgb_from_xyz = cfm_3dto2d(xyz_patch)
    xyz_from_rgb = cfm_2dto3d(rgb_patch)

    # Complete RGB+3D inference directly compares both observed modalities.
    # The product emphasizes bidirectional violations and suppresses isolated
    # one-way mapping noise.
    s_3d = residual(xyz_from_rgb, xyz_patch)
    s_2d = residual(rgb_from_xyz, rgb_patch)
    s_3d[xyz_mask] = 0
    s_2d[xyz_mask] = 0
    complete = smooth((s_2d * s_3d).reshape(PIX, PIX))

    rgb_components = {}
    rgb_only = rgb.new_zeros((PIX, PIX))
    if rgb_cycle_weight > 0:
        # RGB cycle evidence: RGB -> predicted 3D -> reconstructed RGB.
        rgb_cycle = cfm_3dto2d(cfm_2dto3d(rgb_patch))
        rgb_cycle_score = smooth(residual(rgb_cycle, rgb_patch).reshape(PIX, PIX))
        rgb_components["cycle"] = rgb_cycle_score
        rgb_only = rgb_only + rgb_cycle_weight * rgb_cycle_score
    if rgb_memory is not None and rgb_memory_weight > 0:
        # RGB memory evidence: distance from observed RGB tokens to the RGB
        # normal support estimated from normal training samples.
        if rgb_memory_extractor is None:
            support_score = rgb_memory_map(
                rgb_patch,
                rgb_memory,
                smooth,
                rgb_memory_resolution,
                rgb_memory_chunk_size,
                rgb_memory_power,
                rgb_memory_spatial_mode,
                rgb_memory_density_radius,
            )
        else:
            support_score = rgb_memory_map_from_image(
                rgb_memory_extractor,
                rgb,
                rgb_memory,
                smooth,
                rgb_memory_resolution,
                rgb_memory_chunk_size,
                rgb_memory_power,
                rgb_memory_spatial_mode,
                rgb_memory_density_radius,
                rgb_memory_layers,
            )
        rgb_components["memory"] = support_score
        rgb_only = rgb_only + rgb_memory_weight * support_score
    if pred_g_memory is not None and pred_g_memory_weight > 0:
        # Auxiliary branch retained for controlled experiments with predicted
        # 3D evidence; it is disabled in the main OCCN setting unless requested.
        pred_g_tokens = xyz_tokens_from_patch(xyz_from_rgb, pred_g_memory_resolution)
        pred_g_score = memory_map_from_tokens(
            pred_g_tokens,
            pred_g_memory,
            smooth,
            pred_g_memory_resolution,
            pred_g_memory_chunk_size,
            1.0,
        )
        rgb_components["pred_g"] = pred_g_score
        rgb_only = rgb_only + pred_g_memory_weight * pred_g_score
    if rgb_low_stats is not None and rgb_low_weight > 0:
        low_score = rgb_low_map(rgb, rgb_low_stats, smooth)
        rgb_components["low"] = low_score
        rgb_only = rgb_only + rgb_low_weight * low_score
    if rgb_pos_stats is not None and rgb_pos_weight > 0:
        pos_score = rgb_pos_map(rgb_patch, rgb_pos_stats, smooth)
        rgb_components["pos"] = pos_score
        rgb_only = rgb_only + rgb_pos_weight * pos_score
    if rgb_fusion_mode == "calibrated_max" and rgb_components:
        normed = []
        for name, component in rgb_components.items():
            scale = 1.0
            if rgb_component_scales is not None and name in rgb_component_scales:
                scale = max(float(rgb_component_scales[name]), EPS)
            normed.append(component / (scale * scale))
        rgb_only = torch.stack(normed, dim=0).amax(dim=0)
    elif rgb_fusion_mode != "sum":
        raise ValueError(f"Unsupported RGB fusion mode: {rgb_fusion_mode}")
    if mask_rgb_only_with_xyz:
        rgb_only = rgb_only.clone()
        rgb_only.reshape(-1)[xyz_mask] = 0

    xyz_cycle = cfm_2dto3d(cfm_3dto2d(xyz_patch))
    xyz_only = residual(xyz_cycle, xyz_patch)
    xyz_only[xyz_mask] = 0
    xyz_only = smooth(xyz_only.reshape(PIX, PIX))

    maps = {
        "RG": complete.clamp_min(0),
        "R": rgb_only.clamp_min(0),
        "G": xyz_only.clamp_min(0),
    }
    if return_components:
        return maps, {name: value.clamp_min(0) for name, value in rgb_components.items()}
    return maps


def image_score_from_map(score, image_aggregation="cfm_max", cvar_frac=0.01):
    # Default image scoring matches the paper: peak response normalized by the
    # nonzero mean of the same anomaly map.
    if image_aggregation == "mean":
        return score.mean()
    if image_aggregation == "cvar":
        values = score.reshape(-1)
        k = max(1, int(round(values.numel() * cvar_frac)))
        return values.topk(k).values.mean()
    mean_nz = nonzero_mean(score)
    return (score / torch.sqrt(mean_nz)).max()


def cfm_metric_views(score, image_aggregation="cfm_max", cvar_frac=0.01):
    mean_all = score.mean().clamp_min(EPS)
    mean_nz = nonzero_mean(score)
    return {
        "aupro_map": (score / mean_nz).detach().cpu().numpy(),
        "image": float(image_score_from_map(score, image_aggregation, cvar_frac).detach().cpu()),
        "pixel": (score / torch.sqrt(mean_all)).reshape(-1).detach().cpu().numpy(),
    }


def collect_rgb_component_scales(class_name, args, feature_extractor, rgb_memory_extractor, device, context, indices=None):
    if args.rgb_fusion_mode != "calibrated_max":
        return None
    loader = train_loader_for(class_name, args, indices=indices)
    scores = {}
    with torch.no_grad():
        for (rgb, pc, _depth), _label in tqdm(loader, desc=f"OCCN rgb-scale {class_name}", leave=False, disable=args.disable_progress):
            rgb = rgb.to(device)
            pc = pc.to(device)
            _maps, components = score_maps(
                feature_extractor,
                context["cfm_2dto3d"],
                context["cfm_3dto2d"],
                rgb,
                pc,
                context["smooth"],
                rgb_memory=context["rgb_memory"],
                rgb_memory_extractor=rgb_memory_extractor,
                rgb_memory_weight=args.rgb_memory_weight,
                rgb_cycle_weight=args.rgb_cycle_weight,
                rgb_memory_resolution=args.rgb_memory_resolution,
                rgb_memory_chunk_size=args.rgb_memory_chunk_size,
                rgb_memory_power=args.rgb_memory_power,
                rgb_memory_spatial_mode=args.rgb_memory_spatial_mode,
                rgb_memory_density_radius=context["rgb_memory_density_radius"],
                rgb_memory_layers=parse_layer_ids(args.rgb_memory_layers),
                pred_g_memory=context["pred_g_memory"],
                pred_g_memory_weight=args.pred_g_memory_weight,
                pred_g_memory_resolution=args.pred_g_memory_resolution,
                pred_g_memory_chunk_size=args.pred_g_memory_chunk_size,
                mask_rgb_only_with_xyz=args.mask_rgb_only_with_xyz,
                rgb_low_stats=context["rgb_low_stats"],
                rgb_low_weight=args.rgb_low_weight,
                rgb_pos_stats=context["rgb_pos_stats"],
                rgb_pos_weight=args.rgb_pos_weight,
                rgb_fusion_mode="sum",
                return_components=True,
            )
            for name, component in components.items():
                scores.setdefault(name, []).append(cfm_metric_views(component)["image"])
    scales = {}
    for name, values in scores.items():
        scales[name] = float(np.quantile(np.array(values, dtype=np.float64), args.rgb_component_quantile))
    print("RGB_COMPONENT_SCALES=" + json.dumps({class_name: scales}, ensure_ascii=False), flush=True)
    return scales


def collect_mask_map_factors(calib, args):
    if not args.mask_score_scaling:
        return {key: 1.0 for key in calib}
    # q95 scale factors are estimated only from normal training maps and then
    # reused at test time; no abnormal validation data is consulted.
    image_quantiles = {}
    for key, maps in calib.items():
        image_scores = [cfm_metric_views(score, args.image_aggregation, args.cvar_frac)["image"] for score in maps]
        image_quantiles[key] = float(np.quantile(np.array(image_scores, dtype=np.float64), args.mask_scale_quantile))
    ref = max(image_quantiles.get("RG", 1.0), EPS)
    factors = {}
    for key, value in image_quantiles.items():
        q = max(value, EPS)
        factors[key] = float((ref / q) ** 2)
    print("MASK_MAP_FACTORS=" + json.dumps({"quantile": image_quantiles, "factor": factors}, ensure_ascii=False), flush=True)
    return factors


def missing_indices(num_items, rate, seed):
    rng = np.random.default_rng(seed)
    count = int(round(num_items * rate))
    return set(rng.choice(num_items, size=count, replace=False).tolist())


def both_missing_indices(num_items, rate, seed):
    rng = np.random.default_rng(seed)
    count_each = int(round(num_items * rate / 2.0))
    perm = rng.permutation(num_items)
    rgb_missing = set(perm[:count_each].tolist())
    pc_missing = set(perm[count_each : 2 * count_each].tolist())
    return rgb_missing, pc_missing


def compute_metrics(gts, image_labels, pixel_labels, states):
    out = {}
    y_img = np.array(image_labels)
    y_pix = np.array(pixel_labels)
    for name, state in states.items():
        au_pros, _ = calculate_au_pro(gts, state["aupro_maps"])
        out[name] = {
            "I-AUROC": float(roc_auc_score(y_img, np.array(state["image"]))),
            "AUPRO": float(au_pros[0]),
            "AUPRO@10%": float(au_pros[1]),
            "AUPRO@5%": float(au_pros[2]),
            "AUPRO@1%": float(au_pros[3]),
            "P-AUROC": float(roc_auc_score(y_pix, np.array(state["pixel"]))),
        }
    return out


def evaluate_class(class_name, class_idx, args, feature_extractor, rgb_memory_extractor, device):
    cfm_2dto3d, cfm_3dto2d = load_models(args, class_name, device)
    smooth = make_smoother(device)
    train_split = load_split_file(args.train_split_dir, class_name)
    test_split = load_split_file(args.test_split_dir, class_name)
    train_complete_indices = train_split.get("complete") if train_split else None
    train_rgb_indices = train_split.get("rgb_available") if train_split else None
    train_pc_indices = train_split.get("pc_available") if train_split else None
    memory_source = rgb_memory_extractor if rgb_memory_extractor is not None else feature_extractor
    # Normal memories are rebuilt from the active normal-training split for each
    # evaluation run. They are data structures rather than learned checkpoints.
    rgb_memory = build_rgb_memory(class_name, args, memory_source, device, indices=train_rgb_indices) if args.rgb_memory_weight > 0 else None
    rgb_memory_density_radius = None
    if args.rgb_memory_density_k > 0 and rgb_memory is not None:
        rgb_memory_density_radius = build_memory_radius(rgb_memory, args.rgb_memory_density_k, args.rgb_memory_density_chunk_size)
    rgb_global_memory = build_rgb_global_memory(class_name, args, memory_source, device, indices=train_rgb_indices) if args.rgb_global_image_weight > 0 else None
    pred_g_memory = build_xyz_memory(class_name, args, feature_extractor, device, indices=train_pc_indices) if (args.pred_g_memory_weight > 0 or args.rgb_pred_g_image_weight > 0) else None
    rgb_low_stats = build_rgb_low_stats(class_name, args, device, indices=train_rgb_indices) if args.rgb_low_weight > 0 else None
    rgb_pos_stats = build_rgb_pos_stats(class_name, args, memory_source, device, indices=train_rgb_indices) if args.rgb_pos_weight > 0 else None
    context = {
        "cfm_2dto3d": cfm_2dto3d,
        "cfm_3dto2d": cfm_3dto2d,
        "smooth": smooth,
        "rgb_memory": rgb_memory,
        "rgb_memory_density_radius": rgb_memory_density_radius,
        "pred_g_memory": pred_g_memory,
        "rgb_low_stats": rgb_low_stats,
        "rgb_pos_stats": rgb_pos_stats,
    }
    rgb_component_scales = collect_rgb_component_scales(class_name, args, feature_extractor, rgb_memory_extractor, device, context, indices=train_rgb_indices)

    calib = {"RG": [], "R": [], "G": []}
    rgb_foreground_image_calib = []
    rgb_global_train_scores = []
    rgb_local_train_scores = []
    calib_groups = {
        "RG": train_complete_indices,
        "R": train_rgb_indices,
        "G": train_pc_indices,
    }
    with torch.no_grad():
        # Collect normal-only calibration maps for the observable paths before
        # routing any test sample.
        for calib_key, calib_indices in calib_groups.items():
            train_loader = train_loader_for(class_name, args, indices=calib_indices)
            for (rgb, pc, _depth), _label in tqdm(train_loader, desc=f"OCCN calib {class_name} {calib_key}", leave=False, disable=args.disable_progress):
                rgb = rgb.to(device)
                pc = pc.to(device)
                maps = score_maps(
                    feature_extractor,
                    cfm_2dto3d,
                    cfm_3dto2d,
                    rgb,
                    pc,
                    smooth,
                    rgb_memory=rgb_memory,
                    rgb_memory_extractor=rgb_memory_extractor,
                    rgb_memory_weight=args.rgb_memory_weight,
                    rgb_cycle_weight=args.rgb_cycle_weight,
                    rgb_memory_resolution=args.rgb_memory_resolution,
                    rgb_memory_chunk_size=args.rgb_memory_chunk_size,
                    rgb_memory_power=args.rgb_memory_power,
                    rgb_memory_spatial_mode=args.rgb_memory_spatial_mode,
                    rgb_memory_density_radius=rgb_memory_density_radius,
                    rgb_memory_layers=parse_layer_ids(args.rgb_memory_layers),
                    pred_g_memory=pred_g_memory,
                    pred_g_memory_weight=args.pred_g_memory_weight,
                    pred_g_memory_resolution=args.pred_g_memory_resolution,
                    pred_g_memory_chunk_size=args.pred_g_memory_chunk_size,
                    mask_rgb_only_with_xyz=args.mask_rgb_only_with_xyz,
                    rgb_low_stats=rgb_low_stats,
                    rgb_low_weight=args.rgb_low_weight,
                    rgb_pos_stats=rgb_pos_stats,
                    rgb_pos_weight=args.rgb_pos_weight,
                    rgb_fusion_mode=args.rgb_fusion_mode,
                    rgb_component_scales=rgb_component_scales,
                )
                calib[calib_key].append(maps[calib_key].detach())
                if calib_key == "R" and args.rgb_foreground_mask:
                    fg_map = maps["R"] * rgb_observable_foreground_mask(
                        rgb,
                        border=args.rgb_foreground_border,
                        k=args.rgb_foreground_k,
                        min_threshold=args.rgb_foreground_min_threshold,
                        dilate=args.rgb_foreground_dilate,
                    )
                    rgb_foreground_image_calib.append(cfm_metric_views(fg_map, args.image_aggregation, args.cvar_frac)["image"])
                if calib_key == "R" and rgb_global_memory is not None:
                    global_score = rgb_global_image_score(
                        memory_source,
                        rgb,
                        rgb_global_memory,
                        args.rgb_global_image_resolution,
                        args.rgb_global_image_mode,
                    )
                    rgb_global_train_scores.append(float(global_score.detach().cpu()))
                    rgb_local_train_scores.append(cfm_metric_views(maps["R"], args.image_aggregation, args.cvar_frac)["image"])
    calib = {key: torch.stack(value, dim=0) for key, value in calib.items()}
    mask_map_factors = collect_mask_map_factors(calib, args)
    image_score_stats = {
        key: [cfm_metric_views(score, args.image_aggregation, args.cvar_frac)["image"] for score in maps]
        for key, maps in calib.items()
    }
    rgb_global_image_scale = 1.0
    pred_g_image_scale = 1.0
    pred_g_image_calib = []
    if rgb_global_memory is not None:
        local_q = float(np.quantile(np.array(rgb_local_train_scores, dtype=np.float64), args.rgb_global_image_quantile))
        global_q = float(np.quantile(np.array(rgb_global_train_scores, dtype=np.float64), args.rgb_global_image_quantile))
        rgb_global_image_scale = local_q / max(global_q, EPS)
        print(
            "RGB_GLOBAL_IMAGE_SCALE="
            + json.dumps(
                {
                    class_name: {
                        "local_quantile": local_q,
                        "global_quantile": global_q,
                        "scale": rgb_global_image_scale,
                    }
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if pred_g_memory is not None and args.rgb_pred_g_image_weight > 0:
        train_loader_pred = train_loader_for(class_name, args, indices=train_pc_indices)
        r_image_calib = image_score_stats["R"]
        with torch.no_grad():
            for (rgb, pc, _depth), _label in tqdm(train_loader_pred, desc=f"OCCN predG-image-scale {class_name}", leave=False, disable=args.disable_progress):
                rgb = rgb.to(device)
                pc = pc.to(device)
                pg_map = pred_g_image_map(
                    feature_extractor,
                    cfm_2dto3d,
                    rgb,
                    pc,
                    pred_g_memory,
                    smooth,
                    args.pred_g_memory_resolution,
                    args.pred_g_memory_chunk_size,
                )
                pred_g_image_calib.append(cfm_metric_views(pg_map, args.image_aggregation, args.cvar_frac)["image"])
        r_q = float(np.quantile(np.array(r_image_calib, dtype=np.float64), args.rgb_pred_g_image_quantile))
        pg_q = float(np.quantile(np.array(pred_g_image_calib, dtype=np.float64), args.rgb_pred_g_image_quantile))
        pred_g_image_scale = r_q / max(pg_q, EPS)
        print(
            "PRED_G_IMAGE_SCALE="
            + json.dumps({class_name: {"r_q": r_q, "pred_g_q": pg_q, "scale": pred_g_image_scale}}, ensure_ascii=False),
            flush=True,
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
    rate_tag = f"{int(round(args.missing_rate * 100))}"
    complete_name = "0_complete_occn"
    rgb_name = f"{rate_tag}_rgb_missing_occn"
    pc_name = f"{rate_tag}_pc_missing_occn"
    both_name = f"{rate_tag}_both_missing_occn"
    states = {
        complete_name: {"aupro_maps": [], "image": [], "pixel": []},
        rgb_name: {"aupro_maps": [], "image": [], "pixel": []},
        pc_name: {"aupro_maps": [], "image": [], "pixel": []},
        both_name: {"aupro_maps": [], "image": [], "pixel": []},
    }
    gts, image_labels, pixel_labels = [], [], []
    diag = {name: {"normal": [], "anom": []} for name in states}

    with torch.no_grad():
        for idx, ((rgb, pc, _depth), gt, label, _rgb_path) in enumerate(tqdm(test_loader, desc=f"OCCN eval {class_name}", leave=False, disable=args.disable_progress)):
            rgb = rgb.to(device)
            pc = pc.to(device)
            label_i = int(label.item() if hasattr(label, "item") else label[0])
            raw = score_maps(
                feature_extractor,
                cfm_2dto3d,
                cfm_3dto2d,
                rgb,
                pc,
                smooth,
                rgb_memory=rgb_memory,
                rgb_memory_extractor=rgb_memory_extractor,
                rgb_memory_weight=args.rgb_memory_weight,
                rgb_cycle_weight=args.rgb_cycle_weight,
                rgb_memory_resolution=args.rgb_memory_resolution,
                rgb_memory_chunk_size=args.rgb_memory_chunk_size,
                rgb_memory_power=args.rgb_memory_power,
                rgb_memory_spatial_mode=args.rgb_memory_spatial_mode,
                rgb_memory_density_radius=rgb_memory_density_radius,
                rgb_memory_layers=parse_layer_ids(args.rgb_memory_layers),
                pred_g_memory=pred_g_memory,
                pred_g_memory_weight=args.pred_g_memory_weight,
                pred_g_memory_resolution=args.pred_g_memory_resolution,
                pred_g_memory_chunk_size=args.pred_g_memory_chunk_size,
                mask_rgb_only_with_xyz=args.mask_rgb_only_with_xyz,
                rgb_low_stats=rgb_low_stats,
                rgb_low_weight=args.rgb_low_weight,
                rgb_pos_stats=rgb_pos_stats,
                rgb_pos_weight=args.rgb_pos_weight,
                rgb_fusion_mode=args.rgb_fusion_mode,
                rgb_component_scales=rgb_component_scales,
            )
            rgb_image_raw = None
            if args.rgb_image_memory_power > 0 and (idx in pc_missing or idx in both_pc_missing):
                rgb_image_raw = score_maps(
                    feature_extractor,
                    cfm_2dto3d,
                    cfm_3dto2d,
                    rgb,
                    pc,
                    smooth,
                    rgb_memory=rgb_memory,
                    rgb_memory_extractor=rgb_memory_extractor,
                    rgb_memory_weight=args.rgb_memory_weight,
                    rgb_cycle_weight=args.rgb_cycle_weight,
                    rgb_memory_resolution=args.rgb_memory_resolution,
                    rgb_memory_chunk_size=args.rgb_memory_chunk_size,
                    rgb_memory_power=args.rgb_image_memory_power,
                    rgb_memory_spatial_mode=args.rgb_memory_spatial_mode,
                    rgb_memory_density_radius=rgb_memory_density_radius,
                    rgb_memory_layers=parse_layer_ids(args.rgb_memory_layers),
                    pred_g_memory=pred_g_memory,
                    pred_g_memory_weight=args.pred_g_memory_weight,
                    pred_g_memory_resolution=args.pred_g_memory_resolution,
                    pred_g_memory_chunk_size=args.pred_g_memory_chunk_size,
                    mask_rgb_only_with_xyz=args.mask_rgb_only_with_xyz,
                    rgb_low_stats=rgb_low_stats,
                    rgb_low_weight=args.rgb_low_weight,
                    rgb_pos_stats=rgb_pos_stats,
                    rgb_pos_weight=args.rgb_pos_weight,
                    rgb_fusion_mode=args.rgb_fusion_mode,
                    rgb_component_scales=rgb_component_scales,
                )
            rgb_score = raw["R"]
            rgb_foreground_image_score = None
            needs_rgb_only = idx in pc_missing or idx in both_pc_missing
            if args.rgb_foreground_mask and needs_rgb_only:
                foreground_mask = rgb_observable_foreground_mask(
                    rgb,
                    border=args.rgb_foreground_border,
                    k=args.rgb_foreground_k,
                    min_threshold=args.rgb_foreground_min_threshold,
                    dilate=args.rgb_foreground_dilate,
                )
                foreground_source = rgb_image_raw["R"] if (args.rgb_foreground_image_only and rgb_image_raw is not None) else rgb_score
                rgb_foreground_score = foreground_source * foreground_mask
                if args.rgb_foreground_image_only:
                    rgb_foreground_image_score = rgb_foreground_score
                else:
                    rgb_score = rgb_foreground_score
            cond_scores = {
                complete_name: raw["RG"] * mask_map_factors["RG"],
                rgb_name: (raw["G"] * mask_map_factors["G"]) if idx in rgb_missing else (raw["RG"] * mask_map_factors["RG"]),
                pc_name: (rgb_score * mask_map_factors["R"]) if idx in pc_missing else (raw["RG"] * mask_map_factors["RG"]),
                both_name: (raw["G"] * mask_map_factors["G"]) if idx in both_rgb_missing else (rgb_score * mask_map_factors["R"]) if idx in both_pc_missing else (raw["RG"] * mask_map_factors["RG"]),
            }
            rgb_global_override = None
            if rgb_global_memory is not None and (idx in pc_missing or idx in both_pc_missing):
                global_score = rgb_global_image_score(
                    memory_source,
                    rgb,
                    rgb_global_memory,
                    args.rgb_global_image_resolution,
                    args.rgb_global_image_mode,
                )
                rgb_global_override = float((global_score * rgb_global_image_scale * args.rgb_global_image_weight).detach().cpu())
            pred_g_image_override = None
            if pred_g_memory is not None and args.rgb_pred_g_image_weight > 0 and (idx in pc_missing or idx in both_pc_missing):
                pg_map = pred_g_image_map(
                    feature_extractor,
                    cfm_2dto3d,
                    rgb,
                    pc,
                    pred_g_memory,
                    smooth,
                    args.pred_g_memory_resolution,
                    args.pred_g_memory_chunk_size,
                )
                pg_image = cfm_metric_views(pg_map, args.image_aggregation, args.cvar_frac)["image"]
                pred_g_image_override = pg_image * pred_g_image_scale * args.rgb_pred_g_image_weight
            for name, score in cond_scores.items():
                views = cfm_metric_views(score, args.image_aggregation, args.cvar_frac)
                image_score = views["image"]
                is_rgb_only_condition = (name == pc_name and idx in pc_missing) or (name == both_name and idx in both_pc_missing)
                if is_rgb_only_condition and rgb_global_override is not None:
                    if args.rgb_global_image_combine == "max":
                        image_score = max(image_score, rgb_global_override)
                    elif args.rgb_global_image_combine == "add":
                        image_score = image_score + rgb_global_override
                    else:
                        raise ValueError(f"Unsupported RGB global image combine: {args.rgb_global_image_combine}")
                if is_rgb_only_condition and rgb_image_raw is not None:
                    image_score = cfm_metric_views(rgb_image_raw["R"], args.image_aggregation, args.cvar_frac)["image"]
                if is_rgb_only_condition and pred_g_image_override is not None:
                    if args.rgb_pred_g_image_combine == "max":
                        image_score = max(image_score, pred_g_image_override)
                    elif args.rgb_pred_g_image_combine == "add":
                        image_score = image_score + pred_g_image_override
                    else:
                        raise ValueError(f"Unsupported pred-G image combine: {args.rgb_pred_g_image_combine}")
                if is_rgb_only_condition and rgb_foreground_image_score is not None:
                    image_score = cfm_metric_views(rgb_foreground_image_score, args.image_aggregation, args.cvar_frac)["image"]
                states[name]["aupro_maps"].append(views["aupro_map"])
                states[name]["image"].append(image_score)
                states[name]["pixel"].extend(views["pixel"].tolist())
                diag[name]["anom" if label_i else "normal"].append(image_score)

            gts.append(gt.squeeze().cpu().numpy())
            image_labels.append(label_i)
            pixel_labels.extend(gt.flatten().cpu().numpy().tolist())

    return {
        "samples": len(test_loader.dataset),
        "rgb_missing_samples": len(rgb_missing),
        "pc_missing_samples": len(pc_missing),
        "both_rgb_missing_samples": len(both_rgb_missing),
        "both_pc_missing_samples": len(both_pc_missing),
        "metrics": compute_metrics(gts, image_labels, pixel_labels, states),
        "score_diag": {
            name: {
                "normal_mean": float(np.mean(values["normal"])) if values["normal"] else 0.0,
                "anom_mean": float(np.mean(values["anom"])) if values["anom"] else 0.0,
            }
            for name, values in diag.items()
        },
    }


def run(args):
    set_seeds(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output = Path(args.output_folder)
    output.mkdir(parents=True, exist_ok=True)
    print("CONFIG=" + json.dumps(vars(args) | {"device": device}, ensure_ascii=False), flush=True)
    feature_extractor = MultimodalFeatures()
    # Match CFM training/inference: the frozen extractor is intentionally kept in
    # train mode so BatchNorm/dropout-like internals follow the original feature
    # distribution used by the released CFM checkpoints.
    feature_extractor.train()
    rgb_memory_extractor = None
    if args.rgb_memory_weight > 0 and args.rgb_memory_encoder_mode == "eval":
        rgb_memory_extractor = MultimodalFeatures()
        rgb_memory_extractor.eval()
    elif args.rgb_memory_weight > 0 and parse_layer_ids(args.rgb_memory_layers) is not None:
        rgb_memory_extractor = feature_extractor

    per_class = {}
    for class_idx, class_name in enumerate(args.classes):
        result = evaluate_class(class_name, class_idx, args, feature_extractor, rgb_memory_extractor, device)
        per_class[class_name] = result
        compact = {
            condition: {metric: round(value, 4) for metric, value in result["metrics"][condition].items()}
            for condition in result["metrics"]
        }
        print("CLASS_RESULT=" + json.dumps({class_name: compact}, ensure_ascii=False), flush=True)
        print("SCORE_DIAG=" + json.dumps({class_name: result["score_diag"]}, ensure_ascii=False), flush=True)

    metric_names = ["I-AUROC", "AUPRO", "AUPRO@10%", "AUPRO@5%", "AUPRO@1%", "P-AUROC"]
    mean = {}
    rate_tag = f"{int(round(args.missing_rate * 100))}"
    for condition in [
        "0_complete_occn",
        f"{rate_tag}_rgb_missing_occn",
        f"{rate_tag}_pc_missing_occn",
        f"{rate_tag}_both_missing_occn",
    ]:
        mean[condition] = {
            metric: float(np.mean([per_class[c]["metrics"][condition][metric] for c in args.classes]))
            for metric in metric_names
        }
    result = {"per_class": per_class, "mean": mean}
    (output / "occn_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RESULT_JSON=" + json.dumps({"mean": mean}, ensure_ascii=False), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Observable cycle-consistent normality for MIIAD.")
    parser.add_argument("--dataset_path", default=str(WORKSPACE_ROOT / "datasets" / "mvtec3d"))
    parser.add_argument("--checkpoint_folder", default=str(OCCN_ROOT / "checkpoints" / "mvtec3d_0pct_50ep"))
    parser.add_argument("--train_split_dir", default="", help="Optional directory containing per-class train availability split JSON files.")
    parser.add_argument("--test_split_dir", default="", help="Optional directory containing per-class test missing split JSON files.")
    parser.add_argument("--classes", nargs="+", default=["bagel"])
    parser.add_argument("--output_folder", default=str(OCCN_ROOT / "results" / "smoke"))
    parser.add_argument("--epochs_no", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--missing_rate", type=float, default=0.30)
    parser.add_argument("--rgb_memory_weight", type=float, default=0.0)
    parser.add_argument("--rgb_cycle_weight", type=float, default=1.0)
    parser.add_argument("--rgb_memory_resolution", type=int, choices=[28, 224], default=28)
    parser.add_argument("--rgb_memory_encoder_mode", choices=["cfm_train", "eval"], default="cfm_train")
    parser.add_argument("--rgb_memory_pixels_per_image", type=int, default=512)
    parser.add_argument("--rgb_memory_chunk_size", type=int, default=4096)
    parser.add_argument("--rgb_memory_max_tokens", type=int, default=20000)
    parser.add_argument("--rgb_memory_power", type=float, default=1.0)
    parser.add_argument("--rgb_memory_spatial_mode", choices=["global", "position"], default="global")
    parser.add_argument("--rgb_memory_layers", default="")
    parser.add_argument("--rgb_memory_density_k", type=int, default=0)
    parser.add_argument("--rgb_memory_density_chunk_size", type=int, default=512)
    parser.add_argument("--rgb_image_memory_power", type=float, default=0.0)
    parser.add_argument("--rgb_global_image_weight", type=float, default=0.0)
    parser.add_argument("--rgb_global_image_resolution", type=int, choices=[28, 224], default=28)
    parser.add_argument("--rgb_global_image_mode", choices=["mean", "mean_std", "mean_max"], default="mean_std")
    parser.add_argument("--rgb_global_image_quantile", type=float, default=0.95)
    parser.add_argument("--rgb_global_image_combine", choices=["max", "add"], default="max")
    parser.add_argument("--pred_g_memory_weight", type=float, default=0.0)
    parser.add_argument("--pred_g_memory_resolution", type=int, choices=[28, 224], default=28)
    parser.add_argument("--pred_g_memory_pixels_per_image", type=int, default=512)
    parser.add_argument("--pred_g_memory_chunk_size", type=int, default=4096)
    parser.add_argument("--pred_g_memory_max_tokens", type=int, default=20000)
    parser.add_argument("--rgb_pred_g_image_weight", type=float, default=0.0)
    parser.add_argument("--rgb_pred_g_image_quantile", type=float, default=0.95)
    parser.add_argument("--rgb_pred_g_image_combine", choices=["max", "add"], default="max")
    parser.add_argument("--mask_rgb_only_with_xyz", action="store_true")
    parser.add_argument("--rgb_low_weight", type=float, default=0.0)
    parser.add_argument("--rgb_pos_weight", type=float, default=0.0)
    parser.add_argument("--rgb_foreground_mask", action="store_true")
    parser.add_argument("--rgb_foreground_border", type=int, default=10)
    parser.add_argument("--rgb_foreground_k", type=float, default=3.0)
    parser.add_argument("--rgb_foreground_min_threshold", type=float, default=0.05)
    parser.add_argument("--rgb_foreground_dilate", type=int, default=9)
    parser.add_argument("--rgb_foreground_image_only", action="store_true")
    parser.add_argument("--rgb_fusion_mode", choices=["sum", "calibrated_max"], default="sum")
    parser.add_argument("--rgb_component_quantile", type=float, default=0.95)
    parser.add_argument("--mask_score_scaling", action="store_true")
    parser.add_argument("--mask_scale_quantile", type=float, default=0.95)
    parser.add_argument("--image_aggregation", choices=["cfm_max", "cvar", "mean"], default="cfm_max")
    parser.add_argument("--cvar_frac", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disable_progress", action="store_true")
    parser.add_argument("--all_classes", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.all_classes:
        cli_args.classes = mvtec3d_classes()
    run(cli_args)
