from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

try:
    from scipy import ndimage as ndi
except Exception:  # pragma: no cover
    ndi = None


ASSET_ROOT = Path(__file__).resolve().parents[1]
OCCN_ROOT = ASSET_ROOT.parents[1]
if ASSET_ROOT.name == "visualization" and ASSET_ROOT.parent.name == "results":
    DEFAULT_MANIFEST = ASSET_ROOT / "data" / "qualitative_cases" / "selected_cases.json"
    DEFAULT_OUTPUT = ASSET_ROOT / "figures" / "fig4_qualitative_cases.pdf"
else:
    DEFAULT_MANIFEST = ASSET_ROOT / "qualitative_cases" / "selected_cases.json"
    DEFAULT_OUTPUT = OCCN_ROOT / "mypaper" / "paper" / "figures" / "fig4_qualitative_cases.pdf"
DEFAULT_DATASET_ROOT = OCCN_ROOT / "datasets" / "mvtec3d"

PANEL_SIZE = 400

OCCN_CMAP = LinearSegmentedColormap.from_list(
    "occn_reference",
    [
        (0.00, "#000000"),
        (0.08, "#001060"),
        (0.24, "#006dff"),
        (0.42, "#19d8ff"),
        (0.58, "#60ff4f"),
        (0.72, "#fff12a"),
        (0.86, "#f24a00"),
        (1.00, "#7a0000"),
    ],
)

STATIC_COLUMNS = ["GT", "Cycle", "Memory", "OCCN", "Overlay"]

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.45,
    }
)


def _resolve_path(manifest_path: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute() and path.exists():
        return path
    if value.startswith("/mnt/") and len(value) > 6:
        drive = value[5]
        tail = value[6:].replace("/", "\\")
        converted = Path(f"{drive.upper()}:{tail}")
        if converted.exists():
            return converted
    return manifest_path.parent / value


def _pil_resize(array: np.ndarray, size: int, mode: str) -> np.ndarray:
    pil_mode = "L" if array.ndim == 2 else None
    image = Image.fromarray(array, mode=pil_mode) if pil_mode else Image.fromarray(array)
    resample = Image.Resampling.NEAREST if mode == "nearest" else Image.Resampling.LANCZOS
    return np.asarray(image.resize((size, size), resample=resample))


def _resize_float(array: np.ndarray, size: int, order: int = 1) -> np.ndarray:
    if array.shape == (size, size):
        return array.astype(np.float32, copy=False)
    image = Image.fromarray(array.astype(np.float32), mode="F")
    resample = Image.Resampling.BILINEAR if order == 1 else Image.Resampling.BICUBIC
    return np.asarray(image.resize((size, size), resample=resample), dtype=np.float32)


def _load_rgb(path: Path) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB"))
    if rgb.shape[:2] != (PANEL_SIZE, PANEL_SIZE):
        rgb = _pil_resize(rgb, PANEL_SIZE, "lanczos")
    return rgb


def _load_gt(path: Path) -> np.ndarray:
    mask = np.asarray(Image.open(path).convert("L")).astype(np.float32) / 255.0
    mask = _resize_float(mask, PANEL_SIZE, order=0)
    return (mask > 0.5).astype(np.float32)


def _load_xyz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.asarray(tifffile.imread(path), dtype=np.float32)
    valid = np.isfinite(xyz).all(axis=2) & (np.abs(xyz).sum(axis=2) > 1e-8)
    z = xyz[:, :, 2]
    if valid.any():
        lo, hi = np.percentile(z[valid], [1.0, 99.0])
    else:
        lo, hi = np.percentile(z, [1.0, 99.0])
    depth = np.clip((z - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)

    if ndi is not None:
        depth = ndi.gaussian_filter(depth, sigma=0.45)
    gy, gx = np.gradient(depth)
    edge_shadow = np.clip(np.hypot(gx, gy) * 5.0, 0.0, 1.0)
    shaded = 0.78 * depth + 0.22 * (1.0 - edge_shadow)
    shaded = 0.12 + 0.86 * np.clip(shaded, 0.0, 1.0)
    shaded[~valid] = 0.0
    render = (np.repeat(shaded[:, :, None], 3, axis=2) * 255.0).astype(np.uint8)

    if render.shape[:2] != (PANEL_SIZE, PANEL_SIZE):
        render = _pil_resize(render, PANEL_SIZE, "lanczos")
        valid = _resize_float(valid.astype(np.float32), PANEL_SIZE, order=0) > 0.5
    return render, valid.astype(np.float32)


def _dataset_paths(dataset_root: Path, metadata: dict[str, object]) -> tuple[Path, Path, Path]:
    class_name = str(metadata["class_name"])
    defect_type = str(metadata["defect_type"])
    image_name = str(metadata["image_name"])
    base = dataset_root / class_name / "test" / defect_type
    rgb_path = base / "rgb" / image_name
    gt_path = base / "gt" / image_name
    xyz_path = base / "xyz" / f"{Path(image_name).stem}.tiff"
    for path in [rgb_path, gt_path, xyz_path]:
        if not path.exists():
            raise FileNotFoundError(path)
    return rgb_path, gt_path, xyz_path


def _largest_component(binary: np.ndarray) -> np.ndarray:
    if ndi is None or not binary.any():
        return binary
    labels, count = ndi.label(binary)
    if count == 0:
        return binary
    areas = np.bincount(labels.reshape(-1))
    areas[0] = 0
    return labels == int(np.argmax(areas))


def _rgb_foreground_mask(rgb: np.ndarray) -> np.ndarray:
    rgb_f = rgb.astype(np.float32) / 255.0
    border = max(8, int(round(min(rgb_f.shape[:2]) * 0.05)))
    border_pixels = np.concatenate(
        [
            rgb_f[:border].reshape(-1, 3),
            rgb_f[-border:].reshape(-1, 3),
            rgb_f[:, :border].reshape(-1, 3),
            rgb_f[:, -border:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg = np.median(border_pixels, axis=0)
    dist = np.linalg.norm(rgb_f - bg, axis=2)
    border_dist = np.concatenate(
        [
            dist[:border].reshape(-1),
            dist[-border:].reshape(-1),
            dist[:, :border].reshape(-1),
            dist[:, -border:].reshape(-1),
        ]
    )
    threshold = max(0.05, float(np.percentile(border_dist, 95.0)) * 1.8 + 0.018)
    mask = dist > threshold
    if ndi is not None and mask.any():
        mask = ndi.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
        mask = ndi.binary_closing(mask, structure=np.ones((7, 7), dtype=bool))
        mask = ndi.binary_fill_holes(mask)
        mask = _largest_component(mask)
        mask = ndi.binary_dilation(mask, iterations=2)
        mask = ndi.gaussian_filter(mask.astype(np.float32), sigma=0.8) > 0.08
    return mask.astype(np.float32)


def _load_case(manifest_path: Path, dataset_root: Path, item: dict[str, object]) -> dict[str, object]:
    metadata = dict(item["metadata"])
    rgb_path, gt_path, xyz_path = _dataset_paths(dataset_root, metadata)
    rgb = _load_rgb(rgb_path)
    xyz_render, xyz_mask = _load_xyz(xyz_path)
    rgb_mask = _rgb_foreground_mask(rgb)
    gt = _load_gt(gt_path)

    modality = str(metadata["modality"])
    if modality == "RGB-only":
        visible = rgb
        missing = xyz_render
        visible_name = "RGB"
        missing_name = "3D"
        support_mask = rgb_mask
    elif modality == "3D-only":
        visible = xyz_render
        missing = rgb
        visible_name = "3D"
        missing_name = "RGB"
        support_mask = xyz_mask
    else:
        raise ValueError(f"Unexpected modality in manifest: {modality}")

    # The saved mask is the model-side 224x224 support mask. For publication
    # visualization we use the original visible modality support, which avoids
    # isolated background responses after upsampling.
    if ndi is not None:
        support_mask = ndi.gaussian_filter(support_mask, sigma=0.5)
    support_mask = np.clip(support_mask, 0.0, 1.0)

    return {
        "role": str(item["role"]),
        "role_label": str(item["role_label"]),
        "metadata": metadata,
        "visible": visible,
        "missing": missing,
        "visible_name": visible_name,
        "missing_name": missing_name,
        "gt": gt,
        "mask": support_mask,
        "cycle": _resize_float(np.load(_resolve_path(manifest_path, str(item["cycle"]))).astype(np.float32), PANEL_SIZE, order=3),
        "memory": _resize_float(np.load(_resolve_path(manifest_path, str(item["memory"]))).astype(np.float32), PANEL_SIZE, order=3),
        "occn": _resize_float(np.load(_resolve_path(manifest_path, str(item["occn"]))).astype(np.float32), PANEL_SIZE, order=3),
    }


def _load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")).astype(np.float32) / 255.0


def _map_scale(score: np.ndarray, mask: np.ndarray) -> float:
    vals = score[mask > 0.08]
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if vals.size == 0:
        return 1.0
    return max(float(np.percentile(vals, 99.0)), 1e-6)


def _heat_rgb(score: np.ndarray, mask: np.ndarray, vmax: float) -> np.ndarray:
    normalized = np.clip(score / max(vmax, 1e-6), 0.0, 1.0)
    normalized = normalized * (mask > 0.08)
    return (OCCN_CMAP(normalized)[:, :, :3] * 255.0).astype(np.uint8)


def _overlay(base: np.ndarray, score: np.ndarray, mask: np.ndarray, vmax: float) -> np.ndarray:
    base_float = base.astype(np.float32) / 255.0
    normalized = np.clip(score / max(vmax, 1e-6), 0.0, 1.0)
    heat = OCCN_CMAP(normalized)[:, :, :3]
    alpha = (normalized ** 0.7) * 0.58
    alpha = alpha * (mask > 0.08)
    out = (1.0 - alpha[:, :, None]) * base_float + alpha[:, :, None] * heat
    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


def _gt_rgb(gt: np.ndarray) -> np.ndarray:
    out = np.zeros((gt.shape[0], gt.shape[1], 3), dtype=np.uint8)
    out[gt > 0.5] = 255
    return out


def draw_qualitative_cases_figure(manifest_path: Path, dataset_root: Path, output: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = [_load_case(manifest_path, dataset_root, item) for item in manifest["cases"]]

    columns = ["visible", "missing", "gt", "cycle", "memory", "occn", "overlay"]
    fig, axes = plt.subplots(
        len(cases),
        len(columns),
        figsize=(3.42, 1.86),
        gridspec_kw={"wspace": 0.004, "hspace": 0.004},
    )
    fig.patch.set_facecolor("white")

    for col, title in enumerate(["Visible", "Missing"] + STATIC_COLUMNS):
        axes[0, col].set_title(title, fontsize=3.45, fontweight="bold", pad=0.45)

    for row, case in enumerate(cases):
        mask = np.asarray(case["mask"], dtype=np.float32)
        cycle = np.asarray(case["cycle"], dtype=np.float32) * (mask > 0.08)
        memory = np.asarray(case["memory"], dtype=np.float32) * (mask > 0.08)
        occn = np.asarray(case["occn"], dtype=np.float32) * (mask > 0.08)
        visible = np.asarray(case["visible"])
        cycle_vmax = _map_scale(cycle, mask)
        memory_vmax = _map_scale(memory, mask)
        occn_vmax = _map_scale(occn, mask)

        panels = [
            visible,
            np.asarray(case["missing"]),
            _gt_rgb(np.asarray(case["gt"], dtype=np.float32)),
            _heat_rgb(cycle, mask, cycle_vmax),
            _heat_rgb(memory, mask, memory_vmax),
            _heat_rgb(occn, mask, occn_vmax),
            _overlay(visible, occn, mask, occn_vmax),
        ]

        for col, panel in enumerate(panels):
            ax = axes[row, col]
            interp = "nearest" if col == 2 else "lanczos"
            ax.imshow(panel, interpolation=interp)
            if col == 0:
                label = f"({case['visible_name']})"
            elif col == 1:
                label = f"({case['missing_name']})"
            else:
                label = ""
            if label:
                ax.text(
                    0.035,
                    0.94,
                    label,
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=2.35,
                    fontweight="bold",
                    color="white",
                    bbox={
                        "facecolor": "black",
                        "edgecolor": "none",
                        "alpha": 0.46,
                        "boxstyle": "round,pad=0.035",
                    },
                )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.25)
                spine.set_color("white")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.012, dpi=600)
    plt.close(fig)
    print(f"Wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw selected qualitative OCCN evidence cases.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dataset_root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    draw_qualitative_cases_figure(args.manifest, args.dataset_root, args.output)


if __name__ == "__main__":
    main()
