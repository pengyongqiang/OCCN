import argparse
import json
import os
import sys
from pathlib import Path


OCCN_ROOT = Path(os.environ.get("OCCN_ROOT", Path(__file__).resolve().parents[2])).resolve()
SPLIT_SEED = int(os.environ.get("SPLIT_SEED", "42"))
EPOCHS = int(os.environ.get("EPOCHS", "250"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
DATASETS = {
    "mvtec3d": {
        "classes": (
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
        ),
        "processed": OCCN_ROOT / "datasets" / "mvtec3d",
        "raw": OCCN_ROOT / "datasets" / "raw" / "mvtec3d",
        "complete_checkpoints": OCCN_ROOT / "checkpoints" / f"mvtec3d_0pct_seed{SPLIT_SEED}_{EPOCHS}ep_pointnet2",
        "miiad_checkpoints": OCCN_ROOT / "checkpoints" / f"mvtec3d_miiad_seed{SPLIT_SEED}_{EPOCHS}ep_pointnet2",
        "splits": OCCN_ROOT / "splits" / f"mvtec3d_miiad_seed{SPLIT_SEED}",
    },
    "eyecandies": {
        "classes": (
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
        ),
        "processed": OCCN_ROOT / "datasets" / "eyecandies",
        "raw": OCCN_ROOT / "datasets" / "raw" / "eyecandies",
        "complete_checkpoints": OCCN_ROOT / "checkpoints" / f"eyecandies_0pct_seed{SPLIT_SEED}_{EPOCHS}ep_pointnet2",
        "miiad_checkpoints": OCCN_ROOT / "checkpoints" / f"eyecandies_miiad_seed{SPLIT_SEED}_{EPOCHS}ep_pointnet2",
        "splits": OCCN_ROOT / "splits" / f"eyecandies_miiad_seed{SPLIT_SEED}",
    },
}
RATES = (30, 50, 70)
SCENARIOS = ("rgb_missing", "pc_missing", "both_missing")


class AssetReport:
    def __init__(self):
        self.errors = []
        self.warnings = []
        self.checked_pairs = 0
        self.checked_checkpoints = 0
        self.checked_splits = 0

    def require(self, condition, message):
        if not condition:
            self.errors.append(message)

    def warn(self, condition, message):
        if not condition:
            self.warnings.append(message)


def paired_files(rgb_dir, xyz_dir, report):
    rgb_files = sorted(rgb_dir.glob("*.png")) if rgb_dir.is_dir() else []
    xyz_files = sorted(xyz_dir.glob("*.tiff")) if xyz_dir.is_dir() else []
    report.require(rgb_dir.is_dir(), f"Missing RGB directory: {rgb_dir}")
    report.require(xyz_dir.is_dir(), f"Missing XYZ directory: {xyz_dir}")
    report.require(rgb_files, f"No RGB files found: {rgb_dir}")
    report.require(xyz_files, f"No XYZ files found: {xyz_dir}")
    report.require(
        len(rgb_files) == len(xyz_files),
        f"RGB/XYZ count mismatch: {rgb_dir} ({len(rgb_files)}) vs "
        f"{xyz_dir} ({len(xyz_files)})",
    )
    rgb_stems = {path.stem for path in rgb_files}
    xyz_stems = {path.stem for path in xyz_files}
    report.require(
        rgb_stems == xyz_stems,
        f"RGB/XYZ file names are not paired: {rgb_dir.parent}",
    )
    report.checked_pairs += min(len(rgb_files), len(xyz_files))


def check_processed_dataset(dataset_key, spec, report):
    dataset_root = spec["processed"]
    report.require(dataset_root.is_dir(), f"Processed dataset not found: {dataset_root}")
    if not dataset_root.is_dir():
        return
    report.warn(
        (dataset_root / ".occn_preprocessed.json").is_file(),
        f"Preprocessing marker is absent (legacy prepared data are still accepted): {dataset_root}",
    )

    for class_name in spec["classes"]:
        class_root = dataset_root / class_name
        paired_files(class_root / "train" / "good" / "rgb", class_root / "train" / "good" / "xyz", report)
        if (class_root / "validation" / "good").is_dir():
            paired_files(
                class_root / "validation" / "good" / "rgb",
                class_root / "validation" / "good" / "xyz",
                report,
            )
        test_root = class_root / "test"
        if not test_root.is_dir():
            test_root = class_root / "test_public"
        report.require(test_root.is_dir(), f"Test directory not found: {class_root}")
        if not test_root.is_dir():
            continue
        for defect_root in sorted(path for path in test_root.iterdir() if path.is_dir()):
            paired_files(defect_root / "rgb", defect_root / "xyz", report)
            if defect_root.name != "good":
                gt_files = sorted((defect_root / "gt").glob("*.png"))
                rgb_files = sorted((defect_root / "rgb").glob("*.png"))
                report.require(
                    len(gt_files) == len(rgb_files),
                    f"RGB/GT count mismatch: {defect_root} ({len(rgb_files)} vs {len(gt_files)})",
                )


def checkpoint_paths(root, class_name, epochs=EPOCHS, batch_size=BATCH_SIZE):
    suffix = f"{class_name}_{epochs}ep_{batch_size}bs.pth"
    return (
        root / class_name / f"CFM_2Dto3D_{suffix}",
        root / class_name / f"CFM_3Dto2D_{suffix}",
    )


def check_checkpoints(spec, report):
    for class_name in spec["classes"]:
        for path in checkpoint_paths(spec["complete_checkpoints"], class_name):
            report.require(path.is_file(), f"Missing complete-input checkpoint: {path}")
            report.checked_checkpoints += int(path.is_file())
        for rate in RATES:
            checkpoint_root = spec["miiad_checkpoints"] / f"r{rate}"
            for path in checkpoint_paths(checkpoint_root, class_name):
                report.require(path.is_file(), f"Missing MIIAD checkpoint: {path}")
                report.checked_checkpoints += int(path.is_file())


def load_json(path, report):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        report.require(False, f"Invalid split JSON: {path} ({exc})")
        return None


def validate_scenario_payload(path, payload, report):
    required = {
        "scenario",
        "num_items",
        "missing_rate",
        "complete",
        "rgb_available",
        "pc_available",
        "rgb_missing",
        "pc_missing",
        "both_rgb_missing",
        "both_pc_missing",
    }
    if not isinstance(payload, dict) or not required.issubset(payload):
        report.require(False, f"Incomplete split payload: {path}")
        return None
    try:
        num_items = int(payload["num_items"])
        sets = {
            key: {int(index) for index in payload[key]}
            for key in required
            if key not in {"scenario", "num_items", "missing_rate"}
        }
    except (TypeError, ValueError):
        report.require(False, f"Non-integer split index: {path}")
        return None

    all_indices = set(range(num_items))
    for key, indices in sets.items():
        report.require(
            len(indices) == len(payload[key]),
            f"Duplicate indices in {key}: {path}",
        )
        report.require(indices <= all_indices, f"Out-of-range indices in {key}: {path}")
    report.require(
        sets["rgb_available"] == all_indices - sets["rgb_missing"],
        f"RGB availability is inconsistent: {path}",
    )
    report.require(
        sets["pc_available"] == all_indices - sets["pc_missing"],
        f"3D availability is inconsistent: {path}",
    )
    report.require(
        sets["complete"]
        == all_indices - sets["rgb_missing"] - sets["pc_missing"],
        f"Complete subset is inconsistent: {path}",
    )
    report.require(
        not (sets["rgb_missing"] & sets["pc_missing"]),
        f"A sample cannot miss both modalities: {path}",
    )
    expected_missing = round(num_items * float(payload["missing_rate"]))
    report.require(
        len(sets["rgb_missing"] | sets["pc_missing"]) == expected_missing,
        f"Missing count does not match missing_rate: {path}",
    )
    scenario = payload["scenario"]
    if scenario == "rgb_missing":
        report.require(not sets["pc_missing"], f"Unexpected 3D-missing indices: {path}")
    elif scenario == "pc_missing":
        report.require(not sets["rgb_missing"], f"Unexpected RGB-missing indices: {path}")
    elif scenario == "both_missing":
        report.require(
            sets["both_rgb_missing"] == sets["rgb_missing"]
            and sets["both_pc_missing"] == sets["pc_missing"],
            f"Mixed-missing annotations are inconsistent: {path}",
        )
    else:
        report.require(False, f"Unknown scenario in split payload: {path}")
    return sets["complete"]


def check_splits(spec, report):
    split_root = spec["splits"]
    for rate in RATES:
        for class_name in spec["classes"]:
            complete_path = split_root / f"r{rate}" / "cfm_complete" / f"{class_name}.json"
            report.require(complete_path.is_file(), f"Missing complete-pair split: {complete_path}")
            report.checked_splits += int(complete_path.is_file())
            expected_complete = None
            expected_num_items = None
            for scenario in SCENARIOS:
                for phase in ("train", "test"):
                    path = split_root / f"r{rate}" / scenario / phase / f"{class_name}.json"
                    report.require(path.is_file(), f"Missing MIIAD split: {path}")
                    report.checked_splits += int(path.is_file())
                    payload = load_json(path, report)
                    if payload is not None:
                        complete = validate_scenario_payload(path, payload, report)
                        if phase == "train":
                            if expected_complete is None:
                                expected_complete = complete
                                expected_num_items = int(payload["num_items"])
                            else:
                                report.require(
                                    complete == expected_complete,
                                    f"Training scenarios disagree on complete pairs: {path}",
                                )
                                report.require(
                                    int(payload["num_items"]) == expected_num_items,
                                    f"Training scenarios disagree on sample count: {path}",
                                )

            complete_payload = load_json(complete_path, report)
            if complete_payload is not None:
                indices = complete_payload.get("indices") if isinstance(complete_payload, dict) else None
                report.require(isinstance(indices, list), f"Invalid complete-pair split: {complete_path}")
                if isinstance(indices, list):
                    try:
                        complete_indices = {int(index) for index in indices}
                    except (TypeError, ValueError):
                        report.require(False, f"Non-integer complete-pair index: {complete_path}")
                        continue
                    report.require(
                        len(complete_indices) == len(indices),
                        f"Duplicate complete-pair indices: {complete_path}",
                    )
                    if expected_num_items is not None:
                        report.require(
                            complete_indices <= set(range(expected_num_items)),
                            f"Out-of-range complete-pair index: {complete_path}",
                        )
                    if expected_complete is not None:
                        report.require(
                            complete_indices == expected_complete,
                            f"Complete-pair split disagrees with train availability: {complete_path}",
                        )


def check_raw_dataset(dataset_key, spec, report):
    raw_root = spec["raw"]
    report.require(raw_root.is_dir(), f"Raw dataset not found: {raw_root}")
    if not raw_root.is_dir():
        return
    for class_name in spec["classes"]:
        class_root = raw_root / class_name
        if dataset_key == "mvtec3d":
            required = (
                class_root / "train" / "good" / "rgb",
                class_root / "train" / "good" / "xyz",
                class_root / "test",
            )
        else:
            required = (
                class_root / "train" / "data",
                class_root / "val" / "data",
                class_root / "test_public" / "data",
            )
        for path in required:
            report.require(path.is_dir(), f"Raw dataset directory not found: {path}")


def resolve_datasets(requested):
    return DATASETS.keys() if requested == "all" else (requested,)


def main():
    parser = argparse.ArgumentParser(
        description="Validate OCCN assets before quick or full reproduction."
    )
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument(
        "--dataset", choices=("all", "mvtec3d", "eyecandies"), default="all"
    )
    parser.add_argument(
        "--strict_markers",
        action="store_true",
        help="Treat missing preprocessing markers as errors instead of warnings.",
    )
    args = parser.parse_args()

    report = AssetReport()
    backbone_paths = (
        OCCN_ROOT / "pretrained" / "dino_vitbase8_pretrain.pth",
        OCCN_ROOT / "pretrained" / "pointmae_pretrain.pth",
    )
    for path in backbone_paths:
        report.require(path.is_file(), f"Missing frozen-backbone checkpoint: {path}")

    for dataset_key in resolve_datasets(args.dataset):
        spec = DATASETS[dataset_key]
        if args.mode == "quick":
            check_processed_dataset(dataset_key, spec, report)
            check_checkpoints(spec, report)
            check_splits(spec, report)
        else:
            check_raw_dataset(dataset_key, spec, report)

    if args.strict_markers:
        marker_warnings = [warning for warning in report.warnings if "marker" in warning.lower()]
        report.errors.extend(marker_warnings)
        report.warnings = [warning for warning in report.warnings if warning not in marker_warnings]

    print(
        f"Checked mode={args.mode}, dataset={args.dataset}, paired samples={report.checked_pairs}, "
        f"checkpoints={report.checked_checkpoints}, split files={report.checked_splits}."
    )
    for warning in report.warnings:
        print(f"WARNING: {warning}")
    if report.errors:
        for error in report.errors:
            print(f"ERROR: {error}")
        print(f"Asset validation failed with {len(report.errors)} error(s).")
        sys.exit(1)
    print("Asset validation passed.")


if __name__ == "__main__":
    main()
