import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
OCCN_ROOT = Path(os.environ.get("OCCN_ROOT", SCRIPT_DIR.parents[1])).resolve()
WORKSPACE_ROOT = OCCN_ROOT
CODE_ROOT = OCCN_ROOT / "code"

for path in (CODE_ROOT, OCCN_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from models.dataset import eyecandies_classes, get_data_loader, mvtec3d_classes


SCENARIOS = ["rgb_missing", "pc_missing", "both_missing"]


def base_missing(num_items, rate, seed):
    rng = np.random.default_rng(seed)
    count = int(round(num_items * rate))
    missing = rng.choice(num_items, size=count, replace=False).tolist()
    missing = [int(i) for i in missing]
    complete = sorted(set(range(num_items)) - set(missing))
    return complete, missing


def scenario_payload(num_items, rate, seed, scenario):
    all_indices = set(range(num_items))
    complete, missing = base_missing(num_items, rate, seed)
    missing_set = set(missing)
    if scenario == "rgb_missing":
        rgb_missing = sorted(missing_set)
        pc_missing = []
    elif scenario == "pc_missing":
        rgb_missing = []
        pc_missing = sorted(missing_set)
    elif scenario == "both_missing":
        rng = np.random.default_rng(seed + 9000)
        shuffled = list(missing)
        rng.shuffle(shuffled)
        rgb_count = len(shuffled) // 2
        rgb_missing = sorted(shuffled[:rgb_count])
        pc_missing = sorted(shuffled[rgb_count:])
    else:
        raise ValueError(f"Unsupported scenario: {scenario}")

    rgb_missing_set = set(rgb_missing)
    pc_missing_set = set(pc_missing)
    complete = sorted(all_indices - rgb_missing_set - pc_missing_set)
    rgb_available = sorted(all_indices - rgb_missing_set)
    pc_available = sorted(all_indices - pc_missing_set)
    return {
        "scenario": scenario,
        "num_items": num_items,
        "missing_rate": rate,
        "seed": seed,
        "complete": complete,
        "rgb_available": rgb_available,
        "pc_available": pc_available,
        "rgb_missing": rgb_missing,
        "pc_missing": pc_missing,
        "both_rgb_missing": rgb_missing if scenario == "both_missing" else [],
        "both_pc_missing": pc_missing if scenario == "both_missing" else [],
    }


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=("mvtec3d", "eyecandies"),
        default="mvtec3d",
        help="Dataset preset used to resolve classes and default paths.",
    )
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rates", nargs="+", type=float, default=[0.30, 0.50, 0.70])
    parser.add_argument("--classes", nargs="+", default=None)
    args = parser.parse_args()

    if args.dataset == "mvtec3d":
        default_classes = mvtec3d_classes()
    else:
        default_classes = eyecandies_classes()
    classes = args.classes or default_classes
    dataset_path = Path(args.dataset_path or (WORKSPACE_ROOT / "datasets" / args.dataset))
    output_dir = args.output_dir or (
        OCCN_ROOT / "splits" / f"{args.dataset}_miiad_seed{args.seed}"
    )

    out_root = Path(output_dir)
    for rate in args.rates:
        tag = int(round(rate * 100))
        for class_idx, class_name in enumerate(classes):
            train_len = len(
                get_data_loader(
                    "train",
                    class_name=class_name,
                    dataset_path=str(dataset_path),
                    img_size=224,
                ).dataset
            )
            test_len = len(
                get_data_loader(
                    "test",
                    class_name=class_name,
                    dataset_path=str(dataset_path),
                    img_size=224,
                ).dataset
            )
            # One base complete subset per rate/class is shared across scenarios.
            # This keeps the complete-pair CFM training split fixed while changing
            # which incomplete samples expose RGB or PC to the downstream method.
            split_seed = args.seed + class_idx
            for scenario in SCENARIOS:
                train_payload = scenario_payload(train_len, rate, split_seed, scenario)
                test_payload = scenario_payload(test_len, rate, split_seed, scenario)
                write_json(out_root / f"r{tag}" / scenario / "train" / f"{class_name}.json", train_payload)
                write_json(out_root / f"r{tag}" / scenario / "test" / f"{class_name}.json", test_payload)

            complete_payload = {
                "indices": scenario_payload(train_len, rate, split_seed, "pc_missing")["complete"],
                "missing_rate": rate,
                "seed": split_seed,
                "class_name": class_name,
            }
            write_json(out_root / f"r{tag}" / "cfm_complete" / f"{class_name}.json", complete_payload)

    print(f"WROTE {out_root}")


if __name__ == "__main__":
    main()
