# OCCN: Observable-Conditioned Complementary Normality

This repository provides the training, evaluation, data-preparation, and paper-reproduction code for **Observable-Conditioned Complementary Normality (OCCN)**. OCCN addresses modality-incomplete RGB--3D industrial anomaly detection under complete, RGB-only, 3D-only, and sample-wise mixed-missing inputs.

Two reproduction modes are provided:

| Mode | Starting point | Train OCCN | Intended use |
|---|---|---:|---|
| Quick reproduction | Prepared datasets, frozen backbones, released OCCN checkpoints, and fixed splits | No | Verify the main, ablation, stability, and efficiency results |
| Full reproduction | Official raw datasets and frozen backbones | Yes | Rebuild datasets and splits, train all mappings, and evaluate from scratch |

Full reproduction launches 80 class-level training jobs across two datasets, ten classes, and four training-observation settings. It is substantially more expensive than evaluation, so quick reproduction is recommended unless the training process itself must be audited.

## Repository layout

```text
OCCN/
  code/
    processing/       MVTec 3D-AD and Eyecandies preprocessing.
    scripts/          Quick/full reproduction and paper experiment launchers.
    src/              Split generation, asset validation, and OCCN evaluation.
    models/           Data loading, frozen encoders, and mapping networks.
  datasets/           Local datasets; excluded from Git.
  checkpoints/        OCCN mapping checkpoints; excluded from Git.
  pretrained/         DINO ViT-B/8 and Point-MAE weights; excluded from Git.
  splits/             Released fixed MIIAD splits.
  results/            OCCN CSV records and visualization scripts.
  env.sh              Linux/WSL runtime bootstrap.
  requirements.txt    Python dependencies; PointNet++ is installed separately.
```

Main entry points:

- `code/scripts/reproduce.sh`: unified `quick/full` reproduction entry point.
- `code/scripts/prepare_datasets.sh`: prepares both raw datasets.
- `code/scripts/create_all_splits.sh`: creates the fixed MIIAD splits.
- `code/scripts/train_all_checkpoints.sh`: trains all class/rate mapping checkpoints.
- `code/scripts/run_main_experiments.sh`: evaluates the main protocol.
- `code/scripts/run_ablation_experiments.sh`: runs component, scale-calibration, and completion-as-observation ablations.
- `code/scripts/run_stability_experiments.sh`: runs memory, quantile, top-region, and evaluation-seed checks.
- `code/scripts/run_computational_cost.sh`: profiles storage and scoring latency.
- `code/src/verify_reproduction_assets.py`: validates all required assets before execution.

## Environment

Linux, WSL, or a remote Linux GPU server is recommended. Native Windows is not recommended because `pointnet2_ops` is a CUDA/C++ extension.

The main tested configurations are:

- Python 3.9, PyTorch 2.2.1, torchvision 0.17.1, and CUDA 12.1;
- Python 3.12, PyTorch 2.6.0, torchvision 0.21.0, and CUDA 11.8.

Install a PyTorch build matching the host CUDA toolkit first. For example:

```bash
conda create -n occn python=3.10 -y
conda activate occn
pip install torch==2.2.1 torchvision==0.17.1 \
  --index-url https://download.pytorch.org/whl/cu121
```

Install the remaining Python dependencies:

```bash
cd /path/to/OCCN
pip install --no-build-isolation -r requirements.txt
```

For exact paper reproduction, compile the vendored PointNet++ CUDA extension.
A CUDA toolkit containing `nvcc` is required; the CUDA runtime bundled with a
PyTorch wheel alone is not sufficient.

```bash
nvcc --version
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
pip install -v --no-build-isolation \
  -e code/Pointnet2_PyTorch/pointnet2_ops_lib
python -c "from pointnet2_ops import pointnet2_utils; print('pointnet2_ops: OK')"
```

The code includes a slower PyTorch fallback for setup checks on systems without
a CUDA compiler. Enable it with `export DISABLE_POINTNET2_EXT=1`; use the
compiled extension when reproducing the reported experiments and timings.

Load the project environment before training or evaluation:

```bash
export CONDA_ENV=occn
source env.sh
```

To rebuild `pointnet2_ops` after changing PyTorch or CUDA:

```bash
pip uninstall -y pointnet2_ops
pip install -v --no-build-isolation \
  -e code/Pointnet2_PyTorch/pointnet2_ops_lib
```

Basic runtime checks:

```bash
python code/src/check_runtime.py
python code/src/check_runtime.py --feature_smoke
```

For a setup-only smoke test using the PyTorch fallback, append
`--allow_pointnet_fallback`.

## Data and model assets

### Official raw datasets

- MVTec 3D-AD: <https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad>
- Eyecandies: <https://eyecan-ai.github.io/eyecandies/download>

The datasets are governed by their respective licenses and are not distributed in this Git repository. Full reproduction expects:

```text
datasets/raw/
  mvtec3d/
    bagel/
    cable_gland/
    ...
  eyecandies/
    CandyCane/
      train/data/
      val/data/
      test_public/data/
    ...
```

### Frozen backbones

Both reproduction modes require the public frozen backbones:

```text
pretrained/
  dino_vitbase8_pretrain.pth
  pointmae_pretrain.pth
```

Download the official DINO ViT-B/8 weights with:

```bash
mkdir -p pretrained
wget -O pretrained/dino_vitbase8_pretrain.pth \
  https://dl.fbaipublicfiles.com/dino/dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth
```

Download Point-MAE from the official release page and save it as `pretrained/pointmae_pretrain.pth`:
<https://github.com/Pang-Yatian/Point-MAE/releases/tag/main>.

### Released OCCN checkpoints

Quick reproduction also requires the released bidirectional mapping checkpoints. Download these archives from the [v1.0 checkpoint release](https://github.com/pengyongqiang/OCCN/releases/tag/v1.0-checkpoints):

| File | SHA-256 |
|---|---|
| `occn_mvtec3d_checkpoints_v1.zip` | `54d65cfd00a72e48f248054bbe257bc2292b8f14483fa5e13a59a58e9b63f903` |
| `occn_eyecandies_checkpoints_v1.zip` | `4e8ef6fb562610160796296eca591f8c8500a4c3261818bd3492f364cfec4fe8` |

Download, verify, and extract them from the repository root:

```bash
wget https://github.com/pengyongqiang/OCCN/releases/download/v1.0-checkpoints/occn_mvtec3d_checkpoints_v1.zip
wget https://github.com/pengyongqiang/OCCN/releases/download/v1.0-checkpoints/occn_eyecandies_checkpoints_v1.zip
echo "54d65cfd00a72e48f248054bbe257bc2292b8f14483fa5e13a59a58e9b63f903  occn_mvtec3d_checkpoints_v1.zip" | sha256sum -c -
echo "4e8ef6fb562610160796296eca591f8c8500a4c3261818bd3492f364cfec4fe8  occn_eyecandies_checkpoints_v1.zip" | sha256sum -c -
unzip occn_mvtec3d_checkpoints_v1.zip -d checkpoints
unzip occn_eyecandies_checkpoints_v1.zip -d checkpoints
```

The resulting layout must be:

```text
checkpoints/
  mvtec3d_0pct_seed42_250ep_pointnet2/
  mvtec3d_miiad_seed42_250ep_pointnet2/
  eyecandies_0pct_seed42_250ep_pointnet2/
  eyecandies_miiad_seed42_250ep_pointnet2/
```

`seed42` in these directory names denotes the MIIAD split and default evaluation seed. The optimization seed used by the released mappings is 115 and can be changed through `TRAIN_SEED`.

## Data preprocessing

Quick reproduction assumes that `datasets/mvtec3d` and `datasets/eyecandies` have already been prepared as described below. If matching prepared data are already available, proceed directly to asset validation.

### MVTec 3D-AD

The default workflow reads the official release from `datasets/raw/mvtec3d` and writes a separate processed copy to `datasets/mvtec3d`; raw TIFF files are not overwritten:

```bash
python code/processing/preprocess_mvtec.py \
  --source_dir datasets/raw/mvtec3d \
  --target_dir datasets/mvtec3d
```

The command stops if the target is non-empty. Pass `--overwrite` only after confirming that existing outputs can be replaced. The destructive `--inplace` mode must also be requested explicitly.

### Eyecandies

Eyecandies conversion uses depth, camera pose, and masks to create the RGB/XYZ/GT layout consumed by OCCN:

```bash
python code/processing/preprocess_eyecandies.py \
  --source_dir datasets/raw/eyecandies \
  --target_dir datasets/eyecandies
```

Prepare both datasets with:

```bash
bash code/scripts/prepare_datasets.sh all
```

## Quick reproduction (recommended)

Quick reproduction does not retrain the bidirectional mappings. It requires:

1. prepared data under `datasets/mvtec3d` and `datasets/eyecandies`;
2. DINO and Point-MAE weights under `pretrained/`;
3. released OCCN mappings under `checkpoints/`;
4. the fixed `splits/` shipped with the repository.

First run the non-destructive validator. It checks dataset layout, RGB/XYZ/GT pairing, backbones, 160 mapping files, and 420 split files:

```bash
python code/src/verify_reproduction_assets.py --mode quick --dataset all
```

Reproduce the main protocol on both datasets:

```bash
bash code/scripts/reproduce.sh quick main
```

Reproduce the main protocol, MVTec 3D-AD ablations, stability studies, and cost analysis:

```bash
bash code/scripts/reproduce.sh quick all
```

Evaluate one dataset only:

```bash
DATASET=mvtec3d bash code/scripts/reproduce.sh quick main
DATASET=eyecandies bash code/scripts/reproduce.sh quick main
```

“Quick” means that 80 class-level training jobs are skipped. The evaluation still reconstructs normal memories and is not instantaneous.

## Full reproduction

Full reproduction does not read released OCCN checkpoints, but it still uses the public frozen DINO and Point-MAE weights. It performs:

1. raw-data and backbone validation;
2. MVTec 3D-AD and Eyecandies preprocessing;
3. 30%, 50%, and 70% MIIAD split generation with seed 42;
4. complete-input and missing-rate-specific mapping training;
5. normal-memory reconstruction and evaluation;
6. CSV aggregation.

To avoid accidentally launching a large training workload, explicit confirmation is required:

```bash
CONFIRM_FULL_REPRODUCTION=1 \
  bash code/scripts/reproduce.sh full main
```

Run the entire paper suite from scratch with:

```bash
CONFIRM_FULL_REPRODUCTION=1 \
  bash code/scripts/reproduce.sh full all
```

To reproduce only MVTec 3D-AD from scratch:

```bash
CONFIRM_FULL_REPRODUCTION=1 DATASET=mvtec3d \
  bash code/scripts/reproduce.sh full main
```

Processed target directories must initially be empty. Set `OVERWRITE=1` only when existing prepared data may be replaced. Full mode sets `FORCE_TRAIN=1`, so previously released OCCN checkpoints are not reused.

The stages can also be run separately:

```bash
python code/src/verify_reproduction_assets.py --mode full --dataset all
bash code/scripts/prepare_datasets.sh all
bash code/scripts/create_all_splits.sh all
FORCE_TRAIN=1 bash code/scripts/train_all_checkpoints.sh all
bash code/scripts/run_main_experiments.sh all
```

## Single-class training

Train one class with complete normal inputs:

```bash
python code/train_crossmodal_maps.py \
  --dataset_path datasets/mvtec3d \
  --checkpoint_savepath checkpoints/custom_mvtec3d \
  --class_name bagel \
  --epochs_no 250 \
  --batch_size 4 \
  --seed 115
```

Train on the complete-pair subset of an MIIAD split:

```bash
python code/train_crossmodal_maps.py \
  --dataset_path datasets/mvtec3d \
  --checkpoint_savepath checkpoints/custom_mvtec3d_r70 \
  --class_name bagel \
  --epochs_no 250 \
  --batch_size 4 \
  --seed 115 \
  --train_indices_file \
    splits/mvtec3d_miiad_seed42/r70/cfm_complete/bagel.json
```

## Outputs

Experiment launchers write CSV files directly:

```text
results/
  main_result/
    occn_main_mean.csv
    occn_main_per_class.csv
    raw/
  ablation/
    occn_variant_mean.csv
    occn_variant_per_class.csv
    component_ablation_mvtec3d.csv
    completion_as_observation_*.csv
  stability/
    memory_sensitivity.csv
    quantile_sensitivity.csv
    topk_sensitivity.csv
    seed_sensitivity_*.csv
    computational_storage.csv
    computational_latency.csv
  visualization/
    scripts/
    data/
    figures/
```

The tracked stability and qualitative records can regenerate the corresponding figures:

```bash
python results/visualization/scripts/plot_sensitivity_figure.py
python results/visualization/scripts/plot_qualitative_cases_figure.py
```

`fig3_main_results.pdf` is included as a generated artifact. Its plotting script
accepts `--tex /path/to/main.tex` because the external baseline table is not
redistributed in this repository.

## Reproducibility conventions

- MIIAD split and default evaluation seed: 42;
- released mapping optimization seed: 115;
- training epochs: 250;
- batch size: 4;
- normal memory: at most 20K tokens per class and modality;
- quantile level: `tau=0.95`;
- only the evaluation-seed stability experiment changes the evaluation seed.

Changing the split seed requires regenerating splits, retraining the corresponding mappings, and rerunning evaluation. Released MIIAD checkpoints must not be combined with a different split.

## Troubleshooting

If the PointNet++ extension cannot be loaded, verify the PyTorch/CUDA combination and rebuild `pointnet2_ops`. If a backbone is not found, check `DINO_CKPT` and `POINTMAE_CKPT`. If asset validation reports mismatched RGB/XYZ/GT counts, re-extract the official data or preprocess into an empty target rather than mixing conversion outputs.
