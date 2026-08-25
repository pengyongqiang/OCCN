# OCCN：可观测条件互补正常性

本仓库提供 **Observable-Conditioned Complementary Normality (OCCN)** 的训练、评估、数据预处理和论文实验复现代码。OCCN 面向模态不完整 RGB--3D 工业异常检测，覆盖完整输入、RGB-only、3D-only 和样本级混合缺失条件。

代码支持两种复现方式：

| 模式 | 起点 | 是否训练 OCCN | 适用目的 |
|---|---|---:|---|
| 快速复现 | 已预处理数据、冻结 backbone、发布的 OCCN checkpoint 和固定划分 | 否 | 核对论文主实验、消融、稳定性和效率结果 |
| 完整复现 | 官方原始数据和冻结 backbone | 是 | 从数据预处理开始重新生成划分、训练全部映射并评估 |

完整复现需要训练 2 个数据集、10 个类别和 4 种训练观测设置，共 80 个类别级训练任务，会显著消耗 GPU 时间。除非需要核查训练过程，推荐使用快速复现。

## 目录结构

```text
OCCN/
  code/
    processing/       MVTec 3D-AD 和 Eyecandies 数据预处理。
    scripts/          快速/完整复现及各类论文实验入口。
    src/              划分生成、资产校验和 OCCN 底层评估逻辑。
    models/           数据加载、冻结特征提取器和映射网络。
  datasets/           本地数据目录，不提交到 Git。
  checkpoints/        OCCN 双向映射 checkpoint，不提交到 Git。
  pretrained/         DINO ViT-B/8 和 Point-MAE 权重，不提交到 Git。
  splits/             固定的 MIIAD 划分，随代码发布。
  results/            OCCN 的 CSV 结果和可视化脚本。
  env.sh              Linux/WSL 环境初始化。
  requirements.txt    Python 依赖；PointNet++ 按说明单独安装。
```

关键入口：

- `code/scripts/reproduce.sh`：统一的 `quick/full` 复现入口。
- `code/scripts/prepare_datasets.sh`：预处理两套原始数据集。
- `code/scripts/create_all_splits.sh`：生成 MIIAD 固定划分。
- `code/scripts/train_all_checkpoints.sh`：训练所有类别和缺失率的双向映射。
- `code/scripts/run_main_experiments.sh`：主协议评估。
- `code/scripts/run_ablation_experiments.sh`：组件、尺度校准和 completion-as-observation 消融。
- `code/scripts/run_stability_experiments.sh`：记忆容量、分位水平、高响应比例和评估 seed 稳定性。
- `code/scripts/run_computational_cost.sh`：计算与存储开销。
- `code/src/verify_reproduction_assets.py`：运行前资产与数据配对检查。

## 环境安装

推荐 Linux、WSL 或远程 Linux GPU 服务器。原生 Windows 不推荐，因为 `pointnet2_ops` 是 CUDA/C++ 扩展。

已验证的主要环境包括：

- Python 3.9、PyTorch 2.2.1、torchvision 0.17.1、CUDA 12.1；
- Python 3.12、PyTorch 2.6.0、torchvision 0.21.0、CUDA 11.8。

先安装与本机 CUDA 匹配的 PyTorch，例如：

```bash
conda create -n occn python=3.10 -y
conda activate occn
pip install torch==2.2.1 torchvision==0.17.1 \
  --index-url https://download.pytorch.org/whl/cu121
```

随后安装其余 Python 依赖：

```bash
cd /path/to/OCCN
pip install --no-build-isolation -r requirements.txt
```

精确复现论文结果时，还需编译仓库内的 PointNet++ CUDA 扩展。该步骤要求系统安装包含
`nvcc` 的 CUDA Toolkit；仅安装 PyTorch wheel 自带的 CUDA runtime 并不足够。

```bash
nvcc --version
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
pip install -v --no-build-isolation \
  -e code/Pointnet2_PyTorch/pointnet2_ops_lib
python -c "from pointnet2_ops import pointnet2_utils; print('pointnet2_ops: OK')"
```

对于没有 CUDA 编译器的环境，代码提供了较慢的 PyTorch 后备实现，可通过
`export DISABLE_POINTNET2_EXT=1` 启用。该模式适合环境检查和调试；复现论文实验与耗时数据时应使用编译后的扩展。

运行任何实验前加载项目环境：

```bash
export CONDA_ENV=occn
source env.sh
```

更换 PyTorch 或 CUDA 后，可按以下方式重建 `pointnet2_ops`：

```bash
pip uninstall -y pointnet2_ops
pip install -v --no-build-isolation \
  -e code/Pointnet2_PyTorch/pointnet2_ops_lib
```

基础运行检查：

```bash
python code/src/check_runtime.py
python code/src/check_runtime.py --feature_smoke
```

若仅进行环境烟雾测试并使用 PyTorch 后备实现，可追加
`--allow_pointnet_fallback`。

## 数据与模型资产

### 官方原始数据

- MVTec 3D-AD：<https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad>
- Eyecandies：<https://eyecan-ai.github.io/eyecandies/download>

数据受各自许可证约束，不随 Git 仓库分发。完整复现默认采用以下原始目录：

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

### 冻结 backbone

无论采用快速还是完整复现，均需要以下冻结的预训练 backbone：

```text
pretrained/
  dino_vitbase8_pretrain.pth
  pointmae_pretrain.pth
```

DINO ViT-B/8 可从官方地址下载：

```bash
mkdir -p pretrained
wget -O pretrained/dino_vitbase8_pretrain.pth \
  https://dl.fbaipublicfiles.com/dino/dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth
```

Point-MAE 权重请从官方发布页下载并保存为 `pretrained/pointmae_pretrain.pth`：
<https://github.com/Pang-Yatian/Point-MAE/releases/tag/main>。

### 发布的 OCCN checkpoint

快速复现还需要论文对应的 OCCN 双向映射 checkpoint。请从 [v1.0 checkpoint Release](https://github.com/pengyongqiang/OCCN/releases/tag/v1.0-checkpoints) 下载以下两个压缩包：

| 文件 | SHA-256 |
|---|---|
| `occn_mvtec3d_checkpoints_v1.zip` | `54d65cfd00a72e48f248054bbe257bc2292b8f14483fa5e13a59a58e9b63f903` |
| `occn_eyecandies_checkpoints_v1.zip` | `4e8ef6fb562610160796296eca591f8c8500a4c3261818bd3492f364cfec4fe8` |

可在仓库根目录直接下载、校验并解压：

```bash
wget https://github.com/pengyongqiang/OCCN/releases/download/v1.0-checkpoints/occn_mvtec3d_checkpoints_v1.zip
wget https://github.com/pengyongqiang/OCCN/releases/download/v1.0-checkpoints/occn_eyecandies_checkpoints_v1.zip
echo "54d65cfd00a72e48f248054bbe257bc2292b8f14483fa5e13a59a58e9b63f903  occn_mvtec3d_checkpoints_v1.zip" | sha256sum -c -
echo "4e8ef6fb562610160796296eca591f8c8500a4c3261818bd3492f364cfec4fe8  occn_eyecandies_checkpoints_v1.zip" | sha256sum -c -
unzip occn_mvtec3d_checkpoints_v1.zip -d checkpoints
unzip occn_eyecandies_checkpoints_v1.zip -d checkpoints
```

解压后的目录应为：

```text
checkpoints/
  mvtec3d_0pct_seed42_250ep_pointnet2/
  mvtec3d_miiad_seed42_250ep_pointnet2/
  eyecandies_0pct_seed42_250ep_pointnet2/
  eyecandies_miiad_seed42_250ep_pointnet2/
```

其中目录名中的 `seed42` 表示 MIIAD 划分与默认评估 seed。发布映射的优化 seed 为 115，并可通过 `TRAIN_SEED` 修改。

## 数据预处理

快速复现要求 `datasets/mvtec3d` 和 `datasets/eyecandies` 已经完成下述预处理。若已持有相同格式的数据，可直接进入资产校验。

### MVTec 3D-AD

默认从 `datasets/raw/mvtec3d` 读取官方数据，并写入独立的 `datasets/mvtec3d`，不会覆盖原始 TIFF：

```bash
python code/processing/preprocess_mvtec.py \
  --source_dir datasets/raw/mvtec3d \
  --target_dir datasets/mvtec3d
```

目标目录非空时脚本会停止，避免把不同预处理版本混合。确认需要覆盖时显式增加 `--overwrite`。只有明确接受修改原始数据时才可使用 `--inplace`。

### Eyecandies

Eyecandies 转换会依据深度、相机位姿和 mask 生成 MVTec 风格的 RGB/XYZ/GT 目录：

```bash
python code/processing/preprocess_eyecandies.py \
  --source_dir datasets/raw/eyecandies \
  --target_dir datasets/eyecandies
```

也可以一次预处理两套数据：

```bash
bash code/scripts/prepare_datasets.sh all
```

## 快速复现（推荐）

快速复现不重新训练双向映射，但必须准备：

1. `datasets/mvtec3d` 和 `datasets/eyecandies` 中的预处理数据；
2. `pretrained/` 中的 DINO 与 Point-MAE 权重；
3. `checkpoints/` 中发布的 OCCN checkpoint；
4. 仓库自带的 `splits/` 固定划分。

先执行非破坏性检查。该命令核对数据目录、RGB/XYZ/GT 配对、backbone、160 个映射文件和 420 个划分文件：

```bash
python code/src/verify_reproduction_assets.py --mode quick --dataset all
```

复现两套数据集的主实验：

```bash
bash code/scripts/reproduce.sh quick main
```

复现主实验、MVTec 3D-AD 消融、稳定性及效率结果：

```bash
bash code/scripts/reproduce.sh quick all
```

只评估一个数据集：

```bash
DATASET=mvtec3d bash code/scripts/reproduce.sh quick main
DATASET=eyecandies bash code/scripts/reproduce.sh quick main
```

“快速”表示跳过 80 个类别级训练任务；完整主协议评估本身仍需重新构建 normal memory，并非瞬时完成。

## 完整复现

完整复现不读取发布的 OCCN checkpoint，但仍使用公开的冻结 DINO 和 Point-MAE 权重。流程依次为：

1. 检查官方原始数据与 backbone；
2. 预处理 MVTec 3D-AD 和 Eyecandies；
3. 以 seed 42 生成 30%、50% 和 70% MIIAD 划分；
4. 训练完整输入及三个缺失率下的全部双向跨模态映射；
5. 重新构建 normal memory 并评估；
6. 生成 CSV 汇总。

为避免误触发大规模训练，总入口要求显式确认：

```bash
CONFIRM_FULL_REPRODUCTION=1 \
  bash code/scripts/reproduce.sh full main
```

完整复现全部论文实验：

```bash
CONFIRM_FULL_REPRODUCTION=1 \
  bash code/scripts/reproduce.sh full all
```

只从头复现 MVTec 3D-AD：

```bash
CONFIRM_FULL_REPRODUCTION=1 DATASET=mvtec3d \
  bash code/scripts/reproduce.sh full main
```

目标数据目录必须为空。若确认要覆盖既有预处理数据，可设置 `OVERWRITE=1`。完整模式自动设置 `FORCE_TRAIN=1`，因此不会复用已有 OCCN checkpoint。

也可以分阶段运行：

```bash
python code/src/verify_reproduction_assets.py --mode full --dataset all
bash code/scripts/prepare_datasets.sh all
bash code/scripts/create_all_splits.sh all
FORCE_TRAIN=1 bash code/scripts/train_all_checkpoints.sh all
bash code/scripts/run_main_experiments.sh all
```

## 单类别训练

完整输入下训练一个类别：

```bash
python code/train_crossmodal_maps.py \
  --dataset_path datasets/mvtec3d \
  --checkpoint_savepath checkpoints/custom_mvtec3d \
  --class_name bagel \
  --epochs_no 250 \
  --batch_size 4 \
  --seed 115
```

在 MIIAD 完整配对训练子集上训练：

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

## 实验输出

实验入口直接生成 CSV：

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

仓库中已保存的稳定性和定性分析数据可直接重绘对应图片：

```bash
python results/visualization/scripts/plot_sensitivity_figure.py
python results/visualization/scripts/plot_qualitative_cases_figure.py
```

`fig3_main_results.pdf` 作为生成结果保留。由于外部基线表不在本仓库中重新分发，其绘图脚本需显式传入
`--tex /path/to/main.tex`。

## 可复现性约定

- MIIAD 数据划分与默认评估 seed：42；
- 发布双向映射的优化 seed：115；
- 训练轮数：250；
- batch size：4；
- normal memory：每类每模态最多 20K token；
- 分位水平：`tau=0.95`；
- 只有评估 seed 稳定性实验会改变评估 seed。

更换数据划分 seed 后必须同步重新生成划分、训练对应映射并重新评估，不能继续使用发布的 MIIAD checkpoint。

## 常见问题

PointNet++ 扩展加载失败时，检查 PyTorch/CUDA 版本并重新编译 `pointnet2_ops`。如果找不到 backbone，请检查 `DINO_CKPT` 和 `POINTMAE_CKPT`。如果资产校验报告 RGB/XYZ/GT 数量不一致，请重新解压原始数据或在空目标目录中重新预处理，不要混用不同转换结果。
