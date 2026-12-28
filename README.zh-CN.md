# MatchGPR

[English](README.md) | 简体中文

MatchGPR 使用 AlphaFold 3 Pair/Single embedding 和 Matérn-5/2 高斯过程预测蛋白变体 fitness。本版本打包冻结的 **V131** 方案 `pair_radial_plus_single_invariants_w4`，适用于 **mature TEM-1**。

可在自己的工作站、服务器或集群运行，不依赖原研究集群。表征构建、训练和预测仅需 CPU；AF3 推理作为独立上游步骤。

## 验证结果

独立确认每个拆分使用 **192 个训练标签**，共 20 个 seeds（`636320–636339`）。

| 拆分 | 平均 fitness Spearman | 跨 seed 标准差 |
| --- | ---: | ---: |
| Random mutation | 0.6068 | 0.0897 |
| Held-out position | 0.6028 | 0.0960 |

尚未达到两拆分均 0.70 的目标。逐 seed 结果见[确认指标](evidence/confirmation_results.csv)。

![V131 独立确认真实预测与实际 fitness](evidence/confirmation_scatter.png)

散点每个变体一个点，预测值按其出现的 outer seeds 平均；图中聚合相关性与上表逐 seed Spearman 均值不同。

## 安装

使用独立的 **Python 3.12** 环境；NumPy 固定为 2.4.3，SciPy 固定为 1.17.0。

```bash
git clone https://github.com/MinatoooKira/MatchGPR.git
cd MatchGPR
git checkout v131-freeze-20261013-docs2
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'setuptools>=68' wheel
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

python -m matchgpr verify
python -m unittest discover -s tests -v
```

Editable 安装后保留源码目录，并确保计算节点能访问源码和环境。

### 离线安装

在与目标 OS、CPU 架构、Python ABI 一致的联网环境准备 wheelhouse：

```bash
python3.12 -m pip download --only-binary=:all: \
  --dest wheelhouse 'setuptools>=68' wheel -r requirements.txt
```

将发布源码和 wheelhouse 传入集群，在 Python 3.12 venv 内提前安装：

```bash
python -m pip install --no-index --find-links /path/to/wheelhouse 'setuptools>=68' wheel
python -m pip install --no-index --find-links /path/to/wheelhouse -r requirements.txt
python -m pip install --no-index --no-deps --no-build-isolation -e .
```

## 准备输入

冻结参考为 mature TEM-1：**263 residues、128 Pair channels、384 Single channels**。使用随包[参考序列](matchgpr/assets/reference_mature.fasta)和匹配的 WT AF3 结果。

接入方的 AF3 部署需导出最终 Pair/Single embedding 和 WT 平均 contact 概率矩阵；仅 CIF/PAE 不包含这些输入。具体导出命令取决于 AF3 版本，MatchGPR 从以下 NPZ 契约开始接入。

| NPZ 字段 | 形状 | 内容 |
| --- | --- | --- |
| `sample_ids` | `[N]` 字符串 | 唯一行 ID，用于对齐和输出 |
| `position_mature` | `[N]` 整数 | 1-based 突变位点 |
| `pair_row_absolute` | `[N,263,128]` | Mutant Pair `[site,:,:]` |
| `pair_column_absolute` | `[N,263,128]` | Mutant Pair `[:,site,:]` |
| `pair_row_delta` | `[N,263,128]` | `(mutant Pair − WT Pair)[site,:,:]` |
| `pair_column_delta` | `[N,263,128]` | `(mutant Pair − WT Pair)[:,site,:]` |
| `af3_single_site_absolute` | `[N,384]` | Mutant Single `[site,:]` |
| `af3_single_site_delta` | `[N,384]` | `(mutant Single − WT Single)[site,:]` |
| `wt_contact_mean` | `[263,263]` | WT 平均 contact 概率 |

输入需 finite，contact 概率在 `[0,1]`。训练和 query 保持相同 WT、AF3 checkpoint、readout 层及推理设置。WT 全场/contact 数据由接入方提供；发布包包含参考 FASTA 和固定 channel basis。

每个变体令 `site = position_mature - 1`，先 float32 相减再转 float16：

```python
import numpy as np

pair_delta = mutant_pair - wt_pair
one_readout = {
    "pair_row_absolute": mutant_pair[site].astype(np.float16),
    "pair_column_absolute": mutant_pair[:, site].astype(np.float16),
    "pair_row_delta": pair_delta[site].astype(np.float16),
    "pair_column_delta": pair_delta[:, site].astype(np.float16),
    "af3_single_site_absolute": mutant_single[site].astype(np.float16),
    "af3_single_site_delta": (mutant_single[site] - wt_single[site]).astype(np.float16),
}
# 将各字段按变体 stack，再加入 IDs、positions 和 WT contact。
```

此参考中 full positions 24–286 对应 mature 1–263，即 `position_mature = position_full - 23`。固定 Ambler 锚点 70/73/130/166/170/234 对应 mature 45/48/105/141/145/209。

## 训练与预测

准备恰好 **192 行**训练 readout、query readout，以及表头为 `sample_id,fitness` 的标签 CSV。CLI 按 ID 对齐标签。

```bash
python -m matchgpr featurize \
  --raw local_data/train_readouts.npz --output local_data/train_features.npz
python -m matchgpr featurize \
  --raw local_data/query_readouts.npz --output local_data/query_features.npz

python -m matchgpr train \
  --features local_data/train_features.npz --labels local_data/train_labels.csv \
  --split-mode held_out_position --seed 12345 --output models/my_assay_v131

python -m matchgpr predict \
  --model models/my_assay_v131 --features local_data/query_features.npz \
  --output outputs/query_predictions.csv
```

`split-mode` 可选 `random_mutation` 或 `held_out_position`，控制训练内验证；outer splits/seeds 需在评估前另行固定。示例 seed 12345 仅演示接入。输出路径要求不存在，以保留已有结果。

预测列为 `sample_id,position_mature,predicted_fitness,predictive_std_proxy`。预测已映射回训练 fitness 单位；std proxy 是逆映射 GP 尺度估计，不是经过校准的实验区间。

### Python API

```python
import numpy as np
from matchgpr import from_npz, fit, load_model

train = from_npz("local_data/train_readouts.npz")
query = from_npz("local_data/query_readouts.npz")
y = np.load("local_data/y_train.npy", allow_pickle=False)  # 按 train.ids 排列的 192 标签

model = fit(train, y, split_mode="held_out_position", seed=12345)
model.save("models/my_assay_v131")

model = load_model("models/my_assay_v131")
mean, std_proxy = model.predict(query, return_std=True)
```

复用表征可用 `features.save(path)`、`FeatureSet.load(path)` 和 `features.subset(indices)`。训练/query 的 `reference_hash` 须一致。模型文件为无 pickle 的 `model.npz` 和 `model.json`。

## 集群运行

[批处理 worker](examples/run_matchgpr.sh) 使用准备好的环境依次执行表征、训练和预测。设置绝对路径，将上述三个输入放到 `$MATCHGPR_RUN_ROOT/local_data/`：

```bash
export MATCHGPR_ROOT="$PWD"
export MATCHGPR_PYTHON="$MATCHGPR_ROOT/.venv/bin/python"
export MATCHGPR_RUN_ROOT="/path/to/my_run"
export MATCHGPR_SPLIT_MODE="held_out_position"
export MATCHGPR_SEED="12345"
bash "$MATCHGPR_ROOT/examples/run_matchgpr.sh"
```

Slurm 可将以下保存为 `matchgpr_cpu.sbatch`，从 run 目录提交。按平台规则和实测用量配置 partition、account、内存和时间。

```bash
#!/usr/bin/env bash
#SBATCH --job-name=matchgpr-cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output=matchgpr-%j.out
set -euo pipefail
bash "${MATCHGPR_ROOT:?set MATCHGPR_ROOT}/examples/run_matchgpr.sh"
```

执行 `sbatch --export=ALL matchgpr_cpu.sbatch`，按需补充资源参数。PBS、LSF 或 Kubernetes 在分配的 CPU 环境中调用同一 worker，传入同样变量即可。依赖在提交前准备，RAM 按小批次峰值测量；query 可分批使用同一模型预测。

## 方法与复现

七个 block 经训练折内标准化 PCA 后拼接：

| Block | PCA 维度预算 |
| --- | ---: |
| `wt_contact` | `20 × d` |
| `scatter_sequence` | `20 × d` |
| `role_sequence_delta_wt` | `20 × d` |
| `pair_crossgram_anchor_heat` | `20 × d` |
| `relative_fourier_absdelta_k16_c16` | `8 × d` |
| `relative_radial_invariants` | `4 × d` |
| `single_invariants` | `4 × d` |

三个独立 inner 1/3 留出按 Spearman 选择 `d ∈ {1,2}`，同分取较小维度；实际维度受折大小和 block 宽度限制。最终用全部 192 标签重拟合，GP 使用 3 个优化起点和 `rank_uniform` 标签变换。`w4` 是维度预算，不是预测权重。

评估前固定 outer splits/seeds。预处理、GP 和 target mapping 仅在训练折拟合，outer-test 标签仅用于最终评分；报告两拆分均值及所有注册 seeds。预测特征为 Pair/Single 和冻结 WT topology/anchors，不含氨基酸身份或突变文本。

本包针对冻结的 TEM-1 参考，需用自己的 192 标签训练，不含预训练 checkpoint。换蛋白需建立新参考并验证。

每版附带[文件哈希清单](FREEZE_MANIFEST.json)、[来源记录](provenance/freeze.json)和[工程检查](evidence/integration_verification.json)。13 项测试覆盖 API 与 worker；首个已完成确认 seed 的两拆分预测回归误差小于 `3e-11`。其他集群尚未实机验证，不同 CPU/BLAS 可能有浮点差异。

## 仓库与发布

- `matchgpr/`：接入 API/CLI 和参考资产。
- `matchevo/`、`scripts/`：历史数值依赖快照。
- `provenance/`、`evidence/`：配置、哈希、指标及验证记录。
- `examples/`、`tests/`：通用 worker 和测试。

使用 `matchgpr` 入口；历史 benchmark 脚本保留作来源记录。发布内容不含原始 AF3 张量、fitness 标签文件、训练模型或 AF3 权重/数据库。

当前文档 tag 为 **`v131-freeze-20261013-docs2`**。旧 tag/Release 保留，冻结数值实现不变。此前打包版本附 ZIP 和 SHA256；本次文档修订可通过 Git tag 或 GitHub 源码归档获取。

仓库为 Public。尚未选定开源许可证；再分发或复用时请确认适用的代码/数据及 AF3 条款。
