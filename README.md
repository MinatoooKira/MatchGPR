# MatchGPR — 冻结的 AF3 Pair + Single / V131

本仓库冻结 MatchEvo 当前**已完成独立确认的最优方案**：
`pair_radial_plus_single_invariants_w4`，版本 `0.131.1`，冻结日期 **2026-10-13**。
这是一个面向 **TEM-1 / BLAT_ECOLX_Firnberg_2014** 的小样本 fitness 回归流程，输入是 AF3 的 Pair/Single 表征及固定 WT 参考，训练头是 Matérn-5/2 GPR。

**接入说明面向其他集群、工作站与服务器，不依赖原研究集群。** 不需要原集群账户、SSH alias、目录、module 名称或队列。本文路径均是接入方自行选择的工作目录，调度示例仅展示可替换的提交方式。跨集群可部署不等于可直接换蛋白：本冻结模型的生物学参考仍为 TEM-1，训练规则仍为 train192。

当前文档修订 tag：`v131-freeze-20261013-docs1`。原 `v131-freeze-20261013` tag/Release 保留；数值实现、候选、参考资产、科学配置及确认结果不变。

**没有达到两种拆分都 ≥0.70 的目标，也不承诺接入后一定达到。**
本仓库冻结的是候选表征、训练规则、来源代码和确认依据，不是通用蛋白基础模型，也不包含一组可直接用于任意实验的预训练权重。

## 1. 已验证的结果与冻结边界

每个 outer split 恰好使用 **192 个训练标签**，20 个独立确认 outer seeds：`636320–636339`。

| 独立确认拆分 | mean fitness Spearman | 跨 seed 标准差 | 有效运行 |
| --- | ---: | ---: | ---: |
| random_mutation | 0.6068255585605689 | 0.08974698513902218 | 20/20 |
| held_out_position | 0.6027629007043727 | 0.09604301785918212 | 20/20 |

排序口径是先取较差拆分的 mean Spearman，再取两拆分均值。这里分别为 `0.6027629007043727`、`0.6047942296324708`。单个 seed 的高分不能替代均值；这些标准差描述拆分稳定性，不是独立重复实验的置信区间。

原确认 `results.csv` SHA256：
`057195fede6777f4d67fa75ca85a6ad45e0fd90c18256ad4c339ba126e778794`。

![V131 独立确认真实预测—实际 fitness 散点](evidence/confirmation_scatter.png)

散点取已完成确认中的真实 outer-test 预测：每个变体在其出现的 seeds 上平均一次，每个独特变体一个点，左右分别是两种拆分。图中的聚合相关性是可视化描述，**不是上表逐 seed Spearman 均值**。`y=x` 只作尺度参照，不直接定义假阴性。

这次是**事后工程封装冻结**，不是新的科学预注册或新的独立确认。V131 的历史门槛不等于后来规定的 `worst split mean >=0.65` 探索门槛；本包不将历史 V131 追认为通过新门槛。V191/V192 等未过门槛的后续探索不能替代独立确认冠军，也没有被纳入此包。

冻结内容：

- 七个固定输入 block、固定 WT channel basis、参考序列和六个锚点。
- inner 三折、维度乘数候选 `{1, 2}`、逐 block 的 train-only 标准化 PCA。
- inner Spearman 选维度，平分取较小维度；inner GPR 1 次起点，最终 GPR 3 次起点。
- 训练标签 `rank_uniform` 变换，训练折内单调逆映射回 fitness 单位。
- 原实现依赖闭包的逐字节快照、历史配置/锁、已完成的确认汇总和每 seed 指标。

不包含：原始 AF3 全场、cohort 标签 CSV、逐变体预测 CSV、任何封存确认结果、AF3 权重/数据库、登录凭据。图中仍可见科研结果，因此仓库为 private。自训练产生的 `models/` 也默认不提交。

## 2. 任意集群的环境准备与安装

接入点是文件/API，而不是某个集群服务地址。所有训练和预测均在接入方自己的计算节点/服务器上运行；不连接原研究集群。

| 阶段 | 接入方提供什么 | MatchGPR 做什么 |
| --- | --- | --- |
| AF3 上游推理 | 自有合规 AF3 环境、模型/数据库与 embedding 导出能力 | 不负责 AF3 安装、推理或模型下载 |
| 表征构建 | 满足第 4 节契约的 readout NPZ、同一 WT reference/contact | CPU 构造七个标签无关 block |
| 训练 | 七个未拟合 block＋恰好 192 条对齐标签 | CPU 嵌套选维度、PCA、GPR，保存自训练模型 |
| 预测 | 自训练模型＋同一 reference 的 query 特征 | CPU 输出 fitness 预测与未校准 std proxy |

MatchGPR 使用 Python **3.12**、NumPy **2.4.3**、SciPy **1.17.0**、构建工具 `setuptools>=68`；不依赖 GPU、CUDA、PyTorch、ESM 或某家厂商的 module。AF3 上游可能需要 GPU，但其软件与资源要求由你实际部署的 AF3 版本决定，和下述 CPU 包分开。已有 AF3 环境可保留，用单独虚拟环境安装 MatchGPR，避免包版本冲突。

推荐 Linux x86_64/ARM64 或 macOS 上的独立 Python 环境；目标 OS/CPU 必须能安装这些固定版本。已完成的工程验证环境见 `evidence/packaging_checks.json`，**没有声称已在所有架构/其他集群做实机验证**。若平台没有兼容 wheel，应由本平台管理员准备匹配环境，而非静默更换冻结依赖。

### 2.1 可联网环境

先通过目标集群自己的方式准备 Python 3.12（管理员环境、Conda/Mamba 或已有解释器均可），再执行下面命令。不指定任何原研究集群 module、账户或绝对路径。仓库是 private，需使用自己的 GitHub 授权/凭据管理；不要把 token 写进 clone URL、脚本或作业日志。也可下载 Release ZIP 后离线传入。

```bash
git clone https://github.com/MinatoooKira/MatchGPR.git
cd MatchGPR
git checkout v131-freeze-20261013-docs1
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

`python3.12` 是示例命令名；若目标集群使用其他解释器路径，请替换它并确认版本，后续用该 venv 的 Python。源码目录需在运行节点可读；editable 安装依赖该源码目录，安装后不要移动/删除它。运行期间无需互联网或模型下载。

### 2.2 计算节点无网络：提前准备 wheelhouse

在**与目标节点相同 OS/CPU 架构和 Python 3.12 ABI** 的联网环境准备 wheels。不要把 macOS wheelhouse 直接拿给 Linux 节点，也不要把 x86_64 wheels 拿给 ARM64 节点。下面使用专门的打包目录，不读取科研标签：

```bash
# 在匹配目标平台的联网环境、MatchGPR 源码根目录执行
mkdir -p wheelhouse
python3.12 -m pip download --only-binary=:all: \
  --dest wheelhouse 'setuptools>=68' wheel -r requirements.txt
```

将整个冻结源码 ZIP 和 wheelhouse 经目标集群允许的传输方式放入自己的持久工作区（例如共享项目盘）。使用 Release 附带的 `.sha256` 校验 ZIP，然后解压；不要向小配额 home 目录盲目上传大规模 AF3 数据。网络准备/传输操作须遵守目标平台政策，训练作业中不运行下载或安装命令。

```bash
# 在目标平台预先准备环境，不在正在运行的训练作业内安装
cd MatchGPR-v131-20261013-docs1  # Release ZIP 解压得到的目录
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --find-links /path/to/wheelhouse 'setuptools>=68' wheel
python -m pip install --no-index --find-links /path/to/wheelhouse -r requirements.txt
python -m pip install --no-index --no-deps --no-build-isolation -e .
python -m matchgpr verify
python -m unittest discover -s tests -v
```

`/path/to/wheelhouse` 是你自己的 wheelhouse 路径，不是原集群路径。如果 venv 建在共享盘，必须在计算节点用同一路径访问，且基础解释器/依赖库也应可用；不要跨 OS/架构复制整个 venv。若节点不可共享该目录，就在目标节点可访问的位置预装环境，并把路径传给下面的 worker。

### 2.3 资源与迁移边界

本包没有指定队列、GPU 型号、计费套餐或集群存储停止线。根据你自己的平台限额及样本批量申请 **CPU、内存、时间和存储**；这里的 train192 不需要 GPU。默认设置 BLAS/OMP 单线程以控制资源和提高可复现性，Slurm 示例也按一个 CPU task 写。

AF3 全 Pair 场大小随 `L² × C_pair` 增长；不要为所有 query 一次性加载全场。第 4 节 readout 契约只读取四个 Pair 行/列和两个 Single site 向量；四个 float16 Pair readout 约 `269312 × N` bytes，仅这是文件数据的一部分，且 featurize/PCA 的 float64 中间量需要额外内存。先用小批次估计峰值，再设批量/内存；不能把这一粗略数值当作 RAM 上限承诺。多个 query 批次可用同一模型分别预测，保持相同 reference_hash、唯一 ID 和显式行对齐，不重新拟合模型或看 query 标签。

迁移时记录 Python/NumPy/SciPy、OS/CPU/BLAS、源码 tag/manifest、readout 与 WT 来源哈希。不同 CPU/BLAS 可能引起 PCA 符号或优化浮点差异，不承诺跨机器逐位一致；接口运行成功也不等于另一 AF3 checkpoint/层/推理设置能复现 V131 成绩。

### 2.4 完整性校验

`verify` 用 `FREEZE_MANIFEST.json` 校验源代码发布包中的文件。请从冻结 tag 或 Release ZIP 使用源码；安装后的 wheel 不包含整套外部 provenance/evidence，完整发布校验应在源码根目录运行。

## 3. 最短接入路径

接口有两个阶段：**标签无关的表征构建**，以及**恰好 192 标签的训练/无标签预测**。

```python
import numpy as np
from matchgpr import from_npz, fit, load_model

# 原始 readout 数据的字段契约见下一节；此步骤不接受 fitness。
train_features = from_npz("local_data/train_readouts.npz")
query_features = from_npz("local_data/query_readouts.npz")

# fitness 的行序必须与 train_features.ids 完全一致，恰好 192 条。
y_train = np.load("local_data/y_train.npy", allow_pickle=False)
model = fit(train_features, y_train,
            split_mode="held_out_position", seed=12345)
model.save("models/my_assay_v131")  # 目录必须不存在，拒绝覆盖

# 部署时加载自己的已训练模型；预测接口不接收 query fitness。
model = load_model("models/my_assay_v131")
mean, std_proxy = model.predict(query_features, return_std=True)
order = np.argsort(-mean)
print(query_features.ids[order[:10]])
```

`12345` 只是外部使用的示例随机数，不是新确认种子。请在自己的评估中先注册拆分与 seeds，不用示例反复试种子追高分。`split_mode` 决定**训练内**验证方式，不会自动替你拆出 outer test；outer 拆分必须在外部先固定。

已有 V131 的七个原始 block 时，可以用 `FeatureSet` 接入，避免重复 featurize：

```python
from matchgpr import FeatureSet

# registry 是未经样本 PCA/标准化/监督拟合的七个原始 block。
# 推荐由 from_npz/from_arrays 生成后 save，保留真实 reference_hash。
features = FeatureSet.load("local_data/all_features.npz")
train_features = features.subset(train_indices)  # 正好 192 行
query_features = features.subset(test_indices)
```

不要用已在全 cohort 上做 PCA 的矩阵伪装成原始 block；不要给 WT reference_hash 造一个值。这个字段校验 train/query 的 WT contact、固定序列和 channel basis 一致性，但不替代来源审计。

## 4. 原始 AF3 readout 数据契约

当前 frozen reference 是 mature TEM-1，长度 `L=263`。Pair 通道 `C_pair=128`，Single 通道 `C_single=384`。接口刻意不支持换蛋白、换长度、换锚点或换 channel basis。

每个 NPZ 包含下面字段（允许额外字段存在，但加载器只读取白名单）：

| 字段 | 形状 | 定义 |
| --- | --- | --- |
| `sample_ids` | `[N]` 字符串 | 不重复的行 ID；仅用于对齐/输出 |
| `position_mature` | `[N]` 整数 | mature 序列中 1-based 的突变位置 |
| `pair_row_absolute` | `[N,263,128]` | mutant Pair `[site,:,:]` |
| `pair_column_absolute` | `[N,263,128]` | mutant Pair `[:,site,:]` |
| `pair_row_delta` | `[N,263,128]` | `(mutant Pair - WT Pair)[site,:,:]` |
| `pair_column_delta` | `[N,263,128]` | `(mutant Pair - WT Pair)[:,site,:]` |
| `af3_single_site_absolute` | `[N,384]` | mutant Single `[site,:]` |
| `af3_single_site_delta` | `[N,384]` | `(mutant Single - WT Single)[site,:]` |
| `wt_contact_mean` | `[263,263]` | 同一 frozen WT 的平均 contact 概率矩阵 |

若来自历史 MatchEvo 的 `features.npz`，`mutant_mature` 可代替 `sample_ids`，但其字符串**不会作为模型特征**。所有输入需 finite；contact 概率需在 `[0,1]`。每个批次内/批次间的 WT 参考必须相同，不能把 mutant contact 误传成 WT contact。

`position_mature` 用于定位张量行列、mutation-relative Fourier/pooling 与拆分，不作为额外 position 数值预测 block；氨基酸身份和突变文本不进入预测矩阵。

### 从 Pair/Single 张量构造 readout

标准 AF3 的坐标 CIF 文件**不足以接入此方案**。需要与原研究一致的最终 Pair/Single embedding readout，不能用坐标、PAE 行、ESM embedding 或任意其他网络层替代。你自己的 AF3 部署/导出器应能提供 `pair_embeddings [263,263,128]`、`single_embeddings [263,384]`；本仓库不提供 AF3 模型权重、数据库、推理服务或可通用于所有 AF3 fork 的导出命令。

因此另一集群的 AF3 接入以**张量语义和文件契约**为边界，不以原平台的 runner 路径或 module 为边界：先根据自己合法安装的 AF3 版本确认如何导出最终 embedding，再按下述代码转换。若该部署只提供 CIF/PAE 或没有 embedding 导出能力，目前不能直接接入，需接入方先实现/验证导出器；不要猜测不存在的 CLI flag。

你还需提供匹配的 **WT Pair/Single readout 与 WT 平均 contact 概率矩阵**。发布包只有固定 WT channel basis 和参考 FASTA，不含 WT 全场/contact 数据；不能从坐标距离、mutant contact 或不同网络层生成替代值。WT 与 mutant 应使用相同 AF3 checkpoint、token/序列映射、readout 层与注册的推理/平均规则，记录这些来源及哈希。生物学参考固定，不意味着一个任意 AF3 输出只要形状相同就等价。

对一个变体的索引 `site = position_mature - 1`，原研究的关键转换等价于：

```python
# mutant_pair / wt_pair: float32 [263,263,128]
# mutant_single / wt_single: float32 [263,384]
pair_delta = mutant_pair - wt_pair   # 先 float32 相减，再量化
one_readout = {
    "pair_row_absolute": mutant_pair[site].astype(np.float16),
    "pair_column_absolute": mutant_pair[:, site].astype(np.float16),
    "pair_row_delta": pair_delta[site].astype(np.float16),
    "pair_column_delta": pair_delta[:, site].astype(np.float16),
    "af3_single_site_absolute": mutant_single[site].astype(np.float16),
    "af3_single_site_delta": (mutant_single[site] - wt_single[site]).astype(np.float16),
}
# 将每个变体的对应字段按行 np.stack；再加入 sample_ids、positions、WT contact。
```

不要先将 WT/mutant 量化再相减；那会改变 readout。API 内部转 float64 进行数值计算，但不会强制把外部输入再量化。若要复现历史结果，请保持原始提取精度与 AF3 层/版本/推理配置一致，并记录相应来源哈希。不同 readout 设置只说明接口可运行，不代表科学结果可复现。

历史 mature 序列对应 ProteinGym 完整参考的 positions `24–286`，因此在这个参考里 `position_mature = position_full - 23`。Ambler 编号不能套用这个简单偏移；六个固定 Ambler 锚点 `70/73/130/166/170/234` 对应 mature `45/48/105/141/145/209`，序列为 `S/K/S/E/N/K`。WT FASTA 在 `matchgpr/assets/reference_mature.fasta`，务必先验证参考一致性。

### 多个原始批次

对每个批次 `f = from_npz(path)`，先核对 `reference_hash` 一致，再按 ID 显式对齐并拼接对应 block、ids、positions 构造 `FeatureSet`。文件名排序不是生物学行序保证；不允许仅按 CSV 行数猜测对齐。可以先将全 cohort 构造成标签无关特征，再分别 subset train/query；这一步没有样本 PCA、协方差拟合或标签转换。

## 5. 命令行接入

```bash
# 先由白名单 AF3 readout 得到七个未拟合的 V131 block
python -m matchgpr featurize \
  --raw local_data/train_readouts.npz --output local_data/train_features.npz
python -m matchgpr featurize \
  --raw local_data/query_readouts.npz --output local_data/query_features.npz

# 标签 CSV 只能包含这次训练的 192 行
python -m matchgpr train \
  --features local_data/train_features.npz --labels local_data/train_labels.csv \
  --split-mode held_out_position --seed 12345 --output models/my_assay_v131

python -m matchgpr predict \
  --model models/my_assay_v131 --features local_data/query_features.npz \
  --output outputs/query_predictions.csv
```

`train_labels.csv` 的表头为 `sample_id,fitness`。必须恰好 192 个不同 ID，ID 集合与 training features 完全相同；CLI 按 ID 对齐，因此 CSV 行序可以不同。Python `fit` 接口则是按数组行序对齐。CLI 没有 outer-test 标签参数。

预测 CSV 字段：`sample_id,position_mature,predicted_fitness,predictive_std_proxy`。所有特征文件、模型目录和预测输出拒绝覆盖；重新运行请给新路径。模型文件是无 pickle 的 `model.npz`＋带 SHA256 的 `model.json`，不执行外部序列化代码。

### 5.1 平台无关的批处理 worker

仓库附带 [`examples/run_matchgpr.sh`](examples/run_matchgpr.sh)，它只调用上面的 CPU CLI，不执行 AF3、网络下载、SSH、环境安装或调度器命令。先把自己的输入放到一个**新的 run 目录**：

```text
my_run/
  local_data/train_readouts.npz   # 恰好 192 行，字段契约见第 4 节
  local_data/query_readouts.npz   # query 行，不附带 query fitness
  local_data/train_labels.csv    # 恰好 192 条，sample_id,fitness
```

输出写到该目录下的 `local_data/*_features.npz`、`models/my_assay_v131/` 与 `outputs/query_predictions.csv`。源码与数据目录分开；不要提交自己的标签或模型到 GitHub。以下变量都由你设置为目标平台的路径，示例随机数仅供接入演示，不是新的确认 seed：

```bash
# 在源码根目录执行；run 目录和输入应已准备好
export MATCHGPR_ROOT="$PWD"
export MATCHGPR_PYTHON="$MATCHGPR_ROOT/.venv/bin/python"
export MATCHGPR_RUN_ROOT="/path/to/my_run"
export MATCHGPR_SPLIT_MODE="held_out_position"
export MATCHGPR_SEED="12345"
bash "$MATCHGPR_ROOT/examples/run_matchgpr.sh"
```

worker 要求这三个路径为绝对路径，在每个阶段前后遵循 CLI 的防覆盖规则；任何阶段失败会停止。重新运行需准备新的输出路径/目录，不自动删除部分结果。`MATCHGPR_SPLIT_MODE` 仅控制训练内拆分，不能替代外部预注册 outer split。

### 5.2 Slurm 示例（可选，不绑定特定集群）

把下列内容保存到接入方 run 目录的 `matchgpr_cpu.sbatch`。这是一个 **CPU 作业模板**，不是某个特定集群已经验证的资源配置。时间/内存/partition/account/QoS 需按自己的平台规则和实测资源用量填写；示例不假定 GPU 队列或固定内存配额，也不会提交任何作业。

```bash
#!/usr/bin/env bash
#SBATCH --job-name=matchgpr-cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output=matchgpr-%j.out

set -euo pipefail
# 从提交 shell 继承下节设置的 MATCHGPR_*；不依赖交互式 activate/module。
bash "${MATCHGPR_ROOT:?set MATCHGPR_ROOT}/examples/run_matchgpr.sh"
```

在**自己的目标集群**设置上节变量后提交；按本平台要求替换占位符参数，若平台不需要 partition/account，可省略相应参数。内存数值须由你的小批次峰值测量决定：

```bash
cd "$MATCHGPR_RUN_ROOT"  # 日志归自己的 run 目录
sbatch --export=ALL \
  --partition YOUR_CPU_PARTITION --account YOUR_ACCOUNT \
  --mem YOUR_MEASURED_MEMORY matchgpr_cpu.sbatch
```

调度系统通常不会展开 `#SBATCH` 行里的 shell 变量，所以可变路径/资源放到提交参数或 worker 环境中。若队列不继承环境，请用其规范的变量传递方式；提交前确认计算节点可访问 `MATCHGPR_ROOT`、`MATCHGPR_RUN_ROOT`、`MATCHGPR_PYTHON`。共享平台上的训练/featurize/测试应在被分配的计算资源上执行，不默认允许在登录节点运算。

### 5.3 PBS / LSF / Kubernetes / 无调度器环境

相同的 worker 可由 PBS `qsub`、LSF `bsub`、Kubernetes Job 或你自己的批处理系统调用。只需根据平台政策申请 CPU/内存/时间、挂载源码/数据、传入上述 `MATCHGPR_*` 变量，并在分配的运行环境执行 `bash "$MATCHGPR_ROOT/examples/run_matchgpr.sh"`。没有调度器的自有服务器/工作站也可直接调用。不要复制 Slurm 的 `#SBATCH` 行到其他调度器；本包不依赖任何调度器 SDK，也不替接入方管理/取消集群作业。

## 6. 七个 block 与训练细节

| block（顺序固定） | 作用 | 每次 PCA 维度请求 |
| --- | --- | ---: |
| `wt_contact` | absolute/delta Pair 的 WT-contact pooling | `20 × d` |
| `scatter_sequence` | sequence-distance graph 上的 Pair scattering | `20 × d` |
| `role_sequence_delta_wt` | sequence role-Gram 相对四种 topology view 均值的对比 | `20 × d` |
| `pair_crossgram_anchor_heat` | row/column abs/delta 的耦合，六锚点 heat pooling | `20 × d` |
| `relative_fourier_absdelta_k16_c16` | mutation-centred 16 Fourier frequencies、16 WT channels | `8 × d` |
| `relative_radial_invariants` | 上述 Pair field 的 12 个尺度/方向统计 | `4 × d` |
| `single_invariants` | Single site abs/delta 的 6 个尺度/方向统计 | `4 × d` |

`d` 仅能是 `1` 或 `2`，由训练内三折验证选择；实际 block 维度被训练折行数减一及原始 block 宽度截断。`w4` 是维度预算设置，**不是人为将 Single 预测乘 4**，也不是七模型 ensemble。Single 六统计依次为 abs norm、delta norm、abs peak、delta peak、delta/abs norm ratio、abs–delta cosine。Pair radial 保持 row/column 分开：四个 norm、四个 peak、两个 ratio、两个 cosine。

每个 inner fold 只在该 fold 的训练行拟合标准化/PCA、target rank、GP 参数和 inverse target map。验证行仅用于预测与 Spearman 选 `d`。这些“三折”沿用原实现的三个独立 1/3 留出，不是每行恰好验证一次的 partitioned OOF。

选定 `d` 后，再用全部 **192** 训练标签重新拟合 PCA 和 GP。七个降维 block 按固定顺序拼接，再由原 GP 的 train-only 均值/标准差处理，使用单一 isotropic Matérn-5/2 kernel；任何 feature fitting（含无监督标准化/PCA）或 target calibration **都不使用 query 行**。GP 随机种子 canonicalization 也沿用 V83 原函数，没有新增超参数搜索。

输出 `mean` 已通过训练内 `rank_uniform` 的单调逆映射回输入 fitness 的尺度，不是 rank score。逆映射含边界线性外推，所以预测值不必落在训练 fitness 最小/最大值之内。

`std_proxy` 是 GP 预测尺度经过同一逆映射的局部近似：`(inverse(mean+std)-inverse(mean-std))/2`。它**不是**经外部数据校准的测量误差，也不能直接当作可靠 95% 生物实验区间。需要在预注册 held-out 数据上另外检查覆盖率；不能预设 AF3 confidence 越高 fitness 越高。

## 7. 外层评估与防泄漏约定

本仓库提供训练/部署接口，不自动发起新的探索或确认。若要报告自己的评估：

1. 先冻结代码、候选、gate、outer splits/seeds，再读取本轮 fitness。保留原研究所有困难测试样本。
2. 原 V131 outer split 使用 `split_indices(positions, seed, 0.20, mode)`；随后 `nested_training_indices(pool, 192, seed+10000)` 取训练 panel。这些函数在 `matchevo/evaluation.py`。held-out-position 的 outer train/test 位点必须完全隔离。
3. 只将这次 panel 的 **192** 条标签传给 `fit`。测试标签仅在预测冻结后供评分使用，不能用于 PCA/标准化/校准/筛样本/选 seeds/选 head。
4. 分别报告两种拆分的逐 seed Spearman、均值、失败次数、不确定性以及真实预测—实际散点。不得删除失败 seed 后只平均成功结果。
5. 对**新方案**，worst split mean ≥0.65 才能开该方案全新、独立且不重叠的确认 seeds；正式成功只认确认两拆分均 ≥0.70。既有 `636320–636339` 已读，不能作为新方案的“未见确认”。原研究其他封存 seed 仍不可读取。

此 API 的 `fit` 会强制 train192、finite 标签、固定训练规则、inner position isolation；但它不能证明调用者从未看过测试标签，也无法自动识别你的张量来源。自定义 `FeatureSet` 属于受信任的高级入口，来源、对齐和不含禁用特征的审计由接入方负责。

## 8. 目录、复现与发布

```text
matchgpr/             新增的薄接入层和固定 reference assets
matchevo/             原数值核心的字节一致快照
scripts/              原 V131 及其 import 依赖闭包，保留原源码
provenance/           原锁/配置＋本次 retrospective freeze 来源清单
evidence/             已完成确认的每 seed/汇总指标和散点
tests/                无真实标签的接入、安全和原实现回归测试
examples/             不绑定平台的 CPU worker；不含集群凭据/提交操作
FREEZE_MANIFEST.json  发布文件 SHA256（不包含自身和 Git 元数据）
```

历史 `scripts/` 含其他候选的函数定义，原因是 V131 的依赖闭包；这些不是本包的新候选集。**受支持入口仅为 `matchgpr` API/CLI**。不要直接运行历史 benchmark CLI：完整历史科研数据未打包，旧配置相对路径是原始审计记录，不是接入参数，也不能随意改旧锁去强行跑。

`provenance/freeze.json` 记录全部复制源与原确认输入哈希核验；原锁的 `confirmation_results_read:false` 是其历史预运行字段，原文件已标 `confirmation-complete` 并包含结果。此包保留原字节，不将那个字段解释为“本次仍未看过 V131”。封装没有读取后续封存确认结果。

工程验证通过 8 项测试，包括 synthetic backend parity、序列化往返、防覆盖、train192、inner 位点隔离、原始 ID 检查和 CLI 标签乱序对齐；同时验证了独立虚拟环境的 editable 安装和从仓库外导入。另固定使用**首个已完成确认 seed 636320** 的两拆分与历史预测做回归，没有新增探索或重新评分 outer fitness。验证结果见 `evidence/integration_verification.json` 和 `evidence/packaging_checks.json`。这不是重跑全部 40 个确认 fit，也不是新的性能证据。

初始 frozen tag：`v131-freeze-20261013`；当前通用接入文档修订 tag：`v131-freeze-20261013-docs1`。两个 tag 的数值核心、API、候选/配置/锁与参考资产一致，修订只扩展通用部署说明和 CPU worker。新的 Release 附带对应源码 ZIP 及独立 SHA256 文件，旧 tag/Release 不覆盖。平台无关文档/worker 检查见 `evidence/portable_docs_checks.json`；这些检查不宣称已部署到其他集群。未替用户选择新的开源许可证；此版本按私有科研分发处理，外部分发需另行确认权利和 AF3/数据使用条款。

## 9. 常见接入问题

- **只有 PDB/CIF 或 PAE，能用吗？** 不能；缺少匹配的 Pair/Single embedding readout，不能用其他输入静默替代。
- **已有全场 Pair/Single，为什么不直接喂 GP？** V131 只使用固定读出的 row/column、Single site 和 WT 条件变换；全場展平是另一方案，不属于本冻结版本。
- **可用 320 条标签训练吗？** 这个冻结接口拒绝；只接受 192。更多标签需要另立科学协议和版本。
- **可直接用于另一蛋白或另一 assay 吗？** 不能将原确认结果外推。另一 assay 至少需要自己的192训练标签；另一蛋白还需要新 reference、锚点、WT basis 与验证，属于新方案。
- **为何 held_out_position 报错或没有有效 inner dimension？** 检查训练位点多样性、标签是否常量、行对齐和 finite 值；不允许通过回退 random split、删困难样本、查看 outer 标签来修复结果。
- **预测过程报 reference mismatch？** train/query 的 WT reference/contact 或精度不同。应追查来源，不要直接篡改 reference_hash。
- **模型 `.npz` 能分享吗？** 可包含恢复训练 fitness 的 target map 和训练表示，属于敏感科研资产；默认只保存在忽略的 `models/`，不随代码包上传。
- **如何接入现有服务？** 将 `load_model` 放在独立 CPU worker 启动阶段，先构建 query `FeatureSet`，调用 `predict` 返回 IDs/mean/std_proxy；无需在每个请求中训练。若服务已有 `matchevo` 或同名历史 modules，请隔离进程/虚拟环境。
- **换集群要申请原集群账号或改代码路径吗？** 不需要；用自己的 Python 环境和工作目录，满足 AF3 readout/WT 数据契约后运行同一 API/CLI。历史 `provenance/` 路径只是来源记录，不是运行依赖。
- **换集群是否也意味着支持任意蛋白？** 不是；平台/调度器可替换，TEM-1 reference、张量语义、七个 block 和 train192 科学合同不能随迁移修改。
- **离线安装提示找不到 wheel？** 核对 OS、CPU 架构、Python ABI、glibc 与 wheelhouse 来源；在匹配目标平台的联网环境重新准备。不要在计算作业中下载，不静默改 NumPy/SciPy 版本。
