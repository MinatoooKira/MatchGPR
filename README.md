# MatchGPR — 冻结的 AF3 Pair + Single / V131

本仓库冻结 MatchEvo 当前**已完成独立确认的最优方案**：
`pair_radial_plus_single_invariants_w4`，版本 `0.131.1`，冻结日期 **2026-10-13**。
这是一个面向 **TEM-1 / BLAT_ECOLX_Firnberg_2014** 的小样本 fitness 回归流程，输入是 AF3 的 Pair/Single 表征及固定 WT 参考，训练头是 Matérn-5/2 GPR。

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

## 2. 安装与完整性校验

建议在新的 Python **3.12** 虚拟环境使用；避免与另一个 MatchEvo 的 `matchevo` 包混装。AF3 推理与这里的 CPU GPR 环境分开。

```bash
gh repo clone MinatoooKira/MatchGPR
cd MatchGPR
git checkout v131-freeze-20261013
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'setuptools>=68'
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

python -m matchgpr verify
python -m unittest discover -s tests -v
```

运行 `--no-build-isolation` 前环境需有 `setuptools>=68`，缺失时先安装它：`python -m pip install 'setuptools>=68'`。无需 GPU、PyTorch、ESM，也不需要在训练时下载任何模型。

验证环境为 Python 3.12.11、NumPy 2.4.3、SciPy 1.17.0，依赖版本已固定。不同 CPU/BLAS 可能引起 PCA 符号或优化浮点差异，不应承诺跨机器逐位一致。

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

标准 AF3 的坐标 CIF 文件**不足以接入此方案**。需要与原研究一致的最终 Pair/Single embedding readout，不能用坐标、PAE 行、ESM embedding 或任意其他网络层替代。你已有的 AF3 导出路径应能提供 `pair_embeddings [263,263,128]`、`single_embeddings [263,384]`；本仓库不提供 AF3 模型权重或推理服务。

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

选定 `d` 后，再用全部 **192** 训练标签重新拟合 PCA 和 GP。七个降维 block 按固定顺序拼接，再由原 GP 的 train-only 均值/标准差处理，使用单一 isotropic Matérn-5/2 kernel；无监督 feature fitting 或 target calibration 使用 query 行。GP 随机种子 canonicalization 也沿用 V83 原函数，没有新增超参数搜索。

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
FREEZE_MANIFEST.json  发布文件 SHA256（不包含自身和 Git 元数据）
```

历史 `scripts/` 含其他候选的函数定义，原因是 V131 的依赖闭包；这些不是本包的新候选集。**受支持入口仅为 `matchgpr` API/CLI**。不要直接运行历史 benchmark CLI：完整历史科研数据未打包，旧配置相对路径是原始审计记录，不是接入参数，也不能随意改旧锁去强行跑。

`provenance/freeze.json` 记录全部复制源与原确认输入哈希核验；原锁的 `confirmation_results_read:false` 是其历史预运行字段，原文件已标 `confirmation-complete` 并包含结果。此包保留原字节，不将那个字段解释为“本次仍未看过 V131”。封装没有读取后续封存确认结果。

工程验证通过 8 项测试，包括 synthetic backend parity、序列化往返、防覆盖、train192、inner 位点隔离、原始 ID 检查和 CLI 标签乱序对齐；同时验证了独立虚拟环境的 editable 安装和从仓库外导入。另固定使用**首个已完成确认 seed 636320** 的两拆分与历史预测做回归，没有新增探索或重新评分 outer fitness。验证结果见 `evidence/integration_verification.json` 和 `evidence/packaging_checks.json`。这不是重跑全部 40 个确认 fit，也不是新的性能证据。

Frozen tag：`v131-freeze-20261013`。Release 附带源码 ZIP 及独立 SHA256 文件。保留该 tag，后续修复使用新版本/tag，不覆盖本版。未替用户选择新的开源许可证；此版本按私有科研分发处理，外部分发需另行确认权利和 AF3/数据使用条款。

## 9. 常见接入问题

- **只有 PDB/CIF 或 PAE，能用吗？** 不能；缺少匹配的 Pair/Single embedding readout，不能用其他输入静默替代。
- **已有全场 Pair/Single，为什么不直接喂 GP？** V131 只使用固定读出的 row/column、Single site 和 WT 条件变换；全場展平是另一方案，不属于本冻结版本。
- **可用 320 条标签训练吗？** 这个冻结接口拒绝；只接受 192。更多标签需要另立科学协议和版本。
- **可直接用于另一蛋白或另一 assay 吗？** 不能将原确认结果外推。另一 assay 至少需要自己的192训练标签；另一蛋白还需要新 reference、锚点、WT basis 与验证，属于新方案。
- **为何 held_out_position 报错或没有有效 inner dimension？** 检查训练位点多样性、标签是否常量、行对齐和 finite 值；不允许通过回退 random split、删困难样本、查看 outer 标签来修复结果。
- **预测过程报 reference mismatch？** train/query 的 WT reference/contact 或精度不同。应追查来源，不要直接篡改 reference_hash。
- **模型 `.npz` 能分享吗？** 可包含恢复训练 fitness 的 target map 和训练表示，属于敏感科研资产；默认只保存在忽略的 `models/`，不随代码包上传。
- **如何接入现有服务？** 将 `load_model` 放在独立 CPU worker 启动阶段，先构建 query `FeatureSet`，调用 `predict` 返回 IDs/mean/std_proxy；无需在每个请求中训练。若服务已有 `matchevo` 或同名历史 modules，请隔离进程/虚拟环境。
