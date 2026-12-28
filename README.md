# MatchGPR

English | [简体中文](README.zh-CN.md)

MatchGPR predicts protein-variant fitness from AlphaFold 3 Pair and Single embeddings using a Matérn-5/2 Gaussian process. This release packages the frozen **V131** scheme, `pair_radial_plus_single_invariants_w4`, for **mature TEM-1**.

Run it on your own workstation, server, or cluster. Feature construction, training, and prediction use CPU only; AF3 inference is a separate upstream step. There are no dependencies on the original research cluster.

## Results

Independent confirmation used **192 training labels per split** and 20 seeds (`636320–636339`).

| Split | Mean fitness Spearman | Standard deviation across seeds |
| --- | ---: | ---: |
| Random mutation | 0.6068 | 0.0897 |
| Held-out position | 0.6028 | 0.0960 |

The two-split 0.70 target has not yet been reached. See [confirmation metrics](evidence/confirmation_results.csv) for per-seed results.

![V131 confirmation: actual versus predicted fitness](evidence/confirmation_scatter.png)

The plot shows one point per variant, averaging its outer-test predictions across seeds. Its aggregate correlation differs from the per-seed mean reported above.

## Install

Use **Python 3.12** in a separate environment. Dependencies are pinned to NumPy 2.4.3 and SciPy 1.17.0.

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

Keep the source directory in place after editable installation. On a cluster, make both the source and Python environment accessible to compute nodes.

### Offline installation

On an online machine matching the target OS, CPU architecture, and Python ABI, prepare a wheelhouse:

```bash
python3.12 -m pip download --only-binary=:all: \
  --dest wheelhouse 'setuptools>=68' wheel -r requirements.txt
```

Transfer the source release and wheelhouse to your cluster. In a Python 3.12 venv, install before submitting jobs:

```bash
python -m pip install --no-index --find-links /path/to/wheelhouse 'setuptools>=68' wheel
python -m pip install --no-index --find-links /path/to/wheelhouse -r requirements.txt
python -m pip install --no-index --no-deps --no-build-isolation -e .
```

## Prepare inputs

The frozen reference is mature TEM-1: **263 residues**, **128 Pair channels**, and **384 Single channels**. Use the bundled [reference sequence](matchgpr/assets/reference_mature.fasta) and a matching WT AF3 run.

Your AF3 deployment must export final Pair/Single embeddings and the WT mean contact-probability matrix. Standard CIF/PAE outputs alone do not contain these inputs. Export commands depend on your AF3 version; MatchGPR starts at the following NPZ contract.

| NPZ field | Shape | Content |
| --- | --- | --- |
| `sample_ids` | `[N]` strings | Unique IDs for alignment and output |
| `position_mature` | `[N]` integers | 1-based mutation positions |
| `pair_row_absolute` | `[N,263,128]` | Mutant Pair `[site,:,:]` |
| `pair_column_absolute` | `[N,263,128]` | Mutant Pair `[:,site,:]` |
| `pair_row_delta` | `[N,263,128]` | `(mutant Pair − WT Pair)[site,:,:]` |
| `pair_column_delta` | `[N,263,128]` | `(mutant Pair − WT Pair)[:,site,:]` |
| `af3_single_site_absolute` | `[N,384]` | Mutant Single `[site,:]` |
| `af3_single_site_delta` | `[N,384]` | `(mutant Single − WT Single)[site,:]` |
| `wt_contact_mean` | `[263,263]` | WT mean contact probabilities |

All arrays must be finite; contact probabilities lie in `[0,1]`. Keep the same WT reference, AF3 checkpoint, readout layer, and inference settings across training and query data. WT full tensors/contact data are supplied by the user; the release includes the reference FASTA and fixed channel basis.

For each variant, set `site = position_mature - 1`. Subtract float32 tensors before converting readouts to float16:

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
# Stack each field across variants; add IDs, positions, and WT contact.
```

For this sequence, full-reference positions 24–286 map to mature positions 1–263: `position_mature = position_full - 23`. The six fixed Ambler anchors 70/73/130/166/170/234 map to mature 45/48/105/141/145/209.

## Train and predict

Prepare training readouts with exactly **192 rows**, a query readout NPZ, and a label CSV with header `sample_id,fitness`. The CLI aligns labels by ID.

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

Choose `random_mutation` or `held_out_position` for inner validation. The example seed `12345` is for integration; fix outer splits and seeds separately for evaluation. Outputs require new paths, so a rerun does not overwrite existing results.

Prediction columns are `sample_id,position_mature,predicted_fitness,predictive_std_proxy`. Predictions are in training-mapped fitness units. The standard-deviation proxy is an inverse-mapped GP scale estimate, not a calibrated experimental interval.

### Python API

```python
import numpy as np
from matchgpr import from_npz, fit, load_model

train = from_npz("local_data/train_readouts.npz")
query = from_npz("local_data/query_readouts.npz")
y = np.load("local_data/y_train.npy", allow_pickle=False)  # 192 labels in train.ids order

model = fit(train, y, split_mode="held_out_position", seed=12345)
model.save("models/my_assay_v131")

model = load_model("models/my_assay_v131")
mean, std_proxy = model.predict(query, return_std=True)
```

To reuse features, call `features.save(path)`, `FeatureSet.load(path)`, and `features.subset(indices)`. Train/query features must share the same `reference_hash`. Models use pickle-free `model.npz` and `model.json` files.

## Run on a cluster

The [batch worker](examples/run_matchgpr.sh) runs featurization, training, and prediction with your prepared environment. Set absolute paths and put the three inputs above under `$MATCHGPR_RUN_ROOT/local_data/`:

```bash
export MATCHGPR_ROOT="$PWD"
export MATCHGPR_PYTHON="$MATCHGPR_ROOT/.venv/bin/python"
export MATCHGPR_RUN_ROOT="/path/to/my_run"
export MATCHGPR_SPLIT_MODE="held_out_position"
export MATCHGPR_SEED="12345"
bash "$MATCHGPR_ROOT/examples/run_matchgpr.sh"
```

For Slurm, save this as `matchgpr_cpu.sbatch` and submit from your run directory. Set partition, account, memory, and time to your platform's requirements and measured usage.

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

Submit with `sbatch --export=ALL matchgpr_cpu.sbatch`, adding your local resource flags. For PBS, LSF, or Kubernetes, invoke the same worker in an allocated CPU environment and pass the same variables. Prepare dependencies before submission. Size RAM using a small-batch measurement; query batches can be predicted separately with the same model.

## Method and reproducibility

Seven feature blocks are concatenated after train-only standardized PCA:

| Block | PCA dimension budget |
| --- | ---: |
| `wt_contact` | `20 × d` |
| `scatter_sequence` | `20 × d` |
| `role_sequence_delta_wt` | `20 × d` |
| `pair_crossgram_anchor_heat` | `20 × d` |
| `relative_fourier_absdelta_k16_c16` | `8 × d` |
| `relative_radial_invariants` | `4 × d` |
| `single_invariants` | `4 × d` |

Three independent inner one-third holdouts select `d ∈ {1,2}` by Spearman, with ties favoring the smaller dimension. Dimensions are capped by fold size and block width. The final model refits on all 192 labels with three GP optimization starts and a `rank_uniform` target transform. `w4` is a dimension budget, not a prediction weight.

For evaluation, fix outer splits/seeds before accessing fitness. Fit all preprocessing, GP parameters, and target mapping on training folds only; use outer-test labels only for final scoring. Report both split means and all registered seeds. The scheme uses Pair/Single features and frozen WT topology/anchors, not amino-acid identity or mutation text as prediction features.

This package is specific to the frozen TEM-1 reference and requires fitting on your own 192 labels; no pretrained checkpoint is included. Applying it to another protein requires a new reference and validation.

The [source manifest](FREEZE_MANIFEST.json), [original provenance](provenance/freeze.json), and [engineering checks](evidence/integration_verification.json) accompany each release. Thirteen tests cover API integration and worker plumbing. Regression against the first completed confirmation seed in both modes matched historical predictions within `3e-11`. Other-cluster deployment has not been live-tested; CPU/BLAS differences can affect floating-point results.

## Repository and releases

- `matchgpr/`: supported API/CLI and reference assets.
- `matchevo/`, `scripts/`: historical numerical dependency snapshots.
- `provenance/`, `evidence/`: configurations, hashes, metrics, and verification records.
- `examples/`, `tests/`: portable worker and tests.

Use the `matchgpr` entry points; historical benchmark scripts are retained for provenance. Raw AF3 tensors, fitness label files, trained models, and AF3 weights/databases are not distributed.

Current documentation tag: **`v131-freeze-20261013-docs2`**. Earlier tags/releases remain available, and the frozen numerical implementation is unchanged. Previous packaged releases include ZIPs and SHA256 sidecars; this documentation revision is available from its Git tag or GitHub source archive.

The repository is public. No open-source license has been selected; confirm applicable code/data and AF3 terms before redistribution or reuse.
