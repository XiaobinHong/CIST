# CIST

**Conditional Innovation in Spectral Multimodal Graphs — v4.0.0**

CIST learns what an auxiliary modality can correct after a reference modality has
used its own graph-spectral representation. The current implementation is
`CIST-conditional-innovation-v4`, for node classification on Movies, CDs,
Reddit-S and Arts.

## Method

1. Compute three fixed Bernstein graph-spectral windows for frozen text/image features.
2. Pretrain separate spectral projections and classification heads, then freeze them.
3. In each direction, a source-only `LayerNorm → Linear → GELU → Linear` adapter
   learns auxiliary features. A differentiable Q-orthogonal projection removes
   information in the reference space; an analytic readout fits the remaining innovation.
4. Support labels fit the analytic coefficients. Brier loss on a separate query
   subset backpropagates through the solve into the adapter. Outer calibration
   labels are excluded from these training steps.
5. Fit global convex OOF weights for five candidates: the base anchor, reference
   and full corrections for text, and reference and full corrections for images.

See [MODEL.md](MODEL.md) for equations, label roles and numerical conventions.

## Installation and data

Python >=3.10, PyTorch >=2.4, NumPy, SciPy and scikit-learn:

```bash
pip install -e .
# Only for loading the MAGB Reddit graph:
pip install -e '.[reddit]'
```

Movies, CDs and Arts use matched Graph-MLLM CLIP features in `data/DATASET/`:
`cliptext_feat.pt`, `clipimage_feat.pt`, `labels-w-missing.pt`,
`nc_edges-nodeid.pt`. Reddit-S uses MAGB data in `data_sources/magb/Reddit-S/`:
`RedditSGraph.pt`, `TextFeature/RedditS_roberta_base_100_mean.npy`, and
`ImageFeature/RedditS_openai_clip-vit-large-patch14.npy`.
Input fingerprints are checked against the packaged [frozen presets](cist/presets).
Datasets and trained weights are not distributed in this repository.

## Train and evaluate

The default entry point is v4. It can train reference networks from scratch and
then freeze them; no legacy source, result directory or checkpoint is required.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m unittest discover -s tests -v
python -m cist prepare --dataset Movies
python -m cist evaluate --dataset Movies --device cuda:0
python -m cist evaluate --dataset CDs --device cuda:1
python -m cist evaluate --dataset Reddit-S --device cuda:2
python -m cist evaluate --dataset Arts --device cuda:3
python -m cist summarize
```

Each evaluate command uses its shipped frozen configuration and runs
splits 61, 62, 63 × seeds 11, 22, 33. For one run, add
`--split-seed 61 --seeds 11`. Reference caches are keyed by data, network
configuration, partitions and seeds. `--reference-mode reuse --reference-dir DIR`
explicitly reuses saved references for one split/seed and fails if they are missing.

Set `--data-root`, `--cache-root`, `--reference-root` and `--output-root` as needed.
Use a new output root for a new experiment; existing completed runs are checked
for configuration/data identity before being skipped.

To repeat the declared adapter search (development split60, seed11, validation only):

```bash
python -m cist tune --dataset Movies --output-root results/development_v4
python -m cist evaluate --dataset Movies --output-root results/development_v4 \
  --config results/development_v4/tuning/Movies/selected.json
```

The search varies adapter width 32/64 and learning rate 0.001/0.003, with 30
updates. It retains the reference-network and function-regularization settings
in the dataset preset. Selection uses validation accuracy, then Brier, then NLL.

## Prediction and verification

```bash
python -m cist predict --dataset Movies \
  --run-dir results/conditional_innovation_v4/runs/Movies/split61_seed11
python -m cist audit --dataset Movies \
  --run-dir results/conditional_innovation_v4/runs/Movies/split61_seed11
```

Prediction loads the saved final reference networks, adapters and analytic
coefficients. It does not refit with labels. The audit replays all 16 branch
checkpoints, recomputes probabilities and metrics, verifies support/query/OOF
label separation, refits calibration, and verifies the archived training source.
The source snapshot used by an experiment remains immutable across releases.

## Measured results

Mean ± sample SD across three split means; each split averages three model seeds.

| Dataset | Accuracy (%) | Macro-F1 (%) | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|
| Movies | 55.26 ± 0.93 | 41.63 ± 0.82 | 0.5993 ± 0.0057 | 1.3618 ± 0.0137 |
| CDs | 59.60 ± 0.26 | 61.58 ± 0.27 | 0.5496 ± 0.0015 | 1.2296 ± 0.0042 |
| Reddit-S | 96.26 ± 0.21 | 91.57 ± 0.38 | 0.0735 ± 0.0024 | 0.1951 ± 0.0046 |
| Arts | 91.28 ± 0.18 | 92.08 ± 0.13 | 0.1366 ± 0.0030 | 0.3044 ± 0.0047 |

These 36 runs reused the exact frozen v2 reference networks for a paired
comparison. New adapters, conditional fits and calibration weights were trained.
They do not measure training time from scratch. Accuracy gains over v2 range
from 0.12 to 0.52 percentage points; Movies NLL slightly worsens.
[Full comparison and protocol](benchmarks/conditional_innovation_v4/RESULTS.md),
[per-run values](benchmarks/conditional_innovation_v4/all_runs.csv),
[summary](benchmarks/conditional_innovation_v4/summary.json), and
[audit summary](benchmarks/conditional_innovation_v4/audit_summary.json), and
[release validation](benchmarks/conditional_innovation_v4/release_validation.json) are included.

## Repository scope and history

`cist/` contains the v4 implementation and four packaged presets; `tests/` covers
its mathematical and release contracts; `scripts/` contains optional launchers;
`benchmarks/` holds lightweight measured evidence. Data, caches, model weights,
logs, manuscripts and local working archives are excluded from Git.

Legacy v1/v2, CDs semantic-boundary-v3, link-prediction and OpenMAG code have been
removed from the active tree. The earlier committed release remains at
[`archive/pre-v4-cleanup-20261010`](https://github.com/XiaobinHong/CIST/tree/archive/pre-v4-cleanup-20261010).
Local/server working-source backups and prior experiment records are retained
under `archive/pre_v4_cleanup_20261010/`. This release does not update the older manuscript.
