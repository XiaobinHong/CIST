# CIST

Conditional Innovation in Spectral Multimodal Graphs. The manuscript implementation is `CIST-function-space-v2`; the CDs development variant is `CIST-semantic-boundary-v3`.

CIST asks what the other modality can correct after a reference modality has used its own graph-spectral representation to repair prediction errors. Both text and image serve as the reference in separate branches.

## Model

- Three fixed, overlapping Bernstein graph windows expose smooth, intermediate, and contrasting responses. Each modality learns one linear map shared across the windows and a LayerNorm/GELU prediction head.
- One masked residual objective penalizes the graph variation and magnitude of the **correction function**, without a coefficient ridge. A reference-only fit and the joint fit define a Q-orthogonal conditional innovation.
- All frequency interactions remain in the joint system. Float64, a shared rank-revealing feature geometry, and Cholesky solves handle redundant coordinates. Numerical rank treatment is described in [MODEL.md](MODEL.md).
- Two directional corrected probability candidates are projected to the simplex and combined jointly with the original prediction. Out-of-fold Brier or NLL fitting estimates two nonnegative weights with an anchor mass constraint.
- Three outer folds and two swapped inner halves separate backbone, residual, and combination labels. Each complete evaluation trains 16 single-modality networks. Validation controls early stopping and configuration selection.

## Layout

```text
cist/          data, representation, residual solver, calibration, training, inference
configs/       validation search specifications
scripts/       server launch, result export, maintenance tools
tests/         solver invariance, label separation, calibration and saved inference
```

The Git repository contains source and configuration files. Datasets, checkpoints, predictions, logs, caches, manuscripts, and local research materials are excluded. The local manuscript lives in `manuscript/cvpr2026/`; editable figures live in `figures/`.

## Environment

Python >=3.10 with PyTorch, NumPy, SciPy, and scikit-learn. MAGB Reddit graph loading additionally requires DGL. See `pyproject.toml` for the core dependencies. The experiment server uses Python 3.11, PyTorch 2.4.0/CUDA12.1 and Tesla V100 GPUs.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m unittest discover -s tests -v
python -m cist prepare --dataset Movies
python -m cist tune --dataset Movies --seeds 11 --device cuda:0
python -m cist evaluate --dataset Movies --split-seed 61 --seeds 11 22 33 --device cuda:0
python -m cist summarize
python -m cist predict --dataset Movies --run-dir results/function_space_v2/runs/Movies/split61_seed11
```

Use `--data-root`, `--cache-root`, `--output-root`, and `--device` to set locations. Movies/Arts/CDs load Graph-MLLM CLIP features from `data/DATASET`; Reddit-S loads MAGB RoBERTa text and CLIP image features from `data_sources/magb/Reddit-S`. `scripts/run_dataset.sh DATASET GPU` is configured for `/data/CIST` on the experiment server.

## Evaluation

Development split 60 selects the complete-model configuration. The frozen evaluation uses generated 60/20/20 node partitions with split seeds 61, 62, 63 and model seeds 11, 22, 33. Results are averaged across the three split means. The six backbone candidates enter screening; the best two enter a 120-candidate residual/probability search. Accuracy is the selection metric, with Brier and NLL tie-breaks. Test labels do not enter selection. This study runs the complete model without module ablations.

Complete runs store model states, coefficients, partitions, OOF and test probabilities, training histories, and numerical diagnostics. `summarize` recomputes metrics from saved predictions and verifies label partitions. A run is considered finished only after all artifacts and `metrics.json` have been written.

## CDs node classification and link prediction

The upstream Graph-MLLM dataset is named `CD`; its verified files are bound to `data/CDs`. The 36,272 nodes, 844,878 unique undirected edges and 15 classes match Mario's reported statistics. File checksums and node order are verified against a pinned public release with `scripts/verify_cds_data.py`. This does not establish identity with Mario's unpublished task partitions or learned features.

On the experiment server, durable launchers run development selection and nine frozen evaluations per task:

```bash
python scripts/launch_cds.py node --gpus 0 2 3
python scripts/launch_cds.py link --gpus 1
```

The full v2 link extension uses unordered endpoint descriptors from all three graph spectral windows, the common function-space residual solver, both reference directions, and OOF joint convex fusion. Its edge sample geometry uses `beta=0`; graph information enters the node filters. All 6,000 sampled positive targets are removed from the context graph before filtering, including training and outer calibration targets. Training/validation/test have 3,000/2,000/1,000 positive pairs plus equal numbers of globally distinct true nonedges. See [LINK_MODEL.md](LINK_MODEL.md).

Node configurations are selected by validation accuracy, then Brier and NLL. Link configurations are selected by validation ROC-AUC, then AP and NLL. Split 60 is reserved for development; splits 61–63 and seeds 11/22/33 form the frozen evaluation. Model states, predictions and numerical audits stay in `results/cds_node_function_space_v2/` and `results/cds_link_function_space_v2/`, excluded from Git. The link launcher reuses an existing frozen selection when resuming.

## CDs semantic-graph development variant

`CIST-semantic-boundary-v3` is a separate node-classification development variant.
It retains learned text/image spectral projections, both conditional function
fits and OOF joint calibration. It adds a feature-defined symmetric graph,
five inner folds, a joint anchor, training-label boundary propagation, and
optional OOF probability calibration. `joint-innovation` proposals add only
the Q-orthogonal conditional increment to the joint anchor. Their raw and
propagated predictions can be combined with a log-opinion pool. This variant
does not replace the measured v2 link model.

All graph weights and neighbors use input features. Each outer calibration
fold is excluded from backbone fitting, residual fitting and label boundaries.
Development scripts score split60 validation only; a frozen source/configuration
manifest precedes the splits71–73 × seeds11/22/33 acceptance matrix.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/freeze_cds65.py --selected DEVELOPMENT_RUN/selected.json --root results/cds65_frozen
python scripts/launch_cds65_frozen.py --root results/cds65_frozen
python scripts/verify_cds65.py --root results/cds65_frozen --minimum-accuracy 0.65
```

The shipped manifest reproduces the selected configuration with a new result
directory. Place verified CDs inputs in `data/CDs` and run:

```bash
python scripts/reproduce_cds65.py --root results/cds65_reproduction --launch
# After all nine runs complete:
python scripts/verify_cds65.py --root results/cds65_reproduction --minimum-accuracy 0.65
```

The frozen CDs node evaluation reports **65.32 ± 0.44% Accuracy** and
**67.62 ± 0.33% Macro-F1**. The three split means are 65.72%, 65.39% and 64.85%;
the standard deviation is across these split means. Each split averages three
model seeds. All 180 backbones and residual coefficients were audited; reloaded
test probabilities matched exactly in all nine runs. The graph/features match
the pinned Graph-MLLM release, and this is not a same-protocol Mario comparison.

The verifier recomputes metrics, checks nested label partitions and analytic
identities, refits OOF calibration, and reloads every final checkpoint. Data,
development records, frozen predictions and checkpoints remain excluded from
Git. The acceptance script requires all nine completed runs; development scores
are not reported as held-out performance. Graph preparation reuses label-free
neighbor/cosine caches when present and computes them from features otherwise.
Prepare the original CDs feature cache with `python -m cist prepare --dataset CDs`
before running the semantic-graph scripts.

## Previous implementation

The Git tag `backup-graph-joint-v1-20261006` preserves the coordinate-regularized node model before the redesign. The original v1 link source is available in commit `d1df293` and the local/server link backups created on 2026-10-07. Existing Reddit v1 link results retain their original version identity; they are not measurements of the current `python -m cist.link_cli` v2 implementation.
