# CIST function-space link prediction

The active `cist.link_cli` evaluates the complete v2 conditional-innovation model
on undirected edge pairs. Historical v1 Reddit measurements are separate; their
solver must not be used to describe the current CDs experiments.

## Graph context and edge representation

We sample disjoint positive targets: 3,000 training, 2,000 validation and 1,000
test edges. Each split receives equally many distinct true nonedges. These counts
refer to **positive pairs**, giving 6,000/4,000/2,000 supervised records. All
6,000 positive targets are removed from the graph before constructing its
normalized Laplacian. Remaining edges supply fixed, label-free graph context.
The full graph is consulted only by the benchmark sampler to reject false
negatives. No sampled target edge is present in the propagation graph.

For each modality, the shared learned projection acts on the three degree-two
Bernstein node windows. An unordered pair uses the per-band absolute difference
and elementwise product of its projected endpoint features. The nonlinear
classifier contains LayerNorm, a GELU hidden layer, dropout and a binary head.
Raw projected pair coordinates before LayerNorm enter residual fitting. There
is no PCA preprocessing; both graph spectra and modality information are active.

## Conditional correction and fusion

Binary predictions are represented as two-class distributions `[1-p, p]`. The
generic v2 `residual.py` solves the joint full-Gram residual objective in the
function span of both modalities; the ridge penalizes the edge correction
function, rather than its arbitrary feature coefficients. Both reference
directions and rank-deficient nested reference projections are retained.

The residual sample domain is the fixed pool of candidate train, validation and
test pairs. Its unlabeled features enter the function norm; labels outside the
inner residual-fitting subset are never accessed by that solve. This is a
transductive pool of known candidate locations. A frozen correction can also be
evaluated on new pairs, as done for the hard-negative diagnostic.

The link extension uses `beta=0`, so residual curvature has identity geometry
over edge examples. It does not assume or construct a line graph. Graph
information still enters every prediction through the context-graph spectral
node windows. The function-space ridge and full cross-frequency/multimodal
covariance remain unchanged from v2 node classification.

Three outer folds fit calibration candidates without supervising their own
labels. Inside each fold, two halves exchange the backbone and residual-fitting
roles. Both directions average their two corrected functions and project onto
the probability simplex. A joint two-weight convex calibration mixes them with
the common four-branch probability anchor. One complete evaluation fits 16
single-modality networks. Validation controls early stopping and development
selection; frozen test labels are used only for reporting.

## Running and reporting

`bash scripts/run_cds_link.sh 1` prepares development split 60, screens six
backbones, tunes the best two with the complete residual/fusion model, and then
evaluates frozen splits 61–63 using model seeds 11, 22 and 33. No module ablations
are included. The selected configuration is recorded under
`results/cds_link_function_space_v2/tuning/CDs/selected.json`.

Metrics include Accuracy, F1, AUROC, Average Precision, binary scalar Brier and
NLL. The common two-class Brier calibration objective equals twice the reported
binary scalar Brier. Means and sample standard deviations are computed across
three split means, each averaging three model seeds. Hard-negative pairs share
an endpoint with the positive pair and match context-graph endpoint degrees;
they are frozen by graph-split seed across model seeds.

`scripts/audit_link_function_space_results.py` rebuilds every checkpoint's
features, verifies original normal equations and conditional-gain identities,
checks target masking and label isolation, reloads validation/test/hard-test
predictions, and checks the frozen hard-negative pool. `tests/test_link_v2.py`
additionally exercises trainable projections, unordered pairs, two-direction
calibration, saved models and the resolved `CDs -> CD` data-directory alias.

The positive-count convention and graph-context masking are explicit choices of
this implementation. Mario's reported count wording and negative sampling do
not establish an identical link protocol, so paper-reported Mario scores cannot
be treated as matched reproductions.
