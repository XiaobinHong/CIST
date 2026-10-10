# CIST v4 model and supervision

CIST-conditional-innovation-v4 uses two mirrored directions. Let m denote the
reference modality and s the auxiliary source modality.

## Representations and frozen references

Normalize the input feature rows and form three degree-2 Bernstein windows of
the normalized graph Laplacian L: F0=I−L+L²/4, F1=L−L²/2, F2=L²/4.
Their sum is I. A modality-specific linear projection shared across the three
windows gives H_m. An LN/MLP classifier produces P_m^0. Train these networks
before fitting innovations, then freeze both the features and probabilities.

## Conditional innovation learning

The trainable source adapter is

    S_theta = Linear_out(GELU(Linear_hidden(LayerNorm(H_s)))).

It receives only H_s. The hidden width is 128; the output width is 32 or 64.
The reference input H_m conditions the analytic projection, not the adapter.

For support nodes I, with selection mask M_I and n=|I|, use

    Q = M_I/n + (beta L + lambda I_N)/N.

Here I_N is the N×N identity. Q is applied by sparse matrix multiplication and
masking; it is never materialized densely. Lambda regularizes the correction
function over all nodes, not its coordinate coefficients.

Let B be a fixed numerically independent basis of H_m. Define

    C       = (B' Q B)^(-1) B' Q S_theta
    E       = S_theta − B C
    A_ref   = (B' Q B)^(-1) B_I' (Y_I − P_m^0[I]) / n
    A_innov = (E' Q E)^(-1) E_I' (Y_I − P_m^0[I]) / n
    Z_ref   = B A_ref
    Z_innov = E A_innov.

Q-orthogonality gives B' Q E=0. The original residual target Y−P is used in both
fits. The full score is P_m^0+Z_ref+Z_innov; fitting improvement in this regularized
support objective does not guarantee better query or test predictions.

For a disjoint query subset J, compute Brier loss on
`simplex(P_m^0[J]+Z_ref[J]+Z_innov[J])`. Backpropagation through the projection
and Cholesky solve updates only the adapter. Alternate two complementary
support/query partitions for 30 updates. Every 5 updates, refit coefficients on
the entire residual-training pool and use validation Brier to select the adapter
checkpoint. Refit final coefficients after selecting that checkpoint.

Reference basis construction uses float64 eigenanalysis with relative covariance
cutoff 1e-10. Innovation training uses a fixed-width full-column-rank solve, with
invertible detached diagonal coordinate scaling. A normalized eigenvalue ratio
at or below 1e-10 raises an error; no coefficient ridge or diagonal jitter is added.
This fixed-rank convention avoids differentiation through changing pseudoinverse ranks.

## Nested supervision

Three outer folds reserve calibration labels. Inside each fit pool, two swapped
halves separate reference-network training labels from residual-pool labels.
Only the residual pool is split into adapter support/query sets. For each outer
fold, its calibration labels are excluded from reference training, residual
fitting and adapter updates. Validation labels control early stopping and
configuration selection. Test labels only enter final evaluation. All graph
nodes and input features are available in this transductive setting.

After OOF calibration, repeat the two swapped halves on the complete training
partition. A run contains 16 reference networks and 16 adapters: 12 branch pairs
for outer folds and 4 for final prediction. Reference networks are trained or
loaded once, then frozen. Caches have data/configuration/partition/seed identities.

## Five-candidate calibration and inference

Average the two swapped halves' scores before projection. The candidates are:

- The average base probability (anchor).
- Text reference: simplex(P_t^0+Z_ref,t).
- Text full: simplex(P_t^0+Z_ref,t+Z_innov,t).
- Image reference: simplex(P_i^0+Z_ref,i).
- Image full: simplex(P_i^0+Z_ref,i+Z_innov,i).

Simplex denotes Euclidean projection onto the probability simplex, not softmax.
Fit global nonnegative weights summing to 1 on OOF Brier, with anchor weight at
least rho_min. Enumerate every face of the four-dimensional constrained simplex
and check its convex first-order gap. Weights are global, not node-wise gates.

The final checkpoint stores reference-network states, adapter states, reference
coefficients, conditional projection coefficients and innovation coefficients.
Together with the frozen calibration weights, these suffice for prediction from
spectral input features without labels or further fitting.

## Evidence boundaries

The shipped four dataset presets were selected on split 60 / seed 11. Frozen measured
runs use splits 61–63 × seeds 11/22/33 with the original reference checkpoints to
isolate changes to correction/calibration. The public entry point also supports
training those reference networks from scratch. Reported paired gains alone do
not isolate the adapter effect from the expanded candidate calibration; that
requires separate ablations. Older v3/CDs and OpenMAG protocols are not mixed
with these results.
