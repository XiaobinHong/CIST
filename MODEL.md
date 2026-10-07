# CIST function-space formulation

Version: `CIST-function-space-v2`. The canonical manuscript method is `manuscript/cvpr2026/method_graph.tex`; proofs are in `appendix_unified_theory.tex`.

## Task and graph representation

The same undirected graph and complete text/image features are available at prediction time. Labels are separated into training, validation, and test nodes. A modality is a reference only within one correction branch; CIST uses both directions.

Let L=I−D^(−1/2)AD^(−1/2), with deduplicated symmetric adjacency and self-loops. For each modality:

```
F0 = (I−L/2)^2
F1 = 2(L/2)(I−L/2)
F2 = (L/2)^2
Hm = concatenate(F0 Xm Wm, F1 Xm Wm, F2 Xm Wm)
p_m = softmax(MLP(LayerNorm(Hm)))
```

Wm is learned with the predictor and shared across bands. Width=256 and hidden=512 in the full experiments. The residual model reads the raw Hm. The windows sum to identity but are overlapping, nonorthogonal operators. Their energy is between 3/8 and 1 times the input energy. Frequency means variation across graph nodes.

## Conditional function value

For a residual-fitting set I (n nodes), mask M and reference prediction p_m, define R=Y−p_m on I and zero elsewhere. Let T=Hm, S=Hs and Z be an N×C correction in col[T,S]. Fit

```
J(Z) = ||M^(1/2)(R−Z)||²/(2n)
     + beta tr(Zᵀ L Z)/(2N) + ridge ||Z||²/(2N)
Q = M/n + (beta L + ridge I)/N
```

`ridge` is λ>0. This is a penalty on Z, not on its feature coefficients. The unique joint function Z_joint and reference-only function Z_ref yield innovation Z_innov=Z_joint−Z_ref. Projection uses the same Q geometry. In exact arithmetic,

```
Pi_T^Q = T (Tᵀ Q T)^† Tᵀ Q
E = (I−Pi_T^Q) S
Gamma = Eᵀ Q E
A = Gamma^† Eᵀ M R/n
Z_joint = Z_ref + E A
J(Z_ref)−J(Z_joint) = ||Z_innov||_Q²/2 >= 0
```

The correction functions, rather than arbitrary coefficients, are unique. Duplicating coordinates or an invertible coordinate change preserves their exact spaces and objective values. All off-diagonal frequency blocks are retained. Residualization can mix graph-frequency responses; a conditional innovation provided by one band is not claimed to remain supported only in that band.

## Numerical solve

`residual.py` computes full-label-free feature covariance HᵀH/N for H=[Ht,Hi] in float64. Its retained eigenspace defines B with (HB)ᵀ(HB)/N=I. The restricted SPD system is

```
[Bᵀ(fit_gram + beta graph_gram)B + ridge I] a = Bᵀ cross
coefficient = B a
```

The covariance cutoff is `rank_rtol * largest_eigenvalue` (default1e−10). This only resolves numerical rank in the residual solver. It does not preprocess the backbone with PCA or reduce its learned features. Both reference directions are projected into the common retained joint span before their own rank revelation, preserving nesting of the numerical spaces. A projected reference function can consequently have small auxiliary coordinates after truncation. Discarded covariance trace, ranks, original and restricted normal-equation errors, Q-orthogonality and gain identity errors are recorded. Exact coordinate invariance is a property of the mathematical formulation; arbitrary ill-conditioned transformations need not preserve a finite numerical cutoff.

The eig geometry is cached for residual tuning and shared by both directions. No coefficient penalty or diagonal jitter is inserted. Sparse L multiplies features; no N×N dense eigendecomposition is needed.

## Probability combination and label partitions

Each inner fit trains text/image predictors on one half and residual models on the other, then swaps the halves. For direction m, average its two p_m+Z_m functions and project the result onto the probability simplex to get q_m. Average the four original p_m predictions to get p0.

```
p = (1−w_t−w_i)p0 + w_t q_t + w_i q_i
w_t,w_i >= 0; w_t+w_i <= 1−rho
```

Three outer folds produce probabilities for training nodes without using their labels for the corresponding backbone or residual fit. Joint Brier combination uses the full 2×2 Gram of q_m−p0 and enumerates the triangle interior/edges. NLL uses constrained convex optimization with vertex/edge comparisons. The empirical no-increase comparison is for fixed OOF candidates and the selected calibration loss. It is not a guarantee for held-out accuracy, log loss under a Brier fit, or final refits.

Validation nodes govern backbone early stopping and complete-model selection. Test labels only evaluate frozen configurations. The graph and full node features enter transductive filters and function penalties. A final two-half fit creates four predictors, in addition to the twelve predictors for outer folds, for16 networks total. Saved inference reuses these states, analytic coefficients, and fitted weights.

## Scope

The node method is supervised multimodal classification with complete inputs, evaluated on Movies, Arts, Reddit-S and CDs without module ablations. Historical node estimators and Reddit v1 link experiments retain their version identities.

The current link extension applies the same conditional function-space estimator to binary edge examples. Unordered endpoint differences and products use all three context-graph spectral windows. Its residual sample geometry has beta=0, so graph structure acts through the node features without an assumed line graph. All sampled positive targets, including supervised training pairs, are removed before spectral filtering. The unlabeled train/validation/test pair descriptors form the fixed transductive function-regularization domain; their held-out labels never enter residual fitting. See [LINK_MODEL.md](LINK_MODEL.md) for the full task and metric conventions.
