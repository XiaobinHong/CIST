"""Exact joint graph ridge fit with a Schur conditional decomposition."""
from dataclasses import dataclass
import torch


def symmetric(x):
    return (x + x.T) / 2


def solve_spd(matrix, rhs):
    # Float64 moments keep the Schur subtraction stable. No implicit jitter.
    factor = torch.linalg.cholesky(symmetric(matrix))
    return torch.cholesky_solve(rhs, factor)


@dataclass
class Moments:
    fit_gram: torch.Tensor
    graph_gram: torch.Tensor
    cross: torch.Tensor
    residual_square: float
    width: int


@dataclass
class Solution:
    reference: torch.Tensor
    source: torch.Tensor
    reference_only: torch.Tensor
    conditioning: torch.Tensor
    conditional_cross: torch.Tensor
    conditional_gram: torch.Tensor
    diagnostics: dict


@torch.no_grad()
def make_moments(features, lap, fit_ids, labels, base):
    """Input feature order is [reference | source]; labels outside fit_ids unused."""
    h = features.double()
    ids = torch.as_tensor(fit_ids, device=h.device)
    residual = torch.nn.functional.one_hot(torch.as_tensor(labels[fit_ids], device=h.device),
                                           base.shape[1]).double() - base[ids].double()
    residual -= residual.mean(1, keepdim=True)
    fit = symmetric(h[ids].T @ h[ids] / len(fit_ids))
    graph = symmetric(h.T @ torch.sparse.mm(lap, h) / len(h))
    cross = h[ids].T @ residual / len(fit_ids)
    return Moments(fit, graph, cross, float(residual.square().sum() / (2 * len(ids))),
                   h.shape[1] // 2)


@torch.no_grad()
def fit_residual(moments, config, compute_band_gains=False):
    k = moments.width
    geometry = moments.fit_gram + config.beta * moments.graph_gram
    identity = torch.eye(k, dtype=geometry.dtype, device=geometry.device)
    ct = geometry[:k, :k] + config.eta * identity
    cs = geometry[k:, k:] + config.mu * identity
    ts = geometry[:k, k:]
    kt, ks = moments.cross[:k], moments.cross[k:]
    packed = solve_spd(ct, torch.cat((kt, ts), dim=1))
    b0, d = packed[:, :kt.shape[1]], packed[:, kt.shape[1]:]
    gram = symmetric(cs - ts.T @ d)
    cross = ks - ts.T @ b0
    if cross.shape[1] > 1:
        cross -= cross.mean(1, keepdim=True)
    a = solve_spd(gram, cross)
    b = b0 - d @ a
    if a.shape[1] > 1:
        a -= a.mean(1, keepdim=True)
        b -= b.mean(1, keepdim=True)
    coefficients = torch.cat((b, a))
    normal = geometry.clone()
    normal[:k, :k] += config.eta * identity
    normal[k:, k:] += config.mu * identity
    discrepancy = float((normal @ coefficients - moments.cross).norm() /
                        moments.cross.norm().clamp_min(1e-16))
    gain = float((cross * a).sum() / 2)
    diagnostics = {'normal_equation_relative_error': discrepancy,
                   'conditional_objective_gain': gain,
                   'reference_only_objective': moments.residual_square - float((kt * b0).sum() / 2),
                   'joint_objective': moments.residual_square - float((moments.cross * coefficients).sum() / 2),
                   'coefficient_class_sum_max': float(coefficients.sum(1).abs().max())}
    if discrepancy > 1e-7 or gain < -1e-9:
        raise RuntimeError(f'Joint solver numerical check failed: {diagnostics}')
    if compute_band_gains:
        # Refit restricted algebraic objectives, without retraining representations.
        full_gain = float((moments.cross * coefficients).sum() / 2)
        gains = []
        for band in range(3):
            keep = torch.ones(2 * k, dtype=torch.bool, device=normal.device)
            keep[k + band * (k // 3): k + (band + 1) * (k // 3)] = False
            reduced_cross = moments.cross[keep]
            reduced = solve_spd(normal[keep][:, keep], reduced_cross)
            gains.append(full_gain - float((reduced_cross * reduced).sum() / 2))
        diagnostics['source_band_conditional_gains'] = gains
    return Solution(b, a, b0, d, cross, gram, diagnostics)


@torch.no_grad()
def correction(reference, source, solution, ids=None):
    if ids is not None:
        index = torch.as_tensor(ids, device=reference.device)
        reference, source = reference[index], source[index]
    value = reference.double() @ solution.reference + source.double() @ solution.source
    if value.shape[1] > 1:
        value -= value.mean(1, keepdim=True)
    return value
