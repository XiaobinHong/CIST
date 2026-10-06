"""Function-space residual fitting with a shared, rank-revealing geometry.

The eigendecomposition identifies the numerical column space for the analytic
solver; it does not reduce backbone features or perform PCA preprocessing.
References are projected into the common retained joint span before rank
revelation, so the numerical reference and joint spaces remain nested.
"""
from dataclasses import dataclass, field
import torch


def symmetric(x):
    return (x + x.T) / 2


def solve_spd(matrix, rhs):
    # No coefficient ridge or implicit diagonal jitter.
    factor = torch.linalg.cholesky(symmetric(matrix))
    return torch.cholesky_solve(rhs, factor)


def rank_basis(gram, rtol):
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric(gram))
    scale = float(eigenvalues[-1].clamp_min(0)) if len(eigenvalues) else 0.0
    cutoff = rtol * scale
    keep = eigenvalues > cutoff
    kept = eigenvalues[keep]
    basis = eigenvectors[:, keep] / kept.sqrt().unsqueeze(0)
    trace = float(eigenvalues.clamp_min(0).sum())
    info = {'rank': int(keep.sum()), 'columns': gram.shape[0], 'cutoff': cutoff,
            'largest_eigenvalue': scale,
            'smallest_retained_eigenvalue': float(kept[0]) if len(kept) else None,
            'discarded_covariance_trace_fraction':
                float(eigenvalues[~keep].clamp_min(0).sum()) / trace if trace else 0.0}
    return basis, info


@dataclass
class Geometry:
    """Label-free moments in canonical [text | image] column order."""
    fit_gram: torch.Tensor
    graph_gram: torch.Tensor
    total_gram: torch.Tensor
    width: int
    _cache: dict = field(default_factory=dict, repr=False)
    _last_curvature: tuple = field(default=None, repr=False)

    def prepare(self, rtol):
        if rtol in self._cache:
            return self._cache[rtol]
        whitening, rank_info = rank_basis(self.total_gram, rtol)
        fit = symmetric(whitening.T @ self.fit_gram @ whitening)
        graph = symmetric(whitening.T @ self.graph_gram @ whitening)
        references = []
        for target in range(2):
            sl = slice(target * self.width, (target + 1) * self.width)
            coordinates = whitening.T @ self.total_gram[:, sl]
            ref_white, ref_rank = rank_basis(coordinates.T @ coordinates, rtol)
            references.append((coordinates @ ref_white, ref_rank))
        result = (whitening, fit, graph, references, rank_info)
        self._cache[rtol] = result
        return result

    def curvature(self, config):
        key = (config.beta, config.ridge, config.rank_rtol)
        if self._last_curvature is not None and self._last_curvature[0] == key:
            return self._last_curvature[1]
        _, fit, graph, references, _ = self.prepare(config.rank_rtol)
        normal = symmetric(fit + config.beta * graph) + config.ridge * torch.eye(
            len(fit),dtype=fit.dtype,device=fit.device)
        factor = torch.linalg.cholesky(normal) if len(normal) else normal
        reference_factors = []
        for reference_basis,_ in references:
            ref_normal = symmetric(reference_basis.T @ normal @ reference_basis)
            reference_factors.append(torch.linalg.cholesky(ref_normal) if len(ref_normal) else ref_normal)
        value = (normal,factor,reference_factors)
        # Reuse between directions, but do not retain every tuning candidate.
        self._last_curvature = (key,value)
        return value


@dataclass
class Moments:
    geometry: Geometry
    cross: torch.Tensor
    residual_square: float
    target: int = 0

    @property
    def width(self):
        return self.geometry.width


@dataclass
class Solution:
    reference: torch.Tensor
    source: torch.Tensor
    reference_only: torch.Tensor  # Full coefficients in [reference | source] order.
    innovation: torch.Tensor
    diagnostics: dict


@torch.no_grad()
def make_geometry(features, lap, fit_ids):
    h = features.double()
    ids = torch.as_tensor(fit_ids, device=h.device)
    if not len(ids) or len(torch.unique(ids)) != len(ids):
        raise ValueError('Fit IDs must be nonempty and unique')
    if h.ndim != 2 or h.shape[1] % 2:
        raise ValueError('Expected equal-width reference/source feature blocks')
    fit = symmetric(h[ids].T @ h[ids] / len(ids))
    graph = symmetric(h.T @ torch.sparse.mm(lap, h) / len(h))
    total = symmetric(h.T @ h / len(h))
    return Geometry(fit, graph, total, h.shape[1] // 2)


@torch.no_grad()
def make_moments(features, lap, fit_ids, labels, base, target=0, geometry=None):
    """Labels outside fit_ids are not accessed; features use canonical order."""
    h = features.double()
    ids = torch.as_tensor(fit_ids, device=h.device)
    y = torch.as_tensor(labels[fit_ids], device=h.device, dtype=torch.long)
    residual = torch.nn.functional.one_hot(y, base.shape[1]).double() - base[ids].double()
    residual -= residual.mean(1, keepdim=True)
    geometry = make_geometry(h, lap, fit_ids) if geometry is None else geometry
    return Moments(geometry, h[ids].T @ residual / len(ids),
                   float(residual.square().sum() / (2 * len(ids))), target)


@torch.no_grad()
def fit_residual(moments, config):
    geometry = moments.geometry
    whitening, fit, graph, references, rank_info = geometry.prepare(config.rank_rtol)
    ref_basis, ref_rank = references[moments.target]
    rank = whitening.shape[1]
    normal,factor,reference_factors = geometry.curvature(config)
    cross = whitening.T @ moments.cross
    coefficient = torch.cholesky_solve(cross,factor) if rank else cross.clone()
    if ref_basis.shape[1]:
        ref_cross = ref_basis.T @ cross
        ref_coefficient = ref_basis @ torch.cholesky_solve(ref_cross,reference_factors[moments.target])
    else:
        ref_coefficient = torch.zeros_like(coefficient)
    coefficient -= coefficient.mean(1, keepdim=True)
    ref_coefficient -= ref_coefficient.mean(1, keepdim=True)
    innovation = coefficient - ref_coefficient
    joint_full = whitening @ coefficient
    reference_full = whitening @ ref_coefficient
    innovation_full = whitening @ innovation
    objective = lambda a: moments.residual_square + float(
        ((a * (normal @ a)).sum() / 2) - (cross * a).sum())
    ref_objective, joint_objective = objective(ref_coefficient), objective(coefficient)
    gain = ref_objective - joint_objective
    gain_norm = float((innovation * (normal @ innovation)).sum() / 2)
    discrepancy = float((normal @ coefficient - cross).norm() /
                        cross.norm().clamp_min(1e-16))
    full_normal = geometry.fit_gram + config.beta * geometry.graph_gram + config.ridge * geometry.total_gram
    original_error = float((full_normal @ joint_full - moments.cross).norm() /
                           moments.cross.norm().clamp_min(1e-16))
    ref_orthogonal = float((ref_basis.T @ normal @ innovation).norm() /
                          cross.norm().clamp_min(1e-16)) if ref_basis.shape[1] else 0.0
    diagnostics = {'normal_equation_relative_error': discrepancy,
                   'original_normal_equation_relative_error': original_error,
                   'conditional_objective_gain': gain,
                   'innovation_q_norm_squared_over_two': gain_norm,
                   'nested_gain_identity_absolute_error': abs(gain - gain_norm),
                   'reference_q_orthogonality_relative_error': ref_orthogonal,
                   'reference_only_objective': ref_objective,
                   'joint_objective': joint_objective,
                   'coefficient_class_sum_max': float(joint_full.sum(1).abs().max()) if len(joint_full) else 0.0,
                   'joint_numerical_space': rank_info,
                   'reference_numerical_space': ref_rank,
                   'rank_rtol': config.rank_rtol,
                   'reference_convention': 'project reference into the shared retained joint span',
                   'ridge_geometry': 'lambda ||Z||_F^2/(2N), no coefficient ridge or jitter'}
    if discrepancy > 1e-7 or ref_orthogonal > 1e-7 or gain < -1e-9 or abs(gain-gain_norm) > 1e-8:
        raise RuntimeError(f'Function-space numerical check failed: {diagnostics}')
    if moments.target:
        k = moments.width
        order = torch.cat((torch.arange(k, 2*k, device=cross.device), torch.arange(k, device=cross.device)))
        joint_full, reference_full, innovation_full = (v[order] for v in (joint_full, reference_full, innovation_full))
    return Solution(joint_full[:moments.width], joint_full[moments.width:],
                    reference_full, innovation_full, diagnostics)


@torch.no_grad()
def correction(reference, source, solution, ids=None):
    if ids is not None:
        index = torch.as_tensor(ids, device=reference.device)
        reference, source = reference[index], source[index]
    value = reference.double() @ solution.reference + source.double() @ solution.source
    return value - value.mean(1, keepdim=True)
