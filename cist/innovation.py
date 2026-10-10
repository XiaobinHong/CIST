"""Source-only nonlinear innovation learning for CIST v4.

The only neural parameters updated here belong to SpectralAdapter. The reference
basis is fixed; Q is positive definite because ridge penalizes functions, not
coefficients. A fixed-width full-rank innovation solve has an ordinary Cholesky
derivative. Rank loss is an error, never silently replaced by a coefficient ridge.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
import torch
from torch import nn
from .geometry import rank_basis, symmetric


VERSION = 'CIST-conditional-innovation-v4'
CANDIDATES = ['anchor', 'text_reference', 'text_full', 'image_reference', 'image_full']


@dataclass(frozen=True)
class AdapterConfig:
    hidden: int = 128
    width: int = 32
    lr: float = .001
    epochs: int = 30
    eval_every: int = 5
    weight_decay: float = .0001

    def __post_init__(self):
        if min(self.hidden, self.width, self.epochs, self.eval_every) < 1 or self.lr <= 0:
            raise ValueError('Invalid adapter configuration')


class SpectralAdapter(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(input_dim),
                                    nn.Linear(input_dim, config.hidden), nn.GELU(),
                                    nn.Linear(config.hidden, config.width))

    def forward(self, source):
        return self.layers(source)


class ConditionalGeometry:
    """A fixed reference subspace and support-label fit, in float64."""
    def __init__(self, reference, lap, ids, labels, probability, config):
        with torch.no_grad():
            self.lap, self.config = lap, config
            self.ids = torch.as_tensor(ids, device=reference.device, dtype=torch.long)
            if not len(ids) or len(np.unique(ids)) != len(ids):
                raise ValueError('Support IDs must be nonempty and unique')
            t = reference.detach().double()
            self.mask = torch.zeros((len(t), 1), device=t.device, dtype=t.dtype)
            self.mask[self.ids] = 1 / len(ids)
            self.whitening, self.rank_info = rank_basis(t.T @ t / len(t), config.rank_rtol)
            self.basis = t @ self.whitening
            self.qbasis = self.q(self.basis)
            self.factor = torch.linalg.cholesky(symmetric(self.basis.T @ self.qbasis))
            y = torch.as_tensor(labels[np.asarray(ids)], device=t.device, dtype=torch.long)
            self.residual = nn.functional.one_hot(y, probability.shape[1]).double() - probability[self.ids].double()
            self.residual -= self.residual.mean(1, keepdim=True)
            self.ref_a = torch.cholesky_solve(self.basis[self.ids].T @ self.residual / len(ids), self.factor)
            self.ref_a -= self.ref_a.mean(1, keepdim=True)
            self.ref = self.basis @ self.ref_a

    def q(self, x):
        value = self.config.ridge * x
        if self.config.beta:
            value = value + self.config.beta * torch.sparse.mm(self.lap, x)
        return value / len(x) + self.mask * x

    def solve(self, source, diagnose=False):
        s = source.double()
        projection = torch.cholesky_solve(self.qbasis.T @ s, self.factor)
        innovation = s - self.basis @ projection
        qinnovation = self.q(innovation)
        normal = symmetric(innovation.T @ qinnovation)
        # Detached invertible rescaling changes coordinates only. Differentiating
        # it is unnecessary: the solved prediction is invariant to that rescaling.
        scale = normal.diag().detach().clamp_min(1e-300).rsqrt()
        scaled = symmetric(scale[:, None] * normal * scale[None, :])
        with torch.no_grad():
            eig = torch.linalg.eigvalsh(scaled)
            ratio = float(eig[0] / eig[-1])
            if not np.isfinite(ratio) or ratio <= 1e-10:
                raise RuntimeError(f'Innovation rank loss: normalized eigenvalue ratio={ratio}')
        cross = innovation[self.ids].T @ self.residual / len(self.ids)
        factor = torch.linalg.cholesky(scaled)
        a = scale[:, None] * torch.cholesky_solve(scale[:, None] * cross, factor)
        a = a - a.mean(1, keepdim=True)
        z = innovation @ a
        info = {'innovation_min_eigenvalue_ratio': ratio}
        if diagnose:
            with torch.no_grad():
                error = float((normal @ a - cross).norm() / cross.norm().clamp_min(1e-16))
                orth = float((self.basis.T @ self.q(z)).norm() /
                             (self.qbasis.norm() * z.norm()).clamp_min(1e-16))
                gain = float((a * cross).sum() - .5 * (a * (normal @ a)).sum())
                norm = float(.5 * (z * self.q(z)).sum())
                info.update(normal_equation_relative_error=error,
                            reference_q_orthogonality_relative_error=orth,
                            conditional_objective_gain=gain,
                            gain_identity_absolute_error=abs(gain - norm),
                            reference_rank=self.rank_info)
                if error > 1e-7 or orth > 1e-8 or abs(gain - norm) > 1e-8 or gain < -1e-10:
                    raise RuntimeError(f'Conditional solve identity failure: {info}')
        return z, {'reference_coefficient': self.whitening @ self.ref_a,
                   'projection_coefficient': self.whitening @ projection,
                   'innovation_coefficient': a}, info


def fit_five_calibration(candidates, labels, rho_min=.03):
    """Exact active-face enumeration for a four-variable convex Brier QP.

    q0 is the anchor; four nonnegative incremental weights sum to <=1-rho.
    Every face (including the upper simplex face) is considered, even if
    duplicate candidates make the quadratic singular.
    """
    p = candidates.detach().double().cpu().numpy()
    if p.ndim != 3 or p.shape[0] != 5 or not 0 < rho_min < 1:
        raise ValueError('Expected five candidates and 0 < rho_min < 1')
    delta = p[1:] - p[0]
    residual = np.eye(p.shape[2])[np.asarray(labels)] - p[0]
    gram = np.einsum('inc,jnc->ij', delta, delta) / p.shape[1]
    cross = np.einsum('inc,nc->i', delta, residual) / p.shape[1]
    upper = 1 - rho_min
    choices = [np.zeros(4)]
    for count in range(1, 5):
        for active in combinations(range(4), count):
            idx = np.array(active)
            g, c = gram[np.ix_(idx, idx)], cross[idx]
            for boundary in (False, True):
                if boundary:
                    kkt = np.block([[g, np.ones((count, 1))], [np.ones((1, count)), np.zeros((1, 1))]])
                    value = np.linalg.lstsq(kkt, np.r_[c, upper], rcond=1e-12)[0][:count]
                else:
                    value = np.linalg.lstsq(g, c, rcond=1e-12)[0]
                if value.min() >= -1e-10 and value.sum() <= upper + 1e-10:
                    w = np.zeros(4)
                    w[idx] = np.maximum(value, 0)
                    if w.sum() > upper:
                        w *= upper / w.sum()
                    choices.append(w)
    def objective(w):
        return float(w @ gram @ w - 2 * w @ cross)
    best = min(objective(w) for w in choices)
    w = min((w for w in choices if objective(w) <= best + 1e-14), key=lambda w: (w.sum(), *w))
    gradient = 2 * (gram @ w - cross)
    gap = max(0., float(gradient @ w - min(0., upper * gradient.min())))
    if gap > 1e-7:
        raise RuntimeError(f'Calibration optimality gap: {gap}')
    anchor_loss = float(np.square(residual).sum(1).mean())
    return np.r_[1 - w.sum(), w].tolist(), {
        'loss': 'brier', 'anchor_loss': anchor_loss,
        'calibrated_loss': anchor_loss + objective(w),
        'empirical_gain': -objective(w), 'convex_first_order_gap': gap,
        'method': 'all simplex faces enumerated', 'rho_min': rho_min}


def mix_five(candidates, weights):
    w = torch.as_tensor(weights, device=candidates.device, dtype=candidates.dtype)
    return (w[:, None, None] * candidates).sum(0)
