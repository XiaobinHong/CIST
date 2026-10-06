import numpy as np
from scipy.optimize import minimize_scalar
import torch


def project_simplex(values):
    ordered = values.sort(dim=1, descending=True).values
    # CUDA cumsum has no deterministic implementation in PyTorch 2.4.
    # Class counts are small, so a triangular product computes the same sums.
    triangle = torch.triu(torch.ones(values.shape[1], values.shape[1],
                                    device=values.device, dtype=values.dtype))
    cumsum = ordered @ triangle - 1
    ranks = torch.arange(1, values.shape[1] + 1, device=values.device, dtype=values.dtype)
    count = (ordered > cumsum / ranks).sum(1).clamp_min(1)
    theta = cumsum.gather(1, (count - 1).unsqueeze(1)) / count.unsqueeze(1)
    return (values - theta).clamp_min(0)


def mixture(base, proposed, alpha):
    return (1 - alpha) * base + alpha * proposed


def fit_calibration(base, proposed, labels, config):
    p, q = base.detach().double().cpu().numpy(), proposed.detach().double().cpu().numpy()
    labels = np.asarray(labels)
    upper = 1 - config.rho_min
    if config.calibration_loss == 'brier':
        residual, delta = np.eye(p.shape[1])[labels] - p, q - p
        denom = np.sum(delta * delta)
        alpha = 0.0 if denom <= 1e-30 else float(np.clip(np.sum(residual * delta) / denom, 0, upper))
        def loss(a):
            return float(np.mean(np.sum((p + a * delta - np.eye(p.shape[1])[labels]) ** 2, axis=1)))
    else:
        rows = np.arange(len(labels))
        pt, qt = p[rows, labels], q[rows, labels]
        def loss(a):
            return float(-np.log(np.maximum((1 - a) * pt + a * qt, 1e-300)).mean())
        result = minimize_scalar(loss, bounds=(0, upper), method='bounded',
                                 options={'xatol': 1e-12})
        if not result.success:
            raise RuntimeError('Scalar calibration failed')
        alpha = min((0.0, upper, float(result.x)), key=loss)
    zero, fitted = loss(0), loss(alpha)
    if fitted > zero + 1e-12:
        raise RuntimeError('Calibration increased its fixed-candidate empirical loss')
    return alpha, {'loss': config.calibration_loss, 'alpha': alpha,
                   'upper_bound': upper, 'anchor_loss': zero, 'calibrated_loss': fitted,
                   'empirical_gain': zero - fitted}


def metrics(probabilities, labels):
    p = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    classes = p.shape[1]
    if not np.isfinite(p).all() or p.min() < -1e-10 or not np.allclose(p.sum(1), 1, atol=1e-6):
        raise ValueError('Invalid probability matrix')
    predicted = p.argmax(1)
    f1 = []
    for c in range(classes):
        tp = ((predicted == c) & (labels == c)).sum()
        denominator = (predicted == c).sum() + (labels == c).sum()
        f1.append(2 * tp / denominator if denominator else 0.0)
    clipped = np.clip(p, 1e-6, 1)
    clipped /= clipped.sum(1, keepdims=True)
    return {'accuracy': float((predicted == labels).mean()), 'macro_f1': float(np.mean(f1)),
            'brier': float(np.mean(np.sum((p - np.eye(classes)[labels]) ** 2, axis=1))),
            'nll': float(-np.log(clipped[np.arange(len(labels)), labels]).mean())}
