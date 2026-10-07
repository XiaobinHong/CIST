"""Binary reporting adapters for the common v2 two-direction fusion."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
import torch
from .calibration import fit_calibration, mixture


def binary_distribution(probability):
    p = probability.double()
    return torch.stack((1-p, p), dim=-1)


def fit_weights(base, proposed, labels, config):
    return fit_calibration(base, proposed, labels, config)


def mix(base, proposed, weights):
    return mixture(base, proposed, weights)


def metrics(probabilities, labels):
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim == 2:
        if p.shape[1] != 2 or not np.allclose(p.sum(1), 1, atol=1e-10):
            raise ValueError('Expected binary distributions')
        p = p[:, 1]
    p = p.reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if len(p) != len(y) or not np.isfinite(p).all() or p.min() < -1e-10 or p.max() > 1+1e-10:
        raise ValueError('Invalid binary probabilities')
    clipped = np.clip(p, 1e-6, 1-1e-6)
    predicted = (p >= .5).astype(np.int64)
    return {'accuracy': float(np.mean(predicted == y)),
            'f1': float(f1_score(y, predicted, zero_division=0)),
            'auroc': float(roc_auc_score(y, p)),
            'average_precision': float(average_precision_score(y, p)),
            # Binary scalar Brier; common fusion optimizes twice this quantity.
            'brier': float(np.mean((p-y)**2)),
            'nll': float(np.mean(-y*np.log(clipped)-(1-y)*np.log1p(-clipped)))}
