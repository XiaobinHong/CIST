import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
import torch


def candidate(base, delta):
    return (base.double() + delta.double()).clamp(0, 1)


def mix(base, proposed, alpha):
    return (1-alpha)*base + alpha*proposed


def metrics(probabilities, labels):
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if len(p) != len(y) or not np.isfinite(p).all() or p.min() < -1e-10 or p.max() > 1+1e-10:
        raise ValueError('Invalid binary probabilities')
    clipped = np.clip(p, 1e-6, 1-1e-6)
    predicted = (p >= .5).astype(np.int64)
    return {'accuracy': float(np.mean(predicted == y)),
            'f1': float(f1_score(y, predicted, zero_division=0)),
            'auroc': float(roc_auc_score(y, p)),
            'average_precision': float(average_precision_score(y, p)),
            'brier': float(np.mean((p-y)**2)),
            'nll': float(np.mean(-y*np.log(clipped)-(1-y)*np.log1p(-clipped)))}


def fit_alpha(base, proposed, labels, config):
    p = base.detach().double().cpu().numpy().reshape(-1)
    q = proposed.detach().double().cpu().numpy().reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    upper = 1 - config.rho_min
    delta = q-p
    if config.calibration_loss == 'brier':
        denominator = float(delta @ delta)
        alpha = 0.0 if denominator < 1e-30 else float(np.clip((delta @ (y-p))/denominator, 0, upper))
        def loss(a):
            return float(np.mean((p+a*delta-y)**2))
    else:
        def loss(a):
            pred = np.clip(p+a*delta, 1e-12, 1-1e-12)
            return float(np.mean(-y*np.log(pred)-(1-y)*np.log1p(-pred)))
        result = minimize_scalar(loss, bounds=(0,upper), method='bounded', options={'xatol': 1e-12})
        if not result.success:
            raise RuntimeError('Link scalar calibration failed')
        alpha = min((0.0, upper, float(result.x)), key=loss)
    zero, fitted = loss(0), loss(alpha)
    if fitted > zero + 1e-12:
        raise RuntimeError('Link calibration increased its fixed-candidate empirical loss')
    return alpha, {'loss': config.calibration_loss, 'alpha': alpha,
                   'anchor_loss': zero, 'calibrated_loss': fitted,
                   'upper_bound': upper, 'empirical_gain': zero-fitted}
