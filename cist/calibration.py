import numpy as np
from scipy.optimize import minimize, brentq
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


def mixture(base, proposed, weights):
    """Two direction candidates: proposed has shape [2, nodes, classes]."""
    w = torch.as_tensor(weights, dtype=base.dtype, device=base.device)
    if proposed.shape != (2, *base.shape) or w.shape != (2,):
        raise ValueError('Expected exactly two direction candidates and weights')
    return (1 - w.sum()) * base + (w[:, None, None] * proposed).sum(0)


def fit_calibration(base, proposed, labels, config):
    p, q = base.detach().double().cpu().numpy(), proposed.detach().double().cpu().numpy()
    labels = np.asarray(labels)
    if q.shape != (2, *p.shape):
        raise ValueError('Expected two direction candidates')
    upper = 1 - config.rho_min
    delta = q - p[None]
    candidates = [np.array([0., 0.]), np.array([upper, 0.]), np.array([0., upper])]
    edges = [(np.array([0., 0.]), np.array([upper, 0.])),
             (np.array([0., 0.]), np.array([0., upper])),
             (np.array([0., upper]), np.array([upper, -upper]))]
    gram = np.einsum('inc,jnc->ij', delta, delta) / len(p)
    if config.calibration_loss == 'brier':
        residual = np.eye(p.shape[1])[labels] - p
        cross = np.einsum('inc,nc->i', delta, residual) / len(p)
        interior = np.linalg.lstsq(gram, cross, rcond=1e-12)[0]
        if interior.min() >= -1e-12 and interior.sum() <= upper + 1e-12:
            candidates.append(np.maximum(interior, 0))
        for origin, direction in edges:
            denom = float(direction @ gram @ direction)
            t = 0.0 if denom <= 1e-30 else float(np.clip(
                direction @ (cross - gram @ origin) / denom, 0, 1))
            candidates.append(origin + t * direction)
        def loss(w):
            error = np.einsum('i,inc->nc', w, delta) - residual
            return float(np.mean(np.sum(error * error, axis=1)))
        def gradient(w):
            return 2*(gram@w-cross)
        solver_status = 'active sets enumerated'
    else:
        rows = np.arange(len(labels))
        pt, dt = p[rows, labels], delta[:, rows, labels]
        def loss(w):
            return float(-np.log(np.maximum(pt + w @ dt, 1e-300)).mean())
        def gradient(w):
            return -(dt / np.maximum(pt + w @ dt, 1e-300)).mean(1)
        for origin, direction in edges:
            derivative = lambda t: float(gradient(origin + t*direction)@direction)
            left,right = derivative(0.),derivative(1.)
            t = 0. if left >= 0 else 1. if right <= 0 else brentq(
                derivative,0.,1.,xtol=1e-14,rtol=1e-14)
            candidates.append(origin+t*direction)
        result = minimize(loss, np.array([upper/3, upper/3]), jac=gradient,
                          method='SLSQP', bounds=((0, upper), (0, upper)),
                          constraints=[{'type': 'ineq', 'fun': lambda w: upper-w.sum(),
                                        'jac': lambda w: -np.ones(2)}],
                          options={'ftol': 1e-14, 'maxiter': 300})
        solver_status = str(result.message)
        if result.success and result.x.min() >= -1e-9 and result.x.sum() <= upper+1e-9:
            value = np.maximum(result.x, 0)
            if value.sum() > upper:
                value *= upper/value.sum()
            # Newton refinement checks the actual first-order conditions rather
            # than relying only on SLSQP's objective stopping tolerance.
            if value.min()>1e-9 and upper-value.sum()>1e-9:
                for _ in range(20):
                    prob=np.maximum(pt+value@dt,1e-300)
                    grad=gradient(value)
                    hessian=np.einsum('in,jn,n->ij',dt,dt,1/prob**2)/len(pt)
                    step=-np.linalg.lstsq(hessian,grad,rcond=1e-14)[0]
                    if np.linalg.norm(grad,np.inf)<1e-10:
                        break
                    fraction=1.
                    for i in range(2):
                        if step[i]<0:
                            fraction=min(fraction,.99*value[i]/-step[i])
                    if step.sum()>0:
                        fraction=min(fraction,.99*(upper-value.sum())/step.sum())
                    while fraction>1e-12 and loss(value+fraction*step)>loss(value)+1e-4*fraction*(grad@step):
                        fraction*=.5
                    value=value+fraction*step
            candidates.append(value)
    # Vertices and edges are checked explicitly, including degenerate candidates.
    best_loss = min(loss(w) for w in candidates)
    tied = [w for w in candidates if loss(w) <= best_loss + 1e-14]
    weights = min(tied, key=lambda w: (w.sum(), w[0], w[1]))
    grad = gradient(weights)
    vertices = np.array([[0.,0.],[upper,0.],[0.,upper]])
    optimality_gap = max(0.,float(grad@weights - np.min(vertices@grad)))
    if optimality_gap > 1e-7:
        raise RuntimeError(f'Calibration first-order optimality check failed: gap={optimality_gap}, {solver_status}')
    zero, fitted = loss(np.zeros(2)), loss(weights)
    if fitted > zero + 1e-12:
        raise RuntimeError('Calibration increased its fixed-candidate empirical loss')
    return weights.tolist(), {'loss': config.calibration_loss, 'weights': weights.tolist(),
                   'upper_bound': upper, 'anchor_loss': zero, 'calibrated_loss': fitted,
                   'empirical_gain': zero - fitted,
                   'direction_delta_gram': gram.tolist(),
                   'convex_first_order_gap': optimality_gap,
                   'optimality_tolerance': 1e-7, 'solver_status': solver_status,
                   'method': 'exact triangle active-set enumeration' if config.calibration_loss == 'brier'
                             else 'convex SLSQP with all triangle edges and vertices checked'}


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
