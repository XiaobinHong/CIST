"""Euclidean probability projection and evaluation metrics."""
import numpy as np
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
