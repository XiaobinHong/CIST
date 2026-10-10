"""Rank-revealing coordinates for fixed reference spaces."""
import torch


def symmetric(x):
    return (x + x.T) / 2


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
