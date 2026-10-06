"""Load the four fitted branches and predict without reading labels for fitting."""
from pathlib import Path
import json
import numpy as np
import torch
from .config import NetworkConfig
from .network import SpectralPredictor, outputs
from .data import load_problem
from .calibration import mixture, project_simplex
from .pipeline import emit


@torch.no_grad()
def predict_from_checkpoints(run_dir, bands, input_dim, classes, device):
    """Pure inference from saved final networks and analytic coefficients."""
    run = Path(run_dir)
    record = json.loads((run / 'metrics.json').read_text())
    config = NetworkConfig(**record['network'])
    if record.get('model_version') != 'CIST-function-space-v2':
        raise ValueError('This loader requires a v2 node-classification checkpoint')
    probabilities, deltas = [[], []], [[], []]
    for half in range(2):
        checkpoints, features, base = [], [], []
        for target in range(2):
            checkpoint = torch.load(run / 'checkpoints' / f'final_half{half}_target{target}.pt',
                                    map_location=device, weights_only=True)
            model = SpectralPredictor(input_dim, classes, config).to(device)
            model.load_state_dict(checkpoint['network'])
            model.eval()
            p, feature = outputs(model, bands[target])
            features.append(feature.double())
            base.append(p.double())
            checkpoints.append(checkpoint)
        for target in range(2):
            ckpt = checkpoints[target]
            delta = features[target] @ ckpt['reference_coefficient'] + features[1 - target] @ ckpt['source_coefficient']
            deltas[target].append(delta - delta.mean(1, keepdim=True))
            probabilities[target].append(base[target])
    direction_base = torch.stack([torch.stack(value).mean(0) for value in probabilities])
    delta = torch.stack([torch.stack(value).mean(0) for value in deltas])
    anchor = direction_base.mean(0)
    proposed = torch.stack([project_simplex(direction_base[m] + delta[m]) for m in range(2)])
    p = mixture(anchor, proposed, record['weights']).cpu().numpy()
    return p


@torch.no_grad()
def predict_saved(run_dir, data_root, cache_root, dataset, device):
    run = Path(run_dir)
    record = json.loads((run / 'metrics.json').read_text())
    bands, labels, lap, meta = load_problem(data_root, cache_root, dataset, device)
    if record['sha256'] != meta['sha256']:
        raise ValueError('Prediction data fingerprint differs from fitted run')
    p = predict_from_checkpoints(run, bands, meta['input_dim'], meta['classes'], device)
    saved = np.load(run / 'test_predictions.npz')
    discrepancy = float(np.max(np.abs(p[saved['ids']] - saved['probabilities'])))
    if discrepancy > 1e-7:
        raise RuntimeError(f'Reloaded predictions differ: {discrepancy}')
    np.savez_compressed(run / 'all_node_predictions.npz', ids=np.arange(len(labels)), probabilities=p)
    emit('reloaded_prediction_verified', max_absolute_difference=discrepancy, nodes=len(labels))
