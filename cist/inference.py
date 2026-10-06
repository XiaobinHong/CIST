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
def predict_saved(run_dir, data_root, cache_root, dataset, device):
    run = Path(run_dir)
    record = json.loads((run / 'metrics.json').read_text())
    bands, labels, lap, meta = load_problem(data_root, cache_root, dataset, device)
    if record['sha256'] != meta['sha256']:
        raise ValueError('Prediction data fingerprint differs from fitted run')
    config = NetworkConfig(**record['network'])
    probabilities, deltas = [], []
    for half in range(2):
        checkpoints, features, base = [], [], []
        for target in range(2):
            checkpoint = torch.load(run / 'checkpoints' / f'final_half{half}_target{target}.pt',
                                    map_location=device, weights_only=True)
            model = SpectralPredictor(meta['input_dim'], meta['classes'], config).to(device)
            model.load_state_dict(checkpoint['network'])
            model.eval()
            p, feature = outputs(model, bands[target])
            features.append(feature.double())
            base.append(p.double())
            checkpoints.append(checkpoint)
        for target in range(2):
            ckpt = checkpoints[target]
            delta = features[target] @ ckpt['reference_coefficient'] + features[1 - target] @ ckpt['source_coefficient']
            deltas.append(delta - delta.mean(1, keepdim=True))
            probabilities.append(base[target])
    anchor = torch.stack(probabilities).mean(0)
    delta = torch.stack(deltas).mean(0)
    p = mixture(anchor, project_simplex(anchor + delta), record['alpha']).cpu().numpy()
    saved = np.load(run / 'test_predictions.npz')
    discrepancy = float(np.max(np.abs(p[saved['ids']] - saved['probabilities'])))
    if discrepancy > 1e-7:
        raise RuntimeError(f'Reloaded predictions differ: {discrepancy}')
    np.savez_compressed(run / 'all_node_predictions.npz', ids=np.arange(len(labels)), probabilities=p)
    emit('reloaded_prediction_verified', max_absolute_difference=discrepancy, nodes=len(labels))
