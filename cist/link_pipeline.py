"""Complete function-space CIST for target-masked undirected links.

The sample domain is the fixed set of supervised edge pairs; beta=0 keeps its
residual geometry as identity. Graph information enters all three Bernstein
node windows, formed only from label-free context edges. Class-sum-zero
residual fitting, both reference directions and fixed-candidate outer fusion
use the same implementation as node classification.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold
import torch
from .link_network import SpectralLinkPredictor, train_link, link_outputs
from .link_calibration import binary_distribution, fit_weights, mix, metrics
from .link_data import hard_test_pairs, load_link_raw
from .residual import Geometry, Moments, Solution, make_moments, fit_residual, correction, symmetric
from .calibration import project_simplex
from .pipeline import audit_partition, emit, write_json


MODEL_VERSION = 'CIST-link-function-space-v2'


@dataclass
class LinkBranch:
    target: int
    half: int
    base: torch.Tensor
    reference: torch.Tensor
    source: torch.Tensor
    moments: Moments
    state: dict
    network_info: dict
    base_ids: np.ndarray
    residual_ids: np.ndarray


def record_indices(split):
    start = 0
    result = {}
    for name in ('train', 'val', 'test'):
        result[name] = np.arange(start, start + len(split[name]))
        start += len(split[name])
    return result


def fit_branches(bands, records, train_ids, val_ids, config, seed, forbidden=()):
    branches = []
    splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    labels = records[:, 2]
    for half, (bp, rp) in enumerate(splitter.split(train_ids, labels[train_ids])):
        base_ids, residual_ids = train_ids[bp], train_ids[rp]
        audit_partition(train_ids, base_ids, residual_ids, forbidden)
        probabilities, features, states, infos = [], [], [], []
        for target in range(2):
            model, info = train_link(bands[target], records, base_ids, val_ids, config,
                                     seed + half*17 + target*101)
            p, x = link_outputs(model, bands[target], records)
            probabilities.append(binary_distribution(p))
            features.append(x)
            states.append({key: value.cpu().clone() for key, value in model.state_dict().items()})
            infos.append(info)
            emit('link_network_fit', target=target, half=half, seed=seed,
                 best_epoch=info['best_epoch'], seconds=round(info['training_seconds'], 2))
            del model
        h = torch.cat(features, dim=1).double()
        ids = torch.as_tensor(residual_ids, device=h.device)
        fit_gram = symmetric(h[ids].T @ h[ids] / len(ids))
        total_gram = symmetric(h.T @ h / len(h))
        geometry = Geometry(fit_gram, torch.zeros_like(fit_gram), total_gram,
                            features[0].shape[1])
        for target in range(2):
            moments = make_moments(h, None, residual_ids, labels, probabilities[target],
                                   target=target, geometry=geometry)
            branches.append(LinkBranch(target, half, probabilities[target], features[target],
                                       features[1-target], moments, states[target], infos[target],
                                       base_ids, residual_ids))
    return branches


def fit_outer(bands, records, train_ids, val_ids, config, seed):
    folds = []
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed+20261001)
    for fold, (fp, cp) in enumerate(splitter.split(train_ids, records[train_ids, 2])):
        cal_ids = train_ids[cp]
        branches = fit_branches(bands, records, train_ids[fp], val_ids, config,
                                seed+fold*1009, forbidden=cal_ids)
        folds.append((cp, cal_ids, branches))
        emit('link_outer_fold_fit', fold=fold, calibration_pairs=len(cal_ids))
    return folds


def solutions(branches, config):
    if config.beta != 0:
        raise ValueError('Link residual domain uses identity geometry: beta must be zero')
    return [fit_residual(branch.moments, config) for branch in branches]


@torch.no_grad()
def components(branches, fitted, ids):
    if len(branches) != 4:
        raise ValueError('Expected four link branches')
    index = torch.as_tensor(ids, device=branches[0].base.device)
    direction_base, direction_delta = [], []
    for target in range(2):
        selected = [(b, s) for b, s in zip(branches, fitted) if b.target == target]
        if len(selected) != 2:
            raise ValueError('Expected two swapped halves per reference modality')
        direction_base.append(torch.stack([b.base[index] for b, _ in selected]).mean(0))
        direction_delta.append(torch.stack([correction(b.reference, b.source, s, ids)
                                           for b, s in selected]).mean(0))
    p, delta = torch.stack(direction_base), torch.stack(direction_delta)
    proposed = torch.stack([project_simplex(p[m]+delta[m]) for m in range(2)])
    return p.mean(0), proposed, delta


def oof_components(folds, train_count, config):
    device = folds[0][2][0].base.device
    base = torch.empty(train_count, 2, dtype=torch.float64, device=device)
    proposed = torch.empty(2, train_count, 2, dtype=base.dtype, device=device)
    delta = torch.empty_like(proposed)
    visited = np.zeros(train_count, dtype=bool)
    for positions, ids, branches in folds:
        if visited[positions].any():
            raise ValueError('Repeated outer calibration pair')
        base[positions], proposed[:, positions], delta[:, positions] = components(
            branches, solutions(branches, config), ids)
        visited[positions] = True
    if not visited.all():
        raise ValueError('Uncovered outer calibration pair')
    return base, proposed, delta


def save_branches(directory, branches, fitted, prefix):
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    summaries = []
    for branch, solution in zip(branches, fitted):
        stem = f'{prefix}_half{branch.half}_target{branch.target}'
        torch.save({'network': branch.state,
                    'reference_coefficient': solution.reference.cpu(),
                    'source_coefficient': solution.source.cpu(),
                    'reference_only_coefficient': solution.reference_only.cpu(),
                    'innovation_coefficient': solution.innovation.cpu(),
                    'model_version': MODEL_VERSION}, destination / f'{stem}.pt')
        np.savez_compressed(destination / f'{stem}_ids.npz', base=branch.base_ids,
                            residual=branch.residual_ids)
        summaries.append({'target': branch.target, 'half': branch.half,
                          'base_pairs': len(branch.base_ids), 'residual_pairs': len(branch.residual_ids),
                          'network': branch.network_info, 'residual': solution.diagnostics})
    write_json(destination / f'{prefix}_audit.json', summaries)
    return summaries


@torch.no_grad()
def predict_new_pairs(bands, records, branches, fitted, config):
    """Same final candidate functions evaluated on new, label-free edge pairs."""
    outputs = {}
    for branch in branches:
        model = SpectralLinkPredictor(bands[branch.target].shape[-1], config).to(bands[0].device)
        model.load_state_dict(branch.state)
        model.eval()
        p, feature = link_outputs(model, bands[branch.target], records)
        outputs[(branch.half, branch.target)] = (binary_distribution(p), feature)
    direction_base, direction_delta = [], []
    for target in range(2):
        bases, deltas = [], []
        for branch, solution in zip(branches, fitted):
            if branch.target != target:
                continue
            base, reference = outputs[(branch.half, target)]
            _, source = outputs[(branch.half, 1-target)]
            bases.append(base)
            deltas.append(correction(reference, source, solution))
        direction_base.append(torch.stack(bases).mean(0))
        direction_delta.append(torch.stack(deltas).mean(0))
    p, delta = torch.stack(direction_base), torch.stack(direction_delta)
    proposed = torch.stack([project_simplex(p[m]+delta[m]) for m in range(2)])
    return p.mean(0), proposed, delta


@torch.no_grad()
def reload_predict(bands, records, config, checkpoint_dir, weights, prefix='final'):
    """Reproduce final predictions from saved model+function coefficients."""
    branches, fitted = [], []
    for half in range(2):
        for target in range(2):
            state = torch.load(Path(checkpoint_dir) / f'{prefix}_half{half}_target{target}.pt',
                               map_location=bands[0].device, weights_only=True)
            if state['model_version'] != MODEL_VERSION:
                raise ValueError('Checkpoint is not a v2 link model')
            branches.append(LinkBranch(target, half, None, None, None, None,
                                       state['network'], {}, np.array([]), np.array([])))
            fitted.append(Solution(state['reference_coefficient'], state['source_coefficient'],
                                   state['reference_only_coefficient'], state['innovation_coefficient'], {}))
    base, proposed, _ = predict_new_pairs(bands, records, branches, fitted, config)
    return mix(base, proposed, weights)


def evaluate_run(problem, seed, network, residual, run, provenance):
    bands, split, meta = problem
    run = Path(run)
    if (run / 'metrics.json').exists():
        old = json.loads((run / 'metrics.json').read_text())
        if old['network'] != asdict(network) or old['residual'] != asdict(residual) or old['model_version'] != MODEL_VERSION:
            raise ValueError('Existing link run uses a different frozen configuration or model')
        emit('skip_completed_link_run', run=str(run))
        return old
    run.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    records = np.concatenate((split['train'], split['val'], split['test']))
    indices = record_indices(split)
    train_ids, val_ids = indices['train'], indices['val']
    folds = fit_outer(bands, records, train_ids, val_ids, network, seed)
    ob, op, od = oof_components(folds, len(train_ids), residual)
    weights, calibration = fit_weights(ob, op, records[train_ids, 2], residual)
    final = fit_branches(bands, records, train_ids, val_ids, network, seed+7001)
    fitted = solutions(final, residual)
    result = {**meta, **provenance, 'run_seed': seed, 'network': asdict(network),
              'residual': asdict(residual), 'weights': weights, 'calibration': calibration,
              'model_version': MODEL_VERSION, 'train_pairs': len(train_ids),
              'val_pairs': len(val_ids), 'test_pairs': len(indices['test']),
              'negative_sampling': 'uniform true nonedges, balanced, globally distinct',
              'residual_graph_penalty': 'beta=0 on edge-sample domain; graph spectral inputs remain active'}
    for name, ids in (('validation', val_ids), ('test', indices['test'])):
        base, proposed, delta = components(final, fitted, ids)
        probabilities = mix(base, proposed, weights).cpu().numpy()
        values = records[ids]
        result[name] = metrics(probabilities, values[:, 2])
        result['anchor_'+name] = metrics(base.cpu().numpy(), values[:, 2])
        np.savez_compressed(run / f'{name}_predictions.npz', pairs=values[:, :2],
                            labels=values[:, 2], probabilities=probabilities,
                            base=base.cpu().numpy(), proposed=proposed.cpu().numpy(),
                            delta=delta.cpu().numpy())
    # Dataset aliases may be symlinks (CDs -> raw directory CD). Reload the
    # actual fingerprinted directory, not a guessed dataset-name sibling.
    raw_path = Path(meta['data_path'])
    _, _, _, full_edges, _, _ = load_link_raw(raw_path.parent, raw_path.name)
    hard, hard_stats = hard_test_pairs(split, full_edges, meta['nodes'], meta['seed']+3000)
    hb, hp, hd = predict_new_pairs(bands, hard, final, fitted, network)
    hard_prob = mix(hb, hp, weights).cpu().numpy()
    result['hard_test'] = metrics(hard_prob, hard[:, 2])
    result['hard_test_pairs'] = len(hard)
    result['hard_negative_protocol'] = hard_stats
    result['anchor_hard_test'] = metrics(hb.cpu().numpy(), hard[:, 2])
    np.savez_compressed(run / 'hard_test_predictions.npz', pairs=hard[:, :2], labels=hard[:, 2],
                        probabilities=hard_prob, base=hb.cpu().numpy(),
                        proposed=hp.cpu().numpy(), delta=hd.cpu().numpy())
    result['branches'] = save_branches(run / 'checkpoints', final, fitted, 'final')
    for fold, (_, _, branches) in enumerate(folds):
        save_branches(run / 'checkpoints', branches, solutions(branches, residual), f'outer{fold}')
    np.savez_compressed(run / 'outer_folds.npz',
                        **{f'cal_{f}': ids for f, (_, ids, _) in enumerate(folds)},
                        **{f'fit_{f}': np.setdiff1d(train_ids, ids) for f, (_, ids, _) in enumerate(folds)})
    np.savez_compressed(run / 'oof_predictions.npz', ids=train_ids, labels=records[train_ids, 2],
                        base=ob.cpu().numpy(), proposed=op.cpu().numpy(),
                        probabilities=mix(ob, op, weights).cpu().numpy(), delta=od.cpu().numpy())
    np.savez_compressed(run / 'split.npz', **split)
    result['fit_seconds'] = time.perf_counter()-started
    write_json(run / 'metrics.json', result)
    emit('completed_link_run', run=str(run), test=result['test'], hard=result['hard_test'],
         weights=weights, seconds=result['fit_seconds'])
    return result
