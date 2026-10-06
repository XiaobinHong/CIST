from dataclasses import asdict, dataclass
from pathlib import Path
import json
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold
import torch
from .network import train_predictor, outputs
from .residual import Moments, make_geometry, make_moments, fit_residual, correction
from .calibration import project_simplex, mixture, fit_calibration, metrics


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def emit(event, **values):
    print(json.dumps({'event': event, **values}), flush=True)


@dataclass
class Branch:
    target: int
    half: int
    base: torch.Tensor
    reference: torch.Tensor
    source: torch.Tensor
    moments: Moments
    model_state: dict
    network_info: dict
    base_ids: np.ndarray
    residual_ids: np.ndarray


def audit_partition(pool, base_ids, residual_ids, forbidden):
    if np.intersect1d(base_ids, residual_ids).size:
        raise ValueError('Base and residual labels overlap')
    if not np.array_equal(np.sort(np.concatenate((base_ids, residual_ids))), np.sort(pool)):
        raise ValueError('Inner halves do not partition fit pool')
    if np.intersect1d(pool, forbidden).size:
        raise ValueError('Calibration labels enter candidate supervised fit')


def fit_branches(bands, lap, labels, fit_ids, val_ids, classes, config, seed, forbidden=()):
    branches = []
    splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    for half, (bp, rp) in enumerate(splitter.split(fit_ids, labels[fit_ids])):
        base_ids, residual_ids = fit_ids[bp], fit_ids[rp]
        audit_partition(fit_ids, base_ids, residual_ids, forbidden)
        features, probabilities, states, infos = [], [], [], []
        for modality in range(2):
            model, info = train_predictor(bands[modality], labels, base_ids, val_ids, classes,
                                         config, seed + half * 17 + modality * 101)
            probability, feature = outputs(model, bands[modality])
            probabilities.append(probability)
            features.append(feature)
            infos.append(info)
            states.append({key: value.cpu().clone() for key, value in model.state_dict().items()})
            emit('network_fit', modality=modality, half=half, seed=seed,
                 best_epoch=info['best_epoch'], seconds=round(info['training_seconds'], 2))
            del model
        # Compute the common label-free geometry once for the two directions.
        h = torch.cat(features, dim=1).double()
        geometry = make_geometry(h, lap, residual_ids)
        for target in range(2):
            moments = make_moments(h, lap, residual_ids, labels, probabilities[target],
                                   target=target, geometry=geometry)
            branches.append(Branch(target, half, probabilities[target], features[target],
                                   features[1 - target], moments, states[target], infos[target],
                                   base_ids, residual_ids))
        del h
    return branches


def fit_outer(bands, lap, labels, train_ids, val_ids, classes, config, seed):
    folds = []
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + 20261001)
    for fold, (fit_positions, cal_positions) in enumerate(splitter.split(train_ids, labels[train_ids])):
        cal_ids = train_ids[cal_positions]
        branches = fit_branches(bands, lap, labels, train_ids[fit_positions], val_ids, classes,
                                config, seed + fold * 1009, forbidden=cal_ids)
        folds.append((cal_positions, cal_ids, branches))
        emit('outer_fold_fit', fold=fold, calibration_nodes=len(cal_ids))
    return folds


def solve_branches(branches, config):
    return [fit_residual(branch.moments, config) for branch in branches]


@torch.no_grad()
def components(branches, solutions, ids):
    if len(branches) != 4:
        raise ValueError('Expected four swapped half/direction branches')
    index = torch.as_tensor(ids, device=branches[0].base.device)
    direction_base, direction_delta = [], []
    for target in range(2):
        selected = [(b, s) for b, s in zip(branches, solutions) if b.target == target]
        if len(selected) != 2:
            raise ValueError('Expected two swapped halves per reference modality')
        direction_base.append(torch.stack([b.base[index].double() for b, _ in selected]).mean(0))
        direction_delta.append(torch.stack([correction(b.reference, b.source, s, ids)
                                           for b, s in selected]).mean(0))
    p = torch.stack(direction_base)
    delta = torch.stack(direction_delta)
    proposed = torch.stack([project_simplex(p[m] + delta[m]) for m in range(2)])
    return p.mean(0), proposed, delta


def oof_components(folds, train_count, classes, config):
    device = folds[0][2][0].base.device
    base = torch.empty(train_count, classes, dtype=torch.float64, device=device)
    proposed = torch.empty(2, train_count, classes, dtype=base.dtype, device=device)
    delta = torch.empty_like(proposed)
    covered = np.zeros(train_count, dtype=bool)
    for positions, ids, branches in folds:
        if covered[positions].any():
            raise ValueError('Duplicate outer calibration nodes')
        fb, fp, fd = components(branches, solve_branches(branches, config), ids)
        base[positions], proposed[:, positions], delta[:, positions] = fb, fp, fd
        covered[positions] = True
    if not covered.all():
        raise ValueError('Missing outer calibration nodes')
    return base, proposed, delta


def save_branches(directory, branches, solutions, prefix):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for branch, solution in zip(branches, solutions):
        stem = f'{prefix}_half{branch.half}_target{branch.target}'
        torch.save({'network': branch.model_state,
                    'reference_coefficient': solution.reference.cpu(),
                    'source_coefficient': solution.source.cpu(),
                    'reference_only_coefficient': solution.reference_only.cpu(),
                    'innovation_coefficient': solution.innovation.cpu(),
                    'model_version': 'CIST-function-space-v2'}, directory / f'{stem}.pt')
        np.savez_compressed(directory / f'{stem}_ids.npz', base=branch.base_ids,
                            residual=branch.residual_ids)
        records.append({'target': branch.target, 'half': branch.half,
                        'base_nodes': len(branch.base_ids), 'residual_nodes': len(branch.residual_ids),
                        'network': branch.network_info, 'residual': solution.diagnostics})
    write_json(directory / f'{prefix}_audit.json', records)
    return records


def evaluate_run(problem, split, network, residual_config, seed, run, provenance):
    bands, labels, lap, meta = problem
    run = Path(run)
    if (run / 'metrics.json').exists():
        existing = json.loads((run / 'metrics.json').read_text())
        if existing['network'] != asdict(network) or existing['residual'] != asdict(residual_config):
            raise ValueError('Existing run has a different frozen configuration')
        emit('skip_completed', run=str(run))
        return existing
    run.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    folds = fit_outer(bands, lap, labels, split['train'], split['val'], meta['classes'], network, seed)
    ob, op, od = oof_components(folds, len(split['train']), meta['classes'], residual_config)
    weights, calibration = fit_calibration(ob, op, labels[split['train']], residual_config)
    final = fit_branches(bands, lap, labels, split['train'], split['val'], meta['classes'],
                         network, seed + 7001)
    solutions = solve_branches(final, residual_config)
    result = {**meta, **provenance, 'seed': seed, 'model_version': 'CIST-function-space-v2',
              'network': asdict(network), 'residual': asdict(residual_config),
              'weights': weights, 'calibration': calibration,
              'train': len(split['train']), 'val': len(split['val']), 'test_nodes': len(split['test'])}
    for name in ('val', 'test'):
        base, proposed, delta = components(final, solutions, split[name])
        probability = mixture(base, proposed, weights).cpu().numpy()
        result['validation' if name == 'val' else 'test'] = metrics(probability, labels[split[name]])
        result['anchor_validation' if name == 'val' else 'anchor_test'] = metrics(base.cpu().numpy(), labels[split[name]])
        np.savez_compressed(run / f'{name}_predictions.npz', ids=split[name], labels=labels[split[name]],
                            probabilities=probability, base=base.cpu().numpy(),
                            proposed=proposed.cpu().numpy(), delta=delta.cpu().numpy())
    result['branches'] = save_branches(run / 'checkpoints', final, solutions, 'final')
    for f, (_, ids, branches) in enumerate(folds):
        save_branches(run / 'checkpoints', branches, solve_branches(branches, residual_config), f'outer{f}')
    np.savez_compressed(run / 'split.npz', **split)
    np.savez_compressed(run / 'outer_folds.npz',
        **{f'cal_{f}': ids for f, (_, ids, _) in enumerate(folds)},
        **{f'fit_{f}': np.setdiff1d(split['train'], ids) for f, (_, ids, _) in enumerate(folds)})
    np.savez_compressed(run / 'oof_predictions.npz', ids=split['train'], labels=labels[split['train']],
                        base=ob.cpu().numpy(), proposed=op.cpu().numpy(), delta=od.cpu().numpy(),
                        probabilities=mixture(ob, op, weights).cpu().numpy())
    result['fit_seconds'] = time.perf_counter() - started
    write_json(run / 'metrics.json', result)
    emit('completed_run', run=str(run), test=result['test'], anchor=result['anchor_test'],
         weights=weights, seconds=result['fit_seconds'])
    return result
