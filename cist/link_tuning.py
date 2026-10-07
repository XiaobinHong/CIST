"""Validation-only hyperparameter selection for CIST link prediction."""
from dataclasses import asdict
from itertools import product
from pathlib import Path
import time
import numpy as np
from .config import NetworkConfig, ResidualConfig
from .link_calibration import fit_weights, metrics, mix
from .link_pipeline import (components, fit_branches, fit_outer, oof_components,
                            solutions, MODEL_VERSION)
from .pipeline import emit, write_json


def rank(entry):
    score = entry['validation']
    return (-score['auroc'], -score['average_precision'], score['nll'])


def tune(problem, spec, seed, output):
    bands, split, meta = problem
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = np.concatenate((split['train'], split['val'], split['test']))
    train_ids = np.arange(len(split['train']))
    val_ids = np.arange(len(split['train']), len(split['train']) + len(split['val']))
    started = time.perf_counter()
    configs = [NetworkConfig(**config) for config in spec['network_candidates']]
    screening = []
    for index, config in enumerate(configs):
        branches = fit_branches(bands, records, train_ids, val_ids, config, seed + 7001)
        anchor = np.mean([b.base[val_ids].cpu().numpy() for b in branches], axis=0)
        entry = {'candidate': index, 'network': asdict(config),
                 'validation': metrics(anchor, records[val_ids, 2]),
                 'training': [b.network_info for b in branches]}
        screening.append(entry)
        write_json(output / 'screening.json', screening)
        emit('screened_link_network', candidate=index, validation=entry['validation'])
        del branches
    shortlist = sorted(screening, key=rank)[:spec['shortlist']]
    trials = []
    for entry in shortlist:
        config = configs[entry['candidate']]
        folds = fit_outer(bands, records, train_ids, val_ids, config, seed)
        final = fit_branches(bands, records, train_ids, val_ids, config, seed + 7001)
        for beta, ridge in product(spec['beta'], spec['ridge']):
            geometry = ResidualConfig(beta=beta, ridge=ridge)
            ob, op, _ = oof_components(folds, len(train_ids), geometry)
            vb, vp, _ = components(final, solutions(final, geometry), val_ids)
            for loss, rho in product(spec['calibration_loss'], spec['rho_min']):
                residual = ResidualConfig(beta=beta, ridge=ridge, calibration_loss=loss, rho_min=rho)
                weights, calibration = fit_weights(ob, op, records[train_ids, 2], residual)
                score = metrics(mix(vb, vp, weights).cpu().numpy(), records[val_ids, 2])
                trials.append({'network': asdict(config), 'residual': asdict(residual),
                               'validation': score, 'calibration': calibration,
                               'anchor_validation': metrics(vb.cpu().numpy(), records[val_ids, 2])})
            write_json(output / 'trials.json', trials)
        emit('completed_link_network_tuning', candidate=entry['candidate'], trials=len(trials))
        del folds, final
    selected = min(trials, key=rank)
    result = {'dataset': meta['dataset'], 'model_version': MODEL_VERSION,
              'development_split': 60, 'development_seed': seed, 'metadata': meta,
              'selection_rule': 'validation AUROC, then average precision, then NLL',
              'search_spec': spec, 'screening': screening, 'trials': trials,
              'selected': selected, 'test_labels_used': False,
              'total_seconds': time.perf_counter() - started}
    write_json(output / 'selected.json', result)
    emit('link_tuning_frozen', file=str(output / 'selected.json'), selected=selected)
    return result
