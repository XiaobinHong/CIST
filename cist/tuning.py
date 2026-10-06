from dataclasses import asdict
from itertools import product
from pathlib import Path
import time
from .config import NetworkConfig, ResidualConfig
from .pipeline import (fit_branches, fit_outer, solve_branches, components, oof_components,
                       write_json, emit)
from .calibration import metrics, fit_calibration, mixture


def rank(value, criterion):
    m = value['validation']
    if criterion == 'accuracy':
        return (-m['accuracy'], m['brier'], m['nll'])
    return (m['brier'], -m['accuracy'], m['nll'])


def tune(problem, split, spec, seed, output):
    bands, labels, lap, meta = problem
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    screening = []
    configs = [NetworkConfig(**value) for value in spec['network_candidates']]
    for candidate, config in enumerate(configs):
        final = fit_branches(bands, lap, labels, split['train'], split['val'], meta['classes'],
                             config, seed + 7001)
        anchor = sum(branch.base[split['val']].double() for branch in final) / 4
        entry = {'candidate': candidate, 'network': asdict(config),
                 'validation': metrics(anchor.cpu().numpy(), labels[split['val']]),
                 'training': [branch.network_info for branch in final]}
        screening.append(entry)
        write_json(output / 'screening.json', screening)
        emit('screened_network', candidate=candidate, validation=entry['validation'])
        del final
    shortlisted = sorted(screening, key=lambda x: rank(x, spec['selection_metric']))[:spec['shortlist']]
    trials = []
    for entry in shortlisted:
        config = configs[entry['candidate']]
        folds = fit_outer(bands, lap, labels, split['train'], split['val'], meta['classes'], config, seed)
        final = fit_branches(bands, lap, labels, split['train'], split['val'], meta['classes'],
                             config, seed + 7001)
        for beta, ridge in product(spec['beta'], spec['ridge']):
            geometry = ResidualConfig(beta=beta, ridge=ridge)
            ob, op, _ = oof_components(folds, len(split['train']), meta['classes'], geometry)
            vb, vp, _ = components(final, solve_branches(final, geometry), split['val'])
            for loss, rho in product(spec['calibration_loss'], spec['rho_min']):
                residual = ResidualConfig(beta=beta, ridge=ridge, calibration_loss=loss, rho_min=rho)
                weights, info = fit_calibration(ob, op, labels[split['train']], residual)
                score = metrics(mixture(vb, vp, weights).cpu().numpy(), labels[split['val']])
                trials.append({'network': asdict(config), 'residual': asdict(residual),
                               'validation': score, 'calibration': info,
                               'anchor_validation': metrics(vb.cpu().numpy(), labels[split['val']])})
            write_json(output / 'trials.json', trials)
        emit('completed_network_tuning', candidate=entry['candidate'], trials=len(trials),
             best=sorted(trials, key=lambda x: rank(x, spec['selection_metric']))[0])
        del folds, final
    best = min(trials, key=lambda x: rank(x, spec['selection_metric']))
    result = {'dataset': meta['dataset'], 'model_version': 'CIST-function-space-v2',
              'development_split': 60, 'development_seed': seed, 'metadata': meta,
              'selection_metric': spec['selection_metric'],
              'selection_rule': 'validation accuracy, then Brier, then NLL' if spec['selection_metric'] == 'accuracy'
                                else 'validation Brier, then accuracy, then NLL',
              'search_spec': spec, 'screening': screening, 'selected': best,
              'trials': trials, 'test_labels_used': False,
              'total_seconds': time.perf_counter() - started}
    write_json(output / 'selected.json', result)
    emit('tuning_frozen', file=str(output / 'selected.json'), selected=best)
    return result
