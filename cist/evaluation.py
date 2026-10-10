"""Checkpoint and label-isolation audits without dependencies on legacy runs."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .config import NetworkConfig
from .data import file_hash
from .utils import write_json, emit, audit_partition
from .calibration import metrics
from .innovation import VERSION, AdapterConfig, fit_five_calibration, mix_five
from .innovation_pipeline import predict_checkpoint_candidates


def check_close(actual, expected, tolerance=1e-7):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError('Invalid shape or nonfinite values')
    error = float(np.max(np.abs(actual - expected)))
    if error > tolerance:
        raise ValueError(f'Prediction/metric mismatch: {error}')
    return error


def verify_source_snapshot(run, record):
    if 'source_files' in record:
        directory = Path(record['source_snapshot']) / 'cist'
        if not directory.exists():
            directory = run.parents[2] / 'source' / record['source_sha256'] / 'cist'
        entries = [(directory / name, digest) for name, digest in record['source_files'].items()]
    elif 'source_hashes' in record:
        # Original measured v4 runs stored a flat, dataset-specific source snapshot.
        directory = run.parents[2] / 'source' / record['dataset']
        entries = [(directory / Path(name).name, digest) for name, digest in record['source_hashes'].items()]
    else:
        return False
    for path, digest in entries:
        if not path.is_file() or file_hash(path) != digest:
            raise ValueError(f'Archived training source mismatch: {path}')
    return True


def audit_run(run, problem):
    run = Path(run)
    bands, labels, _, meta = problem
    record = json.loads((run / 'metrics.json').read_text(encoding='utf-8'))
    if record['model_version'] != VERSION or record['sha256'] != meta['sha256']:
        raise ValueError('Data/model identity mismatch')
    source_verified = verify_source_snapshot(run, record)
    split, folds = np.load(run / 'split.npz'), np.load(run / 'outer_folds.npz')
    for name in ('train', 'val', 'test'):
        if len(np.unique(split[name])) != len(split[name]):
            raise ValueError('Duplicate split IDs')
    all_ids = np.concatenate([split[k] for k in ('train', 'val', 'test')])
    if len(np.unique(all_ids)) != len(all_ids):
        raise ValueError('Overlapping train/validation/test splits')
    oof = np.load(run / 'oof_predictions.npz')
    np.testing.assert_array_equal(oof['ids'], split['train'])
    np.testing.assert_array_equal(oof['labels'], labels[oof['ids']])
    weights, calibration = fit_five_calibration(torch.from_numpy(oof['candidates']), oof['labels'], record['residual']['rho_min'])
    check_close(weights, record['weights'], 1e-9)
    check_close(mix_five(torch.from_numpy(oof['candidates']), weights).numpy(), oof['probabilities'])
    network, adapter = NetworkConfig(**record['network']), AdapterConfig(**record['adapter'])
    maximum, count, coverage = 0., 0, []
    for prefix in ('outer0', 'outer1', 'outer2', 'final'):
        if prefix == 'final':
            pool, forbidden = split['train'], np.r_[split['val'], split['test']]
        else:
            number = int(prefix[-1])
            pool, cal = folds[f'fit_{number}'], folds[f'cal_{number}']
            forbidden = np.r_[cal, split['val'], split['test']]
            np.testing.assert_array_equal(np.sort(np.r_[pool, cal]), np.sort(split['train']))
            coverage.extend(cal.tolist())
        for half in range(2):
            for target in range(2):
                ids = np.load(run / 'checkpoints' / f'{prefix}_half{half}_target{target}_ids.npz')
                audit_partition(pool, ids['base'], ids['residual'], forbidden)
                for episode in range(2):
                    audit_partition(ids['residual'], ids[f'support_{episode}'], ids[f'query_{episode}'], forbidden)
                count += 1
        rebuilt = predict_checkpoint_candidates(run, bands, network, adapter, meta['classes'], prefix)
        if prefix == 'final':
            for name, key in (('val', 'validation'), ('test', 'test')):
                saved = np.load(run / f'{name}_predictions.npz')
                np.testing.assert_array_equal(saved['ids'], split[name])
                np.testing.assert_array_equal(saved['labels'], labels[saved['ids']])
                maximum = max(maximum, check_close(rebuilt[:, saved['ids']].cpu().numpy(), saved['candidates']))
                p = mix_five(rebuilt[:, saved['ids']], weights).cpu().numpy()
                check_close(p, saved['probabilities'])
                recomputed = metrics(saved['probabilities'], saved['labels'])
                for metric, value in recomputed.items():
                    check_close(value, record[key][metric], 1e-12)
        else:
            lookup = {int(i): k for k, i in enumerate(oof['ids'])}
            expected = oof['candidates'][:, [lookup[int(i)] for i in cal]]
            maximum = max(maximum, check_close(rebuilt[:, cal].cpu().numpy(), expected))
    np.testing.assert_array_equal(np.sort(coverage), np.sort(split['train']))
    result = {'passed': True, 'model_version': VERSION, 'dataset': meta['dataset'],
              'checkpoints_reloaded': count, 'candidate_reload_max_error': maximum,
              'source_snapshot_verified': source_verified, 'label_partitions_valid': True,
              'calibration_gap': calibration['convex_first_order_gap'],
              'test_predictions_sha256': file_hash(run / 'test_predictions.npz')}
    write_json(run / 'release_audit.json', result)
    emit('audit_passed', run=str(run), **result)
    return result


def summarize(root):
    root = Path(root)
    rows = []
    for path in sorted(root.glob('runs/*/*/metrics.json')):
        r = json.loads(path.read_text(encoding='utf-8'))
        if r.get('model_version') != VERSION:
            raise ValueError('Mixed model versions in result directory')
        saved = np.load(path.parent / 'test_predictions.npz')
        values = metrics(saved['probabilities'], saved['labels'])
        for key, value in values.items():
            check_close(value, r['test'][key], 1e-12)
        rows.append({'dataset': r['dataset'], 'split_seed': r['split_seed'], 'seed': r['seed'], **values})
    if not rows:
        raise FileNotFoundError('No completed v4 runs')
    summary = {}
    for dataset in sorted({r['dataset'] for r in rows}):
        selected = [r for r in rows if r['dataset'] == dataset]
        splits = sorted({r['split_seed'] for r in selected})
        summary[dataset] = {'runs': len(selected), 'split_seeds': splits, 'metrics': {}}
        for key in ('accuracy', 'macro_f1', 'brier', 'nll'):
            values = [float(np.mean([r[key] for r in selected if r['split_seed'] == s])) for s in splits]
            summary[dataset]['metrics'][key] = {'mean': float(np.mean(values)),
                    'std': float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    'split_means': values}
    write_json(root / 'summary.json', summary)
    with (root / 'all_runs.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    emit('summary_saved', path=str(root / 'summary.json'), datasets=summary)
    return summary
