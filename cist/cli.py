"""Standalone CIST v4: pretrain references, learn innovations, calibrate and predict."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np
import torch
from .config import NetworkConfig, ResidualConfig
from .data import prepare, load_problem, split_nodes, file_hash
from .utils import write_json, emit
from .innovation import VERSION, AdapterConfig, mix_five
from .innovation_pipeline import run_innovation, predict_checkpoint_candidates

DATASETS = ('Movies', 'CDs', 'Reddit-S', 'Arts')


def read_config(path, dataset):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if value['model_version'] != VERSION or value['dataset'] != dataset:
        raise ValueError('Configuration version/dataset mismatch')
    NetworkConfig(**value['network'])
    ResidualConfig(**value['residual'])
    AdapterConfig(**value['adapter'])
    if value['residual']['calibration_loss'] != 'brier':
        raise ValueError('v4 five-candidate calibration requires Brier loss')
    return value


def snapshot(root):
    source = Path(__file__).parent
    paths = [*source.glob('*.py'), *source.glob('presets/*.json')]
    hashes = {str(p.relative_to(source)): file_hash(p) for p in sorted(paths)}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    target = root / 'source' / digest
    for path in paths:
        dest = target / 'cist' / path.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and file_hash(dest) != hashes[str(path.relative_to(source))]:
            raise ValueError('Existing source snapshot differs')
        shutil.copy2(path, dest)
    write_json(target / 'manifest.json', hashes)
    return {'source_sha256': digest, 'source_files': hashes,
            'source_snapshot': str(target), 'torch_version': torch.__version__}


def reference_directory(root, dataset, split_seed, seed, config, meta, split):
    """A cache identity includes all fit inputs and excludes filesystem paths."""
    identity = {'dataset': dataset, 'network': config['network'], 'data_sha256': meta['sha256'],
                'split_seed': split_seed, 'seed': seed,
                'split_sha256': {k: hashlib.sha256(np.asarray(v, dtype='<i8').tobytes()).hexdigest()
                                 for k, v in split.items()}}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    folder = Path(root) / dataset / f'split{split_seed}_seed{seed}_{key}'
    path = folder / 'identity.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != identity:
        raise ValueError('Reference-cache identity mismatch')
    write_json(path, identity)
    return folder


def verify_existing(record, config, meta, split_seed, seed):
    if record.get('model_version') != VERSION or record.get('dataset') != meta['dataset']:
        raise ValueError('Existing result belongs to another model/dataset')
    for key in ('network', 'residual', 'adapter'):
        if record[key] != config[key]:
            raise ValueError(f'Existing result has another {key} configuration')
    if record['sha256'] != meta['sha256'] or record['split_seed'] != split_seed or record['seed'] != seed:
        raise ValueError('Existing result data/split/seed mismatch')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'tune', 'evaluate', 'predict', 'audit', 'summarize'])
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--data-root', help='Default: data; Reddit-S: data_sources/magb')
    parser.add_argument('--cache-root', default='cache/bernstein-v1')
    parser.add_argument('--reference-root', default='cache/reference_predictors_v4')
    parser.add_argument('--reference-mode', choices=['train', 'reuse'], default='train',
                        help='train pretrains missing references, then freezes; reuse requires --reference-dir')
    parser.add_argument('--reference-dir', help='Explicit reference checkpoint directory for one split and seed')
    parser.add_argument('--output-root', default='results/conditional_innovation_v4')
    parser.add_argument('--config', help='Frozen config JSON; default: shipped dataset preset')
    parser.add_argument('--split-seed', nargs='+', type=int, default=[61, 62, 63])
    parser.add_argument('--seeds', nargs='+', type=int, default=[11, 22, 33])
    parser.add_argument('--run-dir')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args(argv)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    root = Path(args.output_root)
    if args.stage == 'summarize':
        from .evaluation import summarize
        summarize(root)
        return
    if not args.dataset:
        parser.error('--dataset is required')
    data_root = args.data_root or ('data_sources/magb' if args.dataset == 'Reddit-S' else 'data')
    if args.stage == 'prepare':
        emit('prepared', **prepare(data_root, args.cache_root, args.dataset))
        return
    problem = load_problem(data_root, args.cache_root, args.dataset, args.device)
    bands, labels, _, meta = problem
    if args.stage in ('predict', 'audit'):
        if not args.run_dir:
            parser.error('--run-dir is required')
        from .evaluation import audit_run
        run = Path(args.run_dir)
        if args.stage == 'audit':
            audit_run(run, problem)
        else:
            record = json.loads((run / 'metrics.json').read_text(encoding='utf-8'))
            if record['model_version'] != VERSION or record['sha256'] != meta['sha256']:
                raise ValueError('Inference data or model version mismatch')
            candidates = predict_checkpoint_candidates(run, bands, NetworkConfig(**record['network']),
                                                       AdapterConfig(**record['adapter']), meta['classes'])
            p = mix_five(candidates, record['weights']).cpu().numpy()
            np.savez_compressed(run / 'all_node_predictions.npz', ids=np.arange(len(p)), probabilities=p)
            emit('prediction_saved', run=str(run), nodes=len(p))
        return
    config_path = Path(args.config) if args.config else Path(__file__).parent / 'presets' / f'{args.dataset}.json'
    config = read_config(config_path, args.dataset)
    if config['data_sha256'] != meta['sha256']:
        raise ValueError('Input data differ from the frozen configuration')
    if args.reference_mode == 'reuse' and not args.reference_dir:
        parser.error('--reference-mode reuse requires --reference-dir')
    if args.reference_dir and args.stage == 'tune':
        parser.error('--reference-dir is only supported for evaluation')
    if args.reference_dir and (len(args.split_seed) != 1 or len(args.seeds) != 1):
        parser.error('--reference-dir requires exactly one split and seed')
    network, residual = NetworkConfig(**config['network']), ResidualConfig(**config['residual'])
    provenance = {**snapshot(root), 'device': args.device, 'config_sha256': file_hash(config_path)}
    if args.stage == 'tune':
        split, seed = split_nodes(labels, 60), 11
        tuning = root / 'tuning' / args.dataset
        # Refuse before writing anything over an earlier development search.
        if any(tuning.glob('candidate*/metrics.json')) or (tuning / 'selected.json').exists():
            raise FileExistsError('Development output already exists; use a new --output-root')
        refs = reference_directory(args.reference_root, args.dataset, 60, seed, config, meta, split)
        configs = [AdapterConfig(width=w, lr=lr) for w in (32, 64) for lr in (.001, .003)]
        write_json(tuning / 'search_plan.json', {'development_split': 60, 'seed': seed,
                   'candidates': [asdict(c) for c in configs], 'test_labels_used': False, **provenance})
        trials = []
        for i, adapter in enumerate(configs):
            result = run_innovation(problem, split, network, residual, adapter, seed, tuning / f'candidate{i}', refs,
                         {**provenance, 'split_seed': 60}, evaluate_test=False, train_references=True)
            trials.append({'candidate': i, 'adapter': asdict(adapter), 'validation': result['validation']})
            write_json(tuning / 'trials.json', trials)
        best = min(trials, key=lambda r: (-r['validation']['accuracy'], r['validation']['brier'], r['validation']['nll']))
        selected = {**config, 'adapter': best['adapter'], 'development_validation': best['validation'],
                    'test_labels_used': False, **provenance}
        write_json(tuning / 'selected.json', selected)
        emit('configuration_frozen', path=str(tuning / 'selected.json'), selected=best)
        return
    if any(s not in (61, 62, 63) for s in args.split_seed):
        parser.error('Frozen evaluation splits are 61, 62, 63')
    for split_seed in args.split_seed:
        split = split_nodes(labels, split_seed)
        for seed in args.seeds:
            run = root / 'runs' / args.dataset / f'split{split_seed}_seed{seed}'
            if (run / 'metrics.json').exists():
                record = json.loads((run / 'metrics.json').read_text(encoding='utf-8'))
                verify_existing(record, config, meta, split_seed, seed)
                emit('skip_completed', run=str(run))
                continue
            refs = (Path(args.reference_dir) if args.reference_dir else
                    reference_directory(args.reference_root, args.dataset, split_seed, seed, config, meta, split))
            run_innovation(problem, split, network, residual, AdapterConfig(**config['adapter']), seed,
                run, refs, {**provenance, 'split_seed': split_seed}, train_references=args.reference_mode == 'train')


if __name__ == '__main__':
    main()
