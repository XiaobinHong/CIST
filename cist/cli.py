import argparse
from dataclasses import asdict
from pathlib import Path
import json
import shutil
import torch
from .config import NetworkConfig, ResidualConfig
from .data import prepare, load_problem, split_nodes, file_hash
from .pipeline import evaluate_run, emit, write_json
from .tuning import tune


def main():
    parser = argparse.ArgumentParser(description='CIST full function-space multimodal graph pipeline')
    parser.add_argument('stage', choices=('prepare', 'tune', 'evaluate', 'summarize', 'predict'))
    parser.add_argument('--dataset', choices=('Movies', 'Arts', 'CDs', 'Reddit-S', 'Reddit-M'))
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--cache-root', default='cache/bernstein-v1')
    parser.add_argument('--output-root', default='results/function_space_v2')
    parser.add_argument('--search-config', default='configs/search.json')
    parser.add_argument('--tuning-file')
    parser.add_argument('--run-dir')
    parser.add_argument('--split-seed', type=int, default=60)
    parser.add_argument('--seeds', nargs='+', type=int, default=[11, 22, 33])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    data_root = 'data_sources/magb' if args.dataset and args.dataset.startswith('Reddit-') and args.data_root == 'data' else args.data_root
    if args.stage == 'summarize':
        from .report import summarize
        summarize(args.output_root)
        return
    if not args.dataset:
        parser.error('--dataset is required')
    if args.stage == 'prepare':
        emit('prepared', **prepare(data_root, args.cache_root, args.dataset))
        return
    source = Path(__file__).parent
    source_hashes = {p.name: file_hash(p) for p in sorted(source.glob('*.py'))}
    if args.stage == 'predict':
        from .inference import predict_saved
        if not args.run_dir:
            parser.error('--run-dir is required for predict')
        predict_saved(args.run_dir, data_root, args.cache_root, args.dataset, args.device)
        return
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    snapshot = root / 'source'
    snapshot.mkdir(exist_ok=True)
    for p in source.glob('*.py'):
        shutil.copy2(p, snapshot / p.name)
    problem = load_problem(data_root, args.cache_root, args.dataset, args.device)
    split = split_nodes(problem[1], args.split_seed)
    if args.stage == 'tune':
        if args.split_seed != 60:
            raise ValueError('This experiment reserves split 60 for development')
        spec = json.loads(Path(args.search_config).read_text())
        if 0 not in spec['beta']:
            raise ValueError('The search must include beta=0')
        output = root / 'tuning' / args.dataset
        tune(problem, split, spec, args.seeds[0], output)
        write_json(output / 'source_hashes.json', source_hashes)
    else:
        if args.split_seed not in (61, 62, 63):
            raise ValueError('Frozen evaluation splits are 61,62,63')
        selected_path = Path(args.tuning_file) if args.tuning_file else root / 'tuning' / args.dataset / 'selected.json'
        selected = json.loads(selected_path.read_text())
        if selected.get('model_version') != 'CIST-function-space-v2':
            raise ValueError('v2 evaluation requires a frozen v2 tuning record')
        if selected['dataset'] != args.dataset or selected['metadata']['sha256'] != problem[3]['sha256']:
            raise ValueError('Frozen tuning does not match this dataset')
        network = NetworkConfig(**selected['selected']['network'])
        residual = ResidualConfig(**selected['selected']['residual'])
        provenance = {'split_seed': args.split_seed, 'tuning_file': str(selected_path),
                      'tuning_sha256': file_hash(selected_path), 'source_hashes': source_hashes,
                      'device': args.device, 'torch_version': torch.__version__,
                      'selection_rule': selected['selection_rule']}
        for seed in args.seeds:
            evaluate_run(problem, split, network, residual, seed,
                         root / 'runs' / args.dataset / f'split{args.split_seed}_seed{seed}', provenance)


if __name__ == '__main__':
    main()
