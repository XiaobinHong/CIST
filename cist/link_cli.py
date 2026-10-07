"""Command-line pipeline for complete function-space multimodal link prediction."""
import argparse
import json
from pathlib import Path
import shutil
import torch
from .config import NetworkConfig, ResidualConfig
from .data import file_hash
from .link_data import load_link, prepare_link
from .link_pipeline import evaluate_run
from .link_tuning import tune
from .pipeline import emit, write_json


def main():
    parser = argparse.ArgumentParser(description='CIST function-space link prediction')
    parser.add_argument('stage', choices=('prepare', 'tune', 'evaluate', 'summarize'))
    parser.add_argument('--dataset', choices=('Movies', 'Arts', 'CDs', 'Reddit-S', 'Reddit-M'))
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--cache-root', default='cache/link-function-space-v2')
    parser.add_argument('--output-root', default='results/cds_link_function_space_v2')
    parser.add_argument('--search-config', default='configs/cds_link_search.json')
    parser.add_argument('--split-seed', type=int, default=60)
    parser.add_argument('--seeds', nargs='+', type=int, default=[11, 22, 33])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if args.stage == 'summarize':
        from .link_report import summarize
        summarize(args.output_root)
        return
    if not args.dataset:
        parser.error('--dataset is required')
    if args.stage == 'prepare':
        emit('prepared_link', **prepare_link(args.data_root, args.cache_root,
                                            args.dataset, args.split_seed))
        return
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent
    hashes = {p.name: file_hash(p) for p in sorted(source.glob('*.py'))}
    snapshot = root / 'source'
    snapshot.mkdir(exist_ok=True)
    for path in source.glob('*.py'):
        shutil.copy2(path, snapshot / path.name)
    problem = load_link(args.data_root, args.cache_root, args.dataset, args.split_seed,
                        args.device)
    if args.stage == 'tune':
        if args.split_seed != 60:
            raise ValueError('Split 60 is reserved for development')
        spec = json.loads(Path(args.search_config).read_text())
        if spec['beta'] != [0.0]:
            raise ValueError('Link residual graph penalty must be zero')
        output = root / 'tuning' / args.dataset
        tune(problem, spec, args.seeds[0], output)
        write_json(output / 'source_hashes.json', hashes)
    else:
        if args.split_seed not in (61, 62, 63):
            raise ValueError('Frozen evaluation splits are 61, 62, 63')
        chosen = root / 'tuning' / args.dataset / 'selected.json'
        selected = json.loads(chosen.read_text())
        if selected['dataset'] != args.dataset or selected['metadata']['raw_sha256'] != problem[2]['raw_sha256']:
            raise ValueError('Frozen selection does not match the data')
        network = NetworkConfig(**selected['selected']['network'])
        residual = ResidualConfig(**selected['selected']['residual'])
        provenance = {'split_seed': args.split_seed, 'tuning_file': str(chosen),
                      'tuning_sha256': file_hash(chosen), 'source_hashes': hashes,
                      'device': args.device, 'torch_version': torch.__version__,
                      'selection_rule': selected['selection_rule']}
        for seed in args.seeds:
            evaluate_run(problem, seed, network, residual,
                         root / 'runs' / args.dataset / f'split{args.split_seed}_seed{seed}',
                         provenance)


if __name__ == '__main__':
    main()
