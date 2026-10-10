"""Replay all 36 frozen v4 runs using only their self-contained checkpoints."""
import argparse
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from cist.data import load_problem
from cist.evaluation import audit_run
from cist.utils import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='results/conditional_innovation_v4')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    root = Path(args.root)
    records = []
    for dataset in ('Movies', 'CDs', 'Reddit-S', 'Arts'):
        data_root = 'data_sources/magb' if dataset == 'Reddit-S' else 'data'
        problem = load_problem(data_root, 'cache/bernstein-v1', dataset, args.device)
        for split in (61, 62, 63):
            for seed in (11, 22, 33):
                run = root / 'runs' / dataset / f'split{split}_seed{seed}'
                records.append(audit_run(run, problem))
        del problem
    write_json(root / 'release_audit.json', {'passed': True, 'runs': records,
        'checkpoints_reloaded': sum(r['checkpoints_reloaded'] for r in records),
        'max_candidate_error': max(r['candidate_reload_max_error'] for r in records)})


if __name__ == '__main__':
    main()
