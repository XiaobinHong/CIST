"""Launch the four frozen v4 evaluations using the current Python environment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', nargs=4, type=int, default=[0, 1, 2, 3])
    parser.add_argument('--output-root', default='results/conditional_innovation_v4')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    (root / 'logs').mkdir(exist_ok=True)
    records = []
    for gpu, dataset in zip(args.gpus, ['Movies', 'CDs', 'Reddit-S', 'Arts']):
        log_path = root / 'logs' / f'{dataset}_conditional_innovation_v4.log'
        command = [sys.executable, '-m', 'cist', 'evaluate', '--dataset', dataset,
                   '--device', f'cuda:{gpu}', '--output-root', args.output_root]
        with log_path.open('a') as log:
            process = subprocess.Popen(command, cwd=root, env=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8'),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        records.append({'dataset': dataset, 'gpu': gpu, 'pid': process.pid, 'log': str(log_path), 'command': command})
    report = root / 'reports/conditional_innovation_v4/jobs.json'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
