"""Start a durable dataset job; all output goes into its server log."""
import argparse
import os
from pathlib import Path
import subprocess
import json

parser = argparse.ArgumentParser()
parser.add_argument('dataset', choices=('Movies', 'Arts', 'CDs', 'Reddit-S'))
parser.add_argument('gpu', type=int)
args = parser.parse_args()
root = Path('/data/CIST')
(root / 'logs').mkdir(exist_ok=True)
log_path = root / 'logs' / f'{args.dataset}_function_space_v2.log'
environment = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8')
with log_path.open('a') as log:
    process = subprocess.Popen(['bash', 'scripts/run_dataset.sh', args.dataset, str(args.gpu)],
                               cwd=root, env=environment, stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print(json.dumps({'dataset': args.dataset, 'pid': process.pid, 'log': str(log_path)}))
