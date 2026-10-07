"""Durable server launcher for the four Reddit task/dataset jobs."""
import argparse
import json
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('task', choices=('node', 'link'))
parser.add_argument('dataset', choices=('Reddit-S', 'Reddit-M'))
parser.add_argument('gpu', type=int)
args = parser.parse_args()
root = Path('/data/CIST')
script = f'scripts/run_reddit_{args.task}.sh'
version = 'function_space_v2' if args.task == 'node' else 'link_function_space_v2'
log = root / 'logs' / f'{args.dataset}_{version}.log'
environment = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8')
with log.open('a') as stream:
    process = subprocess.Popen(['bash', script, args.dataset, str(args.gpu)], cwd=root,
                               env=environment, stdin=subprocess.DEVNULL, stdout=stream,
                               stderr=subprocess.STDOUT, start_new_session=True)
print(json.dumps({'task': args.task, 'dataset': args.dataset, 'gpu': args.gpu,
                  'pid': process.pid, 'log': str(log)}))
