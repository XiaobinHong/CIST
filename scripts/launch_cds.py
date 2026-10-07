"""Launch one durable CDs task; data and checkpoints stay on the server."""
import argparse
import json
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('task', choices=('node', 'link'))
parser.add_argument('--gpus', nargs='+', type=int)
args = parser.parse_args()
gpus = args.gpus or ([0, 2, 3] if args.task == 'node' else [1])
if len(gpus) != (3 if args.task == 'node' else 1):
    parser.error('node expects three GPU IDs; link expects one')
root = Path(__file__).resolve().parents[1]
log_path = root / 'logs' / f'CDs_{args.task}_function_space_v2.log'
log_path.parent.mkdir(parents=True, exist_ok=True)
environment = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8')
command = ['bash', f'scripts/run_cds_{args.task}.sh', *map(str, gpus)]
with log_path.open('a') as log:
    process = subprocess.Popen(command, cwd=root, env=environment,
                               stdin=subprocess.DEVNULL, stdout=log,
                               stderr=subprocess.STDOUT, start_new_session=True)
record = {'task': args.task, 'dataset': 'CDs', 'gpus': gpus,
          'pid': process.pid, 'command': command, 'log': str(log_path)}
job_path = root / 'reports' / f'cds_{args.task}_job.json'
job_path.parent.mkdir(parents=True, exist_ok=True)
job_path.write_text(json.dumps(record, indent=2))
print(json.dumps(record), flush=True)
