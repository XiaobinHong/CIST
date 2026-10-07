"""Durable launch of isolated CDs optimization workers on explicitly named GPUs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser()
p.add_argument('stage',choices=['scout', 'knn'])
p.add_argument('--gpus',type=int,nargs='+',default=[2,3])
a=p.parse_args()
root=Path(__file__).resolve().parents[1]
out=root/'autoresearch/classic-261007-1451'
out.mkdir(parents=True,exist_ok=True)
jobs=[]
for worker,gpu in enumerate(a.gpus):
    log_path=out/f'{a.stage}_worker{worker}.log'
    command=[sys.executable,f'scripts/{a.stage}_cds65.py','--worker',str(worker),
             '--workers',str(len(a.gpus)),'--device',f'cuda:{gpu}']
    with log_path.open('a') as log:
        process=subprocess.Popen(command,cwd=root,
            env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'),
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    jobs.append({'worker':worker,'gpu':gpu,'pid':process.pid,'log':str(log_path),'command':command})
(out/f'{a.stage}_jobs.json').write_text(json.dumps(jobs,indent=2))
print(json.dumps(jobs),flush=True)
