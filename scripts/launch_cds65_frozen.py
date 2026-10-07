"""Durable two-GPU scheduler for the frozen 3x3 CDs acceptance matrix."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
p=argparse.ArgumentParser();p.add_argument('--root',default='results/cds65_frozen')
p.add_argument('--worker',type=int);p.add_argument('--gpu',type=int)
a=p.parse_args();workspace=Path(__file__).resolve().parents[1];root=(workspace/a.root).resolve()
config=json.loads((root/'frozen.json').read_text())
if a.worker is None:
    jobs=[]
    for worker,gpu in enumerate((2,3)):
        path=root/f'worker{worker}.log'
        command=[sys.executable,'scripts/launch_cds65_frozen.py','--root',str(root),
                 '--worker',str(worker),'--gpu',str(gpu)]
        with path.open('a') as log:
            proc=subprocess.Popen(command,cwd=workspace,env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'),
                stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        jobs.append({'pid':proc.pid,'gpu':gpu,'command':command,'log':str(path)})
    (root/'jobs.json').write_text(json.dumps(jobs,indent=2));print(json.dumps(jobs),flush=True)
else:
    combinations=[(s,r) for s in config['evaluation_splits'] for r in config['model_seeds']]
    for i,(split,seed) in enumerate(combinations):
        if i%2!=a.worker:continue
        run=root/'runs'/f'split{split}_seed{seed}'
        if (run/'metrics.json').exists():continue
        command=[sys.executable,'scripts/full_cds65.py','--graph-file',str(root/'graph.json'),
                 '--spec-file',str(root/'spec.json'),'--frozen-file',str(root/'frozen.json'),
                 '--run',str(run),'--device',f'cuda:{a.gpu}','--split',str(split),'--seed',str(seed),
                 '--inner-folds',str(config['inner_folds'])]
        print(json.dumps({'event':'frozen_started','split':split,'seed':seed}),flush=True)
        result=subprocess.run(command,cwd=workspace,env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'))
        if result.returncode:raise SystemExit(result.returncode)
    print(json.dumps({'event':'worker_completed','worker':a.worker}),flush=True)
