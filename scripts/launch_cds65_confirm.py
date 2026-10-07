"""Start two model-seed confirmations without changing the selected method."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
p=argparse.ArgumentParser();p.add_argument('--selected',required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];selected=Path(a.selected).resolve()
if not selected.exists():raise ValueError('Wait for completed development selection')
spec=json.loads(selected.read_text());stem=selected.parent.name.removesuffix('_seed11')
out=root/'autoresearch/classic-261007-1451/full';jobs=[]
for seed,gpu in zip((22,33),(2,3)):
    name=f'{stem}_confirm_seed{seed}';run=out/name;logpath=out/f'{name}.log'
    command=[sys.executable,'scripts/confirm_cds65.py','--selected',str(selected),
             '--device',f'cuda:{gpu}','--run',str(run),'--seed',str(seed)]
    with logpath.open('a') as log:
        proc=subprocess.Popen(command,cwd=root,env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'),
            stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    jobs.append({'pid':proc.pid,'gpu':gpu,'command':command,'run':str(run),'log':str(logpath)})
(out/f'{stem}_confirm_jobs.json').write_text(json.dumps(jobs,indent=2));print(json.dumps(jobs),flush=True)
