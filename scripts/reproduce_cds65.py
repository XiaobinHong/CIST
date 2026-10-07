"""Prepare one graph serially, then reproduce the frozen CDs evaluation matrix."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cist.data import prepare
from cist.graph_refined import source_hashes
from cist.pipeline import write_json
from cist.semantic_graph import GraphSpec,prepare_graph

p=argparse.ArgumentParser()
p.add_argument('--manifest',default='configs/cds65_frozen.json')
p.add_argument('--root',default='results/cds65_reproduction')
p.add_argument('--device',default='cuda:2')
p.add_argument('--launch',action='store_true')
a=p.parse_args();torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False
workspace=Path(__file__).resolve().parents[1]
manifest=(workspace/a.manifest).resolve();root=(workspace/a.root).resolve()
config=json.loads(manifest.read_text())
if source_hashes()!=config['source_sha256']:raise ValueError('Check out the frozen source revision')
root.mkdir(parents=True,exist_ok=True);frozen=root/'frozen.json'
if frozen.exists() and frozen.read_bytes()!=manifest.read_bytes():
    raise ValueError('Result root contains a different frozen manifest')
if not frozen.exists():shutil.copyfile(manifest,frozen)
for name,key in (('graph.json','graph'),('spec.json','spec')):
    target=root/name
    if target.exists() and json.loads(target.read_text())!=config[key]:
        raise ValueError('Existing specification differs from the manifest')
    if not target.exists():write_json(target,config[key])
prepare(workspace/'data',workspace/'cache/bernstein-v1','CDs')
# Graph construction completes before either worker reads its cached arrays.
previous=Path.cwd()
try:
    import os
    os.chdir(workspace)
    cache=prepare_graph(GraphSpec(**config['graph']),'cache/bernstein-v1/CDs',
        'autoresearch/classic-261007-1451','cache/cds65-graph',a.device)
finally:os.chdir(previous)
print(json.dumps({'root':str(root),'graph_cache':str(cache),'prepared':True}),flush=True)
if a.launch:
    completed=list((root/'runs').glob('*/metrics.json'))
    if len(completed)==9:
        print('All nine artifacts already exist; run verify_cds65.py.',flush=True)
    elif list((root/'runs').glob('*')):
        raise ValueError('Partial evaluation exists; inspect its jobs before resuming')
    else:
        subprocess.run([sys.executable,str(workspace/'scripts/launch_cds65_frozen.py'),
                        '--root',str(root)],cwd=workspace,check=True)
