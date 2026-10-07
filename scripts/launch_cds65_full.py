"""Start complete validation runs, saving independent process manifests."""
from dataclasses import asdict
from pathlib import Path
import json
import os
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cist.semantic_graph import GraphSpec

root=Path(__file__).resolve().parents[1]
out=root/'autoresearch/classic-261007-1451/full';out.mkdir(parents=True,exist_ok=True)
graphs=[GraphSpec(k=5,original_temperature=10.,original_mix=.75),
        GraphSpec(k=15,original_temperature=10.,original_mix=.5)]
jobs=[]
for number,(graph,gpu) in enumerate(zip(graphs,(2,3))):
    graphfile=out/f'graph{number}.json';graphfile.write_text(json.dumps(asdict(graph),indent=2))
    run=out/f'graph{number}_seed11'
    logpath=out/f'graph{number}_seed11.log'
    command=[sys.executable,'scripts/full_cds65.py','--graph-file',str(graphfile),
             '--device',f'cuda:{gpu}','--run',str(run)]
    with logpath.open('a') as log:
        process=subprocess.Popen(command,cwd=root,env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'),
             stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    jobs.append({'pid':process.pid,'gpu':gpu,'command':command,'log':str(logpath),'run':str(run)})
(out/'jobs.json').write_text(json.dumps(jobs,indent=2));print(json.dumps(jobs),flush=True)
