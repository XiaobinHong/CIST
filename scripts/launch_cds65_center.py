"""Full validation of the two strongest centered-metric graph hypotheses."""
from dataclasses import asdict
from pathlib import Path
import json
import os
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cist.semantic_graph import GraphSpec
root=Path(__file__).resolve().parents[1]
out=root/'autoresearch/classic-261007-1451/full';jobs=[]
graphs=[GraphSpec(text_mix=0.,k=5,temperature=10.,original_temperature=10.,original_mix=.5,center_metric=True),
        GraphSpec(text_mix=.25,k=15,temperature=10.,original_temperature=5.,original_mix=.75,center_metric=True)]
for number,(graph,gpu) in enumerate(zip(graphs,(2,3))):
    name=f'center{number}_seed11';graphfile=out/f'center{number}.json'
    graphfile.write_text(json.dumps(asdict(graph),indent=2))
    run=out/name;logpath=out/f'{name}.log'
    command=[sys.executable,'scripts/logpool_cds65.py','--graph-file',str(graphfile),
             '--device',f'cuda:{gpu}','--run',str(run)]
    with logpath.open('a') as log:
        process=subprocess.Popen(command,cwd=root,env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'),
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    jobs.append({'pid':process.pid,'gpu':gpu,'command':command,'log':str(logpath),'run':str(run)})
(out/'center_jobs.json').write_text(json.dumps(jobs,indent=2));print(json.dumps(jobs),flush=True)
