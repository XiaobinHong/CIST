"""Validate a log-opinion pool of raw spectral and propagated conditional evidence."""
import argparse
from pathlib import Path
import json
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cist.cds65_model import BackboneSpec
from cist.config import ResidualConfig
from cist.semantic_graph import GraphSpec,prepare_graph,load_graph_problem
from cist.graph_refined import DiffusionSpec,select_complete
from cist.data import split_nodes
p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2')
p.add_argument('--graph-file',required=True);p.add_argument('--run',required=True)
p.add_argument('--seed',type=int,default=11);p.add_argument('--source-run')
a=p.parse_args();torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
run=Path(a.run);run.mkdir(parents=True,exist_ok=True)
if a.source_run and not (run/'checkpoints').exists():
    (run/'checkpoints').symlink_to((Path(a.source_run)/'checkpoints').resolve(),target_is_directory=True)
graph=GraphSpec(**json.loads(Path(a.graph_file).read_text()))
cache=prepare_graph(graph,'cache/bernstein-v1/CDs','autoresearch/classic-261007-1451',
                    'cache/cds65-graph',a.device)
problem=load_graph_problem(cache,a.device)
residuals=[ResidualConfig(beta=b,ridge=r) for b,r in ((1.,.1),(1.,1.),(.1,.1))]
diffusions=[DiffusionSpec(alpha=alpha,steps=20,normalization='symmetric',proposal_mode='joint-innovation',
             postcalibration_ridge=.001,log_anchor_mix=power)
            for alpha in (.85,.95) for power in (0.,.1,.25,.5,1.,2.)]
select_complete(problem,split_nodes(problem[1],60),BackboneSpec(interaction=True),
                a.seed,run,cache,residuals,diffusions)
