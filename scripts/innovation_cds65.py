"""Reuse complete trained groups to validate conditional increments and calibration."""
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cist.cds65_model import BackboneSpec
from cist.config import ResidualConfig
from cist.semantic_graph import GraphSpec, prepare_graph, load_graph_problem
from cist.graph_refined import DiffusionSpec, select_complete
from cist.data import split_nodes

p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2')
p.add_argument('--graph-file',required=True);p.add_argument('--run',required=True)
p.add_argument('--seed',type=int,default=11);a=p.parse_args()
torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
graph=GraphSpec(**json.loads(Path(a.graph_file).read_text()))
cache=prepare_graph(graph,'cache/bernstein-v1/CDs','autoresearch/classic-261007-1451',
                    'cache/cds65-graph',a.device)
problem=load_graph_problem(cache,a.device);split=split_nodes(problem[1],60)
spec=BackboneSpec(interaction=True)
residuals=[ResidualConfig(beta=b,ridge=r,calibration_loss='brier') for b,r in
           ((1.,.1),(1.,.01),(1.,1.),(.1,.1))]
diffusions=[DiffusionSpec(alpha=alpha,steps=20,normalization='symmetric',
             proposal_mode='joint-innovation',postcalibration_ridge=ridge)
             for alpha in (.85,.95) for ridge in (None,.001)]
select_complete(problem,split,spec,a.seed,a.run,cache,residuals,diffusions)
