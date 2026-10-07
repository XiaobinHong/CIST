"""Develop or evaluate the complete semantic-graph CIST variant."""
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
from cist.graph_refined import DiffusionSpec, select_complete, frozen_run, source_hashes
from cist.data import split_nodes, file_hash

p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:3')
p.add_argument('--graph-file',required=True);p.add_argument('--run',required=True)
p.add_argument('--seed',type=int,default=11);p.add_argument('--split',type=int,default=60)
p.add_argument('--inner-folds',type=int,default=5);p.add_argument('--spec-file')
p.add_argument('--frozen-file')
a=p.parse_args();torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False
torch.use_deterministic_algorithms(True)
graph=GraphSpec(**json.loads(Path(a.graph_file).read_text()))
cache=prepare_graph(graph,'cache/bernstein-v1/CDs','autoresearch/classic-261007-1451',
                    'cache/cds65-graph',a.device)
problem=load_graph_problem(cache,a.device);split=split_nodes(problem[1],a.split)
spec=BackboneSpec(interaction=True)
if a.spec_file:spec=BackboneSpec(**json.loads(Path(a.spec_file).read_text()))
if a.frozen_file:
    frozen=json.loads(Path(a.frozen_file).read_text())
    if asdict(graph)!=frozen['graph'] or asdict(spec)!=frozen['spec']:
        raise ValueError('Frozen specification differs')
    if source_hashes()!=frozen['source_sha256'] or a.inner_folds!=frozen['inner_folds']:
        raise ValueError('Frozen source or inner-fold count differs')
    frozen_run(problem,split,spec,ResidualConfig(**frozen['residual']),
        DiffusionSpec(**frozen['diffusion']),a.seed,a.split,a.run,cache,a.inner_folds,
        file_hash(a.frozen_file))
else:
    if a.split!=60:raise ValueError('Development must use split60')
    residuals=[ResidualConfig(beta=b,ridge=r,calibration_loss=loss) for b,r,loss in
        ((.1,.01,'brier'),(1.,.1,'brier'),(10.,.1,'brier'),(1.,.1,'nll'))]
    diffusions=[DiffusionSpec(alpha=alpha,steps=steps,normalization=normal) for alpha,steps,normal in
        ((.85,20,'random-walk'),(.95,20,'random-walk'),(.99,50,'random-walk'),(.85,20,'symmetric'),
         (.95,20,'symmetric'),(.99,50,'symmetric'))]
    select_complete(problem,split,spec,a.seed,a.run,cache,residuals,diffusions,a.inner_folds)
