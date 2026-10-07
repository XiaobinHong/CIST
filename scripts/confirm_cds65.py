"""Confirm a development-selected full model on another model seed, split60 only."""
from pathlib import Path
import argparse
import json
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cist.cds65_model import BackboneSpec
from cist.config import ResidualConfig
from cist.semantic_graph import GraphSpec,prepare_graph,load_graph_problem
from cist.graph_refined import DiffusionSpec,select_complete
from cist.data import split_nodes
p=argparse.ArgumentParser();p.add_argument('--selected',required=True);p.add_argument('--run',required=True)
p.add_argument('--device',required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
torch.set_num_threads(3);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
selected=json.loads(Path(a.selected).read_text())
cache=prepare_graph(GraphSpec(**selected['graph_metadata']['graph_spec']),'cache/bernstein-v1/CDs',
                    'autoresearch/classic-261007-1451','cache/cds65-graph',a.device)
problem=load_graph_problem(cache,a.device)
select_complete(problem,split_nodes(problem[1],60),BackboneSpec(**selected['spec']),a.seed,a.run,cache,
                [ResidualConfig(**selected['residual'])],[DiffusionSpec(**selected['diffusion'])],
                selected['inner_folds'])
