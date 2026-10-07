"""Early read-only check of a completed frozen run's actual GPU inference."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cist.semantic_graph import load_graph_problem
from cist.graph_refined import reload_final,source_hashes
from cist.data import file_hash
from cist.pipeline import write_json
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--device',default='cuda:2')
a=p.parse_args();torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False
torch.use_deterministic_algorithms(True)
run=Path(a.run);record=json.loads((run/'metrics.json').read_text())
if record['source_sha256']!=source_hashes():raise ValueError('Frozen source differs')
problem=load_graph_problem(record['graph_cache'],a.device);pred=reload_final(problem,run)
test=np.load(run/'test_predictions.npz')
error=float(np.max(np.abs(pred[test['ids']]-test['probabilities'])))
if error>1e-12:raise ValueError(f'Reloaded probabilities differ: {error}')
audit={'run':str(run),'reload_max_absolute_difference':error,'frozen_sha256':record['frozen_sha256'],
       'test_predictions_sha256':file_hash(run/'test_predictions.npz')}
write_json(run/'reload_audit.json',audit);print(json.dumps(audit),flush=True)
