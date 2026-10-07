"""Freeze a development-selected full CIST configuration before acceptance tests."""
from pathlib import Path
from dataclasses import asdict
from datetime import datetime,timezone
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cist.graph_refined import source_hashes,DiffusionSpec
from cist.semantic_graph import GraphSpec
from cist.pipeline import write_json
p=argparse.ArgumentParser();p.add_argument('--selected',required=True);p.add_argument('--root',required=True)
a=p.parse_args();root=Path(a.root)
if (root/'frozen.json').exists():raise ValueError('Existing frozen configuration is immutable; use a new root')
selected=json.loads(Path(a.selected).read_text())
if selected['development_split']!=60 or selected.get('test_labels_read') is not False:
    raise ValueError('Selection is not development-only')
config={'model_version':selected['model_version'],'spec':selected['spec'],'residual':selected['residual'],
        'diffusion':asdict(DiffusionSpec(**selected['diffusion'])),'inner_folds':selected['inner_folds'],
        'graph':asdict(GraphSpec(**selected['graph_metadata']['graph_spec'])),
        'selection_file':str(Path(a.selected).resolve()),'validation':selected['validation'],
        'source_sha256':source_hashes(),'frozen_at':datetime.now(timezone.utc).isoformat(),
        'evaluation_splits':[71,72,73],'model_seeds':[11,22,33],'minimum_mean_accuracy':.65}
write_json(root/'frozen.json',config);write_json(root/'graph.json',config['graph']);write_json(root/'spec.json',config['spec'])
print(json.dumps(config),flush=True)
