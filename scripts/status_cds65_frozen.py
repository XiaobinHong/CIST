"""Report completed frozen runs without treating a partial matrix as acceptance."""
from pathlib import Path
import argparse
import json
p=argparse.ArgumentParser();p.add_argument('--root',default='results/cds65_frozen');a=p.parse_args()
root=Path(a.root);records=[]
for path in sorted((root/'runs').glob('*/metrics.json')):
    r=json.loads(path.read_text())
    records.append({'split':r['split_seed'],'seed':r['seed'],'accuracy':r['test']['accuracy'],
                    'macro_f1':r['test']['macro_f1'],'weights':r['weights']})
print(json.dumps({'completed':len(records),'required':9,'runs':records},indent=2),flush=True)
