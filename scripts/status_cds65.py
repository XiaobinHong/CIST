"""Compact authoritative status from completed JSON records and live trials."""
from pathlib import Path
import json
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--match',default='');parser.add_argument('--compact',action='store_true')
args=parser.parse_args()
root=Path('autoresearch/classic-261007-1451')
rows=[]
for run in sorted((root/'full').glob('*seed*')):
    if args.match not in run.name:continue
    path=run/'trials.json'
    if not path.exists():continue
    records=json.loads(path.read_text())
    best=max(records,key=lambda r:r['validation']['accuracy'])
    rows.append({'run':run.name,'trials':len(records),'terminal':(run/'selected.json').exists(),
                 'best_accuracy':best['validation']['accuracy'],'diffusion':best['diffusion'],
                 'residual':best['residual'],'weights':best['weights']})
for folder in ('knn_center','knn','harmonic'):
    paths=[root/folder/'selected.json'] if folder!='knn' else list((root/folder).glob('selected_worker*.json'))
    for path in paths:
        if path.exists():rows.append({'diagnostic':str(path.relative_to(root)),**json.loads(path.read_text())})
if args.match:rows=[r for r in rows if 'run' in r]
if args.compact:rows=[{k:v for k,v in r.items() if k in ('run','trials','terminal','best_accuracy','weights')}
                     for r in rows if 'run' in r]
print(json.dumps(rows,indent=2),flush=True)
