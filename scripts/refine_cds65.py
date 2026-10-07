"""Development-only graph correction/smoothing search for spectral predictions."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import scipy.sparse as sp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cist.data import split_nodes
from cist.pipeline import write_json

p=argparse.ArgumentParser();p.add_argument('--output',default='autoresearch/classic-261007-1451')
a=p.parse_args();root=Path(a.output)
labels=np.load('cache/bernstein-v1/CDs/labels.npy');split=split_nodes(labels,60)
lap=sp.load_npz('cache/bernstein-v1/CDs/laplacian.npz')
adj=sp.eye(len(labels),format='csr')-lap
target=np.zeros((len(labels),15));target[split['train']]=np.eye(15)[labels[split['train']]]
candidates=sorted([json.loads(path.read_text()) for path in (root/'scout').glob('candidate*.json')],
                  key=lambda r:r['validation']['accuracy'],reverse=True)[:4]
out=root/'refine';out.mkdir(exist_ok=True)
for candidate in candidates:
    i=candidate['candidate'];path=out/f'candidate{i:02d}.json'
    if path.exists():continue
    base=np.load(root/'scout'/f'candidate{i:02d}_predictions.npz')['joint'].astype(np.float64)
    trials=[]
    for alpha in (.1,.3,.5,.7,.85,.95,.99):
        result=base.copy()
        for step in range(1,51):
            result[split['train']]=target[split['train']]
            result=alpha*(adj@result)+(1-alpha)*base
            if step in (1,2,5,10,20,50):
                trials.append({'family':'clamped-posterior','alpha':alpha,'steps':step,
                    'validation_accuracy':float(np.mean(result[split['val']].argmax(1)==labels[split['val']]))})
        error=target.copy();error[split['train']]-=base[split['train']]
        correction=error.copy()
        for step in range(1,51):
            correction=alpha*(adj@correction)+(1-alpha)*error
            if step in (2,10,50):
                for scale in (.5,1.,2.,4.,8.):
                    corrected=base+scale*correction
                    trials.append({'family':'graph-residual','alpha':alpha,'steps':step,'scale':scale,
                        'validation_accuracy':float(np.mean(corrected[split['val']].argmax(1)==labels[split['val']]))})
    best=max(trials,key=lambda r:r['validation_accuracy'])
    write_json(path,{'candidate':i,'development_split':60,'test_labels_read':False,'best':best,'trials':trials})
    print(json.dumps({'candidate':i,'best':best}),flush=True)
