"""Development-only probes: assess representation capacity and graph residual fit."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cist.data import split_nodes

parser = argparse.ArgumentParser()
parser.add_argument('--output', default='autoresearch/classic-261007-1451/graph_probe.json')
args = parser.parse_args()
cache = Path('cache/bernstein-v1/CDs')
labels = np.load(cache/'labels.npy')
split = split_nodes(labels, 60)
classes = int(labels[split['train']].max())+1
lap = sp.load_npz(cache/'laplacian.npz')
adj = sp.eye(len(labels), format='csr')-lap
target = np.zeros((len(labels), classes))
target[split['train']] = np.eye(classes)[labels[split['train']]]
scores = []
for alpha in (.1,.3,.5,.7,.85,.95,.99):
    started=time.perf_counter()
    p=target.copy()
    for step in range(1,101):
        p=alpha*(adj@p)+(1-alpha)*target
        if step in (1,2,5,10,20,50,100):
            acc=float(np.mean(p[split['val']].argmax(1)==labels[split['val']]))
            scores.append({'probe':'graph-label-resolvent','alpha':alpha,'steps':step,
                           'validation_accuracy':acc,'seconds':time.perf_counter()-started})
best=max(scores,key=lambda v:v['validation_accuracy'])
out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps({'development_split':60,'test_labels_read':False,'scores':scores,'best':best},indent=2))
print(json.dumps({'best':best,'output':str(out)}),flush=True)
