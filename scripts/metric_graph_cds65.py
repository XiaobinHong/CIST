"""Validation-only tuning of a common graph metric from paired modal features.

Edge weights use only original text/image features, never node labels. Existing
edges are retained and symmetric. Label seeds/prediction clamps use split60
training IDs only. This diagnostic chooses a graph before full CIST refitting.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import scipy.sparse as sp
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cist.data import split_nodes
from cist.pipeline import write_json

p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2')
p.add_argument('--output',default='autoresearch/classic-261007-1451')
a=p.parse_args();torch.set_num_threads(3)
root=Path(a.output);out=root/'metric_graph';out.mkdir(parents=True,exist_ok=True)
cache=Path('cache/bernstein-v1/CDs')
labels=np.load(cache/'labels.npy');split=split_nodes(labels,60)
edges=np.asarray(torch.load('data/CDs/nc_edges-nodeid.pt',weights_only=True),dtype=np.int64)
edges=np.unique(np.sort(edges,axis=1),axis=0)
cosines=[]
for modality in ('text','image'):
    x=torch.from_numpy(np.load(cache/f'{modality}_bands.npy').sum(1)).to(a.device)
    x=torch.nn.functional.normalize(x,dim=1)
    values=[]
    for pair in np.array_split(edges, max(1,len(edges)//32768)):
        values.append((x[pair[:,0]]*x[pair[:,1]]).sum(1).cpu().numpy())
    cosines.append(np.concatenate(values));del x
np.savez_compressed(out/'edge_cosines.npz',text=cosines[0],image=cosines[1])
scores=sorted([json.loads(p.read_text()) for p in (root/'scout').glob('candidate*.json')],
              key=lambda v:v['validation']['accuracy'],reverse=True)
best_candidate=scores[0]['candidate']
base=np.load(root/'scout'/f'candidate{best_candidate:02d}_predictions.npz')['joint'].astype(np.float64)
target=np.zeros_like(base);target[split['train']]=np.eye(15)[labels[split['train']]]
trials=[]
for mix in (0.,.25,.5,.75,1.):
    sim=mix*cosines[0]+(1-mix)*cosines[1]
    for temperature in (2.,5.,10.,20.,40.):
        weights=np.exp(np.clip(temperature*(sim-.5),-25,25)).astype(np.float64)
        u,v=edges.T;ids=np.arange(len(labels))
        adj=sp.coo_matrix((np.r_[weights,weights,np.ones(len(labels))],
             (np.r_[u,v,ids],np.r_[v,u,ids])),shape=(len(labels),len(labels))).tocsr()
        degree=np.asarray(adj.sum(1)).ravel()
        norm=sp.diags(1/np.sqrt(degree));prop=norm@adj@norm
        entries=[]
        for alpha in (.3,.6,.85,.95):
            posterior=base.copy();prior=target.copy()
            for step in range(1,21):
                posterior[split['train']]=target[split['train']]
                posterior=alpha*(prop@posterior)+(1-alpha)*base
                prior=alpha*(prop@prior)+(1-alpha)*target
                if step in (1,2,5,10,20):
                    for family,x in (('posterior',posterior),('label-prior',prior)):
                        entries.append({'family':family,'text_mix':mix,'temperature':temperature,
                            'alpha':alpha,'steps':step,'validation_accuracy':float(np.mean(
                                x[split['val']].argmax(1)==labels[split['val']]))})
        best=max(entries,key=lambda e:e['validation_accuracy']);trials.extend(entries)
        write_json(out/'trials.json',trials)
        print(json.dumps({'mix':mix,'temperature':temperature,'best':best}),flush=True)
write_json(out/'selected.json',{'development_split':60,'test_labels_read':False,
    'graph_weights_label_free':True,'backbone_candidate':best_candidate,
    'selected':max(trials,key=lambda e:e['validation_accuracy'])})
