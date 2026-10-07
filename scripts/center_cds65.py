"""Development-only semantic graph diagnostic with mean-centered cosine metric."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cist.data import split_nodes
from cist.pipeline import write_json
from cist.semantic_graph import (original_edges, adjacency_from_pairs, paired_knn,
                                 knn_adjacency, common_graph, read_raw)
p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2');a=p.parse_args()
torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
root=Path('autoresearch/classic-261007-1451');out=root/'knn_center';out.mkdir(exist_ok=True)
cache=Path('cache/bernstein-v1/CDs');labels=np.load(cache/'labels.npy');split=split_nodes(labels,60)
raw=[x-x.mean(0,keepdims=True) for x in read_raw(cache)]
edges=original_edges('data/CDs/nc_edges-nodeid.pt');cosines=[]
for x in raw:
    tensor=torch.nn.functional.normalize(torch.from_numpy(x).to(a.device),dim=1)
    values=[]
    for pairs in np.array_split(edges,max(1,len(edges)//32768)):
        values.append((tensor[pairs[:,0]]*tensor[pairs[:,1]]).sum(1).cpu().numpy())
    cosines.append(np.concatenate(values));del tensor
np.savez_compressed(root/'metric_graph'/'edge_cosines_center.npz',text=cosines[0],image=cosines[1])
base=np.load(root/'scout'/'candidate04_predictions.npz')['joint'].astype(np.float64)
target=np.zeros_like(base);target[split['train']]=np.eye(15)[labels[split['train']]]
trials=[]
for mix in (0.,.25,.5):
    path=out/f'neighbors_mix{mix:g}.npz'
    if path.exists():
        saved=np.load(path);ids,similarities=saved['ids'],saved['similarities']
    else:
        ids,similarities=paired_knn(*raw,mix,100,a.device)
        np.savez_compressed(path,ids=ids,similarities=similarities)
    for k in (5,15):
        semantic=knn_adjacency(ids,similarities,k,10.)
        for temperature in (2.,5.,10.,20.):
            weights=np.exp(np.clip(temperature*(.25*cosines[0]+.75*cosines[1]-.5),-25,25))
            original=adjacency_from_pairs(edges,weights,len(labels))
            for original_mix in (.5,.75):
                prop=common_graph(original,semantic,original_mix);entries=[]
                for alpha in (.85,.95):
                    posterior=base.copy()
                    for step in range(1,21):
                        posterior[split['train']]=target[split['train']]
                        posterior=alpha*(prop@posterior)+(1-alpha)*base
                        if step in (5,10,20):
                            entries.append({'text_mix':mix,'k':k,'temperature':10.,
                                'original_text_mix':.25,'original_temperature':temperature,
                                'original_mix':original_mix,'center_metric':True,'self_loop':.1,
                                'alpha':alpha,'steps':step,'validation_accuracy':float(np.mean(
                                    posterior[split['val']].argmax(1)==labels[split['val']]))})
                trials.extend(entries);write_json(out/'trials.json',trials)
                print(json.dumps({'best':max(entries,key=lambda r:r['validation_accuracy'])}),flush=True)
write_json(out/'selected.json',{'test_labels_read':False,'development_split':60,
                              'selected':max(trials,key=lambda r:r['validation_accuracy'])})
