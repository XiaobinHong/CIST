"""Select backbone capacity on split60 validation; never score test nodes."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cist.cds65_model import BackboneSpec, train_backbone, outputs
from cist.data import load_problem, split_nodes
from cist.calibration import metrics
from cist.pipeline import write_json

p=argparse.ArgumentParser()
p.add_argument('--worker',type=int,default=0)
p.add_argument('--workers',type=int,default=2)
p.add_argument('--device',default='cuda:2')
p.add_argument('--output',default='autoresearch/classic-261007-1451')
a=p.parse_args();torch.set_num_threads(3)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
inputs,labels,lap,meta=load_problem('data','cache/bernstein-v1','CDs',a.device)
split=split_nodes(labels,60)
specs=[
    dict(depth=1,dropout=.2,weight_decay=.0001),
    dict(depth=1,dropout=.5),
    dict(depth=2,dropout=.5),
    dict(depth=2,dropout=.7),
    dict(depth=2,dropout=.5,interaction=True),
    dict(depth=2,dropout=.7,interaction=True),
    dict(depth=2,dropout=.5,band_norm=True),
    dict(depth=2,dropout=.5,band_norm=True,interaction=True),
    dict(depth=2,dropout=.5,lr=.0003,weight_decay=.01),
    dict(depth=1,dropout=.5,lr=.0003,weight_decay=.01),
    dict(depth=2,dropout=.5,width=256,hidden=512),
    dict(depth=2,dropout=.5,label_smoothing=.1),
    dict(depth=3,dropout=.5,label_smoothing=.05),
    dict(depth=2,dropout=.5,auxiliary_weight=0.),
    dict(depth=2,dropout=.5,auxiliary_weight=1.),
    dict(depth=2,dropout=.5,selection='nll'),
]
root=Path(a.output)/'scout';root.mkdir(parents=True,exist_ok=True)
for index,kw in enumerate(specs):
    if index%a.workers!=a.worker:continue
    path=root/f'candidate{index:02d}.json'
    if path.exists():continue
    spec=BackboneSpec(**kw)
    model,info=train_backbone(inputs,labels,split['train'],split['val'],meta['classes'],spec,11)
    joint,modal,raw=outputs(model,inputs)
    score=metrics(joint[split['val']].cpu().numpy(),labels[split['val']])
    record={'candidate':index,'spec':asdict(spec),'validation':score,'training':info,
            'metadata':meta,'development_split':60,'development_seed':11,'test_labels_read':False}
    write_json(path,record)
    torch.save(model.state_dict(),root/f'candidate{index:02d}.pt')
    np.savez_compressed(root/f'candidate{index:02d}_predictions.npz',joint=joint.cpu().numpy(),
                         text=modal[0].cpu().numpy(),image=modal[1].cpu().numpy())
    print(json.dumps({'candidate':index,'validation':score,'seconds':info['seconds']}),flush=True)
    del model,joint,modal,raw
