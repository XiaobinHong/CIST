"""Trainable multimodal spectral backbone for CIST capacity optimization.

Unimodal heads read only their own projected graph bands. A joint anchor shares
the projections and learns complementary interactions; correction functions
continue to use the full, unnormalized spectral coordinates.
"""
from dataclasses import dataclass
import copy
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .network import set_seed


@dataclass(frozen=True)
class BackboneSpec:
    width: int = 128
    hidden: int = 256
    dropout: float = .5
    lr: float = .001
    weight_decay: float = .001
    epochs: int = 100
    patience: int = 15
    batch_size: int = 512
    depth: int = 2
    interaction: bool = False
    band_norm: bool = False
    auxiliary_weight: float = .25
    label_smoothing: float = 0.
    selection: str = 'accuracy'


def head(size, classes, spec):
    blocks = [nn.LayerNorm(size)]
    for _ in range(spec.depth):
        blocks += [nn.Linear(size, spec.hidden), nn.GELU(), nn.Dropout(spec.dropout)]
        size = spec.hidden
    return nn.Sequential(*blocks, nn.Linear(size, classes))


class MultimodalSpectralBackbone(nn.Module):
    def __init__(self, input_dim, bands, classes, spec):
        super().__init__()
        self.spec = spec
        self.projections = nn.ModuleList([nn.Linear(input_dim, spec.width, bias=False) for _ in range(2)])
        self.norms = nn.ModuleList([nn.LayerNorm(spec.width) if spec.band_norm else nn.Identity() for _ in range(2)])
        dim = bands * spec.width
        self.modality_heads = nn.ModuleList([head(dim, classes, spec) for _ in range(2)])
        self.joint_head = head(dim * (4 if spec.interaction else 2), classes, spec)

    def forward(self, inputs):
        raw = [self.projections[m](inputs[m]).flatten(1) for m in range(2)]
        normalized = [self.norms[m](self.projections[m](inputs[m])).flatten(1) for m in range(2)]
        logits = [self.modality_heads[m](normalized[m]) for m in range(2)]
        parts = normalized + ([normalized[0] * normalized[1],
                               torch.abs(normalized[0]-normalized[1])] if self.spec.interaction else [])
        return self.joint_head(torch.cat(parts,1)), logits, raw


def train_backbone(inputs, labels, train_ids, val_ids, classes, spec, seed):
    if np.intersect1d(train_ids, val_ids).size:
        raise ValueError('Training and selection labels overlap')
    set_seed(seed)
    model = MultimodalSpectralBackbone(inputs[0].shape[-1], inputs[0].shape[1], classes, spec).to(inputs[0].device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    ys = torch.as_tensor(labels[train_ids],device=inputs[0].device,dtype=torch.long)
    vy = torch.as_tensor(labels[val_ids],device=inputs[0].device,dtype=torch.long)
    train = torch.as_tensor(train_ids,device=inputs[0].device)
    val = torch.as_tensor(val_ids,device=inputs[0].device)
    best, state, stale, best_epoch = None, None, 0, 0
    history = []
    started = time.perf_counter()
    for epoch in range(1,spec.epochs+1):
        model.train()
        order = np.random.default_rng(seed+epoch*1009).permutation(len(train_ids))
        for positions in np.array_split(order, math.ceil(len(order)/spec.batch_size)):
            ids = train[positions]
            optimizer.zero_grad(set_to_none=True)
            joint, logits, _ = model([x[ids] for x in inputs])
            loss = F.cross_entropy(joint,ys[positions],label_smoothing=spec.label_smoothing)
            if spec.auxiliary_weight:
                loss += spec.auxiliary_weight * sum(F.cross_entropy(p,ys[positions],
                    label_smoothing=spec.label_smoothing) for p in logits)/2
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            p=model([x[val] for x in inputs])[0].softmax(1)
            acc=float((p.argmax(1)==vy).double().mean())
            nll=float(F.nll_loss(p.clamp_min(1e-8).log(),vy))
            brier=float((p-F.one_hot(vy,classes)).square().sum(1).mean())
        key=(-acc,nll) if spec.selection=='accuracy' else (nll,-acc)
        history.append({'epoch':epoch,'validation_accuracy':acc,'validation_nll':nll,'validation_brier':brier})
        if best is None or key<best:
            best,state,stale,best_epoch=key,copy.deepcopy(model.state_dict()),0,epoch
        else:
            stale+=1
            if stale>=spec.patience:
                break
    model.load_state_dict(state);model.eval()
    return model,{'best_epoch':best_epoch,'history':history,'seconds':time.perf_counter()-started,
                  'train_nodes':len(train_ids),'selection_nodes':len(val_ids),'seed':seed}


@torch.no_grad()
def outputs(model,inputs,batch_size=2048):
    joint, modal, raw = [], [[],[]], [[],[]]
    for start in range(0,len(inputs[0]),batch_size):
        j,p,x=model([v[start:start+batch_size] for v in inputs])
        joint.append(j.softmax(1))
        for m in range(2):
            modal[m].append(p[m].softmax(1));raw[m].append(x[m])
    return torch.cat(joint),[torch.cat(v) for v in modal],[torch.cat(v) for v in raw]
