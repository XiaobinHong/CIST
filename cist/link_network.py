"""CIST modality branches for undirected link prediction."""
import copy
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .network import set_seed


class SpectralLinkPredictor(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        self.width = config.width
        self.projection = nn.Linear(input_dim, config.width, bias=False)
        self.head = nn.Sequential(nn.LayerNorm(6 * config.width),
                                  nn.Linear(6 * config.width, config.hidden), nn.GELU(),
                                  nn.Dropout(config.dropout), nn.Linear(config.hidden, 1))

    def pair_features(self, nodes, pairs):
        u = nodes[pairs[:, 0]].reshape(-1, 3, self.width)
        v = nodes[pairs[:, 1]].reshape(-1, 3, self.width)
        return torch.stack(((u-v).abs(), u*v), dim=2).flatten(1)

    def forward(self, bands, pairs):
        left = self.projection(bands[pairs[:, 0]])
        right = self.projection(bands[pairs[:, 1]])
        left, right = left.reshape(-1, 3, self.width), right.reshape(-1, 3, self.width)
        features = torch.stack(((left-right).abs(), left*right), dim=2).flatten(1)
        return self.head(features).flatten()


def train_link(bands, records, train_ids, val_ids, config, seed):
    if np.intersect1d(train_ids, val_ids).size:
        raise ValueError('Link training and early-stopping pair IDs overlap')
    set_seed(seed)
    device = bands.device
    pairs = torch.as_tensor(records[:, :2], dtype=torch.long, device=device)
    labels = torch.as_tensor(records[:, 2], dtype=torch.float32, device=device)
    validation = torch.as_tensor(val_ids, dtype=torch.long, device=device)
    model = SpectralLinkPredictor(bands.shape[-1], config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    best, state, best_epoch, stale = math.inf, None, 0, 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = np.random.default_rng(seed + epoch * 1009).permutation(train_ids)
        average = 0.0
        for batch in np.array_split(order, math.ceil(len(order)/config.batch_size)):
            ids = torch.as_tensor(batch, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bands, pairs[ids])
            loss = (F.binary_cross_entropy_with_logits(logits, labels[ids])
                    if config.loss == 'cross_entropy' else
                    (logits.sigmoid() - labels[ids]).square().mean())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            average += float(loss.detach()) * len(batch)
        model.eval()
        with torch.no_grad():
            logits = model(bands, pairs[validation])
            val_nll = float(F.binary_cross_entropy_with_logits(logits, labels[validation]))
        history.append({'epoch': epoch, 'train_loss': average / len(train_ids),
                        'validation_nll': val_nll})
        if val_nll < best - 1e-5:
            best, state, best_epoch, stale = val_nll, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    if state is None or not math.isfinite(best):
        raise RuntimeError('No finite link checkpoint')
    model.load_state_dict(state)
    model.eval()
    return model, {'best_epoch': best_epoch, 'validation_nll': best,
                   'training_seconds': time.perf_counter()-started, 'history': history,
                   'train_pairs': len(train_ids), 'early_stop_pairs': len(val_ids), 'seed': seed}


@torch.no_grad()
def link_outputs(model, bands, records, node_batch=4096, pair_batch=2048):
    nodes = torch.cat([model.projection(batch).flatten(1)
                       for batch in bands.split(node_batch)])
    features, probabilities = [], []
    for pairs in np.array_split(records[:, :2], math.ceil(len(records)/pair_batch)):
        ids = torch.as_tensor(pairs, dtype=torch.long, device=bands.device)
        x = model.pair_features(nodes, ids)
        features.append(x)
        probabilities.append(model.head(x).flatten().sigmoid())
    return torch.cat(probabilities).double(), torch.cat(features)
