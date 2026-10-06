import copy
import math
import random
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SpectralPredictor(nn.Module):
    """A single learned linear map shared by the three spectral windows."""
    def __init__(self, input_dim, classes, config):
        super().__init__()
        self.projection = nn.Linear(input_dim, config.width, bias=False)
        self.head = nn.Sequential(nn.LayerNorm(3 * config.width),
                                  nn.Linear(3 * config.width, config.hidden), nn.GELU(),
                                  nn.Dropout(config.dropout), nn.Linear(config.hidden, classes))

    def forward(self, bands):
        return self.head(self.projection(bands).flatten(1))


def train_predictor(bands, labels, train_ids, val_ids, classes, config, seed):
    if np.intersect1d(train_ids, val_ids).size:
        raise ValueError('Training and early-stopping labels overlap')
    set_seed(seed)
    model = SpectralPredictor(bands.shape[-1], classes, config).to(bands.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    y = torch.as_tensor(labels, dtype=torch.long, device=bands.device)
    validation = torch.as_tensor(val_ids, device=bands.device)
    best, best_state, best_epoch, stale = math.inf, None, 0, 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = np.random.default_rng(seed + epoch * 1009).permutation(train_ids)
        train_loss = 0.0
        for ids in np.array_split(order, math.ceil(len(order) / config.batch_size)):
            idx = torch.as_tensor(ids, device=bands.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bands[idx])
            if config.loss == 'cross_entropy':
                loss = F.cross_entropy(logits, y[idx])
            else:
                onehot = F.one_hot(y[idx], classes).float()
                loss = (logits.softmax(1) - onehot).square().sum(1).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss += float(loss.detach()) * len(ids)
        model.eval()
        with torch.no_grad():
            p = model(bands[validation]).softmax(1)
            target = F.one_hot(y[validation], classes).float()
            val_brier = float((p - target).square().sum(1).mean())
        history.append({'epoch': epoch, 'train_loss': train_loss / len(train_ids),
                        'validation_brier': val_brier})
        if val_brier < best - 1e-5:
            best, best_state, best_epoch, stale = val_brier, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_state is None or not math.isfinite(best):
        raise RuntimeError('No finite checkpoint')
    model.load_state_dict(best_state)
    model.eval()
    return model, {'best_epoch': best_epoch, 'validation_brier': best,
                   'training_seconds': time.perf_counter() - started, 'history': history,
                   'train_nodes': len(train_ids), 'early_stop_nodes': len(val_ids), 'seed': seed}


@torch.no_grad()
def outputs(model, bands, batch_size=2048):
    features, probabilities = [], []
    for batch in bands.split(batch_size):
        x = model.projection(batch).flatten(1)
        features.append(x)
        probabilities.append(model.head(x).softmax(1))
    return torch.cat(probabilities), torch.cat(features)
