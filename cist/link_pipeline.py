"""Nested CIST link fits on an edge-held-out graph."""
from dataclasses import asdict, dataclass
from pathlib import Path
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold
import torch
from .link_network import SpectralLinkPredictor, train_link, link_outputs
from .link_calibration import candidate, fit_alpha, mix, metrics
from .link_data import hard_test_pairs, load_reddit
from .legacy_residual_v1 import Moments, fit_residual, correction, symmetric
from .pipeline import audit_partition, emit, write_json


@dataclass
class LinkBranch:
    target: int
    half: int
    base: torch.Tensor
    reference: torch.Tensor
    source: torch.Tensor
    moments: Moments
    state: dict
    network_info: dict
    base_ids: np.ndarray
    residual_ids: np.ndarray


def fit_branches(bands, records, train_ids, val_ids, config, seed, forbidden=()):
    branches = []
    splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    for half, (bp, rp) in enumerate(splitter.split(train_ids, records[train_ids, 2])):
        base_ids, residual_ids = train_ids[bp], train_ids[rp]
        audit_partition(train_ids, base_ids, residual_ids, forbidden)
        probabilities, features, states, infos = [], [], [], []
        for target in range(2):
            model, info = train_link(bands[target], records, base_ids, val_ids, config,
                                     seed + half*17 + target*101)
            p, x = link_outputs(model, bands[target], records)
            probabilities.append(p)
            features.append(x)
            states.append({key: value.cpu().clone() for key, value in model.state_dict().items()})
            infos.append(info)
            emit('link_network_fit', target=target, half=half, seed=seed,
                 best_epoch=info['best_epoch'], seconds=round(info['training_seconds'], 2))
            del model
        h = torch.cat(features, dim=1).double()
        ids = torch.as_tensor(residual_ids, device=h.device)
        gram = symmetric(h[ids].T @ h[ids] / len(ids))
        width = features[0].shape[1]
        for target in range(2):
            residual = torch.as_tensor(records[residual_ids, 2], dtype=torch.float64,
                                       device=h.device) - probabilities[target][ids]
            cross = h[ids].T @ residual.unsqueeze(1) / len(ids)
            if target:
                order = torch.cat((torch.arange(width, 2*width, device=h.device),
                                   torch.arange(width, device=h.device)))
                moments = Moments(gram[order][:, order], torch.zeros_like(gram), cross[order],
                                  float(residual.square().mean()/2), width)
            else:
                moments = Moments(gram, torch.zeros_like(gram), cross,
                                  float(residual.square().mean()/2), width)
            branches.append(LinkBranch(target, half, probabilities[target], features[target],
                                       features[1-target], moments, states[target], infos[target],
                                       base_ids, residual_ids))
        del h
    return branches


def fit_outer(bands, records, val_ids, config, seed):
    train_ids = np.arange(6000)
    folds = []
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed+20261001)
    for fold, (fp, cp) in enumerate(splitter.split(train_ids, records[train_ids, 2])):
        cal_ids = train_ids[cp]
        branches = fit_branches(bands, records, train_ids[fp], val_ids, config,
                                seed+fold*1009, forbidden=cal_ids)
        folds.append((cp, cal_ids, branches))
        emit('link_outer_fold_fit', fold=fold, calibration_pairs=len(cal_ids))
    return folds


def solutions(branches, config, diagnostics=False):
    if config.beta != 0:
        raise ValueError('Link residual regression currently uses beta=0')
    return [fit_residual(branch.moments, config, compute_band_gains=diagnostics)
            for branch in branches]


@torch.no_grad()
def components(branches, fitted, ids):
    if len(branches) != 4:
        raise ValueError('Expected four link branches')
    index = torch.as_tensor(ids, device=branches[0].base.device)
    base = torch.stack([b.base[index] for b in branches]).mean(0)
    delta = torch.stack([correction(b.reference, b.source, s, ids).flatten()
                         for b, s in zip(branches, fitted)]).mean(0)
    return base, candidate(base, delta), delta


def oof_components(folds, config):
    device = folds[0][2][0].base.device
    base = torch.empty(6000, dtype=torch.float64, device=device)
    proposed, delta = torch.empty_like(base), torch.empty_like(base)
    visited = np.zeros(6000, dtype=bool)
    for positions, ids, branches in folds:
        if visited[positions].any():
            raise ValueError('Repeated outer calibration pair')
        base[positions], proposed[positions], delta[positions] = components(
            branches, solutions(branches, config), ids)
        visited[positions] = True
    if not visited.all():
        raise ValueError('Uncovered outer calibration pair')
    return base, proposed, delta


def save_branches(directory, branches, fitted, prefix):
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    summaries = []
    for branch, solution in zip(branches, fitted):
        stem = f'{prefix}_half{branch.half}_target{branch.target}'
        torch.save({'network': branch.state,
                    'reference_coefficient': solution.reference.cpu(),
                    'source_coefficient': solution.source.cpu(),
                    'reference_only_coefficient': solution.reference_only.cpu(),
                    'conditioning': solution.conditioning.cpu(),
                    'conditional_cross': solution.conditional_cross.cpu(),
                    'conditional_gram': solution.conditional_gram.cpu()}, destination / f'{stem}.pt')
        np.savez_compressed(destination / f'{stem}_ids.npz', base=branch.base_ids,
                            residual=branch.residual_ids)
        summaries.append({'target': branch.target, 'half': branch.half,
                          'base_pairs': len(branch.base_ids), 'residual_pairs': len(branch.residual_ids),
                          'network': branch.network_info, 'residual': solution.diagnostics})
    write_json(destination / f'{prefix}_audit.json', summaries)
    return summaries


@torch.no_grad()
def predict_new_pairs(bands, records, branches, fitted, config):
    probs, deltas = [], []
    for branch, solution in zip(branches, fitted):
        model = SpectralLinkPredictor(bands[branch.target].shape[-1], config).to(bands[0].device)
        model.load_state_dict(branch.state)
        model.eval()
        base, t = link_outputs(model, bands[branch.target], records)
        other = SpectralLinkPredictor(bands[1-branch.target].shape[-1], config).to(bands[0].device)
        # The opposite modality model is trained on the same inner base half.
        peer = next(b for b in branches if b.half == branch.half and b.target == 1-branch.target)
        other.load_state_dict(peer.state)
        other.eval()
        _, s = link_outputs(other, bands[1-branch.target], records)
        probs.append(base)
        deltas.append(correction(t, s, solution).flatten())
    anchor = torch.stack(probs).mean(0)
    delta = torch.stack(deltas).mean(0)
    return anchor, candidate(anchor, delta), delta


def evaluate_run(problem, seed, network, residual, run, provenance):
    bands, split, meta = problem
    run = Path(run)
    if (run / 'metrics.json').exists():
        old = __import__('json').loads((run / 'metrics.json').read_text())
        if old['network'] != asdict(network) or old['residual'] != asdict(residual):
            raise ValueError('Existing link run uses a different frozen configuration')
        emit('skip_completed_link_run', run=str(run))
        return old
    run.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    records = np.concatenate((split['train'], split['val'], split['test']))
    val_ids = np.arange(6000, 10000)
    folds = fit_outer(bands, records, val_ids, network, seed)
    ob, op, od = oof_components(folds, residual)
    alpha, calibration = fit_alpha(ob, op, records[:6000, 2], residual)
    final = fit_branches(bands, records, np.arange(6000), val_ids, network, seed+7001)
    fitted = solutions(final, residual, diagnostics=True)
    result = {**meta, **provenance, 'run_seed': seed, 'network': asdict(network),
              'residual': asdict(residual), 'alpha': alpha, 'calibration': calibration,
              'model_version': 'CIST-link-joint-v1', 'negative_sampling': 'uniform true nonedges, balanced'}
    for name, indices in (('validation', val_ids), ('test', np.arange(10000, 12000))):
        base, proposed, delta = components(final, fitted, indices)
        probabilities = mix(base, proposed, alpha).cpu().numpy()
        values = records[indices]
        result[name] = metrics(probabilities, values[:, 2])
        result['anchor_'+name] = metrics(base.cpu().numpy(), values[:, 2])
        np.savez_compressed(run / f'{name}_predictions.npz', pairs=values[:, :2],
                            labels=values[:, 2], probabilities=probabilities,
                            base=base.cpu().numpy(), proposed=proposed.cpu().numpy(),
                            delta=delta.cpu().numpy())
    _, _, _, full_edges, _, _ = load_reddit(meta['data_path'].rsplit('/', 1)[0], meta['dataset'])
    hard, hard_stats = hard_test_pairs(split, full_edges, meta['nodes'], seed+3000)
    hb, hp, hd = predict_new_pairs(bands, hard, final, fitted, network)
    hard_prob = mix(hb, hp, alpha).cpu().numpy()
    result['hard_test'] = metrics(hard_prob, hard[:, 2])
    result['hard_test_pairs'] = len(hard)
    result['hard_negative_protocol'] = hard_stats
    result['anchor_hard_test'] = metrics(hb.cpu().numpy(), hard[:, 2])
    np.savez_compressed(run / 'hard_test_predictions.npz', pairs=hard[:, :2], labels=hard[:, 2],
                        probabilities=hard_prob, base=hb.cpu().numpy(),
                        proposed=hp.cpu().numpy(), delta=hd.cpu().numpy())
    result['branches'] = save_branches(run / 'checkpoints', final, fitted, 'final')
    for fold, (_, _, branches) in enumerate(folds):
        save_branches(run / 'checkpoints', branches, solutions(branches, residual), f'outer{fold}')
    np.savez_compressed(run / 'outer_folds.npz',
                        **{f'cal_{f}': ids for f, (_, ids, _) in enumerate(folds)},
                        **{f'fit_{f}': np.setdiff1d(np.arange(6000), ids)
                           for f, (_, ids, _) in enumerate(folds)})
    np.savez_compressed(run / 'oof_predictions.npz', labels=records[:6000, 2],
                        base=ob.cpu().numpy(), proposed=op.cpu().numpy(),
                        probabilities=mix(ob, op, alpha).cpu().numpy(), delta=od.cpu().numpy())
    np.savez_compressed(run / 'split.npz', **split)
    result['fit_seconds'] = time.perf_counter()-started
    write_json(run / 'metrics.json', result)
    emit('completed_link_run', run=str(run), test=result['test'], hard=result['hard_test'],
         alpha=alpha, seconds=result['fit_seconds'])
    return result
