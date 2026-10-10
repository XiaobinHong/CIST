"""Nested training, checkpointing and label-free inference for CIST v4."""
from dataclasses import asdict
from pathlib import Path
import time
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from .network import SpectralPredictor, train_predictor, outputs, set_seed
from .utils import audit_partition, emit, write_json
from .data import file_hash
from .calibration import project_simplex, metrics
from .innovation import (VERSION, CANDIDATES, AdapterConfig, SpectralAdapter,
                         ConditionalGeometry, fit_five_calibration, mix_five)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train_adapter(reference, source, probability, lap, labels, fit_ids, val_ids,
                  residual, config, seed):
    if np.intersect1d(fit_ids, val_ids).size:
        raise ValueError('Adapter training and validation overlap')
    set_seed(seed)
    adapter = SpectralAdapter(source.shape[1], config).to(source.device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    episodes, episode_ids = [], []
    for support, query in splitter.split(fit_ids, labels[fit_ids]):
        support_ids, query_ids = fit_ids[support], fit_ids[query]
        if np.intersect1d(support_ids, query_ids).size:
            raise ValueError('Support/query overlap')
        geometry = ConditionalGeometry(reference, lap, support_ids, labels, probability, residual)
        qids = torch.as_tensor(query_ids, device=source.device)
        query_y = torch.nn.functional.one_hot(torch.as_tensor(labels[query_ids],
                   device=source.device), probability.shape[1]).double()
        episodes.append((geometry, qids, query_y))
        episode_ids.append((support_ids, query_ids))
    full_geometry = ConditionalGeometry(reference, lap, fit_ids, labels, probability, residual)
    valid = torch.as_tensor(val_ids, device=source.device)
    validation_y = torch.nn.functional.one_hot(torch.as_tensor(labels[val_ids],
                       device=source.device), probability.shape[1]).double()
    best_loss, best_state, best_epoch = float('inf'), None, None
    history = []
    started = time.perf_counter()
    initial = cpu_state(adapter)
    for epoch in range(1, config.epochs + 1):
        adapter.train()
        geometry, qids, query_y = episodes[(epoch - 1) % 2]
        optimizer.zero_grad(set_to_none=True)
        innovation, _, diag = geometry.solve(adapter(source))
        predicted = project_simplex(probability[qids].double() + geometry.ref[qids] + innovation[qids])
        loss = (predicted - query_y).square().sum(1).mean()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 5.)
        if not torch.isfinite(loss) or not torch.isfinite(grad_norm):
            raise RuntimeError('Nonfinite adapter loss or gradient')
        optimizer.step()
        row = {'epoch': epoch, 'episode': (epoch - 1) % 2,
               'query_brier': float(loss.detach()), 'gradient_norm': float(grad_norm), **diag}
        if epoch % config.eval_every == 0 or epoch == config.epochs:
            adapter.eval()
            with torch.no_grad():
                z, _, _ = full_geometry.solve(adapter(source))
                p = project_simplex(probability[valid].double() + full_geometry.ref[valid] + z[valid])
                val_loss = float((p - validation_y).square().sum(1).mean())
            row['validation_brier'] = val_loss
            if val_loss < best_loss:
                best_loss, best_state, best_epoch = val_loss, cpu_state(adapter), epoch
        history.append(row)
    adapter.load_state_dict(best_state)
    adapter.eval()
    with torch.no_grad():
        z, coefficients, diagnostics = full_geometry.solve(adapter(source), diagnose=True)
        displacement = sum(float((best_state[k] - initial[k]).square().sum()) for k in initial) ** .5
    info = {'seed': seed, 'best_epoch': best_epoch, 'validation_brier': best_loss,
            'parameter_displacement_l2': displacement, 'history': history,
            'training_seconds': time.perf_counter() - started,
            'trainable_parameters': sum(p.numel() for p in adapter.parameters()),
            'diagnostics': diagnostics, 'reference_gradient': 'detached/frozen',
            'query_role': 'training supervision; excluded from outer calibration fold'}
    return full_geometry.ref, z, best_state, {k: v.cpu() for k, v in coefficients.items()}, info, episode_ids


def reference_group(problem, fit_ids, val_ids, network, seed, directory, prefix, forbidden=(),
                    train_references=False):
    """Read frozen references, or explicitly pretrain them before adapter fitting."""
    bands, labels, _, meta = problem
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    split = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    for half, (bp, rp) in enumerate(split.split(fit_ids, labels[fit_ids])):
        base_ids, residual_ids = fit_ids[bp], fit_ids[rp]
        audit_partition(fit_ids, base_ids, residual_ids, forbidden)
        features, probabilities, states, origins = [], [], [], []
        for target in range(2):
            stem = f'{prefix}_half{half}_target{target}'
            path, ipath = directory / f'{stem}.pt', directory / f'{stem}_ids.npz'
            if path.exists():
                ckpt = torch.load(path, map_location=bands[0].device, weights_only=True)
                if ckpt.get('network_config') is not None and ckpt['network_config'] != asdict(network):
                    raise ValueError(f'Cached reference configuration mismatch: {path}')
                saved_ids = np.load(ipath)
                if not np.array_equal(saved_ids['base'], base_ids) or not np.array_equal(saved_ids['residual'], residual_ids):
                    raise ValueError(f'Frozen reference label partition mismatch: {path}')
                model = SpectralPredictor(meta['input_dim'], meta['classes'], network).to(bands[0].device)
                model.load_state_dict(ckpt['network'])
                model.eval()
            else:
                if not train_references:
                    raise FileNotFoundError(path)
                model, info = train_predictor(bands[target], labels, base_ids, val_ids,
                        meta['classes'], network, seed + half * 17 + target * 101)
                torch.save({'network': cpu_state(model), 'network_config': asdict(network),
                            'model_version': VERSION, 'role': 'frozen_reference'}, path)
                np.savez_compressed(ipath, base=base_ids, residual=residual_ids)
                write_json(directory / f'{stem}_training.json', info)
            model.requires_grad_(False)
            p, h = outputs(model, bands[target])
            probabilities.append(p.detach())
            features.append(h.detach())
            states.append(cpu_state(model))
            origins.append({'path': str(path), 'sha256': file_hash(path)})
            del model
        yield half, base_ids, residual_ids, features, probabilities, states, origins


def fit_group(problem, fit_ids, val_ids, network, residual, adapter, seed,
              reference_directory, output, prefix, requested_ids, forbidden=(), train_references=False):
    _, labels, lap, _ = problem
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    bases, references, full = [[], []], [[], []], [[], []]
    audit = []
    for half, base_ids, residual_ids, features, probabilities, states, origins in reference_group(
            problem, fit_ids, val_ids, network, seed, reference_directory, prefix, forbidden, train_references):
        for target in range(2):
            ref, innov, state, coefficients, info, episodes = train_adapter(
                features[target], features[1-target], probabilities[target], lap, labels,
                residual_ids, val_ids, residual, adapter, seed + half * 211 + target * 307 + 40001)
            index = torch.as_tensor(requested_ids, device=ref.device)
            bases[target].append(probabilities[target][index].double())
            references[target].append(ref[index])
            full[target].append(ref[index] + innov[index])
            stem = f'{prefix}_half{half}_target{target}'
            torch.save({'network': states[target], 'adapter': state, **coefficients,
                        'model_version': VERSION}, output / f'{stem}.pt')
            np.savez_compressed(output / f'{stem}_ids.npz', base=base_ids, residual=residual_ids,
                **{f'support_{i}': a for i, (a, b) in enumerate(episodes)},
                **{f'query_{i}': b for i, (a, b) in enumerate(episodes)})
            audit.append({'half': half, 'target': target, 'adapter': info,
                          'reference_origin': origins[target], 'source_origin': origins[1-target]})
            emit('innovation_branch_fit', prefix=prefix, half=half, target=target,
                 epoch=info['best_epoch'], validation_brier=info['validation_brier'],
                 seconds=round(info['training_seconds'], 2))
            del ref, innov
    p = torch.stack([torch.stack(v).mean(0) for v in bases])
    q = [p.mean(0)]
    for target in range(2):
        q.append(project_simplex(p[target] + torch.stack(references[target]).mean(0)))
        q.append(project_simplex(p[target] + torch.stack(full[target]).mean(0)))
    write_json(output / f'{prefix}_audit.json', audit)
    return torch.stack(q), audit


def run_innovation(problem, split, network, residual, adapter, seed, run,
                   reference_directory, provenance, evaluate_test=True, train_references=False):
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run / 'checkpoints'
    bands, labels, lap, meta = problem
    started = time.perf_counter()
    oof = torch.empty((5, len(split['train']), meta['classes']), device=bands[0].device, dtype=torch.float64)
    outer = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + 20261001)
    covered = np.zeros(len(split['train']), dtype=bool)
    partitions, all_audits = {}, []
    for fold, (fp, cp) in enumerate(outer.split(split['train'], labels[split['train']])):
        fit_ids, cal_ids = split['train'][fp], split['train'][cp]
        candidate, audits = fit_group(problem, fit_ids, split['val'], network, residual, adapter,
            seed + fold * 1009, reference_directory, checkpoint_dir, f'outer{fold}', cal_ids, cal_ids,
            train_references=train_references)
        if covered[cp].any():
            raise ValueError('Duplicate OOF prediction')
        oof[:, cp] = candidate
        covered[cp] = True
        partitions[f'cal_{fold}'], partitions[f'fit_{fold}'] = cal_ids, fit_ids
        all_audits.extend(audits)
    if not covered.all():
        raise ValueError('Missing OOF prediction')
    weights, calibration = fit_five_calibration(oof, labels[split['train']], residual.rho_min)
    # During development only validation nodes are requested or scored.
    wanted = np.concatenate((split['val'], split['test'])) if evaluate_test else split['val']
    candidate, audits = fit_group(problem, split['train'], split['val'], network, residual, adapter,
            seed + 7001, reference_directory, checkpoint_dir, 'final', wanted,
            train_references=train_references)
    all_audits.extend(audits)
    result = {**meta, **provenance, 'seed': seed, 'model_version': VERSION,
              'network': asdict(network), 'residual': asdict(residual), 'adapter': asdict(adapter),
              'candidate_order': CANDIDATES, 'weights': weights, 'calibration': calibration,
              'test_labels_used_for_selection': False,
              'reference_policy': 'pretrain/cache then freeze' if train_references else 'reuse frozen checkpoints'}
    for name, lo, hi in [('val', 0, len(split['val']))] + (
            [('test', len(split['val']), len(wanted))] if evaluate_test else []):
        values = candidate[:, lo:hi]
        p = mix_five(values, weights).cpu().numpy()
        key = 'validation' if name == 'val' else name
        result[key] = metrics(p, labels[split[name]])
        result['anchor_' + key] = metrics(values[0].cpu().numpy(), labels[split[name]])
        result['candidates_' + key] = {k: metrics(v.cpu().numpy(), labels[split[name]])
                                      for k, v in zip(CANDIDATES, values)}
        np.savez_compressed(run / f'{name}_predictions.npz', ids=split[name], labels=labels[split[name]],
                            probabilities=p, candidates=values.cpu().numpy())
    np.savez_compressed(run / 'oof_predictions.npz', ids=split['train'], labels=labels[split['train']],
                        candidates=oof.cpu().numpy(), probabilities=mix_five(oof, weights).cpu().numpy())
    np.savez_compressed(run / 'split.npz', **split)
    np.savez_compressed(run / 'outer_folds.npz', **partitions)
    result['fit_seconds'] = time.perf_counter() - started
    result['adapter_mean_best_epoch'] = float(np.mean([a['adapter']['best_epoch'] for a in all_audits]))
    result['adapter_min_parameter_displacement'] = min(a['adapter']['parameter_displacement_l2'] for a in all_audits)
    write_json(run / 'metrics.json', result)
    emit('innovation_run_complete', run=str(run), validation=result['validation'],
         test=result.get('test'), seconds=result['fit_seconds'])
    return result


@torch.no_grad()
def predict_checkpoint_candidates(run, bands, network, adapter, classes, prefix='final'):
    """Inference has no labels, graph, fitting IDs, or retraining dependency."""
    p_all, r_all, f_all = [[], []], [[], []], [[], []]
    for half in range(2):
        ckpts, features, probabilities = [], [], []
        for target in range(2):
            ckpt = torch.load(Path(run) / 'checkpoints' / f'{prefix}_half{half}_target{target}.pt',
                              map_location=bands[0].device, weights_only=True)
            if ckpt['model_version'] != VERSION:
                raise ValueError('Wrong checkpoint version')
            model = SpectralPredictor(bands[target].shape[-1], classes, network).to(bands[0].device)
            model.load_state_dict(ckpt['network'])
            model.eval()
            p, h = outputs(model, bands[target])
            ckpts.append(ckpt)
            features.append(h)
            probabilities.append(p.double())
        for target in range(2):
            ckpt = ckpts[target]
            net = SpectralAdapter(features[1-target].shape[1], adapter).to(bands[0].device)
            net.load_state_dict(ckpt['adapter'])
            net.eval()
            t, s = features[target].double(), net(features[1-target]).double()
            ref = t @ ckpt['reference_coefficient']
            innov = (s - t @ ckpt['projection_coefficient']) @ ckpt['innovation_coefficient']
            p_all[target].append(probabilities[target])
            r_all[target].append(ref)
            f_all[target].append(ref + innov)
    p = torch.stack([torch.stack(v).mean(0) for v in p_all])
    candidates = [p.mean(0)]
    for target in range(2):
        candidates.extend([project_simplex(p[target] + torch.stack(r_all[target]).mean(0)),
                           project_simplex(p[target] + torch.stack(f_all[target]).mean(0))])
    return torch.stack(candidates)
