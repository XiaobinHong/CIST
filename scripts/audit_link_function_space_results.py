"""Audit every saved v2 link fit and reload prediction without using new labels."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cist.config import NetworkConfig, ResidualConfig
from cist.data import file_hash
from cist.link_data import load_link, load_link_raw, assert_split
from cist.link_network import SpectralLinkPredictor, link_outputs
from cist.link_calibration import binary_distribution, metrics
from cist.link_pipeline import reload_predict, MODEL_VERSION
from cist.pipeline import write_json
from cist.residual import symmetric


@torch.no_grad()
def audit_run(path, problem, selected_hash, source_hashes):
    record = json.loads(path.read_text())
    bands, split, meta = problem
    run = path.parent
    if record['model_version'] != MODEL_VERSION or record['tuning_sha256'] != selected_hash:
        raise ValueError(f'Frozen model/selection mismatch: {run}')
    changed = [name for name, sha in source_hashes.items() if record['source_hashes'].get(name) != sha]
    if changed:
        raise ValueError(f'Evaluation source changed: {run}: {changed}')
    saved_split = np.load(run/'split.npz')
    if any(not np.array_equal(saved_split[k],split[k]) for k in split):
        raise ValueError(f'Cached/saved split mismatch: {run}')
    raw_path = Path(meta['data_path'])
    full_edges = load_link_raw(raw_path.parent,raw_path.name)[3]
    assert_split(split,full_edges)
    network = NetworkConfig(**record['network'])
    residual = ResidualConfig(**record['residual'])
    if residual.beta != 0:
        raise ValueError('Unexpected link residual graph penalty')
    records = np.concatenate([split[k] for k in ('train','val','test')])
    labels = torch.as_tensor(records[:,2],device=bands[0].device,dtype=torch.long)
    audit = {'run':str(run), 'model_version':MODEL_VERSION,
             'tuning_sha256_matches':True,'source_hashes_match':True,
             'all_target_positives_masked':True,'checkpoints':[]}
    for prefix in ('outer0','outer1','outer2','final'):
        saved_audit = json.loads((run/'checkpoints'/f'{prefix}_audit.json').read_text())
        for half in range(2):
            output, checkpoints = [], []
            for target in range(2):
                stem = f'{prefix}_half{half}_target{target}'
                checkpoint = torch.load(run/'checkpoints'/f'{stem}.pt',map_location=bands[0].device,
                                        weights_only=True)
                model = SpectralLinkPredictor(bands[target].shape[-1],network).to(bands[0].device)
                model.load_state_dict(checkpoint['network'])
                model.eval()
                p,x = link_outputs(model,bands[target],records)
                output.append((binary_distribution(p),x.double()))
                checkpoints.append(checkpoint)
            for target in range(2):
                stem = f'{prefix}_half{half}_target{target}'
                checkpoint = checkpoints[target]
                ids = np.load(run/'checkpoints'/f'{stem}_ids.npz')
                baseids, fitids = ids['base'],ids['residual']
                if np.intersect1d(baseids,fitids).size:
                    raise ValueError(f'Supervised half overlap: {stem}')
                if prefix.startswith('outer'):
                    outer = np.load(run/'outer_folds.npz')
                    fold = int(prefix[-1])
                    if np.intersect1d(outer[f'cal_{fold}'],np.r_[baseids,fitids]).size:
                        raise ValueError(f'OOF label leak: {stem}')
                h = torch.cat((output[target][1],output[1-target][1]),1)
                index = torch.as_tensor(fitids,device=h.device)
                error = torch.nn.functional.one_hot(labels[index],2).double()-output[target][0][index]
                error -= error.mean(1,keepdim=True)
                fitgram = symmetric(h[index].T@h[index]/len(index))
                totalgram = symmetric(h.T@h/len(h))
                normal = fitgram+residual.ridge*totalgram
                cross = h[index].T@error/len(index)
                coefficient = torch.cat((checkpoint['reference_coefficient'],checkpoint['source_coefficient']))
                reference = checkpoint['reference_only_coefficient']
                innovation = checkpoint['innovation_coefficient']
                stationarity = float((normal@coefficient-cross).norm()/cross.norm().clamp_min(1e-16))
                objective = lambda value: float(error.square().sum()/(2*len(index))+
                      (value*(normal@value)).sum()/2-(cross*value).sum())
                gain = objective(reference)-objective(coefficient)
                gainnorm = float((innovation*(normal@innovation)).sum()/2)
                width = len(coefficient)//2
                orthogonal = float((normal@innovation)[:width].norm()/cross.norm().clamp_min(1e-16))
                decomposition = float((coefficient-reference-innovation).abs().max())
                old = next(v for v in saved_audit if v['half']==half and v['target']==target)['residual']
                if abs(gain-old['conditional_objective_gain'])>1e-9 or abs(gain-gainnorm)>1e-9 or stationarity>1e-6:
                    raise ValueError(f'Function-space solve audit failed: {stem}')
                if orthogonal>1e-6 or decomposition>1e-9 or gain<-1e-9:
                    raise ValueError(f'Nested residual decomposition audit failed: {stem}')
                audit['checkpoints'].append({'checkpoint':stem,
                    'original_normal_equation_relative_error':stationarity,
                    'gain_identity_absolute_error':abs(gain-gainnorm),
                    'gain_saved_absolute_error':abs(gain-old['conditional_objective_gain']),
                    'reference_q_orthogonality_relative_error':orthogonal,
                    'coefficient_decomposition_error':decomposition})
    for name in ('validation','test','hard_test'):
        saved = np.load(run/f'{name}_predictions.npz')
        reloaded = reload_predict(bands,np.c_[saved['pairs'],saved['labels']],network,
                                  run/'checkpoints',record['weights']).cpu().numpy()
        difference = float(np.max(np.abs(reloaded-saved['probabilities'])))
        if difference>1e-12:
            raise ValueError(f'Checkpoint prediction reload mismatch: {run} {name}: {difference}')
        measured = metrics(reloaded,saved['labels'])
        if any(abs(measured[k]-record[name][k])>1e-10 for k in measured):
            raise ValueError(f'Recomputed metrics mismatch: {run} {name}')
        audit[f'{name}_reload_max_absolute_error'] = difference
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',default='results/cds_link_function_space_v2')
    parser.add_argument('--cache-root',default='cache/link-function-space-v2')
    parser.add_argument('--data-root',default='data')
    parser.add_argument('--dataset',default='CDs')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--output',default='reports/cds_link_function_space_v2_verification.json')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    root = Path(args.output_root)
    selected = root/'tuning'/args.dataset/'selected.json'
    selected_hash = file_hash(selected)
    source = Path(__file__).resolve().parents[1]/'cist'
    names = ('link_calibration.py','link_cli.py','link_data.py','link_network.py','link_pipeline.py',
             'link_tuning.py','config.py','residual.py','calibration.py','network.py','data.py','pipeline.py')
    hashes = {name:file_hash(source/name) for name in names}
    tuning_sources = json.loads((selected.parent/'source_hashes.json').read_text())
    tuning_differences = [name for name,sha in hashes.items() if tuning_sources.get(name)!=sha]
    if set(tuning_differences)-{'link_pipeline.py'}:
        raise ValueError(f'Unexpected development/evaluation core differences: {tuning_differences}')
    audits, hard_hashes = [], {}
    for splitseed in (61,62,63):
        problem = load_link(args.data_root,args.cache_root,args.dataset,splitseed,args.device)
        for seed in (11,22,33):
            run = root/'runs'/args.dataset/f'split{splitseed}_seed{seed}'
            audits.append(audit_run(run/'metrics.json',problem,selected_hash,hashes))
            hard = np.load(run/'hard_test_predictions.npz')
            identity = np.c_[hard['pairs'],hard['labels']].tobytes()
            if splitseed in hard_hashes and identity!=hard_hashes[splitseed]:
                raise ValueError('Hard target pairs changed across model seeds')
            hard_hashes[splitseed]=identity
    result = {'model_version':MODEL_VERSION,'runs':len(audits),'checkpoints':sum(len(v['checkpoints']) for v in audits),
              'source_hashes':hashes,'tuning_sha256':selected_hash,
              'development_vs_evaluation_source_differences':tuning_differences,
              'source_difference_explanation':
                'After development selection, link_pipeline.py fixes raw-directory alias reload and freezes hard negatives by graph-split seed. Neither path is used by development candidate fitting or selection. All frozen evaluation runs use identical finalized source hashes.',
              'hard_pairs_identical_across_model_seeds':True,'audit':audits}
    write_json(args.output,result)
    print(json.dumps({'event':'link_v2_independent_audit_passed','runs':len(audits),
                      'checkpoints':result['checkpoints'],'file':args.output}),flush=True)


if __name__=='__main__':
    main()
