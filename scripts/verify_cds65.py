"""Independent metric, partition, solver and checkpoint audit of frozen CDs runs."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cist.calibration import metrics, fit_calibration
from cist.config import ResidualConfig
from cist.data import file_hash
from cist.data import split_nodes
from cist.semantic_graph import load_graph_problem,GraphSpec
from cist.graph_refined import reload_final, source_hashes
from cist.pipeline import write_json
from cist.probability_calibration import apply_probability_calibration, fit_probability_calibration

p=argparse.ArgumentParser();p.add_argument('--root',required=True)
p.add_argument('--minimum-accuracy',type=float,default=.65);p.add_argument('--device',default='cuda:2')
p.add_argument('--no-reload',action='store_true');a=p.parse_args();torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
root=Path(a.root);frozen=root/'frozen.json';config=json.loads(frozen.read_text());sha=file_hash(frozen)
if source_hashes()!=config['source_sha256']:raise ValueError('Current source differs from frozen source')
expected={(s,r) for s in (71,72,73) for r in (11,22,33)};seen=set();audits=[]
for path in sorted((root/'runs').glob('split*_seed*/metrics.json')):
    record=json.loads(path.read_text());run=path.parent
    pair=(record['split_seed'],record['seed'])
    if pair not in expected or pair in seen:raise ValueError('Unexpected or duplicate frozen run')
    seen.add(pair)
    if record['frozen_sha256']!=sha or record['source_sha256']!=config['source_sha256']:
        raise ValueError('Frozen source/configuration changed')
    if asdict(GraphSpec(**record['graph_metadata']['graph_spec']))!=config['graph']:
        raise ValueError('Frozen graph specification changed')
    for key in ('spec','residual','diffusion','inner_folds'):
        if record[key]!=config[key]:raise ValueError(f'Frozen {key} changed')
    split=np.load(run/'split.npz');outer=np.load(run/'outer_folds.npz')
    raw_labels=np.load(Path(record['graph_cache'])/'labels.npy')
    expected_split=split_nodes(raw_labels,pair[0])
    for name in ('train','val','test'):
        if not np.array_equal(split[name],expected_split[name]):raise ValueError('Frozen split differs')
    if file_hash(Path(record['graph_cache'])/'laplacian.npz')!=record['graph_metadata']['graph_sha256']:
        raise ValueError('Graph cache changed')
    train=split['train'];covered=[];networks=0
    for i in range(3):
        fit,cal=outer[f'fit_{i}'],outer[f'cal_{i}'];covered.extend(cal)
        if np.intersect1d(fit,cal).size or not np.array_equal(np.sort(np.r_[fit,cal]),np.sort(train)):
            raise ValueError('Outer partition invalid')
    if not np.array_equal(np.sort(covered),np.sort(train)):raise ValueError('OOF coverage invalid')
    for name in ('final','outer0','outer1','outer2'):
        pool=train if name=='final' else outer[f'fit_{name[-1]}']
        forbidden=np.r_[split['val'],split['test']] if name=='final' else np.r_[
            outer[f'cal_{name[-1]}'],split['val'],split['test']]
        residual_covered=[]
        for inner in range(config['inner_folds']):
            saved=torch.load(run/'checkpoints'/name/f'inner{inner}.pt',map_location='cpu',weights_only=True)
            base=saved['base_ids'].numpy();res=saved['residual_ids'].numpy();networks+=1
            if np.intersect1d(base,res).size or np.intersect1d(np.r_[base,res],forbidden).size:
                raise ValueError('Backbone/residual/forbidden labels overlap')
            if not np.array_equal(np.sort(np.r_[base,res]),np.sort(pool)):
                raise ValueError('Inner pool incomplete')
            residual_covered.extend(res)
            analytic=torch.load(run/'checkpoints'/name/f'inner{inner}_residual.pt',map_location='cpu',weights_only=True)
            for direction in analytic['directions']:
                d=direction['diagnostics']
                if d['normal_equation_relative_error']>1e-7 or d['reference_q_orthogonality_relative_error']>1e-7:
                    raise ValueError('Analytic residual solver failed')
                if d['conditional_objective_gain']< -1e-9 or d['nested_gain_identity_absolute_error']>1e-8:
                    raise ValueError('Conditional gain identity failed')
        if not np.array_equal(np.sort(residual_covered),np.sort(pool)):
            raise ValueError('Residual folds do not cover pool exactly once')
    for name in ('val','test'):
        saved=np.load(run/f'{name}_predictions.npz')
        if not np.array_equal(saved['ids'],split[name]):raise ValueError('Prediction IDs differ')
        if not np.array_equal(saved['labels'],raw_labels[saved['ids']]):raise ValueError('Saved labels differ')
        recomputed=metrics(saved['probabilities'],saved['labels'])
        result=record['validation' if name=='val' else 'test']
        if max(abs(recomputed[k]-result[k]) for k in result)>1e-12:raise ValueError('Metrics differ')
        w=np.asarray(record['weights']);mixed=(1-w.sum())*saved['base']+np.einsum('i,inc->nc',w,saved['proposed'])
        calibrated=apply_probability_calibration(mixed,record.get('postcalibration'))
        if np.max(np.abs(calibrated-saved['probabilities']))>1e-12:raise ValueError('Joint mixture differs')
    saved=np.load(run/'oof_predictions.npz')
    weights,cal=fit_calibration(torch.from_numpy(saved['base']),torch.from_numpy(saved['proposed']),
                              saved['labels'],ResidualConfig(**config['residual']))
    if np.max(np.abs(np.array(weights)-record['weights']))>1e-10:raise ValueError('OOF calibration differs')
    post=fit_probability_calibration(saved['probabilities'],saved['labels'],
                                     config['diffusion'].get('postcalibration_ridge'))
    if post is not None:
        if abs(post['inverse_temperature']-record['postcalibration']['inverse_temperature'])>1e-10 or np.max(
            np.abs(np.array(post['class_bias'])-record['postcalibration']['class_bias']))>1e-10:
            raise ValueError('OOF probability calibration differs')
    reload_error=None
    if not a.no_reload:
        problem=load_graph_problem(record['graph_cache'],a.device)
        predicted=reload_final(problem,run);saved=np.load(run/'test_predictions.npz')
        reload_error=float(np.max(np.abs(predicted[saved['ids']]-saved['probabilities'])))
        if reload_error>1e-12:raise ValueError('Checkpoint reload differs')
        del problem,predicted
    audits.append({'split':pair[0],'seed':pair[1],'metrics':record['test'],
                  'networks':networks,'reload_error':reload_error,'weights':record['weights']})
if seen!=expected:raise ValueError(f'Missing frozen runs: {sorted(expected-seen)}')
split_means={str(s):{k:float(np.mean([r['metrics'][k] for r in audits if r['split']==s]))
                    for k in audits[0]['metrics']} for s in (71,72,73)}
summary={k:{'mean':float(np.mean([v[k] for v in split_means.values()])),
            'sd':float(np.std([v[k] for v in split_means.values()],ddof=1))}
         for k in audits[0]['metrics']}
report={'runs':len(audits),'metrics':summary,'split_means':split_means,'audits':audits,
        'frozen_sha256':sha,'source_matches_current':source_hashes()==config['source_sha256'],
        'minimum_accuracy':a.minimum_accuracy,'independent_reload':not a.no_reload,
        'passed':summary['accuracy']['mean']>a.minimum_accuracy and not a.no_reload}
write_json(root/'audit.json',report);print(json.dumps(report),flush=True)
if not report['passed']:sys.exit(1)
