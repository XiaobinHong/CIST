"""Audit saved CIST v2 artifacts without fitting or changing any model.

Complements cist.report.summarize: this script audits analytic solver diagnostics,
saved OOF calibration and one reconstructed inference artifact per dataset.
It reads only result artifacts; raw data and checkpoints remain on the server.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cist.data import file_hash
from cist.pipeline import write_json


DATASETS = ('Movies', 'Arts', 'Reddit-S')
SPLITS, SEEDS = (61, 62, 63), (11, 22, 33)
VERSION = 'CIST-function-space-v2'
TRAINING_MODULES = ('__init__.py','calibration.py','cli.py','config.py','data.py',
                    'inference.py','network.py','pipeline.py','residual.py','tuning.py')


def assert_close(actual, expected, name, tolerance=1e-10):
    error = float(np.max(np.abs(np.asarray(actual)-np.asarray(expected))))
    if not np.isfinite(error) or error > tolerance:
        raise ValueError(f'{name}: difference {error} exceeds {tolerance}')
    return error


def calibration_audit(run, record):
    with np.load(run/'oof_predictions.npz') as saved:
        p, q, y = saved['base'], saved['proposed'], saved['labels']
        w = np.asarray(record['weights'], dtype=np.float64)
        upper = 1-record['residual']['rho_min']
        if q.shape != (2,*p.shape) or w.shape != (2,):
            raise ValueError(f'Invalid direction dimensions: {run}')
        if w.min() < -1e-12 or w.sum()>upper+1e-12:
            raise ValueError(f'Infeasible saved mixture: {run}')
        delta = q-p[None]
        mixed = (1-w.sum())*p+np.einsum('i,inc->nc',w,q)
        prediction_error = assert_close(mixed,saved['probabilities'],'saved OOF mixture')
        gram = np.einsum('inc,jnc->ij',delta,delta)/len(p)
        gram_error = assert_close(gram,record['calibration']['direction_delta_gram'],'direction Gram')
        if record['residual']['calibration_loss']=='brier':
            residual = np.eye(p.shape[1])[y]-p
            cross = np.einsum('inc,nc->i',delta,residual)/len(p)
            anchor_loss = float(np.mean(np.sum(residual**2,axis=1)))
            calibrated_loss = float(np.mean(np.sum((mixed-np.eye(p.shape[1])[y])**2,axis=1)))
            gradient = 2*(gram@w-cross)
        else:
            rows = np.arange(len(y))
            pt,dt = p[rows,y],delta[:,rows,y]
            target_prob = np.maximum(pt+w@dt,1e-300)
            anchor_loss = float(-np.log(np.maximum(pt,1e-300)).mean())
            calibrated_loss = float(-np.log(target_prob).mean())
            gradient = -(dt/target_prob).mean(1)
        vertices = np.asarray([[0.,0.],[upper,0.],[0.,upper]])
        gap = max(0.,float(gradient@w-np.min(vertices@gradient)))
        if gap > record['calibration']['optimality_tolerance']+1e-12:
            raise ValueError(f'Calibration first-order gap too large: {run}: {gap}')
        errors = [assert_close(anchor_loss,record['calibration']['anchor_loss'],'anchor loss'),
                  assert_close(calibrated_loss,record['calibration']['calibrated_loss'],'calibrated loss'),
                  assert_close(gap,record['calibration']['convex_first_order_gap'],'first-order gap'),
                  assert_close(record['calibration']['weights'],w,'calibration weights')]
        if calibrated_loss > anchor_loss+1e-12:
            raise ValueError(f'OOF calibration increases loss: {run}')
        return {'weights':w.tolist(),'upper_bound':upper,
                'loss':record['residual']['calibration_loss'],
                'anchor_loss':anchor_loss,'calibrated_loss':calibrated_loss,
                'convex_first_order_gap':gap,'maximum_record_difference':max(errors),
                'mixture_reconstruction_max_absolute_difference':prediction_error,
                'direction_gram_max_absolute_difference':gram_error,
                'oof_file_sha256':file_hash(run/'oof_predictions.npz')}


def branch_audit(run, record):
    checkpoint_count = len(list((run/'checkpoints').glob('*.pt')))
    if checkpoint_count != 16:
        raise ValueError(f'Expected 16 saved networks: {run}: {checkpoint_count}')
    branches = []
    audit_paths = sorted((run/'checkpoints').glob('*_audit.json'))
    if len(audit_paths) != 4:
        raise ValueError(f'Expected final and three outer audit files: {run}')
    for path in audit_paths:
        entries = json.loads(path.read_text())
        if len(entries)!=4 or {(e['target'],e['half']) for e in entries}!={(m,h) for m in range(2) for h in range(2)}:
            raise ValueError(f'Invalid four branch audit: {path}')
        for branch in entries:
            d = branch['residual']
            for field in ('normal_equation_relative_error','reference_q_orthogonality_relative_error'):
                if d[field]>1e-7:
                    raise ValueError(f'{field} exceeds tolerance: {path}')
            if d['conditional_objective_gain'] < -1e-9 or d['nested_gain_identity_absolute_error']>1e-8:
                raise ValueError(f'Nested projection identity failed: {path}')
            assert_close(d['reference_only_objective']-d['joint_objective'],
                         d['conditional_objective_gain'],'nested objective gain')
            branches.append({'fit':path.stem.removesuffix('_audit'),'target':branch['target'],
                             'half':branch['half'],**d})
    return checkpoint_count,branches


def reload_audit(root,dataset):
    run=root/'runs'/dataset/'split61_seed11'
    path=run/'all_node_predictions.npz'
    if not path.exists():
        raise ValueError(f'Reconstructed inference artifact is missing: {path}; run cist predict first')
    with np.load(path) as all_nodes, np.load(run/'test_predictions.npz') as test:
        difference=assert_close(all_nodes['probabilities'][test['ids']],test['probabilities'],
                                f'{dataset} checkpoint reload',tolerance=0.)
    return {'run':str(run.relative_to(root)),'max_absolute_test_probability_difference':difference,
            'reconstructed_predictions_sha256':file_hash(path),
            'test_predictions_sha256':file_hash(run/'test_predictions.npz')}


def summarize_diagnostics(branches):
    fields=('normal_equation_relative_error','original_normal_equation_relative_error',
            'nested_gain_identity_absolute_error','reference_q_orthogonality_relative_error',
            'coefficient_class_sum_max','conditional_objective_gain')
    summary={'branch_fits':len(branches)}
    for field in fields:
        values=[b[field] for b in branches]
        summary[field]={'min':min(values),'max':max(values),'mean':float(np.mean(values))}
    for name in ('joint_numerical_space','reference_numerical_space'):
        rank=[b[name]['rank'] for b in branches]
        discarded=[b[name]['discarded_covariance_trace_fraction'] for b in branches]
        summary[name]={'minimum_rank':min(rank),'maximum_rank':max(rank),
                       'maximum_discarded_covariance_trace_fraction':max(discarded)}
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',default='results/function_space_v2')
    parser.add_argument('--report',default='reports/function_space_v2_verification.json')
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS))
    args=parser.parse_args()
    root=Path(args.output_root)
    expected={(d,s,t) for d in args.datasets for s in SPLITS for t in SEEDS}
    found=set()
    records=[]
    grouped=defaultdict(list)
    canonical_sources=None
    auxiliary_sources=defaultdict(lambda:defaultdict(list))
    for path in sorted((root/'runs').glob('*/*/metrics.json')):
        record=json.loads(path.read_text())
        identity=(record['dataset'],record['split_seed'],record['seed'])
        if identity not in expected or identity in found or record['model_version']!=VERSION:
            raise ValueError(f'Unexpected, duplicate or historical run: {path}')
        found.add(identity)
        sources={name:record['source_hashes'][name] for name in TRAINING_MODULES}
        if canonical_sources is None:
            canonical_sources=sources
        if sources!=canonical_sources:
            raise ValueError(f'Core source changes between frozen evaluations: {path}')
        for name,digest in record['source_hashes'].items():
            if name not in TRAINING_MODULES:
                auxiliary_sources[name][digest].append(str(path.parent.relative_to(root)))
        run=path.parent
        count,branches=branch_audit(run,record)
        calibration=calibration_audit(run,record)
        grouped[record['dataset']].extend(branches)
        records.append({'run':str(run.relative_to(root)),'dataset':record['dataset'],
                        'split_seed':record['split_seed'],'seed':record['seed'],
                        'checkpoint_count':count,'solver':summarize_diagnostics(branches),
                        'calibration':calibration})
    if found!=expected:
        missing=[f'{d}/split{s}_seed{t}' for d,s,t in sorted(expected-found)]
        raise ValueError(f'Full {len(expected)}-run audit waits for completed metrics: missing {missing}')
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'model_version':VERSION,
            'completed_runs':len(records),'networks_per_run':16,'total_network_checkpoints':16*len(records),
            'module_ablation_runs':0,'core_source_hashes_equal_in_all_runs':True,
            'training_source_hashes':canonical_sources,
            'auxiliary_source_hash_variants':dict(auxiliary_sources),
            'auxiliary_source_variation_note':
                'Core training, solver, calibration and inference sources are required to match; auxiliary source variants are recorded separately.',
            'datasets':{d:summarize_diagnostics(b) for d,b in grouped.items()},
            'solver_global':summarize_diagnostics([b for values in grouped.values() for b in values]),
            'calibration_global':{'maximum_convex_first_order_gap':max(r['calibration']['convex_first_order_gap'] for r in records),
                                  'maximum_record_difference':max(r['calibration']['maximum_record_difference'] for r in records),
                                  'all_saved_mixtures_feasible':True,'all_oof_losses_nonincreasing':True},
            'checkpoint_reload_verification':{d:reload_audit(root,d) for d in args.datasets},'runs':records,
            'scope':'Saved-artifact audit; no model fitting or changes. Split, label-isolation and final metric audits are in cist.report.summarize.'}
    write_json(args.report,result)
    print(json.dumps({'event':'function_space_artifact_audit_verified','runs':len(records),
                      'checkpoints':16*len(records),'report':args.report,
                      'solver_global':result['solver_global'],'calibration_global':result['calibration_global']}),flush=True)


if __name__=='__main__':
    main()
