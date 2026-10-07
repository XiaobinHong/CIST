"""Complete CIST with a feature-defined graph and supervised boundary diffusion.

Both conditional residual directions are fit in the common spectral geometry.
An outer OOF partition calibrates their joint combination with a learned joint
anchor. Inner folds exclude residual-fit labels from backbone training. Boundary
labels always belong to the current fit pool, excluding outer calibration nodes.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import hashlib
import numpy as np
import scipy.sparse as sp
from sklearn.model_selection import StratifiedKFold
import torch
from .cds65_model import train_backbone, outputs, MultimodalSpectralBackbone, BackboneSpec
from .residual import make_geometry, make_moments, fit_residual, correction
from .calibration import project_simplex, fit_calibration, mixture, metrics
from .pipeline import write_json, emit
from .data import file_hash
from .probability_calibration import fit_probability_calibration, apply_probability_calibration
from scipy.special import logsumexp


VERSION = 'CIST-semantic-boundary-v3'
SOURCE_FILES = ('cist/cds65_model.py','cist/graph_refined.py','cist/semantic_graph.py',
                'cist/residual.py','cist/calibration.py','cist/data.py','scripts/full_cds65.py',
                'cist/probability_calibration.py','cist/network.py')


def source_hashes():
    # Normalize text line endings so the frozen source survives a Git checkout
    # on Windows or Linux while retaining identical Python source semantics.
    root=Path(__file__).resolve().parents[1]
    return {name:hashlib.sha256((root/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            for name in SOURCE_FILES}


@dataclass(frozen=True)
class DiffusionSpec:
    alpha: float = .95
    steps: int = 20
    normalization: str = 'random-walk'
    proposal_mode: str = 'modal'
    postcalibration_ridge: float | None = None
    log_anchor_mix: float = 0.


def propagate(probability, prop, degree, labels, fit_ids, config):
    if not 0 <= config.alpha < 1 or config.steps<0:
        raise ValueError('Diffusion requires alpha in [0,1) and steps >= 0')
    if config.normalization not in ('symmetric','random-walk'):
        raise ValueError('Unknown diffusion coordinates')
    p = np.asarray(probability,dtype=np.float64)
    target = np.eye(p.shape[1])[labels[fit_ids]]
    x = p.copy()
    if config.normalization=='random-walk':
        # D^-1/2 S D^1/2 = D^-1 A. This shares S's spectral eigenvalues.
        sqrt = np.sqrt(degree)[:,None]
    for _ in range(config.steps):
        x[fit_ids] = target
        x = config.alpha*((prop@(x*sqrt))/sqrt if config.normalization=='random-walk'
                          else prop@x)+(1-config.alpha)*p
    # Positive symmetric diffusion can change row mass; renormalize it.
    return np.maximum(x,0)/np.maximum(x.sum(1,keepdims=True),1e-15)


def fit_group(inputs, lap, labels, pool, val, classes, spec, seed, directory,
              inner_folds=5, forbidden=()):
    directory = Path(directory); directory.mkdir(parents=True,exist_ok=True)
    splitter = StratifiedKFold(n_splits=inner_folds,shuffle=True,random_state=seed)
    branches=[]
    for inner,(bp,rp) in enumerate(splitter.split(pool,labels[pool])):
        base_ids,residual_ids=pool[bp],pool[rp]
        if np.intersect1d(pool,forbidden).size or np.intersect1d(base_ids,residual_ids).size:
            raise ValueError('Supervised label partitions overlap')
        path=directory/f'inner{inner}.pt'
        model=MultimodalSpectralBackbone(inputs[0].shape[-1],inputs[0].shape[1],classes,spec).to(inputs[0].device)
        if path.exists():
            saved=torch.load(path,map_location=inputs[0].device,weights_only=True)
            if saved['spec']!=asdict(spec) or not np.array_equal(saved['base_ids'].cpu().numpy(),base_ids):
                raise ValueError('Backbone checkpoint configuration/partition changed')
            model.load_state_dict(saved['network']);model.eval();info=saved['info']
        else:
            model,info=train_backbone(inputs,labels,base_ids,val,classes,spec,seed+inner*101)
            saved={'network':{k:v.cpu().clone() for k,v in model.state_dict().items()},
                'spec':asdict(spec),'info':info,'base_ids':torch.tensor(base_ids),
                'residual_ids':torch.tensor(residual_ids),'pool':torch.tensor(pool),
                'forbidden':torch.tensor(np.asarray(forbidden,dtype=np.int64)), 'model_version':VERSION}
            torch.save(saved,path)
        joint,modal,raw=outputs(model,inputs)
        h=torch.cat(raw,dim=1).double()
        geometry=make_geometry(h,lap,residual_ids)
        moments=[make_moments(h,lap,residual_ids,labels,modal[m],m,geometry) for m in range(2)]
        branches.append({'joint':joint,'modal':modal,'raw':raw,'moments':moments,
                         'path':path,'base_ids':base_ids,'residual_ids':residual_ids,'inner':inner})
        emit('complete_backbone',inner=inner,directory=str(directory),best_epoch=info['best_epoch'])
        del model,h
    return branches


@torch.no_grad()
def candidates(branches,residual,prop,degree,labels,pool,diffusion):
    device=branches[0]['joint'].device
    key=(residual.beta,residual.ridge,residual.rank_rtol,diffusion.proposal_mode,
         diffusion.alpha,diffusion.steps,diffusion.normalization)
    cached=branches[0].setdefault('_candidate_cache',{})
    if key in cached:
        initial,refined,diagnostics=cached[key]
        return log_pool(initial,refined,diagnostics,diffusion.log_anchor_mix,device)
    anchor=torch.stack([b['joint'].double() for b in branches]).mean(0)
    direction=[];diagnostics=[]
    for target in range(2):
        probabilities=[]
        for b in branches:
            solution=fit_residual(b['moments'][target],residual)
            if diffusion.proposal_mode=='joint-innovation':
                h=torch.cat((b['raw'][target],b['raw'][1-target]),dim=1).double()
                delta=h@solution.innovation
                delta-=delta.mean(1,keepdim=True)
                probabilities.append(project_simplex(b['joint'].double()+delta))
            elif diffusion.proposal_mode=='modal':
                delta=correction(b['raw'][target],b['raw'][1-target],solution)
                probabilities.append(project_simplex(b['modal'][target].double()+delta))
            else:raise ValueError('Unknown conditional proposal convention')
            diagnostics.append({'inner':b['inner'],'target':target,**solution.diagnostics})
        direction.append(torch.stack(probabilities).mean(0))
    # All three supervised candidates use exactly the current fit-pool boundary.
    initial=[x.cpu().numpy() for x in [anchor,*direction]]
    refined=[propagate(x,prop,degree,labels,pool,diffusion) for x in initial]
    cached[key]=(initial,refined,diagnostics)
    return log_pool(initial,refined,diagnostics,diffusion.log_anchor_mix,device)


def log_pool(initial,refined,diagnostics,power,device):
    if power<0:raise ValueError('Raw log-evidence power must be nonnegative')
    result=[]
    for raw,smooth in zip(initial,refined):
        if power:
            scores=np.log(np.clip(smooth,1e-8,1))+power*np.log(np.clip(raw,1e-8,1))
            smooth=np.exp(scores-logsumexp(scores,axis=1,keepdims=True))
        result.append(torch.from_numpy(smooth).to(device))
    return result[0],torch.stack(result[1:]),diagnostics


def assemble_oof(groups,train,classes,residual,prop,degree,labels,diffusion):
    device=groups[0][2][0]['joint'].device
    base=torch.empty(len(train),classes,dtype=torch.double,device=device)
    proposed=torch.empty(2,len(train),classes,dtype=torch.double,device=device)
    for positions,pool,branches in groups:
        b,q,_=candidates(branches,residual,prop,degree,labels,pool,diffusion)
        base[positions]=b[train[positions]];proposed[:,positions]=q[:,train[positions]]
    return base,proposed


def save_solutions(branches,residual):
    for b in branches:
        path=b['path'].with_name(b['path'].stem+'_residual.pt')
        solutions=[fit_residual(m,residual) for m in b['moments']]
        torch.save({'config':asdict(residual), 'directions':[
            {'reference':s.reference.cpu(),'source':s.source.cpu(),
             'reference_only':s.reference_only.cpu(),'innovation':s.innovation.cpu(),
             'diagnostics':s.diagnostics} for s in solutions]},path)


def train_groups(problem,split,spec,seed,run,inner_folds):
    inputs,labels,lap,meta=problem
    train,val=split['train'],split['val'];run=Path(run)
    for i,name in enumerate(('train','val','test')):
        ids=split[name]
        if len(np.unique(ids))!=len(ids):raise ValueError('Duplicate split IDs')
        for other in ('train','val','test')[i+1:]:
            if np.intersect1d(ids,split[other]).size:raise ValueError('Split labels overlap')
    groups=[];fold_arrays={}
    splitter=StratifiedKFold(n_splits=3,shuffle=True,random_state=seed+20261001)
    for fold,(fit,cal) in enumerate(splitter.split(train,labels[train])):
        pool=train[fit]; forbidden=train[cal]
        branches=fit_group(inputs,lap,labels,pool,val,meta['classes'],spec,seed+fold*1009,
                           run/'checkpoints'/f'outer{fold}',inner_folds,forbidden)
        groups.append((cal,pool,branches))
        fold_arrays[f'fit_{fold}']=pool;fold_arrays[f'cal_{fold}']=forbidden
    final=fit_group(inputs,lap,labels,train,val,meta['classes'],spec,seed+7001,
                    run/'checkpoints'/'final',inner_folds)
    np.savez_compressed(run/'split.npz',**split)
    np.savez_compressed(run/'outer_folds.npz',**fold_arrays)
    return groups,final


def select_complete(problem,split,spec,seed,run,graph_cache,residuals,diffusions,inner_folds=5):
    run=Path(run);run.mkdir(parents=True,exist_ok=True)
    groups,final=train_groups(problem,split,spec,seed,run,inner_folds)
    labels=problem[1];classes=problem[3]['classes']
    prop=sp.load_npz(Path(graph_cache)/'propagation.npz')
    degree=np.load(Path(graph_cache)/'degree.npy')
    trials=[]
    for residual in residuals:
        for diffusion in diffusions:
            ob,oq=assemble_oof(groups,split['train'],classes,residual,prop,degree,labels,diffusion)
            weights,cal=fit_calibration(ob,oq,labels[split['train']],residual)
            fb,fq,diag=candidates(final,residual,prop,degree,labels,split['train'],diffusion)
            p=mixture(fb,fq,weights)
            post=fit_probability_calibration(mixture(ob,oq,weights).cpu().numpy(),labels[split['train']],
                                              diffusion.postcalibration_ridge)
            probabilities=apply_probability_calibration(p.cpu().numpy(),post)
            val=metrics(probabilities[split['val']],labels[split['val']])
            trial={'residual':asdict(residual),'diffusion':asdict(diffusion),'weights':weights,
                   'calibration':cal,'postcalibration':post,'validation':val,'test_labels_read':False}
            trials.append(trial);write_json(run/'trials.json',trials)
            emit('complete_validation',**trial)
    best=min(trials,key=lambda r:(-r['validation']['accuracy'],r['validation']['nll']))
    best.update({'model_version':VERSION,'spec':asdict(spec),'seed':seed,'inner_folds':inner_folds,
                 'graph_cache':str(graph_cache),'graph_metadata':problem[3],
                 'development_split':60,'test_labels_read':False})
    write_json(run/'selected.json',best)
    return best


def frozen_run(problem,split,spec,residual,diffusion,seed,split_seed,run,graph_cache,inner_folds,
               frozen_sha256):
    run=Path(run);run.mkdir(parents=True,exist_ok=True)
    if (run/'metrics.json').exists():
        existing=json.loads((run/'metrics.json').read_text())
        if existing['frozen_sha256']!=frozen_sha256:
            raise ValueError('Frozen configuration differs from completed run')
        return existing
    groups,final=train_groups(problem,split,spec,seed,run,inner_folds)
    labels=problem[1];classes=problem[3]['classes']
    prop=sp.load_npz(Path(graph_cache)/'propagation.npz');degree=np.load(Path(graph_cache)/'degree.npy')
    ob,oq=assemble_oof(groups,split['train'],classes,residual,prop,degree,labels,diffusion)
    weights,cal=fit_calibration(ob,oq,labels[split['train']],residual)
    fb,fq,diagnostics=candidates(final,residual,prop,degree,labels,split['train'],diffusion)
    probability=mixture(fb,fq,weights).cpu().numpy()
    post=fit_probability_calibration(mixture(ob,oq,weights).cpu().numpy(),labels[split['train']],
                                    diffusion.postcalibration_ridge)
    uncalibrated=probability.copy();probability=apply_probability_calibration(probability,post)
    record={'model_version':VERSION,'spec':asdict(spec),'residual':asdict(residual),
        'diffusion':asdict(diffusion),'seed':seed,'split_seed':split_seed,'inner_folds':inner_folds,
        'weights':weights,'calibration':cal,'postcalibration':post,'graph_cache':str(graph_cache),
        'graph_metadata':problem[3],'frozen_sha256':frozen_sha256,'diagnostics':diagnostics,
        'source_sha256':source_hashes()}
    for name in ('val','test'):
        ids=split[name]
        record['validation' if name=='val' else 'test']=metrics(probability[ids],labels[ids])
        record[f'anchor_{name}']=metrics(fb[ids].cpu().numpy(),labels[ids])
        np.savez_compressed(run/f'{name}_predictions.npz',ids=ids,labels=labels[ids],
            probabilities=probability[ids],uncalibrated=uncalibrated[ids],
            base=fb[ids].cpu().numpy(),proposed=fq[:,ids].cpu().numpy())
    np.savez_compressed(run/'oof_predictions.npz',ids=split['train'],labels=labels[split['train']],
        base=ob.cpu().numpy(),proposed=oq.cpu().numpy(),
        probabilities=mixture(ob,oq,weights).cpu().numpy())
    for _,_,branches in groups:save_solutions(branches,residual)
    save_solutions(final,residual)
    write_json(run/'metrics.json',record);emit('frozen_completed',run=str(run),test=record['test'])
    return record


@torch.no_grad()
def reload_final(problem,run):
    """Rebuild predictions from saved models, coefficients and train boundary."""
    run=Path(run);record=json.loads((run/'metrics.json').read_text())
    inputs,labels,_,meta=problem;spec=BackboneSpec(**record['spec'])
    split=np.load(run/'split.npz');joints=[];directions=[[],[]]
    for inner in range(record['inner_folds']):
        path=run/'checkpoints'/'final'/f'inner{inner}.pt'
        saved=torch.load(path,map_location=inputs[0].device,weights_only=True)
        model=MultimodalSpectralBackbone(inputs[0].shape[-1],inputs[0].shape[1],meta['classes'],spec).to(inputs[0].device)
        model.load_state_dict(saved['network']);model.eval()
        j,m,raw=outputs(model,inputs);joints.append(j.double())
        coeff=torch.load(path.with_name(f'inner{inner}_residual.pt'),map_location=inputs[0].device,weights_only=True)
        for target in range(2):
            s=coeff['directions'][target]
            if record['diffusion'].get('proposal_mode','modal')=='joint-innovation':
                delta=torch.cat([raw[target],raw[1-target]],1).double()@s['innovation']
                base=j
            else:
                delta=raw[target].double()@s['reference']+raw[1-target].double()@s['source']
                base=m[target]
            delta-=delta.mean(1,keepdim=True)
            directions[target].append(project_simplex(base.double()+delta))
        del model
    cache=Path(record['graph_cache']);prop=sp.load_npz(cache/'propagation.npz');degree=np.load(cache/'degree.npy')
    initial=[torch.stack(joints).mean(0),*[torch.stack(p).mean(0) for p in directions]]
    spec=DiffusionSpec(**record['diffusion'])
    initial=[x.cpu().numpy() for x in initial]
    refined=[propagate(x,prop,degree,labels,split['train'],spec) for x in initial]
    base,proposed,_=log_pool(initial,refined,[],spec.log_anchor_mix,inputs[0].device)
    probability=mixture(base,proposed,record['weights']).cpu().numpy()
    return apply_probability_calibration(probability,record.get('postcalibration'))
