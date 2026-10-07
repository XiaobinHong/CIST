"""Label-free, symmetric semantic graph construction for spectral CIST.

Original edges and feature nearest-neighbor edges share one normalized
Laplacian. No labels, splits, or predicted classes enter graph construction.
"""
from pathlib import Path
from dataclasses import dataclass, asdict
import hashlib
import json
import numpy as np
import scipy.sparse as sp
import torch


def original_edges(path):
    pairs = np.asarray(torch.load(path, weights_only=True), dtype=np.int64)
    pairs = np.sort(pairs, axis=1)
    return np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)


def adjacency_from_pairs(pairs, weights, nodes):
    u, v = pairs.T
    return sp.coo_matrix((np.r_[weights, weights],
                         (np.r_[u, v], np.r_[v, u])), shape=(nodes, nodes)).tocsr()


def knn_adjacency(ids, similarity, k, temperature):
    nodes = len(ids)
    rows = np.repeat(np.arange(nodes), k)
    weights = np.exp(np.clip(temperature * (similarity[:, :k].ravel() - 1), -25, 0))
    directed = sp.coo_matrix((weights, (rows, ids[:, :k].ravel())),
                            shape=(nodes, nodes)).tocsr()
    # Union symmetrization preserves all selected neighbors and nonnegativity.
    return directed.maximum(directed.T).tocsr()


def normalize_adjacency(adjacency, self_loop=.1):
    adjacency = adjacency + self_loop * sp.eye(adjacency.shape[0], format='csr')
    degree = np.asarray(adjacency.sum(1)).ravel()
    inv = sp.diags(1 / np.sqrt(np.maximum(degree, 1e-15)))
    return (inv @ adjacency @ inv).tocsr()


def common_graph(original, semantic, original_mix):
    # Equalize average weighted degree before mixing the two edge sets.
    def scale(a):
        return a / max(float(a.sum()) / a.shape[0], 1e-15)
    a = original_mix * scale(original) + (1 - original_mix) * scale(semantic)
    return normalize_adjacency(a)


@torch.no_grad()
def paired_knn(text, image, text_mix, maximum_k, device, batch_size=512):
    x = [torch.nn.functional.normalize(torch.from_numpy(np.asarray(a)).to(device), dim=1)
         for a in (text, image)]
    ids, similarities = [], []
    for start in range(0, len(text), batch_size):
        end = min(start + batch_size, len(text))
        similarity = text_mix * (x[0][start:end] @ x[0].T)
        similarity += (1 - text_mix) * (x[1][start:end] @ x[1].T)
        similarity[torch.arange(end-start, device=device),
                   torch.arange(start, end, device=device)] = -torch.inf
        value, index = torch.topk(similarity, maximum_k, dim=1, sorted=True)
        ids.append(index.cpu().numpy()); similarities.append(value.cpu().numpy())
    return np.concatenate(ids), np.concatenate(similarities)


def read_raw(cache):
    return [np.load(Path(cache) / f'{name}_bands.npy').sum(1) for name in ('text', 'image')]


@torch.no_grad()
def pair_cosines(raw,pairs,device):
    result=[]
    for x in raw:
        tensor=torch.nn.functional.normalize(torch.from_numpy(np.asarray(x)).to(device),dim=1)
        values=[]
        for part in np.array_split(pairs,max(1,len(pairs)//32768)):
            values.append((tensor[part[:,0]]*tensor[part[:,1]]).sum(1).cpu().numpy())
        result.append(np.concatenate(values))
    return result


@dataclass(frozen=True)
class GraphSpec:
    text_mix: float = .25
    k: int = 15
    temperature: float = 20.
    original_text_mix: float = .25
    original_temperature: float = 20.
    original_mix: float = .5
    self_loop: float = .1
    center_metric: bool = False


def prepare_graph(spec, original_cache, search_root, output_root, device):
    """Cache the feature-only graph and Bernstein windows under a config hash."""
    from .data import spectral_windows, file_hash
    spec_dict = asdict(spec)
    source = json.loads((Path(original_cache) / 'metadata.json').read_text())
    key_graph={k:v for k,v in spec_dict.items() if k!='center_metric' or v}
    key = hashlib.sha256(json.dumps({'graph':key_graph, 'source':source['sha256']},
                                   sort_keys=True).encode()).hexdigest()[:16]
    cache = Path(output_root) / key
    if (cache / 'metadata.json').exists():
        return cache
    cache.mkdir(parents=True, exist_ok=True)
    raw = read_raw(original_cache)
    root = Path(search_root)
    metric_raw=[x-x.mean(0,keepdims=True) for x in raw] if spec.center_metric else raw
    neighbor_folder='knn_center' if spec.center_metric else 'knn'
    neighbors_path = root / neighbor_folder / f'neighbors_mix{spec.text_mix:g}.npz'
    if neighbors_path.exists():
        neighbors = np.load(neighbors_path)
        if neighbors['ids'].shape[1] < spec.k:
            raise ValueError('Neighbor cache has insufficient k')
        ids, similarities = neighbors['ids'], neighbors['similarities']
    else:
        ids, similarities = paired_knn(*metric_raw, spec.text_mix, max(100, spec.k), device)
    semantic = knn_adjacency(ids, similarities, spec.k, spec.temperature)
    pairs = original_edges('data/CDs/nc_edges-nodeid.pt')
    cosine_name='edge_cosines_center.npz' if spec.center_metric else 'edge_cosines.npz'
    cosine_path=root/'metric_graph'/cosine_name
    if not cosine_path.exists():
        cosine_path.parent.mkdir(parents=True,exist_ok=True)
        text_cos,image_cos=pair_cosines(metric_raw,pairs,device)
        np.savez_compressed(cosine_path,text=text_cos,image=image_cos)
    cosines = np.load(cosine_path)
    sim = spec.original_text_mix*cosines['text']+(1-spec.original_text_mix)*cosines['image']
    original = adjacency_from_pairs(pairs, np.exp(np.clip(
        spec.original_temperature*(sim-.5),-25,25)), len(raw[0]))
    original /= float(original.sum())/len(raw[0])
    semantic /= float(semantic.sum())/len(raw[0])
    adjacency = spec.original_mix*original+(1-spec.original_mix)*semantic
    adjacency += spec.self_loop*sp.eye(len(raw[0]),format='csr')
    if (adjacency-adjacency.T).nnz and abs(adjacency-adjacency.T).max()>1e-12:
        raise ValueError('Common semantic graph must be symmetric')
    if adjacency.data.min()<0:
        raise ValueError('Negative graph weights')
    degree = np.asarray(adjacency.sum(1)).ravel()
    inv = sp.diags(1/np.sqrt(degree))
    symmetric = (inv@adjacency@inv).tocsr()
    laplacian = sp.eye(len(raw[0]),format='csr')-symmetric
    sp.save_npz(cache/'propagation.npz',symmetric)
    sp.save_npz(cache/'laplacian.npz',laplacian)
    np.save(cache/'degree.npy',degree)
    for name, x in zip(('text','image'),raw):
        np.save(cache/f'{name}_bands.npy',spectral_windows(x,laplacian))
    np.save(cache/'labels.npy',np.load(Path(original_cache)/'labels.npy'))
    source.update({'graph_spec':spec_dict,'graph_weights_label_free':True,
        'model_graph':'symmetric semantic original-edge / feature-kNN union',
        'graph_cache_key':key,'effective_undirected_edges':int((adjacency.nnz-len(raw[0]))//2),
        'graph_sha256':file_hash(cache/'laplacian.npz')})
    (cache/'metadata.json').write_text(json.dumps(source,indent=2))
    return cache


def load_graph_problem(cache, device):
    cache = Path(cache)
    bands = [torch.from_numpy(np.load(cache/f'{m}_bands.npy')).to(device) for m in ('text','image')]
    lap = sp.load_npz(cache/'laplacian.npz').tocoo()
    tlap = torch.sparse_coo_tensor(torch.from_numpy(np.stack([lap.row,lap.col])).to(device),
                                  torch.from_numpy(lap.data).double().to(device),lap.shape).coalesce()
    return bands,np.load(cache/'labels.npy'),tlap,json.loads((cache/'metadata.json').read_text())
