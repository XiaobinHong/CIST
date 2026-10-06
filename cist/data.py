from pathlib import Path
import hashlib
import json
import numpy as np
import scipy.sparse as sp
import torch


FILES = ('cliptext_feat.pt', 'clipimage_feat.pt', 'labels-w-missing.pt', 'nc_edges-nodeid.pt')
REDDIT_FILES = {
    'Reddit-S': ('RedditSGraph.pt', 'RedditS_roberta_base_100_mean.npy',
                 'RedditS_openai_clip-vit-large-patch14.npy'),
    'Reddit-M': ('RedditMGraph.pt', 'RedditM_roberta_base_100_mean.npy',
                 'RedditM_openai_clip-vit-large-patch14.npy'),
}


def file_hash(path):
    value = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def normalized_laplacian(edges, nodes):
    src, dst = edges.T
    ids = np.arange(nodes)
    adjacency = sp.coo_matrix((np.ones(2 * len(src) + nodes, dtype=np.float64),
                             (np.concatenate((src, dst, ids)),
                              np.concatenate((dst, src, ids)))), shape=(nodes, nodes)).tocsr()
    adjacency.data[:] = 1.0
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    normalizer = sp.diags(1 / np.sqrt(degree))
    return (sp.eye(nodes, format='csr') - normalizer @ adjacency @ normalizer).tocsr()


def spectral_windows(x, lap):
    first = lap @ x
    second = lap @ first
    result = np.stack((x - first + second / 4, first - second / 2, second / 4), axis=1)
    if not np.allclose(result.sum(1), x, atol=3e-5, rtol=3e-5):
        raise AssertionError('Bernstein partition failed')
    return result.astype(np.float32)


def load_reddit(data_root, dataset):
    import dgl
    graph_name, text_name, image_name = REDDIT_FILES[dataset]
    folder = Path(data_root) / dataset
    paths = (folder / graph_name, folder / 'TextFeature' / text_name,
             folder / 'ImageFeature' / image_name)
    fingerprint = {str(path.relative_to(folder)): file_hash(path) for path in paths}
    graph = dgl.load_graphs(str(paths[0]))[0][0]
    text = np.load(paths[1], mmap_mode='r')
    image = np.load(paths[2], mmap_mode='r')
    labels = graph.ndata['label'].cpu().numpy().astype(np.int64)
    src, dst = (part.cpu().numpy().astype(np.int64) for part in graph.edges())
    edges = np.stack((np.minimum(src, dst), np.maximum(src, dst)), axis=1)
    edges = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0)
    if text.shape != image.shape or text.ndim != 2 or len(labels) != len(text):
        raise ValueError('Reddit features and graph nodes disagree')
    return text, image, labels, edges, fingerprint, str(folder.resolve())


def prepare(data_root, cache_root, dataset):
    folder, cache = Path(data_root) / dataset, Path(cache_root) / dataset
    if dataset in REDDIT_FILES:
        raw = load_reddit(data_root, dataset)
        fingerprint = raw[4]
    else:
        fingerprint = {name: file_hash(folder / name) for name in FILES}
    if (cache / 'metadata.json').exists():
        meta = json.loads((cache / 'metadata.json').read_text())
        if meta['sha256'] != fingerprint or meta.get('cache_version') != 1:
            raise ValueError('Cache differs from data; choose a new cache directory')
        return meta
    cache.mkdir(parents=True, exist_ok=True)
    if dataset in REDDIT_FILES:
        text, image, labels, edges = raw[:4]
    else:
        text, image, labels, edges = [torch.load(folder / name, map_location='cpu',
                                                weights_only=True) for name in FILES]
        text, image = np.asarray(text), np.asarray(image)
        labels, edges = np.asarray(labels, dtype=np.int64), np.asarray(edges, dtype=np.int64)
    if text.shape != image.shape or text.ndim != 2 or len(labels) != len(text):
        raise ValueError('Feature rows disagree')
    if not np.isfinite(text).all() or not np.isfinite(image).all():
        raise ValueError('Nonfinite feature values')
    classes = np.unique(labels[labels >= 0])
    if not np.array_equal(classes, np.arange(len(classes))) or len(classes) < 2:
        raise ValueError('Labels must be contiguous with at least two classes')
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.min() < 0 or edges.max() >= len(labels):
        raise ValueError('Invalid edges')
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0)
    lap = normalized_laplacian(edges, len(labels))
    for name, raw in [('text', text), ('image', image)]:
        x = raw.astype(np.float32)
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8) * np.sqrt(x.shape[1])
        np.save(cache / f'{name}_bands.npy', spectral_windows(x, lap))
    sp.save_npz(cache / 'laplacian.npz', lap)
    np.save(cache / 'labels.npy', labels)
    if dataset in REDDIT_FILES:
        np.save(cache / 'edges.npy', edges)
    meta = {'cache_version': 1, 'dataset': dataset, 'nodes': len(labels), 'edges': len(edges),
            'classes': len(classes), 'input_dim': text.shape[1],
            'labeled_nodes': int((labels >= 0).sum()), 'sha256': fingerprint,
            'feature_family': ('MAGB RoBERTa text / CLIP ViT-L image' if dataset in REDDIT_FILES
                               else 'Graph-MLLM matched CLIP text/image'),
            'transform': 'row L2 normalization times sqrt(d), three degree-2 Bernstein windows',
            'resolved_data_path': str(folder.resolve())}
    (cache / 'metadata.json').write_text(json.dumps(meta, indent=2))
    return meta


def load_problem(data_root, cache_root, dataset, device):
    meta = prepare(data_root, cache_root, dataset)
    cache = Path(cache_root) / dataset
    bands = [torch.from_numpy(np.load(cache / f'{name}_bands.npy')).to(device)
             for name in ('text', 'image')]
    lap = sp.load_npz(cache / 'laplacian.npz').tocoo()
    indices = torch.from_numpy(np.stack((lap.row, lap.col))).long().to(device)
    values = torch.from_numpy(lap.data).double().to(device)
    lap_tensor = torch.sparse_coo_tensor(indices, values, lap.shape, device=device).coalesce()
    return bands, np.load(cache / 'labels.npy'), lap_tensor, meta


def split_nodes(labels, seed):
    ids = np.flatnonzero(labels >= 0)
    perm = np.random.RandomState(seed).permutation(ids)
    a, b = int(len(ids) * .6), int(len(ids) * .8)
    return {'train': perm[:a], 'val': perm[a:b], 'test': perm[b:]}
