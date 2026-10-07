"""Target-masked multimodal link splits and label-free spectral context.

All sampled train, validation and test positive target pairs are excluded from
the propagation graph.  Thus neither an outer calibration target nor a test
target is directly observable as an edge in its spectral representation.
"""
from pathlib import Path
import json
import numpy as np
import scipy.sparse as sp
import torch
from .data import FILES, REDDIT_FILES, file_hash, load_reddit, normalized_laplacian, spectral_windows
from .pipeline import write_json


def nonedges(nodes, full_edges, count, rng):
    if count > nodes * (nodes - 1) // 2 - len(full_edges):
        raise ValueError('Requested more true nonedges than available')
    observed = set(map(tuple, full_edges))
    chosen = set()
    while len(chosen) < count:
        left = rng.integers(nodes, size=max(1024, 2 * (count - len(chosen))))
        right = rng.integers(nodes, size=len(left))
        for u, v in zip(left, right):
            pair = (min(int(u), int(v)), max(int(u), int(v)))
            if pair[0] != pair[1] and pair not in observed and pair not in chosen:
                chosen.add(pair)
                if len(chosen) == count:
                    break
    return np.asarray(sorted(chosen), dtype=np.int64)


def edge_split(edges, nodes, seed):
    if len(edges) <= 6000:
        raise ValueError('More than 6000 unique positive edges required for graph context')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(edges))
    test_positive = edges[order[:1000]]
    val_positive = edges[order[1000:3000]]
    train_positive = edges[order[3000:6000]]
    train_graph = edges[order[6000:]]
    negatives = nonedges(nodes, edges, 6000, rng)
    rng.shuffle(negatives)

    def pack(positive, negative):
        combined = np.concatenate((positive, negative))
        labels = np.r_[np.ones(len(positive), dtype=np.int64),
                       np.zeros(len(negative), dtype=np.int64)]
        return np.c_[combined, labels][rng.permutation(len(combined))]

    split = {'graph_edges': train_graph, 'train': pack(train_positive, negatives[:3000]),
             'val': pack(val_positive, negatives[3000:5000]),
             'test': pack(test_positive, negatives[5000:6000])}
    assert_split(split, edges)
    return split


def assert_split(split, full_edges):
    visible = set(map(tuple, split['graph_edges']))
    full = set(map(tuple, full_edges))
    targets = set(map(tuple, np.concatenate([split[name][split[name][:, 2] == 1, :2]
                                            for name in ('train', 'val', 'test')])))
    if visible & targets:
        raise ValueError('Supervised positive target leaked into propagation graph')
    if not visible <= full or visible | targets != full:
        raise ValueError('Context graph and positive targets must partition full edges')
    sampled = []
    for name in ('train', 'val', 'test'):
        records = split[name]
        if not np.array_equal(records[:, :2], np.sort(records[:, :2], axis=1)):
            raise ValueError('Unsorted pairs')
        positive = set(map(tuple, records[records[:, 2] == 1, :2]))
        negative = set(map(tuple, records[records[:, 2] == 0, :2]))
        if not positive <= full or negative & full:
            raise ValueError('Incorrect edge labels or false negatives')
        if positive & visible:
            raise ValueError('A target positive appears in propagation graph')
        sampled.extend(map(tuple, records[:, :2]))
    if len(sampled) != len(set(sampled)):
        raise ValueError('Pair reused across splits')


def hard_test_pairs(split, full_edges, nodes, seed):
    """Pair each test edge with a true nonedge sharing an endpoint and similar degree."""
    rng = np.random.default_rng(seed)
    edges = split['graph_edges']
    adjacency = sp.coo_matrix((np.ones(2 * len(edges), dtype=np.int32),
        (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
        shape=(nodes, nodes)).tocsr()
    degrees = np.diff(adjacency.indptr)
    full = set(map(tuple, full_edges))
    used = set(map(tuple, np.concatenate([split[name][:, :2] for name in ('train', 'val', 'test')])))
    chosen = []
    degree_gaps = []
    two_hop_count = 0
    for u, v in split['test'][split['test'][:, 2] == 1, :2]:
        endpoints = rng.permutation([int(u), int(v)])
        matched = None
        for source, opposite in ((endpoints[0], endpoints[1]),
                                 (endpoints[1], endpoints[0])):
            candidates = rng.integers(nodes, size=256)
            possible = []
            for target in candidates:
                pair = (min(source, int(target)), max(source, int(target)))
                if pair[0] != pair[1] and pair not in full and pair not in used:
                    gap = abs(np.log1p(degrees[int(target)]) - np.log1p(degrees[opposite]))
                    possible.append((gap, pair, source, int(target)))
            if possible:
                matched = min(possible, key=lambda value: value[0])
                break
        if matched is None:
            raise RuntimeError('Could not sample an endpoint-matched true nonedge')
        gap, pair, source, target = matched
        used.add(pair)
        chosen.extend(((int(u), int(v), 1), (*pair, 0)))
        degree_gaps.append(float(gap))
        source_neighbors = adjacency.indices[adjacency.indptr[source]:adjacency.indptr[source+1]]
        target_neighbors = adjacency.indices[adjacency.indptr[target]:adjacency.indptr[target+1]]
        two_hop_count += int(np.intersect1d(source_neighbors, target_neighbors,
                                            assume_unique=True).size > 0)
    records = np.asarray(chosen, dtype=np.int64)
    stats = {'negative_sampling': 'shared endpoint, minimum log-degree gap among 256 sampled true nonedges',
             'mean_log_degree_gap': float(np.mean(degree_gaps)),
             'two_hop_fraction': two_hop_count / len(degree_gaps)}
    return records[rng.permutation(len(records))], stats


def load_link_raw(data_root, dataset):
    """Read MAGB Reddit or matched Graph-MLLM CLIP features (including CDs)."""
    if dataset in REDDIT_FILES:
        return load_reddit(data_root, dataset)
    folder = Path(data_root) / dataset
    paths = [folder / name for name in FILES]
    sha = {path.name: file_hash(path) for path in paths}
    text, image, labels, edges = [torch.load(path, map_location='cpu', weights_only=True)
                                  for path in paths]
    text, image = np.asarray(text), np.asarray(image)
    labels, edges = np.asarray(labels), np.asarray(edges, dtype=np.int64)
    if text.shape != image.shape or text.ndim != 2 or len(labels) != len(text):
        raise ValueError('Feature rows disagree with graph nodes')
    if not np.isfinite(text).all() or not np.isfinite(image).all():
        raise ValueError('Nonfinite multimodal features')
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.min() < 0 or edges.max() >= len(labels):
        raise ValueError('Invalid full graph edges')
    edges = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0)
    return text, image, labels, edges, sha, str(folder.resolve())


def prepare_link(data_root, cache_root, dataset, seed):
    text, image, labels, edges, sha, path = load_link_raw(data_root, dataset)
    root = Path(cache_root) / dataset / f'split{seed}'
    if (root / 'metadata.json').exists():
        record = json.loads((root / 'metadata.json').read_text())
        if record['raw_sha256'] != sha or record['seed'] != seed or record.get('cache_version') != 2:
            raise ValueError('Link cache does not match raw inputs')
        return record
    root.mkdir(parents=True, exist_ok=True)
    split = edge_split(edges, len(labels), seed)
    lap = normalized_laplacian(split['graph_edges'], len(labels))
    for name, raw in (('text', text), ('image', image)):
        x = np.asarray(raw, dtype=np.float32)
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8) * np.sqrt(x.shape[1])
        np.save(root / f'{name}_bands.npy', spectral_windows(x, lap))
    np.savez_compressed(root / 'split.npz', **split)
    sp.save_npz(root / 'laplacian.npz', lap)
    record = {'cache_version': 2, 'dataset': dataset, 'seed': seed, 'nodes': len(labels), 'full_edges': len(edges),
              'propagation_edges': len(split['graph_edges']), 'classes': 2,
              'raw_dim': text.shape[1], 'raw_sha256': sha, 'data_path': path,
              'split_protocol': '3000 train positive + 3000 negative; 2000 val positive + 2000 negative; 1000 test positive + 1000 negative; globally distinct unordered pairs',
              'spectral_graph': 'context edges only: all 6000 sampled supervised positives excluded before normalization',
              'count_convention': '3000/2000/1000 refer to POSITIVE target pairs; balanced negatives double the record counts',
              'residual_geometry': 'identity edge-sample geometry (beta=0); graph structure acts through node spectral inputs',
              'feature_family': 'MAGB RoBERTa text / CLIP image' if dataset in REDDIT_FILES else 'Graph-MLLM matched CLIP text/image'}
    write_json(root / 'metadata.json', record)
    return record


def load_link(data_root, cache_root, dataset, seed, device):
    meta = prepare_link(data_root, cache_root, dataset, seed)
    root = Path(cache_root) / dataset / f'split{seed}'
    bands = [torch.from_numpy(np.load(root / f'{name}_bands.npy')).to(device)
             for name in ('text', 'image')]
    archive = np.load(root / 'split.npz')
    split = {name: archive[name] for name in archive.files}
    return bands, split, meta
