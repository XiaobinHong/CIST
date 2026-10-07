"""Acquire/verify Mario-sized CDs inputs without downloading unused artifacts.

The CDs graph is provided by Graph-MLLM, not the current MAGB release.
All inputs are verified against the Hugging Face LFS SHA256 before loading.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request

import numpy as np
import torch


REPO = 'oamyjin/Graph-MLLM'
REVISION = '8c4a61551928dd58ccc94fb184bfcf0dbdc2a8d9'
PREFIX = 'enhancer-dataset/CD'
NAMES = ('cliptext_feat.pt', 'clipimage_feat.pt', 'labels-w-missing.pt',
         'nc_edges-nodeid.pt', 'split.pt', 'node_mapping.pt')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def acquire(folder, source_index=None):
    api = f'https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/{PREFIX}?limit=100'
    if source_index is not None:
        items = json.loads(source_index.read_text(encoding='utf-8-sig'))
    else:
        with urllib.request.urlopen(api, timeout=60) as stream:
            items = json.load(stream)
    objects = {Path(item['path']).name: item for item in items}
    files = {}
    folder.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        item = objects[name]
        path = folder / name
        downloaded = False
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{PREFIX}/{name}'
        if not path.exists():
            temporary = path.with_name(path.name + '.partial')
            with urllib.request.urlopen(url, timeout=60) as stream, temporary.open('wb') as out:
                for block in iter(lambda: stream.read(1 << 20), b''):
                    out.write(block)
            temporary.replace(path)
            downloaded = True
        actual = sha256(path)
        if actual != item['lfs']['oid'] or path.stat().st_size != item['size']:
            raise ValueError(f'CDs source verification failed: {path}')
        files[name] = {'url': url, 'sha256': actual, 'bytes': path.stat().st_size,
                       'downloaded_this_run': downloaded}
    return files


def verify(folder, files):
    # Only load after matching the trusted repository's LFS digest. The split
    # contains NumPy arrays, which require this legacy PyTorch loading mode.
    values = {name: torch.load(folder / name, map_location='cpu', weights_only=False)
              for name in NAMES}
    text, image = (np.asarray(values[name]) for name in NAMES[:2])
    labels = np.asarray(values['labels-w-missing.pt'], dtype=np.int64)
    edges = np.asarray(values['nc_edges-nodeid.pt'], dtype=np.int64)
    mapping = values['node_mapping.pt']
    splits = {key: np.asarray(value, dtype=np.int64) for key, value in values['split.pt'].items()}
    if text.shape != (36272, 768) or image.shape != text.shape:
        raise ValueError('Unexpected CDs feature shape')
    if labels.shape != (36272,) or not np.array_equal(np.unique(labels), np.arange(15)):
        raise ValueError('Unexpected CDs labels')
    if edges.shape != (844878, 2) or edges.min() < 0 or edges.max() >= len(labels):
        raise ValueError('Unexpected CDs edge endpoints')
    if not np.isfinite(text).all() or not np.isfinite(image).all():
        raise ValueError('CDs has nonfinite features')
    canonical_edges = np.sort(edges, axis=1)
    unique_edges = np.unique(canonical_edges[canonical_edges[:, 0] != canonical_edges[:, 1]], axis=0)
    all_split = np.concatenate(list(splits.values()))
    if not np.array_equal(np.sort(all_split), np.arange(len(labels))):
        raise ValueError('Published NC split is not a disjoint full partition')
    mapping_info = {'type': type(mapping).__name__, 'length': len(mapping)}
    if isinstance(mapping, dict):
        mapping_info['sample'] = {str(k): int(v) for k, v in list(mapping.items())[:5]}
        mapped = np.asarray(list(mapping.values()), dtype=np.int64)
        if not np.array_equal(np.sort(mapped), np.arange(len(labels))):
            raise ValueError('Node mapping is not a permutation of all feature rows')
        mapping_info['covers_feature_rows'] = True
    else:
        mapping_info['sample'] = str(mapping)[:150]
    classes, counts = np.unique(labels, return_counts=True)
    return {
        'dataset': 'CDs', 'source_dataset_name': 'CD', 'repository': REPO,
        'revision': REVISION, 'repository_subdirectory': PREFIX,
        'source_family': 'Graph-MLLM matched CLIP text/image',
        'path': str(folder.resolve()), 'nodes': len(labels), 'classes': 15,
        'text_shape': list(text.shape), 'image_shape': list(image.shape),
        'edge_rows': len(edges), 'unique_undirected_nonself_edges': len(unique_edges),
        'self_edge_rows': int((edges[:, 0] == edges[:, 1]).sum()),
        'labels_missing': int((labels < 0).sum()),
        'class_counts': {str(k): int(v) for k, v in zip(classes, counts)},
        'published_nc_split_sizes': {key: len(value) for key, value in splits.items()},
        'node_mapping': mapping_info, 'files': files,
        'mario_correspondence': 'Matches Mario CDs statistics: 36,272 nodes, 844,878 edges, 15 classes.',
        'protocol_notes': [
            'Current official Mario README links MAGB, whose public release does not contain CDs.',
            'These exact source files are released by Graph-MLLM; feature rows share its published node order.',
            'The published NC split is preserved; CIST repeated evaluations use separately recorded split seeds.',
            'No Mario-specific node split or edge split is claimed; numerical graph-statistics agreement alone does not prove identical Mario feature extraction.',
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--bind', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--source-index', type=Path,
                        help='Pinned HF API snapshot for servers without direct HF access')
    args = parser.parse_args()
    files = acquire(args.data_dir, args.source_index)
    report = verify(args.data_dir, files)
    if args.bind:
        if os.path.lexists(args.bind):
            if args.bind.resolve() != args.data_dir.resolve():
                raise ValueError('Refusing to replace a different CDs binding')
        else:
            args.bind.parent.mkdir(parents=True, exist_ok=True)
            args.bind.symlink_to(os.path.relpath(args.data_dir, args.bind.parent), target_is_directory=True)
        report['bound_data_path'] = str(args.bind)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('dataset', 'nodes', 'classes',
                      'unique_undirected_nonself_edges', 'published_nc_split_sizes', 'node_mapping')}, indent=2))


if __name__ == '__main__':
    main()
