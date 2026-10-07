"""Validation-only diagnostic of graph-metric enrichment; no test scoring."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cist.data import split_nodes
from cist.pipeline import write_json
from cist.semantic_graph import (original_edges, adjacency_from_pairs, paired_knn,
                                 knn_adjacency, common_graph, read_raw)

p = argparse.ArgumentParser()
p.add_argument('--device', default='cuda:2')
p.add_argument('--worker', type=int, default=0)
p.add_argument('--workers', type=int, default=2)
p.add_argument('--output', default='autoresearch/classic-261007-1451')
a = p.parse_args(); torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = False
root = Path(a.output); out = root / 'knn'; out.mkdir(parents=True, exist_ok=True)
cache = Path('cache/bernstein-v1/CDs')
labels = np.load(cache / 'labels.npy'); split = split_nodes(labels, 60)
raw = read_raw(cache)
edges = original_edges('data/CDs/nc_edges-nodeid.pt')
cosines = np.load(root / 'metric_graph' / 'edge_cosines.npz')
weights = np.exp(np.clip(20 * (.25*cosines['text'] + .75*cosines['image'] - .5), -25, 25))
original = adjacency_from_pairs(edges, weights, len(labels))
base = np.load(root / 'scout' / 'candidate04_predictions.npz')['joint'].astype(np.float64)
target = np.zeros_like(base); target[split['train']] = np.eye(15)[labels[split['train']]]
trials = []
for number, mix in enumerate((0., .25, .5, .75, 1.)):
    if number % a.workers != a.worker: continue
    path = out / f'neighbors_mix{mix:g}.npz'
    if path.exists():
        saved = np.load(path); ids, similarities = saved['ids'], saved['similarities']
    else:
        ids, similarities = paired_knn(*raw, mix, 100, a.device)
        np.savez_compressed(path, ids=ids, similarities=similarities)
    for k in (5, 15, 50, 100):
        semantic = knn_adjacency(ids, similarities, k, 20.)
        for original_mix in (0., .25, .5):
            prop = common_graph(original, semantic, original_mix)
            entries = []
            for alpha in (.6, .85, .95):
                posterior = base.copy()
                for step in range(1, 21):
                    posterior[split['train']] = target[split['train']]
                    posterior = alpha * (prop @ posterior) + (1-alpha) * base
                    if step in (1, 2, 5, 10, 20):
                        entries.append({'text_mix': mix, 'k': k, 'temperature': 20.,
                            'original_mix': original_mix, 'alpha': alpha, 'steps': step,
                            'validation_accuracy': float(np.mean(posterior[split['val']].argmax(1)
                                                                 == labels[split['val']]))})
            trials.extend(entries)
            write_json(out / f'trials_worker{a.worker}.json', trials)
            print(json.dumps({'worker': a.worker, 'best': max(entries, key=lambda r:r['validation_accuracy'])}), flush=True)
write_json(out / f'selected_worker{a.worker}.json', {'development_split': 60,
    'test_labels_read': False, 'graph_weights_label_free': True,
    'selected': max(trials, key=lambda r:r['validation_accuracy'])})
