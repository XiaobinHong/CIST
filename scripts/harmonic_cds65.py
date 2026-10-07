"""Tune the boundary diffusion in symmetric and random-walk coordinates.

Random-walk coordinates are similar to the common symmetric graph operator.
They account for degree when setting one-hot label boundary values. This is a
validation diagnostic, not a replacement for full conditional CIST refitting.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import scipy.sparse as sp
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cist.data import split_nodes
from cist.pipeline import write_json
from cist.semantic_graph import original_edges, adjacency_from_pairs, knn_adjacency

p = argparse.ArgumentParser(); p.add_argument('--output', default='autoresearch/classic-261007-1451')
a = p.parse_args(); torch.set_num_threads(2)
root = Path(a.output); out = root / 'harmonic'; out.mkdir(parents=True, exist_ok=True)
labels = np.load('cache/bernstein-v1/CDs/labels.npy'); split = split_nodes(labels, 60)
edges = original_edges('data/CDs/nc_edges-nodeid.pt')
cosines = np.load(root / 'metric_graph' / 'edge_cosines.npz')
neighbors = np.load(root / 'knn' / 'neighbors_mix0.25.npz')
base = np.load(root / 'scout' / 'candidate04_predictions.npz')['joint'].astype(np.float64)
target = np.zeros_like(base); target[split['train']] = np.eye(15)[labels[split['train']]]
trials = []
for k in (5, 15, 50):
    semantic = knn_adjacency(neighbors['ids'], neighbors['similarities'], k, 20.)
    semantic /= float(semantic.sum())/len(labels)
    for temperature in (10., 20., 40.):
        weights = np.exp(np.clip(temperature*(.25*cosines['text']+.75*cosines['image']-.5), -25, 25))
        original = adjacency_from_pairs(edges, weights, len(labels))
        original /= float(original.sum())/len(labels)
        for original_mix in (.5, .75):
            adj = original_mix*original+(1-original_mix)*semantic + .1*sp.eye(len(labels),format='csr')
            degree = np.asarray(adj.sum(1)).ravel()
            for normalization in ('symmetric', 'random-walk'):
                prop = sp.diags(1/degree)@adj if normalization=='random-walk' else (
                    sp.diags(1/np.sqrt(degree))@adj@sp.diags(1/np.sqrt(degree)))
                entries = []
                for alpha in (.85, .95, .99):
                    posterior = base.copy()
                    for step in range(1, 101):
                        posterior[split['train']] = target[split['train']]
                        posterior = alpha*(prop@posterior)+(1-alpha)*base
                        if step in (2, 5, 10, 20, 50, 100):
                            entries.append({'text_mix': .25, 'k': k, 'temperature': 20.,
                                'original_text_mix': .25, 'original_temperature': temperature,
                                'original_mix': original_mix, 'normalization': normalization,
                                'alpha': alpha, 'steps': step, 'validation_accuracy': float(np.mean(
                                    posterior[split['val']].argmax(1)==labels[split['val']]))})
                trials.extend(entries); write_json(out/'trials.json',trials)
                print(json.dumps({'best':max(entries,key=lambda r:r['validation_accuracy'])}),flush=True)
write_json(out/'selected.json',{'development_split':60,'test_labels_read':False,
                              'selected':max(trials,key=lambda r:r['validation_accuracy'])})
